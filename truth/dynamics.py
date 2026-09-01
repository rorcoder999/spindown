"""Rigid body rotational dynamics -- the truth model.

THIS IS THE UNIVERSE. Nothing under ``flight/`` may import it. The state
propagated here is the true attitude and true body rate; a controller or
estimator that can read them makes the whole simulation meaningless.
See ``CLAUDE.md`` and ``tests/test_import_boundary.py``.

Attitude convention is Hamilton, scalar first, body-to-inertial ``q_IB``, as
declared in ``common/quaternion.py``. Read that docstring before touching
anything here.

Equations of motion
-------------------
Let ``J`` be the inertia of the *whole* spacecraft including the wheel rotors
about the body axes, ``omega`` the body rate in body coordinates, and ``h_w``
the wheels' angular momentum relative to the body, also in body coordinates.
The total angular momentum expressed in the body frame is ``L_B = J w + h_w``,
and Newton in a rotating frame gives::

    J wdot + hdot_w + w x (J w + h_w) = tau_ext

Following the project spec we group the wheel reaction torque ``-hdot_w`` into
the control torque, so::

    J wdot + w x (J w + h_w) = tau_ctrl + tau_dist

    tau_ctrl  = tau_magnetorquer + tau_wheel_reaction   (= -hdot_w)
    tau_dist  = gravity gradient + residual dipole + aero + SRP

and the kinematics are ``qdot = 0.5 * q * [0, omega]``.

``J`` is a general symmetric positive-definite tensor with products of inertia.
CubeSats are rarely principal-axis aligned and inertia uncertainty is a Monte
Carlo dispersion variable, so nothing here may assume a diagonal ``J``.

Conservation
------------
With ``tau_ext = 0`` and constant wheel momentum, two quantities are exactly
conserved by the continuous dynamics:

* ``|L|``, the magnitude of total angular momentum (its *inertial* direction is
  fixed too, which is the stronger statement and the one we test);
* ``T = 0.5 * w . J w``, the body's rotational kinetic energy. Note
  ``d/dt (0.5 w.Jw) = -w . (w x h_w) = 0`` even with wheel momentum present,
  since ``w . (w x anything) == 0``.

Both are checked in ``tests/test_dynamics.py`` over long runs. If they drift,
nothing downstream is trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.frames import Frame
from common.quaternion import Quaternion, xi_matrix

__all__ = [
    "RigidBody",
    "AttitudeState",
    "angular_acceleration",
    "state_derivative",
    "rk4_step",
    "propagate",
    "PropagationHistory",
]

BODY_TO_ECI = (Frame.BODY, Frame.ECI)


@dataclass(frozen=True)
class RigidBody:
    """Inertia properties of the spacecraft.

    ``inertia`` is the full 3x3 tensor about the centre of mass in body axes,
    including the wheel rotors' contribution. Products of inertia are expected,
    not exceptional.
    """

    inertia: np.ndarray

    def __post_init__(self) -> None:
        J = np.asarray(self.inertia, dtype=float)
        if J.shape != (3, 3):
            raise ValueError(f"inertia must be 3x3, got shape {J.shape}")
        if not np.allclose(J, J.T, rtol=0.0, atol=1e-12 * max(1.0, float(np.abs(J).max()))):
            raise ValueError("inertia tensor must be symmetric")
        eigenvalues = np.linalg.eigvalsh(J)
        if eigenvalues.min() <= 0.0:
            raise ValueError(f"inertia tensor must be positive definite, eigenvalues {eigenvalues}")
        # The triangle inequality on principal moments. A tensor that violates
        # it is not the inertia of any physical body, and it is an easy thing to
        # produce by accident when dispersing inertia in a Monte Carlo run.
        a, b, c = np.sort(eigenvalues)
        if a + b < c * (1.0 - 1e-9):
            raise ValueError(
                f"principal moments {np.sort(eigenvalues)} violate the triangle inequality; "
                "no physical body has this inertia tensor"
            )
        object.__setattr__(self, "inertia", J)

    @classmethod
    def from_principal(cls, ixx: float, iyy: float, izz: float) -> "RigidBody":
        return cls(np.diag([float(ixx), float(iyy), float(izz)]))

    @property
    def inertia_inv(self) -> np.ndarray:
        return np.linalg.inv(self.inertia)

    @property
    def principal_moments(self) -> np.ndarray:
        return np.linalg.eigvalsh(self.inertia)


@dataclass(frozen=True)
class AttitudeState:
    """True attitude and body rate.

    ``q`` is ``q_IB`` (body-to-ECI). ``omega`` is the body rate in body
    coordinates, rad/s.
    """

    q: Quaternion
    omega: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.q, Quaternion):
            raise TypeError(
                "attitude must be a common.Quaternion, not a bare array -- "
                "the convention has to travel with the value"
            )
        w = np.asarray(self.omega, dtype=float).reshape(-1)
        if w.shape != (3,):
            raise ValueError(f"omega must have 3 components, got shape {np.shape(self.omega)}")
        object.__setattr__(self, "omega", w)
        if self.q.frames is None:
            object.__setattr__(self, "q", self.q.with_frames(BODY_TO_ECI))
        elif tuple(self.q.frames) != BODY_TO_ECI:
            raise ValueError(
                f"attitude state must be BODY->ECI, got {self.q.frames[1].name}<-{self.q.frames[0].name}"
            )

    @classmethod
    def at_rest(cls) -> "AttitudeState":
        return cls(Quaternion.identity(BODY_TO_ECI), np.zeros(3))

    def to_array(self) -> np.ndarray:
        """Flat 7-vector ``[qw, qx, qy, qz, wx, wy, wz]`` for the integrator."""
        return np.concatenate((self.q.wxyz, self.omega))

    @classmethod
    def from_array(cls, y) -> "AttitudeState":
        y = np.asarray(y, dtype=float).reshape(7)
        return cls(Quaternion(y[:4], BODY_TO_ECI), y[4:])

    def normalized(self) -> "AttitudeState":
        return AttitudeState(self.q.normalized(), self.omega)

    # --- derived physical quantities ---------------------------------------

    def angular_momentum_body(self, body: RigidBody, wheel_momentum=None) -> np.ndarray:
        """Total angular momentum ``J w + h_w``, in body coordinates."""
        h = body.inertia @ self.omega
        if wheel_momentum is not None:
            h = h + np.asarray(wheel_momentum, dtype=float).reshape(3)
        return h

    def angular_momentum_eci(self, body: RigidBody, wheel_momentum=None) -> np.ndarray:
        """Total angular momentum in ECI. Constant under zero external torque."""
        return self.q.rotate(self.angular_momentum_body(body, wheel_momentum))

    def kinetic_energy(self, body: RigidBody) -> float:
        """Rotational kinetic energy of the body, ``0.5 * w . J w``."""
        return 0.5 * float(self.omega @ body.inertia @ self.omega)

    def rate_magnitude(self) -> float:
        return float(np.linalg.norm(self.omega))


def angular_acceleration(
    body: RigidBody,
    omega,
    torque,
    wheel_momentum=None,
    inertia_inv=None,
) -> np.ndarray:
    """Euler's rotational equation solved for ``wdot``.

    ``wdot = J^-1 (tau - w x (J w + h_w))``

    All arguments are body-frame. ``torque`` is the *total* external plus
    control torque; ``inertia_inv`` may be passed to avoid re-inverting ``J``
    inside an integrator inner loop.
    """
    J = body.inertia
    Jinv = body.inertia_inv if inertia_inv is None else inertia_inv
    w = np.asarray(omega, dtype=float).reshape(3)
    h = J @ w
    if wheel_momentum is not None:
        h = h + np.asarray(wheel_momentum, dtype=float).reshape(3)
    return Jinv @ (np.asarray(torque, dtype=float).reshape(3) - np.cross(w, h))


def _zero_torque(t: float, state: AttitudeState) -> np.ndarray:
    return np.zeros(3)


def state_derivative(
    t: float,
    y: np.ndarray,
    body: RigidBody,
    torque_fn=_zero_torque,
    wheel_momentum_fn=None,
    inertia_inv=None,
) -> np.ndarray:
    """Time derivative of the flat state ``[q, omega]``.

    ``torque_fn(t, state) -> (3,)`` returns the total body-frame torque.
    ``wheel_momentum_fn(t, state) -> (3,)`` returns wheel momentum in body
    coordinates; ``None`` means no wheels.

    The quaternion derivative is *not* renormalised here -- ``qdot`` is not a
    unit quaternion and normalising it would be wrong. Renormalisation happens
    once per completed step, in :func:`rk4_step`.
    """
    state = AttitudeState.from_array(y)
    h_w = None if wheel_momentum_fn is None else wheel_momentum_fn(t, state)
    tau = torque_fn(t, state)
    qdot = 0.5 * (xi_matrix(state.omega) @ state.q.wxyz)
    wdot = angular_acceleration(body, state.omega, tau, h_w, inertia_inv)
    return np.concatenate((qdot, wdot))


def rk4_step(f, t: float, y: np.ndarray, dt: float) -> np.ndarray:
    """One classical RK4 step, with the quaternion renormalised afterwards.

    Renormalisation is a projection back onto the unit sphere. It is a
    first-order-accurate correction of a fourth-order-accurate step, so it does
    not degrade the order of the method -- the norm error it removes is
    ``O(dt^5)`` per step, entirely inside the local truncation error.
    """
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    n = np.linalg.norm(y_next[:4])
    if n == 0.0:
        raise FloatingPointError("quaternion collapsed to zero norm during integration")
    y_next[:4] /= n
    return y_next


@dataclass(frozen=True)
class PropagationHistory:
    """Time histories from :func:`propagate`, plus the conservation diagnostics.

    The conservation channels are not decoration. Every propagation reports
    them so that a run which quietly lost angular momentum cannot be mistaken
    for a run whose controller worked.
    """

    t: np.ndarray
    q: np.ndarray
    omega: np.ndarray
    angular_momentum_eci: np.ndarray
    kinetic_energy: np.ndarray

    @property
    def states(self):
        return [
            AttitudeState(Quaternion(self.q[i], BODY_TO_ECI), self.omega[i])
            for i in range(len(self.t))
        ]

    @property
    def final(self) -> AttitudeState:
        return AttitudeState(Quaternion(self.q[-1], BODY_TO_ECI), self.omega[-1])

    @property
    def momentum_magnitude(self) -> np.ndarray:
        return np.linalg.norm(self.angular_momentum_eci, axis=1)

    def momentum_drift(self) -> float:
        """Relative drift in ``|L|`` over the run. Meaningful only at zero torque."""
        mag = self.momentum_magnitude
        if mag[0] == 0.0:
            return float(np.max(np.abs(mag)))
        return float(np.max(np.abs(mag - mag[0])) / mag[0])

    def momentum_direction_drift(self) -> float:
        """Max angle (rad) the ECI momentum vector wandered. The stronger check.

        ``|L|`` can be conserved while ``L`` rotates, which would still be
        unphysical, so the direction is tested separately.

        The angle goes through ``arctan2(|a x b|, a.b)`` rather than
        ``arccos(a.b)``. For nearly parallel vectors -- which is the entire
        operating regime of this diagnostic -- ``arccos`` loses half the
        available precision and floors out around ``sqrt(eps)``, about
        1.5e-8 rad. A conservation check that cannot resolve below 1.5e-8 rad
        silently passes any drift smaller than that, which defeats the point of
        having it.
        """
        L = self.angular_momentum_eci
        mag = np.linalg.norm(L, axis=1)
        if mag[0] == 0.0:
            return 0.0
        unit = L / mag[:, None]
        reference = unit[0]
        sines = np.linalg.norm(np.cross(unit, reference), axis=1)
        cosines = unit @ reference
        return float(np.max(np.arctan2(sines, cosines)))

    def energy_drift(self) -> float:
        """Relative drift in rotational kinetic energy. Meaningful at zero torque."""
        E = self.kinetic_energy
        if E[0] == 0.0:
            return float(np.max(np.abs(E)))
        return float(np.max(np.abs(E - E[0])) / E[0])

    def max_quaternion_norm_error(self) -> float:
        return float(np.max(np.abs(np.linalg.norm(self.q, axis=1) - 1.0)))


def propagate(
    state: AttitudeState,
    body: RigidBody,
    dt: float,
    n_steps: int,
    torque_fn=_zero_torque,
    wheel_momentum_fn=None,
    t0: float = 0.0,
    store_every: int = 1,
) -> PropagationHistory:
    """Fixed-step RK4 propagation of the true attitude state.

    Parameters
    ----------
    dt:
        Fixed step, seconds. Must be small against the shortest rotational
        period in the problem; a 20 deg/s tumble wants ``dt <= 0.1 s`` or so.
    store_every:
        Keep every n-th sample. Long Monte Carlo runs do not need every step in
        memory, but the propagation itself always runs at full rate.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative")
    if store_every < 1:
        raise ValueError("store_every must be at least 1")

    inertia_inv = body.inertia_inv

    def f(t, y):
        return state_derivative(t, y, body, torque_fn, wheel_momentum_fn, inertia_inv)

    y = state.normalized().to_array()
    t = float(t0)

    n_out = n_steps // store_every + 1
    ts = np.empty(n_out)
    qs = np.empty((n_out, 4))
    ws = np.empty((n_out, 3))
    Ls = np.empty((n_out, 3))
    Es = np.empty(n_out)

    def record(index, t_val, y_val):
        s = AttitudeState.from_array(y_val)
        h_w = None if wheel_momentum_fn is None else wheel_momentum_fn(t_val, s)
        ts[index] = t_val
        qs[index] = s.q.wxyz
        ws[index] = s.omega
        Ls[index] = s.angular_momentum_eci(body, h_w)
        Es[index] = s.kinetic_energy(body)

    record(0, t, y)
    out = 1
    for step in range(1, n_steps + 1):
        y = rk4_step(f, t, y, dt)
        t = float(t0) + step * dt
        if step % store_every == 0 and out < n_out:
            record(out, t, y)
            out += 1

    return PropagationHistory(ts[:out], qs[:out], ws[:out], Ls[:out], Es[:out])
