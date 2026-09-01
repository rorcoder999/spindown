"""Dynamics core tests: conservation, analytic cases, integrator order.

Per CLAUDE.md rule 7 these are foundational. The conservation tests are the
only thing standing between "the integrator is correct" and "the integrator
produces plausible-looking numbers", and everything downstream -- detumble
time, pointing error, filter consistency -- is meaningless if they are red.
"""

from __future__ import annotations

import numpy as np
import pytest

from common.frames import Frame
from common.quaternion import Quaternion
from truth.dynamics import (
    AttitudeState,
    RigidBody,
    angular_acceleration,
    propagate,
    rk4_step,
    state_derivative,
)

DEG = np.pi / 180.0

#: A representative 3U CubeSat, ~4 kg, deliberately NOT principal-axis aligned.
#: Products of inertia are the normal case for a real CubeSat and any code that
#: quietly assumes a diagonal J must fail against this.
THREE_U = RigidBody(
    np.array(
        [
            [0.0340, 0.0021, -0.0013],
            [0.0021, 0.0335, 0.0009],
            [-0.0013, 0.0009, 0.0064],
        ]
    )
)


def tumbling_state(rate_deg_s=(15.0, -9.0, 6.0)):
    q = Quaternion.from_euler_zyx(0.6, -0.35, 1.2, (Frame.BODY, Frame.ECI))
    return AttitudeState(q, np.array(rate_deg_s) * DEG)


# --- RigidBody validation ---------------------------------------------------


def test_inertia_must_be_symmetric():
    J = np.eye(3) * 0.03
    J[0, 1] = 0.001
    with pytest.raises(ValueError, match="symmetric"):
        RigidBody(J)


def test_inertia_must_be_positive_definite():
    with pytest.raises(ValueError, match="positive definite"):
        RigidBody(np.diag([0.03, 0.03, -0.01]))


def test_inertia_must_satisfy_the_triangle_inequality():
    """Easy to violate by accident when dispersing inertia in a Monte Carlo run,
    and it produces a body that no amount of mass can be arranged into."""
    with pytest.raises(ValueError, match="triangle inequality"):
        RigidBody(np.diag([0.01, 0.01, 0.05]))


def test_a_general_products_of_inertia_tensor_is_accepted():
    assert THREE_U.principal_moments.min() > 0.0
    assert THREE_U.inertia_inv @ THREE_U.inertia == pytest.approx(np.eye(3), abs=1e-12)


# --- state plumbing ---------------------------------------------------------


def test_attitude_state_rejects_a_bare_quaternion_array():
    """CLAUDE.md rule 2: the convention has to travel with the value."""
    with pytest.raises(TypeError, match="bare array"):
        AttitudeState([1.0, 0.0, 0.0, 0.0], np.zeros(3))


def test_attitude_state_rejects_the_wrong_frame_tag():
    with pytest.raises(ValueError, match="BODY->ECI"):
        AttitudeState(Quaternion.identity((Frame.NED, Frame.ECEF)), np.zeros(3))


def test_attitude_state_array_round_trip():
    s = tumbling_state()
    back = AttitudeState.from_array(s.to_array())
    assert back.q.angle_to(s.q) == pytest.approx(0.0, abs=1e-15)
    assert back.omega == pytest.approx(s.omega)
    assert back.q.frames == (Frame.BODY, Frame.ECI)


# --- Euler's equation --------------------------------------------------------


def test_euler_equation_matches_the_hand_written_form():
    w = np.array([0.1, -0.2, 0.05])
    h_w = np.array([1e-4, 0.0, -2e-4])
    tau = np.array([1e-5, 2e-5, -3e-6])
    expected = np.linalg.solve(
        THREE_U.inertia, tau - np.cross(w, THREE_U.inertia @ w + h_w)
    )
    assert angular_acceleration(THREE_U, w, tau, h_w) == pytest.approx(expected, abs=1e-18)


def test_wheel_momentum_produces_gyroscopic_coupling():
    """With a spinning wheel and zero body rate, a torque about one axis must
    still leave the cross-coupling term at zero -- but a body rate across a
    wheel must produce a torque perpendicular to both."""
    w = np.array([0.0, 0.0, 0.0])
    h_w = np.array([0.0, 0.0, 1e-3])
    assert angular_acceleration(THREE_U, w, np.zeros(3), h_w) == pytest.approx(np.zeros(3))

    w = np.array([0.1, 0.0, 0.0])
    coupled = angular_acceleration(THREE_U, w, np.zeros(3), h_w)
    uncoupled = angular_acceleration(THREE_U, w, np.zeros(3), None)
    # cross(w, h_w) = cross(x, z) * 0.1 * 1e-3 = -y * 1e-4, entering with a minus.
    delta = THREE_U.inertia @ (coupled - uncoupled)
    assert delta == pytest.approx(-np.cross(w, h_w), abs=1e-18)
    assert delta[1] > 0.0


# --- Tier 1 validation: conservation ----------------------------------------


def test_zero_torque_conserves_momentum_and_energy_over_10000_steps():
    """CLAUDE.md rule 7. Ten thousand steps of a fast tumble on a body with
    products of inertia. Angular momentum is checked in magnitude *and*
    direction: |L| can be conserved while L rotates, which would still be
    unphysical.

    Tolerances are set roughly an order of magnitude above the measured drift
    at this step size (|L| 7e-11, direction 3e-9, energy 1e-10). They are not
    arbitrary: the drift is pure RK4 truncation and scales as dt^4, verified in
    test_conservation_error_is_fourth_order_in_step_size below. Any structural
    defect -- a sign error in the cross product, a missing wheel term, the
    wrong kinematics matrix -- produces drift many orders of magnitude larger
    than this, so the tolerance does not need to be tight to have teeth.
    """
    history = propagate(tumbling_state(), THREE_U, dt=0.05, n_steps=10_000)

    assert history.momentum_drift() < 1e-9
    assert history.momentum_direction_drift() < 1e-8
    assert history.energy_drift() < 1e-9
    assert history.max_quaternion_norm_error() < 1e-14


def test_conservation_error_is_fourth_order_in_step_size():
    """The drift must be truncation error, not a leak.

    This is what licenses the tolerances above. Truncation error falls as dt^4
    and can be bought down arbitrarily; a structural error in the equations of
    motion would show up as drift that barely moves when the step is refined.
    """
    duration = 200.0
    drifts = []
    for dt in (0.1, 0.05, 0.025):
        history = propagate(
            tumbling_state(), THREE_U, dt=dt, n_steps=int(duration / dt), store_every=50
        )
        drifts.append(history.momentum_direction_drift())

    for coarse, fine in zip(drifts, drifts[1:]):
        ratio = coarse / fine
        assert 10.0 < ratio < 24.0, f"drift fell by {ratio:.1f}x per halving, expected ~16x"


def test_conservation_holds_with_a_constant_wheel_momentum():
    """d/dt (0.5 w.Jw) = -w . (w x h_w) = 0, so body kinetic energy is conserved
    even with wheels spinning, and total |J w + h_w| is conserved too."""
    h_w = np.array([2.0e-4, -1.0e-4, 3.0e-4])
    history = propagate(
        tumbling_state(),
        THREE_U,
        dt=0.05,
        n_steps=4_000,
        wheel_momentum_fn=lambda t, s: h_w,
    )
    assert history.momentum_drift() < 1e-9
    assert history.momentum_direction_drift() < 1e-8
    assert history.energy_drift() < 1e-9


def test_conservation_error_grows_no_faster_than_linearly_in_time():
    """A short run can hide a slow leak, so compare a run against one ten times
    longer.

    RK4 is not symplectic, so some growth with time is expected and honest --
    the claim being tested is that it is at worst linear, not exponential, and
    that it is still physically negligible after nearly an hour of sim time.
    Measured growth for a 10x longer run is about 9x, i.e. very slightly
    sub-linear.
    """
    short = propagate(tumbling_state(), THREE_U, dt=0.05, n_steps=5_000, store_every=5)
    long = propagate(tumbling_state(), THREE_U, dt=0.05, n_steps=50_000, store_every=50)

    assert long.momentum_drift() < 1e-8
    assert long.energy_drift() < 1e-8
    assert long.momentum_drift() / short.momentum_drift() < 15.0
    assert long.energy_drift() / short.energy_drift() < 15.0


def test_a_body_at_rest_stays_at_rest():
    history = propagate(AttitudeState.at_rest(), THREE_U, dt=0.1, n_steps=1_000)
    assert history.omega == pytest.approx(np.zeros((len(history.t), 3)), abs=1e-18)
    assert history.final.q.angle_to(Quaternion.identity()) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_spin_about_a_principal_axis_is_a_pure_constant_rate_spin(axis):
    """On a principal-axis-aligned body, a spin about a principal axis produces
    no cross-coupling: the rate is constant and the attitude is a uniform
    rotation about that axis."""
    body = RigidBody.from_principal(0.034, 0.030, 0.0064)
    omega = np.zeros(3)
    omega[axis] = 0.3
    history = propagate(AttitudeState(Quaternion.identity(), omega), body, 0.02, 5_000)

    assert history.omega == pytest.approx(np.tile(omega, (len(history.t), 1)), abs=1e-14)
    # 30 radians of accumulated rotation over 5000 steps; the residual is
    # round-off, about 1e-12 in relative phase.
    expected = Quaternion.from_axis_angle(np.eye(3)[axis], 0.3 * history.t[-1])
    assert history.final.q.angle_to(expected) == pytest.approx(0.0, abs=1e-9)


# --- Tier 1 validation: analytic torque-free motion --------------------------


def test_axisymmetric_body_precesses_at_the_analytic_rate():
    """Torque-free axisymmetric body, J = diag(Jt, Jt, Ja).

    Euler's equations reduce to a rigid rotation of the transverse rate vector
    in the body frame:

        wdot_x = -lam * w_y,   wdot_y = +lam * w_x,   lam = w_z (Ja - Jt) / Jt

    so (w_x, w_y) traces a circle at rate lam with constant magnitude, and w_z
    is constant. This is the standard closed-form check on the integrator.
    """
    Jt, Ja = 0.020, 0.030
    body = RigidBody.from_principal(Jt, Jt, Ja)
    wz = 0.5
    w_perp = 0.12
    lam = wz * (Ja - Jt) / Jt  # = 0.25 rad/s

    state = AttitudeState(Quaternion.identity(), np.array([w_perp, 0.0, wz]))
    history = propagate(state, body, dt=0.005, n_steps=40_000)  # 200 s, ~8 cycles

    assert history.omega[:, 2] == pytest.approx(np.full(len(history.t), wz), abs=1e-14)
    transverse = np.linalg.norm(history.omega[:, :2], axis=1)
    assert transverse == pytest.approx(np.full(len(history.t), w_perp), abs=1e-12)

    phase = np.unwrap(np.arctan2(history.omega[:, 1], history.omega[:, 0]))
    slope = np.polyfit(history.t, phase, 1)[0]
    assert slope == pytest.approx(lam, rel=1e-9)
    assert phase[0] == pytest.approx(0.0, abs=1e-12)


def test_precession_reverses_for_an_oblate_body():
    """Sign check on the analytic rate: Ja < Jt must reverse the precession."""
    Jt, Ja = 0.030, 0.020
    body = RigidBody.from_principal(Jt, Jt, Ja)
    wz = 0.5
    lam = wz * (Ja - Jt) / Jt
    assert lam < 0.0

    state = AttitudeState(Quaternion.identity(), np.array([0.12, 0.0, wz]))
    history = propagate(state, body, dt=0.005, n_steps=20_000)
    phase = np.unwrap(np.arctan2(history.omega[:, 1], history.omega[:, 0]))
    assert np.polyfit(history.t, phase, 1)[0] == pytest.approx(lam, rel=1e-9)


def test_intermediate_axis_instability_appears():
    """The Dzhanibekov effect. A spin about the intermediate principal axis is
    unstable, so a tiny perturbation must grow into a full flip. A propagator
    that damps it is wrong, and so is one that never lets it start."""
    body = RigidBody.from_principal(0.010, 0.020, 0.030)
    state = AttitudeState(Quaternion.identity(), np.array([1e-4, 1.0, 1e-4]))
    history = propagate(state, body, dt=0.002, n_steps=60_000, store_every=10)

    assert np.min(history.omega[:, 1]) < -0.9, "intermediate axis spin never flipped"
    assert history.momentum_drift() < 1e-11
    assert history.energy_drift() < 1e-11


# --- integrator quality ------------------------------------------------------


def test_rk4_is_fourth_order():
    """Halving the step must cut the error by roughly 16. Post-step
    renormalisation is a projection whose per-step effect is O(dt^5), so it must
    not degrade the observed order."""
    duration = 20.0
    reference = propagate(tumbling_state(), THREE_U, dt=duration / 32_000, n_steps=32_000).final

    errors = []
    for n in (500, 1_000):
        final = propagate(tumbling_state(), THREE_U, dt=duration / n, n_steps=n).final
        errors.append(final.q.angle_to(reference.q) + np.linalg.norm(final.omega - reference.omega))

    assert errors[1] < errors[0]
    ratio = errors[0] / errors[1]
    assert 12.0 < ratio < 20.0, f"observed convergence ratio {ratio:.2f}, expected ~16"


def test_renormalisation_repairs_a_perturbed_quaternion_norm():
    def f(t, y):
        return state_derivative(t, y, THREE_U)

    y = tumbling_state().to_array()
    y[:4] *= 1.05  # inject 5% norm error
    y = rk4_step(f, 0.0, y, 0.01)
    assert np.linalg.norm(y[:4]) == pytest.approx(1.0, abs=1e-15)


def test_a_collapsed_quaternion_raises_rather_than_producing_nonsense():
    def f(t, y):
        return np.zeros(7)

    with pytest.raises(FloatingPointError):
        rk4_step(f, 0.0, np.zeros(7), 0.01)


# --- torque response ---------------------------------------------------------


def test_a_constant_body_torque_changes_momentum_by_the_impulse():
    """Not a conservation test but its complement: with a torque applied, the
    momentum must change by exactly the applied impulse. A propagator can pass
    conservation by ignoring the torque input entirely."""
    tau_body = np.array([1.0e-6, -4.0e-7, 2.0e-7])
    # Held at rest so the body frame and ECI stay aligned and the impulse is
    # unambiguous; with rotation the impulse would need integrating in ECI.
    body = RigidBody.from_principal(0.03, 0.03, 0.03)
    state = AttitudeState(Quaternion.identity(), np.zeros(3))
    duration = 100.0
    history = propagate(
        state, body, dt=0.01, n_steps=int(duration / 0.01), torque_fn=lambda t, s: tau_body
    )
    delta_L = history.angular_momentum_eci[-1] - history.angular_momentum_eci[0]
    assert delta_L == pytest.approx(tau_body * duration, rel=1e-6)


def test_torque_fn_receives_the_current_state_not_the_initial_one():
    seen = []

    def torque_fn(t, s):
        seen.append((t, float(s.omega[2])))
        return np.zeros(3)

    propagate(tumbling_state(), THREE_U, dt=0.05, n_steps=10, torque_fn=torque_fn)
    times = [t for t, _ in seen]
    assert max(times) > 0.4
    assert len({round(w, 12) for _, w in seen}) > 1, "torque_fn saw a frozen state"


# --- history plumbing --------------------------------------------------------


def test_store_every_subsamples_without_changing_the_integration():
    full = propagate(tumbling_state(), THREE_U, dt=0.05, n_steps=1_000)
    sparse = propagate(tumbling_state(), THREE_U, dt=0.05, n_steps=1_000, store_every=100)
    assert len(sparse.t) == 11
    assert sparse.t[-1] == pytest.approx(full.t[-1])
    assert sparse.omega[-1] == pytest.approx(full.omega[-1], abs=1e-15)
    assert sparse.q[-1] == pytest.approx(full.q[-1], abs=1e-15)


def test_propagate_rejects_nonsense_arguments():
    s = tumbling_state()
    with pytest.raises(ValueError):
        propagate(s, THREE_U, dt=0.0, n_steps=10)
    with pytest.raises(ValueError):
        propagate(s, THREE_U, dt=0.1, n_steps=-1)
    with pytest.raises(ValueError):
        propagate(s, THREE_U, dt=0.1, n_steps=10, store_every=0)


def test_t0_offsets_the_time_base():
    history = propagate(tumbling_state(), THREE_U, dt=0.1, n_steps=10, t0=1234.0)
    assert history.t[0] == pytest.approx(1234.0)
    assert history.t[-1] == pytest.approx(1235.0)
