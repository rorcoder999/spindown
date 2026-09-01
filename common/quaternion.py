"""Hamilton quaternions, scalar first. The one declared attitude convention.

THE CONVENTION
==============

Storage order is **scalar first**: ``[qw, qx, qy, qz]``.

The product is the **Hamilton** product::

    (qw, qv) * (pw, pv) = (qw*pw - qv.pv,  qw*pv + pw*qv + qv x pv)

The attitude state carried through the simulator is **q_IB**: the quaternion
whose rotation operator carries *body* coordinates into *inertial* coordinates::

    v_I = q_IB.rotate(v_B)          equivalently      v_I = q_IB.to_dcm() @ v_B
    v_B = q_IB.unrotate(v_I)                          v_B = q_IB.to_dcm().T @ v_I

Choosing body-to-inertial (rather than the inertial-to-body ``q_BI`` that
Shuster/JPL software usually stores) buys one specific thing: composition runs
in the *same* order as the matrices it represents::

    q_IB = q_IA * q_AB              mirrors           A_IB = A_IA @ A_AB

The classic Hamilton trap -- where the attitude-matrix map reverses composition
order, so ``A(q1 * q2) == A(q2) @ A(q1)`` -- is exactly what this choice avoids.
If you need ``q_BI``, take ``.inverse()`` at the point of use and name the local
variable ``q_BI``. Do not introduce a second convention.

Kinematics, with ``omega`` the body rate expressed in the **body** frame::

    qdot = 0.5 * q_IB * Quaternion([0, *omega])
         = 0.5 * xi_matrix(omega) @ q_IB

where ``xi_matrix`` is the matrix of *right* multiplication by the pure
quaternion ``[0, omega]``. (The spec's ``Omega(w) q`` form is the corresponding
*left*-multiplication matrix and belongs to ``q_BI``; the two differ by the sign
of the skew block. Mixing them gives a spacecraft that tumbles backwards.)

Unit norm drifts under RK4. Renormalise after every integration step.

Sign
----
``q`` and ``-q`` are the same rotation. Nothing here silently canonicalises the
sign -- the controller needs ``sign(qw)`` to avoid unwinding the long way round
and would be broken by a normalisation that discarded it. Use
``shortest_path()`` explicitly where you want the near half of the double cover.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .frames import Frame, FrameMismatch, FrameVector, skew

__all__ = ["Quaternion", "xi_matrix", "omega_matrix"]

_EPS = 1e-12


@dataclass(frozen=True)
class Quaternion:
    """A Hamilton quaternion, scalar first, optionally tagged with its frames.

    Never pass a bare 4-array around the codebase -- construct one of these.
    The type exists so that the convention above cannot be forgotten at a call
    site.

    Parameters
    ----------
    wxyz:
        Four components in ``[w, x, y, z]`` order.
    frames:
        Optional ``(from_frame, to_frame)`` tag. For the attitude state that is
        ``(Frame.BODY, Frame.ECI)``, read as "takes BODY coordinates to ECI".
        When both operands of a product carry tags, the chain is checked;
        untagged quaternions compose without checking so unit tests of pure
        rotation algebra stay readable.
    """

    wxyz: np.ndarray
    frames: tuple | None = field(default=None)

    def __post_init__(self) -> None:
        arr = np.asarray(self.wxyz, dtype=float).reshape(-1)
        if arr.shape != (4,):
            raise ValueError(
                f"Quaternion needs 4 components [w, x, y, z], got shape {np.shape(self.wxyz)}"
            )
        if self.frames is not None:
            if len(self.frames) != 2 or not all(isinstance(f, Frame) for f in self.frames):
                raise TypeError("frames must be a (Frame, Frame) pair or None")
            object.__setattr__(self, "frames", tuple(self.frames))
        object.__setattr__(self, "wxyz", arr)

    # --- construction -------------------------------------------------------

    @classmethod
    def identity(cls, frames=None) -> "Quaternion":
        return cls(np.array([1.0, 0.0, 0.0, 0.0]), frames)

    @classmethod
    def from_axis_angle(cls, axis, angle: float, frames=None) -> "Quaternion":
        """Rotation of ``angle`` radians about ``axis``, right-hand rule.

        With the body-to-inertial reading, this is the attitude of a body whose
        axes have been rotated by ``+angle`` about ``axis`` from the reference.
        """
        axis = np.asarray(axis, dtype=float).reshape(3)
        n = np.linalg.norm(axis)
        if n < _EPS:
            raise ValueError("rotation axis must be non-zero")
        half = 0.5 * float(angle)
        return cls(np.concatenate(([np.cos(half)], (axis / n) * np.sin(half))), frames)

    @classmethod
    def from_rotation_vector(cls, rotvec, frames=None) -> "Quaternion":
        """Exponential map of a rotation vector (axis * angle), safe near zero."""
        rotvec = np.asarray(rotvec, dtype=float).reshape(3)
        angle = float(np.linalg.norm(rotvec))
        if angle < 1e-8:
            # Second-order series; exact to well past double precision here.
            return cls(np.concatenate(([1.0 - angle * angle / 8.0], 0.5 * rotvec)), frames).normalized()
        return cls.from_axis_angle(rotvec / angle, angle, frames)

    @classmethod
    def from_dcm(cls, dcm, frames=None) -> "Quaternion":
        """From a rotation matrix ``R`` with ``v_to = R @ v_from``.

        Uses Shepperd's method: pick the largest of the four candidate divisors
        so the extraction stays conditioned at every attitude. The naive
        ``w = sqrt(1 + trace)/2`` route loses all precision near 180 degrees.
        """
        R = np.asarray(dcm, dtype=float).reshape(3, 3)
        t = np.trace(R)
        candidates = np.array([t, R[0, 0], R[1, 1], R[2, 2]])
        best = int(np.argmax(candidates))

        if best == 0:
            s = np.sqrt(1.0 + t) * 2.0
            q = np.array(
                [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
            )
        elif best == 1:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            q = np.array(
                [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
            )
        elif best == 2:
            s = np.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2]) * 2.0
            q = np.array(
                [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
            )
        else:
            s = np.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2]) * 2.0
            q = np.array(
                [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
            )
        return cls(q, frames).normalized()

    @classmethod
    def from_euler_zyx(cls, yaw: float, pitch: float, roll: float, frames=None) -> "Quaternion":
        """Aerospace 3-2-1 sequence, returning the body-to-reference quaternion.

        ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``, i.e. the intrinsic yaw-then-
        pitch-then-roll sequence that takes reference axes onto body axes, read
        as a body-to-reference coordinate transformation.
        """
        return (
            cls.from_axis_angle([0.0, 0.0, 1.0], yaw)
            * cls.from_axis_angle([0.0, 1.0, 0.0], pitch)
            * cls.from_axis_angle([1.0, 0.0, 0.0], roll)
        ).with_frames(frames)

    # --- access -------------------------------------------------------------

    @property
    def w(self) -> float:
        return float(self.wxyz[0])

    @property
    def x(self) -> float:
        return float(self.wxyz[1])

    @property
    def y(self) -> float:
        return float(self.wxyz[2])

    @property
    def z(self) -> float:
        return float(self.wxyz[3])

    @property
    def scalar(self) -> float:
        return float(self.wxyz[0])

    @property
    def vec(self) -> np.ndarray:
        """The vector part ``[qx, qy, qz]``."""
        return self.wxyz[1:]

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.wxyz))

    def with_frames(self, frames) -> "Quaternion":
        return Quaternion(self.wxyz, frames)

    # --- algebra ------------------------------------------------------------

    def normalized(self) -> "Quaternion":
        n = self.norm
        if n < _EPS:
            raise ZeroDivisionError("cannot normalise a zero quaternion")
        return Quaternion(self.wxyz / n, self.frames)

    def conjugate(self) -> "Quaternion":
        flipped = None if self.frames is None else (self.frames[1], self.frames[0])
        return Quaternion(np.concatenate(([self.w], -self.vec)), flipped)

    def inverse(self) -> "Quaternion":
        """Inverse rotation. For a unit quaternion this is the conjugate."""
        n2 = float(np.dot(self.wxyz, self.wxyz))
        if n2 < _EPS:
            raise ZeroDivisionError("cannot invert a zero quaternion")
        c = self.conjugate()
        return Quaternion(c.wxyz / n2, c.frames)

    def shortest_path(self) -> "Quaternion":
        """The representative with ``w >= 0`` -- the near half of the double cover.

        Call this explicitly where you mean it (error quaternions, slew
        commands). It is never applied silently.
        """
        return self if self.w >= 0.0 else Quaternion(-self.wxyz, self.frames)

    def _chain_frames(self, other: "Quaternion"):
        if self.frames is None or other.frames is None:
            return None
        if self.frames[0] is not other.frames[1]:
            raise FrameMismatch(
                f"cannot compose {self.frames[1].name}<-{self.frames[0].name} with "
                f"{other.frames[1].name}<-{other.frames[0].name}: "
                f"inner frames {self.frames[0].name} and {other.frames[1].name} differ"
            )
        return (other.frames[0], self.frames[1])

    def __mul__(self, other: "Quaternion") -> "Quaternion":
        """Hamilton product. ``(q * p).rotate(v) == q.rotate(p.rotate(v))``."""
        if not isinstance(other, Quaternion):
            return NotImplemented
        qw, qv = self.w, self.vec
        pw, pv = other.w, other.vec
        return Quaternion(
            np.concatenate(([qw * pw - float(np.dot(qv, pv))], qw * pv + pw * qv + np.cross(qv, pv))),
            self._chain_frames(other),
        )

    # --- rotation -----------------------------------------------------------

    def to_dcm(self) -> np.ndarray:
        """Rotation matrix ``R`` with ``v_to = R @ v_from``.

        For the attitude state ``q_IB`` this is ``A_IB``: ``v_ECI = A_IB @ v_body``.
        """
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )

    def rotate(self, v):
        """Apply the rotation: ``from_frame`` components in, ``to_frame`` out.

        Accepts a bare 3-array or a ``FrameVector``; a tagged input against a
        tagged quaternion is checked and the result carries the output tag.
        """
        if isinstance(v, FrameVector):
            if self.frames is not None and v.frame is not self.frames[0]:
                raise FrameMismatch(
                    f"quaternion expects a {self.frames[0].name} vector, got {v.frame.name}"
                )
            out = self.to_dcm() @ v.xyz
            return FrameVector(out, self.frames[1] if self.frames else v.frame)
        return self.to_dcm() @ np.asarray(v, dtype=float).reshape(3)

    def unrotate(self, v):
        """Apply the inverse rotation: ``to_frame`` components in, ``from_frame`` out."""
        if isinstance(v, FrameVector):
            if self.frames is not None and v.frame is not self.frames[1]:
                raise FrameMismatch(
                    f"quaternion expects a {self.frames[1].name} vector, got {v.frame.name}"
                )
            out = self.to_dcm().T @ v.xyz
            return FrameVector(out, self.frames[0] if self.frames else v.frame)
        return self.to_dcm().T @ np.asarray(v, dtype=float).reshape(3)

    # --- conversions out ----------------------------------------------------

    def to_axis_angle(self):
        """``(axis, angle)`` with ``angle`` in ``[0, pi]``. Axis is arbitrary at zero."""
        q = self.normalized().shortest_path()
        vn = float(np.linalg.norm(q.vec))
        angle = 2.0 * float(np.arctan2(vn, q.w))
        if vn < _EPS:
            return np.array([0.0, 0.0, 1.0]), 0.0
        return q.vec / vn, angle

    def to_rotation_vector(self) -> np.ndarray:
        """Logarithmic map: ``axis * angle``, the inverse of ``from_rotation_vector``."""
        axis, angle = self.to_axis_angle()
        return axis * angle

    def to_euler_zyx(self):
        """``(yaw, pitch, roll)`` for the 3-2-1 sequence. Radians.

        Degenerate (gimbal-locked) at ``pitch = +/- pi/2``, where yaw and roll
        are not separately defined; roll is set to zero there and the whole
        rotation is loaded into yaw. Euler angles are a display convenience --
        nothing in the dynamics or estimator goes through them.
        """
        R = self.to_dcm()
        sin_pitch = -R[2, 0]
        if abs(sin_pitch) > 1.0 - 1e-10:
            pitch = float(np.sign(sin_pitch) * np.pi / 2.0)
            yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
            roll = 0.0
            return yaw, pitch, roll
        pitch = float(np.arcsin(sin_pitch))
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return yaw, pitch, roll

    # --- comparison ---------------------------------------------------------

    def angle_to(self, other: "Quaternion") -> float:
        """Geodesic angle between two attitudes, in ``[0, pi]``.

        Sign-insensitive: ``q`` and ``-q`` are the same attitude, so this is the
        right primitive for a pointing-error metric.
        """
        return _geodesic_angle(self.normalized().wxyz, other.normalized().wxyz)

    def is_close(self, other: "Quaternion", atol: float = 1e-10) -> bool:
        """True when the two represent the same attitude, ignoring overall sign."""
        return self.angle_to(other) <= atol

    def __repr__(self) -> str:
        w, x, y, z = self.wxyz
        tag = ""
        if self.frames is not None:
            tag = f", {self.frames[1].name}<-{self.frames[0].name}"
        return f"Quaternion([{w:.9g}, {x:.9g}, {y:.9g}, {z:.9g}]{tag})"


def _geodesic_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two unit quaternions, sign-insensitive and stable near zero.

    The relative rotation is ``a^-1 * b`` and its angle is ``2*arccos(|<a, b>|)``.
    Taken literally that expression loses roughly half the available precision
    as the two attitudes approach each other, which is precisely the regime a
    pointing-error metric spends its life in. So near alignment we go through
    the chord length instead: aligning the signs, ``|a - b| = 2 sin(theta/4)``,
    which is well conditioned exactly where arccos is not.
    """
    d = float(np.dot(a, b))
    if d < 0.0:
        b = -b
        d = -d
    if d > 0.9:
        chord = float(np.linalg.norm(a - b))
        return 4.0 * float(np.arcsin(min(1.0, 0.5 * chord)))
    return 2.0 * float(np.arccos(min(1.0, d)))


def xi_matrix(omega) -> np.ndarray:
    """Right-multiplication matrix of the pure quaternion ``[0, omega]``.

    ``xi_matrix(w) @ q.wxyz`` equals ``(q * Quaternion([0, *w])).wxyz``, so the
    kinematics of the body-to-inertial state are ``qdot = 0.5 * xi_matrix(w) @ q``.
    """
    w = np.asarray(omega, dtype=float).reshape(3)
    M = np.zeros((4, 4))
    M[0, 1:] = -w
    M[1:, 0] = w
    M[1:, 1:] = -skew(w)
    return M


def omega_matrix(omega) -> np.ndarray:
    """Left-multiplication matrix of ``[0, omega]`` -- the ``q_BI`` kinematics.

    Provided for reading code written against the other convention and for the
    test that pins the two apart. SPINDOWN's state uses :func:`xi_matrix`.
    """
    w = np.asarray(omega, dtype=float).reshape(3)
    M = np.zeros((4, 4))
    M[0, 1:] = -w
    M[1:, 0] = w
    M[1:, 1:] = skew(w)
    return M
