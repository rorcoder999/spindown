"""Frame tags and frame-tagged vectors.

Every vector in SPINDOWN carries an explicit frame. Silent frame confusion is
the second most productive source of attitude bugs after quaternion convention
confusion, and it is entirely preventable at the cost of a wrapper type.

This module is convention-only: no physics, no state, no I/O. It imports
nothing from the project, which is what makes it safe for both ``truth/`` and
``flight/`` to depend on.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Frame(Enum):
    """The reference frames used across the simulator.

    ECI
        Earth-centred inertial (J2000/GCRF for our purposes). The frame in
        which the rotational equations of motion are written and in which
        reference vectors are expressed for attitude determination.
    ECEF
        Earth-centred Earth-fixed. IGRF's natural home once the local field
        has been rotated out of NED.
    NED
        Local north-east-down at a geodetic position. IGRF returns the field
        here. It is a *local* frame: a NED vector is meaningless without the
        position it was evaluated at.
    BODY
        Spacecraft body frame. Sensors measure here, actuators act here.
    LVLH
        Local-vertical local-horizontal (orbit frame). Nadir pointing is
        defined against it.
    """

    ECI = "ECI"
    ECEF = "ECEF"
    NED = "NED"
    BODY = "BODY"
    LVLH = "LVLH"

    def __repr__(self) -> str:
        return f"Frame.{self.name}"


class FrameMismatch(TypeError):
    """Raised when an operation would silently mix two different frames."""


@dataclass(frozen=True)
class FrameVector:
    """A 3-vector that knows which frame its components are expressed in.

    Arithmetic between two ``FrameVector`` instances requires matching frames;
    the alternative is a bug that produces plausible numbers and wrong answers.

    Units are SI throughout. This type deliberately does not track units --
    frames are the failure mode worth spending a type on.
    """

    xyz: np.ndarray
    frame: Frame

    def __post_init__(self) -> None:
        arr = np.asarray(self.xyz, dtype=float).reshape(-1)
        if arr.shape != (3,):
            raise ValueError(f"FrameVector needs 3 components, got shape {np.shape(self.xyz)}")
        if not isinstance(self.frame, Frame):
            raise TypeError(f"frame must be a Frame, got {type(self.frame).__name__}")
        object.__setattr__(self, "xyz", arr)

    # --- construction -------------------------------------------------------

    @classmethod
    def zeros(cls, frame: Frame) -> "FrameVector":
        return cls(np.zeros(3), frame)

    # --- access -------------------------------------------------------------

    def __array__(self, dtype=None, copy=None):
        # Lets numpy consume a FrameVector directly. Deliberate: the tag is a
        # guard at the boundaries, not a cage around every dot product.
        arr = self.xyz if dtype is None else self.xyz.astype(dtype)
        return arr.copy() if copy else arr

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.xyz))

    def unit(self) -> "FrameVector":
        n = self.norm
        if n == 0.0:
            raise ZeroDivisionError("cannot take the unit vector of a zero vector")
        return FrameVector(self.xyz / n, self.frame)

    def _require_same_frame(self, other: "FrameVector", op: str) -> None:
        if self.frame is not other.frame:
            raise FrameMismatch(
                f"cannot {op} a {self.frame.name} vector and a {other.frame.name} vector"
            )

    # --- arithmetic ---------------------------------------------------------

    def __add__(self, other: "FrameVector") -> "FrameVector":
        self._require_same_frame(other, "add")
        return FrameVector(self.xyz + other.xyz, self.frame)

    def __sub__(self, other: "FrameVector") -> "FrameVector":
        self._require_same_frame(other, "subtract")
        return FrameVector(self.xyz - other.xyz, self.frame)

    def __neg__(self) -> "FrameVector":
        return FrameVector(-self.xyz, self.frame)

    def __mul__(self, scalar: float) -> "FrameVector":
        return FrameVector(self.xyz * float(scalar), self.frame)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> "FrameVector":
        return FrameVector(self.xyz / float(scalar), self.frame)

    def dot(self, other: "FrameVector") -> float:
        self._require_same_frame(other, "dot")
        return float(np.dot(self.xyz, other.xyz))

    def cross(self, other: "FrameVector") -> "FrameVector":
        self._require_same_frame(other, "cross")
        return FrameVector(np.cross(self.xyz, other.xyz), self.frame)

    def angle_to(self, other: "FrameVector") -> float:
        """Angle between two vectors in radians, numerically safe near 0 and pi."""
        self._require_same_frame(other, "measure the angle between")
        a, b = self.xyz, other.xyz
        return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))

    def __repr__(self) -> str:
        x, y, z = self.xyz
        return f"FrameVector([{x:.6g}, {y:.6g}, {z:.6g}], {self.frame!r})"


def skew(v) -> np.ndarray:
    """Cross-product matrix: ``skew(a) @ b == cross(a, b)``."""
    x, y, z = np.asarray(v, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
