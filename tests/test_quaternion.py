"""Convention tests. These pin down the thing that silently breaks everything.

Hamilton vs JPL, scalar-first vs scalar-last, body-to-inertial vs
inertial-to-body, and left- vs right-multiplication kinematics are four binary
choices that are all in wide use and none of which announce themselves when
they are wrong. A sim built on a mistaken combination runs happily and produces
a spacecraft that tumbles the wrong way.

Every assertion here is worked out by hand from the convention declared in
common/quaternion.py, not read off the implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

from common.frames import Frame, FrameMismatch, FrameVector, skew
from common.quaternion import Quaternion, omega_matrix, xi_matrix

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
HALF_PI = np.pi / 2.0


# --- storage order ----------------------------------------------------------


def test_storage_is_scalar_first():
    q = Quaternion.from_axis_angle(Z, HALF_PI)
    assert q.wxyz[0] == pytest.approx(np.cos(np.pi / 4))
    assert q.w == pytest.approx(np.cos(np.pi / 4))
    assert q.vec == pytest.approx([0.0, 0.0, np.sin(np.pi / 4)])


def test_bare_arrays_of_the_wrong_length_are_rejected():
    with pytest.raises(ValueError):
        Quaternion([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        Quaternion(np.eye(4))


# --- hand-worked 90 degree rotations about each axis ------------------------
# With q_IB (body-to-inertial), a +90 deg rotation about Z carries the body x
# axis onto the inertial y axis: x -> y -> -x, and z is unchanged.


@pytest.mark.parametrize(
    "axis, v_in, v_out, label",
    [
        (Z, X, Y, "+90 about Z takes x to y"),
        (Z, Y, -X, "+90 about Z takes y to -x"),
        (Z, Z, Z, "+90 about Z leaves z alone"),
        (X, Y, Z, "+90 about X takes y to z"),
        (X, Z, -Y, "+90 about X takes z to -y"),
        (X, X, X, "+90 about X leaves x alone"),
        (Y, Z, X, "+90 about Y takes z to x"),
        (Y, X, -Z, "+90 about Y takes x to -z"),
        (Y, Y, Y, "+90 about Y leaves y alone"),
    ],
)
def test_rotation_direction_hand_worked(axis, v_in, v_out, label):
    q = Quaternion.from_axis_angle(axis, HALF_PI)
    assert q.rotate(v_in) == pytest.approx(v_out, abs=1e-12), label
    # to_dcm must agree with rotate, or the two paths through the code disagree.
    assert q.to_dcm() @ v_in == pytest.approx(v_out, abs=1e-12), label


def test_unrotate_is_the_inverse_direction():
    q = Quaternion.from_axis_angle(Z, HALF_PI)
    assert q.unrotate(Y) == pytest.approx(X, abs=1e-12)
    v = np.array([0.3, -1.7, 2.2])
    assert q.unrotate(q.rotate(v)) == pytest.approx(v, abs=1e-12)


def test_dcm_of_90_about_z_is_the_hand_written_matrix():
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert Quaternion.from_axis_angle(Z, HALF_PI).to_dcm() == pytest.approx(expected, abs=1e-12)


# --- composition order ------------------------------------------------------


def test_composition_applies_the_right_operand_first():
    """(q * p).rotate(v) == q.rotate(p.rotate(v)).

    This is the assertion that separates this codebase from a JPL-convention
    one, where the attitude-matrix map reverses composition order.
    """
    q = Quaternion.from_axis_angle(Z, HALF_PI)
    p = Quaternion.from_axis_angle(X, HALF_PI)
    v = np.array([0.4, -0.9, 1.3])
    assert (q * p).rotate(v) == pytest.approx(q.rotate(p.rotate(v)), abs=1e-12)


def test_composition_hand_worked_two_rotations():
    """Rz(90) then Ry(90) applied to x-hat, worked out by hand.

    q * p applies p first. p = Ry(90) sends x -> -z. Then q = Rz(90) leaves
    -z alone. So the composite sends x -> -z.
    """
    q = Quaternion.from_axis_angle(Z, HALF_PI)
    p = Quaternion.from_axis_angle(Y, HALF_PI)
    assert (q * p).rotate(X) == pytest.approx(-Z, abs=1e-12)
    # And the reverse order is genuinely different: q first sends x -> y, then
    # p = Ry(90) leaves y alone.
    assert (p * q).rotate(X) == pytest.approx(Y, abs=1e-12)


def test_composition_matches_matrix_multiplication_order():
    q = Quaternion.from_axis_angle([1.0, 2.0, -0.5], 0.7)
    p = Quaternion.from_axis_angle([-0.3, 1.0, 0.2], -1.1)
    assert (q * p).to_dcm() == pytest.approx(q.to_dcm() @ p.to_dcm(), abs=1e-12)


def test_hamilton_product_is_not_commutative():
    q = Quaternion.from_axis_angle(Z, HALF_PI)
    p = Quaternion.from_axis_angle(X, HALF_PI)
    assert not np.allclose((q * p).wxyz, (p * q).wxyz)


def test_hamilton_product_matches_the_explicit_formula():
    a = Quaternion([0.3, -0.2, 0.5, 0.1])
    b = Quaternion([-0.4, 0.7, 0.2, -0.6])
    w = a.w * b.w - float(np.dot(a.vec, b.vec))
    v = a.w * b.vec + b.w * a.vec + np.cross(a.vec, b.vec)
    assert (a * b).wxyz == pytest.approx(np.concatenate(([w], v)), abs=1e-15)


# --- inverse, conjugate, identity -------------------------------------------


def test_inverse_undoes_the_rotation():
    q = Quaternion.from_axis_angle([0.2, -1.0, 0.4], 2.1)
    assert (q * q.inverse()).wxyz == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-12)


def test_conjugate_equals_inverse_for_unit_quaternions():
    q = Quaternion.from_axis_angle([1.0, 1.0, 1.0], 0.9)
    assert q.conjugate().wxyz == pytest.approx(q.inverse().wxyz, abs=1e-14)


def test_conjugate_is_not_the_inverse_when_the_norm_is_not_one():
    q = Quaternion([2.0, 0.0, 0.0, 2.0])
    assert not np.allclose(q.conjugate().wxyz, q.inverse().wxyz)


def test_identity_rotates_nothing():
    v = np.array([1.0, -2.0, 3.0])
    assert Quaternion.identity().rotate(v) == pytest.approx(v)


# --- the double cover -------------------------------------------------------


def test_q_and_minus_q_are_the_same_rotation():
    q = Quaternion.from_axis_angle([0.5, 0.5, -1.0], 1.4)
    minus_q = Quaternion(-q.wxyz)
    v = np.array([1.0, 2.0, -0.5])
    assert minus_q.rotate(v) == pytest.approx(q.rotate(v), abs=1e-12)
    assert q.angle_to(minus_q) == pytest.approx(0.0, abs=1e-12)


def test_normalisation_does_not_silently_flip_the_sign():
    """The controller needs sign(qw); a normaliser that canonicalised it would
    break the unwinding-avoidance term in the quaternion feedback law."""
    q = Quaternion([-2.0, 0.0, 0.0, 0.0])
    assert q.normalized().w == pytest.approx(-1.0)
    assert q.shortest_path().w == pytest.approx(2.0)


# --- round trips ------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.3, HALF_PI, 2.5, np.pi - 1e-7])
def test_dcm_round_trip(angle):
    axis = np.array([0.3, -0.8, 0.5])
    q = Quaternion.from_axis_angle(axis, angle)
    assert Quaternion.from_dcm(q.to_dcm()).angle_to(q) == pytest.approx(0.0, abs=1e-9)


def test_dcm_round_trip_near_180_degrees():
    """Shepperd's method exists for exactly this case; the naive trace formula
    loses all its digits here."""
    for axis in (X, Y, Z, np.array([1.0, 1.0, 1.0])):
        q = Quaternion.from_axis_angle(axis, np.pi)
        assert Quaternion.from_dcm(q.to_dcm()).angle_to(q) == pytest.approx(0.0, abs=1e-9)


def test_dcm_is_orthonormal_with_unit_determinant():
    q = Quaternion.from_axis_angle([0.7, 0.2, -1.3], 2.0)
    R = q.to_dcm()
    assert R @ R.T == pytest.approx(np.eye(3), abs=1e-14)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize(
    "yaw, pitch, roll",
    [
        (0.0, 0.0, 0.0),
        (0.3, -0.2, 1.1),
        (-2.9, 0.9, 0.4),
        (1.0, -1.4, -2.0),
    ],
)
def test_euler_zyx_round_trip(yaw, pitch, roll):
    q = Quaternion.from_euler_zyx(yaw, pitch, roll)
    y2, p2, r2 = q.to_euler_zyx()
    assert Quaternion.from_euler_zyx(y2, p2, r2).angle_to(q) == pytest.approx(0.0, abs=1e-12)
    assert (y2, p2, r2) == pytest.approx((yaw, pitch, roll), abs=1e-12)


def test_euler_zyx_is_yaw_then_pitch_then_roll():
    """Pure yaw of 90 deg must behave exactly like a +90 rotation about Z."""
    q = Quaternion.from_euler_zyx(HALF_PI, 0.0, 0.0)
    assert q.angle_to(Quaternion.from_axis_angle(Z, HALF_PI)) == pytest.approx(0.0, abs=1e-14)
    q = Quaternion.from_euler_zyx(0.0, 0.0, HALF_PI)
    assert q.angle_to(Quaternion.from_axis_angle(X, HALF_PI)) == pytest.approx(0.0, abs=1e-14)


def test_euler_gimbal_lock_is_handled_not_crashed():
    q = Quaternion.from_euler_zyx(0.6, HALF_PI, 0.0)
    yaw, pitch, roll = q.to_euler_zyx()
    assert pitch == pytest.approx(HALF_PI, abs=1e-7)
    assert Quaternion.from_euler_zyx(yaw, pitch, roll).angle_to(q) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 1e-9, 0.5, 3.0])
def test_rotation_vector_round_trip(angle):
    axis = np.array([0.0, 0.6, -0.8])
    q = Quaternion.from_axis_angle(axis, angle) if angle > 0 else Quaternion.identity()
    recovered = Quaternion.from_rotation_vector(q.to_rotation_vector())
    assert recovered.angle_to(q) == pytest.approx(0.0, abs=1e-10)


def test_rotation_vector_small_angle_branch_stays_unit_norm():
    q = Quaternion.from_rotation_vector([1e-12, -2e-12, 5e-13])
    assert q.norm == pytest.approx(1.0, abs=1e-15)


def test_axis_angle_returns_the_short_way_round():
    q = Quaternion.from_axis_angle(Z, 3.0 * np.pi / 2.0)
    axis, angle = q.to_axis_angle()
    assert 0.0 <= angle <= np.pi
    assert axis == pytest.approx(-Z, abs=1e-12)
    assert angle == pytest.approx(np.pi / 2.0, abs=1e-12)


# --- angle metric -----------------------------------------------------------


def test_angle_to_is_accurate_for_tiny_separations():
    """The pointing-error metric lives in this regime, so it has to be exact
    here, not merely finite."""
    base = Quaternion.from_axis_angle([0.4, -0.3, 0.87], 1.2)
    for eps in (1e-3, 1e-6, 1e-9, 1e-12):
        offset = Quaternion.from_rotation_vector(np.array([eps, 0.0, 0.0]))
        assert (base * offset).angle_to(base) == pytest.approx(eps, rel=1e-6)


def test_angle_to_at_180_degrees():
    q = Quaternion.identity()
    p = Quaternion.from_axis_angle(Z, np.pi)
    assert q.angle_to(p) == pytest.approx(np.pi, abs=1e-7)


# --- kinematics matrices ----------------------------------------------------


def test_xi_matrix_is_right_multiplication_by_a_pure_quaternion():
    q = Quaternion.from_axis_angle([0.3, 1.0, -0.2], 0.8)
    w = np.array([0.05, -0.11, 0.02])
    assert xi_matrix(w) @ q.wxyz == pytest.approx((q * Quaternion([0.0, *w])).wxyz, abs=1e-14)


def test_omega_matrix_is_left_multiplication_and_differs_from_xi():
    """Pinning the two conventions apart. Using omega_matrix on our q_IB state
    would integrate the spacecraft backwards, and nothing else would complain."""
    q = Quaternion.from_axis_angle([0.3, 1.0, -0.2], 0.8)
    w = np.array([0.05, -0.11, 0.02])
    assert omega_matrix(w) @ q.wxyz == pytest.approx((Quaternion([0.0, *w]) * q).wxyz, abs=1e-14)
    assert not np.allclose(omega_matrix(w) @ q.wxyz, xi_matrix(w) @ q.wxyz)


def test_kinematics_spin_direction_from_identity():
    """A body spinning at +Omega about its z axis, started at identity, must
    have its body-to-inertial quaternion advance in the +z sense."""
    omega = np.array([0.0, 0.0, 0.1])
    qdot = 0.5 * (xi_matrix(omega) @ Quaternion.identity().wxyz)
    assert qdot == pytest.approx([0.0, 0.0, 0.0, 0.05], abs=1e-15)


def test_kinematics_integrated_over_one_second_matches_the_closed_form():
    """Small-step Euler integration of the kinematics must approach the exact
    rotation. This catches a sign error that the single-step test above would
    also catch, but at a general attitude rather than at identity."""
    omega = np.array([0.0, 0.0, 0.2])
    q = Quaternion.from_axis_angle(X, 0.5)
    dt = 1e-5
    y = q.wxyz.copy()
    for _ in range(100_000):
        y = y + dt * 0.5 * (xi_matrix(omega) @ y)
        y /= np.linalg.norm(y)
    expected = q * Quaternion.from_axis_angle(Z, 0.2)  # body-frame rate: right multiply
    assert Quaternion(y).angle_to(expected) == pytest.approx(0.0, abs=1e-6)


# --- frame tagging ----------------------------------------------------------


def test_frame_tagged_rotation_produces_a_tagged_result():
    q = Quaternion.from_axis_angle(Z, HALF_PI, (Frame.BODY, Frame.ECI))
    v_body = FrameVector(X, Frame.BODY)
    v_eci = q.rotate(v_body)
    assert v_eci.frame is Frame.ECI
    assert v_eci.xyz == pytest.approx(Y, abs=1e-12)
    assert q.unrotate(v_eci).frame is Frame.BODY


def test_rotating_a_vector_from_the_wrong_frame_raises():
    q = Quaternion.from_axis_angle(Z, HALF_PI, (Frame.BODY, Frame.ECI))
    with pytest.raises(FrameMismatch):
        q.rotate(FrameVector(X, Frame.ECEF))
    with pytest.raises(FrameMismatch):
        q.unrotate(FrameVector(X, Frame.BODY))


def test_composing_a_broken_frame_chain_raises():
    q_eci_body = Quaternion.identity((Frame.BODY, Frame.ECI))
    q_ecef_ned = Quaternion.identity((Frame.NED, Frame.ECEF))
    with pytest.raises(FrameMismatch):
        _ = q_eci_body * q_ecef_ned


def test_composing_a_valid_frame_chain_carries_the_end_tags():
    q_eci_lvlh = Quaternion.identity((Frame.LVLH, Frame.ECI))
    q_lvlh_body = Quaternion.identity((Frame.BODY, Frame.LVLH))
    assert (q_eci_lvlh * q_lvlh_body).frames == (Frame.BODY, Frame.ECI)


def test_conjugate_flips_the_frame_tag():
    q = Quaternion.identity((Frame.BODY, Frame.ECI))
    assert q.conjugate().frames == (Frame.ECI, Frame.BODY)
    assert q.inverse().frames == (Frame.ECI, Frame.BODY)


def test_untagged_quaternions_compose_without_complaint():
    assert (Quaternion.identity() * Quaternion.identity((Frame.BODY, Frame.ECI))).frames is None


# --- frame vectors ----------------------------------------------------------


def test_frame_vectors_refuse_to_mix_frames():
    a = FrameVector(X, Frame.BODY)
    b = FrameVector(Y, Frame.ECI)
    for op in (lambda: a + b, lambda: a - b, lambda: a.dot(b), lambda: a.cross(b)):
        with pytest.raises(FrameMismatch):
            op()


def test_frame_vector_arithmetic_within_a_frame():
    a = FrameVector(X, Frame.BODY)
    b = FrameVector(Y, Frame.BODY)
    assert (a + b).xyz == pytest.approx([1.0, 1.0, 0.0])
    assert a.cross(b).xyz == pytest.approx(Z)
    assert a.angle_to(b) == pytest.approx(HALF_PI)
    assert (2.0 * a).xyz == pytest.approx([2.0, 0.0, 0.0])


def test_frame_vector_angle_is_stable_near_zero_and_pi():
    a = FrameVector([1.0, 0.0, 0.0], Frame.BODY)
    tiny = FrameVector([1.0, 1e-10, 0.0], Frame.BODY)
    assert a.angle_to(tiny) == pytest.approx(1e-10, rel=1e-6)
    assert a.angle_to(FrameVector([-1.0, 0.0, 0.0], Frame.BODY)) == pytest.approx(np.pi)


def test_skew_is_the_cross_product_matrix():
    a = np.array([0.3, -1.2, 0.7])
    b = np.array([2.0, 0.1, -0.4])
    assert skew(a) @ b == pytest.approx(np.cross(a, b), abs=1e-15)
    assert skew(a) == pytest.approx(-skew(a).T, abs=1e-15)
