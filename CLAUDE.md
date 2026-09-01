# SPINDOWN — project context

## What this is

A CubeSat attitude determination and control simulator: 6-DOF rigid body dynamics,
IGRF field, environmental disturbance torques, B-dot detumble with magnetorquers,
reaction wheel pointing with magnetic momentum dumping, and a multiplicative EKF.
The deliverable is a Monte Carlo dispersion campaign producing requirement-shaped
statements about detumble time and pointing accuracy.

## Non-negotiable rules

1. **`flight/` MUST NOT import from `truth/`.** Ever. The flight software layer
   sees only sensor outputs and emits only actuator commands. If a controller or
   estimator can access the true quaternion or true rate, the simulation is
   invalid. `tests/test_import_boundary.py` inspects the module graph and fails if
   this boundary is crossed. It also fails if `flight/` imports `hardware/`
   *implementations* — flight sees hardware only through the interface types.

2. **One quaternion convention, declared and enforced.** Hamilton, scalar first,
   `[qw, qx, qy, qz]`. Document it in every module docstring that touches
   attitude. Never accept a bare 4-element array — wrap it in `common.Quaternion`.
   `tests/test_quaternion.py` asserts composition order and rotation direction
   against hand-worked 90-degree cases. Convention bugs here are silent and
   catastrophic.

3. **The MEKF uses a THREE-parameter error state** (MRP or small-angle vector)
   plus gyro bias, in a multiplicative formulation. Do not implement a
   four-parameter quaternion EKF with a norm constraint — that is the wrong tool
   and gives a singular covariance.

4. **Residual magnetic dipole is modelled by default, not as an option.** It is
   frequently the dominant disturbance torque on a CubeSat and omitting it is the
   most common way these simulations lie.

5. **Magnetorquers and magnetometers cannot operate simultaneously.** Model the
   actuate/settle/measure duty cycle explicitly. Continuous simultaneous
   actuation and sensing is physically wrong and makes detumble look better than
   it is.

6. **IGRF coefficients are LOADED FROM THE OFFICIAL FILE.** Never hardcode Gauss
   coefficients, never generate them, never accept them from memory. If
   `data/igrf14coeffs.txt` is missing, raise and say so.

7. **Integrators report conservation.** Zero-torque runs must conserve angular
   momentum and rotational kinetic energy to tolerance. `tests/test_dynamics.py`
   runs in CI.

8. **Eclipse is modelled and the estimator must survive it.** Sun sensor
   measurements drop out; the filter degrades to a single-vector observation with
   an unobservable rotation about the field direction. It must not diverge.

9. Angles in radians, SI throughout, degrees only at display boundaries. Every
   vector carries an explicit frame tag (ECI, ECEF, ECEF_NED, BODY, ORBIT_LVLH).

## The declared attitude convention

Written out once, here, and repeated in `common/quaternion.py`:

- Storage order is **scalar first**: `[qw, qx, qy, qz]`.
- Product is the **Hamilton** product, `q * p`.
- The stored attitude state is **`q_IB`** — the quaternion whose rotation
  operator carries *body* coordinates into *inertial* coordinates:
  `v_I = q_IB.rotate(v_B)`, equivalently `v_I = q_IB.to_dcm() @ v_B`.
- Because the state is body-to-inertial, composition runs in the same order as
  the matrices: `q_IB = q_IA * q_AB` mirrors `A_IB = A_IA @ A_AB`. There is no
  reversal trap. To go the other way, use `q_IB.unrotate(v_I)`.
- Kinematics, with `omega` the body rate expressed in the body frame:
  `qdot = 0.5 * q_IB * [0, omega]`, i.e. `qdot = 0.5 * Xi(omega) @ q` where
  `Xi` is the *right*-multiplication matrix of the pure quaternion `[0, omega]`.
- Renormalise after every integration step. Unit norm drifts under RK4.

If you find yourself needing `q_BI`, take `.inverse()` at the point of use and
name the local variable `q_BI`. Do not add a second convention.

## Layout deviation from the original spec

The original architecture sketch put the quaternion type inside `truth/dynamics.py`.
That is unworkable: `flight/estimation/` needs quaternions and is forbidden from
importing `truth/`. Duplicating the type would give two conventions and reintroduce
exactly the bug rule 2 exists to prevent.

So there is a fourth, convention-only package:

    common/    pure attitude/frame mathematics. No physics, no state, no I/O.
               Importable by everything. Imports nothing from the project.

`common/` is neutral ground by construction — the boundary test asserts it imports
neither `truth` nor `flight` nor `hardware`. Physics stays in `truth/`; algorithms
stay in `flight/`.

## Stack

Python 3.11+ (developed on 3.14) - numpy - scipy - pytest - matplotlib.
numba optional and confined to the Monte Carlo inner loop.

## Testing

    python -m pytest

The import-boundary test and the conservation tests are foundational — they were
written in phase 1 and must never go red.
