# SPINDOWN

CubeSat attitude determination and control simulator. Six-DOF attitude dynamics,
IGRF magnetic field, B-dot detumble with magnetorquers, reaction wheel pointing
with magnetic momentum dumping, and a multiplicative EKF for attitude
determination — with a truth model kept rigorously separate from the flight
algorithms.

Named for the phase that kills student satellites. A CubeSat that never
detumbles never does anything else.

## Status

**Phase 1 complete: dynamics core and the architectural boundary.**
Environment models, hardware, and flight algorithms are scaffolded but empty.

| Phase | Contents | State |
|---|---|---|
| 1 | Boundary test, quaternion type, Euler + kinematics, RK4, conservation | done |
| 2 | IGRF, tilted dipole, atmosphere, sun, orbit, disturbance torques | not started |
| 3 | Sensor and actuator models, duty cycle, magnetometer calibration | not started |
| 4 | B-dot detumble, underactuation study | not started |
| 5 | TRIAD/QUEST, MEKF, NEES/NIS consistency | not started |
| 6 | Pointing control, wheel allocation, momentum dumping | not started |
| 7 | Mode manager, Monte Carlo campaign | not started |
| 8 | Validation: Basilisk cross-check, published mission reproduction | not started |

## Running it

```bash
python -m pytest
```

104 tests, about 30 seconds. Then, for the conservation numbers in readable form:

```bash
python scripts/conservation_report.py
```

Requires Python 3.11+, numpy, scipy. Developed against Python 3.14 / numpy 2.4.

## The architectural rule

Truth and flight software are separate code paths that share no state.

```
TRUTH  (the universe)          SENSORS            FLIGHT SOFTWARE
─────────────────────          ───────            ───────────────
rigid body dynamics    ──►  noise, bias,   ──►   estimator (MEKF)
disturbance torques         misalignment,             │
actuator response           quantisation,             ▼
environment models          eclipse, albedo      mode manager
       ▲                                              │
       │                                              ▼
       └──────────  actuator commands  ◄────────  controller
```

`tests/test_import_boundary.py` parses the module graph and fails if anything
under `flight/` imports anything under `truth/`, directly or transitively. It
was written before any physics, and it is checked against planted violations —
both a direct import and a laundering route through a shared module — so it
cannot pass because its own parser is broken.

The layering it enforces:

| package | may not import |
|---|---|
| `flight/` | `truth`, `hardware` (except `hardware.interfaces`), `calibration`, `campaign`, `analysis`, `validation` |
| `truth/` | `flight`, `hardware`, `campaign`, `analysis`, `validation` |
| `hardware/` | `flight`, `campaign`, `analysis`, `validation` |
| `common/` | every project package — it sits below everything |

### Why there is a `common/`

The original architecture put the quaternion type inside `truth/dynamics.py`.
That does not work: `flight/estimation/` needs quaternions and is forbidden from
importing `truth/`, and duplicating the type would give two conventions — exactly
the bug the convention rule exists to prevent. So `common/` holds
convention-only attitude and frame mathematics, imports nothing from the project,
and is neutral ground by construction.

## The attitude convention

Declared once and enforced by tests. Full statement in `common/quaternion.py`.

- **Hamilton**, **scalar first**: `[qw, qx, qy, qz]`.
- The attitude state is **`q_IB`**, body-to-inertial: `v_I = q_IB.rotate(v_B)`.
- Because the state is body-to-inertial, composition runs in the same order as
  the matrices: `q_IB = q_IA * q_AB` mirrors `A_IB = A_IA @ A_AB`. The classic
  Hamilton trap, where the attitude-matrix map reverses composition order, is
  what this choice avoids.
- Kinematics: `qdot = 0.5 * q * [0, omega]`, i.e. **right** multiplication.
  `common.omega_matrix` is the left-multiplication form belonging to `q_BI`; it
  exists only so a test can pin the two apart. Using it on this state would
  integrate the spacecraft backwards and nothing else would complain.
- Never pass a bare 4-array. `Quaternion` optionally carries a `(from, to)`
  frame tag and checks the chain when composing.
- `q` and `-q` are the same rotation and nothing silently canonicalises the
  sign — the quaternion feedback law needs `sign(qw)` to avoid unwinding the
  long way round.

Vectors carry a `Frame` tag (`ECI`, `ECEF`, `NED`, `BODY`, `LVLH`) and refuse to
be added, dotted or crossed across frames.

## What phase 1 established

`truth/dynamics.py` propagates

```
J wdot + w x (J w + h_w) = tau_ctrl + tau_dist
qdot                     = 0.5 * q * [0, w]
```

for a general inertia tensor with products of inertia — CubeSats are rarely
principal-axis aligned and inertia uncertainty is a Monte Carlo variable, so
nothing assumes a diagonal `J`. `RigidBody` rejects a tensor that is
asymmetric, not positive definite, or violates the triangle inequality on
principal moments (easy to produce by accident when dispersing inertia).

Fixed-step RK4 with post-step renormalisation. Every propagation returns its
conservation diagnostics alongside the state history, so a run that quietly
lost angular momentum cannot be mistaken for a run whose controller worked.

Verified:

- **Conservation.** Zero external torque conserves `|L|`, the *direction* of `L`
  in ECI, and rotational kinetic energy. Also with constant wheel momentum
  present, where `d/dt (0.5 w·Jw) = -w·(w × h_w) = 0`.
- **The drift is truncation, not a leak.** It falls by exactly 16× per halving
  of the step — see the table from `scripts/conservation_report.py`. This is
  what licenses the test tolerances; a structural error in the equations of
  motion would barely move when the step is refined.
- **Torque-free axisymmetric precession** against the closed form
  `lambda = w_z (Ja - Jt) / Jt`, matched to 1e-9 relative, including the sign
  reversal for an oblate body.
- **Intermediate axis instability.** A spin about the intermediate principal
  axis flips, as it must. A propagator that damps it is wrong; so is one that
  never lets it start.
- **Torque response**, the complement to conservation: a propagator can pass
  conservation by ignoring its torque input entirely, so a constant torque is
  checked to change momentum by exactly the applied impulse.
- **The convention**, against hand-worked 90° cases about each axis, plus
  composition order, DCM and Euler round-trips, and the near-180° extraction
  where the naive trace formula loses all its digits.

One bug found and fixed in the process: `momentum_direction_drift` originally
used `arccos(a·b)`, which floors out around `sqrt(eps)` ≈ 1.5e-8 rad for nearly
parallel vectors — the entire operating regime of that diagnostic. It reported a
constant 1.49e-8 rad regardless of step size and would have silently passed any
drift below that. It now goes through `arctan2(|a×b|, a·b)` and resolves to
1e-11.

## Next

Phase 2: `truth/environment/` and `truth/disturbances.py`. IGRF-14 needs the
official coefficient file at `data/igrf14coeffs.txt` — per CLAUDE.md rule 6 the
Gauss coefficients are loaded, never hardcoded, generated, or recalled from
memory. The loader will raise and say so if the file is absent.
