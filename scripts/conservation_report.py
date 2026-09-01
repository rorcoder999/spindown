"""Print the phase 1 conservation table.

CLAUDE.md rule 7 says integrators report conservation. The test suite asserts
it; this prints it, so the numbers are visible rather than merely green.

    python scripts/conservation_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.frames import Frame
from common.quaternion import Quaternion
from truth.dynamics import AttitudeState, RigidBody, propagate

DEG = np.pi / 180.0

THREE_U = RigidBody(
    np.array(
        [
            [0.0340, 0.0021, -0.0013],
            [0.0021, 0.0335, 0.0009],
            [-0.0013, 0.0009, 0.0064],
        ]
    )
)


def initial_state() -> AttitudeState:
    q = Quaternion.from_euler_zyx(0.6, -0.35, 1.2, (Frame.BODY, Frame.ECI))
    return AttitudeState(q, np.array([15.0, -9.0, 6.0]) * DEG)


def main() -> None:
    print("SPINDOWN phase 1 -- torque-free conservation, 3U with products of inertia")
    print(f"principal moments  {THREE_U.principal_moments} kg m^2")
    print(f"initial rate       {np.linalg.norm(initial_state().omega) / DEG:.2f} deg/s")
    print()
    print("500 s of simulated time at each step size:")
    print(f"  {'dt [s]':>8}  {'steps':>7}  {'|L| drift':>11}  {'L dir [rad]':>12}  {'KE drift':>11}")

    previous = None
    for dt in (0.2, 0.1, 0.05, 0.025, 0.0125):
        n = int(500.0 / dt)
        h = propagate(initial_state(), THREE_U, dt=dt, n_steps=n, store_every=max(1, n // 500))
        direction = h.momentum_direction_drift()
        ratio = "" if previous is None else f"   ({previous / direction:5.1f}x)"
        print(
            f"  {dt:>8}  {n:>7}  {h.momentum_drift():>11.3e}  "
            f"{direction:>12.3e}  {h.energy_drift():>11.3e}{ratio}"
        )
        previous = direction

    print()
    print("The bracketed factor is the fall in direction drift per halving of the")
    print("step. RK4 is fourth order, so it should sit at 16: the residual is")
    print("truncation error, not a leak in the equations of motion.")


if __name__ == "__main__":
    main()
