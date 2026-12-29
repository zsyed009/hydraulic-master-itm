#!/usr/bin/env python3
"""
Example 01 — Multi-Shape Rapid Pressurization Bore (Circular vs Box vs Egg).

Demonstrates:
  - Running Circular, Rectangular Box, and Egg-Shaped conduits at realistic wave speed (1000 m/s)
  - Comparing standard TPA (NS=0) vs Malekpour-Karney / Khani non-oscillatory stabilizer (NS=4)
  - Checking exact mass conservation (~1e-15) and fast Halley LUT throughput (MCUPS)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from itm_master import BoundaryType, PipeSolver, ShapeType


def main() -> None:
    print("=== Hydraulic Master Example 01: Multi-Shape Pressurization Bore (a = 1000 m/s) ===\n")
    shapes = [
        ("Circular (D=1.0 m)", ShapeType.CIRCULAR, 1.0, 0.0, 0.60),
        ("Box (1.0 x 1.0 m)", ShapeType.RECTANGULAR, 1.0, 1.0, 0.60),
        ("Egg Sewer (H=1.2 m)", ShapeType.EGG, 1.2, 0.0, 0.72),
    ]

    for ns in (0, 4):
        print(f"--- Pressurization Stabilizer NS = {ns} ---")
        for label, stype, p1, p2, h_init in shapes:
            solver = PipeSolver(
                stype, p1, p2, 0.0,
                length=100.0, slope=0.001, manning_n=0.012,
                wave_speed_a=1000.0, cfl=0.5, num_cells=200,
            )
            solver.set_pressurization_stencil(ns)
            solver.set_bcs(BoundaryType.CONSTANT_DEPTH, 4.0, BoundaryType.TRANSMISSIVE, 0.0)
            solver.init_uniform(h_init, 0.0)
            stats = solver.run_until(2.0)
            print(
                f"  {label:22s} | peak_y={stats.peak_head_ever:7.2f} m | "
                f"mass_err={stats.mass_balance_error_rel:.2e} | "
                f"speed={stats.million_cell_updates_per_sec:5.1f} MCUPS | "
                f"wall={stats.wall_time_seconds*1000:5.1f} ms"
            )
        print()


if __name__ == "__main__":
    main()
