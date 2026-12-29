#!/usr/bin/env python3
"""
Example 03 — Ritter Dry-Bed Dam-Break: 1st-Order HLLS vs 2nd-Order MUSCL-RK2.

Compares numerical depth against the exact analytical Ritter solution and prints L1/L2 error norms.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from itm_master import BoundaryType, PipeSolver, ShapeType

G = 9.80665


def ritter_exact_h(x: float, x0: float, hL: float, t: float) -> float:
    cL = math.sqrt(G * hL)
    xi = (x - x0) / t
    if xi <= -cL:
        return hL
    if xi >= 2.0 * cL:
        return 0.0
    return (1.0 / (9.0 * G)) * (2.0 * cL - xi) ** 2


def main() -> None:
    print("=== Hydraulic Master Example 03: Ritter Dam-Break (1st vs 2nd Order, N = 400) ===\n")
    L, B, H, hL, n_cells = 100.0, 2.0, 5.0, 1.0, 400
    dx = L / n_cells

    for order in (1, 2):
        solver = PipeSolver(
            ShapeType.RECTANGULAR, B, H, 0.0, closed_top=False,
            length=L, slope=0.0, manning_n=0.0, wave_speed_a=1000.0,
            cfl=0.45 if order == 2 else 0.8, num_cells=n_cells,
        )
        solver.set_spatial_order(order)
        solver.set_bcs(BoundaryType.TRANSMISSIVE, 0.0, BoundaryType.TRANSMISSIVE, 0.0)
        solver.init_custom([B * hL if (i + 0.5) * dx < 50.0 else 0.0 for i in range(n_cells)], [0.0] * n_cells)
        stats = solver.run_until(4.0)
        st = solver.get_state()
        exact = [ritter_exact_h(xi, 50.0, hL, stats.final_time) for xi in st["x"]]
        l1 = sum(abs(a - e) for a, e in zip(st["y"], exact)) / n_cells
        l2 = math.sqrt(sum((a - e) ** 2 for a, e in zip(st["y"], exact)) / n_cells)
        print(
            f"  Order {order} ({'HLLS     ' if order == 1 else 'MUSCL-RK2'}) | "
            f"Depth L1={l1:.5f} m | Depth L2={l2:.5f} m | "
            f"mass_err={stats.mass_balance_error_rel:.2e} | "
            f"speed={stats.million_cell_updates_per_sec:5.1f} MCUPS"
        )


if __name__ == "__main__":
    main()
