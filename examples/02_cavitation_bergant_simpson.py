#!/usr/bin/env python3
"""
Example 02 — Sealed Pipeline Cavitation & Column Separation (Bergant & Simpson 1999).

Demonstrates:
  - Sealed Barotropic HEM cavitation mode (sub-atmospheric vacuum down to -10 m vapor head)
  - Vapor pocket growth and violent super-Joukowsky cavity-collapse pressure spike
  - Exporting valve pressure & vapor void time-history to CSV
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from itm_master import BoundaryType, CavitationModel, PipeSolver, ShapeType, eval_geometry

G = 9.80665


def main() -> None:
    print("=== Hydraulic Master Example 02: Bergant & Simpson (1999) Lab Cavitation ===\n")

    L, D, a, slope, H0, v0, n_manning = 37.23, 0.0221, 1319.0, -0.0545, 22.0, 0.30, 0.0088
    n_cells = 64

    solver = PipeSolver(
        ShapeType.CIRCULAR, D, 0.0, 0.0,
        length=L, slope=slope, manning_n=n_manning,
        wave_speed_a=a, cfl=0.9, num_cells=n_cells,
    )
    solver.set_cavitation(CavitationModel.BAROTROPIC_HEM, vapor_head_hv=-10.0, cav_wave_speed_ac=5.0)
    solver.set_bcs(BoundaryType.CONSTANT_DEPTH, H0, BoundaryType.REFLECTIVE_WALL, 0.0)

    # Steady pressurized initial HGL
    A_full = eval_geometry(ShapeType.CIRCULAR, D, depth=D, wave_speed_a=a)["area"]
    Sf = (n_manning ** 2) * (v0 ** 2) / ((0.25 * D) ** (4.0 / 3.0))
    dx = L / n_cells
    A_init, Q_init = [], []
    for i in range(n_cells):
        xi = (i + 0.5) * dx
        zi = -slope * xi
        hp = (H0 - Sf * xi - zi) - D
        Ai = A_full * (1.0 + G * hp / (a * a))
        A_init.append(Ai)
        Q_init.append(Ai * v0)
    solver.init_custom(A_init, Q_init)

    out_csv = Path(__file__).resolve().parent / "bergant_simpson_valve_trace.csv"
    peak_hp, min_hp, max_vf, max_cav_ml = -1e9, 1e9, 0.0, 0.0

    with out_csv.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["time_s", "valve_gauge_head_m", "valve_vapor_fraction"])
        for k in range(1, 351):
            res = solver.run_until(k * 0.001)
            st = solver.get_state()
            hp_v = st["y"][-1] - D
            vf_v = st["vapor_fraction"][-1]
            writer.writerow([f"{res.final_time:.4f}", f"{hp_v:.4f}", f"{vf_v:.6f}"])
            peak_hp = max(peak_hp, res.peak_head_ever - D)
            min_hp = min(min_hp, res.min_head_ever - D)
            max_vf = max(max_vf, res.max_vapor_fraction_ever)
            max_cav_ml = max(max_cav_ml, res.max_cavity_volume_ever * 1e6)

    print(f"  Initial Joukowsky surge : ~{H0 - (-slope*L) + a*v0/G:.2f} m")
    print(f"  Super-Joukowsky peak    :  {peak_hp:.2f} m")
    print(f"  Minimum vacuum head     :  {min_hp:.2f} m (vapor limit = -10.0 m)")
    print(f"  Max vapor void fraction :  {max_vf * 100:.2f}%")
    print(f"  Max vapor cavity volume :  {max_cav_ml:.2f} mL")
    print(f"  Relative mass error     :  {res.mass_balance_error_rel:.2e}")
    print(f"  Saved 1000 Hz trace to  :  {out_csv}")


if __name__ == "__main__":
    main()
