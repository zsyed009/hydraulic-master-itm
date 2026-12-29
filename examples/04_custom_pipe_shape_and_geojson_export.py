#!/usr/bin/env python3
"""
Example 04 — Custom User-Defined Pipe Shape + GIS GeoJSON Export for QGIS.

Demonstrates:
  - Defining an arbitrary tabulated cross-section (arch-culvert profile)
  - Running a sealed transient surge with Barotropic HEM cavitation
  - Exporting a QGIS-ready GeoJSON file with per-reach surge & cavitation hazard attributes
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "ui"))

from itm_master import BoundaryType, CavitationModel, PipeSolver  # noqa: E402
from studio_server import build_geojson, run_simulation_request  # noqa: E402


def main() -> None:
    print("=== Hydraulic Master Example 04: Custom Arch Profile + GIS GeoJSON Export ===\n")

    # Custom piecewise-linear arch culvert: elevation (m) -> width (m)
    eta = [0.0, 0.25, 0.70, 1.05, 1.30, 1.45, 1.50]
    width = [1.4, 1.80, 1.80, 1.50, 1.00, 0.45, 0.00]

    solver = PipeSolver.from_tabulated(
        eta, width, closed_top=True,
        length=200.0, slope=-0.02, manning_n=0.013,
        wave_speed_a=1000.0, cfl=0.85, num_cells=100,
    )
    solver.set_cavitation(CavitationModel.BAROTROPIC_HEM, vapor_head_hv=-10.0, cav_wave_speed_ac=5.0)
    solver.set_bcs(BoundaryType.CONSTANT_DEPTH, 20.0, BoundaryType.REFLECTIVE_WALL, 0.0)
    solver.init_uniform(20.0, 1.8)
    stats = solver.run_until(1.5)

    print(f"  Custom Arch Culvert solved {stats.total_steps} steps in {stats.wall_time_seconds*1000:.1f} ms")
    print(f"  Peak head = {stats.peak_head_ever:.2f} m | Min head = {stats.min_head_ever:.2f} m")
    print(f"  Max vapor void = {stats.max_vapor_fraction_ever*100:.2f}% | Mass err = {stats.mass_balance_error_rel:.2e}")

    # Export GIS-ready GeoJSON using the Studio GIS serializer
    sim_data = run_simulation_request({
        "shape": "TABULATED",
        "custom_eta": eta,
        "custom_width": width,
        "length": 200.0,
        "slope": -0.02,
        "manning_n": 0.013,
        "wave_speed_a": 1000.0,
        "num_cells": 100,
        "cfl": 0.85,
        "cavitation_model": "BAROTROPIC_HEM",
        "init_mode": "steady_pressurized",
        "init_head": 20.0,
        "init_velocity": 1.0,
        "left_bc_type": "CONSTANT_DEPTH",
        "left_bc_val": 20.0,
        "right_bc_type": "REFLECTIVE_WALL",
        "right_bc_val": 0.0,
        "t_end": 1.5,
        "n_frames": 60,
    })
    geojson = build_geojson(sim_data)
    out_gj = Path(__file__).resolve().parent / "custom_arch_hazard_map.geojson"
    out_gj.write_text(json.dumps(geojson, indent=2) + "\n")
    print(f"  Exported {len(geojson['features'])} GIS reaches to: {out_gj}")
    print("  Tip: Drag and drop this .geojson file directly into QGIS!")


if __name__ == "__main__":
    main()
