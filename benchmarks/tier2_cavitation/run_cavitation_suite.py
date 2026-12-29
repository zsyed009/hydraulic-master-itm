#!/usr/bin/env python3
"""
Hydraulic Master — Tier 2 Laboratory Cavitation & Column Separation Benchmark Suite.

Benchmarks the Barotropic HEM-FVM cavitation engine against:
  1. Sub-atmospheric sealed siphon stationarity across Circular, Box, and Egg conduits.
  2. Bergant & Simpson (1999) laboratory copper-pipe column-separation experiments
     (L=37.23 m, D=22.1 mm, a=1319 m/s, upward slope 5.45%, H0=22.0 m, hv=-10.0 m,
      v0 in {0.30, 0.71, 1.40} m/s).
  3. Controlled sensitivity ablation over cavitating sonic speed a_c, grid N, and stencil NS.
  4. Multi-shape sealed conduit cavitation comparison (Circular vs Box vs Horseshoe).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from itm_master import BoundaryType, CavitationModel, PipeSolver, ShapeType, eval_geometry

G = 9.80665


def run_bergant_simpson_case(
    v0: float,
    *,
    n_cells: int = 64,
    cav_ac: float = 5.0,
    ns: int = 0,
    t_end: float = 0.60,
    sample_dt: float = 0.001,
    manning_n: float = 0.0088,
    hv: float = -10.0,
) -> dict:
    """Run Bergant & Simpson (1999) upward-sloping copper pipe rig."""
    L = 37.23
    D = 0.0221
    a = 1319.0
    slope = -0.0545  # Upward slope (+2.03 m rise to downstream valve)
    H0 = 22.0

    solver = PipeSolver(
        ShapeType.CIRCULAR, D, 0.0, 0.0,
        length=L, slope=slope, manning_n=manning_n,
        wave_speed_a=a, cfl=0.9, num_cells=n_cells,
    )
    solver.set_cavitation(CavitationModel.BAROTROPIC_HEM, vapor_head_hv=hv, cav_wave_speed_ac=cav_ac)
    solver.set_pressurization_stencil(ns)
    solver.set_bcs(BoundaryType.CONSTANT_DEPTH, H0, BoundaryType.REFLECTIVE_WALL, 0.0)

    # Exact steady-state HGL profile along upward-sloping pipe before valve slam
    A_full = eval_geometry(ShapeType.CIRCULAR, D, depth=D, wave_speed_a=a)["area"]
    Rh_full = 0.25 * D
    Sf = (manning_n ** 2) * (v0 ** 2) / (Rh_full ** (4.0 / 3.0))
    dx = L / n_cells
    A_init = []
    Q_init = []
    for i in range(n_cells):
        xi = (i + 0.5) * dx
        zi = -slope * xi
        Hi = H0 - Sf * xi
        yi = Hi - zi  # piezometric depth above invert
        hp = yi - D
        Ai = A_full * (1.0 + G * hp / (a * a))
        A_init.append(Ai)
        Q_init.append(Ai * v0)
    solver.init_custom(A_init, Q_init)

    # Sample valve gauge pressure head (H_valve - z_valve) at 1000 Hz
    t_valve = []
    hp_valve = []
    vf_valve = []
    peak_head_all = -1e9
    min_head_all = 1e9
    max_vf_all = 0.0
    max_cav_vol_all = 0.0
    total_steps = 0
    total_wall = 0.0

    n_samples = int(round(t_end / sample_dt))
    for k in range(1, n_samples + 1):
        res = solver.run_until(k * sample_dt)
        st = solver.get_state()
        t_valve.append(res.final_time)
        hp_valve.append(st["y"][-1] - D)
        vf_valve.append(st["vapor_fraction"][-1])
        peak_head_all = max(peak_head_all, res.peak_head_ever - D)
        min_head_all = min(min_head_all, res.min_head_ever - D)
        max_vf_all = max(max_vf_all, res.max_vapor_fraction_ever)
        max_cav_vol_all = max(max_cav_vol_all, res.max_cavity_volume_ever)
        total_steps += res.total_steps
        total_wall += res.wall_time_seconds

    # Extract key physical landmarks:
    # 1. First Joukowsky plateau (t in [0.005, 0.050] s)
    j_vals = [hp for t, hp in zip(t_valve, hp_valve) if 0.005 <= t <= 0.050]
    first_joukowsky_hp = max(j_vals) if j_vals else 0.0
    expected_joukowsky_hp = (H0 - Sf * L - (-slope * L)) + (a * v0 / G)

    # 2. First cavity formation start & collapse end (vf_valve > 1e-4)
    cav_times = [t for t, vf in zip(t_valve, vf_valve) if vf > 1e-4]
    first_cav_start = cav_times[0] if cav_times else None
    first_cav_end = None
    if first_cav_start is not None:
        in_cav = False
        for t, vf in zip(t_valve, vf_valve):
            if t >= first_cav_start and vf > 1e-4:
                in_cav = True
            elif in_cav and vf <= 1e-5:
                first_cav_end = t
                break
    first_cav_duration = (first_cav_end - first_cav_start) if (first_cav_start and first_cav_end) else None

    # 3. Secondary collapse peak (max valve pressure after first cavity collapses)
    secondary_peak_hp = 0.0
    secondary_peak_time = None
    if first_cav_end is not None:
        post = [(t, hp) for t, hp in zip(t_valve, hp_valve) if first_cav_end - 0.005 <= t <= first_cav_end + 0.08]
        if post:
            secondary_peak_time, secondary_peak_hp = max(post, key=lambda pair: pair[1])

    pipe_vol = A_full * L
    return {
        "v0_m_s": v0,
        "n_cells": n_cells,
        "cav_ac_m_s": cav_ac,
        "ns": ns,
        "expected_first_joukowsky_hp_m": expected_joukowsky_hp,
        "numerical_first_joukowsky_hp_m": first_joukowsky_hp,
        "first_cavity_start_s": first_cav_start,
        "first_cavity_end_s": first_cav_end,
        "first_cavity_duration_s": first_cav_duration,
        "secondary_collapse_peak_hp_m": secondary_peak_hp,
        "secondary_collapse_time_s": secondary_peak_time,
        "super_joukowsky_ratio": (secondary_peak_hp / first_joukowsky_hp) if first_joukowsky_hp > 0 else 0.0,
        "global_peak_hp_m": peak_head_all,
        "global_min_hp_m": min_head_all,
        "max_vapor_fraction": max_vf_all,
        "max_cavity_volume_ml": max_cav_vol_all * 1e6,
        "max_cavity_pct_of_pipe": 100.0 * max_cav_vol_all / pipe_vol,
        "rel_mass_err": res.mass_balance_error_rel,
        "mcups": (total_steps * n_cells) / (total_wall * 1e6) if total_wall > 0 else 0.0,
    }


def bench_sub_atm_siphon_rest() -> dict:
    cases = [
        ("Circular_Siphon_Rest", ShapeType.CIRCULAR, 1.0, 0.0),
        ("Box_Siphon_Rest", ShapeType.RECTANGULAR, 1.2, 1.0),
        ("Egg_Siphon_Rest", ShapeType.EGG, 1.2, 0.0),
    ]
    out = {}
    for name, stype, p1, p2 in cases:
        s = PipeSolver(
            stype, p1, p2, 0.0, length=100.0, slope=-0.08, manning_n=0.013,
            wave_speed_a=1000.0, cfl=0.8, num_cells=80,
        )
        s.set_cavitation(CavitationModel.BAROTROPIC_HEM, vapor_head_hv=-10.0, cav_wave_speed_ac=5.0)
        s.set_bcs(BoundaryType.REFLECTIVE_WALL, 0.0, BoundaryType.REFLECTIVE_WALL, 0.0)
        s.init_lake_at_rest(3.0)  # z rises to +8 m -> -5 m vacuum at summit!
        res = s.run_until(0.5)
        st = s.get_state()
        max_u = max(abs(q / a) for a, q in zip(st["A"], st["Q"]))
        max_hgl_err = max(abs(h - 3.0) for h in st["hgl"])
        out[name] = {
            "min_y_m": min(st["y"]),
            "max_abs_u": max_u,
            "max_hgl_err": max_hgl_err,
            "max_vapor_fraction": res.max_vapor_fraction_ever,
            "rel_mass_err": res.mass_balance_error_rel,
        }
    return out


def bench_multi_shape_cavitation() -> dict:
    """Verify sealed column separation & collapse works identically across Circular, Box, and Horseshoe."""
    cases = [
        ("Circular_D1p0", ShapeType.CIRCULAR, 1.0, 0.0),
        ("Box_1p0x1p0", ShapeType.RECTANGULAR, 1.0, 1.0),
        ("Horseshoe_D1p0", ShapeType.HORSESHOE, 1.0, 0.0),
    ]
    out = {}
    for name, stype, p1, p2 in cases:
        s = PipeSolver(
            stype, p1, p2, 0.0, length=200.0, slope=-0.02, manning_n=0.012,
            wave_speed_a=1000.0, cfl=0.9, num_cells=100,
        )
        s.set_cavitation(CavitationModel.BAROTROPIC_HEM, vapor_head_hv=-10.0, cav_wave_speed_ac=5.0)
        s.set_pressurization_stencil(0)
        s.set_bcs(BoundaryType.CONSTANT_DEPTH, 25.0, BoundaryType.REFLECTIVE_WALL, 0.0)
        ev = eval_geometry(stype, p1, p2, depth=p2 if p2 > 0 else p1, wave_speed_a=1000.0)
        A_full = ev["area"]
        A0 = A_full * (1.0 + G * (25.0 - (p2 if p2 > 0 else p1)) / 1e6)
        s.init_uniform(25.0, A0 * 1.0)  # Joukowsky dH = 102 m >> 25 m -> strong column separation!
        res = s.run_until(2.5)
        out[name] = {
            "peak_head_m": res.peak_head_ever,
            "min_head_m": res.min_head_ever,
            "max_vapor_fraction": res.max_vapor_fraction_ever,
            "max_cavity_volume_m3": res.max_cavity_volume_ever,
            "rel_mass_err": res.mass_balance_error_rel,
            "mcups": res.million_cell_updates_per_sec,
        }
    return out


def main() -> int:
    report = {
        "sub_atm_siphon_rest": bench_sub_atm_siphon_rest(),
        "bergant_simpson_1999": {
            "low_v0_0p30": run_bergant_simpson_case(0.30, n_cells=64, cav_ac=5.0, ns=0, t_end=0.50),
            "moderate_v0_0p71": run_bergant_simpson_case(0.71, n_cells=64, cav_ac=5.0, ns=0, t_end=0.60),
            "high_v0_1p40": run_bergant_simpson_case(1.40, n_cells=64, cav_ac=5.0, ns=0, t_end=0.80),
        },
        "ablation_cav_wave_speed_v0_0p30": {
            f"ac={ac}": run_bergant_simpson_case(0.30, n_cells=64, cav_ac=ac, ns=0, t_end=0.40)
            for ac in (2.0, 5.0, 15.0, 30.0)
        },
        "ablation_grid_and_stencil_v0_0p30": {
            "N=32_NS=0": run_bergant_simpson_case(0.30, n_cells=32, cav_ac=5.0, ns=0, t_end=0.40),
            "N=64_NS=0": run_bergant_simpson_case(0.30, n_cells=64, cav_ac=5.0, ns=0, t_end=0.40),
            "N=128_NS=0": run_bergant_simpson_case(0.30, n_cells=128, cav_ac=5.0, ns=0, t_end=0.40),
            "N=64_NS=4": run_bergant_simpson_case(0.30, n_cells=64, cav_ac=5.0, ns=4, t_end=0.40),
        },
        "multi_shape_cavitation": bench_multi_shape_cavitation(),
    }

    out_path = Path(__file__).resolve().parents[2] / "experiments" / "exp003_cavitation_column_separation" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    # Strict verification assertions
    for name, m in report["sub_atm_siphon_rest"].items():
        assert m["max_abs_u"] < 1e-12, f"Siphon rest u failed: {name} {m}"
        assert m["max_hgl_err"] < 5e-10, f"Siphon rest HGL failed: {name} {m}"
        assert m["rel_mass_err"] < 1e-12, f"Siphon rest mass failed: {name} {m}"

    for name, m in report["bergant_simpson_1999"].items():
        assert m["max_vapor_fraction"] > 1e-4, f"Cavitation did not form in {name}: {m}"
        assert m["global_min_hp_m"] <= -9.5, f"Head did not reach vapor pressure in {name}: {m}"
        assert m["rel_mass_err"] < 1e-11, f"Mass conservation failed in {name}: {m}"

    # Verify production safety guard: NS=4 in BarotropicHEM must NOT inflate cavities
    ns0 = report["ablation_grid_and_stencil_v0_0p30"]["N=64_NS=0"]
    ns4 = report["ablation_grid_and_stencil_v0_0p30"]["N=64_NS=4"]
    assert abs(ns4["global_peak_hp_m"] - ns0["global_peak_hp_m"]) < 1e-9, (
        f"NS=4 safety guard failed in cavitation mode: {ns4} vs {ns0}"
    )

    for name, m in report["multi_shape_cavitation"].items():
        assert m["max_vapor_fraction"] > 1e-3, f"Multi-shape cavitation failed in {name}: {m}"
        assert m["rel_mass_err"] < 1e-11, f"Multi-shape cavitation mass failed in {name}: {m}"

    print(f"\nTier-2 Cavitation suite completed cleanly. Saved JSON metrics to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
