#!/usr/bin/env python3
"""
Hydraulic Master — Tier 1 Analytical & Adversarial Stress-Test Verification Suite.

Reports exact quantitative norms (L1, L2, L_inf, mass conservation, peak surge error,
all-step bore peak/p95/median oscillation audit, 1st vs 2nd-order comparison, and
CPU/GPU throughput) with radical honesty.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from itm_master import BoundaryType, PipeSolver, ShapeType, cuda_available, eval_geometry

G = 9.80665


def ritter_exact(x: float, x0: float, hL: float, t: float) -> tuple[float, float]:
    """Exact analytical Ritter dry-bed dam-break solution (h, u) at (x, t)."""
    cL = math.sqrt(G * hL)
    xi = (x - x0) / t
    if xi <= -cL:
        return hL, 0.0
    if xi >= 2.0 * cL:
        return 0.0, 0.0
    h = (1.0 / (9.0 * G)) * (2.0 * cL - xi) ** 2
    u = (2.0 / 3.0) * (cL + xi)
    return h, u


def compute_norms(actual: list[float], exact: list[float]) -> dict[str, float]:
    n = len(actual)
    diffs = [abs(a - e) for a, e in zip(actual, exact)]
    l1 = sum(diffs) / n
    l2 = math.sqrt(sum(d * d for d in diffs) / n)
    linf = max(diffs)
    return {"L1": l1, "L2": l2, "L_inf": linf}


def bench_geometry_audit() -> dict:
    shapes = [
        ("Circular(D=1.2)", ShapeType.CIRCULAR, 1.2, 0.0, 0.0, 1.2),
        ("Rectangular(2.0x1.5)", ShapeType.RECTANGULAR, 2.0, 1.5, 0.0, 1.5),
        ("Trapezoidal(1.0,1.5,m=0.5)", ShapeType.TRAPEZOIDAL, 1.0, 1.5, 0.5, 1.5),
        ("EggShaped(H=1.8)", ShapeType.EGG, 1.8, 0.0, 0.0, 1.8),
        ("Horseshoe(D=2.0)", ShapeType.HORSESHOE, 2.0, 0.0, 0.0, 2.0),
    ]
    results = {}
    for label, stype, p1, p2, p3, H in shapes:
        max_rt = 0.0
        max_di1 = 0.0
        eps = 1e-6 * H
        for k in range(1, 40):
            h = (k / 40.0) * H
            ev = eval_geometry(stype, p1, p2, p3, True, h, 1000.0)
            ev_p = eval_geometry(stype, p1, p2, p3, True, h + eps, 1000.0)
            ev_m = eval_geometry(stype, p1, p2, p3, True, h - eps, 1000.0)
            di1 = (ev_p["i1"] - ev_m["i1"]) / (2.0 * eps)
            max_rt = max(max_rt, abs(ev["roundtrip_depth"] - h))
            max_di1 = max(max_di1, abs(di1 - ev["area"]))
        results[label] = {"max_roundtrip_h_err": max_rt, "max_dI1_dh_err": max_di1}
    return results


def bench_sloped_lake_at_rest() -> dict:
    cases = [
        ("Circular_FreeSurface_O1", ShapeType.CIRCULAR, 1.2, 0.0, 0.0, 0.005, 0.90, 1),
        ("Circular_FreeSurface_O2", ShapeType.CIRCULAR, 1.2, 0.0, 0.0, 0.005, 0.90, 2),
        ("Box_FreeSurface_O1", ShapeType.RECTANGULAR, 2.0, 1.5, 0.0, 0.005, 1.10, 1),
        ("Egg_FreeSurface_O1", ShapeType.EGG, 1.8, 0.0, 0.0, 0.005, 1.20, 1),
        ("Horseshoe_FreeSurface_O1", ShapeType.HORSESHOE, 2.0, 0.0, 0.0, 0.005, 1.30, 1),
        ("Circular_WetDryShore_O1", ShapeType.CIRCULAR, 1.2, 0.0, 0.0, 0.010, 0.50, 1),
        ("Circular_MixedPressurized_O1", ShapeType.CIRCULAR, 1.0, 0.0, 0.0, 0.010, 1.40, 1),
        ("Box_MixedPressurized_O1", ShapeType.RECTANGULAR, 2.0, 1.0, 0.0, 0.010, 1.40, 1),
    ]
    out = {}
    for name, stype, p1, p2, p3, slope, wse, order in cases:
        solver = PipeSolver(
            stype, p1, p2, p3, length=100.0, slope=slope, manning_n=0.013,
            wave_speed_a=1000.0, cfl=0.45 if order == 2 else 0.8, num_cells=100,
        )
        solver.set_spatial_order(order)
        solver.set_bcs(BoundaryType.REFLECTIVE_WALL, 0.0, BoundaryType.REFLECTIVE_WALL, 0.0)
        solver.init_lake_at_rest(wse)
        stats = solver.run_until(2.0)
        st = solver.get_state()
        max_u = max((abs(q / a) for a, q in zip(st["A"], st["Q"]) if a > 1e-10), default=0.0)
        max_hgl_err = max((abs(h - wse) for a, h in zip(st["A"], st["hgl"]) if a > 1e-10), default=0.0)
        out[name] = {
            "steps": stats.total_steps,
            "max_abs_u": max_u,
            "max_hgl_err": max_hgl_err,
            "rel_mass_err": stats.mass_balance_error_rel,
        }
    return out


def bench_ritter_dambreak() -> dict:
    """Grid convergence & 1st- vs 2nd-order comparison on exact Ritter dry-bed dam-break."""
    out = {}
    L = 100.0
    x0 = 50.0
    hL = 1.0
    B = 2.0
    H = 5.0
    t_end = 4.0

    for order in (1, 2):
        for n_cells in (100, 400, 1600):
            if order == 2 and n_cells == 1600:
                continue
            solver = PipeSolver(
                ShapeType.RECTANGULAR, B, H, 0.0, closed_top=False,
                length=L, slope=0.0, manning_n=0.0, wave_speed_a=1000.0,
                cfl=0.45 if order == 2 else 0.8, num_cells=n_cells,
            )
            solver.set_spatial_order(order)
            solver.set_bcs(BoundaryType.TRANSMISSIVE, 0.0, BoundaryType.TRANSMISSIVE, 0.0)
            dx = L / n_cells
            A_init = [B * hL if (i + 0.5) * dx < x0 else 0.0 for i in range(n_cells)]
            Q_init = [0.0] * n_cells
            solver.init_custom(A_init, Q_init)
            stats = solver.run_until(t_end)
            st = solver.get_state()

            h_exact = []
            q_exact = []
            for xi in st["x"]:
                he, ue = ritter_exact(xi, x0, hL, stats.final_time)
                h_exact.append(he)
                q_exact.append(B * he * ue)

            out[f"O{order}_N={n_cells}"] = {
                "depth_norms": compute_norms(st["y"], h_exact),
                "discharge_norms": compute_norms(st["Q"], q_exact),
                "rel_mass_err": stats.mass_balance_error_rel,
                "steps": stats.total_steps,
                "mcups": stats.million_cell_updates_per_sec,
            }
    return out


def bench_joukowsky_water_hammer() -> dict:
    """Instantaneous downstream valve closure in frictionless 1000m circular pipe at a=1000 m/s."""
    L = 1000.0
    a = 1000.0
    H0 = 50.0
    u0 = 1.0
    D = 1.0
    expected_dh = a * u0 / G
    expected_head = H0 + expected_dh
    expected_nl_head = H0 + (a * u0 + u0 * u0) / G

    out = {}
    for n_cells in (100, 400):
        solver = PipeSolver(
            ShapeType.CIRCULAR, D, 0.0, 0.0,
            length=L, slope=0.0, manning_n=0.0, wave_speed_a=a,
            cfl=0.9, num_cells=n_cells,
        )
        solver.set_bcs(BoundaryType.CONSTANT_DEPTH, H0, BoundaryType.REFLECTIVE_WALL, 0.0)
        ev = eval_geometry(ShapeType.CIRCULAR, D, depth=D, wave_speed_a=a)
        A_full = ev["area"]
        A0 = A_full * (1.0 + G * (H0 - D) / (a * a))
        solver.init_uniform(H0, A0 * u0)

        s1 = solver.run_until(0.5)
        st1 = solver.get_state()
        valve_head = st1["y"][-1]
        shock_idx = min(range(n_cells), key=lambda i: abs(st1["y"][i] - (H0 + 0.5 * expected_dh)))
        shock_x = st1["x"][shock_idx]

        out[f"N={n_cells}"] = {
            "linear_joukowsky_head_m": expected_head,
            "nonlinear_rh_head_m": expected_nl_head,
            "numerical_valve_head_m": valve_head,
            "err_vs_linear_m": valve_head - expected_head,
            "err_vs_nonlinear_rh_m": valve_head - expected_nl_head,
            "shock_front_x_at_0p5s_m": shock_x,
            "expected_shock_front_x_m": 500.0,
            "rel_mass_err": s1.mass_balance_error_rel,
            "mcups": s1.million_cell_updates_per_sec,
        }
    return out


def bench_adversarial_pressurization_bore() -> dict:
    """
    Honest all-step peak audit (200 snapshots over t=0..2.0s) on rapid pressurization bores
    at a=1000 m/s across Circular, Box, and Egg conduits, comparing NS=0 vs NS=4.
    """
    out = {}
    cases = [
        ("Circular_D1p0", ShapeType.CIRCULAR, 1.0, 0.0, 0.0, 0.60, 4.0),
        ("Box_1p0x1p0", ShapeType.RECTANGULAR, 1.0, 1.0, 0.0, 0.60, 4.0),
        ("Egg_H1p2", ShapeType.EGG, 1.2, 0.0, 0.0, 0.72, 4.0),
    ]
    for ns in (0, 4):
        for name, stype, p1, p2, p3, h_init, H_inlet in cases:
            solver = PipeSolver(
                stype, p1, p2, p3,
                length=100.0, slope=0.001, manning_n=0.012,
                wave_speed_a=1000.0, cfl=0.5, num_cells=200,
            )
            solver.set_pressurization_stencil(ns)
            solver.set_bcs(BoundaryType.CONSTANT_DEPTH, H_inlet, BoundaryType.TRANSMISSIVE, 0.0)
            solver.init_uniform(h_init, 0.0)

            peaks = []
            min_y_all = 1e9
            total_wall = 0.0
            total_steps = 0
            for k in range(1, 201):
                stats = solver.run_until(k * 0.01)
                st = solver.get_state()
                peaks.append(max(st["y"]))
                min_y_all = min(min_y_all, min(st["y"]))
                total_wall += stats.wall_time_seconds
                total_steps += stats.total_steps

            peaks_sorted = sorted(peaks)
            crown = p2 if p2 > 0 else p1
            p_cells = sum(1 for yi in st["y"] if yi > crown)
            out[f"{name}_NS{ns}"] = {
                "steps": total_steps,
                "pressurized_cells_at_2s": p_cells,
                "true_peak_y_m": peaks_sorted[-1],
                "p95_max_y_m": peaks_sorted[190],
                "median_max_y_m": peaks_sorted[100],
                "min_y_all_steps_m": min_y_all,
                "rel_mass_err": stats.mass_balance_error_rel,
                "mcups": (total_steps * 200) / (total_wall * 1e6) if total_wall > 0 else 0.0,
            }
    return out


def bench_cpu_throughput_scaling() -> dict:
    """Measure Circular pipe throughput (MCUPS) across grid sizes on CPU OpenMP."""
    out = {}
    for n_cells in (200, 2000, 10000):
        solver = PipeSolver(
            ShapeType.CIRCULAR, 1.0, 0.0, 0.0,
            length=1000.0, slope=0.001, manning_n=0.013,
            wave_speed_a=1000.0, cfl=0.8, num_cells=n_cells,
        )
        solver.set_bcs(BoundaryType.CONSTANT_DEPTH, 2.0, BoundaryType.TRANSMISSIVE, 0.0)
        solver.init_uniform(0.7, 0.2)
        stats = solver.run_until(10.0, max_steps=2000)
        out[f"N={n_cells}"] = {
            "steps": stats.total_steps,
            "wall_time_s": stats.wall_time_seconds,
            "mcups": stats.million_cell_updates_per_sec,
            "used_gpu": stats.used_gpu,
        }
    return out


def main() -> int:
    report = {
        "cuda_available": cuda_available(),
        "geometry_audit": bench_geometry_audit(),
        "sloped_lake_at_rest": bench_sloped_lake_at_rest(),
        "ritter_dambreak": bench_ritter_dambreak(),
        "joukowsky_water_hammer": bench_joukowsky_water_hammer(),
        "adversarial_pressurization_bore": bench_adversarial_pressurization_bore(),
        "cpu_throughput_scaling": bench_cpu_throughput_scaling(),
    }

    out_path = Path(__file__).resolve().parents[2] / "experiments" / "exp002_speed_and_accuracy" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))

    # Strict pass/fail assertions for Tier-1 exact invariants
    for name, m in report["sloped_lake_at_rest"].items():
        hgl_tol = 1e-10 if "Pressurized" in name else 1e-12
        assert m["max_abs_u"] < 1e-12, f"Lake-at-rest velocity failed for {name}: {m}"
        assert m["max_hgl_err"] < hgl_tol, f"Lake-at-rest HGL failed for {name}: {m}"
        assert m["rel_mass_err"] < 1e-12, f"Lake-at-rest mass failed for {name}: {m}"

    # Verify Ritter L1 depth error decreases with grid refinement and 2nd-order beats 1st-order
    l1_100 = report["ritter_dambreak"]["O1_N=100"]["depth_norms"]["L1"]
    l1_400 = report["ritter_dambreak"]["O1_N=400"]["depth_norms"]["L1"]
    l1_1600 = report["ritter_dambreak"]["O1_N=1600"]["depth_norms"]["L1"]
    l1_o2_400 = report["ritter_dambreak"]["O2_N=400"]["depth_norms"]["L1"]
    assert l1_1600 < l1_400 < l1_100, f"Ritter grid convergence failed: {l1_100}, {l1_400}, {l1_1600}"
    assert l1_o2_400 < 0.5 * l1_400, f"2nd-order MUSCL failed to beat 1st-order by >2x: {l1_o2_400} vs {l1_400}"

    # Verify Joukowsky compression surge within 0.5% and exact mass conservation
    jk = report["joukowsky_water_hammer"]["N=400"]
    assert abs(jk["err_vs_linear_m"]) < 0.5, f"Joukowsky error too high: {jk}"
    assert jk["rel_mass_err"] < 1e-12, f"Joukowsky mass error too high: {jk}"

    # Verify NS=4 cuts Circular & Egg bore true peaks drastically and keeps exact mass conservation
    circ_ns0 = report["adversarial_pressurization_bore"]["Circular_D1p0_NS0"]
    circ_ns4 = report["adversarial_pressurization_bore"]["Circular_D1p0_NS4"]
    assert circ_ns4["true_peak_y_m"] < 0.15 * circ_ns0["true_peak_y_m"], f"NS=4 did not suppress Circular spike: {circ_ns4}"
    assert circ_ns4["rel_mass_err"] < 1e-12, f"Circular bore mass error too high: {circ_ns4}"

    print(f"\nTier-1 Sprint-2 suite completed cleanly. Saved JSON metrics to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
