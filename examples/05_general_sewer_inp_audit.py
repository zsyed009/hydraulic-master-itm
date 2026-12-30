#!/usr/bin/env python3
"""
Example 05: General-Purpose EPA-SWMM (.inp) Sewer QA/QC Audit & C++20 ITM Reach Stress Test.

Works on ANY standard EPA-SWMM 5 .inp file (US Customary CFS/ft or SI CMS/m):
  1. Parses all junctions, outfalls, storage units, conduits, pumps, orifices,
     weirs, curves, timeseries, control rules, DWF/RDII/subcatchments, and coordinates.
  2. Runs automated consulting-grade QA/QC checks (adverse/flat slopes, invert offsets,
     cross-namespace Node/Link ID collisions, stepped storage jumps, zero-deadband pump
     chatter, RDII month mismatches, extreme Manning roughness, explicit CFL economics).
  3. Extracts the longest trunklines and runs live C++20 libitm_core tests (exact
     well-balanced Lake-at-Rest + mixed-flow surcharge bores) on every supported conduit.

Usage:
    python3 examples/05_general_sewer_inp_audit.py /path/to/any_model.inp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from itm_master import BoundaryType, CavitationModel, PipeSolver, ShapeType, parse_swmm_inp  # noqa: E402


def audit_and_stress_test(inp_path: str | Path) -> dict:
    net = parse_swmm_inp(inp_path)
    qa = net.qa_summary()

    print("=" * 78)
    print(f"HYDRAULIC MASTER — GENERAL SEWER .INP AUDIT: {Path(inp_path).name}")
    print("=" * 78)
    print(f"Title       : {net.title}")
    print(f"Units       : {net.flow_units} ({'US Customary -> converted to SI fp64' if net.is_us_units else 'SI'}) | Offsets: {net.link_offsets_mode}")
    c = qa["counts"]
    print(
        f"Inventory   : {c['junctions']} Junctions | {c['outfalls']} Outfalls | {c['storage']} Storage | "
        f"{c['conduits']} Conduits | {c['pumps']} Pumps | {c['orifices']} Orifices | {c['weirs']} Weirs"
    )
    print(
        f"Hydrology   : {c['subcatchments']} Subcatchments | {c['dwf_nodes']} DWF Nodes "
        f"({qa['geometry_qa']['total_dwf_cms']:.4f} m^3/s) | {c['rdii_nodes']} RDII | {c['control_rules']} RTC Rules"
    )

    cfl = qa["explicit_cfl_estimate"]
    print(
        f"Explicit CFL: min L = {qa['geometry_qa']['min_conduit_length_m']} m (dx ~ {cfl['assumed_dx_min_m']} m) -> "
        f"dt(a=1000) = {cfl['dt_at_a1000_ms']} ms ({cfl['steps_per_hour_a1000']:,} steps/hr) | "
        f"dt(a=100) = {cfl['dt_at_a100_ms']} ms ({cfl['steps_per_hour_a100']:,} steps/hr)"
    )

    print(f"\nAutomated QA/QC Findings ({len(qa['qa_issues'])}):")
    for issue in qa["qa_issues"]:
        print(f"  [{issue['severity']:5s}] [{issue['category']:17s}] {issue['entity']}: {issue['message']}")

    print("\nTop 3 Conduit Trunk Paths:")
    trunks = []
    for idx, (tlen, path) in enumerate(net.longest_conduit_trunks(3), 1):
        nodes_chain = [net.conduits[path[0]].from_node] + [net.conduits[cid].to_node for cid in path]
        trunks.append({"rank": idx, "pipes": len(path), "length_m": round(tlen, 2), "nodes": nodes_chain})
        print(f"  #{idx}: {len(path):2d} pipes | {tlen:7.1f} m | {' -> '.join(nodes_chain)}")

    print("\nLive C++20 libitm_core Single-Reach Stress Tests (All Supported Conduits):")
    tested = 0
    max_lake_q = 0.0
    max_mass_a100 = 0.0
    max_mass_a1000 = 0.0
    mcups_a100, mcups_a1000 = [], []
    high_spikes_a1000 = []

    for cid, cond in net.conduits.items():
        if not cond.supported_shape or cond.length_m <= 0:
            continue
        tested += 1
        p = net.conduit_to_itm_params(cid)
        shape = ShapeType[p["shape"]]
        crown_h = p["p2"] if shape == ShapeType.RECTANGULAR else p["p1"]
        n_cells = max(16, min(80, int(round(p["length"] / 5.0))))

        # 1. Exact Well-Balanced Lake-at-Rest (10 s)
        s_lar = PipeSolver(
            shape, p["p1"], p["p2"], p["p3"], closed_top=p["closed_top"],
            length=p["length"], slope=p["slope"], manning_n=p["manning_n"],
            wave_speed_a=100.0, cfl=0.85, num_cells=n_cells,
        )
        s_lar.init_lake_at_rest(abs(p["slope"]) * p["length"] + 0.65 * crown_h)
        s_lar.set_bcs(BoundaryType.REFLECTIVE_WALL, 0.0, BoundaryType.REFLECTIVE_WALL, 0.0)
        s_lar.run_until(10.0)
        max_lake_q = max(max_lake_q, max(abs(q) for q in s_lar.get_state()["Q"]))

        # 2. Mixed-Flow Surcharge Bore (a = 100 m/s, 60 s, NS = 4)
        s_100 = PipeSolver(
            shape, p["p1"], p["p2"], p["p3"], closed_top=p["closed_top"],
            length=p["length"], slope=p["slope"], manning_n=p["manning_n"],
            wave_speed_a=100.0, cfl=0.85, num_cells=n_cells,
        )
        s_100.set_pressurization_stencil(4)
        s_100.set_cavitation(CavitationModel.NONE_VENTILATED)
        s_100.init_uniform(0.35 * crown_h, 0.5)
        s_100.set_bcs(BoundaryType.CONSTANT_DEPTH, 2.5 * crown_h, BoundaryType.TRANSMISSIVE, 0.0)
        r100 = s_100.run_until(60.0)
        max_mass_a100 = max(max_mass_a100, r100.mass_balance_error_rel)
        mcups_a100.append(r100.million_cell_updates_per_sec)

        # 3. High-Speed Acoustic Surcharge Bore (a = 1000 m/s, 10 s, NS = 4)
        s_1000 = PipeSolver(
            shape, p["p1"], p["p2"], p["p3"], closed_top=p["closed_top"],
            length=p["length"], slope=p["slope"], manning_n=p["manning_n"],
            wave_speed_a=1000.0, cfl=0.85, num_cells=n_cells,
        )
        s_1000.set_pressurization_stencil(4)
        s_1000.set_cavitation(CavitationModel.NONE_VENTILATED)
        s_1000.init_uniform(0.50 * crown_h, 0.5)
        s_1000.set_bcs(BoundaryType.CONSTANT_DEPTH, 2.5 * crown_h, BoundaryType.TRANSMISSIVE, 0.0)
        r1000 = s_1000.run_until(10.0)
        max_mass_a1000 = max(max_mass_a1000, r1000.mass_balance_error_rel)
        mcups_a1000.append(r1000.million_cell_updates_per_sec)
        ratio = r1000.peak_head_ever / (2.5 * crown_h)
        if ratio > 10.0:
            high_spikes_a1000.append({
                "link": cid, "shape": p["swmm_shape"], "length_m": round(p["length"], 1),
                "crown_h_m": round(crown_h, 2), "slope": round(p["slope"], 5),
                "n_cells": n_cells, "peak_head_m": round(r1000.peak_head_ever, 1),
                "peak_to_bc_ratio": round(ratio, 2),
            })

    high_spikes_a1000.sort(key=lambda x: x["peak_to_bc_ratio"], reverse=True)
    print(f"  Conduits tested          : {tested} / {len(net.conduits)}")
    print(f"  Lake-at-Rest max |Q|     : {max_lake_q:.3e} m^3/s")
    print(f"  Bore a=100 m/s  (NS=4)   : max rel mass err = {max_mass_a100:.3e} | mean = {sum(mcups_a100)/max(1,len(mcups_a100)):.1f} MCUPS")
    print(f"  Bore a=1000 m/s (NS=4)   : max rel mass err = {max_mass_a1000:.3e} | mean = {sum(mcups_a1000)/max(1,len(mcups_a1000)):.1f} MCUPS")
    print(f"  [HONEST FINDING] {len(high_spikes_a1000)} conduit(s) spiked >10x BC at a=1000 m/s on coarse grids:")
    for sp in high_spikes_a1000[:5]:
        print(f"    - {sp['link']:10s} ({sp['shape']:11s}, L={sp['length_m']}m, S0={sp['slope']}, N={sp['n_cells']}): peak = {sp['peak_head_m']} m ({sp['peak_to_bc_ratio']}x BC)")

    print("\nHonest Engine Gaps Required for Full Coupled Network Routing:")
    for gap in qa["current_engine_gaps_for_full_network"]:
        print(f"  - {gap}")

    return {
        "qa": qa,
        "trunks": trunks,
        "reach_stress_test": {
            "conduits_tested": tested,
            "lake_at_rest_max_abs_q": max_lake_q,
            "bore_a100_max_rel_mass_err": max_mass_a100,
            "bore_a1000_max_rel_mass_err": max_mass_a1000,
            "high_spikes_a1000_top5": high_spikes_a1000[:5],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit any EPA-SWMM .inp sewer file and run C++20 ITM reach stress tests.")
    parser.add_argument("inp_file", help="Path to any EPA-SWMM 5 .inp file")
    parser.add_argument("--json-out", help="Optional path to save JSON report")
    args = parser.parse_args()

    res = audit_and_stress_test(args.inp_file)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\nSaved audit JSON to: {args.json_out}")


if __name__ == "__main__":
    main()
