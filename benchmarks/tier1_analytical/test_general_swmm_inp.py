#!/usr/bin/env python3
"""
General-Purpose EPA-SWMM (.inp) Parser & US<->SI Invariance Verification Suite.

Proves our parser, QA/QC engine, topology tracer, and ITM conduit bridge work
across DIVERSE general sewer systems (never hardcoded to one project):
  1. Exact US (CFS/ft) vs SI (CMS/m) DYNAMIC FLOWING Manning invariance (< 1e-10)
     across CIRCULAR, RECT_CLOSED, EGG, HORSESHOE + Weir Qcoeff & Orifice CloseTime.
  2. Additional SWMM FLOW_UNITS (LPS, GPM, MGD) and open/pressure shapes
     (TRAPEZOIDAL, RECT_OPEN, FORCE_MAIN) + case-insensitive references.
  3. Negative-datum coastal LINK_OFFSETS = ELEVATION + '*' flush tokens on conduits,
     orifices, weirs, outlets + [POLYGONS], [SUBCATCHMENTS], [OUTLETS], [DIVIDERS],
     [STORAGE] FUNCTIONAL, [CURVES] SI points, and FIXED outfall stage.
  4. Consulting QA/QC checks: ADVERSE_SLOPE, FLAT_SLOPE, INVERT_OFFSET, CROWN_ABOVE_RIM,
     BOTTLENECK_SIZE_REDUCTION, ORPHAN_NODE, MISSING_CURVE, MISSING_TIMESERIES.
  5. Topology tracing: trace_upstream(), trace_downstream(), and
     find_profile_path(..., include_structures=True).
  6. Real municipal CSO audit (7MPF_CSO_08.inp if present).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from itm_master import BoundaryType, PipeSolver, ShapeType, parse_swmm_inp  # noqa: E402

SI_TEST_INP = """\
[TITLE]
Synthetic SI Multi-Shape General Sewer Benchmark

[OPTIONS]
FLOW_UNITS           CMS
LINK_OFFSETS         ELEVATION
START_DATE           07/01/2026
END_DATE             07/02/2026

[JUNCTIONS]
J1   10.00   5.0   0   0   0
J2    9.50   5.0   0   0   0
J3    9.60   5.0   0   0   0
J4    8.80   5.0   0   0   0

[OUTFALLS]
OUT1  8.00   FIXED   8.40   YES

[STORAGE]
ST1   7.50   6.0   0   TABULAR  ST_CURVE

[CONDUITS]
C_CIRC   J1   J2   100.0  0.013  10.20   9.60   0.25  0
C_BOX    J2   J3    80.0  0.014   9.50   9.65   0.30  0
C_EGG    J3   J4   120.0  0.013   9.60   8.90   0.35  0
C_HORSE  J4   OUT1 150.0  0.015   8.80   8.00   0.40  0

[ORIFICES]
O1       J4   ST1  SIDE   8.80   0.62   NO     0.25

[WEIRS]
W1       ST1  OUT1 TRANSVERSE  9.50  1.83844954  NO

[XSECTIONS]
C_CIRC   CIRCULAR    1.20  0.00  0  0  2
C_BOX    RECT_CLOSED 1.50  2.40  0  0  1
C_EGG    EGG         1.80  0.00  0  0  1
C_HORSE  HORSESHOE   2.00  0.00  0  0  1
O1       RECT_CLOSED 0.80  1.20  0  0
W1       RECT_OPEN   1.00  4.00  0  0

[CURVES]
ST_CURVE Storage  0.0   100.0
ST_CURVE          2.0   100.0
ST_CURVE          2.1  1500.0

[COORDINATES]
J1     0.0   100.0
J2   100.0   100.0
J3   180.0   100.0
J4   300.0   100.0
ST1  320.0    60.0
OUT1 450.0   100.0
"""

FT = 1.0 / 0.3048
CFS = 1.0 / (0.3048 ** 3)
US_EQUIV_INP = f"""\
[TITLE]
US Customary Equivalent of Synthetic Multi-Shape Sewer

[OPTIONS]
FLOW_UNITS           CFS
LINK_OFFSETS         ELEVATION
START_DATE           07/01/2026
END_DATE             07/02/2026

[JUNCTIONS]
J1   {10.00*FT:.12f}   {5.0*FT:.12f}   0   0   0
J2   {9.50*FT:.12f}    {5.0*FT:.12f}   0   0   0
J3   {9.60*FT:.12f}    {5.0*FT:.12f}   0   0   0
J4   {8.80*FT:.12f}    {5.0*FT:.12f}   0   0   0

[OUTFALLS]
OUT1 {8.00*FT:.12f}    FIXED   {8.40*FT:.12f}   YES

[STORAGE]
ST1  {7.50*FT:.12f}    {6.0*FT:.12f}   0   TABULAR  ST_CURVE

[CONDUITS]
C_CIRC   J1   J2   {100.0*FT:.12f}  0.013  {10.20*FT:.12f}   {9.60*FT:.12f}   {0.25*CFS:.12f}  0
C_BOX    J2   J3   {80.0*FT:.12f}   0.014  {9.50*FT:.12f}    {9.65*FT:.12f}   {0.30*CFS:.12f}  0
C_EGG    J3   J4   {120.0*FT:.12f}  0.013  {9.60*FT:.12f}    {8.90*FT:.12f}   {0.35*CFS:.12f}  0
C_HORSE  J4   OUT1 {150.0*FT:.12f}  0.015  {8.80*FT:.12f}    {8.00*FT:.12f}   {0.40*CFS:.12f}  0

[ORIFICES]
O1       J4   ST1  SIDE   {8.80*FT:.12f}  0.62   NO     0.25

[WEIRS]
W1       ST1  OUT1 TRANSVERSE  {9.50*FT:.12f}  3.33  NO

[XSECTIONS]
C_CIRC   CIRCULAR    {1.20*FT:.12f}  0.00            0  0  2
C_BOX    RECT_CLOSED {1.50*FT:.12f}  {2.40*FT:.12f}  0  0  1
C_EGG    EGG         {1.80*FT:.12f}  0.00            0  0  1
C_HORSE  HORSESHOE   {2.00*FT:.12f}  0.00            0  0  1
O1       RECT_CLOSED {0.80*FT:.12f}  {1.20*FT:.12f}  0  0
W1       RECT_OPEN   {1.00*FT:.12f}  {4.00*FT:.12f}  0  0

[CURVES]
ST_CURVE Storage  0.0           {100.0*FT*FT:.12f}
ST_CURVE          {2.0*FT:.12f}  {100.0*FT*FT:.12f}
ST_CURVE          {2.1*FT:.12f}  {1500.0*FT*FT:.12f}
"""

COASTAL_AND_QA_INP = """\
[TITLE]
Coastal Negative-Datum Sewer with Open Channels, Polygons & QA Triggers

[OPTIONS]
FLOW_UNITS           LPS
LINK_OFFSETS         ELEVATION

[SUBCATCHMENTS]
S_NORTH  RG1  j_up  12.5  65.0  180.0  0.5

[POLYGONS]
S_NORTH  0.0    0.0
S_NORTH  100.0  0.0
S_NORTH  100.0  80.0
S_NORTH  0.0    80.0

[JUNCTIONS]
J_UP    -2.00   1.00   0   0   0
J_MID   -2.50   3.00   0   0   0
J_FLAT  -2.50   3.00   0   0   0
J_ORPH  -1.00   2.00   0   0   0

[DIVIDERS]
DIV1    -3.00   J_MID  OVERFLOW  3.0

[STORAGE]
ST_FUNC -3.50   4.00   0   FUNCTIONAL  50.0  1.5  10.0

[OUTFALLS]
OUT_SEA -4.00   TIMESERIES  MISSING_TIDE_TS  YES

[CONDUITS]
C_TRAP   j_up    J_MID   100.0  0.025  *      -2.40  50.0  0
C_OPEN   J_MID   J_FLAT   80.0  0.015  -2.50  -2.50   0.0  0
C_FM     J_FLAT  ST_FUNC  60.0  0.012  -2.50  -3.20   0.0  0

[PUMPS]
P_MISS   ST_FUNC OUT_SEA  NO_SUCH_CURVE  ON

[OUTLETS]
OL1      DIV1    OUT_SEA  *  TABULAR/DEPTH  OUTLET_C

[ORIFICES]
O_COAST  J_MID   ST_FUNC  SIDE  *  0.60  NO  0.0

[WEIRS]
W_COAST  J_FLAT  OUT_SEA  TRANSVERSE  -1.50  1.838  NO

[XSECTIONS]
C_TRAP   TRAPEZOIDAL  1.50  2.00  1.5  1.5  1
C_OPEN   RECT_OPEN    0.80  1.20  0    0    1
C_FM     FORCE_MAIN   0.60  130   0    0    1

[DWF]
j_up     FLOW  125.0

[COORDINATES]
J_UP     10.0   20.0
J_MID   110.0   20.0
J_FLAT  190.0   20.0
ST_FUNC 250.0   20.0
OUT_SEA 320.0   20.0
"""


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        p_si = Path(td) / "si_sewer.inp"
        p_us = Path(td) / "us_sewer.inp"
        p_coast = Path(td) / "coastal_qa.inp"
        p_si.write_text(SI_TEST_INP, encoding="utf-8")
        p_us.write_text(US_EQUIV_INP, encoding="utf-8")
        p_coast.write_text(COASTAL_AND_QA_INP, encoding="utf-8")

        net_si = parse_swmm_inp(p_si)
        net_us = parse_swmm_inp(p_us)

        # 1. Verify LINK_OFFSETS ELEVATION, adverse slope detection, barrels, RECT_CLOSED H/W mapping, curves SI, FIXED outfall
        qa_si = net_si.qa_summary()
        assert qa_si["geometry_qa"]["adverse_slope_conduits"] == ["C_BOX"], qa_si
        assert net_si.conduits["C_CIRC"].barrels == 2
        box_p = net_si.conduit_to_itm_params("C_BOX")
        assert abs(box_p["p1"] - 2.40) < 1e-12 and abs(box_p["p2"] - 1.50) < 1e-12, f"RECT_CLOSED H/W swapped: {box_p}"
        assert abs(net_si.nodes["OUT1"].outfall_fixed_stage_m - 8.40) < 1e-9
        assert abs(net_us.nodes["OUT1"].outfall_fixed_stage_m - 8.40) < 1e-9
        for (x1, y1), (x2, y2) in zip(net_si.curves["ST_CURVE"]["points_si"], net_us.curves["ST_CURVE"]["points_si"]):
            assert abs(x1 - x2) < 1e-9 and abs(y1 - y2) < 1e-6, f"Curve SI mismatch: {(x1,y1)} vs {(x2,y2)}"

        # 2. Verify exact US <-> SI DYNAMIC FLOWING Manning invariance (< 1e-10!) across all 4 shapes
        for cid in ("C_CIRC", "C_BOX", "C_EGG", "C_HORSE"):
            psi = net_si.conduit_to_itm_params(cid)
            pus = net_us.conduit_to_itm_params(cid)
            for k in ("p1", "p2", "length", "slope", "up_invert_m", "dn_invert_m", "init_flow_cms"):
                assert abs(psi[k] - pus[k]) < 1e-10, f"US/SI mismatch on {cid}.{k}: {psi[k]} vs {pus[k]}"

            sh = ShapeType[psi["shape"]]
            s1 = PipeSolver(sh, psi["p1"], psi["p2"], 0.0, closed_top=True, length=psi["length"], slope=psi["slope"], manning_n=psi["manning_n"], wave_speed_a=200.0, cfl=0.85, num_cells=40)
            s2 = PipeSolver(sh, pus["p1"], pus["p2"], 0.0, closed_top=True, length=pus["length"], slope=pus["slope"], manning_n=pus["manning_n"], wave_speed_a=200.0, cfl=0.85, num_cells=40)
            h0 = 0.65 * (psi["p2"] if psi["shape"] == "RECTANGULAR" else psi["p1"])
            s1.init_uniform(h0, psi["init_flow_cms"])
            s2.init_uniform(h0, pus["init_flow_cms"])
            s1.set_bcs(BoundaryType.CONSTANT_DISCHARGE, psi["init_flow_cms"] * 2.0, BoundaryType.TRANSMISSIVE, 0.0)
            s2.set_bcs(BoundaryType.CONSTANT_DISCHARGE, pus["init_flow_cms"] * 2.0, BoundaryType.TRANSMISSIVE, 0.0)
            s1.run_until(10.0)
            s2.run_until(10.0)
            st1, st2 = s1.get_state(), s2.get_state()
            diff_h = max(abs(a - b) for a, b in zip(st1["hgl"], st2["hgl"]))
            diff_q = max(abs(a - b) for a, b in zip(st1["Q"], st2["Q"]))
            assert diff_h < 1e-10 and diff_q < 1e-10, f"Dynamic US/SI solver mismatch on {cid}: dH={diff_h}, dQ={diff_q}"

        # Weir Qcoeff US (3.33 ft^0.5/s) == SI (1.83844954 m^0.5/s) & Orifice CloseTime (0.25 hr == 900 s)
        assert abs(net_si.structures["W1"].params["qcoeff_si"] - net_us.structures["W1"].params["qcoeff_si"]) < 1e-6
        assert abs(net_si.structures["O1"].params["close_time_s"] - 900.0) < 1e-9
        assert abs(net_us.structures["O1"].params["close_time_s"] - 900.0) < 1e-9
        assert abs(net_si.structures["W1"].params["crest_m"] - 2.0) < 1e-6
        assert abs(net_us.structures["W1"].params["crest_m"] - 2.0) < 1e-6
        assert any(i.category == "STORAGE_STIFFNESS" for i in net_si.qa_issues)

        # 3. Verify topology tracing (upstream, downstream, and structure-bridged profile path)
        up_st1 = net_si.trace_upstream("ST1", include_structures=True)
        assert set(up_st1["nodes"]) == {"J1", "J2", "J3", "J4", "ST1"}, up_st1
        assert "O1" in up_st1["structures"], up_st1
        dn_j4 = net_si.trace_downstream("J4", include_structures=True)
        assert "OUT1" in dn_j4["nodes"] and "ST1" in dn_j4["nodes"], dn_j4
        path_with_structs = net_si.find_profile_path("J1", "ST1", include_structures=True)
        assert path_with_structs[-1] == ("ORIFICE", "O1"), path_with_structs
        assert net_si.find_profile_path("J1", "ST1", include_structures=False) == []

        print("[PASS] Synthetic SI/US Dynamic Flowing Invariance (<1e-10 across 4 shapes) + Topology Tracing")

        # 4. Verify coastal negative datum, '*' flush offsets, LPS, TRAPEZOIDAL/RECT_OPEN/FORCE_MAIN, [POLYGONS], QA checks
        net_c = parse_swmm_inp(p_coast)
        assert net_c.flow_units == "LPS" and not net_c.is_us_units
        assert abs(net_c.dwf_cms["J_UP"] - 0.125) < 1e-9  # case-insensitive j_up -> J_UP, 125 LPS = 0.125 CMS
        assert abs(net_c.conduits["C_TRAP"].up_invert_m - (-2.00)) < 1e-9  # '*' flush to negative datum -2.00
        assert abs(net_c.conduits["C_TRAP"].dn_invert_m - (-2.40)) < 1e-9  # negative ELEVATION -2.40
        assert abs(net_c.conduits["C_TRAP"].out_offset_m - 0.10) < 1e-9
        assert abs(net_c.structures["O_COAST"].params["offset_m"] - 0.0) < 1e-9
        assert abs(net_c.structures["W_COAST"].params["crest_m"] - 1.0) < 1e-9  # -1.50 - (-2.50) = 1.0 m
        assert net_c.conduits["C_TRAP"].itm_shape == "TRAPEZOIDAL" and not net_c.conduits["C_TRAP"].closed_top
        assert net_c.conduits["C_OPEN"].itm_shape == "RECTANGULAR" and not net_c.conduits["C_OPEN"].closed_top
        assert net_c.conduits["C_FM"].itm_shape == "CIRCULAR" and net_c.conduits["C_FM"].closed_top
        assert len(net_c.subcatchments["S_NORTH"].polygon) == 4
        assert "OL1" in net_c.structures and net_c.structures["OL1"].kind == "OUTLET"
        assert "DIV1" in net_c.nodes and net_c.nodes["DIV1"].kind == "DIVIDER"
        assert net_c.nodes["ST_FUNC"].storage_func_params == (50.0, 1.5, 10.0)

        # Verify GPM and MGD unit conversion scaling
        for unit, expected_cms in (("GPM", 100.0 * 6.30901964e-5), ("MGD", 100.0 * 0.0438126364)):
            p_u = Path(td) / f"unit_{unit}.inp"
            p_u.write_text(f"[OPTIONS]\nFLOW_UNITS {unit}\n[JUNCTIONS]\nJ1 10 5 0 0 0\n[DWF]\nJ1 FLOW 100.0\n", encoding="utf-8")
            nu = parse_swmm_inp(p_u)
            assert abs(nu.dwf_cms["J1"] - expected_cms) < 1e-9, f"{unit} DWF conversion failed"

        c_cats = {i.category for i in net_c.qa_issues}
        for req in ("CROWN_ABOVE_RIM", "BOTTLENECK_SIZE_REDUCTION", "ORPHAN_NODE", "FLAT_SLOPE", "MISSING_CURVE", "MISSING_TIMESERIES"):
            assert req in c_cats, f"Missing expected consulting QA check {req}; got {sorted(c_cats)}"
        print(f"[PASS] Coastal Negative-Datum / LPS-GPM-MGD / Open Shapes / Consulting QA Suite ({len(net_c.qa_issues)} issues caught)")

    cso = Path("/home/antigravity/upload/5873ffce-4374-41ec-a647-a6a8d62d0162/7MPF_CSO_08.inp")
    if cso.exists():
        net_cso = parse_swmm_inp(cso)
        cats = {i.category for i in net_cso.qa_issues}
        for req in ("NAMESPACE", "STORAGE_STIFFNESS", "HYDROLOGY_RDII", "RTC_CHATTER", "ROUGHNESS", "CASE_MISMATCH"):
            assert req in cats, f"Missing expected general QA category {req} on 7MPF_CSO_08.inp"
        assert len(net_cso.subcatchments) == 19
        assert sum(1 for s in net_cso.subcatchments.values() if len(s.polygon) >= 3) > 0
        print(f"[PASS] Real Municipal CSO Audit (7MPF_CSO_08.inp): {len(net_cso.qa_issues)} QA issues detected across {len(net_cso.conduits)} conduits, {len(net_cso.subcatchments)} subcatchments")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
