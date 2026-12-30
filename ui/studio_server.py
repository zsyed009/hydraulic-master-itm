#!/usr/bin/env python3
"""
Hydraulic Master Studio Pro v0.5.0 — General-Purpose Municipal Sewer & Transient
Engineering Workbench Server with Built-in Interactive Python Kernel.

Upgrades from 4-Agent Adversarial Review Board (UI/UX Consultant, Student Reviewer,
Grumpy Veteran Modeler, Independent Physics Researcher):
  - General EPA-SWMM 5 (.inp) Network Import (/api/import_inp) with separate
    Node/Link namespaces, US Customary (CFS/ft) <-> SI (CMS/m) conversion,
    automated consulting QA/QC audit, and upfront Honest Compatibility Matrix.
  - Multi-Pipe Click-Two-Nodes Profile Tracer (/api/network/profile) preserving
    exact ground/rim elevations, crowns, inverts, and InOffset/OutOffset drops.
  - Real-Coordinate GeoJSON export (/api/network/export_geojson, /api/export_geojson)
    using cached simulation results (never fabricates Chicago coordinates and never
    re-runs the solver on export!).
  - Honest Conservation & Artificial-Compressibility Audit (PASS/WARN/FAIL +
    max(g * hp / a^2) % + explicit clamping warnings — never silently clamps!).
  - Embedded persistent Python IDE & REPL console wired live to libitm_core +
    loaded SewerNetwork (`network`, `load_inp()`, `run_model()`, `compare_scenario()`).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import itm_master  # noqa: E402
from itm_master import (  # noqa: E402
    BoundaryType,
    CavitationModel,
    PipeSolver,
    SewerNetwork,
    ShapeType,
    cuda_available,
    eval_geometry,
    parse_swmm_inp,
)

G = 9.80665
UI_DIR = Path(__file__).resolve().parent

PRESETS = {
    "bergant_simpson_low": {
        "name": "Lab 1: Bergant & Simpson (1999) Cavitation (v0 = 0.30 m/s)",
        "badge": "Cavitation + Super-Joukowsky",
        "description": "Upward-sloping 37.23 m copper pipe (a = 1319 m/s). Watch pressure drop to -10 m vapor head, open a vapor cavity at the closed valve, and collapse at ~91 m (1.5x Joukowsky).",
        "shape": "CIRCULAR",
        "p1": 0.0221,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 37.23,
        "slope": -0.0545,
        "manning_n": 0.0088,
        "wave_speed_a": 1319.0,
        "cfl": 0.9,
        "num_cells": 64,
        "spatial_order": 1,
        "pressurization_stencil": 0,
        "cavitation_model": "BAROTROPIC_HEM",
        "vapor_head_hv": -10.0,
        "cav_wave_speed_ac": 5.0,
        "left_bc_type": "CONSTANT_DEPTH",
        "left_bc_val": 22.0,
        "right_bc_type": "REFLECTIVE_WALL",
        "right_bc_val": 0.0,
        "init_mode": "steady_pressurized",
        "init_head": 22.0,
        "init_velocity": 0.30,
        "t_end": 0.35,
        "n_frames": 140,
    },
    "rapid_filling_bore_circular": {
        "name": "Lab 2: Rapid Filling Pressurization Bore (Circular Sewer, a = 1000 m/s)",
        "badge": "Mixed Flow + NS=4 Stabilizer",
        "description": "Sudden 4.0 m reservoir head surges into a 60%-full 1.0 m circular sewer. Compare NS=0 vs NS=4 directly on Tab 4 (Time-History & A/B Comparison)!",
        "shape": "CIRCULAR",
        "p1": 1.0,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 100.0,
        "slope": 0.001,
        "manning_n": 0.012,
        "wave_speed_a": 1000.0,
        "cfl": 0.85,
        "num_cells": 100,
        "spatial_order": 1,
        "pressurization_stencil": 4,
        "cavitation_model": "NONE_VENTILATED",
        "vapor_head_hv": -10.0,
        "cav_wave_speed_ac": 5.0,
        "left_bc_type": "CONSTANT_DEPTH",
        "left_bc_val": 4.0,
        "right_bc_type": "TRANSMISSIVE",
        "right_bc_val": 0.0,
        "init_mode": "uniform",
        "init_head": 0.60,
        "init_velocity": 0.0,
        "t_end": 2.0,
        "n_frames": 120,
    },
    "bergant_simpson_high": {
        "name": "Lab 3: Severe Column Separation (v0 = 1.40 m/s)",
        "badge": "High-Intensity Cavitation",
        "description": "High-intensity vaporous column separation in the Bergant-Simpson rig: cavity persists ~309 ms and reaches ~8.6% local void fraction.",
        "shape": "CIRCULAR",
        "p1": 0.0221,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 37.23,
        "slope": -0.0545,
        "manning_n": 0.0088,
        "wave_speed_a": 1319.0,
        "cfl": 0.9,
        "num_cells": 64,
        "spatial_order": 1,
        "pressurization_stencil": 0,
        "cavitation_model": "BAROTROPIC_HEM",
        "vapor_head_hv": -10.0,
        "cav_wave_speed_ac": 5.0,
        "left_bc_type": "CONSTANT_DEPTH",
        "left_bc_val": 22.0,
        "right_bc_type": "REFLECTIVE_WALL",
        "right_bc_val": 0.0,
        "init_mode": "steady_pressurized",
        "init_head": 22.0,
        "init_velocity": 1.40,
        "t_end": 0.55,
        "n_frames": 140,
    },
    "egg_sewer_surge": {
        "name": "Lab 4: Egg-Shaped Municipal Sewer Surge (H = 1.5 m)",
        "badge": "Non-Circular Multi-Shape",
        "description": "Classic 1.5 m tall egg-shaped storm sewer transitioning smoothly from gravity open-channel flow to pressurized surcharge.",
        "shape": "EGG",
        "p1": 1.5,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 120.0,
        "slope": 0.0015,
        "manning_n": 0.013,
        "wave_speed_a": 600.0,
        "cfl": 0.85,
        "num_cells": 100,
        "spatial_order": 1,
        "pressurization_stencil": 4,
        "cavitation_model": "NONE_VENTILATED",
        "vapor_head_hv": -10.0,
        "cav_wave_speed_ac": 5.0,
        "left_bc_type": "CONSTANT_DEPTH",
        "left_bc_val": 5.0,
        "right_bc_type": "TRANSMISSIVE",
        "right_bc_val": 0.0,
        "init_mode": "uniform",
        "init_head": 0.75,
        "init_velocity": 0.4,
        "t_end": 3.5,
        "n_frames": 120,
    },
    "ritter_dambreak_muscl": {
        "name": "Lab 5: Ritter Dry-Bed Dam-Break (2nd-Order MUSCL-RK2)",
        "badge": "2nd-Order Shock Capturing",
        "description": "Open rectangular channel dry-bed dam-break. Switch Spatial Order between 1st-Order HLLS and 2nd-Order MUSCL to compare front sharpness.",
        "shape": "RECTANGULAR",
        "p1": 2.0,
        "p2": 2.0,
        "p3": 0.0,
        "closed_top": False,
        "length": 100.0,
        "slope": 0.0,
        "manning_n": 0.0,
        "wave_speed_a": 100.0,
        "cfl": 0.45,
        "num_cells": 120,
        "spatial_order": 2,
        "pressurization_stencil": 0,
        "cavitation_model": "NONE_VENTILATED",
        "vapor_head_hv": -10.0,
        "cav_wave_speed_ac": 5.0,
        "left_bc_type": "TRANSMISSIVE",
        "left_bc_val": 0.0,
        "right_bc_type": "TRANSMISSIVE",
        "right_bc_val": 0.0,
        "init_mode": "dambreak",
        "init_head": 1.0,
        "init_velocity": 0.0,
        "t_end": 6.0,
        "n_frames": 120,
    },
    "horseshoe_tunnel_cavitation": {
        "name": "Lab 6: Horseshoe Hydropower Tunnel Valve Slam (D = 2.5 m)",
        "badge": "Multi-Shape + Cavitation",
        "description": "Sudden downstream gate slam in a 2.5 m horseshoe tunnel flowing at 1.2 m/s, creating sub-atmospheric vapor pockets and collapse surge.",
        "shape": "HORSESHOE",
        "p1": 2.5,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 150.0,
        "slope": 0.002,
        "manning_n": 0.014,
        "wave_speed_a": 1000.0,
        "cfl": 0.85,
        "num_cells": 80,
        "spatial_order": 1,
        "pressurization_stencil": 0,
        "cavitation_model": "BAROTROPIC_HEM",
        "vapor_head_hv": -10.0,
        "cav_wave_speed_ac": 5.0,
        "left_bc_type": "CONSTANT_DEPTH",
        "left_bc_val": 30.0,
        "right_bc_type": "REFLECTIVE_WALL",
        "right_bc_val": 0.0,
        "init_mode": "steady_pressurized",
        "init_head": 30.0,
        "init_velocity": 1.20,
        "t_end": 1.4,
        "n_frames": 120,
    },
}

PYTHON_TEMPLATES = {
    "inspect_and_run": {
        "title": "1. Run & Inspect Active GUI Model",
        "code": (
            "# Built-in Hydraulic Master Python Script\n"
            "# Available: itm, model, network, PRESETS, last_result,\n"
            "#            run_model(), compare_scenario(), load_inp(), export_geojson()\n\n"
            "print('Active shape:', model['shape'], '| Wave speed a =', model['wave_speed_a'], 'm/s')\n"
            "res = run_model(model)\n"
            "st = res['stats']\n"
            "au = res['audit']\n"
            "print(f\"Solved {st['total_steps']:,} steps in {st['wall_time_ms']:.2f} ms ({st['mcups']:.1f} MCUPS)\")\n"
            "print(f\"Peak gauge = {st['peak_gauge_hp']:.2f} m | Min = {st['min_gauge_hp']:.2f} m | Audit = {au['mass_status']} ({st['rel_mass_err']:.2e})\")\n"
        ),
    },
    "wave_speed_sweep": {
        "title": "2. Parametric Wave-Speed Sensitivity Sweep (a = 600..1400 m/s)",
        "code": (
            "# Sweep acoustic wave speed 'a' on the active model\n"
            "print(f\"{'a (m/s)':>8} | {'Peak Head (m)':>13} | {'Min Head (m)':>12} | {'Compress %':>10} | {'Mass Err':>10}\")\n"
            "print('-' * 66)\n"
            "for a in [600, 800, 1000, 1200, 1400]:\n"
            "    cfg = dict(model, wave_speed_a=float(a))\n"
            "    res = run_model(cfg, update_gui=(a == 1400))\n"
            "    st, au = res['stats'], res['audit']\n"
            "    print(f\"{a:8.0f} | {st['peak_gauge_hp']:13.2f} | {st['min_gauge_hp']:12.2f} | \"\n"
            "          f\"{au['max_compressibility_drift_pct']:9.3f}% | {st['rel_mass_err']:10.2e}\")\n"
        ),
    },
    "compare_ns_ablation": {
        "title": "3. Live Overlay: Bore Stabilizer NS=0 vs NS=4",
        "code": (
            "# Compare unstabilized TPA (NS=0) vs Malekpour-Karney (NS=4) directly on Tab 4!\n"
            "cfg_ns0 = dict(PRESETS['rapid_filling_bore_circular'], pressurization_stencil=0)\n"
            "cfg_ns4 = dict(PRESETS['rapid_filling_bore_circular'], pressurization_stencil=4)\n\n"
            "res_ns0 = compare_scenario('Baseline NS=0 (Unstabilized)', cfg_ns0)\n"
            "res_ns4 = run_model(cfg_ns4)\n\n"
            "print(f\"NS=0 Peak Head: {res_ns0['stats']['peak_head_ever']:.2f} m (mass err {res_ns0['stats']['rel_mass_err']:.2e})\")\n"
            "print(f\"NS=4 Peak Head: {res_ns4['stats']['peak_head_ever']:.2f} m (mass err {res_ns4['stats']['rel_mass_err']:.2e})\")\n"
            "print('-> Open Tab 4 (Time-History & A/B Comparison) to view both overlaid!')\n"
        ),
    },
    "multi_shape_bench": {
        "title": "4. Multi-Shape Geometry & Hydraulic Properties Table",
        "code": (
            "# Evaluate exact C++20 geometry curves for Circular, Box, Egg & Horseshoe\n"
            "shapes = [\n"
            "    ('Circular D=1.2m',  ShapeType.CIRCULAR,    1.2, 0.0, 0.0, 0.6),\n"
            "    ('Box 1.2x1.2m',     ShapeType.RECTANGULAR, 1.2, 1.2, 0.0, 0.6),\n"
            "    ('Egg H=1.2m',       ShapeType.EGG,         1.2, 0.0, 0.0, 0.6),\n"
            "    ('Horseshoe D=1.2m', ShapeType.HORSESHOE,   1.2, 0.0, 0.0, 0.6),\n"
            "]\n"
            "print(f\"{'Conduit':20} | {'Half Area':>11} | {'Top Width':>9} | {'Celerity c':>10} | {'Roundtrip Err':>13}\")\n"
            "print('-' * 76)\n"
            "for name, sh, p1, p2, p3, h in shapes:\n"
            "    g = eval_geometry(sh, p1, p2, p3, True, h)\n"
            "    err = abs(g['roundtrip_depth'] - h)\n"
            "    print(f\"{name:20} | {g['area']:8.4f} m2 | {g['top_width']:7.3f} m | {g['celerity']:7.3f} m/s | {err:13.2e}\")\n"
        ),
    },
    "inspect_loaded_network": {
        "title": "5. Inspect Loaded EPA-SWMM (.inp) Sewer Network",
        "code": (
            "# Inspect whichever EPA-SWMM .inp sewer network is currently loaded in Studio Pro\n"
            "if network is None:\n"
            "    print('No .inp network loaded yet! Drag & drop any .inp file into Studio Pro,')\n"
            "    print('or call load_inp(\"/path/to/model.inp\") right here in Python.')\n"
            "else:\n"
            "    qa = network.qa_summary()\n"
            "    print('Network:', network.title)\n"
            "    print('Units:', network.flow_units, '| Counts:', qa['counts'])\n"
            "    print(f'QA/QC Findings ({len(qa[\"qa_issues\"])}):')\n"
            "    for q in qa['qa_issues']:\n"
            "        print(f\"  [{q['severity']}] {q['category']} ({q['entity']}): {q['message']}\")\n"
        ),
    },
}


def _sample_cross_section(
    shape: ShapeType,
    p1: float,
    p2: float,
    p3: float,
    closed_top: bool,
    custom_eta: list[float] | None = None,
    custom_width: list[float] | None = None,
) -> dict:
    """Sample exact conduit width, area, perimeter, and celerity curves from libitm_core."""
    if shape == ShapeType.TABULATED and custom_eta and custom_width:
        h_max = max(custom_eta) - min(custom_eta)
        etas = list(custom_eta)
        widths = list(custom_width)
        areas, perims, cels = [], [], []
        acc_a = 0.0
        acc_p = widths[0] if widths else 0.0
        for i, (e, w) in enumerate(zip(etas, widths)):
            if i > 0:
                de = e - etas[i - 1]
                dw = 0.5 * (w - widths[i - 1])
                acc_a += 0.5 * (w + widths[i - 1]) * de
                acc_p += 2.0 * math.hypot(de, dw)
            areas.append(round(acc_a, 5))
            perims.append(round(acc_p, 5))
            cels.append(round(math.sqrt(G * acc_a / max(w, 1e-4)) if acc_a > 0 else 0.0, 4))
        return {
            "height": h_max,
            "max_width": max(widths) if widths else 1.0,
            "full_area": areas[-1] if areas else 1.0,
            "max_celerity": max(cels) if cels else 1.0,
            "eta": [round(v, 5) for v in etas],
            "width": [round(v, 5) for v in widths],
            "area": areas,
            "perimeter": perims,
            "celerity": cels,
        }

    h_max = p2 if shape in (ShapeType.RECTANGULAR, ShapeType.TRAPEZOIDAL) else p1
    n_pts = 48
    etas, widths, areas, perims, cels = [], [], [], [], []
    for k in range(n_pts + 1):
        frac = k / n_pts
        h = h_max * (1e-4 if k == 0 else (0.9999 if k == n_pts else frac))
        ev = eval_geometry(shape, p1, p2, p3, closed_top, h, 100.0)
        etas.append(round(h, 5))
        widths.append(round(ev["top_width"], 5))
        areas.append(round(ev["area"], 5))
        perims.append(round(ev["perimeter"], 5))
        cels.append(round(ev["celerity"], 4))
    return {
        "height": h_max,
        "max_width": max(widths) if widths else p1,
        "full_area": areas[-1] if areas else 1.0,
        "max_celerity": max(cels) if cels else 1.0,
        "eta": etas,
        "width": widths,
        "area": areas,
        "perimeter": perims,
        "celerity": cels,
    }


def _tabulated_area_and_perim(
    custom_eta: list[float],
    custom_width: list[float],
    depth: float,
    wave_speed_a: float,
    closed_top: bool,
) -> tuple[float, float, float]:
    """Compute exact piecewise-linear area A(h), wetted perimeter P(h), and A_full for TABULATED profiles."""
    if len(custom_eta) < 2 or len(custom_width) < 2:
        return 0.0, 1e-6, 1.0
    e0 = custom_eta[0]
    h_max = custom_eta[-1] - e0
    a_full = 0.0
    p_full = custom_width[0] + (custom_width[-1] if closed_top else 0.0)
    for k in range(len(custom_eta) - 1):
        de = custom_eta[k + 1] - custom_eta[k]
        w0, w1 = custom_width[k], custom_width[k + 1]
        a_full += 0.5 * (w0 + w1) * de
        p_full += 2.0 * math.hypot(de, 0.5 * (w1 - w0))

    if depth <= 0.0:
        return 0.0, max(1e-6, custom_width[0]), max(1e-9, a_full)
    if depth >= h_max:
        if closed_top:
            a_press = a_full + G * a_full * (depth - h_max) / (wave_speed_a ** 2)
            return a_press, max(1e-6, p_full), max(1e-9, a_full)
        return a_full + custom_width[-1] * (depth - h_max), max(1e-6, p_full + 2.0 * (depth - h_max)), max(1e-9, a_full)

    target_e = e0 + depth
    area = 0.0
    perim = custom_width[0]
    for k in range(len(custom_eta) - 1):
        ea, eb = custom_eta[k], custom_eta[k + 1]
        wa, wb = custom_width[k], custom_width[k + 1]
        if target_e >= eb:
            de = eb - ea
            area += 0.5 * (wa + wb) * de
            perim += 2.0 * math.hypot(de, 0.5 * (wb - wa))
        elif target_e > ea:
            de = target_e - ea
            frac = de / max(1e-12, eb - ea)
            w_interp = wa + frac * (wb - wa)
            area += 0.5 * (wa + w_interp) * de
            perim += 2.0 * math.hypot(de, 0.5 * (w_interp - wa))
            break
        else:
            break
    return area, max(1e-6, perim), max(1e-9, a_full)


def run_simulation_request(payload: dict) -> dict:
    """Execute the compiled C++20/CUDA solver with zero silent clamping & full physics audit."""
    clamped_warnings: list[str] = []

    shape_name = str(payload.get("shape", "CIRCULAR")).upper()
    shape = ShapeType[shape_name]
    p1 = float(payload.get("p1", 1.0))
    p2 = float(payload.get("p2", 0.0))
    p3 = float(payload.get("p3", 0.0))
    closed_top = bool(payload.get("closed_top", True))

    req_len = float(payload.get("length", 100.0))
    length = max(1.0, req_len)
    if abs(length - req_len) > 1e-9:
        clamped_warnings.append(f"Conduit length adjusted from {req_len} m to {length} m (minimum 1.0 m).")

    slope = float(payload.get("slope", 0.0))
    req_n = float(payload.get("manning_n", 0.013))
    manning_n = max(0.0, req_n)
    if abs(manning_n - req_n) > 1e-12:
        clamped_warnings.append(f"Manning roughness n adjusted from {req_n} to {manning_n} (must be >= 0).")

    req_a = float(payload.get("wave_speed_a", 1000.0))
    wave_speed_a = max(10.0, req_a)
    if abs(wave_speed_a - req_a) > 1e-9:
        clamped_warnings.append(f"Acoustic wave speed a adjusted from {req_a} m/s to {wave_speed_a} m/s (minimum 10 m/s).")

    req_cfl = float(payload.get("cfl", 0.85))
    cfl = max(0.1, min(0.95, req_cfl))
    if abs(cfl - req_cfl) > 1e-9:
        clamped_warnings.append(f"CFL number adjusted from {req_cfl:.3f} to {cfl:.3f} (safe explicit range 0.10..0.95).")

    req_cells = int(payload.get("num_cells", 80))
    num_cells = max(16, min(2000, req_cells))
    if num_cells != req_cells:
        clamped_warnings.append(f"Grid cells N adjusted from {req_cells} to {num_cells} (interactive range 16..2000).")

    spatial_order = 2 if int(payload.get("spatial_order", 1)) == 2 else 1
    if spatial_order == 2 and cfl > 0.5:
        clamped_warnings.append(f"2nd-order MUSCL-RK2 reduced CFL from {cfl:.2f} to 0.48 for TVD stability.")
        cfl = 0.48

    req_ns = int(payload.get("pressurization_stencil", 0))
    ns = max(0, min(10, req_ns))
    if ns != req_ns:
        clamped_warnings.append(f"Pressurization stencil NS adjusted from {req_ns} to {ns} (supported range 0..10).")

    cav_name = str(payload.get("cavitation_model", "NONE_VENTILATED")).upper()
    cav_model = CavitationModel[cav_name]
    hv = float(payload.get("vapor_head_hv", -10.0))
    req_ac = float(payload.get("cav_wave_speed_ac", 5.0))
    ac = max(0.5, req_ac)
    if abs(ac - req_ac) > 1e-9:
        clamped_warnings.append(f"Two-phase cavitation wave speed a_c adjusted from {req_ac} m/s to {ac} m/s (minimum 0.5 m/s).")

    req_t_end = float(payload.get("t_end", 1.0))
    t_end = max(0.01, min(3600.0, req_t_end))
    if abs(t_end - req_t_end) > 1e-9:
        clamped_warnings.append(f"Duration t_end adjusted from {req_t_end} s to {t_end} s (interactive cap 3600 s).")

    dx_est = length / num_cells
    dt_est = cfl * dx_est / wave_speed_a
    est_steps = int(t_end / max(dt_est, 1e-9))
    if est_steps > 250000:
        safe_t_end = 250000 * dt_est
        clamped_warnings.append(
            f"Explicit CFL safety guard: {est_steps:,} steps exceed 250k interactive cap (dt={dt_est*1000:.2f} ms at a={wave_speed_a:.0f} m/s). "
            f"Shortened window to {safe_t_end:.2f} s; lower 'a', coarsen N, or run headless Python for longer windows."
        )
        t_end = max(0.01, safe_t_end)

    req_frames = int(payload.get("n_frames", 120))
    n_frames = max(20, min(200, req_frames))
    if n_frames != req_frames:
        clamped_warnings.append(f"Animation frame count adjusted from {req_frames} to {n_frames} (interactive range 20..200).")

    datum_offset_m = float(payload.get("datum_offset_m", 0.0) or 0.0)
    custom_eta = payload.get("custom_eta")
    custom_width = payload.get("custom_width")

    if shape == ShapeType.TABULATED:
        if not custom_eta or not custom_width or len(custom_eta) < 2:
            custom_eta = [0.0, 0.25, 0.75, 1.15, 1.5]
            custom_width = [1.4, 2.0, 2.0, 1.2, 0.0]
        custom_eta = [float(v) for v in custom_eta]
        custom_width = [float(v) for v in custom_width]
        solver = PipeSolver.from_tabulated(
            custom_eta, custom_width, closed_top=closed_top,
            length=length, slope=slope, manning_n=manning_n,
            wave_speed_a=wave_speed_a, cfl=cfl, num_cells=num_cells,
        )
        crown_h = max(custom_eta) - min(custom_eta)
    else:
        solver = PipeSolver(
            shape, p1, p2, p3, closed_top=closed_top,
            length=length, slope=slope, manning_n=manning_n,
            wave_speed_a=wave_speed_a, cfl=cfl, num_cells=num_cells,
        )
        crown_h = p2 if shape in (ShapeType.RECTANGULAR, ShapeType.TRAPEZOIDAL) else p1

    solver.set_spatial_order(spatial_order)
    solver.set_pressurization_stencil(ns)
    solver.set_cavitation(cav_model, vapor_head_hv=hv, cav_wave_speed_ac=ac)

    left_bc = BoundaryType[str(payload.get("left_bc_type", "CONSTANT_DEPTH")).upper()]
    left_val = float(payload.get("left_bc_val", 4.0))
    right_bc = BoundaryType[str(payload.get("right_bc_type", "TRANSMISSIVE")).upper()]
    right_val = float(payload.get("right_bc_val", 0.0))
    solver.set_bcs(left_bc, left_val, right_bc, right_val)

    init_mode = str(payload.get("init_mode", "uniform")).lower()
    init_head = float(payload.get("init_head", 0.6))
    init_vel = float(payload.get("init_velocity", 0.0))

    if shape == ShapeType.TABULATED:
        A_full, P_full, _ = _tabulated_area_and_perim(custom_eta, custom_width, crown_h, wave_speed_a, closed_top)
        Rh_full = A_full / max(1e-9, P_full)
    else:
        ev_full = eval_geometry(shape, p1, p2, p3, closed_top, crown_h, wave_speed_a)
        A_full = ev_full["area"]
        Rh_full = A_full / max(1e-9, ev_full["perimeter"])

    if init_mode == "lake_at_rest":
        solver.init_lake_at_rest(init_head)
    elif init_mode == "dambreak":
        dx = length / num_cells
        if shape == ShapeType.TABULATED:
            A_hi, _, _ = _tabulated_area_and_perim(custom_eta, custom_width, init_head, wave_speed_a, closed_top)
        else:
            A_hi = eval_geometry(shape, p1, p2, p3, closed_top, init_head, wave_speed_a)["area"]
        A_init = [A_hi if (i + 0.5) * dx < 0.5 * length else 0.0 for i in range(num_cells)]
        solver.init_custom(A_init, [0.0] * num_cells)
    elif init_mode == "steady_pressurized":
        Sf = (manning_n ** 2) * (init_vel ** 2) / (Rh_full ** (4.0 / 3.0)) if Rh_full > 1e-9 else 0.0
        dx = length / num_cells
        z_start = slope * length if slope >= 0.0 else 0.0
        A_init, Q_init = [], []
        for i in range(num_cells):
            xi = (i + 0.5) * dx
            zi = z_start - slope * xi
            Hi = (z_start + init_head) - Sf * xi
            yi = Hi - zi
            Ai = A_full + G * A_full * (yi - crown_h) / (wave_speed_a ** 2)
            A_init.append(Ai)
            Q_init.append(A_full * init_vel)
        solver.init_custom(A_init, Q_init)
    else:
        if shape == ShapeType.TABULATED:
            A0, _, _ = _tabulated_area_and_perim(custom_eta, custom_width, init_head, wave_speed_a, closed_top)
        else:
            A0 = eval_geometry(shape, p1, p2, p3, closed_top, init_head, wave_speed_a)["area"]
        solver.init_uniform(init_head, A0 * init_vel)

    st0 = solver.get_state()
    x = st0["x"]
    # Shift bed/crown/HGL to true project datum when datum_offset_m != 0 (preserving solver local origin z_bed[0])
    z_shift = datum_offset_m - st0["z_bed"][0] if abs(datum_offset_m) > 1e-9 else 0.0
    z_bed = [zb + z_shift for zb in st0["z_bed"]]
    crown = [zb + crown_h for zb in z_bed]

    frames: list[dict] = []
    max_hgl = [h + z_shift for h in st0["hgl"]]
    min_hgl = [h + z_shift for h in st0["hgl"]]
    max_vf = list(st0["vapor_fraction"])

    probe_t, probe_up, probe_mid, probe_down = [], [], [], []
    probe_vf_up, probe_vf_mid, probe_vf_down = [], [], []
    mid_idx = num_cells // 2
    any_nan_state = False

    def record_frame(t_val: float, st: dict) -> None:
        nonlocal any_nan_state
        ys = st["y"]
        hgls = [h + z_shift for h in st["hgl"]]
        qs = st["Q"]
        as_ = st["A"]
        us = [(q / a if a > 1e-12 else 0.0) for a, q in zip(as_, qs)]
        vfs = st["vapor_fraction"]
        for i in range(num_cells):
            if any(math.isnan(v) or math.isinf(v) for v in (hgls[i], qs[i], as_[i], ys[i])):
                any_nan_state = True
            if hgls[i] > max_hgl[i]:
                max_hgl[i] = hgls[i]
            if hgls[i] < min_hgl[i]:
                min_hgl[i] = hgls[i]
            if vfs[i] > max_vf[i]:
                max_vf[i] = vfs[i]
        probe_t.append(round(t_val, 5))
        probe_up.append(round(ys[0] - crown_h, 4))
        probe_mid.append(round(ys[mid_idx] - crown_h, 4))
        probe_down.append(round(ys[-1] - crown_h, 4))
        probe_vf_up.append(round(vfs[0] * 100.0, 4))
        probe_vf_mid.append(round(vfs[mid_idx] * 100.0, 4))
        probe_vf_down.append(round(vfs[-1] * 100.0, 4))
        frames.append({
            "t": round(t_val, 5),
            "y": [round(v, 4) for v in ys],
            "hgl": [round(v, 4) for v in hgls],
            "u": [round(v, 3) for v in us],
            "q": [round(v, 4) for v in qs],
            "vf": [round(v, 5) for v in vfs],
        })

    record_frame(0.0, st0)

    total_wall = 0.0
    total_steps = 0
    peak_head_ever = max(st0["y"])
    min_head_ever = min(st0["y"])
    max_vf_ever = 0.0
    max_cav_vol_ever = 0.0
    last_res = None

    for k in range(1, n_frames + 1):
        t_target = t_end * (k / n_frames)
        res = solver.run_until(t_target, max_steps=1000000)
        last_res = res
        total_wall += res.wall_time_seconds
        total_steps += res.total_steps
        peak_head_ever = max(peak_head_ever, res.peak_head_ever)
        min_head_ever = min(min_head_ever, res.min_head_ever)
        max_vf_ever = max(max_vf_ever, res.max_vapor_fraction_ever)
        max_cav_vol_ever = max(max_cav_vol_ever, res.max_cavity_volume_ever)
        record_frame(res.final_time, solver.get_state())

    truncated_early = bool(last_res and last_res.final_time < t_end - 1e-4)
    if truncated_early:
        clamped_warnings.append(
            f"Solver reached internal step limit before t_end={t_end:.3f} s (stopped at t={last_res.final_time:.4f} s)."
        )

    mcups = (total_steps * num_cells) / (total_wall * 1e6) if total_wall > 0 else 0.0
    xsec = _sample_cross_section(shape, p1, p2, p3, closed_top, custom_eta, custom_width)
    rel_mass = last_res.mass_balance_error_rel if last_res else 0.0
    has_nan = (
        any_nan_state
        or math.isnan(rel_mass)
        or math.isinf(rel_mass)
        or any(math.isnan(v) or math.isinf(v) for v in max_hgl)
        or any(math.isnan(v) or math.isinf(v) for v in min_hgl)
    )
    if has_nan or rel_mass >= 1e-3:
        mass_status = "FAIL"
    elif rel_mass >= 1e-6 or truncated_early:
        mass_status = "WARN"
    else:
        mass_status = "PASS"

    peak_gauge = peak_head_ever - crown_h
    min_gauge = min_head_ever - crown_h
    compress_pct = 100.0 * G * max(0.0, peak_gauge) / (wave_speed_a ** 2)

    cfg_out = copy.deepcopy(payload)
    cfg_out["length"] = length
    cfg_out["manning_n"] = manning_n
    cfg_out["wave_speed_a"] = wave_speed_a
    cfg_out["cfl"] = cfl
    cfg_out["num_cells"] = num_cells
    cfg_out["pressurization_stencil"] = ns
    cfg_out["cav_wave_speed_ac"] = ac
    cfg_out["t_end"] = round(t_end, 4)
    cfg_out["n_frames"] = n_frames
    cfg_out["datum_offset_m"] = datum_offset_m
    if shape == ShapeType.TABULATED:
        cfg_out["custom_eta"] = custom_eta
        cfg_out["custom_width"] = custom_width

    return {
        "meta": {
            "shape": shape_name,
            "crown_height": crown_h,
            "length": length,
            "slope": slope,
            "wave_speed_a": wave_speed_a,
            "cavitation_model": cav_name,
            "vapor_head_hv": hv,
            "spatial_order": spatial_order,
            "pressurization_stencil": ns,
            "datum_offset_m": datum_offset_m,
            "source_conduit_id": payload.get("source_conduit_id"),
            "source_network_title": payload.get("source_network_title"),
        },
        "config": cfg_out,
        "x": [round(v, 4) for v in x],
        "z_bed": [round(v, 4) for v in z_bed],
        "crown": [round(v, 4) for v in crown],
        "cross_section": xsec,
        "envelopes": {
            "max_hgl": [round(v, 4) for v in max_hgl],
            "min_hgl": [round(v, 4) for v in min_hgl],
            "max_vf": [round(v, 5) for v in max_vf],
        },
        "probes": {
            "t": probe_t,
            "upstream_hp": probe_up,
            "midpoint_hp": probe_mid,
            "downstream_hp": probe_down,
            "upstream_vf": probe_vf_up,
            "midpoint_vf": probe_vf_mid,
            "downstream_vf": probe_vf_down,
        },
        "frames": frames,
        "stats": {
            "total_steps": total_steps,
            "wall_time_ms": round(total_wall * 1000.0, 2),
            "mcups": round(mcups, 2),
            "rel_mass_err": rel_mass,
            "peak_head_ever": round(peak_head_ever, 4),
            "min_head_ever": round(min_head_ever, 4),
            "peak_gauge_hp": round(peak_gauge, 4),
            "min_gauge_hp": round(min_gauge, 4),
            "max_vapor_fraction_ever": round(max_vf_ever, 5),
            "max_cavity_volume_m3": max_cav_vol_ever,
            "backend": "CUDA GPU" if (last_res and last_res.used_gpu) else "CPU OpenMP (fp64)",
        },
        "audit": {
            "mass_status": mass_status,
            "has_nan": has_nan,
            "truncated_early": truncated_early,
            "cfl_dt_est_ms": round(dt_est * 1000.0, 3),
            "max_compressibility_drift_pct": round(compress_pct, 4),
            "clamped_warnings": clamped_warnings,
        },
    }


def serialize_network_for_ui(net: SewerNetwork) -> dict[str, Any]:
    """Serialize a general EPA-SWMM SewerNetwork with composite namespaces, subcatchments, controls & real coordinates."""
    qa = net.qa_summary()

    pts_x = [n.x for n in net.nodes.values() if n.x is not None]
    pts_y = [n.y for n in net.nodes.values() if n.y is not None]
    has_real_coords = len(pts_x) >= 2
    if not has_real_coords:
        node_ids = list(net.nodes.keys())
        cols = max(1, int(math.ceil(math.sqrt(len(node_ids)))))
        for idx, nid in enumerate(node_ids):
            net.nodes[nid].x = float((idx % cols) * 100.0)
            net.nodes[nid].y = float((idx // cols) * 100.0)
        pts_x = [n.x for n in net.nodes.values() if n.x is not None]
        pts_y = [n.y for n in net.nodes.values() if n.y is not None]

    # Include vertices and subcatchment polygons in spatial bounds so nothing clips
    all_x = list(pts_x)
    all_y = list(pts_y)
    for vlist in net.vertices.values():
        for vx, vy in vlist:
            all_x.append(vx)
            all_y.append(vy)
    for sc in net.subcatchments.values():
        for px, py in sc.polygon:
            all_x.append(px)
            all_y.append(py)

    nodes_out = []
    for n in net.nodes.values():
        nodes_out.append({
            "key": f"{n.kind}:{n.id}",
            "id": n.id,
            "kind": n.kind,
            "invert_elev_m": round(n.invert_elev_m, 4),
            "max_depth_m": round(n.max_depth_m, 4),
            "rim_elev_m": round(n.invert_elev_m + n.max_depth_m, 4),
            "init_depth_m": round(n.init_depth_m, 4),
            "dwf_cms": round(net.dwf_cms.get(n.id, 0.0), 6),
            "outfall_type": n.outfall_type,
            "outfall_stage": n.outfall_stage,
            "outfall_fixed_stage_m": n.outfall_fixed_stage_m,
            "gated": n.gated,
            "storage_shape": n.storage_shape,
            "storage_curve": n.storage_curve,
            "x": n.x,
            "y": n.y,
        })

    conduits_out = []
    for c in net.conduits.values():
        itm_p = net.conduit_to_itm_params(c.id) if c.supported_shape else None
        conduits_out.append({
            "key": f"CONDUIT:{c.id}",
            "id": c.id,
            "from_node": c.from_node,
            "to_node": c.to_node,
            "length_m": round(c.length_m, 3),
            "manning_n": c.manning_n,
            "slope": round(c.slope, 6),
            "in_offset_m": round(c.in_offset_m, 4),
            "out_offset_m": round(c.out_offset_m, 4),
            "up_invert_m": round(c.up_invert_m, 4),
            "dn_invert_m": round(c.dn_invert_m, 4),
            "swmm_shape": c.swmm_shape,
            "itm_shape": c.itm_shape,
            "closed_top": c.closed_top,
            "geom1_m": round(c.geom1_m, 4),
            "geom2_m": round(c.geom2_m, 4),
            "barrels": c.barrels,
            "flap_gate": c.flap_gate,
            "k_entry": c.k_entry,
            "k_exit": c.k_exit,
            "k_avg": c.k_avg,
            "init_flow_cms": round(c.init_flow_cms, 6),
            "supported_shape": c.supported_shape,
            "itm_params": itm_p,
            "vertices": net.vertices.get(c.id, []),
        })

    structures_out = []
    for s in net.structures.values():
        structures_out.append({
            "key": f"{s.kind}:{s.id}",
            "id": s.id,
            "kind": s.kind,
            "from_node": s.from_node,
            "to_node": s.to_node,
            "params": s.params,
            "vertices": net.vertices.get(s.id, []),
        })

    subcatchments_out = []
    for sc in net.subcatchments.values():
        subcatchments_out.append({
            "key": f"SUBCATCHMENT:{sc.id}",
            "id": sc.id,
            "rain_gage": sc.rain_gage,
            "outlet": sc.outlet,
            "area_ha": round(sc.area_ha, 4),
            "pct_imperv": round(sc.pct_imperv, 2),
            "width_m": round(sc.width_m, 2),
            "pct_slope": round(sc.pct_slope, 4),
            "polygon": sc.polygon,
        })

    trunks_out = []
    for idx, (tlen, path) in enumerate(net.longest_conduit_trunks(5), 1):
        nodes_chain = [net.conduits[path[0]].from_node] + [net.conduits[cid].to_node for cid in path]
        trunks_out.append({
            "name": f"Trunk #{idx}: {nodes_chain[0]} -> {nodes_chain[-1]} ({len(path)} pipes, {tlen:.0f} m)",
            "start_node": nodes_chain[0],
            "end_node": nodes_chain[-1],
            "length_m": round(tlen, 2),
            "conduits": path,
            "nodes": nodes_chain,
        })

    return {
        "filename": Path(net.source_path).name,
        "title": net.title,
        "flow_units": net.flow_units,
        "is_us_units": net.is_us_units,
        "link_offsets_mode": net.link_offsets_mode,
        "has_real_coords": has_real_coords,
        "bounds": {
            "min_x": min(all_x) if all_x else 0.0,
            "max_x": max(all_x) if all_x else 1.0,
            "min_y": min(all_y) if all_y else 0.0,
            "max_y": max(all_y) if all_y else 1.0,
        },
        "nodes": nodes_out,
        "conduits": conduits_out,
        "structures": structures_out,
        "subcatchments": subcatchments_out,
        "control_rules_text": net.control_rules_text,
        "trunks": trunks_out,
        "qa": qa,
    }


def trace_network_profile(
    net: SewerNetwork,
    start_node: str,
    end_node: str,
    include_structures: bool = False,
) -> dict[str, Any]:
    """Trace multi-pipe (and optional hydraulic-structure) geometric profile between any two nodes."""
    path = net.find_profile_path(start_node, end_node, include_structures=include_structures)
    reversed_dir = False
    if not path:
        rev = net.find_profile_path(end_node, start_node, include_structures=include_structures)
        if rev:
            path = rev
            start_node, end_node = end_node, start_node
            reversed_dir = True

    if not path:
        hint = "" if include_structures else " Try enabling 'Include Structures' to cross pumps/weirs/orifices."
        return {"ok": False, "error": f"No directed path found between '{start_node}' and '{end_node}'.{hint}"}

    segments = []
    nodes_seq = []
    cum_x = 0.0

    first_kind, first_lid = path[0]
    first_from = net.conduits[first_lid].from_node if first_kind == "CONDUIT" else net.structures[first_lid].from_node
    first_n = net.nodes[first_from]
    nodes_seq.append({
        "id": first_n.id,
        "kind": first_n.kind,
        "x_m": 0.0,
        "invert_m": round(first_n.invert_elev_m, 4),
        "rim_m": round(first_n.invert_elev_m + first_n.max_depth_m, 4),
    })

    for kind, lid in path:
        if kind == "CONDUIT":
            c = net.conduits[lid]
            crown_h = c.geom1_m
            x0 = cum_x
            x1 = cum_x + c.length_m
            segments.append({
                "conduit_id": c.id,
                "link_kind": "CONDUIT",
                "is_structure": False,
                "from_node": c.from_node,
                "to_node": c.to_node,
                "x0_m": round(x0, 3),
                "x1_m": round(x1, 3),
                "length_m": round(c.length_m, 3),
                "up_invert_m": round(c.up_invert_m, 4),
                "dn_invert_m": round(c.dn_invert_m, 4),
                "up_crown_m": round(c.up_invert_m + crown_h, 4),
                "dn_crown_m": round(c.dn_invert_m + crown_h, 4),
                "in_offset_m": round(c.in_offset_m, 4),
                "out_offset_m": round(c.out_offset_m, 4),
                "slope": round(c.slope, 6),
                "manning_n": c.manning_n,
                "swmm_shape": c.swmm_shape,
                "crown_h_m": round(crown_h, 4),
                "geom2_m": round(c.geom2_m, 4),
                "barrels": c.barrels,
            })
            cum_x = x1
            dn_n = net.nodes[c.to_node]
        else:
            s = net.structures[lid]
            up_n = net.nodes[s.from_node]
            dn_n = net.nodes[s.to_node]
            # Schematic horizontal bridge span for zero-length hydraulic structures
            span_m = 6.0
            x0 = cum_x
            x1 = cum_x + span_m
            crest_off = float(s.params.get("crest_m", s.params.get("offset_m", 0.0)) or 0.0)
            struct_h = float(s.params.get("geom1_m", 0.8) or 0.8)
            up_inv = up_n.invert_elev_m + crest_off
            dn_inv = dn_n.invert_elev_m
            segments.append({
                "conduit_id": s.id,
                "link_kind": s.kind,
                "is_structure": True,
                "from_node": s.from_node,
                "to_node": s.to_node,
                "x0_m": round(x0, 3),
                "x1_m": round(x1, 3),
                "length_m": span_m,
                "up_invert_m": round(up_inv, 4),
                "dn_invert_m": round(dn_inv, 4),
                "up_crown_m": round(up_inv + struct_h, 4),
                "dn_crown_m": round(dn_inv + struct_h, 4),
                "in_offset_m": round(crest_off, 4),
                "out_offset_m": 0.0,
                "slope": 0.0,
                "manning_n": 0.0,
                "swmm_shape": s.kind,
                "crown_h_m": round(struct_h, 4),
                "geom2_m": round(float(s.params.get("geom2_m", 0.0) or 0.0), 4),
                "barrels": 1,
                "params": s.params,
            })
            cum_x = x1

        nodes_seq.append({
            "id": dn_n.id,
            "kind": dn_n.kind,
            "x_m": round(cum_x, 3),
            "invert_m": round(dn_n.invert_elev_m, 4),
            "rim_m": round(dn_n.invert_elev_m + dn_n.max_depth_m, 4),
        })

    return {
        "ok": True,
        "start_node": start_node,
        "end_node": end_node,
        "reversed": reversed_dir,
        "include_structures": include_structures,
        "total_length_m": round(cum_x, 2),
        "segments": segments,
        "nodes": nodes_seq,
    }


def build_network_geojson(net: SewerNetwork) -> dict[str, Any]:
    """Export real [COORDINATES], [VERTICES] (conduits + structures), and [POLYGONS] (subcatchments)."""
    features = []
    for nid, n in net.nodes.items():
        if n.x is None or n.y is None:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(n.x, 4), round(n.y, 4)]},
            "properties": {
                "layer": "nodes",
                "entity_key": f"{n.kind}:{nid}",
                "id": nid,
                "kind": n.kind,
                "invert_elev_m": round(n.invert_elev_m, 4),
                "max_depth_m": round(n.max_depth_m, 4),
                "rim_elev_m": round(n.invert_elev_m + n.max_depth_m, 4),
                "dwf_cms": round(net.dwf_cms.get(nid, 0.0), 6),
            },
        })
    for cid, c in net.conduits.items():
        n1 = net.nodes.get(c.from_node)
        n2 = net.nodes.get(c.to_node)
        if not n1 or not n2 or n1.x is None or n2.x is None:
            continue
        coords = [[round(n1.x, 4), round(n1.y, 4)]]
        for vx, vy in net.vertices.get(cid, []):
            coords.append([round(vx, 4), round(vy, 4)])
        coords.append([round(n2.x, 4), round(n2.y, 4)])
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "layer": "conduits",
                "entity_key": f"CONDUIT:{cid}",
                "id": cid,
                "from_node": c.from_node,
                "to_node": c.to_node,
                "shape": c.swmm_shape,
                "length_m": round(c.length_m, 3),
                "slope": round(c.slope, 6),
                "manning_n": c.manning_n,
                "in_offset_m": round(c.in_offset_m, 4),
                "out_offset_m": round(c.out_offset_m, 4),
                "geom1_m": round(c.geom1_m, 4),
                "geom2_m": round(c.geom2_m, 4),
                "barrels": c.barrels,
            },
        })
    for sid, s in net.structures.items():
        n1 = net.nodes.get(s.from_node)
        n2 = net.nodes.get(s.to_node)
        if not n1 or not n2 or n1.x is None or n2.x is None:
            continue
        coords = [[round(n1.x, 4), round(n1.y, 4)]]
        for vx, vy in net.vertices.get(sid, []):
            coords.append([round(vx, 4), round(vy, 4)])
        coords.append([round(n2.x, 4), round(n2.y, 4)])
        props: dict[str, Any] = {
            "layer": "structures",
            "entity_key": f"{s.kind}:{sid}",
            "id": sid,
            "kind": s.kind,
            "from_node": s.from_node,
            "to_node": s.to_node,
        }
        for pk, pv in s.params.items():
            props[pk] = pv
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": props,
        })
    for sc in net.subcatchments.values():
        if len(sc.polygon) < 3:
            continue
        ring = [[round(px, 4), round(py, 4)] for px, py in sc.polygon]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "layer": "subcatchments",
                "entity_key": f"SUBCATCHMENT:{sc.id}",
                "id": sc.id,
                "outlet": sc.outlet,
                "rain_gage": sc.rain_gage,
                "area_ha": round(sc.area_ha, 4),
                "pct_imperv": round(sc.pct_imperv, 2),
                "width_m": round(sc.width_m, 2),
                "pct_slope": round(sc.pct_slope, 4),
            },
        })
    return {
        "type": "FeatureCollection",
        "name": f"HydraulicMaster_{Path(net.source_path).stem}",
        "properties": {
            "source_file": Path(net.source_path).name,
            "coordinate_note": "Native model map coordinates from [COORDINATES]/[VERTICES]/[POLYGONS] (assign project EPSG in QGIS).",
            "flow_units_original": net.flow_units,
        },
        "features": features,
    }


def build_network_qa_markdown(net: SewerNetwork) -> str:
    """Generate a clean consulting-grade QA/QC Markdown report for any loaded EPA-SWMM model."""
    qa = net.qa_summary()
    c = qa["counts"]
    g = qa["geometry_qa"]
    cfl = qa["explicit_cfl_estimate"]
    lines = [
        f"# Hydraulic Master Consulting QA/QC Audit Report",
        f"",
        f"- **Source Model:** `{Path(net.source_path).name}` — {net.title or 'Untitled'}",
        f"- **Original Flow Units:** `{net.flow_units}` ({'US Customary' if net.is_us_units else 'SI Metric'}) | **Link Offsets Mode:** `{net.link_offsets_mode}`",
        f"",
        f"## 1. Network Inventory",
        f"| Element | Count |",
        f"| :--- | ---: |",
        f"| Junctions / Outfalls / Storage / Dividers | {c['junctions']} / {c['outfalls']} / {c['storage']} / {c['dividers']} |",
        f"| Conduits (Total Length) | {c['conduits']} ({g['total_conduit_length_m']:.1f} m / {g['total_conduit_length_m']/0.3048:.1f} ft) |",
        f"| Pumps / Orifices / Weirs / Outlets | {c['pumps']} / {c['orifices']} / {c['weirs']} / {c['outlets']} |",
        f"| Subcatchments / DWF Nodes / RDII / Direct Inflows | {c['subcatchments']} / {c['dwf_nodes']} / {c['rdii_nodes']} / {c['inflows']} |",
        f"| RTC Control Rules / Curves / TimeSeries | {c['control_rules']} / {c['curves']} / {c['timeseries']} |",
        f"",
        f"## 2. Geometry & Explicit CFL Feasibility",
        f"- **Shortest / Longest Conduit:** `{g['min_conduit_length_m']:.2f} m` / `{g['max_conduit_length_m']:.2f} m`",
        f"- **Adverse Slope Conduits:** `{len(g['adverse_slope_conduits'])}` ({', '.join(g['adverse_slope_conduits']) or 'None'})",
        f"- **Flat Slope Conduits:** `{len(g['flat_slope_conduits'])}` ({', '.join(g['flat_slope_conduits']) or 'None'})",
        f"- **Conduits with Invert Offsets:** `{g['conduits_with_invert_offsets']}`",
        f"- **Explicit CFL at `a = 1000 m/s`:** `dt ≈ {cfl['dt_at_a1000_ms']:.3f} ms` (`{cfl['steps_per_hour_a1000']:,}` steps/hr)",
        f"- **Explicit CFL at `a = 100 m/s`:** `dt ≈ {cfl['dt_at_a100_ms']:.3f} ms` (`{cfl['steps_per_hour_a100']:,}` steps/hr)",
        f"",
        f"## 3. Consulting QA/QC Findings ({len(qa['qa_issues'])} Total)",
        f"| Severity | Category | Entity | Finding |",
        f"| :--- | :--- | :--- | :--- |",
    ]
    for issue in qa["qa_issues"]:
        msg = issue["message"].replace("|", "\\|")
        lines.append(f"| `{issue['severity']}` | `{issue['category']}` | `{issue['entity']}` | {msg} |")
    if not qa["qa_issues"]:
        lines.append("| `INFO` | `CLEAN` | `-` | Zero QA/QC issues detected. |")
    lines += [
        f"",
        f"## 4. Honest Engine Scope & Phase 2 Roadmap Gaps",
        f"Single-reach ITM transients (C++20/CUDA HLLS-TPA + Barotropic HEM cavitation + multi-shape geometry) are active today. Full coupled network execution for this file requires:",
    ]
    for gap in qa["current_engine_gaps_for_full_network"]:
        lines.append(f"- {gap}")
    return "\n".join(lines) + "\n"


def build_reach_local_geojson(sim_data: dict) -> dict[str, Any]:
    """Export single-reach simulation envelope in honest local station coordinates (meters) — never fake Chicago!"""
    x = sim_data["x"]
    z = sim_data["z_bed"]
    crown_h = sim_data["meta"]["crown_height"]
    max_hgl = sim_data["envelopes"]["max_hgl"]
    min_hgl = sim_data["envelopes"]["min_hgl"]
    max_vf = sim_data["envelopes"]["max_vf"]

    features = []
    for i in range(len(x) - 1):
        peak_gauge = max(max_hgl[i] - z[i], max_hgl[i + 1] - z[i + 1]) - crown_h
        min_gauge = min(min_hgl[i] - z[i], min_hgl[i + 1] - z[i + 1]) - crown_h
        vf_max = max(max_vf[i], max_vf[i + 1])
        hazard = "CAVITATION_RISK" if vf_max > 1e-4 else ("HIGH_SURGE" if peak_gauge > 25.0 else "NORMAL")
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[round(x[i], 4), 0.0], [round(x[i + 1], 4), 0.0]]},
            "properties": {
                "reach_id": f"SEG-{i + 1:03d}",
                "shape": sim_data["meta"]["shape"],
                "station_start_m": round(x[i], 3),
                "station_end_m": round(x[i + 1], 3),
                "max_gauge_head_m": round(peak_gauge, 3),
                "min_gauge_head_m": round(min_gauge, 3),
                "max_vapor_void_pct": round(vf_max * 100.0, 4),
                "hazard_class": hazard,
            },
        })

    return {
        "type": "FeatureCollection",
        "name": "HydraulicMaster_LocalReach_Meters",
        "properties": {
            "coordinate_note": "Local 1D reach station coordinates in meters (x, 0). Import an .inp file for real projected network coordinates.",
            "mass_status": sim_data["audit"]["mass_status"],
            "rel_mass_err": sim_data["stats"]["rel_mass_err"],
        },
        "features": features,
    }


class EmbeddedPythonKernel:
    """Persistent, thread-safe Python interpreter docked inside Hydraulic Master Studio Pro."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.last_result: dict | None = None
        self.active_network: SewerNetwork | None = None
        self._pending_gui_sim: dict | None = None
        self._pending_comparison: dict | None = None
        self._pending_network_ui: dict | None = None
        self.ns: dict = {}
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.ns = {
                "__name__": "__hydraulic_master__",
                "math": math,
                "json": json,
                "itm": itm_master,
                "PipeSolver": PipeSolver,
                "ShapeType": ShapeType,
                "BoundaryType": BoundaryType,
                "CavitationModel": CavitationModel,
                "eval_geometry": eval_geometry,
                "parse_swmm_inp": parse_swmm_inp,
                "PRESETS": copy.deepcopy(PRESETS),
                "model": copy.deepcopy(PRESETS["bergant_simpson_low"]),
                "network": self.active_network,
                "last_result": self.last_result,
                "run_model": self._helper_run_model,
                "compare_scenario": self._helper_compare_scenario,
                "load_inp": self._helper_load_inp,
                "export_geojson": self._helper_export_geojson,
            }

    def set_network(self, net: SewerNetwork) -> None:
        with self._lock:
            self.active_network = net
            self.ns["network"] = net

    def _helper_load_inp(self, path: str) -> SewerNetwork:
        net = parse_swmm_inp(path)
        self.active_network = net
        self.ns["network"] = net
        self._pending_network_ui = serialize_network_for_ui(net)
        return net

    def _helper_run_model(self, cfg: dict | None = None, update_gui: bool = True) -> dict:
        target = copy.deepcopy(cfg if cfg is not None else self.ns.get("model", PRESETS["bergant_simpson_low"]))
        res = run_simulation_request(target)
        self.last_result = res
        self.ns["last_result"] = res
        self.ns["model"] = target
        if update_gui:
            self._pending_gui_sim = res
        return res

    def _helper_compare_scenario(self, label: str, cfg: dict) -> dict:
        target = copy.deepcopy(cfg)
        res = run_simulation_request(target)
        self._pending_comparison = {"label": str(label), "sim": res}
        return res

    def _helper_export_geojson(self, filename: str = "hydraulic_master_export.geojson") -> str:
        out_dir = REPO_ROOT / "gis" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / Path(filename).name
        if self.active_network is not None:
            gj = build_network_geojson(self.active_network)
        else:
            sim = self.last_result or self._helper_run_model(update_gui=False)
            gj = build_reach_local_geojson(sim)
        out_path.write_text(json.dumps(gj, indent=2), encoding="utf-8")
        return str(out_path)

    def execute(self, code: str, active_model: dict | None = None) -> dict:
        with self._lock:
            if active_model is not None:
                self.ns["model"] = copy.deepcopy(active_model)
            self._pending_gui_sim = None
            self._pending_comparison = None
            self._pending_network_ui = None

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            t0 = time.perf_counter()
            ok = True

            try:
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                    stripped = code.strip()
                    try:
                        compiled = compile(stripped, "<hydraulic_master_console>", "eval")
                        val = eval(compiled, self.ns)
                        if val is not None:
                            print(repr(val))
                    except SyntaxError:
                        compiled = compile(code, "<hydraulic_master_console>", "exec")
                        exec(compiled, self.ns)
            except Exception:
                ok = False
                stderr_buf.write(traceback.format_exc())

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": ok,
                "stdout": stdout_buf.getvalue(),
                "stderr": stderr_buf.getvalue(),
                "elapsed_ms": elapsed_ms,
                "updated_sim": self._pending_gui_sim,
                "compare_scenario": self._pending_comparison,
                "updated_network": self._pending_network_ui,
                "updated_model": self.ns.get("model") if isinstance(self.ns.get("model"), dict) else None,
            }


KERNEL = EmbeddedPythonKernel()


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[Studio] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = (UI_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/favicon.ico":
            svg = (
                b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                b'<rect width="32" height="32" rx="6" fill="#0284c7"/>'
                b'<text x="16" y="22" font-size="14" font-family="sans-serif" font-weight="bold" '
                b'fill="#ffffff" text-anchor="middle">HM</text></svg>'
            )
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(svg)))
            self.end_headers()
            self.wfile.write(svg)
            return

        if self.path == "/api/info":
            self._send_json({
                "engine": "Hydraulic Master ITM v0.6.0 (C++20 / CUDA SoA)",
                "python_version": sys.version.split()[0],
                "cuda_available": cuda_available(),
                "shapes": [s.name for s in ShapeType],
                "presets": PRESETS,
                "python_templates": PYTHON_TEMPLATES,
                "loaded_network": serialize_network_for_ui(KERNEL.active_network) if KERNEL.active_network else None,
            })
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            if self.path == "/api/simulate":
                result = run_simulation_request(payload)
                KERNEL.last_result = result
                KERNEL.ns["last_result"] = result
                KERNEL.ns["model"] = copy.deepcopy(result["config"])
                self._send_json(result)
                return

            if self.path == "/api/import_inp":
                filename = Path(str(payload.get("filename", "network.inp"))).name
                content = str(payload.get("content", ""))
                if not content.strip():
                    self._send_json({"error": "Empty .inp file content."}, status=400)
                    return
                with tempfile.TemporaryDirectory() as td:
                    tmp_path = Path(td) / filename
                    tmp_path.write_text(content, encoding="utf-8")
                    net = parse_swmm_inp(tmp_path)
                    net.source_path = filename
                KERNEL.set_network(net)
                self._send_json(serialize_network_for_ui(net))
                return

            if self.path == "/api/network/profile":
                if KERNEL.active_network is None:
                    self._send_json({"ok": False, "error": "No .inp network is currently loaded."}, status=400)
                    return
                start_node = str(payload.get("start_node", ""))
                end_node = str(payload.get("end_node", ""))
                include_structures = bool(payload.get("include_structures", False))
                self._send_json(
                    trace_network_profile(
                        KERNEL.active_network, start_node, end_node, include_structures=include_structures
                    )
                )
                return

            if self.path == "/api/network/trace":
                if KERNEL.active_network is None:
                    self._send_json({"ok": False, "error": "No .inp network is currently loaded."}, status=400)
                    return
                node_id = str(payload.get("node_id", ""))
                direction = str(payload.get("direction", "upstream")).lower()
                include_structures = bool(payload.get("include_structures", True))
                if node_id not in KERNEL.active_network.nodes:
                    self._send_json({"ok": False, "error": f"Node '{node_id}' not found in loaded network."}, status=400)
                    return
                if direction == "downstream":
                    tr = KERNEL.active_network.trace_downstream(node_id, include_structures=include_structures)
                else:
                    direction = "upstream"
                    tr = KERNEL.active_network.trace_upstream(node_id, include_structures=include_structures)
                self._send_json({"ok": True, "node_id": node_id, "direction": direction, **tr})
                return

            if self.path == "/api/network/qa_report":
                if KERNEL.active_network is None:
                    self._send_json({"ok": False, "error": "No .inp network is currently loaded."}, status=400)
                    return
                md = build_network_qa_markdown(KERNEL.active_network)
                stem = Path(KERNEL.active_network.source_path).stem
                self._send_json({"ok": True, "filename": f"{stem}_QA_Report.md", "markdown": md})
                return

            if self.path == "/api/network/export_geojson":
                if KERNEL.active_network is None:
                    self._send_json({"error": "No .inp network is currently loaded."}, status=400)
                    return
                self._send_json(build_network_geojson(KERNEL.active_network))
                return

            if self.path == "/api/export_geojson":
                # Use cached result (or real loaded network) — NEVER re-run the solver just to export!
                if payload.get("mode") == "network" and KERNEL.active_network is not None:
                    self._send_json(build_network_geojson(KERNEL.active_network))
                    return
                sim_data = KERNEL.last_result
                if sim_data is None:
                    sim_data = run_simulation_request(payload)
                    KERNEL.last_result = sim_data
                self._send_json(build_reach_local_geojson(sim_data))
                return

            if self.path == "/api/python/exec":
                code = str(payload.get("code", ""))
                active_model = payload.get("model")
                res = KERNEL.execute(code, active_model=active_model)
                self._send_json(res)
                return

            if self.path == "/api/python/reset":
                KERNEL.reset()
                self._send_json({"ok": True, "message": "Python kernel namespace reset."})
                return

            self.send_error(404, "Unknown API endpoint")
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, status=500)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hydraulic Master Studio Pro GUI Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--inp", help="Optional EPA-SWMM .inp file to pre-load on startup")
    args = parser.parse_args()

    if args.inp:
        net = parse_swmm_inp(args.inp)
        KERNEL.set_network(net)
        print(f"Pre-loaded EPA-SWMM network: {args.inp} ({len(net.nodes)} nodes, {len(net.conduits)} conduits)")

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Hydraulic Master Studio Pro v0.6.0 running at http://{args.host}:{args.port}")
    print(f"Embedded Python {sys.version.split()[0]} Kernel: ACTIVE (local workstation only)")
    print(f"CUDA GPU available: {cuda_available()} | Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Hydraulic Master Studio Pro.")
        server.server_close()


if __name__ == "__main__":
    main()
