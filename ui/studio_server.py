#!/usr/bin/env python3
"""
Hydraulic Master Studio Pro — Commercial-Style Engineering Workbench Server
with Built-in Interactive Python Kernel & C++20/CUDA Engine Bridge.

Binds to 127.0.0.1 (local workstation only) and exposes:
  - Commercial CAD/Hydraulic Workbench UI (ui/index.html)
  - Real-time C++20/CUDA FVM simulation API (/api/simulate)
  - Geometry curve analyzer for all conduit shapes (/api/geometry_curves)
  - Embedded persistent Python IDE & REPL console (/api/python/exec, /api/python/reset)
  - QGIS-ready WGS84 GeoJSON export (/api/export_geojson)

Usage:
    python3 ui/studio_server.py --port 8080
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import itm_master  # noqa: E402
from itm_master import (  # noqa: E402
    BoundaryType,
    CavitationModel,
    PipeSolver,
    ShapeType,
    cuda_available,
    eval_geometry,
)

G = 9.80665
UI_DIR = Path(__file__).resolve().parent

PRESETS = {
    "bergant_simpson_low": {
        "name": "Bergant & Simpson (1999) Lab Cavitation (v0 = 0.30 m/s)",
        "badge": "Cavitation + Super-Joukowsky",
        "description": "Upward-sloping 37.23 m copper pipe (a = 1319 m/s). Valve slam drops pressure to -10 m vapor head, opens a 1.36 mL cavity, and collapses at ~91 m (1.5x Joukowsky).",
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
    "bergant_simpson_high": {
        "name": "Severe Column Separation (v0 = 1.40 m/s)",
        "badge": "High-Intensity Cavitation",
        "description": "Severe vaporous column separation in the Bergant-Simpson rig: cavity lasts ~309 ms and reaches ~8.6% void fraction.",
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
    "rapid_filling_bore_circular": {
        "name": "Rapid Filling Pressurization Bore (Circular, a = 1000 m/s)",
        "badge": "Mixed Flow + NS=4 Stabilizer",
        "description": "Sudden 4.0 m reservoir head rushes into a half-full 1.0 m circular sewer. Compare NS=0 vs NS=4 directly in the viewport!",
        "shape": "CIRCULAR",
        "p1": 1.0,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 100.0,
        "slope": 0.001,
        "manning_n": 0.012,
        "wave_speed_a": 1000.0,
        "cfl": 0.5,
        "num_cells": 160,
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
        "t_end": 2.5,
        "n_frames": 100,
    },
    "egg_sewer_surge": {
        "name": "Egg-Shaped Municipal Sewer Surge (Multi-Shape)",
        "badge": "Multi-Shape Geometry",
        "description": "Rapid surcharging bore inside a 1.2 m egg-shaped sewer using exact piecewise-linear hydrostatic integrals.",
        "shape": "EGG",
        "p1": 1.2,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 100.0,
        "slope": 0.002,
        "manning_n": 0.013,
        "wave_speed_a": 1000.0,
        "cfl": 0.5,
        "num_cells": 160,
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
        "init_head": 0.72,
        "init_velocity": 0.0,
        "t_end": 2.5,
        "n_frames": 100,
    },
    "ritter_dambreak_muscl": {
        "name": "Ritter Dry-Bed Dam-Break (Box, 2nd-Order MUSCL-RK2)",
        "badge": "2nd-Order Shock Capturing",
        "description": "Classic 1.0 m wall of water rushing onto a dry rectangular channel bed. Compare 1st-order vs 2nd-order MUSCL-RK2 sharpness.",
        "shape": "RECTANGULAR",
        "p1": 2.0,
        "p2": 2.5,
        "p3": 0.0,
        "closed_top": False,
        "length": 100.0,
        "slope": 0.0,
        "manning_n": 0.0,
        "wave_speed_a": 1000.0,
        "cfl": 0.45,
        "num_cells": 200,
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
        "t_end": 4.5,
        "n_frames": 90,
    },
    "horseshoe_tunnel_cavitation": {
        "name": "Horseshoe Hydropower Tunnel Water-Hammer & Cavitation",
        "badge": "Multi-Shape + Cavitation",
        "description": "200 m upward-sloping horseshoe tunnel (D = 1.0 m, a = 1000 m/s) experiencing sudden turbine/valve shutoff and column separation.",
        "shape": "HORSESHOE",
        "p1": 1.0,
        "p2": 0.0,
        "p3": 0.0,
        "closed_top": True,
        "length": 200.0,
        "slope": -0.02,
        "manning_n": 0.012,
        "wave_speed_a": 1000.0,
        "cfl": 0.9,
        "num_cells": 100,
        "spatial_order": 1,
        "pressurization_stencil": 0,
        "cavitation_model": "BAROTROPIC_HEM",
        "vapor_head_hv": -10.0,
        "cav_wave_speed_ac": 5.0,
        "left_bc_type": "CONSTANT_DEPTH",
        "left_bc_val": 25.0,
        "right_bc_type": "REFLECTIVE_WALL",
        "right_bc_val": 0.0,
        "init_mode": "steady_pressurized",
        "init_head": 25.0,
        "init_velocity": 1.0,
        "t_end": 2.0,
        "n_frames": 100,
    },
}

PYTHON_TEMPLATES = {
    "inspect_and_run": {
        "label": "1. Run & Inspect Active GUI Model",
        "code": """# Built-in Hydraulic Master Python Script
# Variables already available: itm, model, PRESETS, last_result, run_model(), compare_scenario()

print("Active shape:", model["shape"], "| Wave speed a =", model["wave_speed_a"], "m/s")
res = run_model(model)  # Executes compiled C++20 engine & updates GUI viewport!
st = res["stats"]
print(f"Solved {st['total_steps']:,} steps in {st['wall_time_ms']:.2f} ms ({st['mcups']:.1f} MCUPS)")
print(f"Peak gauge head = {st['peak_gauge_hp']:.2f} m | Min = {st['min_gauge_hp']:.2f} m")
print(f"Max vapor void  = {st['max_vapor_fraction_ever']*100:.2f}% | Rel mass err = {st['rel_mass_err']:.2e}")
""",
    },
    "wave_speed_sweep": {
        "label": "2. Wave-Speed & Cavitation Sensitivity Sweep",
        "code": """# Parametric wave-speed sweep on the Bergant & Simpson (1999) cavitation rig
base = dict(PRESETS["bergant_simpson_low"])

print(f"{'a (m/s)':>8s} | {'Peak Head (m)':>13s} | {'Min Head (m)':>12s} | {'Max Void %':>10s} | {'Mass Err':>10s}")
print("-" * 66)
for a_val in (600.0, 900.0, 1100.0, 1319.0):
    cfg = dict(base, wave_speed_a=a_val)
    res = run_model(cfg, update_gui=(a_val == 1319.0))
    s = res["stats"]
    print(f"{a_val:8.0f} | {s['peak_gauge_hp']:13.2f} | {s['min_gauge_hp']:12.2f} | {s['max_vapor_fraction_ever']*100:9.2f}% | {s['rel_mass_err']:10.2e}")
""",
    },
    "compare_ns_ablation": {
        "label": "3. Live Overlay: Bore Stabilizer NS=0 vs NS=4",
        "code": """# Compare standard TPA (NS=0) vs Malekpour-Karney stabilizer (NS=4) directly on GUI charts!
cfg_ns0 = dict(PRESETS["rapid_filling_bore_circular"], pressurization_stencil=0)
cfg_ns4 = dict(PRESETS["rapid_filling_bore_circular"], pressurization_stencil=4)

res_ns0 = compare_scenario("Baseline NS=0 (Unstabilized)", cfg_ns0)
res_ns4 = run_model(cfg_ns4)

print(f"NS=0 Peak Head: {res_ns0['stats']['peak_head_ever']:.2f} m  (mass err {res_ns0['stats']['rel_mass_err']:.2e})")
print(f"NS=4 Peak Head: {res_ns4['stats']['peak_head_ever']:.2f} m  (mass err {res_ns4['stats']['rel_mass_err']:.2e})")
print("-> Check Tab 3 (Time-History & Comparison) to see both curves overlaid!")
""",
    },
    "multi_shape_bench": {
        "label": "4. Multi-Shape Conduit Benchmark (5 Shapes)",
        "code": """# Benchmark Circular, Box, Trapezoidal, Egg, and Horseshoe conduits via C++20 libitm_core
shapes = [
    ("Circular D=1.2m",      itm.ShapeType.CIRCULAR,    1.2, 0.0, 0.0),
    ("Box 1.2x1.2m",         itm.ShapeType.RECTANGULAR, 1.2, 1.2, 0.0),
    ("Trapezoid 0.8,1.2,m=.3", itm.ShapeType.TRAPEZOIDAL, 0.8, 1.2, 0.3),
    ("Egg Sewer H=1.5m",     itm.ShapeType.EGG,         1.5, 0.0, 0.0),
    ("Horseshoe D=1.4m",     itm.ShapeType.HORSESHOE,   1.4, 0.0, 0.0),
]

print(f"{'Conduit':24s} | {'Half-Depth Area':>15s} | {'Top Width':>9s} | {'Celerity c':>10s} | {'Roundtrip Err':>13s}")
print("-" * 82)
for label, stype, p1, p2, p3 in shapes:
    H = p2 if p2 > 0 else p1
    ev = itm.eval_geometry(stype, p1, p2, p3, True, 0.5 * H, 1000.0)
    err = abs(ev["roundtrip_depth"] - 0.5 * H)
    print(f"{label:24s} | {ev['area']:13.4f} m2 | {ev['top_width']:7.3f} m | {ev['celerity']:7.3f} m/s | {err:13.2e}")
""",
    },
    "custom_polygon_gis": {
        "label": "5. Custom Arch Culvert + Push to GUI & Export GeoJSON",
        "code": """# Define an arbitrary user polygon cross-section, simulate cavitation, and push to GUI!
cfg = {
    "shape": "TABULATED",
    "custom_eta":   [0.0, 0.25, 0.70, 1.05, 1.30, 1.45, 1.50],
    "custom_width": [1.4, 1.80, 1.80, 1.50, 1.00, 0.45, 0.00],
    "length": 200.0,
    "slope": -0.02,
    "manning_n": 0.013,
    "wave_speed_a": 1000.0,
    "num_cells": 100,
    "cfl": 0.85,
    "cavitation_model": "BAROTROPIC_HEM",
    "vapor_head_hv": -10.0,
    "cav_wave_speed_ac": 5.0,
    "init_mode": "steady_pressurized",
    "init_head": 22.0,
    "init_velocity": 1.0,
    "left_bc_type": "CONSTANT_DEPTH",
    "left_bc_val": 22.0,
    "right_bc_type": "REFLECTIVE_WALL",
    "right_bc_val": 0.0,
    "t_end": 1.8,
    "n_frames": 90,
}
res = run_model(cfg)
out_file = export_geojson("custom_arch_from_python.geojson")
print(f"Custom Arch Peak = {res['stats']['peak_gauge_hp']:.2f} m | Max Vapor = {res['stats']['max_vapor_fraction_ever']*100:.2f}%")
print(f"Exported QGIS-ready GeoJSON to: {out_file}")
""",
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
    if shape == ShapeType.TABULATED and custom_eta and custom_width:
        H = max(custom_eta) - min(custom_eta)
        eta0 = custom_eta[0]
        eta = [e - eta0 for e in custom_eta]
        widths = list(custom_width)
        # Compute exact area/perim curves for tabulated profile
        areas, perims, cels = [0.0], [widths[0]], [0.0]
        cum_a = 0.0
        cum_p = widths[0]
        for k in range(len(eta) - 1):
            d = eta[k + 1] - eta[k]
            b0, b1 = widths[k], widths[k + 1]
            cum_a += 0.5 * (b0 + b1) * d
            cum_p += 2.0 * math.hypot(d, 0.5 * (b1 - b0))
            areas.append(cum_a)
            perims.append(cum_p)
            cels.append(math.sqrt(G * cum_a / max(b1, 1e-4)) if b1 > 1e-4 else 100.0)
        return {
            "height": H,
            "max_width": max(widths) if widths else 1.0,
            "eta": eta,
            "width": widths,
            "area": areas,
            "perimeter": perims,
            "celerity": cels,
        }

    H = p2 if shape in (ShapeType.RECTANGULAR, ShapeType.TRAPEZOIDAL) else p1
    n_pts = 41
    eta, widths, areas, perims, cels = [], [], [], [], []
    for k in range(n_pts):
        h = (k / (n_pts - 1)) * H
        ev = eval_geometry(shape, p1, p2, p3, closed_top, h, 1000.0)
        eta.append(round(h, 6))
        widths.append(round(ev["top_width"], 6))
        areas.append(round(ev["area"], 6))
        perims.append(round(ev["perimeter"], 6))
        cels.append(round(min(ev["celerity"], 50.0), 4))
    return {
        "height": H,
        "max_width": max(widths) if widths else p1,
        "eta": eta,
        "width": widths,
        "area": areas,
        "perimeter": perims,
        "celerity": cels,
    }


def run_simulation_request(payload: dict) -> dict:
    shape_name = str(payload.get("shape", "CIRCULAR")).upper()
    shape = ShapeType[shape_name]
    p1 = float(payload.get("p1", 1.0))
    p2 = float(payload.get("p2", 0.0))
    p3 = float(payload.get("p3", 0.0))
    closed_top = bool(payload.get("closed_top", True))
    length = float(payload.get("length", 100.0))
    slope = float(payload.get("slope", 0.001))
    manning_n = float(payload.get("manning_n", 0.012))
    wave_speed_a = float(payload.get("wave_speed_a", 1000.0))
    cfl = max(0.1, min(0.95, float(payload.get("cfl", 0.8))))
    num_cells = max(16, min(1000, int(payload.get("num_cells", 100))))
    spatial_order = 2 if int(payload.get("spatial_order", 1)) == 2 else 1
    ns = max(0, min(10, int(payload.get("pressurization_stencil", 4))))
    cav_name = str(payload.get("cavitation_model", "NONE_VENTILATED")).upper()
    cav_model = CavitationModel[cav_name]
    hv = float(payload.get("vapor_head_hv", -10.0))
    ac = max(0.5, float(payload.get("cav_wave_speed_ac", 5.0)))
    t_end = max(0.01, min(30.0, float(payload.get("t_end", 2.0))))
    n_frames = max(10, min(200, int(payload.get("n_frames", 100))))

    custom_eta = payload.get("custom_eta")
    custom_width = payload.get("custom_width")

    if shape == ShapeType.TABULATED:
        if not custom_eta or not custom_width:
            custom_eta = [0.0, 0.2, 0.6, 0.9, 1.0]
            custom_width = [0.8, 1.2, 1.2, 0.7, 0.0]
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
        A_full = sum(
            0.5 * (custom_width[k] + custom_width[k + 1]) * (custom_eta[k + 1] - custom_eta[k])
            for k in range(len(custom_eta) - 1)
        )
        Rh_full = A_full / max(1e-6, custom_width[0] + custom_width[-1] + 2.0 * crown_h)
    else:
        ev_full = eval_geometry(shape, p1, p2, p3, closed_top, crown_h, wave_speed_a)
        A_full = ev_full["area"]
        Rh_full = A_full / max(1e-9, ev_full["perimeter"])

    if init_mode == "lake_at_rest":
        solver.init_lake_at_rest(init_head)
    elif init_mode == "dambreak":
        dx = length / num_cells
        if shape == ShapeType.TABULATED:
            A_hi = A_full * min(1.0, init_head / max(crown_h, 1e-6))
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
            Hi = init_head - Sf * xi
            hp = (Hi - zi) - crown_h
            Ai = A_full * (1.0 + G * hp / (wave_speed_a ** 2))
            A_init.append(Ai)
            Q_init.append(Ai * init_vel)
        solver.init_custom(A_init, Q_init)
    else:
        if shape == ShapeType.TABULATED:
            A0 = A_full * min(1.0, init_head / max(crown_h, 1e-6))
        else:
            if init_head <= crown_h:
                A0 = eval_geometry(shape, p1, p2, p3, closed_top, init_head, wave_speed_a)["area"]
            else:
                A0 = A_full * (1.0 + G * (init_head - crown_h) / (wave_speed_a ** 2))
        solver.init_uniform(init_head, A0 * init_vel)

    st0 = solver.get_state()
    x = st0["x"]
    z_bed = st0["z_bed"]
    crown = [zb + crown_h for zb in z_bed]

    frames = []
    probe_t, probe_up, probe_mid, probe_down, probe_vf_down = [], [], [], [], []
    max_hgl = list(st0["hgl"])
    min_hgl = list(st0["hgl"])
    max_vf = list(st0["vapor_fraction"])

    def record_frame(t_val: float, st: dict) -> None:
        u = [q / a if a > 1e-12 else 0.0 for a, q in zip(st["A"], st["Q"])]
        frames.append({
            "t": round(t_val, 5),
            "y": [round(v, 4) for v in st["y"]],
            "hgl": [round(v, 4) for v in st["hgl"]],
            "u": [round(v, 4) for v in u],
            "vf": [round(v, 5) for v in st["vapor_fraction"]],
        })
        probe_t.append(round(t_val, 5))
        probe_up.append(round(st["y"][0] - crown_h, 4))
        probe_mid.append(round(st["y"][num_cells // 2] - crown_h, 4))
        probe_down.append(round(st["y"][-1] - crown_h, 4))
        probe_vf_down.append(round(st["vapor_fraction"][-1], 5))
        for i in range(num_cells):
            if st["hgl"][i] > max_hgl[i]:
                max_hgl[i] = st["hgl"][i]
            if st["hgl"][i] < min_hgl[i]:
                min_hgl[i] = st["hgl"][i]
            if st["vapor_fraction"][i] > max_vf[i]:
                max_vf[i] = st["vapor_fraction"][i]

    record_frame(0.0, st0)

    total_steps = 0
    total_wall = 0.0
    peak_head_ever = -1e18
    min_head_ever = 1e18
    max_vf_ever = 0.0
    max_cav_vol_ever = 0.0
    last_res = None

    for k in range(1, n_frames + 1):
        t_target = (k / n_frames) * t_end
        res = solver.run_until(t_target)
        last_res = res
        total_steps += res.total_steps
        total_wall += res.wall_time_seconds
        peak_head_ever = max(peak_head_ever, res.peak_head_ever)
        min_head_ever = min(min_head_ever, res.min_head_ever)
        max_vf_ever = max(max_vf_ever, res.max_vapor_fraction_ever)
        max_cav_vol_ever = max(max_cav_vol_ever, res.max_cavity_volume_ever)
        record_frame(res.final_time, solver.get_state())

    mcups = (total_steps * num_cells) / (total_wall * 1e6) if total_wall > 0 else 0.0
    xsec = _sample_cross_section(shape, p1, p2, p3, closed_top, custom_eta, custom_width)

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
        },
        "config": copy.deepcopy(payload),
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
            "downstream_vf": probe_vf_down,
        },
        "frames": frames,
        "stats": {
            "total_steps": total_steps,
            "wall_time_ms": round(total_wall * 1000.0, 2),
            "mcups": round(mcups, 2),
            "rel_mass_err": last_res.mass_balance_error_rel if last_res else 0.0,
            "peak_head_ever": round(peak_head_ever, 4),
            "min_head_ever": round(min_head_ever, 4),
            "peak_gauge_hp": round(peak_head_ever - crown_h, 4),
            "min_gauge_hp": round(min_head_ever - crown_h, 4),
            "max_vapor_fraction_ever": round(max_vf_ever, 5),
            "max_cavity_volume_m3": max_cav_vol_ever,
            "backend": "CUDA GPU" if (last_res and last_res.used_gpu) else "CPU OpenMP (fp64)",
        },
    }


def build_geojson(sim_data: dict, origin_lon: float = -87.6298, origin_lat: float = 41.8781) -> dict:
    """Export pipeline reaches as a GIS-ready WGS84 GeoJSON FeatureCollection for QGIS / MapLibre."""
    x = sim_data["x"]
    z = sim_data["z_bed"]
    crown_h = sim_data["meta"]["crown_height"]
    max_hgl = sim_data["envelopes"]["max_hgl"]
    min_hgl = sim_data["envelopes"]["min_hgl"]
    max_vf = sim_data["envelopes"]["max_vf"]
    length = sim_data["meta"]["length"]

    deg_per_m_lat = 1.0 / 111320.0
    deg_per_m_lon = 1.0 / (111320.0 * math.cos(math.radians(origin_lat)))
    bearing_rad = math.radians(28.0)

    def to_lonlat(dist_m: float) -> list[float]:
        bend = 0.06 * length * math.sin(math.pi * dist_m / max(length, 1.0))
        dx_e = dist_m * math.cos(bearing_rad) - bend * math.sin(bearing_rad)
        dy_n = dist_m * math.sin(bearing_rad) + bend * math.cos(bearing_rad)
        return [round(origin_lon + dx_e * deg_per_m_lon, 7), round(origin_lat + dy_n * deg_per_m_lat, 7)]

    features = []
    n = len(x)
    step = max(1, n // 40)
    for i in range(0, n - 1, step):
        j = min(n - 1, i + step)
        peak_hp = max(max_hgl[k] - z[k] - crown_h for k in range(i, j + 1))
        min_hp = min(min_hgl[k] - z[k] - crown_h for k in range(i, j + 1))
        vf = max(max_vf[k] for k in range(i, j + 1))
        hazard = "CAVITATION" if vf > 1e-4 else ("HIGH_SURGE" if peak_hp > 30.0 else "NORMAL")
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [to_lonlat(x[i]), to_lonlat(x[j])],
            },
            "properties": {
                "reach_id": f"R-{i:03d}",
                "chainage_start_m": x[i],
                "chainage_end_m": x[j],
                "invert_m": z[i],
                "shape": sim_data["meta"]["shape"],
                "max_gauge_head_m": round(peak_hp, 3),
                "min_gauge_head_m": round(min_hp, 3),
                "max_vapor_fraction": round(vf, 5),
                "hazard_class": hazard,
            },
        })

    return {
        "type": "FeatureCollection",
        "name": "hydraulic_master_itm_transient_envelope",
        "features": features,
    }


class EmbeddedPythonKernel:
    """
    Persistent in-app Python scripting kernel (similar to QGIS / InfoWorks ICM / ParaView).
    Allows engineers to write & execute Python scripts that interact live with the GUI
    viewport, scenario overlay, C++20 libitm_core solver, and GIS exporter.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.last_result: dict | None = None
        self.pending_gui_result: dict | None = None
        self.pending_compare: dict | None = None
        self.ns: dict = {}
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.ns = {
                "__name__": "__hydraulic_master_console__",
                "math": math,
                "json": json,
                "itm": itm_master,
                "PipeSolver": PipeSolver,
                "ShapeType": ShapeType,
                "BoundaryType": BoundaryType,
                "CavitationModel": CavitationModel,
                "eval_geometry": eval_geometry,
                "PRESETS": copy.deepcopy(PRESETS),
                "model": copy.deepcopy(PRESETS["bergant_simpson_low"]),
                "last_result": self.last_result,
                "run_model": self._api_run_model,
                "compare_scenario": self._api_compare_scenario,
                "export_geojson": self._api_export_geojson,
            }

    def _api_run_model(self, cfg: dict | None = None, update_gui: bool = True) -> dict:
        target = cfg if cfg is not None else self.ns.get("model", PRESETS["bergant_simpson_low"])
        res = run_simulation_request(target)
        self.last_result = res
        self.ns["last_result"] = res
        self.ns["model"] = copy.deepcopy(target)
        if update_gui:
            self.pending_gui_result = res
        return res

    def _api_compare_scenario(self, label: str, cfg: dict) -> dict:
        res = run_simulation_request(cfg)
        self.pending_compare = {"label": str(label), "data": res}
        return res

    def _api_export_geojson(self, filename: str = "hydraulic_master_export.geojson") -> str:
        if not self.last_result:
            raise RuntimeError("No simulation result yet. Call run_model() first.")
        gj = build_geojson(self.last_result)
        out_dir = REPO_ROOT / "gis" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name
        out_path = out_dir / safe_name
        out_path.write_text(json.dumps(gj, indent=2) + "\n")
        return str(out_path)

    def execute(self, code: str, active_model: dict | None = None) -> dict:
        with self._lock:
            if active_model is not None:
                self.ns["model"] = copy.deepcopy(active_model)
            self.pending_gui_result = None
            self.pending_compare = None

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            t0 = time.perf_counter()
            ok = True
            expr_repr = None

            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                try:
                    # Try evaluating single expression for interactive REPL feel
                    stripped = code.strip()
                    if stripped and "\n" not in stripped:
                        try:
                            val = eval(compile(stripped, "<studio_console>", "eval"), self.ns)
                            if val is not None:
                                expr_repr = repr(val)
                        except SyntaxError:
                            exec(compile(code, "<studio_console>", "exec"), self.ns)
                    else:
                        exec(compile(code, "<studio_console>", "exec"), self.ns)
                except Exception:
                    ok = False
                    traceback.print_exc(file=stderr_buf)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out_text = stdout_buf.getvalue()
            if expr_repr is not None:
                out_text = (out_text + expr_repr + "\n") if out_text else (expr_repr + "\n")

            return {
                "ok": ok,
                "stdout": out_text,
                "stderr": stderr_buf.getvalue(),
                "elapsed_ms": elapsed_ms,
                "updated_sim": self.pending_gui_result,
                "compare_scenario": self.pending_compare,
                "updated_model": self.ns.get("model") if self.pending_gui_result else None,
            }


KERNEL = EmbeddedPythonKernel()


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        sys.stderr.write(f"[Studio] {self.address_string()} - {format % args}\n")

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
            html_path = UI_DIR / "index.html"
            body = html_path.read_bytes()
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
                "engine": "Hydraulic Master ITM v0.4.0 (C++20 / CUDA SoA)",
                "python_version": sys.version.split()[0],
                "cuda_available": cuda_available(),
                "shapes": [s.name for s in ShapeType],
                "presets": PRESETS,
                "python_templates": PYTHON_TEMPLATES,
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
                KERNEL.ns["model"] = copy.deepcopy(payload)
                self._send_json(result)
                return

            if self.path == "/api/export_geojson":
                sim_data = run_simulation_request(payload)
                geojson = build_geojson(sim_data)
                self._send_json(geojson)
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
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Hydraulic Master Studio Pro running at http://{args.host}:{args.port}")
    print(f"Embedded Python {sys.version.split()[0]} Kernel: ACTIVE (local workstation only)")
    print(f"CUDA GPU available: {cuda_available()} | Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Hydraulic Master Studio Pro.")
        server.server_close()


if __name__ == "__main__":
    main()
