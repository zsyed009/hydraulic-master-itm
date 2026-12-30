"""
General-purpose, zero-dependency EPA-SWMM 5 (.inp) sewer network parser,
unit converter (US Customary <-> SI), QA/QC auditor, and topology analyzer.

Designed for ALL general municipal sewer/stormwater systems — never hardcoded
to a single project. Uses separate Node/Link/Curve/TimeSeries namespaces with
case-insensitive reference lookup, preserves original display units, and
converts geometry, weir coefficients, orifice close times, and flows cleanly
to internal fp64 SI units for libitm_core.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FT_TO_M = 0.3048
FT2_TO_M2 = FT_TO_M * FT_TO_M
CFS_TO_CMS = FT_TO_M ** 3
WEIR_US_TO_SI = math.sqrt(FT_TO_M)  # ft^(1/2)/s -> m^(1/2)/s = 0.55208695

FLOW_UNIT_TO_CMS = {
    "CFS": CFS_TO_CMS,
    "GPM": 6.30901964e-5,
    "MGD": 0.0438126364,
    "CMS": 1.0,
    "LPS": 1.0e-3,
    "MLD": 1.0 / 86.4,
}
US_FLOW_UNITS = {"CFS", "GPM", "MGD"}

MONTH_NAMES = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

SWMM_TO_ITM_SHAPE = {
    "CIRCULAR": ("CIRCULAR", True),
    "FORCE_MAIN": ("CIRCULAR", True),
    "RECT_CLOSED": ("RECTANGULAR", True),
    "RECT_OPEN": ("RECTANGULAR", False),
    "TRAPEZOIDAL": ("TRAPEZOIDAL", False),
    "EGG": ("EGG", True),
    "HORSESHOE": ("HORSESHOE", True),
}


@dataclass
class NodeRecord:
    id: str
    kind: str  # JUNCTION, OUTFALL, STORAGE
    invert_elev_m: float
    max_depth_m: float
    init_depth_m: float = 0.0
    surcharge_depth_m: float = 0.0
    ponded_area_m2: float = 0.0
    outfall_type: str = ""
    outfall_stage: str = ""
    gated: bool = False
    storage_curve: str = ""
    x: float | None = None
    y: float | None = None


@dataclass
class ConduitRecord:
    id: str
    from_node: str
    to_node: str
    length_m: float
    manning_n: float
    in_offset_m: float
    out_offset_m: float
    init_flow_cms: float = 0.0
    max_flow_cms: float = 0.0
    swmm_shape: str = "CIRCULAR"
    itm_shape: str = "CIRCULAR"
    closed_top: bool = True
    geom1_m: float = 1.0
    geom2_m: float = 0.0
    geom3_m: float = 0.0
    geom4_m: float = 0.0
    barrels: int = 1
    k_entry: float = 0.0
    k_exit: float = 0.0
    k_avg: float = 0.0
    flap_gate: bool = False
    up_invert_m: float = 0.0
    dn_invert_m: float = 0.0
    slope: float = 0.0
    supported_shape: bool = True


@dataclass
class StructureLink:
    id: str
    kind: str  # PUMP, ORIFICE, WEIR
    from_node: str
    to_node: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class QAIssue:
    severity: str  # ERROR, WARN, INFO
    category: str
    entity: str
    message: str


@dataclass
class SewerNetwork:
    source_path: str
    title: str
    flow_units: str
    is_us_units: bool
    link_offsets_mode: str  # DEPTH or ELEVATION
    options: dict[str, str]
    nodes: dict[str, NodeRecord]
    conduits: dict[str, ConduitRecord]
    structures: dict[str, StructureLink]
    dwf_cms: dict[str, float]
    subcatchment_count: int
    rdii_count: int
    control_rule_count: int
    curves: dict[str, dict[str, Any]]
    timeseries_names: list[str]
    vertices: dict[str, list[tuple[float, float]]]
    qa_issues: list[QAIssue] = field(default_factory=list)

    def adjacency(self, include_structures: bool = True) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """Return (downstream_links_by_node, upstream_links_by_node)."""
        down: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        up: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for cid, c in self.conduits.items():
            down.setdefault(c.from_node, []).append(cid)
            up.setdefault(c.to_node, []).append(cid)
        if include_structures:
            for sid, s in self.structures.items():
                down.setdefault(s.from_node, []).append(sid)
                up.setdefault(s.to_node, []).append(sid)
        return down, up

    def find_profile_path(self, start_node: str, end_node: str) -> list[str]:
        """Find shortest directed conduit path (list of conduit IDs) from start_node to end_node."""
        if start_node not in self.nodes or end_node not in self.nodes:
            return []
        down, _ = self.adjacency(include_structures=False)
        q: deque[tuple[str, list[str]]] = deque([(start_node, [])])
        visited = {start_node}
        while q:
            node, path = q.popleft()
            if node == end_node:
                return path
            for cid in down.get(node, []):
                nxt = self.conduits[cid].to_node
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [cid]))
        return []

    def longest_conduit_trunks(self, top_k: int = 5) -> list[tuple[float, list[str]]]:
        """Find longest directed conduit-only paths (by total length) for rapid inspection."""
        down, up = self.adjacency(include_structures=False)
        headwaters = [nid for nid in self.nodes if not up.get(nid) and down.get(nid)]
        if not headwaters:
            headwaters = list(self.nodes.keys())

        best_paths: list[tuple[float, list[str]]] = []

        def dfs(node: str, visited: set[str], path: list[str], total_len: float) -> None:
            outs = [cid for cid in down.get(node, []) if self.conduits[cid].to_node not in visited]
            if not outs:
                if path:
                    best_paths.append((total_len, list(path)))
                return
            for cid in outs:
                c = self.conduits[cid]
                visited.add(c.to_node)
                path.append(cid)
                dfs(c.to_node, visited, path, total_len + c.length_m)
                path.pop()
                visited.remove(c.to_node)

        for hw in headwaters:
            dfs(hw, {hw}, [], 0.0)

        best_paths.sort(key=lambda item: item[0], reverse=True)
        return best_paths[:top_k]

    def qa_summary(self) -> dict[str, Any]:
        """Compute general engineering QA/QC metrics and explicit CFL economics."""
        adverse = [c.id for c in self.conduits.values() if c.slope < 0.0]
        flat = [c.id for c in self.conduits.values() if abs(c.slope) < 1e-7]
        with_offsets = [c.id for c in self.conduits.values() if c.in_offset_m > 0.0 or c.out_offset_m > 0.0]
        unsupported_shapes = sorted({c.swmm_shape for c in self.conduits.values() if not c.supported_shape})

        lengths_m = [c.length_m for c in self.conduits.values() if c.length_m > 0]
        min_len_m = min(lengths_m) if lengths_m else 0.0
        max_len_m = max(lengths_m) if lengths_m else 0.0
        total_len_m = sum(lengths_m)

        # Explicit CFL dt estimate for min conduit discretized with 5 cells
        dx_min = max(min_len_m / 5.0, 0.25) if min_len_m > 0 else 1.0
        dt_a1000 = 0.80 * dx_min / 1000.0
        dt_a100 = 0.80 * dx_min / 100.0

        pumps = [s.id for s in self.structures.values() if s.kind == "PUMP"]
        orifices = [s.id for s in self.structures.values() if s.kind == "ORIFICE"]
        weirs = [s.id for s in self.structures.values() if s.kind == "WEIR"]
        junctions = [n.id for n in self.nodes.values() if n.kind == "JUNCTION"]
        outfalls = [n.id for n in self.nodes.values() if n.kind == "OUTFALL"]
        storages = [n.id for n in self.nodes.values() if n.kind == "STORAGE"]

        blockers = []
        if len(self.conduits) > 1:
            blockers.append(
                f"Multi-node coupled junction/dropshaft solver ({len(junctions)} junctions, {len(with_offsets)} conduits with invert offsets)"
            )
        if storages:
            blockers.append(f"Volume-conservative tabular/functional storage units ({len(storages)} basins)")
        if pumps:
            blockers.append(f"Pumping stations ({len(pumps)} pumps)")
        if orifices:
            blockers.append(f"Gated orifices with finite close times ({len(orifices)} orifices)")
        if weirs:
            blockers.append(f"Overflow & surcharged weirs ({len(weirs)} weirs)")
        if self.control_rule_count > 0:
            blockers.append(f"General RTC [CONTROLS] evaluator ({self.control_rule_count} rules)")
        if self.subcatchment_count > 0 or self.rdii_count > 0:
            blockers.append(
                f"Hydrology / external lateral inflow coupling ({self.subcatchment_count} subcatchments, {self.rdii_count} RDII nodes)"
            )

        return {
            "flow_units": self.flow_units,
            "is_us_units": self.is_us_units,
            "link_offsets_mode": self.link_offsets_mode,
            "counts": {
                "junctions": len(junctions),
                "outfalls": len(outfalls),
                "storage": len(storages),
                "conduits": len(self.conduits),
                "pumps": len(pumps),
                "orifices": len(orifices),
                "weirs": len(weirs),
                "subcatchments": self.subcatchment_count,
                "dwf_nodes": len(self.dwf_cms),
                "rdii_nodes": self.rdii_count,
                "control_rules": self.control_rule_count,
                "curves": len(self.curves),
                "timeseries": len(self.timeseries_names),
            },
            "geometry_qa": {
                "total_conduit_length_m": round(total_len_m, 2),
                "min_conduit_length_m": round(min_len_m, 2),
                "max_conduit_length_m": round(max_len_m, 2),
                "adverse_slope_conduits": adverse,
                "flat_slope_conduits": flat,
                "conduits_with_invert_offsets": len(with_offsets),
                "unsupported_shapes": unsupported_shapes,
                "total_dwf_cms": round(sum(self.dwf_cms.values()), 6),
            },
            "explicit_cfl_estimate": {
                "assumed_dx_min_m": round(dx_min, 3),
                "dt_at_a1000_ms": round(dt_a1000 * 1000.0, 3),
                "steps_per_hour_a1000": int(round(3600.0 / dt_a1000)),
                "dt_at_a100_ms": round(dt_a100 * 1000.0, 3),
                "steps_per_hour_a100": int(round(3600.0 / dt_a100)),
            },
            "qa_issues": [
                {"severity": q.severity, "category": q.category, "entity": q.entity, "message": q.message}
                for q in self.qa_issues
            ],
            "current_engine_gaps_for_full_network": blockers,
        }

    def conduit_to_itm_params(self, conduit_id: str) -> dict[str, Any]:
        """Convert a parsed conduit into exact SI parameters for itm_master.PipeSolver."""
        c = self.conduits[conduit_id]
        if c.itm_shape == "CIRCULAR":
            p1, p2, p3 = c.geom1_m, 0.0, 0.0
        elif c.itm_shape == "RECTANGULAR":
            # SWMM XSECTIONS: Geom1 = Height, Geom2 = Width.
            # libitm_core RECTANGULAR: p1 = width, p2 = height!
            p1, p2, p3 = c.geom2_m, c.geom1_m, 0.0
        elif c.itm_shape == "TRAPEZOIDAL":
            avg_m = 0.5 * (c.geom3_m + c.geom4_m)
            p1, p2, p3 = c.geom2_m, c.geom1_m, avg_m
        elif c.itm_shape in ("EGG", "HORSESHOE"):
            p1, p2, p3 = c.geom1_m, 0.0, 0.0
        else:
            raise ValueError(f"Unsupported conduit shape '{c.swmm_shape}' on link '{conduit_id}'")

        return {
            "conduit_id": c.id,
            "from_node": c.from_node,
            "to_node": c.to_node,
            "shape": c.itm_shape,
            "p1": p1,
            "p2": p2,
            "p3": p3,
            "closed_top": c.closed_top,
            "length": c.length_m,
            "slope": c.slope,
            "manning_n": c.manning_n,
            "up_invert_m": c.up_invert_m,
            "dn_invert_m": c.dn_invert_m,
            "in_offset_m": c.in_offset_m,
            "out_offset_m": c.out_offset_m,
            "barrels": c.barrels,
            "swmm_shape": c.swmm_shape,
        }


def _strip_comment(line: str) -> str:
    idx = line.find(";")
    return line[:idx].strip() if idx != -1 else line.strip()


def _f(tok: str, default: float = 0.0) -> float:
    try:
        return float(tok)
    except (ValueError, TypeError):
        return default


def _parse_month(date_str: str) -> int | None:
    parts = re.split(r"[/\-]", date_str.strip())
    if len(parts) >= 3:
        m = int(_f(parts[0], 0))
        if 1 <= m <= 12:
            return m
    return None


def parse_swmm_inp(path: str | Path) -> SewerNetwork:
    """Parse any standard EPA-SWMM 5 .inp file into a normalized SI SewerNetwork with general QA/QC."""
    p = Path(path)
    raw_sections: dict[str, list[str]] = {}
    cur_sec: str | None = None

    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = _strip_comment(raw)
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            cur_sec = s[1:-1].strip().upper()
            raw_sections.setdefault(cur_sec, [])
        elif cur_sec is not None:
            raw_sections[cur_sec].append(s)

    title = " | ".join(raw_sections.get("TITLE", [])[:3]) or p.stem

    options: dict[str, str] = {}
    for row in raw_sections.get("OPTIONS", []):
        parts = row.split(None, 1)
        if len(parts) == 2:
            options[parts[0].upper()] = parts[1].strip().upper()

    flow_units = options.get("FLOW_UNITS", "CFS")
    is_us = flow_units in US_FLOW_UNITS
    len_scale = FT_TO_M if is_us else 1.0
    area_scale = FT2_TO_M2 if is_us else 1.0
    q_scale = FLOW_UNIT_TO_CMS.get(flow_units, CFS_TO_CMS)
    weir_scale = WEIR_US_TO_SI if is_us else 1.0
    link_offsets_mode = options.get("LINK_OFFSETS", "DEPTH")

    qa_issues: list[QAIssue] = []
    nodes: dict[str, NodeRecord] = {}

    for row in raw_sections.get("JUNCTIONS", []):
        t = row.split()
        if len(t) < 2:
            continue
        nid = t[0]
        nodes[nid] = NodeRecord(
            id=nid,
            kind="JUNCTION",
            invert_elev_m=_f(t[1]) * len_scale,
            max_depth_m=_f(t[2] if len(t) > 2 else "0") * len_scale,
            init_depth_m=_f(t[3] if len(t) > 3 else "0") * len_scale,
            surcharge_depth_m=_f(t[4] if len(t) > 4 else "0") * len_scale,
            ponded_area_m2=_f(t[5] if len(t) > 5 else "0") * area_scale,
        )

    for row in raw_sections.get("OUTFALLS", []):
        t = row.split()
        if len(t) < 3:
            continue
        nid = t[0]
        otype = t[2].upper()
        stage = t[3] if len(t) > 3 else ""
        gated = any(tok.upper() == "YES" for tok in t[3:])
        nodes[nid] = NodeRecord(
            id=nid,
            kind="OUTFALL",
            invert_elev_m=_f(t[1]) * len_scale,
            max_depth_m=0.0,
            outfall_type=otype,
            outfall_stage=stage,
            gated=gated,
        )

    for row in raw_sections.get("STORAGE", []):
        t = row.split()
        if len(t) < 5:
            continue
        nid = t[0]
        curve_ref = t[5] if len(t) > 5 else ""
        nodes[nid] = NodeRecord(
            id=nid,
            kind="STORAGE",
            invert_elev_m=_f(t[1]) * len_scale,
            max_depth_m=_f(t[2]) * len_scale,
            init_depth_m=_f(t[3]) * len_scale,
            storage_curve=curve_ref,
        )

    conduits: dict[str, ConduitRecord] = {}
    for row in raw_sections.get("CONDUITS", []):
        t = row.split()
        if len(t) < 5:
            continue
        cid = t[0]
        conduits[cid] = ConduitRecord(
            id=cid,
            from_node=t[1],
            to_node=t[2],
            length_m=_f(t[3]) * len_scale,
            manning_n=_f(t[4], 0.013),
            in_offset_m=_f(t[5] if len(t) > 5 else "0") * len_scale,
            out_offset_m=_f(t[6] if len(t) > 6 else "0") * len_scale,
            init_flow_cms=_f(t[7] if len(t) > 7 else "0") * q_scale,
            max_flow_cms=_f(t[8] if len(t) > 8 else "0") * q_scale,
        )

    structures: dict[str, StructureLink] = {}
    for row in raw_sections.get("PUMPS", []):
        t = row.split()
        if len(t) >= 4:
            structures[t[0]] = StructureLink(
                id=t[0], kind="PUMP", from_node=t[1], to_node=t[2],
                params={"curve": t[3], "status": t[4] if len(t) > 4 else "ON"},
            )
    for row in raw_sections.get("ORIFICES", []):
        t = row.split()
        if len(t) >= 6:
            close_hr = _f(t[7] if len(t) > 7 else "0")
            structures[t[0]] = StructureLink(
                id=t[0], kind="ORIFICE", from_node=t[1], to_node=t[2],
                params={
                    "type": t[3], "offset_m": _f(t[4]) * len_scale,
                    "qcoeff": _f(t[5]),  # dimensionless
                    "gated": (t[6].upper() == "YES") if len(t) > 6 else False,
                    "close_time_s": close_hr * 3600.0,  # SWMM CloseTime is in HOURS!
                },
            )
    for row in raw_sections.get("WEIRS", []):
        t = row.split()
        if len(t) >= 6:
            qcoeff_raw = _f(t[5])
            structures[t[0]] = StructureLink(
                id=t[0], kind="WEIR", from_node=t[1], to_node=t[2],
                params={
                    "type": t[3], "crest_m": _f(t[4]) * len_scale,
                    "qcoeff_raw": qcoeff_raw,
                    "qcoeff_si": qcoeff_raw * weir_scale,  # exact ft^(1/2)/s -> m^(1/2)/s
                    "gated": (t[6].upper() == "YES") if len(t) > 6 else False,
                },
            )

    for row in raw_sections.get("XSECTIONS", []):
        t = row.split()
        if len(t) < 3:
            continue
        lid = t[0]
        swmm_shape = t[1].upper()
        g1 = _f(t[2]) * len_scale
        g2 = _f(t[3] if len(t) > 3 else "0") * len_scale
        g3_raw = _f(t[4] if len(t) > 4 else "0")
        g4_raw = _f(t[5] if len(t) > 5 else "0")
        g3 = g3_raw if swmm_shape == "TRAPEZOIDAL" else g3_raw * len_scale
        g4 = g4_raw if swmm_shape == "TRAPEZOIDAL" else g4_raw * len_scale
        barrels = int(round(_f(t[6] if len(t) > 6 else "1", 1.0))) or 1

        if lid in conduits:
            c = conduits[lid]
            c.swmm_shape = swmm_shape
            c.geom1_m, c.geom2_m, c.geom3_m, c.geom4_m = g1, g2, g3, g4
            c.barrels = barrels
            if swmm_shape in SWMM_TO_ITM_SHAPE:
                c.itm_shape, c.closed_top = SWMM_TO_ITM_SHAPE[swmm_shape]
                c.supported_shape = True
            else:
                c.itm_shape = swmm_shape
                c.supported_shape = False
                qa_issues.append(QAIssue("WARN", "GEOMETRY", lid, f"Shape '{swmm_shape}' requires custom tabulated profile"))
        elif lid in structures:
            structures[lid].params.update({"shape": swmm_shape, "geom1_m": g1, "geom2_m": g2})

    for row in raw_sections.get("LOSSES", []):
        t = row.split()
        if len(t) >= 4 and t[0] in conduits:
            c = conduits[t[0]]
            c.k_entry = _f(t[1])
            c.k_exit = _f(t[2])
            c.k_avg = _f(t[3])
            c.flap_gate = (len(t) > 4 and t[4].upper() == "YES")

    # Compute exact upstream/downstream inverts and bed slopes for every conduit
    for cid, c in conduits.items():
        n_up = nodes.get(c.from_node)
        n_dn = nodes.get(c.to_node)
        if not n_up or not n_dn:
            qa_issues.append(QAIssue("ERROR", "TOPOLOGY", cid, f"Missing endpoint node ({c.from_node} -> {c.to_node})"))
            continue
        if link_offsets_mode == "ELEVATION":
            c.up_invert_m = c.in_offset_m if c.in_offset_m > 0 else n_up.invert_elev_m
            c.dn_invert_m = c.out_offset_m if c.out_offset_m > 0 else n_dn.invert_elev_m
            c.in_offset_m = max(0.0, c.up_invert_m - n_up.invert_elev_m)
            c.out_offset_m = max(0.0, c.dn_invert_m - n_dn.invert_elev_m)
        else:
            c.up_invert_m = n_up.invert_elev_m + c.in_offset_m
            c.dn_invert_m = n_dn.invert_elev_m + c.out_offset_m

        if c.length_m > 0:
            c.slope = (c.up_invert_m - c.dn_invert_m) / c.length_m
        else:
            qa_issues.append(QAIssue("ERROR", "GEOMETRY", cid, "Zero or negative conduit length"))

        if c.closed_top and c.manning_n > 0.05:
            qa_issues.append(
                QAIssue("WARN", "ROUGHNESS", cid, f"Unusually high closed-conduit Manning n = {c.manning_n:.3f} (check if synthetic loss roughness)")
            )

    # Parse [CURVES] with case-insensitive lookup & stepped-area stiffness audit
    curves: dict[str, dict[str, Any]] = {}
    curves_ci: dict[str, str] = {}
    for row in raw_sections.get("CURVES", []):
        t = row.split()
        if len(t) < 3:
            continue
        cname = t[0]
        curves_ci.setdefault(cname.upper(), cname)
        if cname not in curves:
            curves[cname] = {"type": "", "points": []}
        if len(t) >= 4 and not re.match(r"^[+-]?\d", t[1]):
            curves[cname]["type"] = t[1].upper()
            x_val, y_val = _f(t[2]), _f(t[3])
        else:
            x_val, y_val = _f(t[1]), _f(t[2])
        curves[cname]["points"].append((x_val, y_val))

    for cname, cdata in curves.items():
        if cdata["type"] == "STORAGE" and len(cdata["points"]) >= 2:
            pts = cdata["points"]
            max_jump = 1.0
            for k in range(len(pts) - 1):
                a0, a1 = pts[k][1], pts[k + 1][1]
                if a0 > 0 and a1 > a0:
                    max_jump = max(max_jump, a1 / a0)
            if max_jump >= 10.0:
                qa_issues.append(
                    QAIssue("WARN", "STORAGE_STIFFNESS", cname, f"Stepped storage area jumps {max_jump:.1f}x across adjacent depths (requires volume-conservative integration)")
                )

    # Check Pump curve references (case-insensitive match vs exact-case mismatch)
    for sid, s in structures.items():
        if s.kind == "PUMP":
            cref = s.params.get("curve", "")
            if cref not in curves:
                if cref.upper() in curves_ci:
                    qa_issues.append(
                        QAIssue("INFO", "CASE_MISMATCH", sid, f"Pump curve ref '{cref}' matched '{curves_ci[cref.upper()]}' case-insensitively")
                    )
                else:
                    qa_issues.append(QAIssue("ERROR", "MISSING_REF", sid, f"Pump curve '{cref}' not found in [CURVES]"))

    # Cross-namespace Node vs Link ID collision check (important for UI/data schemas!)
    all_link_ids = set(conduits.keys()) | set(structures.keys())
    shared_ids = sorted(set(nodes.keys()) & all_link_ids)
    if shared_ids:
        qa_issues.append(
            QAIssue("INFO", "NAMESPACE", ",".join(shared_ids), f"{len(shared_ids)} ID(s) shared across Node and Link namespaces ({', '.join(shared_ids)}) — composite (kind, id) keys required")
        )

    # General RDII month mismatch check against simulation START_DATE..END_DATE
    sim_months: set[int] = set()
    for key in ("START_DATE", "END_DATE"):
        if key in options:
            m = _parse_month(options[key])
            if m is not None:
                sim_months.add(m)
    if sim_months and raw_sections.get("RDII"):
        uh_months: dict[str, set[int]] = {}
        for row in raw_sections.get("HYDROGRAPHS", []):
            t = row.split()
            if len(t) >= 3:
                mon = MONTH_NAMES.get(t[1][:3].upper())
                if mon is not None:
                    uh_months.setdefault(t[0].upper(), set()).add(mon)
        for uh_name, defined_months in uh_months.items():
            if defined_months and not (defined_months & sim_months):
                qa_issues.append(
                    QAIssue("WARN", "HYDROLOGY_RDII", uh_name, f"RDII hydrograph '{uh_name}' defines months {sorted(defined_months)} but simulation runs in month(s) {sorted(sim_months)} (RDII will contribute zero inflow)")
                )

    # General Zero-Deadband Pump Rule Chatter check in [CONTROLS]
    control_rows = raw_sections.get("CONTROLS", [])
    control_rules = 0
    pump_thresholds: dict[tuple[str, str], dict[str, list[float]]] = {}
    cur_conds: list[tuple[str, str, float]] = []
    for row in control_rows:
        up_row = row.upper()
        if up_row.startswith("RULE "):
            control_rules += 1
            cur_conds = []
            continue
        m_cond = re.search(r"\bNODE\s+(\S+)\s+(DEPTH|HEAD)\s*([<>])\s*([0-9.]+)", up_row)
        if m_cond:
            cur_conds.append((m_cond.group(1), m_cond.group(2), float(m_cond.group(4))))
        m_act = re.search(r"\bTHEN\s+PUMP\s+(\S+)\s+STATUS\s*=\s*(ON|OFF)", up_row)
        if m_act and len(cur_conds) == 1:
            pname, action = m_act.group(1), m_act.group(2)
            node_id, attr, val = cur_conds[0]
            pump_thresholds.setdefault((pname, f"{node_id}.{attr}"), {"ON": [], "OFF": []})[action].append(val)
    for (pname, key), acts in pump_thresholds.items():
        for on_v in acts["ON"]:
            for off_v in acts["OFF"]:
                if abs(on_v - off_v) < 1e-6:
                    qa_issues.append(
                        QAIssue("WARN", "RTC_CHATTER", pname, f"Zero-deadband pump control chatter risk on {key} = {on_v} (ON and OFF trigger at identical threshold)")
                    )

    for row in raw_sections.get("COORDINATES", []):
        t = row.split()
        if len(t) >= 3 and t[0] in nodes:
            nodes[t[0]].x = _f(t[1])
            nodes[t[0]].y = _f(t[2])

    vertices: dict[str, list[tuple[float, float]]] = {}
    for row in raw_sections.get("VERTICES", []):
        t = row.split()
        if len(t) >= 3:
            vertices.setdefault(t[0], []).append((_f(t[1]), _f(t[2])))

    dwf_cms: dict[str, float] = {}
    for row in raw_sections.get("DWF", []):
        t = row.split()
        if len(t) >= 3 and t[1].upper() == "FLOW":
            dwf_cms[t[0]] = dwf_cms.get(t[0], 0.0) + _f(t[2]) * q_scale

    ts_names = sorted({row.split()[0] for row in raw_sections.get("TIMESERIES", []) if row.split()})

    return SewerNetwork(
        source_path=str(p),
        title=title,
        flow_units=flow_units,
        is_us_units=is_us,
        link_offsets_mode=link_offsets_mode,
        options=options,
        nodes=nodes,
        conduits=conduits,
        structures=structures,
        dwf_cms=dwf_cms,
        subcatchment_count=len(raw_sections.get("SUBCATCHMENTS", [])),
        rdii_count=len(raw_sections.get("RDII", [])),
        control_rule_count=control_rules,
        curves=curves,
        timeseries_names=ts_names,
        vertices=vertices,
        qa_issues=qa_issues,
    )
