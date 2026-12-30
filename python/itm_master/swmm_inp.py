"""
General-purpose, zero-dependency EPA-SWMM 5 (.inp) sewer network parser,
unit converter (US Customary <-> SI), consulting QA/QC auditor, and topology engine.

Designed for ALL general municipal sewer/stormwater systems — never hardcoded
to a single project:
  - Case-insensitive lookup across ALL SWMM namespaces (Nodes, Conduits, Structures,
    Curves, TimeSeries, Subcatchments) while preserving original display IDs.
  - Supports ALL SWMM FLOW_UNITS (CFS, GPM, MGD, CMS, LPS, MLD) and BOTH
    LINK_OFFSETS modes (DEPTH and ELEVATION, including negative/zero coastal datums
    and '*' flush tokens) for conduits, orifices, and weirs.
  - Parses [JUNCTIONS], [OUTFALLS], [STORAGE] (TABULAR & FUNCTIONAL), [DIVIDERS],
    [CONDUITS], [PUMPS], [ORIFICES], [WEIRS], [OUTLETS], [XSECTIONS], [LOSSES],
    [CONTROLS], [DWF], [INFLOWS], [SUBCATCHMENTS], [RDII], [HYDROGRAPHS], [CURVES]
    (with SI-converted points), [TIMESERIES], [COORDINATES], [VERTICES], [POLYGONS].
  - Automated consulting QA/QC audit: ADVERSE_SLOPE, FLAT_SLOPE, INVERT_OFFSET,
    CROWN_ABOVE_RIM, BOTTLENECK_SIZE_REDUCTION, ORPHAN_NODE, MISSING_COORDS,
    MISSING_CURVE, MISSING_TIMESERIES, ROUGHNESS, STORAGE_STIFFNESS, NAMESPACE,
    HYDROLOGY_RDII, RTC_CHATTER, CASE_MISMATCH.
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
ACRE_TO_HA = 0.40468564224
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
    kind: str  # JUNCTION, OUTFALL, STORAGE, DIVIDER
    invert_elev_m: float
    max_depth_m: float
    init_depth_m: float = 0.0
    surcharge_depth_m: float = 0.0
    ponded_area_m2: float = 0.0
    outfall_type: str = ""
    outfall_stage: str = ""
    outfall_fixed_stage_m: float | None = None
    gated: bool = False
    storage_shape: str = ""
    storage_curve: str = ""
    storage_func_params: tuple[float, float, float] | None = None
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
    kind: str  # PUMP, ORIFICE, WEIR, OUTLET
    from_node: str
    to_node: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SubcatchmentRecord:
    id: str
    rain_gage: str
    outlet: str
    area_ha: float
    pct_imperv: float
    width_m: float
    pct_slope: float
    polygon: list[tuple[float, float]] = field(default_factory=list)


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
    subcatchments: dict[str, SubcatchmentRecord]
    dwf_cms: dict[str, float]
    inflows_count: int
    rdii_count: int
    control_rule_count: int
    control_rules_text: list[str]
    curves: dict[str, dict[str, Any]]
    timeseries_names: list[str]
    vertices: dict[str, list[tuple[float, float]]]
    qa_issues: list[QAIssue] = field(default_factory=list)

    @property
    def subcatchment_count(self) -> int:
        return len(self.subcatchments)

    def adjacency(self, include_structures: bool = True) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
        """Return (downstream_edges, upstream_edges) where each edge is (kind, link_id)."""
        down: dict[str, list[tuple[str, str]]] = {nid: [] for nid in self.nodes}
        up: dict[str, list[tuple[str, str]]] = {nid: [] for nid in self.nodes}
        for cid, c in self.conduits.items():
            down.setdefault(c.from_node, []).append(("CONDUIT", cid))
            up.setdefault(c.to_node, []).append(("CONDUIT", cid))
        if include_structures:
            for sid, s in self.structures.items():
                down.setdefault(s.from_node, []).append((s.kind, sid))
                up.setdefault(s.to_node, []).append((s.kind, sid))
        return down, up

    def trace_upstream(self, start_node: str, include_structures: bool = True) -> dict[str, Any]:
        """Trace the full upstream tributary tree feeding start_node."""
        if start_node not in self.nodes:
            return {"nodes": [], "conduits": [], "structures": [], "total_length_m": 0.0}
        _, up = self.adjacency(include_structures=include_structures)
        visited_nodes = {start_node}
        traced_conduits: list[str] = []
        traced_structs: list[str] = []
        q: deque[str] = deque([start_node])
        while q:
            cur = q.popleft()
            for kind, lid in up.get(cur, []):
                if kind == "CONDUIT":
                    c = self.conduits[lid]
                    if lid not in traced_conduits:
                        traced_conduits.append(lid)
                    if c.from_node not in visited_nodes:
                        visited_nodes.add(c.from_node)
                        q.append(c.from_node)
                else:
                    s = self.structures[lid]
                    if lid not in traced_structs:
                        traced_structs.append(lid)
                    if s.from_node not in visited_nodes:
                        visited_nodes.add(s.from_node)
                        q.append(s.from_node)
        total_len = sum(self.conduits[cid].length_m for cid in traced_conduits)
        return {
            "nodes": sorted(visited_nodes),
            "conduits": traced_conduits,
            "structures": traced_structs,
            "total_length_m": round(total_len, 2),
        }

    def trace_downstream(self, start_node: str, include_structures: bool = True) -> dict[str, Any]:
        """Trace all downstream paths from start_node to outfalls/termini."""
        if start_node not in self.nodes:
            return {"nodes": [], "conduits": [], "structures": [], "total_length_m": 0.0}
        down, _ = self.adjacency(include_structures=include_structures)
        visited_nodes = {start_node}
        traced_conduits: list[str] = []
        traced_structs: list[str] = []
        q: deque[str] = deque([start_node])
        while q:
            cur = q.popleft()
            for kind, lid in down.get(cur, []):
                if kind == "CONDUIT":
                    c = self.conduits[lid]
                    if lid not in traced_conduits:
                        traced_conduits.append(lid)
                    if c.to_node not in visited_nodes:
                        visited_nodes.add(c.to_node)
                        q.append(c.to_node)
                else:
                    s = self.structures[lid]
                    if lid not in traced_structs:
                        traced_structs.append(lid)
                    if s.to_node not in visited_nodes:
                        visited_nodes.add(s.to_node)
                        q.append(s.to_node)
        total_len = sum(self.conduits[cid].length_m for cid in traced_conduits)
        return {
            "nodes": sorted(visited_nodes),
            "conduits": traced_conduits,
            "structures": traced_structs,
            "total_length_m": round(total_len, 2),
        }

    def find_profile_path(self, start_node: str, end_node: str, include_structures: bool = False) -> list[tuple[str, str]]:
        """Find shortest directed path [(kind, link_id), ...] from start_node to end_node."""
        if start_node not in self.nodes or end_node not in self.nodes:
            return []
        down, _ = self.adjacency(include_structures=include_structures)
        q: deque[tuple[str, list[tuple[str, str]]]] = deque([(start_node, [])])
        visited = {start_node}
        while q:
            node, path = q.popleft()
            if node == end_node:
                return path
            for kind, lid in down.get(node, []):
                nxt = self.conduits[lid].to_node if kind == "CONDUIT" else self.structures[lid].to_node
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [(kind, lid)]))
        return []

    def longest_conduit_trunks(self, top_k: int = 5) -> list[tuple[float, list[str]]]:
        """Find longest directed conduit-only paths (by total length) for rapid inspection."""
        down, up = self.adjacency(include_structures=False)
        headwaters = [nid for nid in self.nodes if not up.get(nid) and down.get(nid)]
        if not headwaters:
            headwaters = list(self.nodes.keys())

        best_paths: list[tuple[float, list[str]]] = []

        def dfs(node: str, visited: set[str], path: list[str], total_len: float) -> None:
            outs = [lid for _, lid in down.get(node, []) if self.conduits[lid].to_node not in visited]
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

        dx_min = max(min_len_m / 5.0, 0.25) if min_len_m > 0 else 1.0
        dt_a1000 = 0.80 * dx_min / 1000.0
        dt_a100 = 0.80 * dx_min / 100.0

        pumps = [s.id for s in self.structures.values() if s.kind == "PUMP"]
        orifices = [s.id for s in self.structures.values() if s.kind == "ORIFICE"]
        weirs = [s.id for s in self.structures.values() if s.kind == "WEIR"]
        outlets = [s.id for s in self.structures.values() if s.kind == "OUTLET"]
        junctions = [n.id for n in self.nodes.values() if n.kind == "JUNCTION"]
        outfalls = [n.id for n in self.nodes.values() if n.kind == "OUTFALL"]
        storages = [n.id for n in self.nodes.values() if n.kind == "STORAGE"]
        dividers = [n.id for n in self.nodes.values() if n.kind == "DIVIDER"]

        blockers = []
        if len(self.conduits) > 1:
            blockers.append(f"Multi-node coupled junction/dropshaft solver ({len(junctions)} junctions, {len(with_offsets)} offset pipes)")
        if storages:
            blockers.append(f"Volume-conservative storage units ({len(storages)} basins)")
        if pumps:
            blockers.append(f"Pumping stations ({len(pumps)} pumps)")
        if orifices:
            blockers.append(f"Gated orifices ({len(orifices)} orifices)")
        if weirs:
            blockers.append(f"Overflow & surcharged weirs ({len(weirs)} weirs)")
        if outlets:
            blockers.append(f"Rating-curve outlets ({len(outlets)} outlets)")
        if dividers:
            blockers.append(f"Flow dividers ({len(dividers)} dividers)")
        if self.control_rule_count > 0:
            blockers.append(f"Real-time [CONTROLS] evaluator ({self.control_rule_count} rules)")
        if len(self.subcatchments) > 0 or self.rdii_count > 0 or self.inflows_count > 0:
            blockers.append(f"Hydrology/inflows ({len(self.subcatchments)} subcatchments, {self.rdii_count} RDII, {self.inflows_count} direct inflows)")

        return {
            "flow_units": self.flow_units,
            "is_us_units": self.is_us_units,
            "link_offsets_mode": self.link_offsets_mode,
            "counts": {
                "junctions": len(junctions),
                "outfalls": len(outfalls),
                "storage": len(storages),
                "dividers": len(dividers),
                "conduits": len(self.conduits),
                "pumps": len(pumps),
                "orifices": len(orifices),
                "weirs": len(weirs),
                "outlets": len(outlets),
                "subcatchments": len(self.subcatchments),
                "dwf_nodes": len(self.dwf_cms),
                "inflows": self.inflows_count,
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
            "flap_gate": c.flap_gate,
            "k_entry": c.k_entry,
            "k_exit": c.k_exit,
            "k_avg": c.k_avg,
            "init_flow_cms": c.init_flow_cms,
            "up_dwf_cms": self.dwf_cms.get(c.from_node, 0.0),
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


def _f_opt(tok: str | None) -> float | None:
    """Parse an optional SWMM numeric token ('*' or empty -> None, preserving 0.0 and negative values!)."""
    if tok is None:
        return None
    s = tok.strip()
    if not s or s == "*":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_month(date_str: str) -> int | None:
    parts = re.split(r"[/\-]", date_str.strip())
    if len(parts) >= 3:
        m = int(_f(parts[0], 0))
        if 1 <= m <= 12:
            return m
    return None


def parse_swmm_inp(path: str | Path) -> SewerNetwork:
    """Parse any standard EPA-SWMM 5 .inp file into a normalized SI SewerNetwork with full QA/QC."""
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
    catch_area_scale = ACRE_TO_HA if is_us else 1.0
    q_scale = FLOW_UNIT_TO_CMS.get(flow_units, CFS_TO_CMS)
    weir_scale = WEIR_US_TO_SI if is_us else 1.0
    link_offsets_mode = options.get("LINK_OFFSETS", "DEPTH")

    qa_issues: list[QAIssue] = []
    nodes: dict[str, NodeRecord] = {}
    nodes_ci: dict[str, str] = {}

    def reg_node(rec: NodeRecord) -> None:
        nodes[rec.id] = rec
        nodes_ci[rec.id.upper()] = rec.id

    def resolve_node(raw_id: str) -> str:
        return nodes_ci.get(raw_id.upper(), raw_id)

    for row in raw_sections.get("JUNCTIONS", []):
        t = row.split()
        if len(t) < 2:
            continue
        reg_node(NodeRecord(
            id=t[0], kind="JUNCTION",
            invert_elev_m=_f(t[1]) * len_scale,
            max_depth_m=_f(t[2] if len(t) > 2 else "0") * len_scale,
            init_depth_m=_f(t[3] if len(t) > 3 else "0") * len_scale,
            surcharge_depth_m=_f(t[4] if len(t) > 4 else "0") * len_scale,
            ponded_area_m2=_f(t[5] if len(t) > 5 else "0") * area_scale,
        ))

    for row in raw_sections.get("OUTFALLS", []):
        t = row.split()
        if len(t) < 3:
            continue
        otype = t[2].upper()
        stage = t[3] if len(t) > 3 and t[3].upper() not in ("YES", "NO") else ""
        fixed_m = (_f(stage) * len_scale) if (otype == "FIXED" and stage) else None
        gated = any(tok.upper() == "YES" for tok in t[3:])
        reg_node(NodeRecord(
            id=t[0], kind="OUTFALL",
            invert_elev_m=_f(t[1]) * len_scale,
            max_depth_m=0.0,
            outfall_type=otype,
            outfall_stage=stage,
            outfall_fixed_stage_m=fixed_m,
            gated=gated,
        ))

    for row in raw_sections.get("STORAGE", []):
        t = row.split()
        if len(t) < 5:
            continue
        shape_kind = t[4].upper()
        curve_ref = t[5] if (shape_kind == "TABULAR" and len(t) > 5) else ""
        func_p = None
        if shape_kind == "FUNCTIONAL" and len(t) >= 8:
            func_p = (_f(t[5]), _f(t[6]), _f(t[7]))
        reg_node(NodeRecord(
            id=t[0], kind="STORAGE",
            invert_elev_m=_f(t[1]) * len_scale,
            max_depth_m=_f(t[2]) * len_scale,
            init_depth_m=_f(t[3]) * len_scale,
            storage_shape=shape_kind,
            storage_curve=curve_ref,
            storage_func_params=func_p,
        ))

    for row in raw_sections.get("DIVIDERS", []):
        t = row.split()
        if len(t) < 4:
            continue
        reg_node(NodeRecord(
            id=t[0], kind="DIVIDER",
            invert_elev_m=_f(t[1]) * len_scale,
            max_depth_m=_f(t[5] if len(t) > 5 else "0") * len_scale,
        ))

    # Parse conduits (preserving raw offset tokens for ELEVATION coastal/negative/star safety!)
    conduits: dict[str, ConduitRecord] = {}
    conduits_ci: dict[str, str] = {}
    raw_conduit_offsets: dict[str, tuple[float | None, float | None]] = {}

    for row in raw_sections.get("CONDUITS", []):
        t = row.split()
        if len(t) < 5:
            continue
        cid = t[0]
        fn = resolve_node(t[1])
        tn = resolve_node(t[2])
        in_raw = _f_opt(t[5] if len(t) > 5 else None)
        out_raw = _f_opt(t[6] if len(t) > 6 else None)
        raw_conduit_offsets[cid] = (
            in_raw * len_scale if in_raw is not None else None,
            out_raw * len_scale if out_raw is not None else None,
        )
        conduits[cid] = ConduitRecord(
            id=cid, from_node=fn, to_node=tn,
            length_m=_f(t[3]) * len_scale,
            manning_n=_f(t[4], 0.013),
            in_offset_m=0.0, out_offset_m=0.0,
            init_flow_cms=_f(t[7] if len(t) > 7 else "0") * q_scale,
            max_flow_cms=_f(t[8] if len(t) > 8 else "0") * q_scale,
        )
        conduits_ci[cid.upper()] = cid

    structures: dict[str, StructureLink] = {}
    structures_ci: dict[str, str] = {}

    def reg_struct(s: StructureLink) -> None:
        structures[s.id] = s
        structures_ci[s.id.upper()] = s.id

    for row in raw_sections.get("PUMPS", []):
        t = row.split()
        if len(t) >= 4:
            reg_struct(StructureLink(
                id=t[0], kind="PUMP", from_node=resolve_node(t[1]), to_node=resolve_node(t[2]),
                params={"curve": t[3], "status": t[4] if len(t) > 4 else "ON"},
            ))
    for row in raw_sections.get("ORIFICES", []):
        t = row.split()
        if len(t) >= 6:
            fn = resolve_node(t[1])
            off_raw = _f_opt(t[4])
            off_m = (off_raw * len_scale) if off_raw is not None else 0.0
            if link_offsets_mode == "ELEVATION" and off_raw is not None and fn in nodes:
                off_m = max(0.0, off_m - nodes[fn].invert_elev_m)
            close_hr = _f(t[7] if len(t) > 7 else "0")
            reg_struct(StructureLink(
                id=t[0], kind="ORIFICE", from_node=fn, to_node=resolve_node(t[2]),
                params={
                    "type": t[3], "offset_m": round(off_m, 4),
                    "qcoeff": _f(t[5]),
                    "gated": (t[6].upper() == "YES") if len(t) > 6 else False,
                    "close_time_s": round(close_hr * 3600.0, 2),
                },
            ))
    for row in raw_sections.get("WEIRS", []):
        t = row.split()
        if len(t) >= 6:
            fn = resolve_node(t[1])
            cr_raw = _f_opt(t[4])
            cr_m = (cr_raw * len_scale) if cr_raw is not None else 0.0
            if link_offsets_mode == "ELEVATION" and cr_raw is not None and fn in nodes:
                cr_m = max(0.0, cr_m - nodes[fn].invert_elev_m)
            qcoeff_raw = _f(t[5])
            reg_struct(StructureLink(
                id=t[0], kind="WEIR", from_node=fn, to_node=resolve_node(t[2]),
                params={
                    "type": t[3], "crest_m": round(cr_m, 4),
                    "qcoeff_raw": qcoeff_raw,
                    "qcoeff_si": round(qcoeff_raw * weir_scale, 6),
                    "gated": (t[6].upper() == "YES") if len(t) > 6 else False,
                },
            ))
    for row in raw_sections.get("OUTLETS", []):
        t = row.split()
        if len(t) >= 5:
            fn = resolve_node(t[1])
            off_raw = _f_opt(t[3])
            off_m = (off_raw * len_scale) if off_raw is not None else 0.0
            if link_offsets_mode == "ELEVATION" and off_raw is not None and fn in nodes:
                off_m = max(0.0, off_m - nodes[fn].invert_elev_m)
            reg_struct(StructureLink(
                id=t[0], kind="OUTLET", from_node=fn, to_node=resolve_node(t[2]),
                params={"type": t[4], "offset_m": round(off_m, 4), "curve_or_coeff": " ".join(t[5:])},
            ))

    for row in raw_sections.get("XSECTIONS", []):
        t = row.split()
        if len(t) < 3:
            continue
        lid_u = t[0].upper()
        swmm_shape = t[1].upper()
        g1 = _f(t[2]) * len_scale
        g2 = _f(t[3] if len(t) > 3 else "0") * len_scale
        g3_raw = _f(t[4] if len(t) > 4 else "0")
        g4_raw = _f(t[5] if len(t) > 5 else "0")
        g3 = g3_raw if swmm_shape == "TRAPEZOIDAL" else g3_raw * len_scale
        g4 = g4_raw if swmm_shape == "TRAPEZOIDAL" else g4_raw * len_scale
        barrels = int(round(_f(t[6] if len(t) > 6 else "1", 1.0))) or 1

        if lid_u in conduits_ci:
            c = conduits[conduits_ci[lid_u]]
            c.swmm_shape = swmm_shape
            c.geom1_m, c.geom2_m, c.geom3_m, c.geom4_m = g1, g2, g3, g4
            c.barrels = barrels
            if swmm_shape in SWMM_TO_ITM_SHAPE:
                c.itm_shape, c.closed_top = SWMM_TO_ITM_SHAPE[swmm_shape]
                c.supported_shape = True
            else:
                c.itm_shape = swmm_shape
                c.supported_shape = False
                qa_issues.append(QAIssue("WARN", "GEOMETRY", c.id, f"Shape '{swmm_shape}' requires custom tabulated profile"))
        elif lid_u in structures_ci:
            structures[structures_ci[lid_u]].params.update({"shape": swmm_shape, "geom1_m": round(g1, 4), "geom2_m": round(g2, 4)})

    for row in raw_sections.get("LOSSES", []):
        t = row.split()
        if len(t) >= 4 and t[0].upper() in conduits_ci:
            c = conduits[conduits_ci[t[0].upper()]]
            c.k_entry = _f(t[1])
            c.k_exit = _f(t[2])
            c.k_avg = _f(t[3])
            c.flap_gate = (len(t) > 4 and t[4].upper() == "YES")

    # Compute exact upstream/downstream inverts, slopes & consulting QA checks
    for cid, c in conduits.items():
        n_up = nodes.get(c.from_node)
        n_dn = nodes.get(c.to_node)
        if not n_up or not n_dn:
            qa_issues.append(QAIssue("ERROR", "TOPOLOGY", cid, f"Missing endpoint node ({c.from_node} -> {c.to_node})"))
            continue

        in_val, out_val = raw_conduit_offsets[cid]
        if link_offsets_mode == "ELEVATION":
            c.up_invert_m = in_val if in_val is not None else n_up.invert_elev_m
            c.dn_invert_m = out_val if out_val is not None else n_dn.invert_elev_m
            c.in_offset_m = max(0.0, c.up_invert_m - n_up.invert_elev_m)
            c.out_offset_m = max(0.0, c.dn_invert_m - n_dn.invert_elev_m)
        else:
            c.in_offset_m = in_val if in_val is not None else 0.0
            c.out_offset_m = out_val if out_val is not None else 0.0
            c.up_invert_m = n_up.invert_elev_m + c.in_offset_m
            c.dn_invert_m = n_dn.invert_elev_m + c.out_offset_m

        if c.length_m > 0:
            c.slope = (c.up_invert_m - c.dn_invert_m) / c.length_m
        else:
            qa_issues.append(QAIssue("ERROR", "GEOMETRY", cid, "Zero or negative conduit length"))

        if c.slope < -1e-7:
            qa_issues.append(QAIssue("WARN", "ADVERSE_SLOPE", cid, f"Adverse bed slope S0 = {c.slope:.5f} (up {c.up_invert_m:.2f} m < dn {c.dn_invert_m:.2f} m)"))
        elif abs(c.slope) <= 1e-7:
            qa_issues.append(QAIssue("INFO", "FLAT_SLOPE", cid, f"Zero/flat bed slope (S0 = 0.0) between {c.from_node} and {c.to_node}"))

        if c.in_offset_m > 0.01 or c.out_offset_m > 0.01:
            qa_issues.append(QAIssue("INFO", "INVERT_OFFSET", cid, f"Non-zero invert offset(s): In={c.in_offset_m:.2f} m, Out={c.out_offset_m:.2f} m"))

        if n_up.max_depth_m > 0 and (c.up_invert_m + c.geom1_m) > (n_up.invert_elev_m + n_up.max_depth_m + 1e-3):
            qa_issues.append(QAIssue("ERROR", "CROWN_ABOVE_RIM", cid, f"Upstream pipe crown ({c.up_invert_m + c.geom1_m:.2f} m) exceeds node '{n_up.id}' rim ({n_up.invert_elev_m + n_up.max_depth_m:.2f} m)"))
        if n_dn.max_depth_m > 0 and (c.dn_invert_m + c.geom1_m) > (n_dn.invert_elev_m + n_dn.max_depth_m + 1e-3):
            qa_issues.append(QAIssue("ERROR", "CROWN_ABOVE_RIM", cid, f"Downstream pipe crown ({c.dn_invert_m + c.geom1_m:.2f} m) exceeds node '{n_dn.id}' rim ({n_dn.invert_elev_m + n_dn.max_depth_m:.2f} m)"))

        if c.closed_top and c.manning_n > 0.05:
            qa_issues.append(QAIssue("WARN", "ROUGHNESS", cid, f"Unusually high closed-conduit Manning n = {c.manning_n:.3f} (check if synthetic loss roughness)"))

    # Downstream size reduction (hydraulic bottleneck) & orphan node checks
    in_by_node: dict[str, list[ConduitRecord]] = {nid: [] for nid in nodes}
    out_by_node: dict[str, list[ConduitRecord]] = {nid: [] for nid in nodes}
    degree_all: dict[str, int] = {nid: 0 for nid in nodes}
    for c in conduits.values():
        if c.to_node in in_by_node:
            in_by_node[c.to_node].append(c)
        if c.from_node in out_by_node:
            out_by_node[c.from_node].append(c)
        degree_all[c.from_node] = degree_all.get(c.from_node, 0) + 1
        degree_all[c.to_node] = degree_all.get(c.to_node, 0) + 1
    for s in structures.values():
        degree_all[s.from_node] = degree_all.get(s.from_node, 0) + 1
        degree_all[s.to_node] = degree_all.get(s.to_node, 0) + 1

    for nid, n in nodes.items():
        if degree_all.get(nid, 0) == 0:
            qa_issues.append(QAIssue("WARN", "ORPHAN_NODE", nid, f"Disconnected orphan {n.kind} node '{nid}' has zero connected links"))
        ins = in_by_node.get(nid, [])
        outs = out_by_node.get(nid, [])
        if len(ins) >= 1 and len(outs) == 1:
            max_in_h = max(c.geom1_m for c in ins)
            out_c = outs[0]
            if out_c.geom1_m < 0.85 * max_in_h and out_c.barrels <= 1:
                qa_issues.append(
                    QAIssue("WARN", "BOTTLENECK_SIZE_REDUCTION", out_c.id, f"Downstream size drop at node '{nid}': incoming {max_in_h:.2f} m -> outgoing '{out_c.id}' {out_c.geom1_m:.2f} m")
                )

    # Parse [CURVES] with exact SI point conversions & stiffness checks
    curves: dict[str, dict[str, Any]] = {}
    curves_ci: dict[str, str] = {}
    for row in raw_sections.get("CURVES", []):
        t = row.split()
        if len(t) < 3:
            continue
        cname = t[0]
        curves_ci.setdefault(cname.upper(), cname)
        if cname not in curves:
            curves[cname] = {"type": "", "points": [], "points_si": []}
        if len(t) >= 4 and not re.match(r"^[+-]?\d", t[1]):
            curves[cname]["type"] = t[1].upper()
            x_val, y_val = _f(t[2]), _f(t[3])
        else:
            x_val, y_val = _f(t[1]), _f(t[2])
        curves[cname]["points"].append((x_val, y_val))
        ctype = curves[cname]["type"]
        if ctype == "STORAGE":
            curves[cname]["points_si"].append((x_val * len_scale, y_val * area_scale))
        elif ctype == "PUMP1":
            vol_scale = (FT_TO_M ** 3) if is_us else 1.0
            curves[cname]["points_si"].append((x_val * vol_scale, y_val * q_scale))
        elif ctype.startswith("PUMP"):
            curves[cname]["points_si"].append((x_val * len_scale, y_val * q_scale))
        else:
            curves[cname]["points_si"].append((x_val, y_val))

    for cname, cdata in curves.items():
        if cdata["type"] == "STORAGE" and len(cdata["points"]) >= 2:
            pts = cdata["points"]
            max_jump = 1.0
            for k in range(len(pts) - 1):
                a0, a1 = pts[k][1], pts[k + 1][1]
                if a0 > 0 and a1 > a0:
                    max_jump = max(max_jump, a1 / a0)
            if max_jump >= 10.0:
                qa_issues.append(QAIssue("WARN", "STORAGE_STIFFNESS", cname, f"Stepped storage area jumps {max_jump:.1f}x across adjacent depths (requires volume-conservative integration)"))

    ts_names_list = sorted({row.split()[0] for row in raw_sections.get("TIMESERIES", []) if row.split()})
    ts_ci = {name.upper(): name for name in ts_names_list}

    # Verify curve & timeseries references on pumps, storage, outfalls
    for sid, s in structures.items():
        if s.kind == "PUMP":
            cref = s.params.get("curve", "")
            if cref and cref not in curves:
                if cref.upper() in curves_ci:
                    qa_issues.append(QAIssue("INFO", "CASE_MISMATCH", sid, f"Pump curve ref '{cref}' matched '{curves_ci[cref.upper()]}' case-insensitively"))
                else:
                    qa_issues.append(QAIssue("ERROR", "MISSING_CURVE", sid, f"Pump curve '{cref}' not found in [CURVES]"))
    for nid, n in nodes.items():
        if n.kind == "STORAGE" and n.storage_shape == "TABULAR" and n.storage_curve:
            if n.storage_curve.upper() not in curves_ci:
                qa_issues.append(QAIssue("ERROR", "MISSING_CURVE", nid, f"Storage curve '{n.storage_curve}' not found in [CURVES]"))
        if n.kind == "OUTFALL" and n.outfall_type == "TIMESERIES" and n.outfall_stage:
            if n.outfall_stage.upper() not in ts_ci:
                qa_issues.append(QAIssue("ERROR", "MISSING_TIMESERIES", nid, f"Outfall timeseries '{n.outfall_stage}' not found in [TIMESERIES]"))

    # Cross-namespace Node vs Link ID collision check
    all_link_ids = set(conduits.keys()) | set(structures.keys())
    shared_ids = sorted(set(nodes.keys()) & all_link_ids)
    if shared_ids:
        qa_issues.append(QAIssue("INFO", "NAMESPACE", ",".join(shared_ids), f"{len(shared_ids)} ID(s) shared across Node and Link namespaces ({', '.join(shared_ids)}) — handled safely via composite (kind, id) keys"))

    # RDII month mismatch check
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
                qa_issues.append(QAIssue("WARN", "HYDROLOGY_RDII", uh_name, f"RDII hydrograph '{uh_name}' defines months {sorted(defined_months)} but simulation runs in month(s) {sorted(sim_months)} (RDII contributes zero inflow)"))

    # Zero-deadband pump control chatter check + capture control rules text
    control_rows = raw_sections.get("CONTROLS", [])
    control_rules = 0
    control_rules_text: list[str] = []
    cur_rule_lines: list[str] = []
    pump_thresholds: dict[tuple[str, str], dict[str, list[float]]] = {}
    cur_conds: list[tuple[str, str, float]] = []
    for row in control_rows:
        up_row = row.upper()
        if up_row.startswith("RULE "):
            if cur_rule_lines:
                control_rules_text.append(" | ".join(cur_rule_lines))
            control_rules += 1
            cur_rule_lines = [row]
            cur_conds = []
            continue
        cur_rule_lines.append(row)
        m_cond = re.search(r"\bNODE\s+(\S+)\s+(DEPTH|HEAD)\s*([<>])\s*([0-9.]+)", up_row)
        if m_cond:
            cur_conds.append((m_cond.group(1), m_cond.group(2), float(m_cond.group(4))))
        m_act = re.search(r"\bTHEN\s+PUMP\s+(\S+)\s+STATUS\s*=\s*(ON|OFF)", up_row)
        if m_act and len(cur_conds) == 1:
            pname, action = m_act.group(1), m_act.group(2)
            node_id, attr, val = cur_conds[0]
            pump_thresholds.setdefault((pname, f"{node_id}.{attr}"), {"ON": [], "OFF": []})[action].append(val)
    if cur_rule_lines:
        control_rules_text.append(" | ".join(cur_rule_lines))

    for (pname, key), acts in pump_thresholds.items():
        for on_v in acts["ON"]:
            for off_v in acts["OFF"]:
                if abs(on_v - off_v) < 1e-6:
                    qa_issues.append(QAIssue("WARN", "RTC_CHATTER", pname, f"Zero-deadband pump control chatter risk on {key} = {on_v} (ON and OFF trigger at identical threshold)"))

    # Subcatchments & [POLYGONS]
    subcatchments: dict[str, SubcatchmentRecord] = {}
    sub_ci: dict[str, str] = {}
    for row in raw_sections.get("SUBCATCHMENTS", []):
        t = row.split()
        if len(t) >= 6:
            sid = t[0]
            subcatchments[sid] = SubcatchmentRecord(
                id=sid, rain_gage=t[1], outlet=resolve_node(t[2]),
                area_ha=round(_f(t[3]) * catch_area_scale, 4),
                pct_imperv=_f(t[4]),
                width_m=round(_f(t[5]) * len_scale, 2),
                pct_slope=_f(t[6] if len(t) > 6 else "0"),
            )
            sub_ci[sid.upper()] = sid

    for row in raw_sections.get("POLYGONS", []):
        t = row.split()
        if len(t) >= 3 and t[0].upper() in sub_ci:
            subcatchments[sub_ci[t[0].upper()]].polygon.append((_f(t[1]), _f(t[2])))

    # Coordinates & Vertices (case-insensitive)
    for row in raw_sections.get("COORDINATES", []):
        t = row.split()
        if len(t) >= 3 and t[0].upper() in nodes_ci:
            n = nodes[nodes_ci[t[0].upper()]]
            n.x = _f(t[1])
            n.y = _f(t[2])

    missing_coords = [nid for nid, n in nodes.items() if n.x is None or n.y is None]
    if missing_coords and len(missing_coords) < len(nodes):
        qa_issues.append(QAIssue("WARN", "MISSING_COORDS", ",".join(missing_coords[:5]), f"{len(missing_coords)} node(s) missing [COORDINATES]"))

    vertices: dict[str, list[tuple[float, float]]] = {}
    for row in raw_sections.get("VERTICES", []):
        t = row.split()
        if len(t) >= 3:
            lu = t[0].upper()
            canon = conduits_ci.get(lu) or structures_ci.get(lu) or t[0]
            vertices.setdefault(canon, []).append((_f(t[1]), _f(t[2])))

    dwf_cms: dict[str, float] = {}
    for row in raw_sections.get("DWF", []):
        t = row.split()
        if len(t) >= 3 and t[1].upper() == "FLOW":
            nid = resolve_node(t[0])
            dwf_cms[nid] = dwf_cms.get(nid, 0.0) + _f(t[2]) * q_scale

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
        subcatchments=subcatchments,
        dwf_cms=dwf_cms,
        inflows_count=len(raw_sections.get("INFLOWS", [])),
        rdii_count=len(raw_sections.get("RDII", [])),
        control_rule_count=control_rules,
        control_rules_text=control_rules_text,
        curves=curves,
        timeseries_names=ts_names_list,
        vertices=vertices,
        qa_issues=qa_issues,
    )
