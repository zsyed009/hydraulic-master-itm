# Experiment 004: General Municipal Sewer Network Audit & Multi-Agent Adversarial Review

**Test Reference File:** `7MPF_CSO_08.inp` (Detroit Seven Mile / Puritan-Fenkell Combined Sewer Overflow EPA-SWMM 5 model — 72-hr storm, US Customary `CFS`/ft, NAVD88 coordinates).  
**General-Purpose Audit Tool:** `python/itm_master/swmm_inp.py` + `examples/05_general_sewer_inp_audit.py` (works on *any* standard EPA-SWMM 5 `.inp` file in US or SI units).  
**Review Board:** `ui-ux-consultant`, `student-reviewer`, `veteran-modeler` (22-yr PC-SWMM / SWMM / InfoWorks ICM / ITM), and `independent-researcher` (strictly bound by `AGENTS.md`).

---

## 1. Honest Executive Scorecard Today

| Reviewer | Score Today | Brutal Verdict |
| :--- | :---: | :--- |
| **Grumpy Veteran Modeler** (`PC-SWMM / InfoWorks ICM / ITM`) | **1.5 / 10** | Hard reject for municipal consulting: single-pipe solver, 30 s cap, fake Chicago GIS, SI-only, no `.inp` import, no junctions/storage/pumps/orifices/weirs/RTC, no click-two-nodes profile or sortable QA/QC tables. |
| **Demanding Grad Student** (Learning ITM) | **3.2 / 10** | Developer benchmark harness in dark CSS: zero tooltips on 22 inputs, developer jargon (`MCUPS`, `NS`, `HLLS-TPA`), missing X-axis time ticks on Tab 3, `#init_head` overloading 3 physical meanings, no 1-click Copy TSV / 300-DPI Light PNG / LaTeX / standalone Python export. |
| **Independent Physics Researcher** (`AGENTS.md` Audit) | **FAIL for full networks** | Explicit global-step FVM at `a = 1000 m/s` hits an **exact 106M–213M step CFL wall** over 72 hr (~2.6 hr CPU vs. <3 s SWMM); plus 6 existing `core/` & `gpu/` defects (broken CUDA parity, dry-bed mass leak, non-standard Egg/Horseshoe, `c_api.cpp:196` GPU time reset, 3 PCIe syncs/step). |
| **Live C++20 Stress Test** (38 real CSO conduits) | **Mixed (Major Finding!)** | Exact lake-at-rest (`9.76e-14 m³/s`) & exact mass conservation (`2.8e-15`) across all 38 pipes, **BUT** coarse-grid steep box culverts (`35161`, `35261`, `N=24`) spiked **138x–400x BC** at `a = 1000 m/s` even with `NS = 4`! |

---

## 2. Live Automated QA/QC & C++20 Stress Test Results on `7MPF_CSO_08.inp`

Running our general-purpose parser (`python3 examples/05_general_sewer_inp_audit.py 7MPF_CSO_08.inp`) with **zero project-specific hardcoding** automatically discovered:

- **Inventory:** 37 Junctions, 6 Outfalls (4 gated `TIMESERIES`), 4 Tabular Storage Basins, 38 Conduits (36 Circular, 2 `RECT_CLOSED` box, total length `10,780.33 m`, 12 conduits with non-zero invert offsets), 3 Pumps, 7 Side Orifices, 4 Transverse Weirs, 16 RTC Rules, 19 Subcatchments, 17 DWF Nodes (`0.0598 m³/s`), 16 RDII Nodes, 67 TimeSeries.
- **9 Real Consulting QA/QC Issues Caught Automatically:**
  1. `Connection_2`: unusually high closed-conduit Manning `n = 0.100` (synthetic loss roughness).
  2. `7M_1`, `7M_2`, `7Mile`: **12× single-step storage area jumps** (and 56× cumulative in `PF_1`), requiring strictly volume-conservative $V \to H(V)$ integration.
  3. `PUMP29@35445-3565`: case-mismatched curve reference (`7Mile_Pumps` vs `7Mile_pumps`).
  4. **7 Shared Node/Link IDs** (`1360, 3518, 35215, 35263, 3530, 35391, 35441`) — proving flat `{id: obj}` schemas corrupt real SWMM models; composite `(entity_kind, id)` keys are mandatory.
  5. `PF_UH_01` & `PF_UH_08`: RDII unit hydrographs defined only for **Mar/Apr** while simulation runs in **June** → zero RDII inflow!
  6. `PUMP29@35445-3565`: **Zero-deadband pump control chatter** (`RULE PUMP29B DEPTH < 3.5 -> OFF` vs `RULE PUMP29C DEPTH > 3.5 -> ON`, both Priority 2).

### Live C++20 `libitm_core` Reach Stress Test (All 38 Conduits)

| Test Regime | Conduits | Max Lake-at-Rest `|Q|` | Max Rel. Mass Error | Mean Speed (CPU `fp64`) | Honest Anomaly Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Test A:** Lake-at-Rest (`10 s`, `a = 100 m/s`) | 38 / 38 | `9.764e-14 m³/s` | `~1e-15` | — | **PASS (machine precision on all 38 real slopes/shapes)** |
| **Test B:** Surcharge Bore (`60 s`, `a = 100 m/s`, `NS=4`) | 38 / 38 | — | `2.875e-15` | `10.1 MCUPS` | Max peak/BC = `5.83x` (stable across all 38 pipes) |
| **Test C:** Acoustic Bore (`10 s`, `a = 1000 m/s`, `NS=4`) | 38 / 38 | — | `2.784e-15` | `5.8 MCUPS` | **FAIL (12 pipes spiked >10x BC):** Steep coarse-grid box culverts `35161` (`S0=0.00727, N=24`) hit `1221.1 m` (`400.6x BC`) and `35261` (`S0=0.00668, N=24`) hit `697.9 m` (`138.2x BC`). |

> **Critical R&D Root-Cause Action:** Sprint 2 verified `NS = 4` only on fine grids (`N = 200`, `dx = 0.5 m`, mild slope `S0 = 0.001`). Real wide steep box culverts on coarse grids (`dx / H > 4`) overwhelm fixed `NS = 4`. R&D must investigate adaptive pressurization stabilization / flux-limited crown closure for coarse-grid wide box culverts!

---

## 3. Exact Explicit CFL Wall (Why Hybrid Dual-Mode Architecture Is Mandatory)

On `7MPF_CSO_08.inp` (`72 hr = 259,200 s`), the two 50-ft (`15.24 m`) basin connector pipes (`Connection`, `Connection_2`) sit submerged at the basin invert for virtually the entire storm (`c = a`):
- At `dx = 3.048 m` (5 cells), `CFL = 0.8`, `a = 1000 m/s`: `dt = 2.438 ms` → **106.3 million explicit steps** (~2.6 hr on 4-core CPU; ~1.0–1.5 hr on current PCIe-sync CUDA kernel vs. **< 3 s** in EPA-SWMM 5.2).
- At `dx = 1.524 m` (10 cells), `a = 1000 m/s`: `dt = 1.219 ms` → **212.6 million explicit steps**.

**Mandatory General-Sewer Architecture:**
1. **Conservative Flux-Register Local Time Stepping (LTS)** (eliminates 5×–15× wasted updates caused by short connector pipes).
2. **Dual-Mode Hybrid Physics:**
   - **Long-Duration Routing Mode (All-Mach IMEX-TPA / Semi-Implicit Network Solver):** Removes the acoustic $a$-CFL barrier with zero fake pipe compressibility (`dt ~ 0.3–2 s`), running 72-hr general sewer storms in seconds.
   - **Triggered GPU-ITM Acoustic Transient Window (`a = 1000–1400 m/s`):** Captures rapid pressurization bores, geysering, gate slams, pump trips, and vaporous column separation on selected trunks/force mains or event windows — the exact physics EPA-SWMM / PC-SWMM cannot solve.

---

## 4. Prioritized General-Sewer Roadmap (R&D + Production)

### Phase 1 — Immediate Production & Core Hardening (Zero Single-Project Hacks)
1. **Studio Pro General `.inp` Workbench:**
   - Drag-and-drop **EPA-SWMM `.inp` import** (`swmm_inp.py`) with upfront **Honest Compatibility Matrix** & **Automated QA/QC Audit Tab** (zero silent drops!).
   - Replace fake Chicago GIS (`studio_server.py:593`) with real `[COORDINATES]` / `[VERTICES]` / `[Polygons]` interactive pan/zoom **Network Map** + **Click-Two-Nodes Multi-Pipe Profile Builder** (showing ground rim, crowns, inverts, `InOffset`/`OutOffset` drops).
   - Global **`US (ft, cfs, psi)` ↔ `SI (m, m³/s, kPa)`** toggle; collapse Python IDE dock by default (`` Ctrl+` ``); lead KPIs with hydraulic metrics (not `MCUPS`); add real X-axis time ticks on Tab 3; add `?` educational tooltips on every parameter; remove hardcoded `"Solution Converged"` banner; stop re-running solver on export.
   - **1-Click Data Extraction Everywhere:** `Copy for Excel (TSV)`, `CSV`, `300-DPI Light/Print PNG`, `SVG`, `Copy as Standalone Python`, and real-coordinate `GeoJSON`.
2. **Immediate `core/` & `gpu/` Defect Fixes (from Independent Researcher Audit):**
   - Fix `gpu/cuda/fvm_kernels.cu` CPU/GPU parity (`MUSCL-RK2`, `NS` stabilizer, peak/min/cavity telemetry, zero per-step PCIe `cudaMemcpy` syncs) and fix `c_api.cpp:196` GPU time reset bug.
   - Fix coarse-grid steep `RECT_CLOSED` bore spikes (`35161` / `35261` finding).
   - Replace ad-hoc `Egg` & `Horseshoe` formulas with exact SWMM / DIN-4263 circular-arc geometry; add positivity-preserving dry-bed flux limiting and absolute NAVD88 invert datum support.

### Phase 2 — General Coupled Multi-Node Network Engine (C++20 / CUDA)
1. Implicitly coupled multi-pipe **Junction & Dropshaft Solver** (arbitrary `InOffset`/`OutOffset`, free-fall critical exit, pressurized bolted manhole, flooding/ponding, $K_{\text{entry}}/K_{\text{exit}}$ + flap gates).
2. Volume-conservative **Tabular/Functional Storage**, $C^0$-smooth **Orifices** (with hours→seconds `CloseTime`), **Weirs** (free/Villemonte submerged/surcharged + exact $\sqrt{0.3048}$ US→SI `Qcoeff`), **Pumps** (SWMM Types 1–4 + 4-quadrant Suter transient), and **General RTC `[CONTROLS]` AST evaluator** with chatter detection.
3. Decoupled **Hydrology & External Inflow Ingestion** (`Q_lat(t)` per node, DWF patterns, Horton/Green-Ampt/CN runoff, RTK RDII) + **LTS / IMEX-TPA** for multi-day storms.
4. Verification across **5 diverse general sewer networks** (US CFS CSO, SI CMS metric stormwater, force-main/pump network, looped multi-shape culverts, and 5,000+ pipe urban mesh) passing all Tier 1–4 gates before release.
