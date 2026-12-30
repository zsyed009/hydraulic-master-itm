# Hydraulic Master — Adversarial Review Board & Quantitative Satisfaction Rubric

> Standing Governance Document aligned with [`AGENTS.md`](../../AGENTS.md).  
> Every major release of **Hydraulic Master ITM** must pass an iterative feedback loop between our **R&D Team**, **Production Team**, **UI/UX Consultant**, and three ruthless independent reviewers until every active phase's quantitative exit gates are satisfied.

---

## 1. Feedback Loop Protocol

```text
  ┌──────────────────────────┐
  │ 1. R&D + Production Build│◄───────────────────────────────────────────┐
  └────────────┬─────────────┘                                            │
               ▼                                                          │
  ┌──────────────────────────┐                                            │
  │ 2. Automated Verification│ (CTest, Tier 1–4, Multi-.inp Corpus, UI)   │
  └────────────┬─────────────┘                                            │
               ▼                                                          │
  ┌──────────────────────────┐                                            │
  │ 3. Adversarial Audit     │  student-reviewer · veteran-modeler ·      │
  │    (Independent Scoring) │  independent-researcher                    │
  └────────────┬─────────────┘                                            │
               ▼                                                          │
         ALL GATES PASS? ── No ──► ┌─────────────────────────────────┐    │
               │                   │ 4. UI/UX Consultant Synthesizes │────┘
              Yes                  │    Blocker Fix Plan (Next Iter) │
               ▼                   └─────────────────────────────────┘
  ┌──────────────────────────┐
  │ 5. Tag & Push Release    │ (Publish Honest Scorecard in experiments/)
  └──────────────────────────┘
```

**Global Satisfaction Rule (Mandatory for EVERY Reviewer):**
A reviewer marks **`SATISFIED (PASS)`** **ONLY** when all three conditions hold simultaneously:
1. **Weighted Total Score ≥ 8.5 / 10.0**
2. **Every Individual Dimension ≥ 7.5 / 10.0**
3. **Active Hard Blockers = 0**

---

## 2. Reviewer Quantitative Metrics & Hard Blockers

### A. `student-reviewer` — Graduate Student Learning ITM

| Dimension | Weight | 9–10/10 Benchmark |
| :--- | :---: | :--- |
| **S1. Workflow & Model Flow Clarity** | 25% | Explicit numbered modeling flow (`Import/Build → QA/QC & Units → Map/Trace → Run → Inspect → Export`); unambiguous dynamic input labels; zero silent clamping of duration/grid. |
| **S2. Conceptual & Educational Clarity** | 20% | Plain-English `?` tooltips on every parameter (meaning, units, sign convention, typical range); hydraulic-first KPIs; honest `PASS/WARN/FAIL` mass audit; guided learning labs. |
| **S3. Intuitive & Engaging Visualizations** | 25% | Labeled X/Y axes with units on *every* chart; real network map + multi-pipe profile (invert, crown, rim, drops, HGL, envelopes); clear flow-regime styling; playback speed + event jump buttons. |
| **S4. Effortless 1–2 Click Data Copy & Export** | 20% | 1-click `Copy for Excel (TSV)` on tables & charts, metadata-rich `CSV`, `300-DPI Print/Light PNG`, `Copy as Python Script`, and real-coordinate `GeoJSON`. |
| **S5. General Sewer Accessibility** | 10% | Drag-and-drop any `.inp` file (US or SI units), works cleanly without manual pre-conversion or developer setup. |

**Hard Blockers (Automatic Fail if Any Present):**
- Missing X-axis ticks/labels on any time-history or geometry curve chart
- Hardcoded `"Solution Converged"` banner ignoring actual mass error
- Fabricated GIS coordinates (e.g., synthetic Chicago curve)
- Broken `Custom Polygon (TABULATED)` input UI
- Zero tooltips on Property Grid physics inputs

---

### B. `veteran-modeler` — 22-Year Principal Modeler (`PC-SWMM`, `EPA-SWMM`, `InfoWorks ICM`, `ITM`)

*Note: Scored transparently across **Phase 1 (General Sewer Workbench + QA/QC + Honest Reach ITM Bridge)** and tracked separately for **Phase 2 (Full Coupled Multi-Node Network Routing Engine)**.*

| Dimension (Phase 1 Workbench Gate) | Weight | 9–10/10 Benchmark |
| :--- | :---: | :--- |
| **V1. General `.inp` Interoperability & Units** | 25% | Parses any EPA-SWMM 5 `.inp` (`CFS/GPM/MGD` & `CMS/LPS/MLD`, `DEPTH` & `ELEVATION` offsets), composite `(kind, id)` namespaces, exact `RECT_CLOSED` H/W mapping, instant non-destructive `US ↔ SI` toggle, upfront honest Compatibility Matrix. |
| **V2. Interactive Plan Map & Click-Two-Nodes Profile** | 25% | Pan/zoom real `[COORDINATES]`/`[VERTICES]`/`[Polygons]` map, typed `Ctrl+K` quick jump (`c:35161`, `n:35391`), upstream/downstream trace, click-two-nodes multi-pipe profile showing ground rim, pipe crowns/inverts, and exact `InOffset`/`OutOffset` drops. |
| **V3. Consulting QA/QC & Sortable Data Grids** | 20% | Automated QA/QC flags (adverse/flat slopes, offsets, shared Node/Link IDs, stepped storage jumps, pump zero-deadband chatter, RDII month mismatches, extreme Manning `n`) + sortable/filterable tables (`Nodes`, `Conduits`, `Storage`, `Structures`, `QA/QC`) with click-to-zoom. |
| **V4. Bulk Data Extraction & Reporting** | 20% | 1-click `Copy Table for Excel (TSV)` respecting sort/filter, batch CSV export, 300-DPI Print/Light PNG, real-coordinate cached GeoJSON (never re-runs solver on export). |
| **V5. Honest ITM Reach Transient Bridge** | 10% | Click any conduit in any imported `.inp` → 1-click `"Simulate Reach in ITM"` in exact SI units with transparent CFL step-budget & scope notice (zero silent dropping of structures). |

**Hard Blockers (Automatic Fail if Any Present):**
- Fabricated Chicago GIS or blank fake map
- Flat `{id: obj}` collisions corrupting shared Node/Link IDs
- Swapped SWMM `RECT_CLOSED` (`Geom1=Height, Geom2=Width`)
- Silently dropping pumps/orifices/weirs/RTC without an upfront Compatibility Audit
- Re-running the solver just to export GeoJSON/CSV

---

### C. `independent-researcher` — Ruthless Mathematical & Hydraulic Physics Auditor (`AGENTS.md`)

| Dimension (Phase 1 Core/GPU/Audit Gate) | Weight | 9–10/10 Benchmark |
| :--- | :---: | :--- |
| **R1. Mathematical & Numerical Robustness** | 25% | Real-sewer coarse-grid wide/steep `RECT_CLOSED` bore spikes (`35161`/`35261` at $a=1000\text{ m/s}$) reduced cleanly (`< 5x BC`) while preserving exact Lake-at-Rest (`<= 1e-12`), mass conservation (`<= 1e-12`), and zero regression in Tier-1 & Tier-2 Bergant-Simpson cavitation. |
| **R2. CPU / CUDA GPU Feature Parity & Clean ABI** | 20% | `gpu/cuda/fvm_kernels.cu` implements `NS` stabilizer, `MUSCL-RK2`, and full peak/min/cavity telemetry; fixes `c_api.cpp` GPU time-reset bug; eliminates per-step host `cudaMemcpy` stalls on boundary flux accumulators. |
| **R3. Exact Multi-Shape Geometry & Unit Invariance** | 20% | `dI1/dh = A(h)` to machine precision; verified US (`CFS/ft`) ↔ SI (`CMS/m`) invariance (including weir $\sqrt{0.3048}$ and orifice `CloseTime` hr→s); documented Egg/Horseshoe spec fidelity. |
| **R4. Radical Honesty & Diagnostic Integrity** | 20% | Real conservation `PASS/WARN/FAIL` thresholds, explicit CFL & artificial-compressibility drift ($\max g h_p / a^2$) disclosure, zero silent clamping, zero undisclosed hacks. |
| **R5. General Multi-Network Corpus Testing** | 15% | Verified across diverse `.inp` test cases (US CFS CSO + SI CMS metric + `LINK_OFFSETS ELEVATION` + adverse slopes + multi-shape), zero single-project hardcoding. |

**Hard Blockers (Automatic Fail if Any Present):**
- Any failure in CTest, Tier-1 analytical, or Tier-2 Bergant-Simpson cavitation regression suites
- Spurious `> 10x BC` bore explosion on coarse-grid real CSO conduits at $a = 1000\text{ m/s}$ with stabilizer enabled
- `c_api.cpp` resetting `state_.time = 0` after CUDA run or silent feature drop in CUDA kernels
- Silent clamping of `t_end` or `num_cells` without user notice

---

### D. `ui-ux-consultant` — Cross-Team Facilitator & Design Gatekeeper
- Synthesizes conflicting feedback between `student-reviewer` and `veteran-modeler` using **Progressive Disclosure** (clean default view for students; keyboard-driven dense engineering tools for veterans).
- Verifies visual polish in the live browser before submitting each build to the 3 reviewers.
