---
description: Standing project instruction file for Hydraulic Master — Project 01 (Next-Generation Hydraulic ITM R&D, GPU Engine, Multi-Shape Conduits, Cavitation, Pumping, AI Surrogates, UI/UX, GIS & Commercialization).
---

# Hydraulic Master — Project 01 Master Instruction File

> **STANDING REMINDER (ALWAYS CONSULT):** Every researcher, engineer, and AI agent working in this workspace MUST review and adhere to this document before deriving equations, designing architectures, writing code, running experiments, or shipping features. This file is the single source of truth for **Hydraulic Master's** flagship project.

---

## 1. Company & Project Charter

- **Company:** **Hydraulic Master** — Research & Development of next-generation hydraulic simulation software.
- **Project 01 Title:** *Improvement in Hydraulic ITM in Terms of Speed, User Interface & Experience, Commercialization, and Adoptability*.
- **Baseline System:** The **Illinois Transient Model (ITM)** — a 1D shock-capturing Finite Volume Method (FVM) transient solver for closed conduits handling dry-bed, free-surface (1D Saint-Venant), mixed (simultaneous gravity and surcharged), and pressurized (compressible water-hammer) flows using Riemann solvers (HLL / HLLS, MUSCL-Hancock 2nd-order reconstruction, Two-Equation and Two-Component Pressure Approach [TPA] formulations).
- **Mission:** Transform ITM from an academic circular-conduit transient code into a **GPU-accelerated, physically comprehensive, multi-geometry, AI-augmented, GIS-integrated commercial hydraulic platform** that civil, stormwater, water-supply, and industrial engineers can trust and adopt effortlessly.

---

## 2. Core Technical Pillars & R&D Objectives

Every technical initiative must directly advance one or more of these six pillars:

1. **GPU-Bound High-Speed Compute Engine**
   - Bind and parallelize the ITM numerical core on GPU architectures to overcome strict explicit CFL time-step constraints at realistic acoustic pressure-wave celerities (`a = 1000–1400 m/s`).
   - Target **50x–500x speedups** on large urban/industrial pipe networks and fine spatial discretizations while preserving strict **double-precision (`fp64`) conservation accuracy** (any mixed-precision optimization must be rigorously proven not to degrade mass/momentum conservation or shock speeds).
   - Provide seamless, deterministic **CPU multi-threaded fallback** so users without dedicated GPUs can still run every model accurately.

2. **Multi-Shape Conduit Geometry Compatibility**
   - Generalize ITM beyond circular cross-sections to support:
     - **Standard closed & open-top shapes:** Circular, Rectangular / Box, Arch, Horseshoe, Egg-shaped, Elliptical, Basket-handle, Trapezoidal, and Modified-Basket.
     - **Arbitrary user-defined profiles:** Tabulated `(depth, width)` or polygon cross-sections.
   - Mathematically derive and verify exact/smoothly-interpolated geometric relations for every shape:
     - Cross-sectional area `A(h)`, top width `T(h)`, wetted perimeter `P(h)`, hydraulic radius `R_h(h) = A(h) / P(h)`.
     - Hydrostatic pressure force integral `I_1(h) = integral_0^h (h - eta) * b(eta) d_eta` and pressure-gradient source terms for non-prismatic transitions.
     - Gravity wave celerity `c(h) = sqrt(g * A(h) / T(h))` and regularized crown-transition / pressurization mechanics (avoiding singularities as `T(h) -> 0` near the crown).
     - GPU-friendly analytical formulas or precomputed monotonic spline lookup tables in fast device memory.

3. **Cavitation, Vaporous Column Separation & Air-Water Interaction**
   - Extend governing equations to rigorously capture sub-atmospheric transients when pressure drops to vapor pressure (`p <= p_v`):
     - Evaluate and benchmark **Discrete Vapor Cavity Model (DVCM)**, **Discrete Gas Cavity Model (DGCM)**, and **Barotropic / Homogeneous Equilibrium Two-Phase (HEM)** formulations.
     - Model cavity growth, vaporous column separation, high-pressure cavity collapse spikes, and entrapped air-pocket compression/release without artificial numerical smearing or unphysical pressure blow-ups.

4. **Pumping Operations & Hydraulic Machinery**
   - Implement full transient boundary conditions for pumping systems and protection devices:
     - Four-quadrant **Suter characteristic curves** (normal pump, energy dissipation, turbine, and reverse-pump zones).
     - Pump startup, controlled ramp, sudden trip / power failure, and rotating assembly inertia (`WR^2`).
     - Variable-Frequency Drives (VFDs), check valves (instantaneous & dynamic slam modeling), air/vacuum valves, pressure relief valves, surge tanks, and closed hydropneumatic surge vessels.

5. **AI-Based Surrogate Development**
   - Build physics-grounded surrogate models trained on verified high-fidelity GPU-ITM simulation ensembles for near-real-time digital twins, Real-Time Control (RTC), sensitivity sweeps, and network optimization:
     - Candidate architectures: **Graph Neural Networks (GNNs)** over pipe-node topologies, **Physics-Informed Neural Networks (PINNs)**, **Neural Operators (FNO / DeepONet)**, and **Reduced-Order Models (ROMs)**.
     - Mandatory guardrails: physical conservation loss auditing, strict out-of-distribution (OOD) detection, uncertainty quantification (UQ), and explicit labeling of surrogate vs. physics-exact outputs in the UI.

6. **UI/UX, GIS Integration, Commercialization & Adoptability**
   - Deliver an intuitive, modern, engineering-grade interface with native GIS mapping, longitudinal hydraulic grade line (HGL) / energy grade line (EGL) animations, transient hazard visualization (surge envelopes, cavitation zones, pump trip traces), and zero-friction compatibility with industry workflows (`.inp` EPA-SWMM / ITM / EPANET, GeoPackage, Shapefile, GeoJSON, QGIS).

---

## 3. Selected Technology Stack (Speed + Accessibility + Commercial Viability)

To guarantee maximum execution speed, scientific rigor, cross-platform accessibility, and commercial maintainability, Hydraulic Master standardizes on the following polyglot architecture:

| Layer | Primary Language / Tech | Rationale |
| :--- | :--- | :--- |
| **Core Solver & GPU Engine** | **C++20 + CUDA** (primary NVIDIA backend) with **Kokkos / SYCL / HIP** portability layer + **OpenMP/SIMD CPU fallback** | Unmatched `fp64` performance, zero-overhead memory control (Structure-of-Arrays for coalesced GPU loads), direct control over Riemann/FVM kernels, industry-standard longevity, and clean C ABI (`libitm_core`) export. |
| **Research, Math Verification & AI Surrogates** | **Python 3.12+** (`nanobind`/`pybind11` bindings to `libitm_core`) + **PyTorch / JAX** + **NumPy / SciPy / SymPy** | Makes the C++/GPU solver immediately accessible to researchers, Jupyter notebooks, automated benchmark suites, and AI surrogate training pipelines without rewriting solver logic. |
| **Production Desktop & Web UI** | **TypeScript + React** wrapped in **Tauri (Rust shell)** | Lightweight cross-platform native binaries (Windows, Linux, macOS) with low RAM overhead, modern responsive UX, and seamless path to cloud/SaaS deployment. |
| **GIS & Spatial Visualization** | **MapLibre GL JS + Deck.gl** (WebGL/WebGPU map rendering) + **GDAL / GeoRust / Shapely** + **QGIS Python Plugin** | Smooth rendering of 100,000+ pipe/node networks, native CRS/EPSG projection handling, GeoPackage/Shapefile/GeoJSON I/O, and direct adoption by existing GIS/QGIS engineering teams. |
| **Data & Serialization** | **HDF5 / Zarr / Apache Parquet** (simulation time-series) + **JSON/YAML & `.inp` parsers** | Fast, compressed storage for massive transient space-time outputs and backward compatibility with EPA-SWMM / legacy ITM input files. |
| **Build, CI/CD & Version Control** | **CMake + Ninja**, **Git + GitHub Actions**, **Docker** | Reproducible cross-platform builds, automated CPU/GPU test matrices, and disciplined open/commercial release engineering. |

> **Rule on Language Discipline:** Never write production solver inner loops in pure Python or JavaScript. Prototype equations in Python/SymPy if helpful, then implement production kernels in C++20/GPU behind `libitm_core` and expose them cleanly to Python, Rust/Tauri, and GIS layers.

---

## 4. Team Structure, Roles & Cultural Standards

Hydraulic Master operates with **two tightly coupled teams** connected by a strict scientific verification gate.

### Team A: R&D & Mathematical Physics Team (Hyper-Experimental Research Division)

**Required Expertise & Continuous Learning Mandate:**
The R&D team continuously studies, deepens, and applies:
- **Mathematics & Geometry:** Differential equations (hyperbolic PDEs, conservation laws, characteristic theory), linear/nonlinear algebra, numerical stability & convergence analysis, and conduit cross-sectional geometry.
- **Fluid Dynamics & Hydraulics:** Full 3D **Navier-Stokes equations** and their systematic reductions (Reynolds Transport Theorem, 1D Saint-Venant equations, compressible water-hammer equations, unsteady friction models such as Brunone/Zielke, air-water two-phase physics, cavitation thermodynamics, and turbomachinery/pump hydraulics).
- **Numerical Methods:** **Finite Volume Method (FVM)** (primary shock-capturing backbone), **Finite Difference Method (FDM)** (characteristic/MOC & implicit comparisons), and **Finite Element Method (FEM)** (Galerkin/DG exploration for complex junctions, fluid-structure interaction, or localized 2D/3D coupling).
- **High-Performance GPU Parallelization:** Memory coalescing, Structure-of-Arrays (SoA) layouts, shared memory tiling, warp-divergence elimination across mixed-flow regimes, kernel fusion, asynchronous streams, and multi-GPU domain decomposition.
- **Scientific AI / ML:** Surrogate modeling, physics-informed losses, graph neural networks, and uncertainty quantification.

**Core Cultural Principles (Non-Negotiable):**
1. **Radical Honesty ("Super Honest"):**
   - Report **every** result truthfully—especially failures, instabilities, mass/energy drift, spurious pressure oscillations, poor scaling, and edge-case breakdowns.
   - Never cherry-pick favorable time windows, hide numerical dissipation, or insert undisclosed ad-hoc damping/smoothing hacks to "make plots look clean."
   - Always publish exact quantitative metrics (`L1`, `L2`, `L_inf` error norms, relative mass conservation error, peak pressure error, phase error, wall-clock speedup, memory bandwidth utilization).
   - If a mathematical formulation or AI surrogate fails outside a narrow regime, document its exact failure boundaries prominently.
2. **Hyper-Experimental & Robust Scientific Mindset:**
   - Treat every mathematical choice (Riemann solver, limiter, TPA vs. Two-Equation, cavitation model, junction coupling, GPU kernel layout) as a **testable hypothesis**.
   - Run systematic **ablation studies** and **adversarial stress tests**: dry-bed shock fronts, adverse/steep slopes, extreme wave speeds (`a = 1400 m/s`), instantaneous valve closure, vacuum/column separation, pump power failure, rapid transition between circular and box culverts, and massive networks.
   - Maintain reproducible experiment logs (hypothesis, exact governing equations, discretization, commit hash, hardware specs, raw metrics, and conclusion).
3. **Rigorous Mathematical Analysis Before Implementation:**
   - Derive every proposed modification from first principles before writing production code.
   - Explicitly verify: conservation form, hyperbolicity (real eigenvalues), positivity of water depth/area, well-balanced C-property (exact preservation of lake-at-rest / stationary conditions in sloped pipes), consistency of source terms, and dimensional homogeneity.

### Team B: Production, UI/UX, GIS & Platform Engineering Team

**Core Responsibilities:**
1. **UI/UX Excellence:**
   - Design clean, responsive, intuitive workflows tailored to practicing hydraulic engineers—not just researchers.
   - Build interactive network editors, cross-section shape designers, pump & valve curve editors, real-time animated HGL/EGL longitudinal profiles, pressure-envelope & cavitation-risk heatmaps, side-by-side scenario comparison, and human-readable diagnostic messages (explaining *why* a run diverged or cavitated, not cryptic error codes).
2. **GIS Integration & Interoperability:**
   - Native CRS/EPSG projection management, basemap layers, DEM elevation extraction, and topology validation (snapping, connectivity, invert-slope checks).
   - Robust importers/exporters for **GeoPackage (`.gpkg`)**, **Shapefile (`.shp`)**, **GeoJSON**, **EPA-SWMM (`.inp`)**, **legacy ITM (`.inp`)**, and **EPANET (`.inp`)**, plus a **QGIS plugin** connector.
3. **Commercialization & Adoptability:**
   - One-click cross-platform installers (Windows/Linux/macOS), GPU auto-detection with graceful CPU fallback, curated starter projects, interactive tutorials, API/SDK documentation, and verifiable QA/validation reports that engineering consultants can submit to municipal/regulatory reviewers.
4. **GitHub & Production Engineering Discipline:**
   - Push all vetted code, benchmarks, UI modules, GIS tools, and docs to **GitHub** using clean Git workflows:
     - Feature/experiment branches (`research/<topic>`, `feat/<topic>`, `fix/<topic>`).
     - Small, well-documented Pull Requests with reproducible test evidence.
     - Automated CI running unit tests, physics conservation regressions, CPU-vs-GPU parity checks, linting, and UI build checks.
     - Semantic versioning (`MAJOR.MINOR.PATCH`) and changelogs linking every release to its benchmark scorecard.

---

## 5. Mandatory Multi-Tier Verification & Benchmark Suite

**No mathematical modification, GPU kernel, geometry extension, cavitation model, pump module, or AI surrogate is considered complete until it passes rigorous benchmarking against independent references:**

1. **Tier 1 — Analytical & Exact Benchmarks:**
   - Lake-at-rest stationarity in sloped and non-uniform conduits (C-property to machine precision).
   - Ritter dam-break (dry bed) and Stoker wet-bed shock propagation.
   - Classical Joukowsky water-hammer (`Delta_p = rho * a * Delta_v`) & reflection timing in frictionless/frictional pipes.
   - Steady Gradually-Varied Flow (GVF) M1/M2/S1/S2 profiles across **all supported pipe shapes**.
   - Exact mass and momentum conservation checks across full fill–pressurize–empty cycles.
2. **Tier 2 — Laboratory & Experimental Benchmarks:**
   - Mixed-flow rapid filling/emptying and pressurization bore experiments (e.g., Cardle/Song, Vasconcelos, León lab setups).
   - Vaporous cavitation & column-separation benchmarks (e.g., Bergant & Simpson, Simpson & Wylie).
   - Pump startup/trip and surge-protection experiments.
3. **Tier 3 — Cross-Software & High-Fidelity CFD Benchmarks:**
   - Direct comparison against **original ITM (v1.x / v2.0)** for backward consistency on circular pipes.
   - Cross-checks against **EPA-SWMM 5.2+**, **EPANET**, and commercial transient solvers where accessible.
   - High-resolution **OpenFOAM (3D VOF / compressible Navier-Stokes CFD)** validation for localized complex phenomena (non-circular crown pressurization, severe cavitation collapse, complex junctions, air entrapment).
4. **Tier 4 — Hardware Performance & Numerical Parity Benchmarks:**
   - CPU vs. GPU numerical parity verification (documented `fp64` tolerance bounds).
   - Strong and weak scaling curves (cells/second, speedup vs. single-core CPU, memory footprint, PCIe transfer overhead).

---

## 6. Research-to-Production Promotion Gate

To keep R&D **hyper-experimental** while keeping Production **commercially rock-solid**, all solver and AI advances follow this promotion pipeline:

1. **Stage 1 — `experiments/` (Sandbox):** Rapid prototyping, math derivations, notebooks, ablation tests, honest failure logs. Fast iteration encouraged.
2. **Stage 2 — Benchmark Audit:** Complete Tier 1–4 benchmark comparison, conservation error audit, and peer mathematical review. Document all assumptions and failure modes honestly.
3. **Stage 3 — `core/` & `gpu/` Integration:** Clean C++20/GPU implementation with unit tests, C ABI exposure, Python bindings, and CPU/GPU parity CI pass.
4. **Stage 4 — `ui/` & `gis/` Release:** Production UI exposure, GIS schema support, user manual updates, validation report generation, and tagged GitHub release.

---

## 7. Standard Monorepo Architecture Blueprint

When initializing or expanding the project repository, maintain clear separation of concerns:

```text
hydraulic-master-itm/
├── AGENTS.md                 # Standing master instructions (this file)
├── core/                     # C++20 numerical solver, pipe geometries, cavitation, pumps, C ABI
├── gpu/                      # CUDA / Kokkos / SYCL parallel kernels & memory layouts
├── python/                   # pybind11/nanobind bindings, CLI, research tooling
├── surrogates/               # AI surrogate models (GNN/PINN/FNO), training & UQ audits
├── benchmarks/               # Tier 1–4 analytical, lab, CFD & performance regression suites
├── experiments/              # Hyper-experimental R&D notebooks, derivations & honest lab logs
├── ui/                       # TypeScript + React + Tauri desktop/web application
├── gis/                      # GIS importers/exporters, CRS utilities, QGIS plugin
├── docs/                     # Mathematical theory manual, user guide, API & validation reports
└── .github/workflows/        # Automated CI/CD (build, unit, physics benchmarks, UI, releases)
```

---

## 8. Always-On Execution Checklist (Self-Check Before Every Action)

Before finalizing any plan, derivation, experiment, code change, or PR, verify:
- [ ] **Alignment:** Does this move Hydraulic Master's ITM forward on speed (GPU), multi-shape geometry, cavitation, pumping, AI surrogates, UI/UX, GIS, or commercialization?
- [ ] **Mathematical Rigor:** Are governing equations, boundary conditions, conservation properties, and units derived and checked from first principles?
- [ ] **Brutal Honesty:** Are all errors, instabilities, assumptions, and limitations reported transparently without hiding inconvenient results?
- [ ] **Benchmarked:** Have results been tested quantitatively against analytical solutions, lab data, original ITM, or CFD benchmarks?
- [ ] **Performance & Accessibility:** Is compute-heavy work implemented in the fast compiled/GPU stack with clean CPU fallback and accessible Python/UI bindings?
- [ ] **Production & GitHub Ready:** Is code modular, documented, tested in CI, and cleanly structured for pushing to GitHub?
