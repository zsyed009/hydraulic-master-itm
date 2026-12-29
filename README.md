# Hydraulic Master — Next-Generation Hydraulic ITM

**Company:** Hydraulic Master (Hydraulic Software R&D)  
**Project 01:** *Improvement in Hydraulic ITM in Terms of Speed, User Interface & Experience, Commercialization, and Adoptability*

> **Start Here:** Follow the step-by-step guide in [`docs/tutorial/QUICKSTART.md`](./docs/tutorial/QUICKSTART.md) or watch the walkthrough video [`docs/tutorial/hydraulic_master_tutorial.mp4`](./docs/tutorial/hydraulic_master_tutorial.mp4).  
> Standing R&D charter & engineering rules: [`AGENTS.md`](./AGENTS.md).

---

## Implemented Capabilities (Sprints 1–3A)

- **High-Speed C++20 + CUDA SoA Engine (`libitm_core`):** Warp-free 1-step Halley Circular LUT (`2.22e-16` accuracy, up to **50x faster** on circular pipes, **34–106 MCUPS** on 4-core CPU) with coalesced CUDA GPU kernels (`-DITM_ENABLE_CUDA=ON`) and deterministic OpenMP CPU fallback.
- **Multi-Shape Conduit Geometry:** Circular, Rectangular/Box, Trapezoidal, Egg-Shaped, Horseshoe, and arbitrary user-defined Tabulated polygons — all satisfying exact $dI_1/dh = A(h)$ and sloped lake-at-rest stationarity to machine precision.
- **Non-Oscillatory Mixed-Flow Bores & 2nd-Order MUSCL-RK2:** Boundary-aware CFL + Malekpour-Karney / Khani (2020) pressurization stabilizer (`NS=4`) cutting filling-bore spikes by **16x–49x** with `~1e-15` mass conservation, plus optional 2nd-order well-balanced MUSCL + SSP-RK2 (`2.4x` lower Ritter dam-break error).
- **Sealed Pipeline Cavitation & Column Separation:** Barotropic HEM cavitation (`hv = -10 m`) verified against the **Bergant & Simpson (1999)** copper-pipe lab rig across low/moderate/high intensities, capturing negative vacuum siphons, vapor pocket growth, and super-Joukowsky cavity-collapse spikes across all conduit shapes.
- **Hydraulic Master Studio GUI & GIS Export:** Zero-dependency browser interface (`ui/studio_server.py`) with animated HGL/vapor-cavity profiles, live multi-shape cross-section fill, downstream pressure probe traces, and QGIS-ready GeoJSON export.

---

## Repository Layout

| Directory | Purpose |
| :--- | :--- |
| `core/` | C++20 FVM solver (HLLS-TPA + MUSCL-RK2 + HEM Cavitation), multi-shape geometry, Halley LUT, C ABI (`libitm_core`), unit tests. |
| `gpu/` | Coalesced CUDA SoA kernels (`fvm_kernels.cu`) + CPU fallback interface. |
| `python/` | Zero-dependency `itm_master` Python bindings to `libitm_core`. |
| `ui/` | **Hydraulic Master Studio** interactive GUI (`studio_server.py` + `index.html`) + GIS GeoJSON export. |
| `examples/` | 4 turnkey Python examples (multi-shape bores, Bergant-Simpson cavitation, Ritter 1st vs 2nd order, custom polygon + GIS). |
| `benchmarks/` | Automated Tier-1 analytical & Tier-2 Bergant-Simpson cavitation verification suites. |
| `experiments/` | Honest, reproducible R&D reports & raw JSON metrics (`exp001`–`exp003`). |
| `docs/` | First-principles mathematical specifications (`docs/theory/`) + Quickstart & MP4 video tutorial (`docs/tutorial/`). |

---

## Quick Start (Build, Verify & Launch GUI)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Launch the interactive Hydraulic Master Studio GUI at http://127.0.0.1:8080
python3 ui/studio_server.py --port 8080
```
