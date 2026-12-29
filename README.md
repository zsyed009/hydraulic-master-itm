# Hydraulic Master — Next-Generation Hydraulic ITM

**Company:** Hydraulic Master (Hydraulic Software R&D)  
**Project 01:** *Improvement in Hydraulic ITM in Terms of Speed, User Interface & Experience, Commercialization, and Adoptability*

> See [`AGENTS.md`](./AGENTS.md) for the standing project charter, technical pillars, cultural rules (radical honesty & hyper-experimental R&D), technology stack, and 4-tier verification protocol.

---

## Architecture Overview

| Directory | Purpose |
| :--- | :--- |
| `core/` | C++20 shock-capturing FVM solver (HLLS + TPA), multi-shape conduit geometry, cavitation & pump modules (roadmap), and C ABI (`libitm_core`). |
| `gpu/` | GPU-coalesced Structure-of-Arrays (SoA) CUDA kernels (`fvm_kernels.cu`) + deterministic OpenMP/SIMD CPU fallback backend. |
| `python/` | `itm_master` Python 3.12+ bindings to `libitm_core` for research, benchmarking, scripting, and AI surrogate training. |
| `surrogates/` | Physics-informed AI surrogate models (GNN / PINN / FNO) with conservation & UQ auditing. |
| `benchmarks/` | Mandatory Tier 1–4 verification suite (analytical, laboratory, cross-software/CFD, hardware parity). |
| `experiments/` | Reproducible R&D experiment logs, derivations, ablation studies, and honest failure reports. |
| `ui/` | Production TypeScript + React + Tauri desktop/web application. |
| `gis/` | CRS/EPSG handling, GeoPackage/Shapefile/GeoJSON/SWMM `.inp` I/O, and QGIS plugin. |
| `docs/` | First-principles mathematical derivations, user manual, and benchmark validation reports. |

## Quick Start (Build & Verify)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
PYTHONPATH=python python3 benchmarks/tier1_analytical/run_tier1_suite.py
```

To enable NVIDIA CUDA GPU kernels on CUDA-equipped hosts:

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DITM_ENABLE_CUDA=ON
cmake --build build-cuda
```
