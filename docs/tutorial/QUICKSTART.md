# Hydraulic Master — Quickstart & Video Walkthrough Guide

> **Watch the Walkthrough Video:** [`hydraulic_master_tutorial.mp4`](./hydraulic_master_tutorial.mp4) (720p H.264 — plays directly in VLC, QuickTime, Windows Media Player, Chrome, or GitHub download).

---

## 1. Prerequisites (Minimal & Cross-Platform)

- **C++20 compiler** (`g++` on Linux, `clang++` on macOS, or MSVC / MinGW on Windows)
- **CMake 3.20+** (and optionally Ninja)
- **Python 3.10+** (zero extra `pip` packages required — uses only Python standard library!)
- *(Optional)* **NVIDIA CUDA Toolkit (`nvcc`)** if you have an NVIDIA GPU

---

## 2. One-Command Launch (Auto-Builds & Opens Studio Pro)

The fastest way to get started on **Windows, macOS, or Linux**:

```bash
git clone https://github.com/zsyed009/hydraulic-master-itm.git
cd hydraulic-master-itm

# Auto-builds the C++20 engine if missing, starts Studio Pro, and opens your browser:
python3 launch_studio.py
```

*(On Windows PowerShell, use `python launch_studio.py`. To build with NVIDIA CUDA GPU support, add `--rebuild --cuda`.)*

### Manual CMake Build & Unit Tests (Optional)
```bash
# Linux / macOS
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Windows (PowerShell with Visual Studio / CMake)
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## 3. Using **Hydraulic Master Studio Pro** (Commercial Workbench + Built-In Python IDE)

Once `launch_studio.py` opens **`http://127.0.0.1:8080`**, you have a full engineering workstation inspired by Bentley OpenFlows HAMMER, InfoWorks ICM, and QGIS:

### Commercial Workbench Features:
1. **Top Ribbon Toolbar:**
   - **Project & Scenarios:** Switch between 6 verified presets or Save/Open `.hmproj` project files.
   - **Simulation & A/B Compare:** Hit **Run Transient (`F5`)**, then click **Pin Baseline** to lock your current run and overlay a second run directly on the Profile & Time-History charts!
   - **View Options:** Toggle Min/Max Surge Envelopes, Cavitation Glow, or switch between **Dark / Light Engineering Themes**.
   - **GIS & Export:** Download **QGIS GeoJSON** (WGS84 surge/cavitation corridor) or **Probe CSV** traces in one click.
2. **Model Explorer & Property Grid (Left Panel):**
   - Inspect and edit Conduit Shape (`CIRCULAR`, `RECTANGULAR`, `TRAPEZOIDAL`, `EGG`, `HORSESHOE`), dimensions, wave speed $a$, spatial order (`1st` vs `2nd MUSCL-RK2`), `NS` pressurization stabilizer, Barotropic HEM cavitation parameters, and boundary conditions.
3. **4 Engineering Viewport Tabs:**
   - **Longitudinal Profile:** Animated HGL + pressure envelope + vapor pockets + live hover crosshair tooltip + live cross-section mini-preview.
   - **Cross-Section Studio:** High-res conduit fill view + exact normalized geometric curves $A(h), T(h), c(h)$.
   - **Pressure & Cavitation History:** Downstream probe trace with **A/B Baseline Overlay** and vapor void-fraction chart.
   - **GIS Spatial Hazard Map:** Plan-view reach corridor color-coded by peak surge & cavitation risk plus per-reach attribute table.

### Built-In Python IDE & Interactive Console (Bottom Dock):
Click **Python IDE** in the top ribbon (or expand the bottom dock) to run Python **directly inside the software** against the live C++20/CUDA engine:
- **5 Built-In Templates** ready to run with **`Ctrl+Enter`**:
  1. *Inspect Active Model & Run*
  2. *Parametric Wave-Speed Sweep* (`a = 600..1400 m/s`)
  3. *A/B Overlay: Bore Stabilizer (`NS=0` vs `NS=4`)* — automatically pins `NS=0` as baseline and runs `NS=4` live on the charts!
  4. *Multi-Shape Performance Benchmark* (`Circular`, `Box`, `Egg`, `Horseshoe`)
  5. *Custom Arch Polygon & QGIS GeoJSON Export*
- **Pre-loaded Live Variables & Helpers:**
  - `itm` (`itm_master` engine), `PipeSolver`, `ShapeType`, `BoundaryType`, `CavitationModel`, `eval_geometry`
  - `model` (synced with the GUI Property Grid), `last_result`, `PRESETS`
  - `run_model(cfg)` — runs C++20/CUDA solver and refreshes all GUI charts!
  - `compare_scenario("Label", cfg)` — pins a scenario onto the GUI A/B comparison overlay!
  - `export_geojson("my_corridor.geojson")` — writes a QGIS-ready GeoJSON file into `gis/exports/`.
- **Interactive `>>>` REPL Line:** Type any quick Python expression at the bottom of the dock (e.g., `eval_geometry(ShapeType.EGG, 1.5, 0, 0, True, 0.9)` or `last_result["stats"]["peak_head_ever"]`) and press `Enter`.

---

## 4. Run the Standalone Python Examples

```bash
# 1. Compare Circular, Box, and Egg pressurization bores (NS=0 vs NS=4)
python3 examples/01_multi_shape_pressurization_bore.py

# 2. Run Bergant & Simpson (1999) cavitation benchmark & export CSV trace
python3 examples/02_cavitation_bergant_simpson.py

# 3. Compare 1st-order HLLS vs 2nd-order MUSCL-RK2 on exact Ritter dam-break
python3 examples/03_ritter_dambreak_order1_vs_order2.py

# 4. Define a custom arch-culvert polygon & export a QGIS GeoJSON hazard map
python3 examples/04_custom_pipe_shape_and_geojson_export.py
```

---

## 5. Run the Full Scientific Benchmark Suites

```bash
PYTHONPATH=python python3 benchmarks/tier1_analytical/run_tier1_suite.py
PYTHONPATH=python python3 benchmarks/tier2_cavitation/run_cavitation_suite.py
```

All raw metrics and honest experiment audit reports live in:
- [`experiments/exp001_baseline_verification/report.md`](../../experiments/exp001_baseline_verification/report.md)
- [`experiments/exp002_speed_and_accuracy/report.md`](../../experiments/exp002_speed_and_accuracy/report.md)
- [`experiments/exp003_cavitation_column_separation/report.md`](../../experiments/exp003_cavitation_column_separation/report.md)
