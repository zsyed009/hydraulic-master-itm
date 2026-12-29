# Hydraulic Master — Quickstart & Video Walkthrough Guide

> **Watch the Walkthrough Video:** [`hydraulic_master_tutorial.mp4`](./hydraulic_master_tutorial.mp4) (720p H.264 — plays directly in VLC, QuickTime, Windows Media Player, Chrome, or GitHub download).

---

## 1. Prerequisites (Minimal & Cross-Platform)

- **C++20 compiler** (`g++` on Linux, `clang++` on macOS, or MSVC / MinGW on Windows)
- **CMake 3.20+** (and optionally Ninja)
- **Python 3.10+** (zero extra `pip` packages required — uses only Python standard library!)
- *(Optional)* **NVIDIA CUDA Toolkit (`nvcc`)** if you have an NVIDIA GPU

---

## 2. Clone & Build in 30 Seconds

### Linux / macOS
```bash
git clone https://github.com/zsyed009/hydraulic-master-itm.git
cd hydraulic-master-itm

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Windows (PowerShell with Visual Studio / CMake)
```powershell
git clone https://github.com/zsyed009/hydraulic-master-itm.git
cd hydraulic-master-itm

cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

*(On Windows with MSVC, the shared library builds to `build/Release/itm_core.dll` — set `$env:ITM_CORE_LIB="build\Release\itm_core.dll"` before launching Python if not in `build/`.)*

### With NVIDIA CUDA GPU Enabled
```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DITM_ENABLE_CUDA=ON
cmake --build build-cuda -j
```

---

## 3. Launch the Interactive GUI (**Hydraulic Master Studio**)

```bash
python3 ui/studio_server.py --port 8080
```

Then open your browser to **`http://127.0.0.1:8080`**.

### What You Can Try Inside the GUI:
1. **Pick a Preset (top-left dropdown):**
   - *Bergant & Simpson (1999) Lab Cavitation (`v0 = 0.30 m/s`)* — Watch the pressure drop to `-10 m` vapor head, amber vapor bubbles open at the closed valve, and the famous **~91 m super-Joukowsky spike** hit on collapse!
   - *Rapid Filling Pressurization Bore (`Circular`, `a = 1000 m/s`)* — Change **Bore Stabilizer NS** between `0` and `4` to see our 30x spike-suppression upgrade live!
   - *Egg-Shaped Municipal Sewer Surge* & *Horseshoe Hydropower Tunnel Cavitation* — Click anywhere along the longitudinal pipe plot to watch the **live cross-section fill & vapor pocket** at that station!
   - *Ritter Dry-Bed Dam-Break* — Toggle **Spatial Order** between `1st-Order HLLS` and `2nd-Order MUSCL-RK2` to see sharper shock resolution!
2. **Export GIS Data for QGIS:** Click **GIS GeoJSON** in the left panel to download a WGS84 `.geojson` corridor with per-reach surge & cavitation hazard attributes ready to drag into QGIS.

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
