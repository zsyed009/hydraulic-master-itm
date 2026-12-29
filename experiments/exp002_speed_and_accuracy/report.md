# Experiment 002 — Sprint-2 Speedup, Non-Oscillatory Pressurization Bores & 2nd-Order MUSCL-RK2 Audit

- **Date:** 2026-12-29
- **Author:** Hydraulic Master R&D Team
- **Baseline Compared Against:** [Experiment 001](../exp001_baseline_verification/report.md) (`libitm_core` v0.1.0)
- **Hardware:** 4-core Intel Xeon Platinum 8581C @ 2.10 GHz (`cuda_available = false`)
- **Raw Data:** [`results.json`](./results.json)

---

## 1. Engineering & Mathematical Upgrades Tested

1. **Warp-Free 1-Step Halley Circular LUT (`core/include/itm/circular_lut.hpp`):**
   - Exploits symmetry around $\tau = \pi$ and cube-root coordinate warping $s = (\tau/\pi)^{1/3}$ with a 256-entry L1/GPU-constant lookup table plus **one fixed Halley iteration** (cubic convergence, zero loops, zero `acos`, zero GPU warp divergence).
   - Verified across 100,000 points spanning $\tau \in [10^{-14}\pi, \pi]$: max `|h/D|` error = **`2.22e-16`** (1 ULP of `fp64`).
2. **Fused Single-Pass SoA Primitive Evaluation (`ConduitGeometry::eval_primitives`):**
   - Computes `(u, y, P, c, Rh, pressurized)` **once per cell per step** (mirrored in both `solver.cpp` and `gpu/cuda/fvm_kernels.cu`), eliminating 3–4 redundant geometry inversions per cell per step.
3. **Boundary-Aware CFL Time Step:**
   - Includes ghost boundary wave speeds in the global CFL reduction so pressurized boundaries (`ConstantDepth > H`) cannot trigger `CFL >> 1` spikes on the first pressurization step (root cause of Exp-001's `1022 m` Box explosion and `183 m` Circular spike).
4. **Malekpour & Karney (2016) / Khani et al. (2020) Stencil (`NS = 4`) + Harmonic Acoustic-Impedance Matching:**
   - Explicit, configurable `pressurization_stencil` parameter (`0` = off, default `4`) active **only** in the narrow band where free-surface and pressurized cells coexist (zero effect on pure open-channel or pure water-hammer flows).
5. **2nd-Order Well-Balanced MUSCL (HGL/Q minmod) + SSP-RK2 (`spatial_order = 2`):**
   - Preserves sloped lake-at-rest to machine precision (`4.44e-16`) while cutting Ritter dam-break $L_1$ error by **2.4x**.

---

## 2. Head-to-Head Comparison vs. Experiment 001

### 2.1 Speedup Scorecard (CPU OpenMP, 4 Cores)
| Benchmark | Exp 001 (MCUPS) | Exp 002 (MCUPS) | Speedup |
| :--- | :---: | :---: | :---: |
| Circular Pipe (`N = 200`, 2000 steps) | 0.64 | **11.09** | **17.4x** |
| Circular Pipe (`N = 2,000`, 2000 steps) | 0.59 | **29.74** | **50.6x** |
| Circular Pipe (`N = 10,000`, 2000 steps) | 2.16 | **34.25** | **15.8x** |
| Joukowsky Water-Hammer (`N = 400`, Circular) | 14.72 | **72.18** | **4.9x** |
| Ritter Dam-Break (`N = 1,600`, Box) | 42.82 | **106.43** | **2.5x** |
| Adversarial Bore (`N = 200`, Circular) | 0.65 | **11.65** | **17.9x** |
| Adversarial Bore (`N = 200`, Egg) | 5.12 | **23.47** | **4.6x** |
| Adversarial Bore (`N = 200`, Box) | 16.75 | **30.75** | **1.8x** |

### 2.2 Honest All-Step Pressurization Bore Peak Audit ($a = 1000\text{ m/s}$, $H_{\text{inlet}} = 4.0\text{ m}$, 200 Snapshots over $t \in [0, 2.0\text{ s}]$)
| Conduit | Exp 001 Peak (m) | Sprint-2 `NS=0` Peak (m) | **Sprint-2 `NS=4` Peak (m)** | `NS=4` p95 / Median (m) | `NS=4` Rel. Mass Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circular ($D=1.0$) | 183.14 (mass err `1.2e-5`) | 95.98 | **6.04** (**30x lower**) | 5.30 / 4.21 | **`2.94e-15`** |
| Egg ($H=1.2$) | N/A (mass err `5.6e-7`) | 104.99 | **6.41** (**16x lower**) | 5.71 / 4.22 | **`1.51e-15`** |
| Box ($1.0 \times 1.0$) | 1022.51 (mass err `7.2e-6`) | 95.67 | **20.84** (**49x lower**) | 13.69 / 4.54 | **`2.90e-15`** |

### 2.3 1st-Order vs. 2nd-Order Well-Balanced MUSCL + SSP-RK2 (Ritter Dam-Break, `N = 400`)
| Scheme | Depth $L_1$ (m) | Depth $L_2$ (m) | Discharge $L_1$ ($\text{m}^3/\text{s}$) | Rel. Mass Error |
| :--- | :---: | :---: | :---: | :---: |
| 1st-Order HLLS (`O1`, CFL 0.8) | `3.30e-3` | `7.08e-3` | `1.71e-2` | `2.50e-12` |
| **2nd-Order MUSCL-RK2 (`O2`, CFL 0.45)** | **`1.37e-3` (2.4x better)** | **`2.99e-3` (2.4x better)** | **`7.17e-3` (2.4x better)** | `1.78e-11` |

### 2.4 Core Physics Invariants (All Preserved)
- **Sloped Lake-at-Rest (all 8 cases including 2nd-order MUSCL and mixed pressurized):** `max |u| <= 3.52e-13 m/s`, `max |HGL - WSE| <= 4.44e-16 m` (free-surface) and `<= 6.41e-11 m` (mixed pressurized at $a=1000\text{ m/s}$), `rel_mass_err <= 3.12e-15`.
- **Joukowsky Water-Hammer (`N=400`, $a=1000\text{ m/s}$):** Valve surge `152.071 m` vs. exact nonlinear Rankine-Hugoniot `152.074 m` (`-0.0014%` error), `rel_mass_err = 6.07e-15`.

---

## 3. Brutally Honest Remaining Limitations & Failed Ablations

1. **Failed Ablation (Recorded Honestly):** Asymmetric mixed-flow wave speeds ($S_L = -a$, $S_R = +c_{\text{bore}}$) caused a slow linear instability in sloped mixed-flow lake-at-rest (`1.49e-3 m` error after 2,500 steps) and allowed a `251 m` Circular bore spike. We rejected it in favor of symmetric wave speeds + Malekpour-Karney stencil + harmonic acoustic-impedance matching.
2. **Flat-Roof Box Culvert Residual Pulse (`20.8 m` at `NS=4`):** Unlike curved roofs (Circular `6.0 m`, Egg `6.4 m`), a flat horizontal box roof drops top width discontinuously from $B \to 0$ at $h = H$, leaving brief ~20 m localized pulses during violent $4\text{ m}$ sudden-reservoir slamming at $a=1000\text{ m/s}$ (increasing `NS=6` reduces it to `14.1 m`). Future two-phase air-cushioning / crown-slot smoothing or exact interface-tracking (Two-Equation ITM comparison) should be benchmarked against OpenFOAM 3D CFD.
3. **2nd-Order MUSCL Shock Width on Water Hammer:** With the conservative `minmod` limiter at `CFL = 0.45`, the Joukowsky water-hammer shock spans `13 cells` (vs. `12 cells` for 1st-order at `CFL = 0.9`). Testing sharper TVD limiters (`van Leer` / `MC` / `superbee`) is left for a future accuracy pass.
4. **Hardware Parity Pending:** `gpu/cuda/fvm_kernels.cu` was updated to the fused primitive pass + warp-free circular LUT, but live NVIDIA GPU execution & CPU-vs-GPU `fp64` parity still require a CUDA-equipped host.
