# Experiment 001 — Sprint-1 Baseline Verification & Performance Audit

- **Date:** 2026-12-29
- **Author:** Hydraulic Master R&D Team
- **Solver Baseline:** C++20 `libitm_core` v0.1.0 — 1st-order Well-Balanced HLLS-TPA FVM (SoA layout, OpenMP CPU backend)
- **Hardware:** 4-core Intel Xeon Platinum 8581C @ 2.10 GHz, no NVIDIA GPU present (`cuda_available = false`)
- **Raw Data:** [`results.json`](./results.json)
- **Reproduce:**
  ```bash
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
  ctest --test-dir build --output-on-failure
  PYTHONPATH=python python3 benchmarks/tier1_analytical/run_tier1_suite.py
  ```

---

## 1. Hypotheses Tested

1. **H1 (Multi-Shape Geometric Exactness):** A single GPU-safe POD `ConduitGeometry` supporting Circular, Rectangular/Box, Trapezoidal, Egg-shaped, Horseshoe, and arbitrary Tabulated cross-sections satisfies `h(A(h)) == h` to machine precision and `dI1/dh == A(h)` identically.
2. **H2 (Universal Sloped Lake-at-Rest C-Property):** Using the exact mean-value hydrostatic area $A_{\text{eq}} = \frac{P(y_R)-P(y_L)}{g\rho(y_R-y_L)}$ inside HLLS preserves lake-at-rest stationarity across **all conduit shapes** and **all flow regimes** (free-surface, wet-dry shore, and mixed pressurized/gravity).
3. **H3 (Shock & Acoustic Accuracy):** The unified TPA solver matches the exact Ritter dry-bed dam-break under grid refinement and matches the Joukowsky water-hammer surge at realistic wave speed $a = 1000\text{ m/s}$.
4. **H4 (Adversarial Mixed-Flow Stress Test):** Rapid pressurization bores at $a = 1000\text{ m/s}$ expose true TPA oscillation, positivity, and runtime bottlenecks without hidden numerical smoothing.

---

## 2. Quantitative Results

### 2.1 Multi-Shape Geometry Audit
| Conduit Shape | Max `|h(A(h)) - h|` (m) | Max `|dI1/dh - A(h)|` (FD $\epsilon=10^{-6}H$) |
| :--- | :---: | :---: |
| Circular ($D = 1.2\text{ m}$) | `7.77e-16` | `5.45e-11` |
| Rectangular ($2.0 \times 1.5\text{ m}$) | `0.00e+00` | `5.56e-11` |
| Trapezoidal ($B_0=1.0, H=1.5, m=0.5$) | `2.22e-16` | `7.83e-11` |
| Egg-Shaped ($H = 1.8\text{ m}$) | `2.22e-16` | `1.32e-10` |
| Horseshoe ($D = 2.0\text{ m}$) | `4.44e-16` | `2.41e-10` |

### 2.2 Sloped Lake-at-Rest C-Property ($L = 100\text{ m}$, $t = 2.0\text{ s}$)
| Test Case | Steps | Max `|u|` (m/s) | Max `|HGL - WSE|` (m) | Rel. Mass Error |
| :--- | :---: | :---: | :---: | :---: |
| Circular Free-Surface ($S_0=0.005$) | 8 | `1.51e-15` | `5.55e-16` | `0.00e+00` |
| Box Free-Surface ($S_0=0.005$) | 9 | `7.16e-16` | `2.22e-16` | `0.00e+00` |
| Egg Free-Surface ($S_0=0.005$) | 7 | `1.12e-15` | `2.22e-16` | `0.00e+00` |
| Horseshoe Free-Surface ($S_0=0.005$) | 9 | `6.97e-16` | `2.22e-16` | `0.00e+00` |
| Circular Wet-Dry Shore ($S_0=0.010$) | 5 | `3.42e-15` | `6.66e-16` | `3.80e-16` |
| Circular Mixed Pressurized ($S_0=0.010$, $a=1000$) | 2500 | `4.45e-13` | `2.14e-11`* | `0.00e+00` |
| Box Mixed Pressurized ($S_0=0.010$, $a=1000$) | 2500 | `3.54e-13` | `3.86e-11`* | `6.41e-15` |

*\*Note:* At $a = 1000\text{ m/s}$, 1 ULP of total area $A$ in IEEE-754 `fp64` maps to $\delta h_p = \frac{a^2}{g A_f}\delta A \approx 1.4 \times 10^{-11}\text{ m}$. Thus `2.1e-11 m` represents exact `fp64` representation resolution.

### 2.3 Exact Ritter Dry-Bed Dam-Break (Box Channel, $t = 4.0\text{ s}$)
| Grid ($N$) | Depth $L_1$ (m) | Depth $L_2$ (m) | Depth $L_\infty$ (m) | Discharge $L_1$ ($\text{m}^3/\text{s}$) | Rel. Mass Error | Throughput (MCUPS) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100 | `8.68e-3` | `1.65e-2` | `7.62e-2` | `4.11e-2` | `4.26e-16` | 33.3 |
| 400 | `3.30e-3` | `7.08e-3` | `4.12e-2` | `1.71e-2` | `2.50e-12` | 40.0 |
| 1600 | `1.18e-3` | `2.84e-3` | `2.43e-2` | `6.21e-3` | `3.90e-12` | 42.8 |

Empirical depth $L_1$ convergence rate: $\approx 0.72\text{–}0.74$ (consistent with 1st-order Godunov theory on the non-smooth Ritter wet-dry front).

### 2.4 Joukowsky Water-Hammer ($L = 1000\text{ m}$, $D = 1\text{ m}$, $a = 1000\text{ m/s}$, $u_0 = 1\text{ m/s}$, $H_0 = 50\text{ m}$)
| Grid ($N$) | Linear Joukowsky $H$ | Nonlinear RH Exact $H$ | Numerical Valve $H$ | Error vs. Linear | Error vs. Nonlinear RH | Shock $x$ at $0.5\text{ s}$ (Exact `500.0`) | Rel. Mass Error |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100 | `151.972 m` | `152.074 m` | `152.071 m` | `+0.100 m` (+0.066%) | `-0.0024 m` (-0.0016%) | `495.00 m` | `2.02e-15` |
| 400 | `151.972 m` | `152.074 m` | `152.071 m` | `+0.100 m` (+0.066%) | `-0.0022 m` (-0.0014%) | `498.75 m` | `4.63e-15` |

### 2.5 Adversarial Mixed-Flow Rapid Pressurization Bore ($a = 1000\text{ m/s}$, $H_{\text{inlet}} = 4.0\text{ m}$, $t = 4.0\text{ s}$)
| Conduit | Steps | Pressurized Cells | Max $y$ (m) | Overshoot above $4.0\text{ m}$ | Rel. Mass Error | Throughput (MCUPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Circular ($D=1.0$) | 14,045 | 51 | `4.672` | **`+0.672 m`** | **`7.55e-7`** | **0.65** |
| Box ($1.0 \times 1.0$) | 13,905 | 23 | `2.543` | `0.000 m` | `3.37e-15` | **16.75** |
| Egg ($H=1.2$) | 12,934 | 12 | `2.501` | `0.000 m` | **`5.57e-7`** | **5.12** |

### 2.6 CPU OpenMP Scaling (Circular Pipe, 2000 steps)
| Grid ($N$) | Wall Time (s) | Throughput (MCUPS) | Notes |
| :---: | :---: | :---: | :--- |
| 200 | 0.513 | 0.64 | Serial (below OpenMP threshold `N=2048`) |
| 2,000 | 6.804 | 0.59 | Serial (below OpenMP threshold `N=2048`) |
| 10,000 | 9.251 | **2.16** | 4-core OpenMP active (**3.7x speedup** over serial) |

---

## 3. Brutally Honest Scientific Findings & Failures Discovered

1. **Discovery & Fix — Mixed-Flow HLLS Secant Instability:**
   - The initial naive HLLS continuity correction $\delta A_S = \bar{S}_2 / \tilde{c}^2$ **failed** the mixed-flow sloped lake-at-rest test (`max |HGL - WSE| = 0.195 m`, `max |u| = 2.0e-3 m/s`).
   - Root cause proven analytically: at a mixed-flow interface, $\partial \delta A_S / \partial A_R = c_R^2 / \tilde{c}^2 \approx a^2 / c_g^2 \sim 10^5$, violating CFL stability.
   - Replacing it with $\Delta A_{\text{eff}} = (P_R - P_L - \bar{S}_2)/\max(c_L^2, c_R^2, \tilde{c}^2)$ reduced error by **10 orders of magnitude** to `2.14e-11 m` while preserving exact C-property across all shapes.
2. **Exposed Weakness #1 — Circular TPA Pressurization Bore Overshoot (`+0.672 m`) & Positivity Clipping Mass Drift (`7.55e-7`):**
   - Under rapid crown pressurization at $a = 1000\text{ m/s}$, the circular conduit exhibits post-shock pressure overshoot (`+0.672 m`) and brief rarefaction under-shoots that trigger dry-bed clamping (`A_new <= A_dry`), producing a `7.55e-7` relative mass conservation drift (and `5.57e-7` in Egg), whereas Box remains at `3.37e-15`.
   - **Sprint 2 Action:** Implement León et al. (2024) pressurization-cell transition treatment + positivity-preserving flux limiting + 2nd-order MUSCL-Hancock reconstruction and re-audit this exact stress test.
3. **Exposed Weakness #2 — Circular Geometry Newton Loop Bottleneck (`25x` Slower than Box):**
   - Circular pipe throughput (`0.65 MCUPS`) is **25x slower** than Box (`16.75 MCUPS`) because `depth_from_area(A)` runs an iterative `acos`/`sin`/`cos` Newton-Raphson solver redundantly on both sides of every interface (6+ evaluations per cell per step). On GPUs, variable-iteration Newton loops will also cause warp divergence.
   - **Sprint 2 Action:** Precompute cell primitive arrays (`y[i], P[i], c[i]`) once per step in a fused SoA pass AND benchmark a GPU-friendly monotonic cubic-Hermite/LUT circular table vs. Newton-Raphson (verifying `fp64` accuracy loss explicitly!).
4. **Exposed Limitation #3 — Sub-Atmospheric Cavitation Not Yet Modeled:**
   - In the Joukowsky rarefaction phase ($t = 2.5\text{ s}$ where $H_0 - \Delta H = -52\text{ m} < 0$), non-cavitating TPA drops to open-channel free-surface flow (`~0.96 m`). Real closed-pipe sub-atmospheric transients require the DVCM/DGCM/HEM cavitation module (Sprint 3).
5. **Hardware Note — CUDA Parity Not Yet Executed:**
   - `gpu/cuda/fvm_kernels.cu` shares the identical `hlls_interface_flux` header and compiles cleanly in CPU fallback mode, but this dev VM lacks an NVIDIA GPU/NVCC. Full CPU-vs-GPU `fp64` parity and GPU speedup curves must be executed on a CUDA host in Tier-4 CI.
