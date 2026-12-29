# Experiment 003 — Sub-Atmospheric Siphons, Vaporous Cavitation & Bergant-Simpson (1999) Column-Separation Audit

- **Date:** 2026-12-29
- **Author:** Hydraulic Master R&D Team
- **Model Tested:** Barotropic Homogeneous Equilibrium (HEM) Cavitation inside Conservative HLLS-FVM (`CavitationModel::BarotropicHEM`)
- **Hardware:** 4-core Intel Xeon Platinum 8581C @ 2.10 GHz (`cuda_available = false`)
- **Raw Data:** [`results.json`](./results.json)
- **Reproduce:**
  ```bash
  cmake --build build && ctest --test-dir build --output-on-failure
  PYTHONPATH=python python3 benchmarks/tier2_cavitation/run_cavitation_suite.py
  ```

---

## 1. Hypotheses Tested

1. **H1 (Sub-Atmospheric Well-Balancing):** Sealed sloped pipes operating under static negative vacuum head (`y = -4.95 m` above crown at summit) preserve exact lake-at-rest stationarity across Circular, Box, and Egg conduits without false venting or cavitation.
2. **H2 (Bergant & Simpson 1999 Column Separation):** On the classic upward-sloping copper-pipe rig ($L = 37.23\text{ m}$, $D = 22.1\text{ mm}$, $a = 1319\text{ m/s}$, $S_0 = -5.45\%$, $H_0 = 22\text{ m}$, $h_v = -10\text{ m}$), the Barotropic HEM-FVM reproduces:
   - Exact first Joukowsky pressure surge,
   - Rarefaction down to vapor pressure (`~ -10 m`),
   - Vapor cavity growth and duration scaling across low ($0.30\text{ m/s}$), moderate ($0.71\text{ m/s}$), and high ($1.40\text{ m/s}$) intensities,
   - Classic **super-Joukowsky** secondary cavity-collapse pressure spike at $v_0 = 0.30\text{ m/s}$,
   - Machine-precision global liquid mass conservation (`< 1e-15`).
3. **H3 (Parameter Sensitivity & Safety Ablation):** Measure sensitivity to two-phase sonic speed $a_c \in [2, 30]\text{ m/s}$, grid size $N \in \{32, 64, 128\}$, and verify whether open-sewer pressurization stencil `NS = 4` is safe or harmful under cavitation.
4. **H4 (Multi-Shape Sealed Cavitation):** Verify identical cavitation/collapse fidelity across Circular, Rectangular Box, and Horseshoe tunnels.

---

## 2. Quantitative Results

### 2.1 Sub-Atmospheric Sloped Siphon Stationarity (`WSE = 3.0 m`, Summit `z = 8.0 m` → `-4.95 m` Vacuum)
| Conduit | Min `y` (m) | Max `|u|` (m/s) | Max `|HGL - 3.0|` (m) | Max Vapor Fraction | Rel. Mass Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circular ($D = 1.0\text{ m}$) | `-4.950` | `2.81e-13` | `2.53e-11` | `0.0` | `0.00e+00` |
| Box ($1.2 \times 1.0\text{ m}$) | `-4.950` | `7.57e-13` | `1.58e-10` | `0.0` | `8.29e-16` |
| Egg ($H = 1.2\text{ m}$) | `-4.950` | `3.52e-13` | `5.59e-11` | `0.0` | `6.35e-16` |

### 2.2 Bergant & Simpson (1999) Laboratory Copper-Pipe Rig ($N = 64$, $a_c = 5.0\text{ m/s}$, $h_v = -10.0\text{ m}$)
| Case ($v_0$) | Expected 1st Surge (m) | Numerical 1st Surge (m) | 1st Cavity Window (s) | Max Cavity Vol (mL) | Max Void $\alpha_v$ | Collapse Peak (m) | Super-Joukowsky Ratio | Min Head (m) | Rel. Mass Error | Speed (MCUPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Low (`0.30 m/s`) | `60.06` | `60.26` | `0.062 – 0.124` (`62 ms`) | `1.36 mL` | `0.48%` | **`90.74 m`** | **`1.51x`** | `-10.01` | `7.29e-16` | `26.6` |
| Moderate (`0.71 m/s`) | `113.98` | `115.27` | `0.059 – 0.222` (`163 ms`) | `9.60 mL` | `2.51%` | **`121.84 m`** | **`1.06x`** | `-10.06` | `4.86e-16` | `25.3` |
| High (`1.40 m/s`) | `202.49` | `207.60` | `0.058 – 0.367` (`309 ms`) | `36.90 mL` | `7.64%` | `187.48 m` | `0.90x` | `-10.19` | `1.21e-16` | `24.5` |

### 2.3 Sensitivity Ablation on Two-Phase Sonic Speed $a_c$ ($v_0 = 0.30\text{ m/s}$, $N = 64$)
| $a_c$ (m/s) | Cavity Duration (s) | Max Cavity Vol (mL) | Collapse Peak (m) | Min Head (m) | Rel. Mass Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2.0` | `0.063` (`0.061–0.124`) | `1.39` | `89.51` | `-10.002` | `4.86e-16` |
| `5.0` | `0.062` (`0.062–0.124`) | `1.36` | `90.74` | `-10.012` | `3.64e-16` |
| `15.0` | `0.062` (`0.062–0.124`) | `1.34` | `87.41` | `-10.072` | `6.07e-16` |
| `30.0` | `0.062` (`0.062–0.124`) | `1.32` | `86.46` | `-10.214` | `4.86e-16` |

Across a **15x variation** in $a_c$, cavity collapse timing stays constant within `1 ms` and collapse peak pressure varies by `< 5%`.

### 2.4 Grid Sensitivity (`N = 32, 64, 128` at $v_0 = 0.30\text{ m/s}$, $a_c = 5.0\text{ m/s}$)
| Grid ($N$) | Cavity Duration (s) | Max Cavity Vol (mL) | Max Void $\alpha_v$ | Collapse Peak (m) | Speed (MCUPS) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `32` | `0.059` | `1.22` | `0.27%` | `79.76` | `18.5` |
| `64` | `0.062` | `1.36` | `0.48%` | `90.74` | `25.5` |
| `128` | `0.065` | `1.46` | `0.75%` | `95.78` | `31.1` |

### 2.5 Multi-Shape Sealed Cavitation ($L = 200\text{ m}$, $H_0 = 25\text{ m}$, $u_0 = 1.0\text{ m/s}$, $a = 1000\text{ m/s}$)
| Conduit | Peak Head (m) | Min Head (m) | Max Void $\alpha_v$ | Max Cavity Vol ($\text{m}^3$) | Rel. Mass Error | Speed (MCUPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Circular ($D = 1.0\text{ m}$) | `153.32` | `-9.20` | `7.73%` | `0.239` | `9.03e-16` | `31.2` |
| Box ($1.0 \times 1.0\text{ m}$) | `153.32` | `-9.20` | `7.73%` | `0.304` | `1.56e-15` | `31.4` |
| Horseshoe ($D = 1.0\text{ m}$) | `153.06` | `-9.20` | `7.73%` | `0.231` | `1.87e-16` | `31.0` |

---

## 3. Brutally Honest Scientific Findings & Failures Caught

1. **Critical Production Failure Caught & Fixed — Open-Sewer `NS = 4` Stencil Explodes in Cavitation Mode:**
   - Before adding the safety guard, enabling the Malekpour-Karney open-sewer stencil (`NS = 4`) during `BarotropicHEM` cavitation artificially inflated the small `1.36 mL` vapor pocket by **70x** to `94.9 mL`, producing a catastrophic **`1,369 m` fake collapse spike**!
   - **Root cause:** `NS = 4` injects HLL mass viscosity proportional to $\Omega \Delta A$ across 4 cells; while helpful for large open-channel filling bores ($\Delta A \sim 0.4 A_f$), it destroys small vapor cavities ($\Delta A \sim 0.004 A_f$).
   - **Fix promoted to `core/src/solver.cpp`:** The `NS` stencil is now strictly restricted to `CavitationModel::NoneVentilated` mode, verified by an automated regression assertion in Tier-2 CI.
2. **Honest Grid Dependence of Peak Collapse Pulse:**
   - As `N` refines from `32 -> 64 -> 128`, the 1st-order HLLS valve collapse peak sharpens from `79.8 m -> 90.7 m -> 95.8 m` (matching known behavior of 1st-order shock-capturing schemes on steep condensation shocks).
3. **Honest Missing Physics vs. Real Lab Traces:**
   - Current friction is quasi-steady Manning only. In real copper pipes (Bergant & Simpson 1999), **unsteady wall-shear friction** (Brunone / Vardy-Brown / Zielke) damps late-time secondary/tertiary oscillations significantly after the first collapse peak. Adding unsteady friction + finite valve closure ramp (`t_close = 9 ms`) is flagged for our next accuracy sprint.
   - Free non-condensable gas release (DGCM) is not yet modeled; pure vaporous HEM is exact only for degassed/low-gas-content water.
