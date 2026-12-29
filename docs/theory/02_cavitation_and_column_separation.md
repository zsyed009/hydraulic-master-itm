# 02 — Sub-Atmospheric Flow, Vaporous Cavitation & Column Separation (Barotropic HEM-FVM Formulation)

**Author:** Hydraulic Master R&D Team  
**Status:** Sprint 3A Mathematical Specification  
**Target Benchmarks:** Analytical Column-Separation Cycle & Bergant & Simpson (1999) Laboratory Copper-Pipe Rig ($L = 37.23\text{ m}$, $D = 22.1\text{ mm}$, $a = 1319\text{ m/s}$, $S_0 = -0.0545$, $H_0 = 22.0\text{ m}$, $v_0 \in \{0.30, 0.71, 1.40\}\text{ m/s}$)

---

## 1. Physical Regimes in Sealed vs. Ventilated Conduits

Standard open-sewer Two-Component Pressure Approach (TPA) assumes free atmospheric ventilation: whenever pressure drops to atmospheric ($h_p = 0$), air enters the conduit and the flow reverts to free-surface open-channel flow ($A < A_f$).

In **sealed pressurized pipelines** (water transmission mains, pump rising mains, hydropower penstocks, and unventilated tunnels), air cannot freely enter. Two additional physical regimes govern low-pressure transients:

1. **Sub-Atmospheric Single-Phase Liquid ($h_v < h_p < 0$):**
   The pipe remains full-bore ($h = H$) under vacuum/sub-atmospheric gauge pressure down to liquid vapor pressure head $h_v = (p_v - p_{\text{atm}})/(\rho g) \approx -10.0\text{ m}$ (water at $15\text{–}20^\circ\text{C}$). Liquid area contracts elastically below $A_f$:
   $$
   A(h_p) = A_f \left(1 + \frac{g h_p}{a^2}\right), \qquad A_{\text{vap}} = A_f \left(1 + \frac{g h_v}{a^2}\right)
   $$
   Acoustic wave speed remains $c = a$.

2. **Vaporous Cavitation & Liquid Column Separation ($A < A_{\text{vap}}$, $h_p \le h_v$):**
   Once rarefaction drives liquid mass per unit length below $\rho_0 A_{\text{vap}}$, liquid flashes to vapor, creating a local vapor cavity with void fraction:
   $$
   \alpha_v(A) = \max\!\left(0,\; \frac{A_{\text{vap}} - A}{A_f}\right) \in [0, 1)
   $$
   Total instantaneous vapor cavity volume across the conduit is:
   $$
   V_{\text{cav}}(t) = \sum_{i=1}^N \max(0,\, A_{\text{vap}} - A_i)\, \Delta x
   $$

---

## 2. Barotropic Homogeneous Equilibrium (HEM) Equation of State

To preserve **strict hyperbolicity**, **exact global liquid mass conservation**, **multi-shape conduit compatibility**, and **warp-free GPU parallelism** inside our existing conservative FVM $\partial_t \mathbf{U} + \partial_x \mathbf{F}(\mathbf{U}) = \mathbf{S}(\mathbf{U})$ with $\mathbf{U} = [A, Q]^T$, we formulate a piecewise-barotropic state equation parameterized by vapor head $h_v < 0$ and two-phase cavitating sonic speed $a_c \ll a$ (representing bubbly liquid-vapor mixture compressibility, typically $a_c \in [1, 10]\text{ m/s}$):

### Regime A: Single-Phase Liquid ($A \ge A_{\text{vap}}$)
$$
h_p(A) = \frac{a^2}{g}\frac{A - A_f}{A_f}, \qquad
y(A) = H + h_p(A), \qquad
\frac{P(A)}{\rho} = g I_1(H) + a^2 (A - A_f), \qquad
c(A) = a
$$

### Regime B: Cavitating Two-Phase Mixture ($0 < A < A_{\text{vap}}$)
$$
h_p(A) = h_v + \frac{a_c^2}{g}\frac{A - A_{\text{vap}}}{A_f}, \qquad
y(A) = H + h_p(A)
$$
$$
\frac{P(A)}{\rho} = g I_1(H) + g A_f h_v + a_c^2 (A - A_{\text{vap}}), \qquad
c(A) = a_c
$$

---

## 3. First-Principles Verification of Mathematical Properties

1. **$C^0$ Continuity of Pressure & Head at $A = A_{\text{vap}}$:**
   Both branches evaluate identically to $h_p(A_{\text{vap}}) = h_v$ and $P(A_{\text{vap}})/\rho = g I_1(H) + g A_f h_v$.
2. **Strict Hyperbolicity Everywhere:**
   $c^2(A) = \frac{d(P/\rho)}{dA} = a^2 > 0$ for $A > A_{\text{vap}}$ and $a_c^2 > 0$ for $A < A_{\text{vap}}$; eigenvalues $\lambda_{1,2} = u \pm c$ are real and distinct everywhere.
3. **Exact Multi-Shape Generality:**
   Works identically for Circular, Rectangular/Box, Trapezoidal, Egg, Horseshoe, and arbitrary Tabulated cross-sections through their exact $(H, A_f, I_1(H), R_{h,f})$ constants.
4. **Exact Well-Balanced C-Property (Including Sub-Atmospheric Siphons at Rest):**
   Because $\frac{d(P/\rho)}{dy} \equiv g A_f$ across both branches, $A_{\text{eq}} = \frac{P_R - P_L}{g\rho(y_R - y_L)} = A_f$ balances bed-slope gravity $\bar{S}_2 = -g A_f \Delta z$ to IEEE-754 `fp64` resolution even in sloped sealed pipes containing sub-atmospheric summit siphons.
5. **Super-Joukowsky Cavity Collapse Physics:**
   When a downstream valve slams shut, rarefaction drops the valve head to $h_v$, separating the column. When the upstream reservoir reverses the column and slams it back into the closed valve, the vapor cavity collapses violently and generates a **secondary pressure pulse** that can exceed the initial Joukowsky surge $\Delta H_J = a v_0 / g$ (Bergant & Simpson 1999).

---

## 4. Known Limitations & Sensitivity Parameters (Radical Honesty)

1. **Sensitivity to Two-Phase Sonic Speed $a_c$:** As $a_c \to 0^+$, the model approaches the classic zero-pressure-gradient Discrete Vapor Cavity Model (DVCM), where cavity-collapse shocks become infinitely stiff and prone to multi-cavity numerical spikes. Too large an $a_c$ softens pressure below $h_v$ and slightly reduces collapse peak sharpness. Experiment 003 explicitly sweeps $a_c \in \{1, 5, 15, 30\}\text{ m/s}$ and reports exact sensitivity transparently.
2. **Steady vs. Unsteady Friction (Brunone / Zielke):** Our current friction model uses quasi-steady Manning friction, which under-damps late-time high-frequency cavity-collapse oscillations compared to experimental copper-pipe data (a universally documented property of quasi-steady 1D cavitation models; Bergant & Simpson 1999; Pezzinga & Santoro 2017). Unsteady friction (Brunone/Vardy-Brown) is planned as a subsequent enhancement.
3. **Free Gas Release (DGCM):** Pure vaporous cavitation does not yet track non-condensable dissolved air release/re-absorption; DGCM gas-mass conservation will be evaluated against HEM in future R&D.
