# 01 — Governing Equations, Multi-Shape Conduit Geometry & Well-Balanced HLLS-TPA Formulation

**Author:** Hydraulic Master R&D Team  
**Status:** Baseline Mathematical Specification (Sprint 1)

---

## 1. Unified 1D Conservation Laws (Two-Component Pressure Approach — TPA)

Following Vasconcelos et al. (2006) and León et al. (2024), we unify 1D free-surface (Saint-Venant), mixed (simultaneous gravity and surcharged), and pressurized (compressible water-hammer) flows in a single conservative hyperbolic system:

$$
\frac{\partial \mathbf{U}}{\partial t} + \frac{\partial \mathbf{F}(\mathbf{U})}{\partial x} = \mathbf{S}(\mathbf{U})
$$

with conserved state vector $\mathbf{U}$, flux vector $\mathbf{F}(\mathbf{U})$, and source term $\mathbf{S}(\mathbf{U})$:

$$
\mathbf{U} = \begin{bmatrix} A \\ Q \end{bmatrix}, \qquad
\mathbf{F}(\mathbf{U}) = \begin{bmatrix} Q \\ \dfrac{Q^2}{A} + \dfrac{P(A)}{\rho} \end{bmatrix}, \qquad
\mathbf{S}(\mathbf{U}) = \begin{bmatrix} 0 \\ g A_{\text{hyd}}(A) S_0 - g A S_f \end{bmatrix}
$$

where:
- $A(x,t)$ is the wetted/elastic cross-sectional flow area ($\text{m}^2$),
- $Q(x,t) = A u$ is the volumetric flow discharge ($\text{m}^3/\text{s}$),
- $A_f$ is the full geometric cross-sectional area of the conduit at crown depth $h = H$,
- $S_0 = -\frac{dz_b}{dx}$ is the conduit bed slope,
- $S_f = \frac{n^2 Q |Q|}{A^2 R_h^{4/3}}$ is the Manning friction slope (evaluated using full-pipe hydraulic radius $R_{h,f}$ when pressurized).

### Two-Component Pressure Force $P(A)/\rho$

Let $y(A) = h(A) + h_p(A)$ denote the **piezometric depth** above the invert:

1. **Free-Surface Regime ($0 \le A \le A_f$):**
   $$
   h_p = 0, \qquad y = h(A) \in [0, H], \qquad \frac{P(A)}{\rho} = g I_1(h) = g \int_0^h (h - \eta)\, b(\eta)\, d\eta
   $$
   where $b(\eta)$ is the conduit width at elevation $\eta$ above the invert, and $T(h) = b(h) = \frac{dA}{dh}$ is the free-surface top width.

2. **Pressurized (Surcharged) Regime ($A > A_f$):**
   $$
   h = H, \qquad h_p(A) = \frac{a^2}{g} \frac{A - A_f}{A_f}, \qquad y = H + h_p
   $$
   $$
   \frac{P(A)}{\rho} = g I_1(H) + g A_f h_p(A) = g I_1(H) + a^2 (A - A_f)
   $$
   where $a$ is the acoustic pressure-wave celerity (typically $100\text{–}1400\text{ m/s}$).

### Hyperbolicity & Exact Wave Celerities

Define the effective hydrostatic area $A_{\text{hyd}}(A) = \min(A, A_f)$. From Leibniz's rule:

$$
\frac{d I_1}{dh} = \int_0^h b(\eta)\, d\eta = A(h) \implies \frac{d(P/\rho)}{dy} = g A_{\text{hyd}}(y)
$$

Differentiating $P/\rho$ with respect to $A$ yields the squared local wave celerity:

$$
c^2(A) = \frac{d(P/\rho)}{dA} =
\begin{cases}
g \dfrac{A(h)}{T(h)}, & 0 < A < A_f \quad (\text{gravity wave speed } c_g) \\[8pt]
a^2, & A > A_f \quad (\text{acoustic water-hammer celerity } a)
\end{cases}
$$

The flux Jacobian $\mathbf{J} = \frac{\partial \mathbf{F}}{\partial \mathbf{U}} = \begin{bmatrix} 0 & 1 \\ c^2 - u^2 & 2u \end{bmatrix}$ has real, distinct eigenvalues $\lambda_{1,2} = u \pm c$ everywhere for $A > 0$.

> **Crown Singularity Regularization (Honest Note):** For closed conduits whose top width vanishes at the crown ($T(h) \to 0$ as $h \to H^-$, such as circular, arch, egg, or horseshoe pipes), $c_g(h) = \sqrt{g A(h)/T(h)} \to \infty$. Physically, acoustic compressibility bounds the maximum wave speed to $a$. We therefore cap the free-surface wave celerity smoothly by $c(A) = \min\!\left(\sqrt{g A(h)/\max(T(h), T_{\min})},\, a\right)$ while keeping $I_1(h)$ exact.

---

## 2. Exact Multi-Shape Conduit Geometry Relations

Every conduit shape implements the exact interface:
$A(h)$, $h(A)$ (monotone inverse), $T(h)$, $P_w(h)$ (wetted perimeter), $R_h(h) = A(h)/P_w(h)$, $I_1(h)$, and $c(A)$.

### 2.1 Circular Conduit (Diameter $D$)
With central angle $\theta = 2 \arccos\!\left(1 - \frac{2h}{D}\right) \in [0, 2\pi]$:
- $A(h) = \frac{D^2}{8}(\theta - \sin\theta)$, $A_f = \frac{\pi D^2}{4}$
- $T(h) = D \sin(\theta/2)$
- $P_w(h) = \frac{D}{2}\theta$
- Exact hydrostatic integral $I_1(h)$:
  $$
  I_1(h) = \left(h - \frac{D}{2}\right) A(h) + \frac{D^3}{12} \sin^3(\theta/2)
  $$
  *Verification:* Differentiating with respect to $h$ gives $\frac{dI_1}{dh} = A(h)$ identically.

### 2.2 Rectangular / Box Culvert (Width $B$, Height $H$)
- $A(h) = B h$, $A_f = B H$
- $T(h) = B$ (for $h < H$; closed lid adds top width $B$ to wetted perimeter at $h = H$: $P_w(H) = 2(B + H)$)
- $P_w(h) = B + 2h$ ($h < H$)
- $I_1(h) = \frac{1}{2} B h^2$

### 2.3 Trapezoidal Conduit (Bottom Width $B_0$, Height $H$, Side Slope $m = \Delta x / \Delta y$)
- $T(h) = B_0 + 2 m h$
- $A(h) = (B_0 + m h) h$
- $P_w(h) = B_0 + 2 h \sqrt{1 + m^2}$ (plus top width $B_0 + 2mH$ when closed & full)
- $I_1(h) = \frac{1}{2} B_0 h^2 + \frac{1}{3} m h^3$

### 2.4 General Closed / Arbitrary Tabulated Cross-Section (Egg, Horseshoe, Arch, Custom Polygon)
Defined by $M+1$ monotonic elevation-width stations $\{(\eta_k, b_k)\}_{k=0}^M$ with $\eta_0 = 0 < \eta_1 < \dots < \eta_M = H$ and piecewise-linear width $b(\eta) = b_k + s_k(\eta - \eta_k)$ where $s_k = \frac{b_{k+1} - b_k}{\eta_{k+1} - \eta_k}$:
- Segment area increment: $\Delta A_k(d) = b_k d + \frac{1}{2} s_k d^2$ (exact quadratic inversion for $h(A)$!)
- Segment wetted perimeter increment: $\Delta P_k(d) = 2 \sqrt{d^2 + \left(\frac{s_k d}{2}\right)^2}$ (symmetric wall), plus base $b_0$ at $\eta=0$ and roof $b_M$ at $\eta=H$.
- Exact hydrostatic integral $I_1(h)$ via exact first-moment accumulation $M_1(h) = \int_0^h \eta b(\eta)\, d\eta$:
  $$
  I_1(h) = h A(h) - M_1(h), \qquad \Delta M_{1,k}(d) = \left(\eta_k b_k\right) d + \frac{1}{2}(b_k + \eta_k s_k) d^2 + \frac{1}{3} s_k d^3
  $$
This formulation has **zero numerical quadrature error** on the piecewise-linear profile, guarantees $\frac{dI_1}{dh} \equiv A(h)$ to machine precision, and executes cleanly on GPU threads without dynamic memory allocation.

---

## 3. Well-Balanced HLLS Finite Volume Discretization

Across cell interface $i+1/2$ separating states $(\mathbf{U}_L, z_L)$ and $(\mathbf{U}_R, z_R)$ with $\Delta z = z_R - z_L$:

### 3.1 Exact Shape-General Bed-Slope Source Integration
Define the mean-value hydrostatic area:
$$
A_{\text{eq}}(y_L, y_R) =
\begin{cases}
\dfrac{P(y_R)/\rho - P(y_L)/\rho}{g(y_R - y_L)}, & |y_R - y_L| > 10^{-12} \\[8pt]
\dfrac{1}{2}\big(A_{\text{hyd}}(y_L) + A_{\text{hyd}}(y_R)\big), & |y_R - y_L| \le 10^{-12}
\end{cases}
$$
With dry-bed elevation clamping when water sits below an adjacent dry bed ($\Delta z_{\text{eff}} = \min(\Delta z, y_L)$ if $A_R = 0$; $\Delta z_{\text{eff}} = \max(\Delta z, -y_R)$ if $A_L = 0$), the discrete bed-slope source jump is:
$$
\bar{S}_{2, i+1/2} = -g A_{\text{eq}}(y_L, y_R)\, \Delta z_{\text{eff}}
$$

**Proof of Exact C-Property (Lake-at-Rest):** When $Q_L = Q_R = 0$ and $z_L + y_L = z_R + y_R$, we have $y_R - y_L = -\Delta z$, hence $\bar{S}_{2, i+1/2} = P(y_R)/\rho - P(y_L)/\rho = F_{2,R} - F_{2,L}$ identically for **all conduit shapes** and **all flow regimes**.

### 3.2 CFL-Stabilized HLLS Split Fluxes (Exact Mass Conservation + Mixed-Flow Stationarity)
With wave-speed estimates $S_L = \min(u_L - c_L, u_R - c_R)$ and $S_R = \max(u_L + c_L, u_R + c_R)$:
- For wet-wet subsonic interfaces ($S_L < 0 < S_R$), naive secant division $\delta A_S = \bar{S}_2 / \tilde{c}^2$ is linearly **unstable** at a mixed-flow interface because $\partial \delta A_S / \partial A_R \propto a^2 / \tilde{c}^2 \sim 10^4 \text{–} 10^5$. Instead, we formulate the net pressure imbalance directly with the stabilizing wave-speed bound $c_{\text{stab}}^2 = \max(c_L^2, c_R^2, \tilde{c}^2)$:
  $$
  \Delta A_{\text{eff}} = \frac{(P_R - P_L)/\rho - \bar{S}_2}{c_{\text{stab}}^2}, \qquad
  F_{1, i+1/2} = \frac{S_R Q_L - S_L Q_R + S_L S_R \Delta A_{\text{eff}}}{S_R - S_L}
  $$
  This simultaneously guarantees: (i) exact lake-at-rest C-property ($F_1 = 0$) across free-surface, wet-dry, and mixed pressurized regimes, and (ii) unconditional CFL perturbation stability $|\partial \Delta A_{\text{eff}} / \partial A_{L,R}| \le 1$.
  $$
  F_{2, i+1/2}^- = \frac{S_R F_{2,L} - S_L F_{2,R} + S_L S_R (Q_R - Q_L) + S_L \bar{S}_2}{S_R - S_L}, \qquad
  F_{2, i+1/2}^+ = F_{2, i+1/2}^- + \bar{S}_2
  $$
- For $S_L \ge 0$: $\mathbf{F}^- = \mathbf{F}_L$, $\mathbf{F}^+ = \mathbf{F}_L + [0, \bar{S}_2]^T$.
- For $S_R \le 0$: $\mathbf{F}^+ = \mathbf{F}_R$, $\mathbf{F}^- = \mathbf{F}_R - [0, \bar{S}_2]^T$.

### 3.3 Semi-Implicit Friction Update
To prevent velocity reversal and numerical stiffness at shallow depths ($h \to 0$), Manning friction is integrated semi-implicitly after the hyperbolic flux update:
$$
Q_i^{n+1} = \frac{Q_i^*}{1 + \Delta t \dfrac{g n^2 |u_i^*|}{R_{h,i}^{4/3}}}
$$

---

## 4. Documented Limitations & Next R&D Targets (Radical Honesty)

1. **First-Order Spatial Dissipation vs. MUSCL-Hancock:** The baseline Sprint-1 solver implements 1st-order HLLS (TVD, monotone, rock-solid) as our exact verification reference before adding 2nd-order MUSCL-Hancock reconstruction and León (2024) pressurization-cell oscillation suppression in Sprint 2.
2. **TPA Pressurization Bore Oscillations:** Standard TPA is well known to exhibit post-shock pressure oscillations at realistic acoustic speeds ($a = 1000\text{ m/s}$) when a filling bore slams into the pipe crown. We explicitly measure and report these oscillations in Experiment 001 rather than hiding them.
3. **Sub-Atmospheric / Cavitation Physics:** Currently $A < A_f$ transitions back to free-surface flow (representing ventilated conduits). Closed pressurized pipelines undergoing sub-atmospheric vaporous cavitation ($p \le p_v$) require the dedicated DVCM/DGCM/HEM cavitation extension scheduled for Sprint 3.
