#pragma once

#include "itm/geometry.hpp"

#include <algorithm>
#include <cmath>

namespace itm {

struct InterfaceFlux {
    double f1 = 0.0;       // Continuity flux (single-valued -> exact mass conservation)
    double f2_minus = 0.0; // Momentum flux entering left cell's right face
    double f2_plus = 0.0;  // Momentum flux entering right cell's left face
};

/**
 * Fast, precomputed-primitive well-balanced HLLS Riemann flux for unified 1D TPA.
 *
 * Key properties:
 *  - Zero geometry inversions inside the interface loop (reads precomputed CellPrimitives)
 *  - Physically decoupled mixed-flow wave speeds: prevents acoustic speed `a` on a
 *    pressurized cell from injecting unphysical O(a * dQ) momentum blasts into an
 *    adjacent free-surface cell while preserving exact Rankine-Hugoniot bore speed
 *  - CFL-stabilized pressure-consistent continuity jump (exact C-property for all shapes
 *    and all flow regimes including sloped mixed-flow rest)
 *  - Exact global mass conservation (f1_minus == f1_plus == f1)
 */
ITM_HD inline InterfaceFlux hlls_interface_flux_prim(
    double full_area,
    double A_L, double Q_L, double z_L, const CellPrimitives& pL,
    double A_R, double Q_R, double z_R, const CellPrimitives& pR,
    double omega_L,
    double omega_R,
    double A_dry) {

    InterfaceFlux out{};

    const bool dry_L = (A_L <= A_dry);
    const bool dry_R = (A_R <= A_dry);
    if (dry_L && dry_R) {
        return out;
    }

    const double u_L = dry_L ? 0.0 : pL.u;
    const double u_R = dry_R ? 0.0 : pR.u;
    const double c_L = dry_L ? 0.0 : pL.c;
    const double c_R = dry_R ? 0.0 : pR.c;
    const double w_L = dry_L ? 0.0 : omega_L;
    const double w_R = dry_R ? 0.0 : omega_R;
    const double y_L = dry_L ? 0.0 : pL.y;
    const double y_R = dry_R ? 0.0 : pR.y;
    const double P_L = dry_L ? 0.0 : pL.P;
    const double P_R = dry_R ? 0.0 : pR.P;

    const double F2_L = dry_L ? 0.0 : (Q_L * u_L + P_L);
    const double F2_R = dry_R ? 0.0 : (Q_R * u_R + P_R);

    const double dz = z_R - z_L;
    double dz_eff = dz;

    double S_L = 0.0;
    double S_R = 0.0;
    if (dry_L) {
        S_L = u_R - 2.0 * c_R;
        S_R = u_R + c_R;
        if (z_R + y_R <= z_L) {
            dz_eff = -y_R;
        }
    } else if (dry_R) {
        S_L = u_L - c_L;
        S_R = u_L + 2.0 * c_L;
        if (z_L + y_L <= z_R) {
            dz_eff = y_L;
        }
    } else {
        S_L = (u_L - w_L < u_R - w_R) ? (u_L - w_L) : (u_R - w_R);
        S_R = (u_L + w_L > u_R + w_R) ? (u_L + w_L) : (u_R + w_R);
    }

    // Exact shape-general mean-value bed-slope source term S2_bar
    double A_eq = 0.0;
    const double dy = y_R - y_L;
    if (std::fabs(dy) > 1e-12) {
        A_eq = (P_R - P_L) / (kGravity * dy);
    } else {
        const double A_hyd_L = (A_L < full_area) ? A_L : full_area;
        const double A_hyd_R = (A_R < full_area) ? A_R : full_area;
        A_eq = 0.5 * (A_hyd_L + A_hyd_R);
    }
    const double S2_bar = -kGravity * A_eq * dz_eff;

    // Supercritical left-to-right
    if (S_L >= 0.0) {
        out.f1 = dry_L ? 0.0 : Q_L;
        out.f2_minus = F2_L;
        out.f2_plus = F2_L + S2_bar;
        return out;
    }

    // Supercritical right-to-left
    if (S_R <= 0.0) {
        out.f1 = dry_R ? 0.0 : Q_R;
        out.f2_plus = F2_R;
        out.f2_minus = F2_R - S2_bar;
        return out;
    }

    // Subsonic interface (S_L < 0 < S_R): CFL-stable, well-balanced HLLS split fluxes
    const double inv_denom = 1.0 / (S_R - S_L);
    const double dA = A_R - A_L;
    const double dP_net = (P_R - P_L) - S2_bar;

    double delta_A_eff = 0.0;
    if (dry_L || dry_R) {
        if (std::fabs(dP_net) <= 1e-14 * (P_L + P_R + 1.0)) {
            delta_A_eff = 0.0;
        } else {
            const double c_ref_sq = (c_L > c_R) ? (c_L * c_L) : (c_R * c_R);
            const double delta_A_S = (c_ref_sq > 1e-12) ? (S2_bar / c_ref_sq) : 0.0;
            delta_A_eff = dA - delta_A_S;
        }
    } else {
        double c_stab_sq = (c_L > c_R) ? (c_L * c_L) : (c_R * c_R);
        if (std::fabs(dA) > 1e-14 * full_area) {
            const double secant = (P_R - P_L) / dA;
            if (secant > c_stab_sq) {
                c_stab_sq = secant;
            }
        }
        delta_A_eff = (c_stab_sq > 1e-12) ? (dP_net / c_stab_sq) : 0.0;
    }

    const double qL_eff = dry_L ? 0.0 : Q_L;
    const double qR_eff = dry_R ? 0.0 : Q_R;
    out.f1 = (S_R * qL_eff - S_L * qR_eff + S_L * S_R * delta_A_eff) * inv_denom;

    // Harmonic acoustic-impedance matching on momentum dissipation at mixed-flow interfaces:
    // prevents pressurized acoustic speed `a` from injecting unphysical O(a * dQ) momentum
    // impulses into adjacent free-surface cells while remaining exact in pure regimes.
    double q_diss_coeff = S_L * S_R * inv_denom;
    if (!dry_L && !dry_R && (pL.pressurized != pR.pressurized)) {
        const double w_harm = (w_L * w_R) / (w_L + w_R + 1e-15);
        const double max_diss = -w_harm;
        if (q_diss_coeff < max_diss) {
            q_diss_coeff = max_diss;
        }
    }

    const double f2_hll = (S_R * F2_L - S_L * F2_R) * inv_denom + q_diss_coeff * (qR_eff - qL_eff);
    out.f2_minus = f2_hll + S_L * S2_bar * inv_denom;
    out.f2_plus = f2_hll + S_R * S2_bar * inv_denom;
    return out;
}

/**
 * Convenience wrapper computing primitives on-the-fly (for standalone unit tests / BCs).
 */
ITM_HD inline InterfaceFlux hlls_interface_flux(
    const ConduitGeometry& geom,
    double A_L, double Q_L, double z_L,
    double A_R, double Q_R, double z_R,
    double wave_speed_a,
    double A_dry) {

    const CellPrimitives pL = geom.eval_primitives(A_L, Q_L, wave_speed_a, A_dry);
    const CellPrimitives pR = geom.eval_primitives(A_R, Q_R, wave_speed_a, A_dry);
    return hlls_interface_flux_prim(
        geom.full_area, A_L, Q_L, z_L, pL, A_R, Q_R, z_R, pR, pL.c, pR.c, A_dry);
}

/**
 * TVD Minmod slope limiter for 2nd-order MUSCL reconstruction.
 */
ITM_HD inline double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (std::fabs(a) < std::fabs(b)) ? a : b;
}

}  // namespace itm
