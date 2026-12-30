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
 * TVD Minmod slope limiter for 2nd-order MUSCL reconstruction.
 */
ITM_HD inline double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (std::fabs(a) < std::fabs(b)) ? a : b;
}

/**
 * Fast, precomputed-primitive well-balanced HLLS Riemann flux for unified 1D TPA.
 *
 * Key mathematical properties (shared identically between CPU OpenMP and CUDA GPU):
 *  - Zero geometry inversions in pure free-surface / pure pressurized regimes.
 *  - At mixed-flow pressurization interfaces (pL.pressurized != pR.pressurized) in
 *    ventilated TPA (non-sealed), uses well-balanced Audusse hydrostatic area jump
 *    with harmonic acoustic-impedance diffusion `w_harm = w_L*w_R/(w_L+w_R)`:
 *      * Exact machine-precision Lake-at-Rest (C-property) on sloped pipes of ALL shapes
 *      * Unconditionally explicit CFL-stable (|df1/dA| <= w_harm << a)
 *      * Full physical bore continuity diffusion preventing rigid-roof slam spikes on
 *        wide/steep flat-roof box culverts and short pipes without any ad-hoc damping.
 *  - Exact global mass conservation (f1_minus == f1_plus == f1).
 */
ITM_HD inline InterfaceFlux hlls_interface_flux_prim(
    const ConduitGeometry& geom,
    const CavitationConfig& cav,
    double wave_speed_a,
    double A_L, double Q_L, double z_L, const CellPrimitives& pL,
    double A_R, double Q_R, double z_R, const CellPrimitives& pR,
    double omega_L,
    double omega_R,
    double A_dry) {

    InterfaceFlux out{};
    const double full_area = geom.full_area;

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
    const double qL_eff = dry_L ? 0.0 : Q_L;
    const double qR_eff = dry_R ? 0.0 : Q_R;

    const bool mixed_face = (!dry_L && !dry_R && (pL.pressurized != pR.pressurized));
    const bool ventilated = (cav.model == CavitationModel::NoneVentilated);
    const double w_hi = (w_L > w_R) ? w_L : w_R;
    const double w_lo = (w_L < w_R) ? w_L : w_R;
    const bool ns_buffered = (!dry_L && !dry_R && ventilated && (w_L > 1.05 * c_L || w_R > 1.05 * c_R));

    if (ventilated && (mixed_face || ns_buffered)) {
        // Well-balanced Audusse hydrostatic area jump at z_min = min(z_L, z_R):
        //  - At sloped Lake-at-Rest (free-surface or mixed-flow): H_L == H_R => dA_wb == 0 exact!
        //  - Pressurized states stay strictly pressurized (|dA_wb/dA| == 1.0, zero a^2/c^2 blowup).
        //  - Prevents NS>0 free-surface buffers on steep flat-roof box culverts from amplifying
        //    bed-slope terms by omega/c while delivering full bore cushioning across all shapes.
        const double H_L = y_L + z_L;
        const double H_R = y_R + z_R;
        double dA_wb = 0.0;
        if (std::fabs(H_R - H_L) > 1e-13 * (std::fabs(H_L) + std::fabs(H_R) + 1.0)) {
            const double z_min = (z_L < z_R) ? z_L : z_R;
            const double yL_wb = fmax(0.0, H_L - z_min);
            const double yR_wb = fmax(0.0, H_R - z_min);
            const double AL_wb = geom.area_from_piezometric_depth_cav(yL_wb, wave_speed_a, cav);
            const double AR_wb = geom.area_from_piezometric_depth_cav(yR_wb, wave_speed_a, cav);
            dA_wb = AR_wb - AL_wb;
        }
        const double w_harm = (w_L * w_R) / (w_L + w_R + 1e-15);
        double a_diss = S_L * S_R * inv_denom;
        if (mixed_face || w_hi > 1.5 * w_lo) {
            if (a_diss < -w_harm) a_diss = -w_harm;
        }
        out.f1 = (S_R * qL_eff - S_L * qR_eff) * inv_denom + a_diss * dA_wb;
    } else {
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
        out.f1 = (S_R * qL_eff - S_L * qR_eff + S_L * S_R * delta_A_eff) * inv_denom;
    }

    // Harmonic acoustic-impedance matching on momentum dissipation at mixed-flow / sharp NS interfaces:
    double q_diss_coeff = S_L * S_R * inv_denom;
    if (mixed_face || (ns_buffered && w_hi > 1.5 * w_lo)) {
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
 * Shared well-balanced 2nd-order MUSCL interior interface flux (compiled identically
 * for BOTH CPU OpenMP and CUDA GPU so CPU/GPU parity is guaranteed by construction).
 */
ITM_HD inline InterfaceFlux muscl_interface_flux_prim(
    const ConduitGeometry& geom,
    const CavitationConfig& cav,
    double wave_speed_a,
    const double* A_in,
    const double* Q_in,
    const double* z_bed,
    const CellPrimitives* prim,
    const double* omega,
    int32_t iL,
    int32_t iR,
    int32_t N,
    double A_dry) {

    const bool sealed = (cav.model != CavitationModel::NoneVentilated);
    const bool safe_2nd =
        (iL > 0) && (iR < N - 1) &&
        (A_in[iL - 1] > A_dry) && (A_in[iL] > A_dry) &&
        (A_in[iR] > A_dry) && (A_in[iR + 1] > A_dry) &&
        (prim[iL - 1].pressurized == prim[iL].pressurized) &&
        (prim[iL].pressurized == prim[iR].pressurized) &&
        (prim[iR].pressurized == prim[iR + 1].pressurized);

    if (!safe_2nd) {
        return hlls_interface_flux_prim(
            geom, cav, wave_speed_a,
            A_in[iL], Q_in[iL], z_bed[iL], prim[iL],
            A_in[iR], Q_in[iR], z_bed[iR], prim[iR],
            omega[iL], omega[iR], A_dry);
    }

    const double H_LL = z_bed[iL - 1] + prim[iL - 1].y;
    const double H_L  = z_bed[iL]     + prim[iL].y;
    const double H_R  = z_bed[iR]     + prim[iR].y;
    const double H_RR = z_bed[iR + 1] + prim[iR + 1].y;

    const double dH_L = minmod(H_L - H_LL, H_R - H_L);
    const double dH_R = minmod(H_R - H_L,  H_RR - H_R);
    const double dQ_L = minmod(Q_in[iL] - Q_in[iL - 1], Q_in[iR] - Q_in[iL]);
    const double dQ_R = minmod(Q_in[iR] - Q_in[iL],     Q_in[iR + 1] - Q_in[iR]);

    const double yL_rec = (H_L + 0.5 * dH_L) - z_bed[iL];
    const double yR_rec = (H_R - 0.5 * dH_R) - z_bed[iR];

    if (!sealed && (yL_rec <= 0.0 || yR_rec <= 0.0)) {
        return hlls_interface_flux_prim(
            geom, cav, wave_speed_a,
            A_in[iL], Q_in[iL], z_bed[iL], prim[iL],
            A_in[iR], Q_in[iR], z_bed[iR], prim[iR],
            omega[iL], omega[iR], A_dry);
    }

    const double AL_rec = geom.area_from_piezometric_depth_cav(yL_rec, wave_speed_a, cav);
    const double AR_rec = geom.area_from_piezometric_depth_cav(yR_rec, wave_speed_a, cav);
    const double QL_rec = Q_in[iL] + 0.5 * dQ_L;
    const double QR_rec = Q_in[iR] - 0.5 * dQ_R;

    const CellPrimitives pL_rec = geom.eval_primitives_cav(AL_rec, QL_rec, wave_speed_a, A_dry, cav);
    const CellPrimitives pR_rec = geom.eval_primitives_cav(AR_rec, QR_rec, wave_speed_a, A_dry, cav);
    const double wL_rec = (pL_rec.c > omega[iL]) ? pL_rec.c : omega[iL];
    const double wR_rec = (pR_rec.c > omega[iR]) ? pR_rec.c : omega[iR];

    return hlls_interface_flux_prim(
        geom, cav, wave_speed_a,
        AL_rec, QL_rec, z_bed[iL], pL_rec,
        AR_rec, QR_rec, z_bed[iR], pR_rec,
        wL_rec, wR_rec, A_dry);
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

    const CavitationConfig cav{};
    const CellPrimitives pL = geom.eval_primitives(A_L, Q_L, wave_speed_a, A_dry);
    const CellPrimitives pR = geom.eval_primitives(A_R, Q_R, wave_speed_a, A_dry);
    return hlls_interface_flux_prim(
        geom, cav, wave_speed_a, A_L, Q_L, z_L, pL, A_R, Q_R, z_R, pR, pL.c, pR.c, A_dry);
}

}  // namespace itm
