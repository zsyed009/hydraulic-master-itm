#pragma once

#include "itm/geometry.hpp"

#include <algorithm>
#include <cmath>

namespace itm {

struct InterfaceFlux {
    double f1 = 0.0;       // Continuity flux (identical for left & right cells -> exact mass conservation)
    double f2_minus = 0.0; // Momentum flux entering left cell's right face
    double f2_plus = 0.0;  // Momentum flux entering right cell's left face
};

/**
 * Well-balanced HLLS (Harten-Lax-Leer with Source term) Riemann flux for the unified
 * 1D Two-Component Pressure Approach (TPA) across arbitrary conduit shapes.
 *
 * Properties:
 *  - Exact global mass conservation (f1 is single-valued across interface)
 *  - Exact C-property (lake-at-rest stationarity) on sloped pipes for ALL conduit shapes
 *    and across free-surface, mixed, and pressurized regimes
 *  - Exact wet-dry shore stationarity when water elevation lies below adjacent dry invert
 *  - Identical code path on CPU (OpenMP) and NVIDIA GPU (CUDA)
 */
ITM_HD inline InterfaceFlux hlls_interface_flux(
    const ConduitGeometry& geom,
    double A_L, double Q_L, double z_L,
    double A_R, double Q_R, double z_R,
    double wave_speed_a,
    double A_dry) {

    InterfaceFlux out{};

    const bool dry_L = (A_L <= A_dry);
    const bool dry_R = (A_R <= A_dry);
    if (dry_L && dry_R) {
        return out;
    }

    const double u_L = dry_L ? 0.0 : (Q_L / A_L);
    const double u_R = dry_R ? 0.0 : (Q_R / A_R);
    const double c_L = dry_L ? 0.0 : geom.wave_celerity(A_L, wave_speed_a);
    const double c_R = dry_R ? 0.0 : geom.wave_celerity(A_R, wave_speed_a);

    const double y_L = dry_L ? 0.0 : geom.piezometric_depth(A_L, wave_speed_a);
    const double y_R = dry_R ? 0.0 : geom.piezometric_depth(A_R, wave_speed_a);

    const double P_L = dry_L ? 0.0 : geom.pressure_force_over_rho(A_L, wave_speed_a);
    const double P_R = dry_R ? 0.0 : geom.pressure_force_over_rho(A_R, wave_speed_a);

    const double F2_L = dry_L ? 0.0 : (Q_L * u_L + P_L);
    const double F2_R = dry_R ? 0.0 : (Q_R * u_R + P_R);

    const double dz = z_R - z_L;
    double dz_eff = dz;

    // Wave speed estimates (Toro dry-bed rarefaction bounds + Davis wet-wet bounds)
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
        S_L = (u_L - c_L < u_R - c_R) ? (u_L - c_L) : (u_R - c_R);
        S_R = (u_L + c_L > u_R + c_R) ? (u_L + c_L) : (u_R + c_R);
    }

    // Exact shape-general mean-value bed-slope source term S2_bar
    double A_eq = 0.0;
    const double dy = y_R - y_L;
    if (std::fabs(dy) > 1e-12) {
        A_eq = (P_R - P_L) / (kGravity * dy);
    } else {
        const double A_hyd_L = (A_L < geom.full_area) ? A_L : geom.full_area;
        const double A_hyd_R = (A_R < geom.full_area) ? A_R : geom.full_area;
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
        // Exact wet-dry shore rest when dP_net == 0; standard HLL dry-bed dissipation when dynamic
        if (std::fabs(dP_net) <= 1e-14 * (P_L + P_R + 1.0)) {
            delta_A_eff = 0.0;
        } else {
            double c_ref_sq = (c_L > c_R) ? (c_L * c_L) : (c_R * c_R);
            const double delta_A_S = (c_ref_sq > 1e-12) ? (S2_bar / c_ref_sq) : 0.0;
            delta_A_eff = dA - delta_A_S;
        }
    } else {
        double c_stab_sq = (c_L > c_R) ? (c_L * c_L) : (c_R * c_R);
        if (std::fabs(dA) > 1e-12) {
            const double secant = (P_R - P_L) / dA;
            if (secant > c_stab_sq) {
                c_stab_sq = secant;
            }
        }
        delta_A_eff = (c_stab_sq > 1e-12) ? (dP_net / c_stab_sq) : 0.0;
    }

    out.f1 = (S_R * (dry_L ? 0.0 : Q_L) - S_L * (dry_R ? 0.0 : Q_R)
            + S_L * S_R * delta_A_eff) * inv_denom;

    const double f2_hll = (S_R * F2_L - S_L * F2_R + S_L * S_R * ((dry_R ? 0.0 : Q_R) - (dry_L ? 0.0 : Q_L))) * inv_denom;
    out.f2_minus = f2_hll + S_L * S2_bar * inv_denom;
    out.f2_plus = f2_hll + S_R * S2_bar * inv_denom;
    return out;
}

}  // namespace itm
