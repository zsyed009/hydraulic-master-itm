#pragma once

#include "itm/circular_lut.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#ifdef __CUDACC__
#define ITM_HD __host__ __device__
#else
#define ITM_HD
#endif

namespace itm {

inline constexpr double kGravity = 9.80665;
inline constexpr double kPi = 3.14159265358979323846;
inline constexpr int kMaxTabulatedStations = 64;

enum class CavitationModel : int32_t {
    NoneVentilated = 0,  // Open/ventilated TPA: A < Af reverts to free-surface open-channel flow
    BarotropicHEM = 1    // Sealed conduit: sub-atmospheric liquid down to hv, then two-phase vapor cavity
};

struct CavitationConfig {
    CavitationModel model = CavitationModel::NoneVentilated;
    double vapor_head_hv = -10.0;      // Gauge vapor pressure head relative to crown (m), typically -10.0 m
    double cav_wave_speed_ac = 5.0;    // Barotropic two-phase sonic speed in cavitating mixture (m/s)
};

struct CellPrimitives {
    double u = 0.0;             // Velocity Q/A (m/s)
    double y = 0.0;             // Piezometric depth above invert h + hp (m; may be < 0 under vacuum)
    double P = 0.0;             // Pressure force / rho (m^4/s^2; may be < 0 under vacuum)
    double c = 0.0;             // Hyperbolic wave celerity (m/s)
    double Rh = 0.0;            // Hydraulic radius (m)
    double vapor_fraction = 0.0;// Local vapor void fraction alpha_v in [0, 1)
    bool pressurized = false;   // True when single-phase full-bore liquid (A >= Af or A >= A_vap)
};

enum class ShapeType : int32_t {
    Circular = 0,
    Rectangular = 1,
    Trapezoidal = 2,
    Tabulated = 3
};

/**
 * Trivially copyable, GPU-compatible multi-shape conduit geometry descriptor.
 *
 * Supports:
 *  - Circular (diameter D)
 *  - Rectangular / Box (width B, height H)
 *  - Trapezoidal (bottom width B0, height H, side slope m = dx/dy)
 *  - Arbitrary piecewise-linear Tabulated profiles (Egg, Horseshoe, Arch, User polygon)
 *
 * Guarantees exact identity dI1/dh == A(h) and monotone h(A) inversion in fp64.
 */
struct ConduitGeometry {
    ShapeType type = ShapeType::Circular;
    bool closed_top = true;

    // Parametric dimensions
    double param1 = 1.0;  // Circular: D | Rect: B | Trap: B0
    double param2 = 1.0;  // Circular: D | Rect: H | Trap: H
    double param3 = 0.0;  // Trap: side slope m = dx/dy

    // Precomputed full-section scalars
    double height = 1.0;
    double full_area = kPi * 0.25;
    double full_perimeter = kPi;
    double full_hydraulic_radius = 0.25;
    double full_i1 = kPi * 0.125;

    // Fixed-size piecewise-linear table for arbitrary shapes (GPU POD-safe)
    int32_t n_stations = 0;
    double eta[kMaxTabulatedStations] = {};
    double width[kMaxTabulatedStations] = {};
    double cum_area[kMaxTabulatedStations] = {};
    double cum_m1[kMaxTabulatedStations] = {};
    double cum_perim[kMaxTabulatedStations] = {};

    // -------- Factory constructors (host-side) --------

    static ConduitGeometry circular(double diameter) {
        if (diameter <= 0.0) {
            throw std::invalid_argument("Circular diameter must be positive");
        }
        ConduitGeometry g;
        g.type = ShapeType::Circular;
        g.closed_top = true;
        g.param1 = diameter;
        g.param2 = diameter;
        g.height = diameter;
        g.full_area = 0.25 * kPi * diameter * diameter;
        g.full_perimeter = kPi * diameter;
        g.full_hydraulic_radius = 0.25 * diameter;
        g.full_i1 = 0.5 * diameter * g.full_area;
        return g;
    }

    static ConduitGeometry rectangular(double width, double height, bool closed_top = true) {
        if (width <= 0.0 || height <= 0.0) {
            throw std::invalid_argument("Rectangular width and height must be positive");
        }
        ConduitGeometry g;
        g.type = ShapeType::Rectangular;
        g.closed_top = closed_top;
        g.param1 = width;
        g.param2 = height;
        g.height = height;
        g.full_area = width * height;
        g.full_perimeter = closed_top ? (2.0 * (width + height)) : (width + 2.0 * height);
        g.full_hydraulic_radius = g.full_area / g.full_perimeter;
        g.full_i1 = 0.5 * width * height * height;
        return g;
    }

    static ConduitGeometry trapezoidal(
        double bottom_width, double height, double side_slope, bool closed_top = true) {
        if (bottom_width < 0.0 || height <= 0.0 || side_slope < 0.0) {
            throw std::invalid_argument("Invalid trapezoidal dimensions");
        }
        if (bottom_width == 0.0 && side_slope == 0.0) {
            throw std::invalid_argument("Trapezoidal section has zero area");
        }
        ConduitGeometry g;
        g.type = ShapeType::Trapezoidal;
        g.closed_top = closed_top;
        g.param1 = bottom_width;
        g.param2 = height;
        g.param3 = side_slope;
        g.height = height;
        const double top_w = bottom_width + 2.0 * side_slope * height;
        g.full_area = (bottom_width + side_slope * height) * height;
        const double open_p = bottom_width + 2.0 * height * std::sqrt(1.0 + side_slope * side_slope);
        g.full_perimeter = closed_top ? (open_p + top_w) : open_p;
        g.full_hydraulic_radius = g.full_area / g.full_perimeter;
        g.full_i1 = 0.5 * bottom_width * height * height + (1.0 / 3.0) * side_slope * height * height * height;
        return g;
    }

    static ConduitGeometry tabulated(
        const double* stations_eta, const double* stations_width, int32_t count, bool closed_top = true) {
        if (count < 2 || count > kMaxTabulatedStations) {
            throw std::invalid_argument("Tabulated profile station count must be in [2, 64]");
        }
        ConduitGeometry g;
        g.type = ShapeType::Tabulated;
        g.closed_top = closed_top;
        g.n_stations = count;

        for (int32_t i = 0; i < count; ++i) {
            if (stations_width[i] < 0.0) {
                throw std::invalid_argument("Tabulated widths must be non-negative");
            }
            if (i > 0 && stations_eta[i] <= stations_eta[i - 1]) {
                throw std::invalid_argument("Tabulated elevations must be strictly increasing");
            }
            g.eta[i] = stations_eta[i] - stations_eta[0];
            g.width[i] = stations_width[i];
        }

        g.cum_area[0] = 0.0;
        g.cum_m1[0] = 0.0;
        g.cum_perim[0] = g.width[0];

        for (int32_t k = 0; k < count - 1; ++k) {
            const double d = g.eta[k + 1] - g.eta[k];
            const double b0 = g.width[k];
            const double b1 = g.width[k + 1];
            const double s = (b1 - b0) / d;
            const double dA = b0 * d + 0.5 * s * d * d;
            const double dM1 = (g.eta[k] * b0) * d
                             + 0.5 * (b0 + g.eta[k] * s) * d * d
                             + (1.0 / 3.0) * s * d * d * d;
            const double half_dw = 0.5 * (b1 - b0);
            const double dP = 2.0 * std::sqrt(d * d + half_dw * half_dw);

            g.cum_area[k + 1] = g.cum_area[k] + dA;
            g.cum_m1[k + 1] = g.cum_m1[k] + dM1;
            g.cum_perim[k + 1] = g.cum_perim[k] + dP;
        }

        g.height = g.eta[count - 1];
        g.full_area = g.cum_area[count - 1];
        if (g.full_area <= 0.0) {
            throw std::invalid_argument("Tabulated profile must have positive full area");
        }
        g.full_perimeter = g.cum_perim[count - 1] + (closed_top ? g.width[count - 1] : 0.0);
        g.full_hydraulic_radius = g.full_area / g.full_perimeter;
        g.full_i1 = g.height * g.full_area - g.cum_m1[count - 1];
        return g;
    }

    /**
     * Exact standard municipal Egg-shaped sewer profile (DIN 4263 / EPA-SWMM xsect.c):
     *   - Total height H, max width W = 2H/3
     *   - Upper crown semicircle: center (0, 2H/3), radius r = H/3  for y in [2H/3, H]
     *   - Side arcs: center (+-2H/3, 2H/3), radius R = H            for y in [H/15, 2H/3]
     *   - Invert arc: center (0, H/6), radius r_b = H/6             for y in [0, H/15]
     * Exact full area = 0.5105 * H^2 (matches EPA-SWMM xsect.c to <0.1%).
     */
    static ConduitGeometry egg_shaped(double total_height, int32_t n_stations = 64) {
        if (total_height <= 0.0) {
            throw std::invalid_argument("Egg-shaped height must be positive");
        }
        n_stations = std::clamp(n_stations, 16, kMaxTabulatedStations);
        double e[kMaxTabulatedStations];
        double w[kMaxTabulatedStations];
        const double H = total_height;
        const double r_top = H / 3.0;
        const double r_bot = H / 6.0;
        const double y_tan = H / 15.0;       // Exact 3-4-5 tangent knot between invert & side arcs
        const double y_mid = 2.0 * H / 3.0;  // Springing line between side arcs & top semicircle

        auto eval_egg_width = [&](double y) -> double {
            if (y <= 0.0 || y >= H) return 0.0;
            if (y >= y_mid) {
                const double dy = y - y_mid;
                return 2.0 * std::sqrt(std::max(0.0, r_top * r_top - dy * dy));
            }
            if (y >= y_tan) {
                const double dy = y - y_mid;
                return 2.0 * std::max(0.0, std::sqrt(std::max(0.0, H * H - dy * dy)) - y_mid);
            }
            const double dy = y - r_bot;
            return 2.0 * std::sqrt(std::max(0.0, r_bot * r_bot - dy * dy));
        };

        // Concentrate stations cleanly with exact knots at y_tan and y_mid
        const int32_t n1 = std::max(4, n_stations / 8);          // [0, y_tan]
        const int32_t n2 = std::max(8, (n_stations * 5) / 10);   // (y_tan, y_mid]
        const int32_t n3 = n_stations - 1 - n1 - n2;             // (y_mid, H]
        int32_t idx = 0;
        for (int32_t k = 0; k <= n1; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(n1);
            e[idx] = y_tan * (t * t);  // quadratic clustering near invert curvature
            w[idx] = eval_egg_width(e[idx]);
            ++idx;
        }
        for (int32_t k = 1; k <= n2; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(n2);
            e[idx] = y_tan + (y_mid - y_tan) * t;
            w[idx] = eval_egg_width(e[idx]);
            ++idx;
        }
        for (int32_t k = 1; k <= n3; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(n3);
            // Cosine clustering toward crown y = H for smooth top closure
            const double s = std::sin(0.5 * kPi * t);
            e[idx] = y_mid + (H - y_mid) * s;
            w[idx] = (k == n3) ? 0.0 : eval_egg_width(e[idx]);
            ++idx;
        }
        e[idx - 1] = H;
        w[idx - 1] = 0.0;
        return tabulated(e, w, idx, true);
    }

    /**
     * Exact standard USBR / EPA-SWMM Horseshoe tunnel profile (height = width = D):
     *   - Top crown semicircle: center (0, D/2), radius D/2        for y in [D/2, D]
     *   - Side arcs: center (+-D/2, D/2), radius D                 for y in [y_b, D/2]
     *   - Bottom invert arc: center (0, D), radius D               for y in [0, y_b]
     *   - Exact intersection knot y_b = D * (3 - sqrt(7)) / 4 ≈ 0.088562 * D
     * Exact full area = 0.8293 * D^2 (matches EPA-SWMM xsect.c to <0.1%).
     */
    static ConduitGeometry horseshoe(double diameter, int32_t n_stations = 64) {
        if (diameter <= 0.0) {
            throw std::invalid_argument("Horseshoe diameter must be positive");
        }
        n_stations = std::clamp(n_stations, 16, kMaxTabulatedStations);
        double e[kMaxTabulatedStations];
        double w[kMaxTabulatedStations];
        const double D = diameter;
        const double R = 0.5 * D;
        const double y_b = D * (3.0 - std::sqrt(7.0)) * 0.25;

        auto eval_hs_width = [&](double y) -> double {
            if (y <= 0.0 || y >= D) return 0.0;
            if (y >= R) {
                const double dy = y - R;
                return 2.0 * std::sqrt(std::max(0.0, R * R - dy * dy));
            }
            if (y >= y_b) {
                const double dy = y - R;
                return 2.0 * std::max(0.0, std::sqrt(std::max(0.0, D * D - dy * dy)) - R);
            }
            const double dy = D - y;
            return 2.0 * std::sqrt(std::max(0.0, D * D - dy * dy));
        };

        const int32_t n1 = std::max(4, n_stations / 6);          // [0, y_b]
        const int32_t n2 = std::max(8, (n_stations * 4) / 10);   // (y_b, D/2]
        const int32_t n3 = n_stations - 1 - n1 - n2;             // (D/2, D]
        int32_t idx = 0;
        for (int32_t k = 0; k <= n1; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(n1);
            e[idx] = y_b * (t * t);
            w[idx] = eval_hs_width(e[idx]);
            ++idx;
        }
        for (int32_t k = 1; k <= n2; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(n2);
            e[idx] = y_b + (R - y_b) * t;
            w[idx] = eval_hs_width(e[idx]);
            ++idx;
        }
        for (int32_t k = 1; k <= n3; ++k) {
            const double t = static_cast<double>(k) / static_cast<double>(n3);
            const double s = std::sin(0.5 * kPi * t);
            e[idx] = R + (D - R) * s;
            w[idx] = (k == n3) ? 0.0 : eval_hs_width(e[idx]);
            ++idx;
        }
        e[idx - 1] = D;
        w[idx - 1] = 0.0;
        return tabulated(e, w, idx, true);
    }

    // -------- Device/Host Geometry Evaluations --------

    ITM_HD double area_from_depth(double h) const {
        if (h <= 0.0) return 0.0;
        if (h >= height) return full_area;

        switch (type) {
            case ShapeType::Circular: {
                const double D = param1;
                const double cos_half = std::clamp(1.0 - 2.0 * h / D, -1.0, 1.0);
                const double theta = 2.0 * std::acos(cos_half);
                return 0.125 * D * D * (theta - std::sin(theta));
            }
            case ShapeType::Rectangular:
                return param1 * h;
            case ShapeType::Trapezoidal:
                return (param1 + param3 * h) * h;
            case ShapeType::Tabulated: {
                const int32_t k = find_station_by_eta(h);
                const double d = h - eta[k];
                const double span = eta[k + 1] - eta[k];
                const double s = (width[k + 1] - width[k]) / span;
                return cum_area[k] + width[k] * d + 0.5 * s * d * d;
            }
        }
        return 0.0;
    }

    ITM_HD double depth_from_area(double A) const {
        if (A <= 0.0) return 0.0;
        if (A >= full_area) return height;

        switch (type) {
            case ShapeType::Circular: {
                const double D = param1;
                const double tau = 8.0 * A / (D * D);  // in (0, 2*pi)
                if (tau <= kPi) {
                    const double th = detail::solve_circular_theta_half(tau);
                    const double sh = std::sin(0.5 * th);
                    const double ch = std::cos(0.5 * th);
                    return 0.5 * D * (sh * sh) / (1.0 + ch);
                } else {
                    const double th_c = detail::solve_circular_theta_half(2.0 * kPi - tau);
                    const double sh = std::sin(0.5 * th_c);
                    const double ch = std::cos(0.5 * th_c);
                    return D * (1.0 - 0.5 * (sh * sh) / (1.0 + ch));
                }
            }
            case ShapeType::Rectangular:
                return A / param1;
            case ShapeType::Trapezoidal: {
                const double b0 = param1;
                const double m = param3;
                if (m < 1e-14) return A / b0;
                const double disc = std::max(0.0, b0 * b0 + 4.0 * m * A);
                return (2.0 * A) / (b0 + std::sqrt(disc));
            }
            case ShapeType::Tabulated: {
                const int32_t k = find_station_by_area(A);
                const double dA = A - cum_area[k];
                const double span = eta[k + 1] - eta[k];
                const double b0 = width[k];
                const double b1 = width[k + 1];
                const double s = (b1 - b0) / span;
                double d = 0.0;
                if (std::fabs(s) < 1e-14) {
                    d = dA / std::max(b0, 1e-15);
                } else {
                    const double disc = std::max(0.0, b0 * b0 + 2.0 * s * dA);
                    const double denom = b0 + std::sqrt(disc);
                    d = (denom > 1e-15) ? ((2.0 * dA) / denom) : 0.0;
                }
                return eta[k] + std::clamp(d, 0.0, span);
            }
        }
        return 0.0;
    }

    ITM_HD double top_width(double h) const {
        if (h <= 0.0) {
            return (type == ShapeType::Rectangular) ? param1
                 : (type == ShapeType::Trapezoidal) ? param1
                 : (type == ShapeType::Tabulated) ? width[0]
                 : 0.0;
        }
        if (h >= height) {
            if (closed_top) return 0.0;
            return (type == ShapeType::Rectangular) ? param1
                 : (type == ShapeType::Trapezoidal) ? (param1 + 2.0 * param3 * height)
                 : (type == ShapeType::Tabulated) ? width[n_stations - 1]
                 : 0.0;
        }

        switch (type) {
            case ShapeType::Circular: {
                const double D = param1;
                const double val = std::max(0.0, h * (D - h));
                return 2.0 * std::sqrt(val);
            }
            case ShapeType::Rectangular:
                return param1;
            case ShapeType::Trapezoidal:
                return param1 + 2.0 * param3 * h;
            case ShapeType::Tabulated: {
                const int32_t k = find_station_by_eta(h);
                const double t = (h - eta[k]) / (eta[k + 1] - eta[k]);
                return width[k] + t * (width[k + 1] - width[k]);
            }
        }
        return 0.0;
    }

    ITM_HD double wetted_perimeter(double h) const {
        if (h <= 0.0) return 0.0;
        if (h >= height) return full_perimeter;

        switch (type) {
            case ShapeType::Circular: {
                const double D = param1;
                const double cos_half = std::clamp(1.0 - 2.0 * h / D, -1.0, 1.0);
                const double theta = 2.0 * std::acos(cos_half);
                return 0.5 * D * theta;
            }
            case ShapeType::Rectangular:
                return param1 + 2.0 * h;
            case ShapeType::Trapezoidal:
                return param1 + 2.0 * h * std::sqrt(1.0 + param3 * param3);
            case ShapeType::Tabulated: {
                const int32_t k = find_station_by_eta(h);
                const double d = h - eta[k];
                const double span = eta[k + 1] - eta[k];
                const double half_dw = 0.5 * (width[k + 1] - width[k]) * (d / span);
                return cum_perim[k] + 2.0 * std::sqrt(d * d + half_dw * half_dw);
            }
        }
        return 0.0;
    }

    ITM_HD double hydraulic_radius(double A) const {
        if (A <= 1e-14) return 0.0;
        if (A >= full_area) return full_hydraulic_radius;
        const double h = depth_from_area(A);
        const double P = wetted_perimeter(h);
        return (P > 1e-14) ? (A / P) : 0.0;
    }

    /**
     * Exact hydrostatic first-moment integral I1(h) = integral_0^h (h - eta) * b(eta) d_eta.
     * Satisfies dI1/dh == A(h) identically.
     */
    ITM_HD double i1_from_depth(double h) const {
        if (h <= 0.0) return 0.0;
        if (h >= height) return full_i1;

        switch (type) {
            case ShapeType::Circular: {
                const double D = param1;
                const double cos_half = std::clamp(1.0 - 2.0 * h / D, -1.0, 1.0);
                const double theta = 2.0 * std::acos(cos_half);
                const double sin_half = std::sin(0.5 * theta);
                const double A = 0.125 * D * D * (theta - std::sin(theta));
                return (h - 0.5 * D) * A + (D * D * D / 12.0) * sin_half * sin_half * sin_half;
            }
            case ShapeType::Rectangular:
                return 0.5 * param1 * h * h;
            case ShapeType::Trapezoidal:
                return 0.5 * param1 * h * h + (1.0 / 3.0) * param3 * h * h * h;
            case ShapeType::Tabulated: {
                const int32_t k = find_station_by_eta(h);
                const double d = h - eta[k];
                const double span = eta[k + 1] - eta[k];
                const double b0 = width[k];
                const double s = (width[k + 1] - b0) / span;
                const double A = cum_area[k] + b0 * d + 0.5 * s * d * d;
                const double M1 = cum_m1[k]
                                + (eta[k] * b0) * d
                                + 0.5 * (b0 + eta[k] * s) * d * d
                                + (1.0 / 3.0) * s * d * d * d;
                return h * A - M1;
            }
        }
        return 0.0;
    }

    // -------- Unified TPA Pressure, Piezometric Depth & Wave Speed --------

    ITM_HD double piezometric_depth(double A, double wave_speed_a) const {
        if (A <= 0.0) return 0.0;
        if (A <= full_area) return depth_from_area(A);
        const double hp = (wave_speed_a * wave_speed_a / kGravity) * ((A - full_area) / full_area);
        return height + hp;
    }

    ITM_HD double area_from_piezometric_depth(double y, double wave_speed_a) const {
        if (y <= 0.0) return 0.0;
        if (y <= height) return area_from_depth(y);
        const double hp = y - height;
        return full_area * (1.0 + (kGravity * hp) / (wave_speed_a * wave_speed_a));
    }

    /**
     * Total TPA pressure force divided by density: P(A)/rho = g*I1(h) + g*Af*hp.
     */
    ITM_HD double pressure_force_over_rho(double A, double wave_speed_a) const {
        if (A <= 0.0) return 0.0;
        if (A <= full_area) {
            const double h = depth_from_area(A);
            return kGravity * i1_from_depth(h);
        }
        return kGravity * full_i1 + wave_speed_a * wave_speed_a * (A - full_area);
    }

    /**
     * Local hyperbolic wave celerity c(A) with acoustic crown regularization.
     */
    ITM_HD double wave_celerity(double A, double wave_speed_a) const {
        if (A <= 1e-14) return 0.0;
        if (A >= full_area) return wave_speed_a;
        const double h = depth_from_area(A);
        const double T = top_width(h);
        const double T_min = 1e-9 * std::sqrt(full_area);
        const double c_grav = std::sqrt(kGravity * A / std::max(T, T_min));
        return (c_grav < wave_speed_a) ? c_grav : wave_speed_a;
    }

    /**
     * Fused single-pass primitive state evaluator.
     * Computes (u, y, P, c, Rh, pressurized) with ONE geometry inversion per cell
     * (zero redundant acos/Newton/binary-search calls on CPU or GPU).
     */
    ITM_HD CellPrimitives eval_primitives(
        double A, double Q, double wave_speed_a, double A_dry) const {

        CellPrimitives p{};
        if (A <= A_dry) {
            return p;
        }
        p.u = Q / A;

        if (A >= full_area) {
            const double dA = A - full_area;
            const double a2 = wave_speed_a * wave_speed_a;
            const double hp = (a2 / kGravity) * (dA / full_area);
            p.y = height + hp;
            p.P = kGravity * full_i1 + a2 * dA;
            p.c = wave_speed_a;
            p.Rh = full_hydraulic_radius;
            p.pressurized = true;
            return p;
        }

        const double T_min = 1e-9 * std::sqrt(full_area);
        double h = 0.0;
        double T = 0.0;
        double Pw = 0.0;
        double I1 = 0.0;

        switch (type) {
            case ShapeType::Circular: {
                const double D = param1;
                const double tau = 8.0 * A / (D * D);
                double theta = 0.0;
                double sh = 0.0;
                if (tau <= kPi) {
                    theta = detail::solve_circular_theta_half(tau);
                    sh = std::sin(0.5 * theta);
                    const double ch = std::cos(0.5 * theta);
                    h = 0.5 * D * (sh * sh) / (1.0 + ch);
                } else {
                    const double th_c = detail::solve_circular_theta_half(2.0 * kPi - tau);
                    theta = 2.0 * kPi - th_c;
                    sh = std::sin(0.5 * th_c);
                    const double ch = std::cos(0.5 * th_c);
                    h = D * (1.0 - 0.5 * (sh * sh) / (1.0 + ch));
                }
                T = D * sh;
                Pw = 0.5 * D * theta;
                I1 = (h - 0.5 * D) * A + (D * D * D / 12.0) * sh * sh * sh;
                break;
            }
            case ShapeType::Rectangular: {
                const double B = param1;
                h = A / B;
                T = B;
                Pw = B + 2.0 * h;
                I1 = 0.5 * B * h * h;
                break;
            }
            case ShapeType::Trapezoidal: {
                const double b0 = param1;
                const double m = param3;
                if (m < 1e-14) {
                    h = A / b0;
                } else {
                    const double disc = std::max(0.0, b0 * b0 + 4.0 * m * A);
                    h = (2.0 * A) / (b0 + std::sqrt(disc));
                }
                T = b0 + 2.0 * m * h;
                Pw = b0 + 2.0 * h * std::sqrt(1.0 + m * m);
                I1 = 0.5 * b0 * h * h + (1.0 / 3.0) * m * h * h * h;
                break;
            }
            case ShapeType::Tabulated: {
                const int32_t k = find_station_by_area(A);
                const double dA = A - cum_area[k];
                const double span = eta[k + 1] - eta[k];
                const double b0 = width[k];
                const double b1 = width[k + 1];
                const double s = (b1 - b0) / span;
                double d = 0.0;
                if (std::fabs(s) < 1e-14) {
                    d = dA / std::max(b0, 1e-15);
                } else {
                    const double disc = std::max(0.0, b0 * b0 + 2.0 * s * dA);
                    const double denom = b0 + std::sqrt(disc);
                    d = (denom > 1e-15) ? ((2.0 * dA) / denom) : 0.0;
                }
                d = std::clamp(d, 0.0, span);
                h = eta[k] + d;
                T = b0 + s * d;
                const double half_dw = 0.5 * (b1 - b0) * (d / span);
                Pw = cum_perim[k] + 2.0 * std::sqrt(d * d + half_dw * half_dw);
                const double M1 = cum_m1[k]
                                + (eta[k] * b0) * d
                                + 0.5 * (b0 + eta[k] * s) * d * d
                                + (1.0 / 3.0) * s * d * d * d;
                I1 = h * A - M1;
                break;
            }
        }

        p.y = h;
        p.P = kGravity * I1;
        const double c_grav = std::sqrt(kGravity * A / std::max(T, T_min));
        p.c = (c_grav < wave_speed_a) ? c_grav : wave_speed_a;
        p.Rh = (Pw > 1e-14) ? (A / Pw) : 0.0;
        p.vapor_fraction = 0.0;
        p.pressurized = false;
        return p;
    }

    // -------- Sealed Pipeline & Barotropic HEM Cavitation Extensions --------

    ITM_HD double vapor_threshold_area(double wave_speed_a, const CavitationConfig& cav) const {
        if (cav.model == CavitationModel::NoneVentilated) {
            return full_area;
        }
        const double a2 = wave_speed_a * wave_speed_a;
        const double frac = 1.0 + (kGravity * cav.vapor_head_hv) / a2;
        return full_area * ((frac > 0.1) ? frac : 0.1);
    }

    ITM_HD double piezometric_depth_cav(
        double A, double wave_speed_a, const CavitationConfig& cav) const {
        if (cav.model == CavitationModel::NoneVentilated) {
            return piezometric_depth(A, wave_speed_a);
        }
        if (A <= 0.0) return height + cav.vapor_head_hv;
        const double A_vap = vapor_threshold_area(wave_speed_a, cav);
        if (A >= A_vap) {
            const double hp = (wave_speed_a * wave_speed_a / kGravity) * ((A - full_area) / full_area);
            return height + hp;
        }
        const double ac2 = cav.cav_wave_speed_ac * cav.cav_wave_speed_ac;
        const double hp = cav.vapor_head_hv + (ac2 / kGravity) * ((A - A_vap) / full_area);
        return height + hp;
    }

    ITM_HD double area_from_piezometric_depth_cav(
        double y, double wave_speed_a, const CavitationConfig& cav) const {
        if (cav.model == CavitationModel::NoneVentilated) {
            return area_from_piezometric_depth(y, wave_speed_a);
        }
        const double hp = y - height;
        const double A_vap = vapor_threshold_area(wave_speed_a, cav);
        if (hp >= cav.vapor_head_hv) {
            return full_area * (1.0 + (kGravity * hp) / (wave_speed_a * wave_speed_a));
        }
        const double ac2 = cav.cav_wave_speed_ac * cav.cav_wave_speed_ac;
        const double A = A_vap + full_area * (kGravity * (hp - cav.vapor_head_hv)) / ac2;
        return (A > 1e-12 * full_area) ? A : (1e-12 * full_area);
    }

    ITM_HD double pressure_force_over_rho_cav(
        double A, double wave_speed_a, const CavitationConfig& cav) const {
        if (cav.model == CavitationModel::NoneVentilated) {
            return pressure_force_over_rho(A, wave_speed_a);
        }
        const double A_vap = vapor_threshold_area(wave_speed_a, cav);
        if (A >= A_vap) {
            return kGravity * full_i1 + wave_speed_a * wave_speed_a * (A - full_area);
        }
        const double ac2 = cav.cav_wave_speed_ac * cav.cav_wave_speed_ac;
        return kGravity * full_i1 + kGravity * full_area * cav.vapor_head_hv + ac2 * (A - A_vap);
    }

    ITM_HD CellPrimitives eval_primitives_cav(
        double A, double Q, double wave_speed_a, double A_dry, const CavitationConfig& cav) const {
        if (cav.model == CavitationModel::NoneVentilated) {
            return eval_primitives(A, Q, wave_speed_a, A_dry);
        }

        CellPrimitives p{};
        if (A <= A_dry) {
            return p;
        }
        p.u = Q / A;
        p.Rh = full_hydraulic_radius;

        const double A_vap = vapor_threshold_area(wave_speed_a, cav);
        if (A >= A_vap) {
            const double dA = A - full_area;
            const double a2 = wave_speed_a * wave_speed_a;
            const double hp = (a2 / kGravity) * (dA / full_area);
            p.y = height + hp;
            p.P = kGravity * full_i1 + a2 * dA;
            p.c = wave_speed_a;
            p.vapor_fraction = 0.0;
            p.pressurized = true;
            return p;
        }

        // Two-phase barotropic vaporous cavitation / column separation regime (A < A_vap)
        const double dA_cav = A - A_vap;  // negative
        const double ac2 = cav.cav_wave_speed_ac * cav.cav_wave_speed_ac;
        const double hp = cav.vapor_head_hv + (ac2 / kGravity) * (dA_cav / full_area);
        p.y = height + hp;
        p.P = kGravity * full_i1 + kGravity * full_area * cav.vapor_head_hv + ac2 * dA_cav;
        p.c = cav.cav_wave_speed_ac;
        p.vapor_fraction = (A_vap - A) / full_area;
        p.pressurized = false;
        return p;
    }

private:
    ITM_HD int32_t find_station_by_eta(double h) const {
        int32_t lo = 0;
        int32_t hi = n_stations - 2;
        while (lo < hi) {
            const int32_t mid = (lo + hi + 1) / 2;
            if (eta[mid] <= h) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }

    ITM_HD int32_t find_station_by_area(double A) const {
        int32_t lo = 0;
        int32_t hi = n_stations - 2;
        while (lo < hi) {
            const int32_t mid = (lo + hi + 1) / 2;
            if (cum_area[mid] <= A) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }
};

}  // namespace itm
