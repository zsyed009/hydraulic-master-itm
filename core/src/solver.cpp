#include "itm/solver.hpp"
#include "itm/hlls_kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace itm {

PipeSolver::PipeSolver(const PipeConfig& config) : config_(config) {
    if (config_.length <= 0.0) {
        throw std::invalid_argument("Pipe length must be positive");
    }
    if (config_.num_cells < 2) {
        throw std::invalid_argument("Pipe num_cells must be >= 2");
    }
    if (config_.wave_speed_a <= 0.0) {
        throw std::invalid_argument("Wave speed a must be positive");
    }
    if (config_.cfl <= 0.0 || config_.cfl >= 1.0) {
        throw std::invalid_argument("CFL must lie in (0, 1)");
    }
    if (config_.spatial_order != 1 && config_.spatial_order != 2) {
        throw std::invalid_argument("spatial_order must be 1 or 2");
    }

    const int32_t N = config_.num_cells;
    dx_ = config_.length / static_cast<double>(N);

    state_.x.resize(N);
    state_.z_bed.resize(N);
    state_.A.assign(N, 0.0);
    state_.Q.assign(N, 0.0);

    prim_.resize(N);
    omega_.resize(N);
    A_stage1_.resize(N);
    Q_stage1_.resize(N);
    A_next_.resize(N);
    Q_next_.resize(N);
    f1_.resize(N + 1);
    f2_minus_.resize(N + 1);
    f2_plus_.resize(N + 1);

    const double z_start = (config_.slope >= 0.0) ? (config_.slope * config_.length) : 0.0;
    for (int32_t i = 0; i < N; ++i) {
        state_.x[i] = (static_cast<double>(i) + 0.5) * dx_;
        state_.z_bed[i] = z_start - config_.slope * state_.x[i];
    }
}

void PipeSolver::set_spatial_order(int32_t order) {
    if (order != 1 && order != 2) {
        throw std::invalid_argument("spatial_order must be 1 or 2");
    }
    config_.spatial_order = order;
}

void PipeSolver::initialize_uniform(double piezometric_depth, double discharge) {
    const double A0 = config_.geometry.area_from_piezometric_depth(piezometric_depth, config_.wave_speed_a);
    std::fill(state_.A.begin(), state_.A.end(), A0);
    std::fill(state_.Q.begin(), state_.Q.end(), discharge);
    state_.time = 0.0;
    state_.step_count = 0;
    initial_volume_ = total_water_volume();
    cumulative_net_inflow_ = 0.0;
}

void PipeSolver::initialize_lake_at_rest(double water_surface_elevation) {
    const int32_t N = config_.num_cells;
    for (int32_t i = 0; i < N; ++i) {
        const double y = std::max(0.0, water_surface_elevation - state_.z_bed[i]);
        state_.A[i] = config_.geometry.area_from_piezometric_depth(y, config_.wave_speed_a);
        state_.Q[i] = 0.0;
    }
    state_.time = 0.0;
    state_.step_count = 0;
    initial_volume_ = total_water_volume();
    cumulative_net_inflow_ = 0.0;
}

void PipeSolver::initialize_custom(const std::vector<double>& A_init, const std::vector<double>& Q_init) {
    if (static_cast<int32_t>(A_init.size()) != config_.num_cells ||
        static_cast<int32_t>(Q_init.size()) != config_.num_cells) {
        throw std::invalid_argument("Initial state arrays must match num_cells");
    }
    state_.A = A_init;
    state_.Q = Q_init;
    state_.time = 0.0;
    state_.step_count = 0;
    initial_volume_ = total_water_volume();
    cumulative_net_inflow_ = 0.0;
}

void PipeSolver::compute_ghost_state(
    const BoundaryCondition& bc,
    double A_int, double Q_int, double z_int, double z_ghost,
    double& A_ghost, double& Q_ghost) const {

    switch (bc.type) {
        case BoundaryType::Transmissive:
            A_ghost = A_int;
            Q_ghost = Q_int;
            break;
        case BoundaryType::ReflectiveWall: {
            const double y_int = config_.geometry.piezometric_depth(A_int, config_.wave_speed_a);
            const double y_ghost = std::max(0.0, y_int + (z_int - z_ghost));
            A_ghost = config_.geometry.area_from_piezometric_depth(y_ghost, config_.wave_speed_a);
            Q_ghost = -Q_int;
            break;
        }
        case BoundaryType::ConstantDepth:
            A_ghost = config_.geometry.area_from_piezometric_depth(
                std::max(0.0, bc.value), config_.wave_speed_a);
            Q_ghost = Q_int;
            break;
        case BoundaryType::ConstantDischarge:
            A_ghost = A_int;
            Q_ghost = bc.value;
            break;
    }
}

double PipeSolver::evaluate_primitives_and_max_speed(
    const std::vector<double>& A_in,
    const std::vector<double>& Q_in,
    double& A_gL, double& Q_gL, CellPrimitives& p_gL,
    double& A_gR, double& Q_gR, CellPrimitives& p_gR) {

    const int32_t N = config_.num_cells;
    const auto& geom = config_.geometry;
    const double a = config_.wave_speed_a;
    const double A_dry = config_.dry_area_eps;

    // 1. Fused single-pass evaluation of cell primitives + global max wave speed
    double max_speed = 1e-6;
    int32_t any_press = 0;
    int32_t any_free = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(max : max_speed) reduction(| : any_press, any_free) if (N >= 1024)
#endif
    for (int32_t i = 0; i < N; ++i) {
        const CellPrimitives p = geom.eval_primitives(A_in[i], Q_in[i], a, A_dry);
        prim_[i] = p;
        omega_[i] = p.c;
        if (p.pressurized) {
            any_press = 1;
        } else if (A_in[i] > A_dry) {
            any_free = 1;
        }
        const double sp = std::fabs(p.u) + p.c;
        if (sp > max_speed) {
            max_speed = sp;
        }
    }

    // 2. Boundary ghost states (MUST be included in CFL max_speed so pressurized BCs
    //    cannot trigger CFL >> 1 over-pressurization spikes on step 1!)
    const double z_gL = state_.z_bed[0] + config_.slope * dx_;
    const double z_gR = state_.z_bed[N - 1] - config_.slope * dx_;
    compute_ghost_state(config_.left_bc, A_in[0], Q_in[0], state_.z_bed[0], z_gL, A_gL, Q_gL);
    compute_ghost_state(config_.right_bc, A_in[N - 1], Q_in[N - 1], state_.z_bed[N - 1], z_gR, A_gR, Q_gR);
    p_gL = geom.eval_primitives(A_gL, Q_gL, a, A_dry);
    p_gR = geom.eval_primitives(A_gR, Q_gR, a, A_dry);

    if (p_gL.pressurized || p_gR.pressurized) any_press = 1;
    max_speed = std::max(max_speed, std::fabs(p_gL.u) + p_gL.c);
    max_speed = std::max(max_speed, std::fabs(p_gR.u) + p_gR.c);

    // 3. Malekpour & Karney (2016) / Khani et al. (2020) non-oscillatory HLL wave-speed stencil:
    //    Active ONLY when both pressurized and free-surface regimes coexist in the pipe, and ONLY
    //    for free-surface cells within NS cells of a pressurized cell (0% overhead on pure regimes).
    const int32_t ns = config_.pressurization_stencil;
    if (ns > 0 && any_press && any_free) {
#ifdef _OPENMP
#pragma omp parallel for reduction(max : max_speed) if (N >= 1024)
#endif
        for (int32_t i = 0; i < N; ++i) {
            if (prim_[i].pressurized || A_in[i] <= A_dry) continue;

            bool near_press = false;
            double max_y = prim_[i].y;
            const int32_t j0 = std::max(0, i - ns);
            const int32_t j1 = std::min(N - 1, i + ns);
            for (int32_t j = j0; j <= j1; ++j) {
                if (prim_[j].pressurized) near_press = true;
                if (prim_[j].y > max_y) max_y = prim_[j].y;
            }
            if (i < ns && p_gL.pressurized) {
                near_press = true;
                if (p_gL.y > max_y) max_y = p_gL.y;
            }
            if (i + ns >= N && p_gR.pressurized) {
                near_press = true;
                if (p_gR.y > max_y) max_y = p_gR.y;
            }

            if (near_press) {
                const double y_star = 1.001 * std::max(max_y, geom.height);
                const double A_star = geom.area_from_piezometric_depth(y_star, a);
                const double P_star = geom.pressure_force_over_rho(A_star, a);
                const double dA_pos = A_star - A_in[i];
                const double dP_pos = P_star - prim_[i].P;
                if (dA_pos > 1e-12 && dP_pos > 0.0) {
                    const double om = std::sqrt((dP_pos / dA_pos) * (A_star / A_in[i]));
                    const double om_clamped = std::clamp(om, prim_[i].c, a);
                    omega_[i] = om_clamped;
                    const double sp = std::fabs(prim_[i].u) + om_clamped;
                    if (sp > max_speed) max_speed = sp;
                }
            }
        }
    }

    return max_speed;
}

void PipeSolver::euler_stage(
    const std::vector<double>& A_in,
    const std::vector<double>& Q_in,
    double A_gL, double Q_gL, const CellPrimitives& p_gL,
    double A_gR, double Q_gR, const CellPrimitives& p_gR,
    double dt,
    std::vector<double>& A_out,
    std::vector<double>& Q_out,
    double& net_boundary_inflow) {

    const int32_t N = config_.num_cells;
    const auto& geom = config_.geometry;
    const double a = config_.wave_speed_a;
    const double A_dry = config_.dry_area_eps;
    const double full_area = geom.full_area;

    const double z_gL = state_.z_bed[0] + config_.slope * dx_;
    const double z_gR = state_.z_bed[N - 1] - config_.slope * dx_;

    // Boundary faces
    {
        const InterfaceFlux fl = hlls_interface_flux_prim(
            full_area, A_gL, Q_gL, z_gL, p_gL, A_in[0], Q_in[0], state_.z_bed[0], prim_[0],
            p_gL.c, omega_[0], A_dry);
        f1_[0] = fl.f1;
        f2_minus_[0] = fl.f2_minus;
        f2_plus_[0] = fl.f2_plus;
    }
    {
        const InterfaceFlux fr = hlls_interface_flux_prim(
            full_area, A_in[N - 1], Q_in[N - 1], state_.z_bed[N - 1], prim_[N - 1], A_gR, Q_gR, z_gR, p_gR,
            omega_[N - 1], p_gR.c, A_dry);
        f1_[N] = fr.f1;
        f2_minus_[N] = fr.f2_minus;
        f2_plus_[N] = fr.f2_plus;
    }

    // Interior faces
    if (config_.spatial_order == 1) {
#ifdef _OPENMP
#pragma omp parallel for if (N >= 1024)
#endif
        for (int32_t i = 1; i < N; ++i) {
            const InterfaceFlux fl = hlls_interface_flux_prim(
                full_area,
                A_in[i - 1], Q_in[i - 1], state_.z_bed[i - 1], prim_[i - 1],
                A_in[i], Q_in[i], state_.z_bed[i], prim_[i],
                omega_[i - 1], omega_[i], A_dry);
            f1_[i] = fl.f1;
            f2_minus_[i] = fl.f2_minus;
            f2_plus_[i] = fl.f2_plus;
        }
    } else {
        // 2nd-order well-balanced MUSCL reconstruction on (HGL = z + y, Q) with minmod limiter.
        // Automatically drops to 1st-order across wet-dry fronts and mixed-flow regime interfaces
        // to preserve exact positivity and suppress pressurization-bore oscillations.
#ifdef _OPENMP
#pragma omp parallel for if (N >= 1024)
#endif
        for (int32_t i = 1; i < N; ++i) {
            const int32_t iL = i - 1;
            const int32_t iR = i;

            const bool safe_2nd =
                (iL > 0) && (iR < N - 1) &&
                (A_in[iL - 1] > A_dry) && (A_in[iL] > A_dry) &&
                (A_in[iR] > A_dry) && (A_in[iR + 1] > A_dry) &&
                (prim_[iL - 1].pressurized == prim_[iL].pressurized) &&
                (prim_[iL].pressurized == prim_[iR].pressurized) &&
                (prim_[iR].pressurized == prim_[iR + 1].pressurized);

            if (!safe_2nd) {
                const InterfaceFlux fl = hlls_interface_flux_prim(
                    full_area,
                    A_in[iL], Q_in[iL], state_.z_bed[iL], prim_[iL],
                    A_in[iR], Q_in[iR], state_.z_bed[iR], prim_[iR],
                    omega_[iL], omega_[iR], A_dry);
                f1_[i] = fl.f1;
                f2_minus_[i] = fl.f2_minus;
                f2_plus_[i] = fl.f2_plus;
                continue;
            }

            const double H_LL = state_.z_bed[iL - 1] + prim_[iL - 1].y;
            const double H_L  = state_.z_bed[iL]     + prim_[iL].y;
            const double H_R  = state_.z_bed[iR]     + prim_[iR].y;
            const double H_RR = state_.z_bed[iR + 1] + prim_[iR + 1].y;

            const double dH_L = minmod(H_L - H_LL, H_R - H_L);
            const double dH_R = minmod(H_R - H_L,  H_RR - H_R);
            const double dQ_L = minmod(Q_in[iL] - Q_in[iL - 1], Q_in[iR] - Q_in[iL]);
            const double dQ_R = minmod(Q_in[iR] - Q_in[iL],     Q_in[iR + 1] - Q_in[iR]);

            // Evaluate reconstructed HGL at cell-center bed elevations (well-balanced on sloped bed!)
            const double yL_rec = (H_L + 0.5 * dH_L) - state_.z_bed[iL];
            const double yR_rec = (H_R - 0.5 * dH_R) - state_.z_bed[iR];

            if (yL_rec <= 0.0 || yR_rec <= 0.0) {
                const InterfaceFlux fl = hlls_interface_flux_prim(
                    full_area,
                    A_in[iL], Q_in[iL], state_.z_bed[iL], prim_[iL],
                    A_in[iR], Q_in[iR], state_.z_bed[iR], prim_[iR],
                    omega_[iL], omega_[iR], A_dry);
                f1_[i] = fl.f1;
                f2_minus_[i] = fl.f2_minus;
                f2_plus_[i] = fl.f2_plus;
                continue;
            }

            const double AL_rec = geom.area_from_piezometric_depth(yL_rec, a);
            const double AR_rec = geom.area_from_piezometric_depth(yR_rec, a);
            const double QL_rec = Q_in[iL] + 0.5 * dQ_L;
            const double QR_rec = Q_in[iR] - 0.5 * dQ_R;

            const CellPrimitives pL_rec = geom.eval_primitives(AL_rec, QL_rec, a, A_dry);
            const CellPrimitives pR_rec = geom.eval_primitives(AR_rec, QR_rec, a, A_dry);

            const InterfaceFlux fl = hlls_interface_flux_prim(
                full_area,
                AL_rec, QL_rec, state_.z_bed[iL], pL_rec,
                AR_rec, QR_rec, state_.z_bed[iR], pR_rec,
                std::max(pL_rec.c, omega_[iL]), std::max(pR_rec.c, omega_[iR]), A_dry);
            f1_[i] = fl.f1;
            f2_minus_[i] = fl.f2_minus;
            f2_plus_[i] = fl.f2_plus;
        }
    }

    // Conservative update + semi-implicit Manning friction (reuses cached Rh when nearly unchanged)
    const double dt_over_dx = dt / dx_;
    const double manning_n2 = config_.manning_n * config_.manning_n;

#ifdef _OPENMP
#pragma omp parallel for if (N >= 1024)
#endif
    for (int32_t i = 0; i < N; ++i) {
        double A_new = A_in[i] - dt_over_dx * (f1_[i + 1] - f1_[i]);
        double Q_new = Q_in[i] - dt_over_dx * (f2_minus_[i + 1] - f2_plus_[i]);

        if (A_new <= A_dry) {
            A_new = 0.0;
            Q_new = 0.0;
        } else if (manning_n2 > 0.0) {
            // Use precomputed Rh from current state (1st-order consistent in dt, avoids extra geometry inversion!)
            const double Rh = (prim_[i].Rh > 1e-10) ? prim_[i].Rh : geom.hydraulic_radius(A_new);
            if (Rh > 1e-10) {
                const double u_star = Q_new / A_new;
                const double denom = 1.0 + dt * kGravity * manning_n2 * std::fabs(u_star) / std::pow(Rh, 4.0 / 3.0);
                Q_new /= denom;
            } else {
                Q_new = 0.0;
            }
        }

        A_out[i] = A_new;
        Q_out[i] = Q_new;
    }

    net_boundary_inflow = dt * (f1_[0] - f1_[N]);
}

double PipeSolver::step(double dt_max) {
    const int32_t N = config_.num_cells;
    double A_gL = 0.0, Q_gL = 0.0, A_gR = 0.0, Q_gR = 0.0;
    CellPrimitives p_gL{}, p_gR{};

    const double max_speed = evaluate_primitives_and_max_speed(
        state_.A, state_.Q, A_gL, Q_gL, p_gL, A_gR, Q_gR, p_gR);

    double dt = config_.cfl * dx_ / max_speed;
    if (dt_max > 0.0 && dt > dt_max) {
        dt = dt_max;
    }

    if (config_.spatial_order == 1) {
        double net_inflow = 0.0;
        euler_stage(state_.A, state_.Q, A_gL, Q_gL, p_gL, A_gR, Q_gR, p_gR,
                    dt, A_next_, Q_next_, net_inflow);
        state_.A.swap(A_next_);
        state_.Q.swap(Q_next_);
        cumulative_net_inflow_ += net_inflow;
    } else {
        // 2nd-order SSP-RK2 (Heun's method): TVD, positivity-preserving, exact mass conservation
        double inflow_1 = 0.0;
        euler_stage(state_.A, state_.Q, A_gL, Q_gL, p_gL, A_gR, Q_gR, p_gR,
                    dt, A_stage1_, Q_stage1_, inflow_1);

        evaluate_primitives_and_max_speed(
            A_stage1_, Q_stage1_, A_gL, Q_gL, p_gL, A_gR, Q_gR, p_gR);

        double inflow_2 = 0.0;
        euler_stage(A_stage1_, Q_stage1_, A_gL, Q_gL, p_gL, A_gR, Q_gR, p_gR,
                    dt, A_next_, Q_next_, inflow_2);

#ifdef _OPENMP
#pragma omp parallel for if (N >= 1024)
#endif
        for (int32_t i = 0; i < N; ++i) {
            state_.A[i] = 0.5 * (state_.A[i] + A_next_[i]);
            state_.Q[i] = 0.5 * (state_.Q[i] + Q_next_[i]);
        }
        cumulative_net_inflow_ += 0.5 * (inflow_1 + inflow_2);
    }

    state_.time += dt;
    state_.step_count += 1;
    return dt;
}

SimulationStats PipeSolver::run_until(double target_time, int64_t max_steps) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t start_steps = state_.step_count;

    while (state_.time < target_time - 1e-12 && (state_.step_count - start_steps) < max_steps) {
        const double remaining = target_time - state_.time;
        step(remaining);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(t1 - t0).count();
    const int64_t executed = state_.step_count - start_steps;

    SimulationStats stats;
    stats.final_time = state_.time;
    stats.total_steps = executed;
    stats.initial_volume = initial_volume_;
    stats.final_volume = total_water_volume();
    stats.cumulative_net_inflow = cumulative_net_inflow_;
    stats.mass_balance_error_abs = stats.final_volume - (stats.initial_volume + stats.cumulative_net_inflow);
    const double denom = std::max(std::fabs(stats.initial_volume) + std::fabs(stats.cumulative_net_inflow), 1e-12);
    stats.mass_balance_error_rel = std::fabs(stats.mass_balance_error_abs) / denom;
    stats.wall_time_seconds = wall_sec;
    stats.million_cell_updates_per_sec =
        (wall_sec > 0.0) ? (static_cast<double>(executed) * static_cast<double>(config_.num_cells) / (wall_sec * 1e6)) : 0.0;
#ifdef _OPENMP
    stats.backend_name = "cpu_openmp";
#else
    stats.backend_name = "cpu_serial";
#endif
    return stats;
}

std::vector<double> PipeSolver::piezometric_depths() const {
    const int32_t N = config_.num_cells;
    std::vector<double> y(N);
    for (int32_t i = 0; i < N; ++i) {
        y[i] = config_.geometry.piezometric_depth(state_.A[i], config_.wave_speed_a);
    }
    return y;
}

std::vector<double> PipeSolver::hydraulic_grade_line() const {
    const int32_t N = config_.num_cells;
    std::vector<double> hgl(N);
    for (int32_t i = 0; i < N; ++i) {
        hgl[i] = state_.z_bed[i] + config_.geometry.piezometric_depth(state_.A[i], config_.wave_speed_a);
    }
    return hgl;
}

std::vector<double> PipeSolver::velocities() const {
    const int32_t N = config_.num_cells;
    std::vector<double> u(N, 0.0);
    for (int32_t i = 0; i < N; ++i) {
        if (state_.A[i] > config_.dry_area_eps) {
            u[i] = state_.Q[i] / state_.A[i];
        }
    }
    return u;
}

double PipeSolver::total_water_volume() const {
    double vol = 0.0;
    for (double Ai : state_.A) {
        vol += Ai * dx_;
    }
    return vol;
}

}  // namespace itm
