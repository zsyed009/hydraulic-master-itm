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

    const int32_t N = config_.num_cells;
    dx_ = config_.length / static_cast<double>(N);

    state_.x.resize(N);
    state_.z_bed.resize(N);
    state_.A.assign(N, 0.0);
    state_.Q.assign(N, 0.0);

    A_next_.resize(N);
    Q_next_.resize(N);
    f1_.resize(N + 1);
    f2_minus_.resize(N + 1);
    f2_plus_.resize(N + 1);

    // Bed elevation: z_bed(0) = slope * length if slope > 0 so downstream end sits at z = 0
    const double z_start = (config_.slope >= 0.0) ? (config_.slope * config_.length) : 0.0;
    for (int32_t i = 0; i < N; ++i) {
        state_.x[i] = (static_cast<double>(i) + 0.5) * dx_;
        state_.z_bed[i] = z_start - config_.slope * state_.x[i];
    }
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
            // Preserve hydrostatic equilibrium across sloped boundary if fluid is at rest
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

double PipeSolver::step(double dt_max) {
    const int32_t N = config_.num_cells;
    const auto& geom = config_.geometry;
    const double a = config_.wave_speed_a;
    const double A_dry = config_.dry_area_eps;

    // 1. Compute global maximum wave speed for explicit CFL stability
    double max_speed = 1e-6;
#ifdef _OPENMP
#pragma omp parallel for reduction(max : max_speed) if (N >= 2048)
#endif
    for (int32_t i = 0; i < N; ++i) {
        const double Ai = state_.A[i];
        if (Ai > A_dry) {
            const double ui = state_.Q[i] / Ai;
            const double ci = geom.wave_celerity(Ai, a);
            const double speed = std::fabs(ui) + ci;
            if (speed > max_speed) {
                max_speed = speed;
            }
        }
    }

    double dt = config_.cfl * dx_ / max_speed;
    if (dt_max > 0.0 && dt > dt_max) {
        dt = dt_max;
    }

    // 2. Boundary ghost states (left face i=0, right face i=N)
    const double z_ghost_L = state_.z_bed[0] + config_.slope * dx_;
    const double z_ghost_R = state_.z_bed[N - 1] - config_.slope * dx_;

    double A_gL = 0.0, Q_gL = 0.0;
    compute_ghost_state(config_.left_bc, state_.A[0], state_.Q[0], state_.z_bed[0], z_ghost_L, A_gL, Q_gL);
    {
        const InterfaceFlux fl = hlls_interface_flux(
            geom, A_gL, Q_gL, z_ghost_L, state_.A[0], state_.Q[0], state_.z_bed[0], a, A_dry);
        f1_[0] = fl.f1;
        f2_minus_[0] = fl.f2_minus;
        f2_plus_[0] = fl.f2_plus;
    }

    double A_gR = 0.0, Q_gR = 0.0;
    compute_ghost_state(config_.right_bc, state_.A[N - 1], state_.Q[N - 1], state_.z_bed[N - 1], z_ghost_R, A_gR, Q_gR);
    {
        const InterfaceFlux fr = hlls_interface_flux(
            geom, state_.A[N - 1], state_.Q[N - 1], state_.z_bed[N - 1], A_gR, Q_gR, z_ghost_R, a, A_dry);
        f1_[N] = fr.f1;
        f2_minus_[N] = fr.f2_minus;
        f2_plus_[N] = fr.f2_plus;
    }

    // 3. Interior interface fluxes (coalesced SoA loop)
#ifdef _OPENMP
#pragma omp parallel for if (N >= 2048)
#endif
    for (int32_t i = 1; i < N; ++i) {
        const InterfaceFlux fl = hlls_interface_flux(
            geom,
            state_.A[i - 1], state_.Q[i - 1], state_.z_bed[i - 1],
            state_.A[i], state_.Q[i], state_.z_bed[i],
            a, A_dry);
        f1_[i] = fl.f1;
        f2_minus_[i] = fl.f2_minus;
        f2_plus_[i] = fl.f2_plus;
    }

    // 4. Conservative cell update + semi-implicit Manning friction
    const double dt_over_dx = dt / dx_;
    const double manning_n2 = config_.manning_n * config_.manning_n;

#ifdef _OPENMP
#pragma omp parallel for if (N >= 2048)
#endif
    for (int32_t i = 0; i < N; ++i) {
        double A_new = state_.A[i] - dt_over_dx * (f1_[i + 1] - f1_[i]);
        double Q_new = state_.Q[i] - dt_over_dx * (f2_minus_[i + 1] - f2_plus_[i]);

        if (A_new <= A_dry) {
            A_new = 0.0;
            Q_new = 0.0;
        } else if (manning_n2 > 0.0) {
            const double Rh = geom.hydraulic_radius(A_new);
            if (Rh > 1e-10) {
                const double u_star = Q_new / A_new;
                const double denom = 1.0 + dt * kGravity * manning_n2 * std::fabs(u_star) / std::pow(Rh, 4.0 / 3.0);
                Q_new /= denom;
            } else {
                Q_new = 0.0;
            }
        }

        A_next_[i] = A_new;
        Q_next_[i] = Q_new;
    }

    state_.A.swap(A_next_);
    state_.Q.swap(Q_next_);
    cumulative_net_inflow_ += dt * (f1_[0] - f1_[N]);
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
