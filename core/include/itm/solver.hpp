#pragma once

#include "itm/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace itm {

enum class BoundaryType : int32_t {
    Transmissive = 0,       // Zero-gradient open outflow
    ReflectiveWall = 1,     // Closed valve / dead end (Q_ghost = -Q_int, A_ghost = A_int)
    ConstantDepth = 2,      // Fixed piezometric depth y = value (free-surface or pressurized)
    ConstantDischarge = 3   // Fixed discharge Q = value
};

struct BoundaryCondition {
    BoundaryType type = BoundaryType::Transmissive;
    double value = 0.0;
};

struct PipeConfig {
    ConduitGeometry geometry = ConduitGeometry::circular(1.0);
    double length = 100.0;          // Conduit length (m)
    double slope = 0.0;             // Bed slope S0 = -dz/dx (positive downward)
    double manning_n = 0.013;       // Manning roughness coefficient
    double wave_speed_a = 1000.0;   // Acoustic pressure-wave celerity (m/s)
    double cfl = 0.8;               // CFL number in (0, 1)
    double dry_area_eps = 1e-10;    // Dry-bed area threshold (m^2)
    int32_t num_cells = 100;        // Number of finite-volume cells
    bool use_gpu = false;           // Request CUDA backend when compiled with ITM_ENABLE_CUDA
    BoundaryCondition left_bc{};
    BoundaryCondition right_bc{};
};

/**
 * Structure-of-Arrays (SoA) state layout for coalesced GPU/SIMD memory access.
 */
struct PipeStateSoA {
    std::vector<double> x;     // Cell-center coordinates (m)
    std::vector<double> z_bed; // Cell-center invert elevations (m)
    std::vector<double> A;     // Conserved cross-sectional area (m^2)
    std::vector<double> Q;     // Conserved discharge (m^3/s)

    double time = 0.0;
    int64_t step_count = 0;
};

struct SimulationStats {
    double final_time = 0.0;
    int64_t total_steps = 0;
    double initial_volume = 0.0;
    double final_volume = 0.0;
    double cumulative_net_inflow = 0.0;
    double mass_balance_error_abs = 0.0;
    double mass_balance_error_rel = 0.0;
    double wall_time_seconds = 0.0;
    double million_cell_updates_per_sec = 0.0;
    std::string backend_name = "cpu_openmp";
};

class PipeSolver {
public:
    explicit PipeSolver(const PipeConfig& config);

    void initialize_uniform(double piezometric_depth, double discharge);
    void initialize_lake_at_rest(double water_surface_elevation);
    void initialize_custom(const std::vector<double>& A_init, const std::vector<double>& Q_init);

    void set_left_bc(const BoundaryCondition& bc) { config_.left_bc = bc; }
    void set_right_bc(const BoundaryCondition& bc) { config_.right_bc = bc; }

    /**
     * Advance the transient solution until target_time.
     */
    SimulationStats run_until(double target_time, int64_t max_steps = 10000000);

    /**
     * Execute a single CFL-adaptive explicit FVM step (capped by dt_max if positive).
     * Returns actual dt taken.
     */
    double step(double dt_max = -1.0);

    const PipeConfig& config() const { return config_; }
    const PipeStateSoA& state() const { return state_; }
    double dx() const { return dx_; }

    // Derived engineering outputs
    std::vector<double> piezometric_depths() const;
    std::vector<double> hydraulic_grade_line() const;
    std::vector<double> velocities() const;
    double total_water_volume() const;

private:
    void compute_ghost_state(
        const BoundaryCondition& bc,
        double A_int, double Q_int, double z_int, double z_ghost,
        double& A_ghost, double& Q_ghost) const;

    PipeConfig config_;
    double dx_ = 1.0;
    PipeStateSoA state_;

    // Reusable scratch buffers (SoA) to avoid per-step heap allocations
    std::vector<double> A_next_;
    std::vector<double> Q_next_;
    std::vector<double> f1_;
    std::vector<double> f2_minus_;
    std::vector<double> f2_plus_;

    double initial_volume_ = 0.0;
    double cumulative_net_inflow_ = 0.0;
};

}  // namespace itm
