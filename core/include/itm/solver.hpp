#pragma once

#include "itm/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace itm {

enum class BoundaryType : int32_t {
    Transmissive = 0,       // Zero-gradient open outflow
    ReflectiveWall = 1,     // Closed valve / dead end (Q_ghost = -Q_int, HGL-preserving A_ghost)
    ConstantDepth = 2,      // Fixed piezometric depth y = value (free-surface, pressurized, or sub-atm)
    ConstantDischarge = 3   // Fixed discharge Q = value
};

struct BoundaryCondition {
    BoundaryType type = BoundaryType::Transmissive;
    double value = 0.0;
};

struct PipeConfig {
    ConduitGeometry geometry = ConduitGeometry::circular(1.0);
    CavitationConfig cavitation{};  // Ventilated TPA (default) or Sealed Barotropic HEM cavitation
    double length = 100.0;          // Conduit length (m)
    double slope = 0.0;             // Bed slope S0 = -dz/dx (positive downward, negative upward)
    double manning_n = 0.013;       // Manning roughness coefficient
    double wave_speed_a = 1000.0;   // Acoustic pressure-wave celerity (m/s)
    double cfl = 0.8;               // CFL number in (0, 1)
    double dry_area_eps = 1e-10;    // Absolute dry-bed area floor (clamped to <= 1e-8 * full_area)
    int32_t num_cells = 100;        // Number of finite-volume cells
    int32_t spatial_order = 1;      // 1 = 1st-order HLLS, 2 = 2nd-order well-balanced MUSCL + SSP-RK2
    int32_t pressurization_stencil = 4;  // Malekpour-Karney / Khani (2020) NS stencil half-width (0 = off)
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
    std::vector<double> A;     // Conserved cross-sectional liquid area (m^2)
    std::vector<double> Q;     // Conserved liquid discharge (m^3/s)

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
    double peak_head_ever = 0.0;          // Max piezometric depth across ALL internal steps (m)
    double min_head_ever = 0.0;           // Min piezometric depth across ALL internal steps (m)
    double max_vapor_fraction_ever = 0.0; // Max local vapor void fraction alpha_v across ALL steps
    double max_cavity_volume_ever = 0.0;  // Max total vapor cavity volume across ALL steps (m^3)
    std::string backend_name = "cpu_openmp";
};

class PipeSolver {
public:
    explicit PipeSolver(const PipeConfig& config);

    void initialize_uniform(double piezometric_depth, double discharge);
    void initialize_lake_at_rest(double water_surface_elevation);
    void initialize_custom(const std::vector<double>& A_init, const std::vector<double>& Q_init);
    void sync_external_state(const std::vector<double>& A_new, const std::vector<double>& Q_new,
                             double new_time, int64_t new_step_count, double add_net_inflow = 0.0);

    void set_left_bc(const BoundaryCondition& bc) { config_.left_bc = bc; }
    void set_right_bc(const BoundaryCondition& bc) { config_.right_bc = bc; }
    void set_spatial_order(int32_t order);
    void set_pressurization_stencil(int32_t ns) { config_.pressurization_stencil = (ns < 0) ? 0 : ns; }
    void set_cavitation(const CavitationConfig& cav);

    SimulationStats run_until(double target_time, int64_t max_steps = 10000000);
    double step(double dt_max = -1.0);

    const PipeConfig& config() const { return config_; }
    const PipeStateSoA& state() const { return state_; }
    double dx() const { return dx_; }
    double effective_dry_area() const { return effective_dry_area_; }

    std::vector<double> piezometric_depths() const;
    std::vector<double> hydraulic_grade_line() const;
    std::vector<double> velocities() const;
    std::vector<double> vapor_fractions() const;
    double total_water_volume() const;
    double total_cavity_volume() const;

private:
    void compute_ghost_state(
        const BoundaryCondition& bc,
        double A_int, double Q_int, double z_int, double z_ghost,
        double& A_ghost, double& Q_ghost) const;

    double evaluate_primitives_and_max_speed(
        const std::vector<double>& A_in,
        const std::vector<double>& Q_in,
        double& A_gL, double& Q_gL, CellPrimitives& p_gL,
        double& A_gR, double& Q_gR, CellPrimitives& p_gR);

    void euler_stage(
        const std::vector<double>& A_in,
        const std::vector<double>& Q_in,
        double A_gL, double Q_gL, const CellPrimitives& p_gL,
        double A_gR, double Q_gR, const CellPrimitives& p_gR,
        double dt,
        std::vector<double>& A_out,
        std::vector<double>& Q_out,
        double& net_boundary_inflow);

    PipeConfig config_;
    double dx_ = 1.0;
    double effective_dry_area_ = 1e-10;
    PipeStateSoA state_;

    std::vector<CellPrimitives> prim_;
    std::vector<double> omega_;
    std::vector<double> omega_raw_;
    std::vector<double> A_stage1_;
    std::vector<double> Q_stage1_;
    std::vector<double> A_next_;
    std::vector<double> Q_next_;
    std::vector<double> f1_;
    std::vector<double> f2_minus_;
    std::vector<double> f2_plus_;

    double initial_volume_ = 0.0;
    double cumulative_net_inflow_ = 0.0;
};

}  // namespace itm
