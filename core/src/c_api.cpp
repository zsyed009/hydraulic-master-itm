#include "itm/c_api.h"
#include "itm/geometry.hpp"
#include "itm/gpu_backend.hpp"
#include "itm/solver.hpp"

#include <algorithm>
#include <memory>
#include <vector>

struct ItmSolverHandle {
    std::unique_ptr<itm::PipeSolver> solver;
};

namespace {

itm::ConduitGeometry make_geometry(int32_t shape_type, double p1, double p2, double p3, int32_t closed_top) {
    const bool closed = (closed_top != 0);
    switch (shape_type) {
        case ITM_SHAPE_CIRCULAR:
            return itm::ConduitGeometry::circular(p1);
        case ITM_SHAPE_RECTANGULAR:
            return itm::ConduitGeometry::rectangular(p1, p2, closed);
        case ITM_SHAPE_TRAPEZOIDAL:
            return itm::ConduitGeometry::trapezoidal(p1, p2, p3, closed);
        case ITM_SHAPE_EGG:
            return itm::ConduitGeometry::egg_shaped(p1);
        case ITM_SHAPE_HORSESHOE:
            return itm::ConduitGeometry::horseshoe(p1);
        default:
            return itm::ConduitGeometry::circular(p1);
    }
}

}  // namespace

extern "C" {

int32_t itm_cuda_available(void) {
    return itm::gpu::cuda_available() ? 1 : 0;
}

ItmSolverHandle* itm_solver_create(
    int32_t shape_type,
    double p1,
    double p2,
    double p3,
    int32_t closed_top,
    double length,
    double slope,
    double manning_n,
    double wave_speed_a,
    double cfl,
    int32_t num_cells) {
    try {
        itm::PipeConfig cfg;
        cfg.geometry = make_geometry(shape_type, p1, p2, p3, closed_top);
        cfg.length = length;
        cfg.slope = slope;
        cfg.manning_n = manning_n;
        cfg.wave_speed_a = wave_speed_a;
        cfg.cfl = cfl;
        cfg.num_cells = num_cells;

        auto* h = new ItmSolverHandle();
        h->solver = std::make_unique<itm::PipeSolver>(cfg);
        return h;
    } catch (...) {
        return nullptr;
    }
}

ItmSolverHandle* itm_solver_create_tabulated(
    const double* eta,
    const double* width,
    int32_t n_stations,
    int32_t closed_top,
    double length,
    double slope,
    double manning_n,
    double wave_speed_a,
    double cfl,
    int32_t num_cells) {
    try {
        itm::PipeConfig cfg;
        cfg.geometry = itm::ConduitGeometry::tabulated(eta, width, n_stations, closed_top != 0);
        cfg.length = length;
        cfg.slope = slope;
        cfg.manning_n = manning_n;
        cfg.wave_speed_a = wave_speed_a;
        cfg.cfl = cfl;
        cfg.num_cells = num_cells;

        auto* h = new ItmSolverHandle();
        h->solver = std::make_unique<itm::PipeSolver>(cfg);
        return h;
    } catch (...) {
        return nullptr;
    }
}

void itm_solver_destroy(ItmSolverHandle* handle) {
    delete handle;
}

int32_t itm_solver_set_bcs(
    ItmSolverHandle* handle,
    int32_t left_type,
    double left_value,
    int32_t right_type,
    double right_value) {
    if (!handle || !handle->solver) return -1;
    handle->solver->set_left_bc({static_cast<itm::BoundaryType>(left_type), left_value});
    handle->solver->set_right_bc({static_cast<itm::BoundaryType>(right_type), right_value});
    return 0;
}

int32_t itm_solver_set_spatial_order(ItmSolverHandle* handle, int32_t order) {
    if (!handle || !handle->solver) return -1;
    try {
        handle->solver->set_spatial_order(order);
        return 0;
    } catch (...) {
        return -2;
    }
}

int32_t itm_solver_set_pressurization_stencil(ItmSolverHandle* handle, int32_t ns) {
    if (!handle || !handle->solver) return -1;
    handle->solver->set_pressurization_stencil(ns);
    return 0;
}

int32_t itm_solver_set_cavitation(
    ItmSolverHandle* handle,
    int32_t cav_model,
    double vapor_head_hv,
    double cav_wave_speed_ac) {
    if (!handle || !handle->solver) return -1;
    try {
        itm::CavitationConfig cav;
        cav.model = static_cast<itm::CavitationModel>(cav_model);
        cav.vapor_head_hv = vapor_head_hv;
        cav.cav_wave_speed_ac = cav_wave_speed_ac;
        handle->solver->set_cavitation(cav);
        return 0;
    } catch (...) {
        return -2;
    }
}

int32_t itm_solver_init_uniform(ItmSolverHandle* handle, double piezometric_depth, double discharge) {
    if (!handle || !handle->solver) return -1;
    try {
        handle->solver->initialize_uniform(piezometric_depth, discharge);
        return 0;
    } catch (...) {
        return -2;
    }
}

int32_t itm_solver_init_lake_at_rest(ItmSolverHandle* handle, double water_surface_elevation) {
    if (!handle || !handle->solver) return -1;
    try {
        handle->solver->initialize_lake_at_rest(water_surface_elevation);
        return 0;
    } catch (...) {
        return -2;
    }
}

int32_t itm_solver_init_custom(ItmSolverHandle* handle, const double* A_init, const double* Q_init, int32_t n) {
    if (!handle || !handle->solver || !A_init || !Q_init) return -1;
    try {
        std::vector<double> A_vec(A_init, A_init + n);
        std::vector<double> Q_vec(Q_init, Q_init + n);
        handle->solver->initialize_custom(A_vec, Q_vec);
        return 0;
    } catch (...) {
        return -2;
    }
}

int32_t itm_solver_run_until(
    ItmSolverHandle* handle,
    double target_time,
    int64_t max_steps,
    int32_t prefer_gpu,
    ItmSimResult* out_result) {
    if (!handle || !handle->solver) return -1;
    try {
        itm::SimulationStats stats;
        if (prefer_gpu && itm::gpu::cuda_available()) {
            std::vector<double> A_buf = handle->solver->state().A;
            std::vector<double> Q_buf = handle->solver->state().Q;
            const double t_start = handle->solver->state().time;
            const int64_t steps_prev = handle->solver->state().step_count;
            stats = itm::gpu::run_pipe_cuda(
                handle->solver->config(), A_buf, Q_buf, target_time, max_steps, t_start);
            handle->solver->sync_external_state(
                A_buf, Q_buf, stats.final_time, steps_prev + stats.total_steps, stats.cumulative_net_inflow);
        } else {
            stats = handle->solver->run_until(target_time, max_steps);
        }

        if (out_result) {
            out_result->final_time = stats.final_time;
            out_result->total_steps = stats.total_steps;
            out_result->initial_volume = stats.initial_volume;
            out_result->final_volume = stats.final_volume;
            out_result->cumulative_net_inflow = stats.cumulative_net_inflow;
            out_result->mass_balance_error_abs = stats.mass_balance_error_abs;
            out_result->mass_balance_error_rel = stats.mass_balance_error_rel;
            out_result->wall_time_seconds = stats.wall_time_seconds;
            out_result->million_cell_updates_per_sec = stats.million_cell_updates_per_sec;
            out_result->peak_head_ever = stats.peak_head_ever;
            out_result->min_head_ever = stats.min_head_ever;
            out_result->max_vapor_fraction_ever = stats.max_vapor_fraction_ever;
            out_result->max_cavity_volume_ever = stats.max_cavity_volume_ever;
            out_result->used_gpu = (stats.backend_name == "gpu_cuda") ? 1 : 0;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

int32_t itm_solver_get_state(
    const ItmSolverHandle* handle,
    double* x_out,
    double* z_out,
    double* A_out,
    double* Q_out,
    double* y_out,
    double* hgl_out,
    int32_t n) {
    if (!handle || !handle->solver) return -1;
    const auto& st = handle->solver->state();
    if (n != static_cast<int32_t>(st.A.size())) return -2;

    const auto y = handle->solver->piezometric_depths();
    const auto hgl = handle->solver->hydraulic_grade_line();
    for (int32_t i = 0; i < n; ++i) {
        if (x_out) x_out[i] = st.x[i];
        if (z_out) z_out[i] = st.z_bed[i];
        if (A_out) A_out[i] = st.A[i];
        if (Q_out) Q_out[i] = st.Q[i];
        if (y_out) y_out[i] = y[i];
        if (hgl_out) hgl_out[i] = hgl[i];
    }
    return 0;
}

int32_t itm_solver_get_vapor_fractions(
    const ItmSolverHandle* handle,
    double* vf_out,
    int32_t n) {
    if (!handle || !handle->solver || !vf_out) return -1;
    const auto vf = handle->solver->vapor_fractions();
    if (n != static_cast<int32_t>(vf.size())) return -2;
    for (int32_t i = 0; i < n; ++i) {
        vf_out[i] = vf[i];
    }
    return 0;
}

int32_t itm_geometry_eval(
    int32_t shape_type,
    double p1,
    double p2,
    double p3,
    int32_t closed_top,
    double h,
    double wave_speed_a,
    double* out_area,
    double* out_top_width,
    double* out_perimeter,
    double* out_i1,
    double* out_celerity,
    double* out_roundtrip_h) {
    try {
        const auto g = make_geometry(shape_type, p1, p2, p3, closed_top);
        const double A = g.area_from_depth(h);
        if (out_area) *out_area = A;
        if (out_top_width) *out_top_width = g.top_width(h);
        if (out_perimeter) *out_perimeter = g.wetted_perimeter(h);
        if (out_i1) *out_i1 = g.i1_from_depth(h);
        if (out_celerity) *out_celerity = g.wave_celerity(A, wave_speed_a);
        if (out_roundtrip_h) *out_roundtrip_h = g.depth_from_area(A);
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
