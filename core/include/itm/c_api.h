#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ItmSolverHandle ItmSolverHandle;

typedef struct ItmSimResult {
    double final_time;
    int64_t total_steps;
    double initial_volume;
    double final_volume;
    double cumulative_net_inflow;
    double mass_balance_error_abs;
    double mass_balance_error_rel;
    double wall_time_seconds;
    double million_cell_updates_per_sec;
    double peak_head_ever;
    double min_head_ever;
    double max_vapor_fraction_ever;
    double max_cavity_volume_ever;
    int32_t used_gpu;
} ItmSimResult;

enum {
    ITM_SHAPE_CIRCULAR = 0,
    ITM_SHAPE_RECTANGULAR = 1,
    ITM_SHAPE_TRAPEZOIDAL = 2,
    ITM_SHAPE_EGG = 3,
    ITM_SHAPE_HORSESHOE = 4,
    ITM_SHAPE_TABULATED = 5
};

enum {
    ITM_BC_TRANSMISSIVE = 0,
    ITM_BC_REFLECTIVE_WALL = 1,
    ITM_BC_CONSTANT_DEPTH = 2,
    ITM_BC_CONSTANT_DISCHARGE = 3
};

enum {
    ITM_CAV_NONE_VENTILATED = 0,
    ITM_CAV_BAROTROPIC_HEM = 1
};

int32_t itm_cuda_available(void);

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
    int32_t num_cells);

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
    int32_t num_cells);

void itm_solver_destroy(ItmSolverHandle* handle);

int32_t itm_solver_set_bcs(
    ItmSolverHandle* handle,
    int32_t left_type,
    double left_value,
    int32_t right_type,
    double right_value);

int32_t itm_solver_set_spatial_order(ItmSolverHandle* handle, int32_t order);
int32_t itm_solver_set_pressurization_stencil(ItmSolverHandle* handle, int32_t ns);
int32_t itm_solver_set_cavitation(
    ItmSolverHandle* handle,
    int32_t cav_model,
    double vapor_head_hv,
    double cav_wave_speed_ac);

int32_t itm_solver_init_uniform(ItmSolverHandle* handle, double piezometric_depth, double discharge);
int32_t itm_solver_init_lake_at_rest(ItmSolverHandle* handle, double water_surface_elevation);
int32_t itm_solver_init_custom(ItmSolverHandle* handle, const double* A_init, const double* Q_init, int32_t n);

int32_t itm_solver_run_until(
    ItmSolverHandle* handle,
    double target_time,
    int64_t max_steps,
    int32_t prefer_gpu,
    ItmSimResult* out_result);

int32_t itm_solver_get_state(
    const ItmSolverHandle* handle,
    double* x_out,
    double* z_out,
    double* A_out,
    double* Q_out,
    double* y_out,
    double* hgl_out,
    int32_t n);

int32_t itm_solver_get_vapor_fractions(
    const ItmSolverHandle* handle,
    double* vf_out,
    int32_t n);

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
    double* out_roundtrip_h);

#ifdef __cplusplus
}
#endif
