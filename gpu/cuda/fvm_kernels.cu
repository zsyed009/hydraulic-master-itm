#include "itm/gpu_backend.hpp"
#include "itm/hlls_kernel.hpp"

#ifdef ITM_HAS_CUDA
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace itm::gpu {

namespace {

constexpr int kBlockSize = 256;

__global__ void kernel_eval_primitives_and_max_speed(
    const ConduitGeometry geom,
    const CavitationConfig cav,
    const double* __restrict__ A,
    const double* __restrict__ Q,
    CellPrimitives* __restrict__ prim,
    int32_t N,
    double wave_speed_a,
    double A_dry,
    double* __restrict__ block_max) {

    __shared__ double smem[kBlockSize];
    const int32_t tid = threadIdx.x;
    const int32_t idx = blockIdx.x * blockDim.x + tid;

    double local_max = 1e-6;
    if (idx < N) {
        const CellPrimitives p = geom.eval_primitives_cav(A[idx], Q[idx], wave_speed_a, A_dry, cav);
        prim[idx] = p;
        local_max = fabs(p.u) + p.c;
    }
    smem[tid] = local_max;
    __syncthreads();

    for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max[blockIdx.x] = smem[0];
    }
}

__device__ void device_ghost_state(
    const ConduitGeometry& geom,
    const CavitationConfig& cav,
    BoundaryType type,
    double bc_val,
    double wave_speed_a,
    double A_int, double Q_int, double z_int, double z_ghost,
    double& A_ghost, double& Q_ghost) {

    const bool sealed = (cav.model != CavitationModel::NoneVentilated);
    switch (type) {
        case BoundaryType::Transmissive:
            A_ghost = A_int;
            Q_ghost = Q_int;
            break;
        case BoundaryType::ReflectiveWall: {
            const double y_int = geom.piezometric_depth_cav(A_int, wave_speed_a, cav);
            double y_ghost = y_int + (z_int - z_ghost);
            if (!sealed) y_ghost = fmax(0.0, y_ghost);
            A_ghost = geom.area_from_piezometric_depth_cav(y_ghost, wave_speed_a, cav);
            Q_ghost = -Q_int;
            break;
        }
        case BoundaryType::ConstantDepth: {
            const double y_bc = sealed ? bc_val : fmax(0.0, bc_val);
            A_ghost = geom.area_from_piezometric_depth_cav(y_bc, wave_speed_a, cav);
            Q_ghost = Q_int;
            break;
        }
        case BoundaryType::ConstantDischarge:
            A_ghost = A_int;
            Q_ghost = bc_val;
            break;
    }
}

__global__ void kernel_compute_fluxes_prim(
    const ConduitGeometry geom,
    const CavitationConfig cav,
    const double* __restrict__ A,
    const double* __restrict__ Q,
    const double* __restrict__ z_bed,
    const CellPrimitives* __restrict__ prim,
    double* __restrict__ f1,
    double* __restrict__ f2_minus,
    double* __restrict__ f2_plus,
    int32_t N,
    double dx,
    double slope,
    double wave_speed_a,
    double A_dry,
    BoundaryCondition left_bc,
    BoundaryCondition right_bc) {

    const int32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face > N) return;

    InterfaceFlux fl{};
    if (face == 0) {
        const double z_gL = z_bed[0] + slope * dx;
        double A_gL = 0.0, Q_gL = 0.0;
        device_ghost_state(geom, cav, left_bc.type, left_bc.value, wave_speed_a,
                           A[0], Q[0], z_bed[0], z_gL, A_gL, Q_gL);
        const CellPrimitives p_gL = geom.eval_primitives_cav(A_gL, Q_gL, wave_speed_a, A_dry, cav);
        fl = hlls_interface_flux_prim(
            geom.full_area, A_gL, Q_gL, z_gL, p_gL, A[0], Q[0], z_bed[0], prim[0],
            p_gL.c, prim[0].c, A_dry);
    } else if (face == N) {
        const double z_gR = z_bed[N - 1] - slope * dx;
        double A_gR = 0.0, Q_gR = 0.0;
        device_ghost_state(geom, cav, right_bc.type, right_bc.value, wave_speed_a,
                           A[N - 1], Q[N - 1], z_bed[N - 1], z_gR, A_gR, Q_gR);
        const CellPrimitives p_gR = geom.eval_primitives_cav(A_gR, Q_gR, wave_speed_a, A_dry, cav);
        fl = hlls_interface_flux_prim(
            geom.full_area, A[N - 1], Q[N - 1], z_bed[N - 1], prim[N - 1], A_gR, Q_gR, z_gR, p_gR,
            prim[N - 1].c, p_gR.c, A_dry);
    } else {
        fl = hlls_interface_flux_prim(
            geom.full_area,
            A[face - 1], Q[face - 1], z_bed[face - 1], prim[face - 1],
            A[face], Q[face], z_bed[face], prim[face],
            prim[face - 1].c, prim[face].c, A_dry);
    }

    f1[face] = fl.f1;
    f2_minus[face] = fl.f2_minus;
    f2_plus[face] = fl.f2_plus;
}

__global__ void kernel_update_cells(
    const ConduitGeometry geom,
    const double* __restrict__ A_in,
    const double* __restrict__ Q_in,
    const CellPrimitives* __restrict__ prim,
    const double* __restrict__ f1,
    const double* __restrict__ f2_minus,
    const double* __restrict__ f2_plus,
    double* __restrict__ A_out,
    double* __restrict__ Q_out,
    int32_t N,
    double dt,
    double dx,
    double manning_n2,
    double A_dry) {

    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const double dt_over_dx = dt / dx;
    double A_new = A_in[i] - dt_over_dx * (f1[i + 1] - f1[i]);
    double Q_new = Q_in[i] - dt_over_dx * (f2_minus[i + 1] - f2_plus[i]);

    if (A_new <= A_dry) {
        A_new = 0.0;
        Q_new = 0.0;
    } else if (manning_n2 > 0.0) {
        const double Rh = (prim[i].Rh > 1e-10) ? prim[i].Rh : geom.hydraulic_radius(A_new);
        if (Rh > 1e-10) {
            const double u_star = Q_new / A_new;
            const double denom = 1.0 + dt * kGravity * manning_n2 * fabs(u_star) / pow(Rh, 4.0 / 3.0);
            Q_new /= denom;
        } else {
            Q_new = 0.0;
        }
    }

    A_out[i] = A_new;
    Q_out[i] = Q_new;
}

}  // namespace

bool cuda_available() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess) && (count > 0);
}

SimulationStats run_pipe_cuda(
    const PipeConfig& config,
    std::vector<double>& A_inout,
    std::vector<double>& Q_inout,
    double target_time,
    int64_t max_steps) {

    if (!cuda_available()) {
        throw std::runtime_error("CUDA requested but no CUDA device detected");
    }

    const int32_t N = config.num_cells;
    const double dx = config.length / static_cast<double>(N);
    const int32_t grid_cells = (N + kBlockSize - 1) / kBlockSize;
    const int32_t grid_faces = (N + 1 + kBlockSize - 1) / kBlockSize;

    std::vector<double> z_host(N);
    const double z_start = (config.slope >= 0.0) ? (config.slope * config.length) : 0.0;
    double initial_vol = 0.0;
    for (int32_t i = 0; i < N; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * dx;
        z_host[i] = z_start - config.slope * x;
        initial_vol += A_inout[i] * dx;
    }

    double *d_A = nullptr, *d_Q = nullptr, *d_A_next = nullptr, *d_Q_next = nullptr;
    double *d_z = nullptr, *d_f1 = nullptr, *d_f2m = nullptr, *d_f2p = nullptr, *d_bmax = nullptr;
    CellPrimitives* d_prim = nullptr;

    cudaMalloc(&d_A, N * sizeof(double));
    cudaMalloc(&d_Q, N * sizeof(double));
    cudaMalloc(&d_A_next, N * sizeof(double));
    cudaMalloc(&d_Q_next, N * sizeof(double));
    cudaMalloc(&d_z, N * sizeof(double));
    cudaMalloc(&d_prim, N * sizeof(CellPrimitives));
    cudaMalloc(&d_f1, (N + 1) * sizeof(double));
    cudaMalloc(&d_f2m, (N + 1) * sizeof(double));
    cudaMalloc(&d_f2p, (N + 1) * sizeof(double));
    cudaMalloc(&d_bmax, grid_cells * sizeof(double));

    cudaMemcpy(d_A, A_inout.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Q, Q_inout.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, z_host.data(), N * sizeof(double), cudaMemcpyHostToDevice);

    // Conservative BC acoustic speed bound when a ConstantDepth BC exceeds crown height
    double bc_min_speed = 1e-6;
    if ((config.left_bc.type == BoundaryType::ConstantDepth && config.left_bc.value > config.geometry.height) ||
        (config.right_bc.type == BoundaryType::ConstantDepth && config.right_bc.value > config.geometry.height)) {
        bc_min_speed = config.wave_speed_a;
    }

    std::vector<double> h_bmax(grid_cells);
    double time = 0.0;
    int64_t steps = 0;
    double cum_net_inflow = 0.0;

    const double eff_dry = std::min(config.dry_area_eps, 1e-8 * config.geometry.full_area);
    const auto t0 = std::chrono::steady_clock::now();
    while (time < target_time - 1e-12 && steps < max_steps) {
        kernel_eval_primitives_and_max_speed<<<grid_cells, kBlockSize>>>(
            config.geometry, config.cavitation, d_A, d_Q, d_prim, N, config.wave_speed_a, eff_dry, d_bmax);
        cudaMemcpy(h_bmax.data(), d_bmax, grid_cells * sizeof(double), cudaMemcpyDeviceToHost);

        double max_speed = bc_min_speed;
        for (double v : h_bmax) {
            if (v > max_speed) max_speed = v;
        }
        double dt = config.cfl * dx / max_speed;
        if (time + dt > target_time) dt = target_time - time;

        kernel_compute_fluxes_prim<<<grid_faces, kBlockSize>>>(
            config.geometry, config.cavitation, d_A, d_Q, d_z, d_prim, d_f1, d_f2m, d_f2p,
            N, dx, config.slope, config.wave_speed_a, eff_dry,
            config.left_bc, config.right_bc);

        kernel_update_cells<<<grid_cells, kBlockSize>>>(
            config.geometry, d_A, d_Q, d_prim, d_f1, d_f2m, d_f2p, d_A_next, d_Q_next,
            N, dt, dx, config.manning_n * config.manning_n, eff_dry);

        double f1_left = 0.0, f1_right = 0.0;
        cudaMemcpy(&f1_left, d_f1, sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(&f1_right, d_f1 + N, sizeof(double), cudaMemcpyDeviceToHost);
        cum_net_inflow += dt * (f1_left - f1_right);

        std::swap(d_A, d_A_next);
        std::swap(d_Q, d_Q_next);
        time += dt;
        steps += 1;
    }
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();

    cudaMemcpy(A_inout.data(), d_A, N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(Q_inout.data(), d_Q, N * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_A); cudaFree(d_Q); cudaFree(d_A_next); cudaFree(d_Q_next);
    cudaFree(d_z); cudaFree(d_prim); cudaFree(d_f1); cudaFree(d_f2m); cudaFree(d_f2p); cudaFree(d_bmax);

    double final_vol = 0.0;
    for (double Ai : A_inout) final_vol += Ai * dx;

    const double wall_sec = std::chrono::duration<double>(t1 - t0).count();
    SimulationStats stats;
    stats.final_time = time;
    stats.total_steps = steps;
    stats.initial_volume = initial_vol;
    stats.final_volume = final_vol;
    stats.cumulative_net_inflow = cum_net_inflow;
    stats.mass_balance_error_abs = final_vol - (initial_vol + cum_net_inflow);
    const double denom = std::max(std::fabs(initial_vol) + std::fabs(cum_net_inflow), 1e-12);
    stats.mass_balance_error_rel = std::fabs(stats.mass_balance_error_abs) / denom;
    stats.wall_time_seconds = wall_sec;
    stats.million_cell_updates_per_sec =
        (wall_sec > 0.0) ? (static_cast<double>(steps) * static_cast<double>(N) / (wall_sec * 1e6)) : 0.0;
    stats.backend_name = "gpu_cuda";
    return stats;
}

}  // namespace itm::gpu

#else

namespace itm::gpu {

bool cuda_available() { return false; }

SimulationStats run_pipe_cuda(
    const PipeConfig& config,
    std::vector<double>& A_inout,
    std::vector<double>& Q_inout,
    double target_time,
    int64_t max_steps) {
    PipeSolver solver(config);
    solver.initialize_custom(A_inout, Q_inout);
    SimulationStats stats = solver.run_until(target_time, max_steps);
    A_inout = solver.state().A;
    Q_inout = solver.state().Q;
    return stats;
}

}  // namespace itm::gpu

#endif
