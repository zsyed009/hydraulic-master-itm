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

struct DeviceTelemetry {
    double cum_net_inflow;
    double peak_head_ever;
    double min_head_ever;
    double max_vf_ever;
    double max_cav_vol_ever;
    int32_t any_press;
    int32_t any_non_press;
    int32_t left_bc_press;
    int32_t right_bc_press;
    double left_bc_y;
    double right_bc_y;
    double max_speed_global;
};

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

__global__ void kernel_eval_primitives_and_telemetry(
    const ConduitGeometry geom,
    const CavitationConfig cav,
    const double* __restrict__ A,
    const double* __restrict__ Q,
    CellPrimitives* __restrict__ prim,
    double* __restrict__ omega,
    int32_t N,
    double dx,
    double wave_speed_a,
    double A_dry,
    double* __restrict__ block_max_speed,
    double* __restrict__ block_max_y,
    double* __restrict__ block_min_y,
    double* __restrict__ block_max_vf,
    double* __restrict__ block_cav_vol,
    int32_t* __restrict__ block_flags) {

    __shared__ double s_spd[kBlockSize];
    __shared__ double s_ymax[kBlockSize];
    __shared__ double s_ymin[kBlockSize];
    __shared__ double s_vf[kBlockSize];
    __shared__ double s_cvol[kBlockSize];
    __shared__ int32_t s_flg[kBlockSize];

    const int32_t tid = threadIdx.x;
    const int32_t idx = blockIdx.x * blockDim.x + tid;

    double l_spd = 1e-6;
    double l_ymax = -1e30;
    double l_ymin = 1e30;
    double l_vf = 0.0;
    double l_cvol = 0.0;
    int32_t l_flg = 0;

    if (idx < N) {
        const CellPrimitives p = geom.eval_primitives_cav(A[idx], Q[idx], wave_speed_a, A_dry, cav);
        prim[idx] = p;
        omega[idx] = p.c;
        l_spd = fabs(p.u) + p.c;
        l_ymax = p.y;
        l_ymin = p.y;
        l_vf = p.vapor_fraction;
        l_cvol = p.vapor_fraction * geom.full_area * dx;
        if (p.pressurized) l_flg |= 1;
        else if (A[idx] > A_dry) l_flg |= 2;
    }

    s_spd[tid] = l_spd;
    s_ymax[tid] = l_ymax;
    s_ymin[tid] = l_ymin;
    s_vf[tid] = l_vf;
    s_cvol[tid] = l_cvol;
    s_flg[tid] = l_flg;
    __syncthreads();

    for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_spd[tid + stride] > s_spd[tid]) s_spd[tid] = s_spd[tid + stride];
            if (s_ymax[tid + stride] > s_ymax[tid]) s_ymax[tid] = s_ymax[tid + stride];
            if (s_ymin[tid + stride] < s_ymin[tid]) s_ymin[tid] = s_ymin[tid + stride];
            if (s_vf[tid + stride] > s_vf[tid]) s_vf[tid] = s_vf[tid + stride];
            s_cvol[tid] += s_cvol[tid + stride];
            s_flg[tid] |= s_flg[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max_speed[blockIdx.x] = s_spd[0];
        block_max_y[blockIdx.x] = s_ymax[0];
        block_min_y[blockIdx.x] = s_ymin[0];
        block_max_vf[blockIdx.x] = s_vf[0];
        block_cav_vol[blockIdx.x] = s_cvol[0];
        block_flags[blockIdx.x] = s_flg[0];
    }
}

__global__ void kernel_eval_ghost_and_reduce_step(
    const ConduitGeometry geom,
    const CavitationConfig cav,
    const double* __restrict__ A,
    const double* __restrict__ Q,
    const double* __restrict__ z_bed,
    int32_t N,
    double dx,
    double slope,
    double wave_speed_a,
    double A_dry,
    BoundaryCondition left_bc,
    BoundaryCondition right_bc,
    const double* __restrict__ b_spd,
    const double* __restrict__ b_ymax,
    const double* __restrict__ b_ymin,
    const double* __restrict__ b_vf,
    const double* __restrict__ b_cvol,
    const int32_t* __restrict__ b_flg,
    int32_t grid_cells,
    bool update_extrema,
    DeviceTelemetry* __restrict__ tel) {

    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    double A_gL = 0.0, Q_gL = 0.0, A_gR = 0.0, Q_gR = 0.0;
    const double z_gL = z_bed[0] + slope * dx;
    const double z_gR = z_bed[N - 1] - slope * dx;
    device_ghost_state(geom, cav, left_bc.type, left_bc.value, wave_speed_a,
                       A[0], Q[0], z_bed[0], z_gL, A_gL, Q_gL);
    device_ghost_state(geom, cav, right_bc.type, right_bc.value, wave_speed_a,
                       A[N - 1], Q[N - 1], z_bed[N - 1], z_gR, A_gR, Q_gR);
    const CellPrimitives p_gL = geom.eval_primitives_cav(A_gL, Q_gL, wave_speed_a, A_dry, cav);
    const CellPrimitives p_gR = geom.eval_primitives_cav(A_gR, Q_gR, wave_speed_a, A_dry, cav);

    double max_spd = fmax(fabs(p_gL.u) + p_gL.c, fabs(p_gR.u) + p_gR.c);
    double ymax = -1e30, ymin = 1e30, vf = 0.0, cvol = 0.0;
    int32_t flags = (p_gL.pressurized || p_gR.pressurized) ? 1 : 0;

    for (int32_t b = 0; b < grid_cells; ++b) {
        if (b_spd[b] > max_spd) max_spd = b_spd[b];
        if (b_ymax[b] > ymax) ymax = b_ymax[b];
        if (b_ymin[b] < ymin) ymin = b_ymin[b];
        if (b_vf[b] > vf) vf = b_vf[b];
        cvol += b_cvol[b];
        flags |= b_flg[b];
    }

    tel->any_press = (flags & 1) ? 1 : 0;
    tel->any_non_press = (flags & 2) ? 1 : 0;
    tel->left_bc_press = p_gL.pressurized ? 1 : 0;
    tel->right_bc_press = p_gR.pressurized ? 1 : 0;
    tel->left_bc_y = p_gL.y;
    tel->right_bc_y = p_gR.y;
    tel->max_speed_global = fmax(max_spd, 1e-6);

    if (update_extrema) {
        if (ymax > tel->peak_head_ever) tel->peak_head_ever = ymax;
        if (ymin < tel->min_head_ever) tel->min_head_ever = ymin;
        if (vf > tel->max_vf_ever) tel->max_vf_ever = vf;
        if (cvol > tel->max_cav_vol_ever) tel->max_cav_vol_ever = cvol;
    }
}

__global__ void kernel_ns_stencil_pass1(
    const ConduitGeometry geom,
    const CavitationConfig cav,
    const double* __restrict__ A,
    const CellPrimitives* __restrict__ prim,
    double* __restrict__ omega_raw,
    int32_t N,
    int32_t ns,
    double wave_speed_a,
    double A_dry,
    const DeviceTelemetry* __restrict__ tel) {

    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const CellPrimitives pi = prim[i];
    omega_raw[i] = pi.c;
    if (!tel->any_press || !tel->any_non_press) return;
    if (pi.pressurized || A[i] <= A_dry) return;

    bool near_press = false;
    double max_y = pi.y;
    const int32_t j0 = (i - ns > 0) ? (i - ns) : 0;
    const int32_t j1 = (i + ns < N - 1) ? (i + ns) : (N - 1);
    for (int32_t j = j0; j <= j1; ++j) {
        if (prim[j].pressurized) near_press = true;
        if (prim[j].y > max_y) max_y = prim[j].y;
    }
    if (i < ns && tel->left_bc_press) {
        near_press = true;
        if (tel->left_bc_y > max_y) max_y = tel->left_bc_y;
    }
    if (i + ns >= N && tel->right_bc_press) {
        near_press = true;
        if (tel->right_bc_y > max_y) max_y = tel->right_bc_y;
    }

    if (near_press) {
        const double y_thresh = geom.height;
        const double y_capped = fmin(fmax(max_y, y_thresh), 6.0 * y_thresh);
        const double y_star = y_capped + 0.001 * fmax(fabs(y_capped), 1.0);
        const double A_star = geom.area_from_piezometric_depth_cav(y_star, wave_speed_a, cav);
        const double P_star = geom.pressure_force_over_rho_cav(A_star, wave_speed_a, cav);
        const double dA_pos = A_star - A[i];
        const double dP_pos = P_star - pi.P;
        if (dA_pos > 1e-14 * geom.full_area && dP_pos > 0.0) {
            const double om = sqrt((dP_pos / dA_pos) * (A_star / A[i]));
            omega_raw[i] = fmin(fmax(om, pi.c), wave_speed_a);
        }
    }
}

__global__ void kernel_ns_taper_pass2(
    const double* __restrict__ A,
    const CellPrimitives* __restrict__ prim,
    const double* __restrict__ omega_raw,
    double* __restrict__ omega,
    double* __restrict__ block_max_speed,
    int32_t N,
    int32_t ns,
    double A_dry,
    const DeviceTelemetry* __restrict__ tel) {

    __shared__ double smem[kBlockSize];
    const int32_t tid = threadIdx.x;
    const int32_t i = blockIdx.x * blockDim.x + tid;

    double l_spd = 1e-6;
    if (i < N) {
        const CellPrimitives pi = prim[i];
        double best = omega_raw[i];
        if (tel->any_press && tel->any_non_press && !pi.pressurized && A[i] > A_dry) {
            const int32_t j0 = (i - ns > 0) ? (i - ns) : 0;
            const int32_t j1 = (i + ns < N - 1) ? (i + ns) : (N - 1);
            for (int32_t j = j0; j <= j1; ++j) {
                if (prim[j].pressurized || A[j] <= A_dry) continue;
                const int32_t dist = (j > i) ? (j - i) : (i - j);
                const double weight = 1.0 - static_cast<double>(dist) / static_cast<double>(ns + 1);
                const double cand = pi.c + weight * (omega_raw[j] - pi.c);
                if (cand > best) best = cand;
            }
        }
        omega[i] = best;
        l_spd = fabs(pi.u) + best;
    }

    smem[tid] = l_spd;
    __syncthreads();
    for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) smem[tid] = smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        if (smem[0] > block_max_speed[blockIdx.x]) block_max_speed[blockIdx.x] = smem[0];
    }
}

__global__ void kernel_finalize_max_speed(
    const double* __restrict__ b_spd,
    int32_t grid_cells,
    DeviceTelemetry* __restrict__ tel) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double ms = tel->max_speed_global;
    for (int32_t b = 0; b < grid_cells; ++b) {
        if (b_spd[b] > ms) ms = b_spd[b];
    }
    tel->max_speed_global = fmax(ms, 1e-6);
}

__global__ void kernel_compute_fluxes(
    const ConduitGeometry geom,
    const CavitationConfig cav,
    const double* __restrict__ A,
    const double* __restrict__ Q,
    const double* __restrict__ z_bed,
    const CellPrimitives* __restrict__ prim,
    const double* __restrict__ omega,
    double* __restrict__ f1,
    double* __restrict__ f2_minus,
    double* __restrict__ f2_plus,
    int32_t N,
    int32_t spatial_order,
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
            geom, cav, wave_speed_a, A_gL, Q_gL, z_gL, p_gL, A[0], Q[0], z_bed[0], prim[0],
            p_gL.c, omega[0], A_dry);
    } else if (face == N) {
        const double z_gR = z_bed[N - 1] - slope * dx;
        double A_gR = 0.0, Q_gR = 0.0;
        device_ghost_state(geom, cav, right_bc.type, right_bc.value, wave_speed_a,
                           A[N - 1], Q[N - 1], z_bed[N - 1], z_gR, A_gR, Q_gR);
        const CellPrimitives p_gR = geom.eval_primitives_cav(A_gR, Q_gR, wave_speed_a, A_dry, cav);
        fl = hlls_interface_flux_prim(
            geom, cav, wave_speed_a, A[N - 1], Q[N - 1], z_bed[N - 1], prim[N - 1], A_gR, Q_gR, z_gR, p_gR,
            omega[N - 1], p_gR.c, A_dry);
    } else if (spatial_order == 2) {
        // Shared bit-for-bit identical ITM_HD well-balanced MUSCL kernel (exact CPU parity!)
        fl = muscl_interface_flux_prim(
            geom, cav, wave_speed_a, A, Q, z_bed, prim, omega, face - 1, face, N, A_dry);
    } else {
        fl = hlls_interface_flux_prim(
            geom, cav, wave_speed_a,
            A[face - 1], Q[face - 1], z_bed[face - 1], prim[face - 1],
            A[face], Q[face], z_bed[face], prim[face],
            omega[face - 1], omega[face], A_dry);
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
    double A_dry,
    bool sealed) {

    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const double dt_over_dx = dt / dx;
    double A_new = A_in[i] - dt_over_dx * (f1[i + 1] - f1[i]);
    double Q_new = Q_in[i] - dt_over_dx * (f2_minus[i + 1] - f2_plus[i]);

    // Strict CPU parity: no unauthorized mass floor in sealed mode!
    if (A_new <= A_dry) {
        A_new = sealed ? A_dry : 0.0;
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

__global__ void kernel_ssprk2_blend(
    const double* __restrict__ A_n,
    const double* __restrict__ Q_n,
    double* __restrict__ A_stage2,
    double* __restrict__ Q_stage2,
    int32_t N) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    A_stage2[i] = 0.5 * (A_n[i] + A_stage2[i]);
    Q_stage2[i] = 0.5 * (Q_n[i] + Q_stage2[i]);
}

__global__ void kernel_accum_boundary_inflow(
    const double* __restrict__ f1,
    int32_t N,
    double weight_dt,
    DeviceTelemetry* __restrict__ tel) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        tel->cum_net_inflow += weight_dt * (f1[0] - f1[N]);
    }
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
    int64_t max_steps,
    double start_time) {

    if (!cuda_available()) {
        throw std::runtime_error("CUDA requested but no CUDA device detected");
    }

    const int32_t N = config.num_cells;
    const double dx = config.length / static_cast<double>(N);
    const int32_t grid_cells = (N + kBlockSize - 1) / kBlockSize;
    const int32_t grid_faces = (N + 1 + kBlockSize - 1) / kBlockSize;
    const bool sealed = (config.cavitation.model != CavitationModel::NoneVentilated);

    std::vector<double> z_host(N);
    const double z_start = (config.slope >= 0.0) ? (config.slope * config.length) : 0.0;
    double initial_vol = 0.0;
    for (int32_t i = 0; i < N; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * dx;
        z_host[i] = z_start - config.slope * x;
        initial_vol += A_inout[i] * dx;
    }

    double *d_A = nullptr, *d_Q = nullptr, *d_A_s1 = nullptr, *d_Q_s1 = nullptr;
    double *d_A_next = nullptr, *d_Q_next = nullptr;
    double *d_z = nullptr, *d_omega = nullptr, *d_omega_raw = nullptr;
    double *d_f1 = nullptr, *d_f2m = nullptr, *d_f2p = nullptr;
    double *d_bmax = nullptr, *d_bymax = nullptr, *d_bymin = nullptr, *d_bvf = nullptr, *d_bcvol = nullptr;
    int32_t* d_bflg = nullptr;
    CellPrimitives* d_prim = nullptr;
    DeviceTelemetry* d_tel = nullptr;

    cudaMalloc(&d_A, N * sizeof(double));
    cudaMalloc(&d_Q, N * sizeof(double));
    cudaMalloc(&d_A_s1, N * sizeof(double));
    cudaMalloc(&d_Q_s1, N * sizeof(double));
    cudaMalloc(&d_A_next, N * sizeof(double));
    cudaMalloc(&d_Q_next, N * sizeof(double));
    cudaMalloc(&d_z, N * sizeof(double));
    cudaMalloc(&d_prim, N * sizeof(CellPrimitives));
    cudaMalloc(&d_omega, N * sizeof(double));
    cudaMalloc(&d_omega_raw, N * sizeof(double));
    cudaMalloc(&d_f1, (N + 1) * sizeof(double));
    cudaMalloc(&d_f2m, (N + 1) * sizeof(double));
    cudaMalloc(&d_f2p, (N + 1) * sizeof(double));
    cudaMalloc(&d_bmax, grid_cells * sizeof(double));
    cudaMalloc(&d_bymax, grid_cells * sizeof(double));
    cudaMalloc(&d_bymin, grid_cells * sizeof(double));
    cudaMalloc(&d_bvf, grid_cells * sizeof(double));
    cudaMalloc(&d_bcvol, grid_cells * sizeof(double));
    cudaMalloc(&d_bflg, grid_cells * sizeof(int32_t));
    cudaMalloc(&d_tel, sizeof(DeviceTelemetry));

    DeviceTelemetry h_tel{0.0, -1e30, 1e30, 0.0, 0.0, 0, 0, 0, 0, 0.0, 0.0, 1e-6};
    cudaMemcpy(d_A, A_inout.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Q, Q_inout.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, z_host.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tel, &h_tel, sizeof(DeviceTelemetry), cudaMemcpyHostToDevice);

    const bool use_ns = (config.pressurization_stencil > 0 && config.cavitation.model == CavitationModel::NoneVentilated);
    double time = start_time;
    int64_t steps = 0;

    const double eff_dry = std::min(config.dry_area_eps, 1e-8 * config.geometry.full_area);
    const double n2 = config.manning_n * config.manning_n;
    const auto t0 = std::chrono::steady_clock::now();

    while (time < target_time - 1e-12 && steps < max_steps) {
        kernel_eval_primitives_and_telemetry<<<grid_cells, kBlockSize>>>(
            config.geometry, config.cavitation, d_A, d_Q, d_prim, d_omega, N, dx,
            config.wave_speed_a, eff_dry, d_bmax, d_bymax, d_bymin, d_bvf, d_bcvol, d_bflg);
        kernel_eval_ghost_and_reduce_step<<<1, 1>>>(
            config.geometry, config.cavitation, d_A, d_Q, d_z, N, dx, config.slope,
            config.wave_speed_a, eff_dry, config.left_bc, config.right_bc,
            d_bmax, d_bymax, d_bymin, d_bvf, d_bcvol, d_bflg, grid_cells, true, d_tel);

        if (use_ns) {
            kernel_ns_stencil_pass1<<<grid_cells, kBlockSize>>>(
                config.geometry, config.cavitation, d_A, d_prim, d_omega_raw, N,
                config.pressurization_stencil, config.wave_speed_a, eff_dry, d_tel);
            kernel_ns_taper_pass2<<<grid_cells, kBlockSize>>>(
                d_A, d_prim, d_omega_raw, d_omega, d_bmax, N, config.pressurization_stencil, eff_dry, d_tel);
            kernel_finalize_max_speed<<<1, 1>>>(d_bmax, grid_cells, d_tel);
        }

        // Single 8-byte scalar readback of global max wave speed for exact CFL dt
        double max_speed = 1e-6;
        cudaMemcpy(&max_speed, &d_tel->max_speed_global, sizeof(double), cudaMemcpyDeviceToHost);
        double dt = config.cfl * dx / max_speed;
        if (time + dt > target_time) dt = target_time - time;

        if (config.spatial_order == 2) {
            kernel_compute_fluxes<<<grid_faces, kBlockSize>>>(
                config.geometry, config.cavitation, d_A, d_Q, d_z, d_prim, d_omega,
                d_f1, d_f2m, d_f2p, N, 2, dx, config.slope, config.wave_speed_a, eff_dry,
                config.left_bc, config.right_bc);
            kernel_accum_boundary_inflow<<<1, 1>>>(d_f1, N, 0.5 * dt, d_tel);
            kernel_update_cells<<<grid_cells, kBlockSize>>>(
                config.geometry, d_A, d_Q, d_prim, d_f1, d_f2m, d_f2p, d_A_s1, d_Q_s1,
                N, dt, dx, n2, eff_dry, sealed);

            kernel_eval_primitives_and_telemetry<<<grid_cells, kBlockSize>>>(
                config.geometry, config.cavitation, d_A_s1, d_Q_s1, d_prim, d_omega, N, dx,
                config.wave_speed_a, eff_dry, d_bmax, d_bymax, d_bymin, d_bvf, d_bcvol, d_bflg);
            kernel_eval_ghost_and_reduce_step<<<1, 1>>>(
                config.geometry, config.cavitation, d_A_s1, d_Q_s1, d_z, N, dx, config.slope,
                config.wave_speed_a, eff_dry, config.left_bc, config.right_bc,
                d_bmax, d_bymax, d_bymin, d_bvf, d_bcvol, d_bflg, grid_cells, false, d_tel);
            if (use_ns) {
                kernel_ns_stencil_pass1<<<grid_cells, kBlockSize>>>(
                    config.geometry, config.cavitation, d_A_s1, d_prim, d_omega_raw, N,
                    config.pressurization_stencil, config.wave_speed_a, eff_dry, d_tel);
                kernel_ns_taper_pass2<<<grid_cells, kBlockSize>>>(
                    d_A_s1, d_prim, d_omega_raw, d_omega, d_bmax, N, config.pressurization_stencil, eff_dry, d_tel);
            }
            kernel_compute_fluxes<<<grid_faces, kBlockSize>>>(
                config.geometry, config.cavitation, d_A_s1, d_Q_s1, d_z, d_prim, d_omega,
                d_f1, d_f2m, d_f2p, N, 2, dx, config.slope, config.wave_speed_a, eff_dry,
                config.left_bc, config.right_bc);
            kernel_accum_boundary_inflow<<<1, 1>>>(d_f1, N, 0.5 * dt, d_tel);
            kernel_update_cells<<<grid_cells, kBlockSize>>>(
                config.geometry, d_A_s1, d_Q_s1, d_prim, d_f1, d_f2m, d_f2p, d_A_next, d_Q_next,
                N, dt, dx, n2, eff_dry, sealed);
            kernel_ssprk2_blend<<<grid_cells, kBlockSize>>>(d_A, d_Q, d_A_next, d_Q_next, N);
        } else {
            kernel_compute_fluxes<<<grid_faces, kBlockSize>>>(
                config.geometry, config.cavitation, d_A, d_Q, d_z, d_prim, d_omega,
                d_f1, d_f2m, d_f2p, N, 1, dx, config.slope, config.wave_speed_a, eff_dry,
                config.left_bc, config.right_bc);
            kernel_accum_boundary_inflow<<<1, 1>>>(d_f1, N, dt, d_tel);
            kernel_update_cells<<<grid_cells, kBlockSize>>>(
                config.geometry, d_A, d_Q, d_prim, d_f1, d_f2m, d_f2p, d_A_next, d_Q_next,
                N, dt, dx, n2, eff_dry, sealed);
        }

        std::swap(d_A, d_A_next);
        std::swap(d_Q, d_Q_next);
        time += dt;
        steps += 1;
    }

    kernel_eval_primitives_and_telemetry<<<grid_cells, kBlockSize>>>(
        config.geometry, config.cavitation, d_A, d_Q, d_prim, d_omega, N, dx,
        config.wave_speed_a, eff_dry, d_bmax, d_bymax, d_bymin, d_bvf, d_bcvol, d_bflg);
    kernel_eval_ghost_and_reduce_step<<<1, 1>>>(
        config.geometry, config.cavitation, d_A, d_Q, d_z, N, dx, config.slope,
        config.wave_speed_a, eff_dry, config.left_bc, config.right_bc,
        d_bmax, d_bymax, d_bymin, d_bvf, d_bcvol, d_bflg, grid_cells, true, d_tel);
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();

    cudaMemcpy(A_inout.data(), d_A, N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(Q_inout.data(), d_Q, N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_tel, d_tel, sizeof(DeviceTelemetry), cudaMemcpyDeviceToHost);

    cudaFree(d_A); cudaFree(d_Q); cudaFree(d_A_s1); cudaFree(d_Q_s1);
    cudaFree(d_A_next); cudaFree(d_Q_next); cudaFree(d_z); cudaFree(d_prim);
    cudaFree(d_omega); cudaFree(d_omega_raw); cudaFree(d_f1); cudaFree(d_f2m); cudaFree(d_f2p);
    cudaFree(d_bmax); cudaFree(d_bymax); cudaFree(d_bymin); cudaFree(d_bvf); cudaFree(d_bcvol);
    cudaFree(d_bflg); cudaFree(d_tel);

    double final_vol = 0.0;
    for (double Ai : A_inout) final_vol += Ai * dx;

    const double wall_sec = std::chrono::duration<double>(t1 - t0).count();
    SimulationStats stats;
    stats.final_time = time;
    stats.total_steps = steps;
    stats.initial_volume = initial_vol;
    stats.final_volume = final_vol;
    stats.cumulative_net_inflow = h_tel.cum_net_inflow;
    stats.mass_balance_error_abs = final_vol - (initial_vol + h_tel.cum_net_inflow);
    const double denom = std::max(std::fabs(initial_vol) + std::fabs(h_tel.cum_net_inflow), 1e-12);
    stats.mass_balance_error_rel = std::fabs(stats.mass_balance_error_abs) / denom;
    stats.wall_time_seconds = wall_sec;
    stats.million_cell_updates_per_sec =
        (wall_sec > 0.0) ? (static_cast<double>(steps) * static_cast<double>(N) / (wall_sec * 1e6)) : 0.0;
    stats.peak_head_ever = h_tel.peak_head_ever;
    stats.min_head_ever = h_tel.min_head_ever;
    stats.max_vapor_fraction_ever = h_tel.max_vf_ever;
    stats.max_cavity_volume_ever = h_tel.max_cav_vol_ever;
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
    int64_t max_steps,
    double start_time) {
    PipeSolver solver(config);
    solver.initialize_custom(A_inout, Q_inout);
    if (start_time > 0.0) {
        solver.sync_external_state(A_inout, Q_inout, start_time, 0, 0.0);
    }
    SimulationStats stats = solver.run_until(target_time, max_steps);
    A_inout = solver.state().A;
    Q_inout = solver.state().Q;
    return stats;
}

}  // namespace itm::gpu

#endif
