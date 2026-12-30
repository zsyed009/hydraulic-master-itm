#pragma once

#include "itm/geometry.hpp"
#include "itm/solver.hpp"

#include <cstdint>

namespace itm::gpu {

/**
 * Reports whether this build includes compiled NVIDIA CUDA kernels and whether
 * a CUDA-capable device is present at runtime.
 */
bool cuda_available();

/**
 * GPU-accelerated single-pipe simulation entry point (Structure-of-Arrays on device).
 * When compiled without CUDA or when no GPU is detected, callers fall back cleanly
 * to the deterministic CPU OpenMP PipeSolver.
 */
SimulationStats run_pipe_cuda(
    const PipeConfig& config,
    std::vector<double>& A_inout,
    std::vector<double>& Q_inout,
    double target_time,
    int64_t max_steps,
    double start_time = 0.0);

}  // namespace itm::gpu
