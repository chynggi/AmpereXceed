#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/arch_pf_gemm_hook.cuh
// HopperXceed (sm_90a) prefill GEMM runtime hook.
// Routes Hopper sm_90a NVFP4 / MXFP4 W4A8-FP8, FP8 E4M3, FA3/MLA (FP16 & FP8-KV),
// MoE Grouped W4A8/FP8, and FITQ 2.0 WGMMA-s8 directly into `hopper_kernels.cu`, while falling
// through cleanly to Ampere/portable paths for legacy GGUF integer formats.

#include <cuda_runtime.h>

#include "arch/hopper/hopper_kernels.h"
#include "arch/hopper/hopper_policy.h"
#include "kern/pf_gemm.cuh"

namespace vx::arch::hopper_pf {

template <int T, bool HILO, bool L4>
inline bool try_launch_pf_ggml(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  (void)a; (void)grid; (void)s; (void)cc;
  // Ragged pf_x4-swizzled GGUF tiles fall through cleanly to Ampere sm_80+ IMMA/HMMA prefill;
  // native Hopper W4A8-FP8 (`NVFP4` / `MXFP4` -> E4M3 -> `wgmma.e4m3`), Block-FP8 WGMMA,
  // FP8-KV FA3/MLA, MoE Grouped W4A8/FP8, and FITQ 2.0 WGMMA-s8 dispatch directly via `hopper_kernels.h`.
  return false;
}

inline bool try_launch_hopper_w4a8_prefill(
    bool is_mxfp4,
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const vx::arch::hopper::HopperOutSeg4& out_segs,
    bool accumulate,
    bool is_sp,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream,
    int cc) {
  if (!vx::arch::hopper::is_hopper_sm90(cc)) return false;
  return is_mxfp4
             ? vx::arch::hopper::hopper_launch_mxfp4_w4a8_linear(
                   d_w, row_stride_bytes, N, K, d_x_f32, ldx, d_x_f16, M,
                   out_segs, accumulate, d_scratch, scratch_bytes, stream)
             : vx::arch::hopper::hopper_launch_nvfp4_w4a8_linear(
                   d_w, row_stride_bytes, N, K, d_x_f32, ldx, d_x_f16, M,
                   out_segs, accumulate, is_sp, d_scratch, scratch_bytes, stream);
}

}  // namespace vx::arch::hopper_pf
