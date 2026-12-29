#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/arch_decode_hooks.cuh
// HopperXceed (sm_90a) decode hooks header.
// Inherits Ampere+ sm_80+ Q8S HC / R5 cooperative kernels while exposing native Hopper
// WGMMA / TMA / PDL dispatch declarations (`hopper_kernels.h`).

#if !defined(CX_ARCH_DECODE_HOOKS_UNIFIED)
#if defined(CX_ARCH_PACK_AMPERE)
#include "ampere/arch_decode_hooks.cuh"
#else
#include "portable/arch_decode_hooks.cuh"
#endif
#endif

#include "arch/hopper/hopper_kernels.h"
#include "arch/hopper/hopper_policy.h"

namespace vx::arch::hopper_decode {

inline bool try_launch_w4a8_decode_hbm3(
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
    cudaStream_t stream,
    int cc) {
  if (!vx::arch::hopper::is_hopper_sm90(cc) || M <= 0 || M > 8) return false;
  return is_mxfp4
             ? vx::arch::hopper::hopper_launch_mxfp4_w4a8_linear(
                   d_w, row_stride_bytes, N, K, d_x_f32, ldx, d_x_f16, M,
                   out_segs, accumulate, nullptr, 0u, stream)
             : vx::arch::hopper::hopper_launch_nvfp4_w4a8_linear(
                   d_w, row_stride_bytes, N, K, d_x_f32, ldx, d_x_f16, M,
                   out_segs, accumulate, is_sp, nullptr, 0u, stream);
}

}  // namespace vx::arch::hopper_decode
