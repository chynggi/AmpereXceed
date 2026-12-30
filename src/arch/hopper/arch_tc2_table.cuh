#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/arch_tc2_table.cuh
// HopperXceed (sm_90a: H100 SXM5 3.35 TB/s HBM3, H100 PCIe, H200 4.80 TB/s HBM3e)
// Static per-shape decode TC2 winner table.
//
// Accounting for Hopper's 989 TFLOPS FP16 / 1,979 TFLOPS FP8 compute-to-bandwidth ratio
// (~295 FP16 ops/byte on H100 SXM5): Tensor Core batched decode wins at T >= 2 on wide
// projections (K >= 2048 or M >= 1024) for SpecTree / DFlash2 B=16 single-weight-read batching.

namespace vx::arch::hopper_tc2 {

inline constexpr bool tc2_static_winner(int type, int K, int M, int T,
                                        int cc_major, int cc_minor,
                                        bool /*out_r2_on*/, bool force_tc2) {
  if (force_tc2) return true;
  if (cc_major != 9 || cc_minor != 0 || T < 2) return false;
  if (M <= 512 && K <= 1024) return false;

  const bool supported = (type == 8 || type == 14 || type == 13 || type == 12 ||
                          type == 23 || type == 20 || type == 21 ||
                          type == 39 || type == 40 || type == 54 || type == 30 || type == 1);
  if (!supported) return false;
  if (T >= 4) return (M >= 1024 || K >= 2048 || (M >= 512 && K >= 512));
  return (K >= 2048 && M >= 1024) || (K >= 2560) || (M >= 2048);
}

inline constexpr bool tc2_static_use_v3(int /*R*/, int /*K*/, int /*M*/, bool /*out_r2_on*/) {
  return false;
}

}  // namespace vx::arch::hopper_tc2
