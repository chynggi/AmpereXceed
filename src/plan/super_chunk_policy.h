#pragma once
// src/plan/super_chunk_policy.h
// SuperChunk-Auto MoE Prefill Roofline Planner (`vx::plan`).
//
// Computes the hardware Tensor-Core-to-HBM arithmetic-intensity ridge batch size
//   M_ridge = ceil((tc_tflops * 1000.0 / hbm_gbs) * (weight_bpw / 16.0))
// and scales the default MoE prefill microbatch chunk size to amortize expert weight loads:
//   C_pf = clamp(align(ceil(M_ridge * E / K_top)), min_chunk, C_vram_max)
// while fitting strictly within available VRAM headroom and always respecting explicit
// user overrides (--prefill-chunk / --chunk / engine env overrides).

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "plan/hw_profile.h"

namespace vx::plan {

// Estimates effective Tensor Core prefill throughput (TFLOPS) from GPU compute capability and SM count.
// Values reflect hardware FP16 / block-scaled FP8 / INT8 Tensor Core rates used in MoE prefill GEMMs.
inline double estimate_hw_tc_tflops(int cc_major, int cc_minor, int sm_count) {
  const int cc = cc_major * 10 + cc_minor;
  const double sms = static_cast<double>(std::max(1, sm_count > 0 ? sm_count : 64));
  if (cc == 121) {
    // Grace Blackwell GB10 (sm_121a, 48 SMs): 5th-gen FP4/MXFP8 Tensor Cores
    return 200.0 * (sms / 48.0);
  }
  if (cc >= 120) {
    // GeForce / Workstation Blackwell (sm_120a, e.g. RTX 5090 170 SMs: ~419 TFLOPS FP16-F16, ~838 TFLOPS MXFP8)
    return 600.0 * (sms / 170.0);
  }
  if (cc >= 100) {
    // Datacenter Blackwell (sm_100a, e.g. B200 148 SMs)
    return 2250.0 * (sms / 148.0);
  }
  if (cc >= 90) {
    // Hopper (sm_90 / sm_90a, e.g. H100 132 SMs)
    return 989.0 * (sms / 132.0);
  }
  if (cc >= 89) {
    // Ada Lovelace (sm_89, e.g. RTX 4090 128 SMs: ~330 TFLOPS FP16-F32, ~660 TFLOPS FP8)
    return 330.0 * (sms / 128.0);
  }
  if (cc == 80) {
    // Ampere Datacenter GA100 (sm_80, e.g. A100 108 SMs)
    return 312.0 * (sms / 108.0);
  }
  if (cc >= 86) {
    // Ampere Consumer / Workstation (sm_86/87, e.g. RTX 3090 82 SMs: ~142 TFLOPS FP16 / ~284 TOPS INT8)
    return 142.0 * (sms / 82.0);
  }
  if (cc >= 75) {
    // Turing (sm_75, e.g. T4 40 SMs ~65 TFLOPS FP16 TC)
    return 65.0 * (sms / 40.0);
  }
  if (cc >= 70) {
    // Volta (sm_70, e.g. V100 80 SMs ~112 TFLOPS HMMA.884)
    return 112.0 * (sms / 80.0);
  }
  // Pascal / non-Tensor-Core fallback (e.g. P40 ~12 TFLOPS FP32 / 47 TOPS DP4A)
  return 12.0 * (sms / 30.0);
}

// Physical roofline ridge batch size per weight matrix (tokens per expert to saturate Tensor Cores):
//   arithmetic_intensity(M) = (2 * M FLOPs) / (weight_bpw / 8 bytes) = 16 * M / weight_bpw  [FLOPs/B]
//   ridge_intensity         = (tc_tflops * 1000.0) / hbm_gbs                                [FLOPs/B]
//   M_ridge                 = ceil(ridge_intensity * weight_bpw / 16.0)
inline int compute_hw_m_ridge(double tc_tflops, double hbm_gbs, double weight_bpw = 4.5) {
  const double tf = std::max(1.0, tc_tflops);
  const double bw = std::max(10.0, hbm_gbs);
  const double bpw = std::clamp(weight_bpw, 1.0, 32.0);
  const double raw = ((tf * 1000.0) / bw) * (bpw / 16.0);
  const int m = static_cast<int>(std::ceil(raw));
  return std::clamp(m, 1, 512);
}

struct SuperChunkPlanInput {
  int cc_major = 0;
  int cc_minor = 0;
  int sm_count = 0;
  uint64_t vram_total_bytes = 0;
  uint64_t vram_free_bytes = 0;
  bool integrated = false;
  double hbm_gbs = 0.0;              // 0 => estimate_unprobed_hbm_gbs(...)
  double tc_tflops = 0.0;            // 0 => estimate_hw_tc_tflops(...)
  double weight_bpw = 4.5;           // effective bits per weight for MoE experts
  int n_experts = 1;                 // total routed experts E
  int top_k = 1;                     // active experts per token K_top
  uint64_t per_token_ws_bytes = 0;   // activation/staging workspace bytes per prefill token (0 => use vram_max_chunk)
  uint64_t vram_reserve_bytes = 512ULL << 20;
  double free_vram_fraction = 0.25;  // max fraction of (free - reserve) allocated to prefill chunk workspace
  int min_chunk = 1024;
  int max_chunk = 8192;              // upper bound (e.g., max_context or engine hard ceiling)
  int vram_max_chunk = 0;            // optional explicit VRAM ceiling (>0 bounds C_vram_max)
  int align = 256;                   // chunk alignment granularity
  int explicit_chunk = 0;            // user-specified chunk size
  bool explicit_override = false;    // true => unconditionally preserve explicit_chunk
};

struct SuperChunkPlanResult {
  int chunk = 1024;
  int m_ridge = 1;
  int raw_target = 1024;
  int c_vram_max = 1024;
  double tc_tflops = 0.0;
  double hbm_gbs = 0.0;
  bool was_explicit = false;
};

inline SuperChunkPlanResult plan_moe_super_chunk(const SuperChunkPlanInput& in) {
  SuperChunkPlanResult res{};
  const int align = std::max(1, in.align);
  const int hard_max = std::max(1, in.max_chunk);

  res.hbm_gbs = (in.hbm_gbs > 0.0)
                    ? in.hbm_gbs
                    : estimate_unprobed_hbm_gbs(in.cc_major, in.cc_minor, in.vram_total_bytes, 0, in.integrated);
  res.tc_tflops = (in.tc_tflops > 0.0)
                      ? in.tc_tflops
                      : estimate_hw_tc_tflops(in.cc_major, in.cc_minor, in.sm_count);
  res.m_ridge = compute_hw_m_ridge(res.tc_tflops, res.hbm_gbs, in.weight_bpw);

  if (in.explicit_override && in.explicit_chunk > 0) {
    res.chunk = in.explicit_chunk;
    res.raw_target = in.explicit_chunk;
    res.c_vram_max = in.explicit_chunk;
    res.was_explicit = true;
    return res;
  }

  const int E = std::max(1, in.n_experts);
  const int K_top = std::max(1, std::min(in.top_k, E));
  const double expected_per_tok = static_cast<double>(res.m_ridge) * (static_cast<double>(E) / static_cast<double>(K_top));
  const int ceil_target = static_cast<int>(std::ceil(expected_per_tok));
  const int aligned_target = ((ceil_target + align - 1) / align) * align;
  res.raw_target = std::max(align, aligned_target);

  int c_vram_max = hard_max;
  if (in.vram_max_chunk > 0) {
    c_vram_max = std::min(c_vram_max, in.vram_max_chunk);
  }
  if (in.per_token_ws_bytes > 0 && in.vram_free_bytes > 0) {
    const uint64_t usable =
        (in.vram_free_bytes > in.vram_reserve_bytes) ? (in.vram_free_bytes - in.vram_reserve_bytes) : 0ULL;
    const double frac = std::clamp(in.free_vram_fraction, 0.05, 0.90);
    const uint64_t ws_budget = static_cast<uint64_t>(static_cast<double>(usable) * frac);
    const uint64_t raw_fit = ws_budget / in.per_token_ws_bytes;
    int fit_cap = static_cast<int>(std::min<uint64_t>(raw_fit, static_cast<uint64_t>(hard_max)));
    if (fit_cap >= align) {
      fit_cap = (fit_cap / align) * align;
    } else {
      fit_cap = std::min(hard_max, align);
    }
    c_vram_max = std::min(c_vram_max, std::max(1, fit_cap));
  }
  c_vram_max = std::max(1, c_vram_max);
  res.c_vram_max = c_vram_max;

  const int eff_min = std::min(std::max(1, in.min_chunk), c_vram_max);
  int chosen = std::clamp(res.raw_target, eff_min, c_vram_max);
  if (chosen >= align) {
    chosen = (chosen / align) * align;
    if (chosen < eff_min && eff_min <= c_vram_max) chosen = eff_min;
  }
  res.chunk = std::clamp(chosen, 1, c_vram_max);
  return res;
}

}  // namespace vx::plan
