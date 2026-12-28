#pragma once
// Pure-host PP V-regime (All-VRAM) prefill microbatch chunk policy + SuperChunk-Auto integration.
// Separated into a standalone header so host-only tests (-DVX_CUDA=OFF) can verify chunk selection directly.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "plan/super_chunk_policy.h"

namespace vx::gpu {

// Select the PP prefill pass chunk size in V-regime (all experts resident in VRAM across stages).
// When every stage has >= 4096 chunk and sub-chunk workspace headroom (e.g. 24-32 GB cards) and the
// prompt exceeds 2048 tokens, using chunk=4096 keeps 1 pass = 1 sub-chunk (zero extra VRAM) while
// cutting redundant MoE expert weight reads across passes by 2.6x-4x on 4K-32K prompts.
// Tight-workspace rigs (min_sub < 4096 or min_chunk < 4096) keep the conservative 1024/1536/2048 ladder.
inline int select_pp_v_regime_chunk(size_t tokens, int min_chunk, int min_sub) {
  const int legacy_target = tokens <= 24576 ? 1024 : (tokens <= 65536 ? 1536 : 2048);
  const int target = (min_chunk >= 4096 && min_sub >= 4096 && tokens > 2048) ? 4096 : legacy_target;
  return std::min(min_chunk, target);
}

// Roofline-guided SuperChunk-Auto selector for PP/All-VRAM MoE prefill passes.
// Scales the pass chunk to amortize MoE expert weight reloads (`ceil(M_ridge * E / K_top)`)
// clamped within stage workspace headroom (`min_chunk`, `min_sub`) and honoring explicit overrides.
inline int select_pp_v_regime_super_chunk(size_t tokens, int min_chunk, int min_sub,
                                          int cc_major, int cc_minor, int sm_count,
                                          uint64_t vram_total_bytes, int n_experts, int top_k,
                                          double weight_bpw = 4.5, int explicit_chunk = 0) {
  if (explicit_chunk > 0) return std::min(min_chunk, explicit_chunk);
  if (tokens == 0 || min_chunk <= 0) return std::max(0, min_chunk);
  const int base = select_pp_v_regime_chunk(tokens, min_chunk, min_sub);
  vx::plan::SuperChunkPlanInput in{};
  in.cc_major = cc_major;
  in.cc_minor = cc_minor;
  in.sm_count = sm_count;
  in.vram_total_bytes = vram_total_bytes;
  in.weight_bpw = weight_bpw;
  in.n_experts = n_experts;
  in.top_k = top_k;
  in.min_chunk = std::min(1024, min_chunk);
  in.max_chunk = min_chunk;
  in.vram_max_chunk = (min_sub >= 1024) ? std::min(min_chunk, std::max(min_sub, base)) : base;
  in.align = 256;
  const auto plan = vx::plan::plan_moe_super_chunk(in);
  return std::min(min_chunk, std::max(base, plan.chunk));
}

}  // namespace vx::gpu
