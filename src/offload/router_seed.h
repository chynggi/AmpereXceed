#pragma once
// Zero-calibration router-bias / router-weight-norm VRAM expert seeding prior (MIT pattern inspired by Amperite).
//
// When no static `--popularity` file or EWMA popularity cache exists for a MoE model, seeding initial VRAM expert
// residency in arbitrary expert-ID order (`0, 1, 2, ...`) ignores the router's learned static logit offsets and row
// norms. This header scores each layer's experts directly from the model's router bias (when non-trivial) or router
// weight row L2 norms (weighted by any pre-router input scale), producing a deterministic normalized prior `p_use`
// in (0, 1] without any calibration dataset or warm-up pass.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "core/ggml_types.h"
#include "quant/dequant.h"

namespace vx::offload {

inline bool router_seed_env_on() noexcept {
  const char* v = std::getenv("VX_ROUTER_SEED");
  return !(v && *v && std::strcmp(v, "0") == 0);
}

// Compute raw per-expert routing propensity scores for a single layer from FP32 router weights `[n_experts, d_model]`
// and optional FP32 router bias `[n_experts]` / input scale `[d_model]`.
// Returns true if the resulting scores carry non-degenerate ordering information (max > min + eps).
inline bool score_layer_experts_from_router_f32(const float* router_w,
                                                const float* router_bias,
                                                const float* router_input_scale,
                                                int n_experts,
                                                int d_model,
                                                double* out_scores) {
  if (!out_scores || n_experts <= 0) return false;
  std::fill(out_scores, out_scores + n_experts, 0.0);

  // Prefer explicit router bias when present and non-constant (directly shifts softmax logits before top-k).
  if (router_bias) {
    double b_min = 1e300, b_max = -1e300;
    bool all_finite = true;
    for (int e = 0; e < n_experts; ++e) {
      const double b = static_cast<double>(router_bias[e]);
      if (!std::isfinite(b)) {
        all_finite = false;
        break;
      }
      b_min = std::min(b_min, b);
      b_max = std::max(b_max, b);
    }
    if (all_finite && (b_max - b_min) > 1e-6) {
      const double inv_span = 1.0 / (b_max - b_min);
      for (int e = 0; e < n_experts; ++e) {
        out_scores[e] = 0.05 + 0.95 * (static_cast<double>(router_bias[e]) - b_min) * inv_span;
      }
      return true;
    }
  }

  // Fallback when no router bias exists: per-expert router weight row L2 norm (optionally weighted by router_input_scale).
  if (!router_w || d_model <= 0) return false;
  double n_min = 1e300, n_max = -1e300;
  std::vector<double> norms(static_cast<size_t>(n_experts), 0.0);
  for (int e = 0; e < n_experts; ++e) {
    const float* row = router_w + static_cast<size_t>(e) * static_cast<size_t>(d_model);
    double sum_sq = 0.0;
    for (int c = 0; c < d_model; ++c) {
      double v = static_cast<double>(row[c]);
      if (router_input_scale) v *= static_cast<double>(router_input_scale[c]);
      if (std::isfinite(v)) sum_sq += v * v;
    }
    const double nrm = std::sqrt(sum_sq);
    norms[static_cast<size_t>(e)] = nrm;
    n_min = std::min(n_min, nrm);
    n_max = std::max(n_max, nrm);
  }
  const double span = n_max - n_min;
  if (!(n_max > 0.0) || span <= 1e-6 * std::max(1.0, n_max)) return false;
  const double inv_span = 1.0 / span;
  for (int e = 0; e < n_experts; ++e) {
    out_scores[e] = 0.05 + 0.95 * (norms[static_cast<size_t>(e)] - n_min) * inv_span;
  }
  return true;
}

// Score one layer directly from a quantized or floating-point GGUF router weight tensor (`raw_w`, `[n_experts, row_bytes]`)
// plus optional FP32 bias / input scale. Returns false cleanly if `ggml_type` is unsupported or scores are degenerate.
inline bool score_layer_experts_from_gguf_router(const uint8_t* raw_w,
                                                 uint32_t ggml_type,
                                                 int64_t row_bytes,
                                                 const float* router_bias,
                                                 const float* router_input_scale,
                                                 int n_experts,
                                                 int d_model,
                                                 double* out_scores) {
  if (!out_scores || n_experts <= 0) return false;
  // Fast path: if bias alone is informative, no need to dequantize router weights.
  if (router_bias && score_layer_experts_from_router_f32(nullptr, router_bias, nullptr, n_experts, d_model, out_scores)) {
    return true;
  }
  if (!raw_w || row_bytes <= 0 || d_model <= 0) return false;
  std::vector<float> tmp_row(static_cast<size_t>(d_model), 0.0f);
  std::vector<double> norms(static_cast<size_t>(n_experts), 0.0);
  double n_min = 1e300, n_max = -1e300;
  for (int e = 0; e < n_experts; ++e) {
    const uint8_t* src = raw_w + static_cast<size_t>(e) * static_cast<size_t>(row_bytes);
    if (ggml_type == static_cast<uint32_t>(GgmlType::F32)) {
      std::memcpy(tmp_row.data(), src, static_cast<size_t>(d_model) * sizeof(float));
    } else if (quant::dequant_supported(ggml_type)) {
      try {
        quant::dequant_row(ggml_type, src, tmp_row.data(), static_cast<int64_t>(d_model));
      } catch (...) {
        return false;
      }
    } else {
      return false;
    }
    double sum_sq = 0.0;
    for (int c = 0; c < d_model; ++c) {
      double v = static_cast<double>(tmp_row[static_cast<size_t>(c)]);
      if (router_input_scale) v *= static_cast<double>(router_input_scale[c]);
      if (std::isfinite(v)) sum_sq += v * v;
    }
    const double nrm = std::sqrt(sum_sq);
    norms[static_cast<size_t>(e)] = nrm;
    n_min = std::min(n_min, nrm);
    n_max = std::max(n_max, nrm);
  }
  const double span = n_max - n_min;
  if (!(n_max > 0.0) || span <= 1e-6 * std::max(1.0, n_max)) return false;
  const double inv_span = 1.0 / span;
  for (int e = 0; e < n_experts; ++e) {
    out_scores[e] = 0.05 + 0.95 * (norms[static_cast<size_t>(e)] - n_min) * inv_span;
  }
  return true;
}

// Convert per-(layer, expert) raw router seed scores `[n_layers * n_experts]` into calibrated prior probabilities
// `p_use` in `(0, 1]` whose per-layer mean matches `min(1.0, n_used / n_experts)` while strictly preserving each
// layer's router-bias / norm ranking (and breaking exact ties deterministically by expert index).
inline std::vector<double> build_zero_cal_prior(const std::vector<double>& scores,
                                                int n_layers,
                                                int n_experts,
                                                int n_used) {
  const size_t total = static_cast<size_t>(std::max(0, n_layers)) * static_cast<size_t>(std::max(0, n_experts));
  std::vector<double> prior(total, 0.0);
  if (total == 0 || scores.size() != total) return prior;
  const double base_p = std::min(1.0, static_cast<double>(std::max(1, n_used)) / static_cast<double>(n_experts));
  for (int l = 0; l < n_layers; ++l) {
    const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
    double sum = 0.0;
    double lo = 1e300, hi = -1e300;
    for (int e = 0; e < n_experts; ++e) {
      const double s = (std::isfinite(scores[base + e]) && scores[base + e] > 0.0) ? scores[base + e] : 0.0;
      sum += s;
      lo = std::min(lo, s);
      hi = std::max(hi, s);
    }
    if (sum <= 0.0 || (hi - lo) <= 1e-12) {
      for (int e = 0; e < n_experts; ++e) prior[base + e] = base_p;
      continue;
    }
    // Keep prior strictly positive and preserve exact ordering while centering per-layer mean at base_p.
    // Amplitude +/-35% around base_p ensures high-bias experts outrank low-bias experts across layers without
    // starving entire layers of initial VRAM residency before online EWMA routing counts arrive.
    const double inv_span = 1.0 / (hi - lo);
    for (int e = 0; e < n_experts; ++e) {
      const double s = (std::isfinite(scores[base + e]) && scores[base + e] > 0.0) ? scores[base + e] : lo;
      const double u = (s - lo) * inv_span;  // [0, 1]
      const double p = base_p * (0.65 + 0.70 * u);
      prior[base + e] = std::clamp(p, 1e-6, 1.0);
    }
  }
  return prior;
}

// Rank expert indices `[0, n_experts)` descending by score (deterministic ascending index tie-break).
inline std::vector<int> rank_experts_by_score(const double* scores, int n_experts) {
  std::vector<int> idx(static_cast<size_t>(std::max(0, n_experts)));
  std::iota(idx.begin(), idx.end(), 0);
  if (!scores || n_experts <= 1) return idx;
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    const double sa = std::isfinite(scores[a]) ? scores[a] : -1e300;
    const double sb = std::isfinite(scores[b]) ? scores[b] : -1e300;
    if (sa != sb) return sa > sb;
    return a < b;
  });
  return idx;
}

}  // namespace vx::offload
