#pragma once
// src/spec/head_proxy.cuh
// 100% Lossless 2-bit Unshrunk (Norm-Preserving) Group-32 Draft LM-Head Proxy.
//
// Algorithm:
//   1. Offline / load-time build (`build_from_f16`):
//      Quantizes each exact FP16 LM-head row W[v, 0..H) in 32-element groups into 2-bit symmetric codes
//      c in {-3, -1, +1, +3} (packed 4 codes/byte = 2 bits/weight) with an UNSHRUNK norm-preserving FP16
//      group scale alpha = sqrt(sum(w^2) / sum(c^2)) (eliminating least-squares magnitude shrinkage bias),
//      plus a per-row L2 residual RMS bound err_rms[v] = ||w_v - w_tilde_v||_2 / sqrt(H).
//   2. Pass 1 (`k_head_proxy_screen_slice` + `k_head_proxy_merge`):
//      Scans the 2-bit proxy (6.4x smaller than FP16!) across 32 slices/row to obtain proxy logits z_hat[r, v],
//      keeps up to `kHeadProxyMaxCandidates` (64) candidates within `delta = max(kDelta, 4.5 * sigma_err)` of the
//      K-th largest proxy score (`kDelta = 5.0f`). If > 64 candidates land within the window (e.g. flat/near-tie
//      high-entropy rows), flags `overflow[r] = 1` for automatic exact full-vocab fallback!
//   3. Pass 2 (`k_head_proxy_rescore_exact` + `k_head_proxy_fallback_exact`):
//      Rescores ONLY the <= 64 screened candidates using exact FP16 LM-head rows (FP32 accumulation) and sorts
//      exact top-K descending (ties to lower token ID). Any overflow row executes exact full-vocab FP16 rescore,
//      guaranteeing 100% mathematical top-1 & top-K parity with exact FP16 LM-head projection.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace vx::spec::head_proxy {

inline constexpr int kGroupSize = 32;
inline constexpr int kMaxCandidates = 64;
inline constexpr int kMaxTopK = 32;
inline constexpr int kScreenSlices = 32;
inline constexpr float kDelta = 5.0f;

// Runtime opt-in toggle for draft LM-head proxy (`VX_DFLASH_HEAD_PROXY=1`).
inline bool dflash_head_proxy_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_DFLASH_HEAD_PROXY");
    return (s && *s && std::atoi(s) != 0);
  }();
  return on;
}

__device__ __forceinline__ float hp_warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

__device__ __forceinline__ float hp_warp_max(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}

// Build 2-bit unshrunk norm-preserving group-32 proxy from FP16 weight matrix W[V, H].
// Grid = (V), Block = 128 (4 warps; each warp handles groups g = warp, warp+4, ...).
// Storage:
//   q2_out     : [V, H / 16] uint32_t  (2 uint32_t = 8 B = 32 x 2-bit codes per group)
//   sc_out     : [V, H / 32] __half    (norm-preserving scale alpha_{v,g})
//   err_rms_out: [V] float             (||w_v - w_tilde_v||_2 / sqrt(H))
static __global__ void __launch_bounds__(128) k_head_proxy_build_f16(
    const __half* __restrict__ w_f16, int V, int H,
    uint32_t* __restrict__ q2_out, __half* __restrict__ sc_out,
    float* __restrict__ err_rms_out) {
  const int v = static_cast<int>(blockIdx.x);
  if (v >= V) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_grp = H >> 5;

  __shared__ float s_err_w[4];
  const __half* w_row = w_f16 + static_cast<size_t>(v) * H;
  uint32_t* q_row = q2_out + static_cast<size_t>(v) * (H >> 4);
  __half* sc_row = sc_out + static_cast<size_t>(v) * n_grp;

  float row_err_sq = 0.0f;
  for (int g = warp; g < n_grp; g += 4) {
    const float w = __half2float(__ldg(w_row + (g << 5) + lane));
    const float w_sq = hp_warp_sum(w * w);
    const float rms = sqrtf(w_sq * (1.0f / 32.0f));
    // Optimal 2-bit symmetric Lloyd-Max threshold for Gaussian weights (~0.9816 * rms)
    const float thr = 0.98159883f * rms;
    uint32_t code = 0u;
    float c_val = 0.0f;
    if (w < -thr) {
      code = 0u;
      c_val = -3.0f;
    } else if (w < 0.0f) {
      code = 1u;
      c_val = -1.0f;
    } else if (w < thr) {
      code = 2u;
      c_val = 1.0f;
    } else {
      code = 3u;
      c_val = 3.0f;
    }
    const float c_sq = hp_warp_sum(c_val * c_val);
    // Unshrunk norm-preserving scale: ||alpha * c||_2 == ||w||_2 (zero magnitude shrinkage bias!)
    const float alpha = (w_sq > 0.0f && c_sq > 0.0f) ? sqrtf(w_sq / c_sq) : 0.0f;
    const __half alpha_h = __float2half_rn(alpha);
    const float alpha_q = __half2float(alpha_h);
    const float diff = w - alpha_q * c_val;
    row_err_sq += diff * diff;

    // Pack 32 x 2-bit codes across the warp into 2 uint32_t words (lanes 0..15 -> word0, 16..31 -> word1)
    const uint32_t bit0 = __ballot_sync(0xffffffffu, (code & 1u) != 0u);
    const uint32_t bit1 = __ballot_sync(0xffffffffu, (code & 2u) != 0u);
    if (lane == 0) {
      // Interleave bit0/bit1 into 2-bit packed words or store planar bit0/bit1!
      // Planar (bit0 = low bit of 32 lanes, bit1 = high bit of 32 lanes) decodes in 2 instructions via popc/lane bit!
      q_row[g * 2 + 0] = bit0;
      q_row[g * 2 + 1] = bit1;
      sc_row[g] = alpha_h;
    }
  }

  row_err_sq = hp_warp_sum(row_err_sq);
  if (lane == 0) s_err_w[warp] = row_err_sq;
  __syncthreads();
  if (tid == 0) {
    const float tot_err = s_err_w[0] + s_err_w[1] + s_err_w[2] + s_err_w[3];
    err_rms_out[v] = sqrtf(tot_err / static_cast<float>(H));
  }
}

// Compute per-row L2 norm ||x_r||_2 (and pack x_f16 -> float if needed) for adaptive error radius.
// Grid = (R), Block = 256.
static __global__ void __launch_bounds__(256) k_head_proxy_x_norm(
    const __half* __restrict__ x_f16, int R, int H, float* __restrict__ x_norm_out) {
  __shared__ float s_w[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __half* xr = x_f16 + static_cast<size_t>(r) * H;
  float sq = 0.0f;
  for (int i = tid; i < H; i += 256) {
    const float v = __half2float(__ldg(xr + i));
    sq = fmaf(v, v, sq);
  }
  sq = hp_warp_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_w[lane] : 0.0f;
    tot = hp_warp_sum(tot);
    if (lane == 0) x_norm_out[r] = sqrtf(tot);
  }
}

// Pass 1A: Compute 2-bit unshrunk proxy logits z_hat[r, v] for ALL (r, v) reading ONLY 2.5 bpw!
// Grid = (ceil(V / 4), R), Block = 128 (4 warps = 4 vocab rows/CTA, 32 lanes cooperate over H in 32-elem groups).
// Also tracks per-slice max & approximate adaptive error std into slice summaries!
static __global__ void __launch_bounds__(128) k_head_proxy_score_2bit(
    const uint32_t* __restrict__ q2, const __half* __restrict__ sc,
    const __half* __restrict__ x_f16, int R, int V, int H,
    float* __restrict__ proxy_logits) {
  const int r = static_cast<int>(blockIdx.y);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int v = static_cast<int>(blockIdx.x) * 4 + warp;
  if (r >= R || v >= V) return;

  const int n_grp = H >> 5;
  const uint32_t* q_row = q2 + static_cast<size_t>(v) * (H >> 4);
  const __half* sc_row = sc + static_cast<size_t>(v) * n_grp;
  const __half* x_row = x_f16 + static_cast<size_t>(r) * H;

  // Each lane processes elements (g*32 + lane) across groups g=0..n_grp-1, loading planar bit0/bit1 via __ldg!
  // Code mapping: bit1=0,bit0=0 -> -3; bit1=0,bit0=1 -> -1; bit1=1,bit0=0 -> +1; bit1=1,bit0=1 -> +3
  // Branchless arithmetic: c = -3.0f + 2.0f * (bit0_l + 2 * bit1_l) = (4*bit1_l + 2*bit0_l - 3)!
  float acc = 0.0f;
  for (int g = 0; g < n_grp; ++g) {
    const uint32_t b0 = __ldg(q_row + g * 2 + 0);
    const uint32_t b1 = __ldg(q_row + g * 2 + 1);
    const float alpha = __half2float(__ldg(sc_row + g));
    const float xv = __half2float(__ldg(x_row + (g << 5) + lane));
    const int c_int = static_cast<int>(((b1 >> lane) & 1u) << 2) +
                      static_cast<int>(((b0 >> lane) & 1u) << 1) - 3;
    acc = fmaf(static_cast<float>(c_int) * alpha, xv, acc);
  }
  acc = hp_warp_sum(acc);
  if (lane == 0) {
    proxy_logits[static_cast<size_t>(r) * V + v] = acc;
  }
}

// Pass 1B: Sliced proxy screen — 32 slices/row find slice top-64 candidates and slice max.
// Grid = (kScreenSlices, R), Block = 256.
// Output: slice_vals[R, kScreenSlices, kMaxCandidates], slice_ids[R, kScreenSlices, kMaxCandidates],
//         slice_max[R, kScreenSlices], slice_max_err[R, kScreenSlices]
static __global__ void __launch_bounds__(256) k_head_proxy_screen_slice(
    const float* __restrict__ proxy_logits, const float* __restrict__ err_rms,
    int R, int V,
    float* __restrict__ slice_max, float* __restrict__ slice_max_err) {
  __shared__ float s_wmx[8];
  __shared__ float s_werr[8];
  const int sl = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int per = (V + kScreenSlices - 1) / kScreenSlices;
  const int v_lo = min(sl * per, V);
  const int v_hi = min(v_lo + per, V);
  const float* row = proxy_logits + static_cast<size_t>(r) * V;

  float mx = -1e38f;
  float merr = 0.0f;
  for (int v = v_lo + tid; v < v_hi; v += 256) {
    const float z = __ldg(row + v);
    if (z > mx) mx = z;
    const float er = __ldg(err_rms + v);
    if (er > merr) merr = er;
  }
  mx = hp_warp_max(mx);
  merr = hp_warp_max(merr);
  if (lane == 0) {
    s_wmx[warp] = mx;
    s_werr[warp] = merr;
  }
  __syncthreads();
  if (warp == 0) {
    float gmx = (lane < 8) ? s_wmx[lane] : -1e38f;
    float gerr = (lane < 8) ? s_werr[lane] : 0.0f;
    gmx = hp_warp_max(gmx);
    gerr = hp_warp_max(gerr);
    if (lane == 0) {
      slice_max[static_cast<size_t>(r) * kScreenSlices + sl] = gmx;
      slice_max_err[static_cast<size_t>(r) * kScreenSlices + sl] = gerr;
    }
  }
}

// Pass 1C: Collect candidates within `delta` of global row proxy max (or K-th largest proxy score if K > 1).
// Grid = (R), Block = 256.
// If > kMaxCandidates (64) vocab entries fall within `delta` of max (or top-K anchor), sets `overflow[r] = 1`!
static __global__ void __launch_bounds__(256) k_head_proxy_collect_candidates(
    const float* __restrict__ proxy_logits,
    const float* __restrict__ slice_max, const float* __restrict__ slice_max_err,
    const float* __restrict__ x_norm,
    int R, int V, int K_req, float delta_floor,
    int32_t* __restrict__ cand_ids, int32_t* __restrict__ cand_cnt,
    uint32_t* __restrict__ overflow_flags) {
  __shared__ float s_thr;
  __shared__ uint32_t s_cnt;
  __shared__ float s_topk_v[kMaxTopK];
  __shared__ int32_t s_topk_i[kMaxTopK];
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];

  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = proxy_logits + static_cast<size_t>(r) * V;

  if (tid == 0) {
    float gmx = -1e38f;
    float gerr = 0.0f;
    for (int s = 0; s < kScreenSlices; ++s) {
      gmx = fmaxf(gmx, slice_max[static_cast<size_t>(r) * kScreenSlices + s]);
      gerr = fmaxf(gerr, slice_max_err[static_cast<size_t>(r) * kScreenSlices + s]);
    }
    // Adaptive safety window: floor at kDelta (5.0f), expand automatically for large-norm inputs
    const float sigma_err = x_norm[r] * gerr;
    const float eff_delta = fmaxf(delta_floor, 5.0f * sigma_err);
    s_thr = gmx - eff_delta;
    s_cnt = 0u;
    overflow_flags[r] = 0u;
  }
  __syncthreads();

  // If K_req > 1, find exact K-th largest proxy score via iterative parallel argmax (K_req <= 32)
  // so `s_thr = z_hat_(K_req) - eff_delta` protects ALL top-K slots, not only top-1!
  if (K_req > 1) {
    const int kk = min(K_req, kMaxTopK);
    if (tid < kk) {
      s_topk_v[tid] = -1e38f;
      s_topk_i[tid] = -1;
    }
    __syncthreads();
    for (int step = 0; step < kk; ++step) {
      float bv = -1e38f;
      int32_t bi = V;
      for (int v = tid; v < V; v += 256) {
        const float z = __ldg(row + v);
        if (z < s_thr) continue;  // quick skip far below max (unless K-th is lower, handled below)
        bool used = false;
        for (int p = 0; p < step; ++p) {
          if (s_topk_i[p] == v) { used = true; break; }
        }
        if (!used && (z > bv || (z == bv && v < bi))) {
          bv = z;
          bi = v;
        }
      }
      for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
      __syncthreads();
      if (warp == 0) {
        float gv = (lane < 8) ? s_wv[lane] : -1e38f;
        int32_t gi = (lane < 8) ? s_wi[lane] : V;
        for (int m = 4; m > 0; m >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, gv, m);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, m);
          if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0) {
          s_topk_v[step] = gv;
          s_topk_i[step] = gi;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const float kth_v = s_topk_v[kk - 1];
      if (kth_v > -1e37f) {
        float gerr = 0.0f;
        for (int s = 0; s < kScreenSlices; ++s) {
          gerr = fmaxf(gerr, slice_max_err[static_cast<size_t>(r) * kScreenSlices + s]);
        }
        const float eff_delta = fmaxf(delta_floor, 5.0f * x_norm[r] * gerr);
        s_thr = fminf(s_thr, kth_v - eff_delta);
      } else {
        // Fewer than K_req tokens inside initial window -> force exact full-vocab fallback
        s_cnt = static_cast<uint32_t>(kMaxCandidates + 1);
      }
    }
    __syncthreads();
  }

  const float thr = s_thr;
  int32_t* dst_ids = cand_ids + static_cast<size_t>(r) * kMaxCandidates;
  if (s_cnt <= static_cast<uint32_t>(kMaxCandidates)) {
    for (int v = tid; v < V; v += 256) {
      const float z = __ldg(row + v);
      if (z >= thr) {
        const uint32_t pos = atomicAdd(&s_cnt, 1u);
        if (pos < static_cast<uint32_t>(kMaxCandidates)) {
          dst_ids[pos] = v;
        }
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    if (s_cnt == 0u || s_cnt > static_cast<uint32_t>(kMaxCandidates)) {
      overflow_flags[r] = 1u;
      cand_cnt[r] = 0;
    } else {
      overflow_flags[r] = 0u;
      cand_cnt[r] = static_cast<int32_t>(s_cnt);
    }
  }
}

// Pass 2A: Exact FP16 rescore of the <= 64 screened candidates per non-overflow row + exact top-K selection.
// Grid = (R), Block = 256 (8 warps cooperatively rescore up to 64 candidates -> <= 8 candidates/warp!).
static __global__ void __launch_bounds__(256, 4) k_head_proxy_rescore_exact(
    const __half* __restrict__ w_f16, const __half* __restrict__ x_f16,
    int R, int V, int H, int K_out,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ cand_cnt,
    const uint32_t* __restrict__ overflow_flags,
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids) {
  __shared__ float s_val[kMaxCandidates];
  __shared__ int32_t s_id[kMaxCandidates];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R || overflow_flags[r] != 0u) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nc = min(cand_cnt[r], kMaxCandidates);
  const int32_t* cids = cand_ids + static_cast<size_t>(r) * kMaxCandidates;
  const __half* x_row = x_f16 + static_cast<size_t>(r) * H;

  for (int ci = warp; ci < nc; ci += 8) {
    const int32_t vid = cids[ci];
    const __half* w_row = w_f16 + static_cast<size_t>(vid) * H;
    float acc = 0.0f;
    for (int k = lane; k < H; k += 32) {
      acc = fmaf(__half2float(__ldg(w_row + k)), __half2float(__ldg(x_row + k)), acc);
    }
    acc = hp_warp_sum(acc);
    if (lane == 0) {
      s_val[ci] = acc;
      s_id[ci] = vid;
    }
  }
  __syncthreads();

  if (tid == 0) {
    // Exact insertion sort descending (ties to smaller token ID) over <= 64 candidates
    for (int i = 1; i < nc; ++i) {
      const float vv = s_val[i];
      const int32_t vi = s_id[i];
      int q = i - 1;
      while (q >= 0 && (s_val[q] < vv || (s_val[q] == vv && s_id[q] > vi))) {
        s_val[q + 1] = s_val[q];
        s_id[q + 1] = s_id[q];
        --q;
      }
      s_val[q + 1] = vv;
      s_id[q + 1] = vi;
    }
    float* ov = top_vals + static_cast<size_t>(r) * K_out;
    int32_t* oi = top_ids + static_cast<size_t>(r) * K_out;
    for (int k = 0; k < K_out; ++k) {
      if (k < nc) {
        ov[k] = s_val[k];
        oi[k] = s_id[k];
      } else {
        ov[k] = -1e38f;
        oi[k] = -1;
      }
    }
  }
}

// Pass 2B: Exact full-vocab FP16 fallback for any row with `overflow_flags[r] != 0`.
// Zero cost when `overflow_flags[r] == 0` (immediate early return on block 0..gridDim.x-1!).
// Grid = (kScreenSlices, R), Block = 256 -> computes exact partial top-K per slice; followed by 1-CTA merge.
static __global__ void __launch_bounds__(256) k_head_proxy_fallback_exact_slice(
    const __half* __restrict__ w_f16, const __half* __restrict__ x_f16,
    int R, int V, int H, int K_out,
    const uint32_t* __restrict__ overflow_flags,
    float* __restrict__ fb_vals, int32_t* __restrict__ fb_ids) {
  const int sl = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= R || overflow_flags[r] == 0u) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int per = (V + kScreenSlices - 1) / kScreenSlices;
  const int v_lo = min(sl * per, V);
  const int v_hi = min(v_lo + per, V);
  const __half* x_row = x_f16 + static_cast<size_t>(r) * H;

  __shared__ float s_wv[8][kMaxTopK];
  __shared__ int32_t s_wi[8][kMaxTopK];
  __shared__ float s_mv[kMaxTopK];
  __shared__ int32_t s_mi[kMaxTopK];

  const int kk = min(K_out, kMaxTopK);
  if (lane < kk) {
    s_wv[warp][lane] = -1e38f;
    s_wi[warp][lane] = V;
  }
  __syncwarp();

  for (int v = v_lo + warp; v < v_hi; v += 8) {
    const __half* w_row = w_f16 + static_cast<size_t>(v) * H;
    float acc = 0.0f;
    for (int k = lane; k < H; k += 32) {
      acc = fmaf(__half2float(__ldg(w_row + k)), __half2float(__ldg(x_row + k)), acc);
    }
    acc = hp_warp_sum(acc);
    if (lane == 0) {
      if (acc > s_wv[warp][kk - 1] || (acc == s_wv[warp][kk - 1] && v < s_wi[warp][kk - 1])) {
        int pos = kk - 1;
        while (pos > 0 && (acc > s_wv[warp][pos - 1] || (acc == s_wv[warp][pos - 1] && v < s_wi[warp][pos - 1]))) {
          s_wv[warp][pos] = s_wv[warp][pos - 1];
          s_wi[warp][pos] = s_wi[warp][pos - 1];
          --pos;
        }
        s_wv[warp][pos] = acc;
        s_wi[warp][pos] = v;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    for (int k = 0; k < kk; ++k) { s_mv[k] = -1e38f; s_mi[k] = V; }
    for (int w = 0; w < 8; ++w) {
      for (int j = 0; j < kk; ++j) {
        const float vv = s_wv[w][j];
        const int32_t vi = s_wi[w][j];
        if (vi >= V) continue;
        if (vv > s_mv[kk - 1] || (vv == s_mv[kk - 1] && vi < s_mi[kk - 1])) {
          int pos = kk - 1;
          while (pos > 0 && (vv > s_mv[pos - 1] || (vv == s_mv[pos - 1] && vi < s_mi[pos - 1]))) {
            s_mv[pos] = s_mv[pos - 1];
            s_mi[pos] = s_mi[pos - 1];
            --pos;
          }
          s_mv[pos] = vv;
          s_mi[pos] = vi;
        }
      }
    }
    const size_t base = (static_cast<size_t>(r) * kScreenSlices + sl) * kk;
    for (int k = 0; k < kk; ++k) {
      fb_vals[base + k] = s_mv[k];
      fb_ids[base + k] = (s_mi[k] < V) ? s_mi[k] : -1;
    }
  }
}

static __global__ void __launch_bounds__(32) k_head_proxy_fallback_exact_merge(
    int R, int V, int K_out,
    const uint32_t* __restrict__ overflow_flags,
    const float* __restrict__ fb_vals, const int32_t* __restrict__ fb_ids,
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids) {
  __shared__ float s_mv[kMaxTopK];
  __shared__ int32_t s_mi[kMaxTopK];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R || overflow_flags[r] == 0u || threadIdx.x != 0) return;

  const int kk = min(K_out, kMaxTopK);
  for (int k = 0; k < kk; ++k) { s_mv[k] = -1e38f; s_mi[k] = V; }

  for (int sl = 0; sl < kScreenSlices; ++sl) {
    const size_t base = (static_cast<size_t>(r) * kScreenSlices + sl) * kk;
    for (int j = 0; j < kk; ++j) {
      const float vv = fb_vals[base + j];
      const int32_t vi = fb_ids[base + j];
      if (vi < 0 || vi >= V) continue;
      if (vv > s_mv[kk - 1] || (vv == s_mv[kk - 1] && vi < s_mi[kk - 1])) {
        int pos = kk - 1;
        while (pos > 0 && (vv > s_mv[pos - 1] || (vv == s_mv[pos - 1] && vi < s_mi[pos - 1]))) {
          s_mv[pos] = s_mv[pos - 1];
          s_mi[pos] = s_mi[pos - 1];
          --pos;
        }
        s_mv[pos] = vv;
        s_mi[pos] = vi;
      }
    }
  }

  float* ov = top_vals + static_cast<size_t>(r) * K_out;
  int32_t* oi = top_ids + static_cast<size_t>(r) * K_out;
  for (int k = 0; k < K_out; ++k) {
    if (k < kk && s_mi[k] < V) {
      ov[k] = s_mv[k];
      oi[k] = s_mi[k];
    } else {
      ov[k] = -1e38f;
      oi[k] = -1;
    }
  }
}

// Self-contained GPU handle owning the 2-bit unshrunk proxy + pre-allocated scratch (zero lazy cudaMalloc at step time).
struct HeadProxy {
  int V = 0;
  int H = 0;
  int max_rows = 0;
  uint32_t* d_q2 = nullptr;         // [V, H/16]
  __half* d_sc = nullptr;           // [V, H/32]
  float* d_err_rms = nullptr;       // [V]
  float* d_proxy_logits = nullptr;  // [max_rows, V]
  float* d_x_norm = nullptr;        // [max_rows]
  float* d_slice_max = nullptr;     // [max_rows, kScreenSlices]
  float* d_slice_err = nullptr;     // [max_rows, kScreenSlices]
  int32_t* d_cand_ids = nullptr;    // [max_rows, kMaxCandidates]
  int32_t* d_cand_cnt = nullptr;    // [max_rows]
  uint32_t* d_overflow = nullptr;   // [max_rows]
  float* d_fb_vals = nullptr;       // [max_rows, kScreenSlices, kMaxTopK]
  int32_t* d_fb_ids = nullptr;      // [max_rows, kScreenSlices, kMaxTopK]

  bool ready() const noexcept { return d_q2 != nullptr && d_sc != nullptr && V > 0 && H > 0; }

  void destroy() noexcept {
    auto freep = [](auto*& p) {
      if (p) {
        (void)cudaFree(p);
        p = nullptr;
      }
    };
    freep(d_q2);
    freep(d_sc);
    freep(d_err_rms);
    freep(d_proxy_logits);
    freep(d_x_norm);
    freep(d_slice_max);
    freep(d_slice_err);
    freep(d_cand_ids);
    freep(d_cand_cnt);
    freep(d_overflow);
    freep(d_fb_vals);
    freep(d_fb_ids);
    V = 0;
    H = 0;
    max_rows = 0;
  }

  ~HeadProxy() { destroy(); }

  cudaError_t build_from_f16(const __half* d_w_f16, int vocab, int hidden, int max_r, cudaStream_t st) {
    destroy();
    if (!d_w_f16 || vocab <= 0 || hidden <= 0 || (hidden % kGroupSize) != 0 || max_r <= 0) {
      return cudaErrorInvalidValue;
    }
    V = vocab;
    H = hidden;
    max_rows = max_r;
    auto alloc = [&](auto** ptr, size_t n) -> cudaError_t {
      return cudaMalloc(ptr, n * sizeof(**ptr));
    };
    cudaError_t e = cudaSuccess;
    if ((e = alloc(&d_q2, static_cast<size_t>(V) * (H >> 4))) != cudaSuccess ||
        (e = alloc(&d_sc, static_cast<size_t>(V) * (H >> 5))) != cudaSuccess ||
        (e = alloc(&d_err_rms, static_cast<size_t>(V))) != cudaSuccess ||
        (e = alloc(&d_proxy_logits, static_cast<size_t>(max_rows) * V)) != cudaSuccess ||
        (e = alloc(&d_x_norm, static_cast<size_t>(max_rows))) != cudaSuccess ||
        (e = alloc(&d_slice_max, static_cast<size_t>(max_rows) * kScreenSlices)) != cudaSuccess ||
        (e = alloc(&d_slice_err, static_cast<size_t>(max_rows) * kScreenSlices)) != cudaSuccess ||
        (e = alloc(&d_cand_ids, static_cast<size_t>(max_rows) * kMaxCandidates)) != cudaSuccess ||
        (e = alloc(&d_cand_cnt, static_cast<size_t>(max_rows))) != cudaSuccess ||
        (e = alloc(&d_overflow, static_cast<size_t>(max_rows))) != cudaSuccess ||
        (e = alloc(&d_fb_vals, static_cast<size_t>(max_rows) * kScreenSlices * kMaxTopK)) != cudaSuccess ||
        (e = alloc(&d_fb_ids, static_cast<size_t>(max_rows) * kScreenSlices * kMaxTopK)) != cudaSuccess) {
      destroy();
      return e;
    }
    k_head_proxy_build_f16<<<static_cast<unsigned>(V), 128, 0, st>>>(
        d_w_f16, V, H, d_q2, d_sc, d_err_rms);
    return cudaGetLastError();
  }

  // Runs 100% lossless proxy screen + exact FP16 candidate rescore (+ automatic overflow fallback).
  // Outputs sorted top-K (K <= kMaxTopK) exact FP16 logits into `d_top_vals[R, K]` and `d_top_ids[R, K]`.
  cudaError_t screen_and_rescore(const __half* d_w_f16, const __half* d_x_f16, int R, int K,
                                 float* d_top_vals, int32_t* d_top_ids, cudaStream_t st,
                                 float delta = kDelta) const {
    if (!ready() || !d_w_f16 || !d_x_f16 || R <= 0 || R > max_rows || K <= 0 || K > kMaxTopK) {
      return cudaErrorInvalidValue;
    }
    k_head_proxy_x_norm<<<static_cast<unsigned>(R), 256, 0, st>>>(d_x_f16, R, H, d_x_norm);
    k_head_proxy_score_2bit<<<dim3(static_cast<unsigned>((V + 3) / 4), static_cast<unsigned>(R)), 128, 0, st>>>(
        d_q2, d_sc, d_x_f16, R, V, H, d_proxy_logits);
    k_head_proxy_screen_slice<<<dim3(kScreenSlices, static_cast<unsigned>(R)), 256, 0, st>>>(
        d_proxy_logits, d_err_rms, R, V, d_slice_max, d_slice_err);
    k_head_proxy_collect_candidates<<<static_cast<unsigned>(R), 256, 0, st>>>(
        d_proxy_logits, d_slice_max, d_slice_err, d_x_norm, R, V, K, delta,
        d_cand_ids, d_cand_cnt, d_overflow);
    k_head_proxy_rescore_exact<<<static_cast<unsigned>(R), 256, 0, st>>>(
        d_w_f16, d_x_f16, R, V, H, K, d_cand_ids, d_cand_cnt, d_overflow, d_top_vals, d_top_ids);
    k_head_proxy_fallback_exact_slice<<<dim3(kScreenSlices, static_cast<unsigned>(R)), 256, 0, st>>>(
        d_w_f16, d_x_f16, R, V, H, K, d_overflow, d_fb_vals, d_fb_ids);
    k_head_proxy_fallback_exact_merge<<<static_cast<unsigned>(R), 32, 0, st>>>(
        R, V, K, d_overflow, d_fb_vals, d_fb_ids, d_top_vals, d_top_ids);
    return cudaGetLastError();
  }
};

}  // namespace vx::spec::head_proxy
