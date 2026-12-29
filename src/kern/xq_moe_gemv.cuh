#pragma once
// Batch-invariant exact rotated FP32 & Default-mode zero-xsum symmetric dp4a.s32.s32 Dense GEMV kernels
// for all 26 XQ v2.2 Blk128F16 formats (VXQ v2.1 IDs 80..92 + ATXQ v2 IDs 96..108).
#include "kern/fitq_common.cuh"
#include "kern/xq_moe_common.cuh"

namespace vx::kern::xq_k {

// 100% warp-active 2-row-per-warp (16 lanes/row = 4 blocks x 4 warp-chained quarters) exact rotated FP32 GEMV.
// Strictly batch-invariant across T = 1 / 2 / 3 / 4 / 8, 0 B stack spill.
template <int T, class EP>
__global__ void __launch_bounds__(256, 2)
xq_gemv2_f32_kernel(const GemvArgs a, const EP ep, int tier_idx, bool is_atxq) {
  constexpr int kSmWordsPerHalfWarp = (4 * kXqMaxBlockBytes + 7) / 4;

  __shared__ float sm_x[T][4][128];
  __shared__ uint32_t sm_w[16][kSmWordsPerHalfWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;        // 0 or 1 (2 rows per warp -> 16 rows/CTA!)
  const int l16 = lane & 15;          // 0..15 within half-warp
  const int bi = l16 >> 2;            // 0..3 block index
  const int q = l16 & 3;              // 0..3 quarter index
  const int r_slot = warp * 2 + r_sub;

  const int bb = xq_blk128_block_bytes(tier_idx);
  const float ctr = static_cast<float>(xq::trellis_tier_spec(tier_idx).center_u8);

  const int o = static_cast<int>(blockIdx.x) * 16 + r_slot;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      xq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[tok][bj])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = xq_stage_bytes_halfwarp<false>(wrow + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
    __syncwarp();

    const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
    float d = 0.0f;
    uint32_t qw[8];
    xq_decode_canonical_quarter_smem<-1, false>(sm_bytes + bi * bb, tier_idx, bi < rem, q, lane, d, qw);

    float bsum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) bsum[t] = 0.0f;

    if (bi < rem) {
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int col4 = xq_step_col128(is_atxq, q, st) >> 2;
        const uint32_t u = qw[st];
        const float w0 = static_cast<float>(u & 0xFFu) - ctr;
        const float w1 = static_cast<float>((u >> 8) & 0xFFu) - ctr;
        const float w2 = static_cast<float>((u >> 16) & 0xFFu) - ctr;
        const float w3 = static_cast<float>((u >> 24) & 0xFFu) - ctr;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[t][bi])[col4];
          float p = bsum[t];
          p = fmaf(w0, xf.x, p);
          p = fmaf(w1, xf.y, p);
          p = fmaf(w2, xf.z, p);
          p = fmaf(w3, xf.w, p);
          bsum[t] = p;
        }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) bsum[t] *= d;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = bsum[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && l16 == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

// Default-mode zero-xsum symmetric int8 dp4a.s32.s32 GEMV (16 rows/CTA, 100% warp active, 0 sum_a correction!).
template <int T, class EP>
__global__ void __launch_bounds__(256, (T <= 4) ? 3 : 2)
xq_gemv2_dp4a_kernel(const GemvArgs a, const EP ep, int tier_idx, bool is_atxq) {
  constexpr int kSmWordsPerHalfWarp = (4 * kXqMaxBlockBytes + 7) / 4;

  __shared__ fitq_k::FitqAct128 sm_x[T][4];
  __shared__ uint32_t sm_w[16][kSmWordsPerHalfWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;

  const int bb = xq_blk128_block_bytes(tier_idx);

  const int o = static_cast<int>(blockIdx.x) * 16 + r_slot;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      fitq_k::quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, &sm_x[tok][bj]);
    }
    __syncthreads();

    const int lead = xq_stage_bytes_halfwarp<false>(wrow + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
    __syncwarp();

    const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
    float d = 0.0f;
    uint32_t sw[8];
    xq_decode_canonical_quarter_smem<-1, true>(sm_bytes + bi * bb, tier_idx, bi < rem, q, lane, d, sw);

    int32_t idot[T];
#pragma unroll
    for (int t = 0; t < T; ++t) idot[t] = 0;

    if (bi < rem) {
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int col4 = xq_step_col128(is_atxq, q, st) >> 2;
        const int32_t ws = static_cast<int32_t>(sw[st]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
          idot[t] = dp4a_s8s8(ws, sm_x[t][bi].qs[col4], idot[t]);
        }
      }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      int32_t isum = idot[t];
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      float v = (bi < rem && q == 0) ? (static_cast<float>(isum) * (d * sm_x[t][bi].scale)) : 0.0f;
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && l16 == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <class EP>
inline void launch_xq_gemv2(int type, const GemvArgs& a, int T, cudaStream_t st, const EP& ep) {
  if (a.total_rows <= 0) return;
  const int tier_idx = xq_blk128_tier_idx(type);
  const bool is_atxq = xq_blk128_is_atxq(type);
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 15) / 16);
  const bool use_dp4a = fitq_k::dense_dp4a_enabled();
  if (use_dp4a) {
    switch (T) {
      case 1: xq_gemv2_dp4a_kernel<1, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      case 2: xq_gemv2_dp4a_kernel<2, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      case 3: xq_gemv2_dp4a_kernel<3, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      case 4: xq_gemv2_dp4a_kernel<4, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      default: xq_gemv2_dp4a_kernel<8, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
    }
  } else {
    switch (T) {
      case 1: xq_gemv2_f32_kernel<1, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      case 2: xq_gemv2_f32_kernel<2, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      case 3: xq_gemv2_f32_kernel<3, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      case 4: xq_gemv2_f32_kernel<4, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
      default: xq_gemv2_f32_kernel<8, EP><<<blocks, 256, 0, st>>>(a, ep, tier_idx, is_atxq); break;
    }
  }
}

}  // namespace vx::kern::xq_k
