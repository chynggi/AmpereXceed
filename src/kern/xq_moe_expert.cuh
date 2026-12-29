#pragma once
// Exact Rotated FP32 Routed-Expert Kernels (dense2 track: Mode::Exact / Mode::Reproducible / kcheck, 0 spill)
// for all 26 XQ v2.2 Blk128F16 formats (VXQ v2.1 IDs 80..92 + ATXQ v2 IDs 96..108).
#include "kern/ops.cuh"
#include "kern/xq_moe_common.cuh"

namespace vx::kern::xq_k {

// 100% warp-active 2-row-per-warp (16 rows/CTA) exact rotated FP32 routed-expert Gate+Up+SwiGLU kernel.
static __global__ void __launch_bounds__(256, 3)
xq_expert_gate_up2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                          const float* x, Dims d, float* hbuf, int tier_idx, bool is_atxq) {
  constexpr int kSmWordsPerHalfWarp = (4 * kXqMaxBlockBytes + 7) / 4;

  __shared__ float sm_x[4][128];
  __shared__ uint32_t sm_w[16][kSmWordsPerHalfWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;

  const int bb = xq_blk128_block_bytes(tier_idx);
  const float ctr = static_cast<float>(xq::trellis_tier_spec(tier_idx).center_u8);

  const int j = static_cast<int>(blockIdx.x) * 16 + r_slot;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + static_cast<int64_t>(jc) * row_bytes,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const int nb = d.H >> 7;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      xq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int lead = xq_stage_bytes_halfwarp<true>(wr[m] + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
      __syncwarp();
      const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
      float sc = 0.0f;
      uint32_t qw[8];
      xq_decode_canonical_quarter_smem<-1, false>(sm_bytes + bi * bb, tier_idx, bi < rem, q, lane, sc, qw);
      float p = 0.0f;
      if (bi < rem) {
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          const int col4 = xq_step_col128(is_atxq, q, st) >> 2;
          const float4 xf = reinterpret_cast<const float4*>(sm_x[bi])[col4];
          const uint32_t u = qw[st];
          p = fmaf(static_cast<float>(u & 0xFFu) - ctr, xf.x, p);
          p = fmaf(static_cast<float>((u >> 8) & 0xFFu) - ctr, xf.y, p);
          p = fmaf(static_cast<float>((u >> 16) & 0xFFu) - ctr, xf.z, p);
          p = fmaf(static_cast<float>((u >> 24) & 0xFFu) - ctr, xf.w, p);
        }
        p *= sc;
      }
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      acc[m] += p;
      __syncwarp();
    }
    __syncthreads();
  }

  if (valid && l16 == 0) {
    hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
  }
}

// 100% warp-active 2-row-per-warp (16 rows/CTA) exact rotated FP32 routed-expert Down kernel.
static __global__ void __launch_bounds__(256, 3)
xq_expert_down2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                       int64_t down_row, const float* h, Dims d, float* out, int tier_idx, bool is_atxq) {
  constexpr int kSmWordsPerHalfWarp = (4 * kXqMaxBlockBytes + 7) / 4;

  __shared__ float sm_h[4][128];
  __shared__ uint32_t sm_w[16][kSmWordsPerHalfWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;

  const int bb = xq_blk128_block_bytes(tier_idx);
  const float ctr = static_cast<float>(xq::trellis_tier_spec(tier_idx).center_u8);

  const int o = static_cast<int>(blockIdx.x) * 16 + r_slot;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(oc) * down_row;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;
  const int nb = d.ff >> 7;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      xq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = xq_stage_bytes_halfwarp<true>(wrow + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
    __syncwarp();
    const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
    float sc = 0.0f;
    uint32_t qw[8];
    xq_decode_canonical_quarter_smem<-1, false>(sm_bytes + bi * bb, tier_idx, bi < rem, q, lane, sc, qw);
    float p = 0.0f;
    if (bi < rem) {
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int col4 = xq_step_col128(is_atxq, q, st) >> 2;
        const float4 hf = reinterpret_cast<const float4*>(sm_h[bi])[col4];
        const uint32_t u = qw[st];
        p = fmaf(static_cast<float>(u & 0xFFu) - ctr, hf.x, p);
        p = fmaf(static_cast<float>((u >> 8) & 0xFFu) - ctr, hf.y, p);
        p = fmaf(static_cast<float>((u >> 16) & 0xFFu) - ctr, hf.z, p);
        p = fmaf(static_cast<float>((u >> 24) & 0xFFu) - ctr, hf.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    acc += p;
    __syncthreads();
  }

  if (valid && l16 == 0) {
    out[static_cast<int64_t>(cell) * d.H + o] = acc;
  }
}

inline void launch_xq_expert_gate_up2(
    int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab,
    const float* x, const Dims& d, float* h, int cells, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((d.ff + 15) / 16), static_cast<unsigned>(cells));
  xq_expert_gate_up2_kernel<<<grid, 256, 0, s>>>(
      hdr, cell_ptr, slab, x, d, h, xq_blk128_tier_idx(type), xq_blk128_is_atxq(type));
}

inline void launch_xq_expert_down2(
    int type, const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab, int64_t down_row,
    const float* h, const Dims& d, float* out, int cells, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((d.H + 15) / 16), static_cast<unsigned>(cells));
  xq_expert_down2_kernel<<<grid, 256, 0, s>>>(
      hdr, cell_ptr, gu_slab, down_row, h, d, out, xq_blk128_tier_idx(type), xq_blk128_is_atxq(type));
}

}  // namespace vx::kern::xq_k
