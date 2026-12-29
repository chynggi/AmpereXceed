#include "gpu/gpu_fitq2_moe.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "offload/cpu_fitq2_moe.h"

namespace vx::fitq2::gpu {

namespace {

// ---- Device math helpers (0 B local memory / spill safe) ----

__device__ __forceinline__ int dp4a_u8_s8(uint32_t u_q, uint32_t s_a, int acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int out;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u_q), "r"(s_a), "r"(acc));
  return out;
#else
  int s = acc;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = static_cast<int>((u_q >> (8 * i)) & 0xFFu);
    const int a = static_cast<int>(static_cast<int8_t>((s_a >> (8 * i)) & 0xFFu));
    s += q * a;
  }
  return s;
#endif
}

__device__ __forceinline__ float d_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_apply_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(u, limit));
  }
  return d_silu(g) * u;
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float d_f16_to_f32(uint16_t bits) {
  __half h;
  memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

__device__ __forceinline__ float d_warp_max_f32(float v) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
  }
  return v;
}

__device__ __forceinline__ int32_t d_warp_sum_i32(int32_t v) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float d_warp_sum_f32(float v) {
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

// Fast branchless coarse window extractor on full 256-value tiles in SMEM (B == 32 * w_c for all 15 codes).
template <Fitq2Code CODE>
__device__ __forceinline__ uint32_t d_extract_st_full256(const uint32_t* sm, int t) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int ns = 256 / spec.V;
  constexpr int w_c = ring_word_counts(ns, spec).w_c;
  constexpr int B = ns * spec.kS_c;
  static_assert(B == 32 * w_c, "FITQ 2.0 full tile must satisfy B == 32 * w_c");
  // For t in [0..ns-1]: (t+1)*kS_c - L is in [-26 .. B-24], so one conditional +B replaces % B!
  int s0 = (t + 1) * spec.kS_c - spec.L;
  if (s0 < 0) s0 += B;
  const int j = s0 >> 5;
  const int off = s0 & 31;
  const uint32_t hi = sm[j];
  const uint32_t lo = sm[(j + 1 == w_c) ? 0 : (j + 1)];
  uint32_t st = __funnelshift_l(lo, hi, static_cast<uint32_t>(off));
  if constexpr (spec.L == 24) {
    st >>= 8;
  }
  return st;
}

// Decodes the 2 unsigned 4-byte quads (`q0` = cols 8*half+0..3, `q1` = cols 8*half+4..7)
// for output row `r_in in [0..15]` and `half in {0, 1}` of one 16x16 tile in SMEM.
__device__ __forceinline__ uint32_t d_fitq2_k0(int ph) {
  const uint32_t lo = (ph & 1) ? 0x56A38BFBu : 0xA4B0A0D3u;
  const uint32_t hi = (ph & 1) ? 0xED744423u : 0x67BC822Du;
  return (ph & 2) ? hi : lo;
}

__device__ __forceinline__ uint32_t d_fitq2_k1(int ph) {
  const uint32_t lo = (ph & 1) ? 0xE0A3BAE7u : 0xCA260199u;
  const uint32_t hi = (ph & 1) ? 0x6764AA37u : 0x30541CA5u;
  return (ph & 2) ? hi : lo;
}

template <Fitq2Code CODE>
__device__ __forceinline__ uint32_t d_decode_step4(const uint32_t* sm, const uint32_t* wf, int t) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int f_bits = spec.f_bits;
  const uint32_t st = d_extract_st_full256<CODE>(sm, t);
  const int ph = t & 3;
  const uint32_t A = st * d_fitq2_k0(ph);
  uint32_t cw = 0u;
  if constexpr (spec.family == Fitq2Family::Q2) {
    cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  } else if constexpr (spec.family == Fitq2Family::Q3) {
    const uint32_t Bw = st * d_fitq2_k1(ph);
    cw = ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
  } else {  // Q4
    const uint32_t Bw = st * d_fitq2_k1(ph);
    cw = ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) +
         ((Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu));
  }
  if constexpr (f_bits == 1) {
    // fq3: sc=1, delta=8 -> zero IMUL!
    const uint32_t fw = (wf[t >> 3] >> (t & 7)) & 0x01010101u;
    return cw + (fw << 3);
  } else if constexpr (f_bits == 2) {
    // fq3p5, fq4, fq4p5: sc=1, delta=4 -> zero IMUL!
    const uint32_t fw = (wf[t >> 2] >> ((t & 3) << 1)) & 0x03030303u;
    return cw + (fw << 2);
  } else if constexpr (f_bits == 4) {
    // fq5p5, fq6: sc=3, delta=4
    const uint32_t fw = (wf[t >> 1] >> ((t & 1) << 2)) & 0x0F0F0F0Fu;
    return cw * 3u + (fw << 2);
  } else if constexpr (f_bits > 0) {
    const uint32_t fw = extract_fine_word(wf, t, f_bits);
    return static_cast<uint32_t>(spec.sc) * cw + static_cast<uint32_t>(spec.delta) * fw;
  } else {
    return cw;
  }
}

template <Fitq2Code CODE>
__device__ __forceinline__ void d_decode_lane_2quads(
    const uint32_t* sm, int r_in, int half, uint32_t& q0, uint32_t& q1) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int V = spec.V;
  constexpr int ns = 256 / V;
  constexpr int w_c = ring_word_counts(ns, spec).w_c;

  if constexpr (V == 16) {
    const int step = r_in;
    const uint32_t st = d_extract_st_full256<CODE>(sm, step);
    const uint32_t A = st * d_fitq2_k0(step & 3);
    uint32_t S = A;
    if constexpr (spec.family == Fitq2Family::V16_TERN) {
      S = A - ((A >> 1) & 0x55555555u);
    }
    const int shift = half << 2;  // 0 or 4
    q0 = (S >> shift) & 0x03030303u;
    q1 = (S >> (shift + 2)) & 0x03030303u;
  } else if constexpr (V == 8) {
    const int step = (r_in << 1) + half;
    const uint32_t st = d_extract_st_full256<CODE>(sm, step);
    const int ph = step & 3;
    const uint32_t A = st * d_fitq2_k0(ph);
    if constexpr (spec.family == Fitq2Family::U4_V8) {
      q0 = A & 0x0F0F0F0Fu;
      q1 = (A >> 4) & 0x0F0F0F0Fu;
    } else {  // Q2 (zero IMUL!)
      const uint32_t Bw = st * d_fitq2_k1(ph);
      q0 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      q1 = (Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu);
    }
  } else {  // V == 4
    const int t0 = (r_in << 2) + (half << 1);
    const uint32_t* wf = sm + w_c;
    q0 = d_decode_step4<CODE>(sm, wf, t0);
    q1 = d_decode_step4<CODE>(sm, wf, t0 + 1);
  }
}

// Coalesced 16-byte (`uint4` when W%4==0) or 8-byte (`uint2`) load of one full 16x16 FITQ 2.0 tile into SMEM.
template <Fitq2Code CODE>
__device__ __forceinline__ void d_load_tile_smem(const uint32_t* tile_ptr, uint32_t* sm, int lane) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  if constexpr ((spec.W & 3) == 0) {
    constexpr int W4 = spec.W >> 2;
    if ((reinterpret_cast<uintptr_t>(tile_ptr) & 15u) == 0u) {
      if (lane < W4) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(tile_ptr) + lane);
        sm[4 * lane + 0] = v.x;
        sm[4 * lane + 1] = v.y;
        sm[4 * lane + 2] = v.z;
        sm[4 * lane + 3] = v.w;
      }
      __syncwarp();
      return;
    }
  }
  constexpr int W2 = spec.W >> 1;
  static_assert((spec.W & 1) == 0 && W2 <= 32, "W must be even and <= 64");
  if (lane < W2) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(tile_ptr) + lane);
    sm[2 * lane + 0] = v.x;
    sm[2 * lane + 1] = v.y;
  }
  __syncwarp();
}

// ---- FWHT & Block-128 Dynamic A8 Kernels ----

__device__ __forceinline__ void d_fwht_smem_inplace(float* sm, int rot) {
  const int half_rot = rot >> 1;
  for (int h = 1, shift = 0; h < rot; h <<= 1, ++shift) {
    for (int idx = threadIdx.x; idx < half_rot; idx += blockDim.x) {
      const int grp = idx >> shift;
      const int j = idx & (h - 1);
      const int i0 = (grp << (shift + 1)) + j;
      const int i1 = i0 + h;
      const float a = sm[i0];
      const float b = sm[i1];
      sm[i0] = a + b;
      sm[i1] = a - b;
    }
    __syncthreads();
  }
}

template <typename InT>
__global__ __launch_bounds__(256, 2) void k_fitq2_rot_in(
    const InT* __restrict__ x, int M, int K,
    const uint32_t* __restrict__ sig_in, int rot_in,
    float* __restrict__ out) {
  extern __shared__ float sm[];
  const int n_blks = K / rot_in;
  const int blk_idx = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= M || blk_idx >= n_blks) return;
  const int col0 = blk_idx * rot_in;
  const InT* x_row = x + static_cast<size_t>(row) * K + col0;
  float* o_row = out + static_cast<size_t>(row) * K + col0;

  for (int i = threadIdx.x; i < rot_in; i += blockDim.x) {
    float v;
    if constexpr (std::is_same_v<InT, __half>) {
      v = __half2float(x_row[i]);
    } else {
      v = x_row[i];
    }
    if (sig_in != nullptr) {
      const int c = col0 + i;
      if ((sig_in[c >> 5] >> (c & 31)) & 1u) v = -v;
    }
    sm[i] = v;
  }
  __syncthreads();

  d_fwht_smem_inplace(sm, rot_in);

  const float inv_sqrt = rsqrtf(static_cast<float>(rot_in));
  for (int i = threadIdx.x; i < rot_in; i += blockDim.x) {
    o_row[i] = sm[i] * inv_sqrt;
  }
}

__global__ __launch_bounds__(256, 2) void k_fitq2_inv_rot_out(
    const float* __restrict__ y_in, int M, int N,
    const uint32_t* __restrict__ sig_out, int rot_out,
    float* __restrict__ y_out, int add_to_y) {
  extern __shared__ float sm[];
  const int n_blks = N / rot_out;
  const int blk_idx = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= M || blk_idx >= n_blks) return;
  const int col0 = blk_idx * rot_out;
  const float* src = y_in + static_cast<size_t>(row) * N + col0;
  float* dst = y_out + static_cast<size_t>(row) * N + col0;

  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) {
    sm[i] = src[i];
  }
  __syncthreads();

  d_fwht_smem_inplace(sm, rot_out);

  const float inv_sqrt = rsqrtf(static_cast<float>(rot_out));
  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) {
    float v = sm[i] * inv_sqrt;
    if (sig_out != nullptr) {
      const int c = col0 + i;
      if ((sig_out[c >> 5] >> (c & 31)) & 1u) v = -v;
    }
    if (add_to_y) dst[i] += v;
    else dst[i] = v;
  }
}

__global__ __launch_bounds__(256, 2) void k_fitq2_cast_f16_to_f32(
    const __half* __restrict__ x, float* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half2float(x[i]);
}

// 1 warp per (row, a8_block); 4 warps per CTA (blockDim = 128).
__global__ __launch_bounds__(128, 4) void k_fitq2_quantize_a8(
    const float* __restrict__ x, int M, int K, int b_a8,
    int8_t* __restrict__ a_out, float* __restrict__ scale_out, int32_t* __restrict__ sum_a_out) {
  const int n_blocks = K / b_a8;
  const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_warps = M * n_blocks;
  if (warp_global >= total_warps) return;

  const int row = warp_global / n_blocks;
  const int bi = warp_global - row * n_blocks;
  const int c0 = bi * b_a8;
  const float* xr = x + static_cast<size_t>(row) * K + c0;
  int8_t* ar = a_out + static_cast<size_t>(row) * K + c0;

  float amax = 0.0f;
  for (int i = lane; i < b_a8; i += 32) {
    amax = fmaxf(amax, fabsf(xr[i]));
  }
  amax = d_warp_max_f32(amax);
  amax = fmaxf(amax, 1e-8f);
  const float s_inv = 127.0f / amax;
  const float sc = amax / 127.0f;

  int32_t local_sum = 0;
  for (int i = lane; i < b_a8; i += 32) {
    float r = rintf(__fmul_rn(xr[i], s_inv));
    r = fminf(127.0f, fmaxf(-127.0f, r));
    const int8_t q = static_cast<int8_t>(static_cast<int>(r));
    ar[i] = q;
    local_sum += static_cast<int32_t>(q);
  }
  const int32_t bsum = d_warp_sum_i32(local_sum);
  if (lane == 0) {
    scale_out[warp_global] = sc;
    sum_a_out[warp_global] = bsum;
  }
}

// ---- Dense Packed A8 Kernels (ALL 15 codes, input_major [K/16, N/16, W]) ----

template <Fitq2Code CODE, int R_TILE>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_a8(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, float unit, int add_to_y) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int64_t c2 = static_cast<int64_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][48];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_n = N >> 4;
  const int nt = blockIdx.x * 4 + warp_id;
  if (nt >= tr_n) return;

  const int m0 = blockIdx.y * R_TILE;
  if (m0 >= M) return;
  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = K / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  uint32_t* sm = sm_tiles[warp_id];

  float f_acc[R_TILE];
  #pragma unroll
  for (int r = 0; r < R_TILE; ++r) f_acc[r] = 0.0f;

  for (int bi = 0; bi < n_blocks; ++bi) {
    int blk_acc[R_TILE];
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) blk_acc[r] = 0;

    const int kt0 = bi * tiles_per_blk;
    for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
      const int kt = kt0 + t_off;
      const uint32_t* tile_ptr = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
      d_load_tile_smem<CODE>(tile_ptr, sm, lane);

      uint32_t q0, q1;
      d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);

      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        const int tok = m0 + r;
        if (tok < M) {
          const int8_t* ap = a8 + static_cast<size_t>(tok) * K + (kt << 4);
          const uint2 a2 = reinterpret_cast<const uint2*>(ap)[half];
          blk_acc[r] = dp4a_u8_s8(q0, a2.x, blk_acc[r]);
          blk_acc[r] = dp4a_u8_s8(q1, a2.y, blk_acc[r]);
        }
      }
      __syncwarp();
    }

    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      const int tok = m0 + r;
      if (tok < M) {
        const int sum_dot = blk_acc[r] + __shfl_xor_sync(0xffffffffu, blk_acc[r], 16);
        const size_t b_idx = static_cast<size_t>(tok) * n_blocks + bi;
        const int64_t centered2 = 2LL * static_cast<int64_t>(sum_dot) - c2 * static_cast<int64_t>(sum_a[b_idx]);
        f_acc[r] += static_cast<float>(centered2) * 0.5f * x_scale[b_idx];
      }
    }
  }

  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float sc = s_row[row] * unit;
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      const int tok = m0 + r;
      if (tok < M) {
        const float val = f_acc[r] * sc;
        float* dst = y_out + static_cast<size_t>(tok) * N + row;
        if (add_to_y) *dst += val;
        else *dst = val;
      }
    }
  }
}

// Small-N warp-Split-K decode kernel (M == 1, N/16 < 128): 4 warps cooperate on 1 n_tile -> 4x CTAs, zero atomics.
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_a8_smalln(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int N, int K, int b_a8, float unit, int add_to_y) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int64_t c2 = static_cast<int64_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][48];
  __shared__ float sm_red[4][16];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_n = N >> 4;
  const int nt = blockIdx.x;
  if (nt >= tr_n) return;

  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = K / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  uint32_t* sm = sm_tiles[warp_id];

  float f_acc = 0.0f;
  for (int bi = warp_id; bi < n_blocks; bi += 4) {
    int blk_acc = 0;
    const int kt0 = bi * tiles_per_blk;
    for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
      const int kt = kt0 + t_off;
      const uint32_t* tile_ptr = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
      d_load_tile_smem<CODE>(tile_ptr, sm, lane);

      uint32_t q0, q1;
      d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);

      const uint2 a2 = reinterpret_cast<const uint2*>(a8 + (kt << 4))[half];
      blk_acc = dp4a_u8_s8(q0, a2.x, blk_acc);
      blk_acc = dp4a_u8_s8(q1, a2.y, blk_acc);
      __syncwarp();
    }
    const int sum_dot = blk_acc + __shfl_xor_sync(0xffffffffu, blk_acc, 16);
    const int64_t centered2 = 2LL * static_cast<int64_t>(sum_dot) - c2 * static_cast<int64_t>(sum_a[bi]);
    f_acc += static_cast<float>(centered2) * 0.5f * x_scale[bi];
  }

  if (half == 0) {
    sm_red[warp_id][r_in] = f_acc;
  }
  __syncthreads();

  if (warp_id == 0 && half == 0) {
    const float tot = sm_red[0][r_in] + sm_red[1][r_in] + sm_red[2][r_in] + sm_red[3][r_in];
    const int row = (nt << 4) + r_in;
    const float val = tot * (s_row[row] * unit);
    if (add_to_y) y_out[row] += val;
    else y_out[row] = val;
  }
}

// Exact FP32-activation packed kernel (normative default when rot_in == 1, FORMAT.md §4).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_packed_exact(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const float* __restrict__ x_rot,
    float* __restrict__ y_out,
    int M, int N, int K, float unit, int add_to_y) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[4][48];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_n = N >> 4;
  const int tc_n = K >> 4;
  const int nt = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (nt >= tr_n || tok >= M) return;

  const int r_in = lane & 15;
  const int half = lane >> 4;
  uint32_t* sm = sm_tiles[warp_id];
  const float* x_row = x_rot + static_cast<size_t>(tok) * K;

  float acc = 0.0f;
  for (int kt = 0; kt < tc_n; ++kt) {
    const uint32_t* tile_ptr = streams + (static_cast<size_t>(kt) * tr_n + nt) * static_cast<size_t>(W);
    d_load_tile_smem<CODE>(tile_ptr, sm, lane);

    uint32_t q0, q1;
    d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);

    const float* xp = x_row + (kt << 4) + (half << 3);
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    acc += (static_cast<float>((q0 >> 0) & 0xFFu) - centre) * x0.x;
    acc += (static_cast<float>((q0 >> 8) & 0xFFu) - centre) * x0.y;
    acc += (static_cast<float>((q0 >> 16) & 0xFFu) - centre) * x0.z;
    acc += (static_cast<float>((q0 >> 24) & 0xFFu) - centre) * x0.w;
    acc += (static_cast<float>((q1 >> 0) & 0xFFu) - centre) * x1.x;
    acc += (static_cast<float>((q1 >> 8) & 0xFFu) - centre) * x1.y;
    acc += (static_cast<float>((q1 >> 16) & 0xFFu) - centre) * x1.z;
    acc += (static_cast<float>((q1 >> 24) & 0xFFu) - centre) * x1.w;
    __syncwarp();
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float val = acc * (s_row[row] * unit);
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += val;
    else *dst = val;
  }
}

// ---- Plain8 & Exact Dense Linear Kernels ----

__global__ __launch_bounds__(128, 4) void k_fitq2_plain8_a8(
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ y_out,
    int M, int N, int K, int b_a8, int add_to_y) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= N || tok >= M) return;

  const int n_blocks = K / b_a8;
  const uint8_t* wr = u8 + static_cast<size_t>(row) * K;
  const int8_t* ar = a8 + static_cast<size_t>(tok) * K;
  const float* sc_row = x_scale + static_cast<size_t>(tok) * n_blocks;
  const int32_t* sa_row = sum_a + static_cast<size_t>(tok) * n_blocks;
  const bool aligned4 = ((b_a8 & 3) == 0) && ((K & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(ar) & 3u) == 0u);

  float f_acc = 0.0f;
  for (int bi = 0; bi < n_blocks; ++bi) {
    const int c0 = bi * b_a8;
    int32_t blk_dot = 0;
    if (aligned4) {
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(wr + c0);
      const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar + c0);
      const int n4 = b_a8 >> 2;
      for (int i = lane; i < n4; i += 32) {
        blk_dot = dp4a_u8_s8(w4[i], a4[i], blk_dot);
      }
    } else {
      for (int i = lane; i < b_a8; i += 32) {
        blk_dot += static_cast<int32_t>(wr[c0 + i]) * static_cast<int32_t>(ar[c0 + i]);
      }
    }
    blk_dot = d_warp_sum_i32(blk_dot);
    if (lane == 0) {
      const int64_t centered = static_cast<int64_t>(blk_dot) - 128LL * static_cast<int64_t>(sa_row[bi]);
      f_acc += static_cast<float>(centered) * sc_row[bi];
    }
  }
  if (lane == 0) {
    const float val = f_acc * s_row[row];
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += val;
    else *dst = val;
  }
}

__global__ __launch_bounds__(128, 4) void k_fitq2_plain8_exact(
    const uint8_t* __restrict__ u8,
    const float* __restrict__ s_row,
    const float* __restrict__ x_rot,
    float* __restrict__ y_out,
    int M, int N, int K, int add_to_y) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= N || tok >= M) return;

  const uint8_t* wr = u8 + static_cast<size_t>(row) * K;
  const float* xr = x_rot + static_cast<size_t>(tok) * K;
  float acc = 0.0f;
  for (int c = lane; c < K; c += 32) {
    acc += (static_cast<float>(wr[c]) - 128.0f) * xr[c];
  }
  acc = d_warp_sum_f32(acc);
  if (lane == 0) {
    const float val = acc * s_row[row];
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += val;
    else *dst = val;
  }
}

__global__ __launch_bounds__(128, 4) void k_fitq2_exact_mat(
    const uint8_t* __restrict__ w_raw, ExactDtype dtype,
    const float* __restrict__ x, float* __restrict__ y_out,
    int M, int N, int K, int add_to_y) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= N || tok >= M) return;

  const float* xr = x + static_cast<size_t>(tok) * K;
  float acc = 0.0f;
  if (dtype == ExactDtype::F32) {
    const float* wr = reinterpret_cast<const float*>(w_raw) + static_cast<size_t>(row) * K;
    for (int c = lane; c < K; c += 32) acc += wr[c] * xr[c];
  } else if (dtype == ExactDtype::F16) {
    const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_raw) + static_cast<size_t>(row) * K;
    for (int c = lane; c < K; c += 32) acc += d_f16_to_f32(wr[c]) * xr[c];
  } else if (dtype == ExactDtype::BF16) {
    const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_raw) + static_cast<size_t>(row) * K;
    for (int c = lane; c < K; c += 32) acc += d_bf16_to_f32(wr[c]) * xr[c];
  }
  acc = d_warp_sum_f32(acc);
  if (lane == 0) {
    float* dst = y_out + static_cast<size_t>(tok) * N + row;
    if (add_to_y) *dst += acc;
    else *dst = acc;
  }
}

// ---- Mixed-Code (`1..3`+ distinct Fitq2Codes) Grouped MoE Kernels ----

__global__ __launch_bounds__(256, 1) void k_fitq2_moe_bucket(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids, int n_cells,
    int32_t* __restrict__ gu_counts, int32_t* __restrict__ down_counts,
    int32_t* __restrict__ gu_cells, int32_t* __restrict__ down_cells) {
  if (threadIdx.x < 16) {
    gu_counts[threadIdx.x] = 0;
    down_counts[threadIdx.x] = 0;
  }
  __syncthreads();

  for (int c = threadIdx.x; c < n_cells; c += blockDim.x) {
    const int e = topk_ids[c];
    if (e < 0 || e >= n_experts) continue;
    const Fitq2ExpertDesc& ex = experts[e];
    if (!ex.in_vram) continue;
    const int gu_slot = (ex.gu_kind == StorageKind::Packed) ? static_cast<int>(ex.gu_code) : 0;
    const int dn_slot = (ex.down_kind == StorageKind::Packed) ? static_cast<int>(ex.down_code) : 0;
    const int gpos = atomicAdd(&gu_counts[gu_slot], 1);
    gu_cells[gu_slot * n_cells + gpos] = c;
    const int dpos = atomicAdd(&down_counts[dn_slot], 1);
    down_cells[dn_slot * n_cells + dpos] = c;
  }
}

// Fused gate_up [2*I, H] + SwiGLU (or clamped SwiGLU) -> d_moe_mid[c, I] for one Fitq2Code bucket.
// Runs with ZERO D2H sync (blockIdx.y checks gu_counts[CODE]).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_gate_up_fused(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids, int top_k,
    const int32_t* __restrict__ gu_counts,
    const int32_t* __restrict__ gu_cells, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
  constexpr int kSlot = static_cast<int>(CODE);
  if (static_cast<int>(blockIdx.y) >= gu_counts[kSlot]) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int64_t c2 = static_cast<int64_t>(spec.c256) / 128;

  __shared__ uint32_t sm_tiles[4][48];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_i = I >> 4;
  const int tr_2i = tr_i << 1;
  const int nt = blockIdx.x * 4 + warp_id;
  if (nt >= tr_i) return;

  const int cell = gu_cells[kSlot * n_cells + blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];

  const int r_in = lane & 15;
  const int half = lane >> 4;
  const int n_blocks = H / b_a8;
  const int tiles_per_blk = b_a8 >> 4;
  uint32_t* sm = sm_tiles[warp_id];

  const int8_t* a_row = x_a8 + static_cast<size_t>(tok) * H;
  const float* sc_row = x_scale + static_cast<size_t>(tok) * n_blocks;
  const int32_t* sa_row = x_sum_a + static_cast<size_t>(tok) * n_blocks;
  const bool fused = (ex.fused_gate_up != 0);
  const int stride_tiles = fused ? tr_2i : tr_i;
  const uint32_t* g_base = ex.d_gu_streams;
  const uint32_t* u_base = fused ? (ex.d_gu_streams + static_cast<size_t>(tr_i) * static_cast<size_t>(W)) : ex.d_up_streams;
  const float* g_srow = ex.d_gu_s_row;
  const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
  const float g_unit = ex.gu_unit;
  const float u_unit = fused ? ex.gu_unit : ex.up_unit;

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  for (int bi = 0; bi < n_blocks; ++bi) {
    int g_blk = 0;
    int u_blk = 0;
    const int kt0 = bi * tiles_per_blk;
    for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
      const int kt = kt0 + t_off;
      const uint2 a2 = reinterpret_cast<const uint2*>(a_row + (kt << 4))[half];
      const size_t tile_off = (static_cast<size_t>(kt) * stride_tiles + nt) * static_cast<size_t>(W);

      // Gate tile (row block nt)
      d_load_tile_smem<CODE>(g_base + tile_off, sm, lane);
      uint32_t q0, q1;
      d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
      g_blk = dp4a_u8_s8(q0, a2.x, g_blk);
      g_blk = dp4a_u8_s8(q1, a2.y, g_blk);
      __syncwarp();

      // Up tile (row block nt in fused+tr_i or separate w3) — reuses `a2` right in registers!
      d_load_tile_smem<CODE>(u_base + tile_off, sm, lane);
      d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
      u_blk = dp4a_u8_s8(q0, a2.x, u_blk);
      u_blk = dp4a_u8_s8(q1, a2.y, u_blk);
      __syncwarp();
    }

    const int g_dot = g_blk + __shfl_xor_sync(0xffffffffu, g_blk, 16);
    const int u_dot = u_blk + __shfl_xor_sync(0xffffffffu, u_blk, 16);
    const int64_t sa = static_cast<int64_t>(sa_row[bi]);
    const float xsc = sc_row[bi];
    g_acc += static_cast<float>(2LL * static_cast<int64_t>(g_dot) - c2 * sa) * 0.5f * xsc;
    u_acc += static_cast<float>(2LL * static_cast<int64_t>(u_dot) - c2 * sa) * 0.5f * xsc;
  }

  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float g = g_acc * (g_srow[row] * g_unit);
    const float u = u_acc * (u_srow[row] * u_unit);
    d_moe_mid[static_cast<size_t>(cell) * I + row] = d_apply_swiglu(g, u, swiglu_limit);
  }
}

// Plain8 fused gate_up + SwiGLU bucket (slot 0).
__global__ __launch_bounds__(128, 4) void k_fitq2_moe_gate_up_plain8(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids, int top_k,
    const int32_t* __restrict__ gu_counts,
    const int32_t* __restrict__ gu_cells, int n_cells,
    const int8_t* __restrict__ x_a8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum_a,
    int H, int I, int b_a8, float swiglu_limit,
    float* __restrict__ d_moe_mid) {
  if (static_cast<int>(blockIdx.y) >= gu_counts[0]) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= I) return;

  const int cell = gu_cells[blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];
  const int n_blocks = H / b_a8;
  const bool fused = (ex.fused_gate_up != 0);
  const uint8_t* gw = ex.d_gu_u8 + static_cast<size_t>(row) * H;
  const uint8_t* uw = (fused ? (ex.d_gu_u8 + static_cast<size_t>(I + row) * H)
                             : (ex.d_up_u8 + static_cast<size_t>(row) * H));
  const float* g_srow = ex.d_gu_s_row;
  const float* u_srow = fused ? (ex.d_gu_s_row + I) : ex.d_up_s_row;
  const int8_t* ar = x_a8 + static_cast<size_t>(tok) * H;
  const float* sc_row = x_scale + static_cast<size_t>(tok) * n_blocks;
  const int32_t* sa_row = x_sum_a + static_cast<size_t>(tok) * n_blocks;

  float g_acc = 0.0f, u_acc = 0.0f;
  for (int bi = 0; bi < n_blocks; ++bi) {
    const int c0 = bi * b_a8;
    int32_t gd = 0, ud = 0;
    const uint32_t* gw4 = reinterpret_cast<const uint32_t*>(gw + c0);
    const uint32_t* uw4 = reinterpret_cast<const uint32_t*>(uw + c0);
    const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar + c0);
    const int n4 = b_a8 >> 2;
    for (int i = lane; i < n4; i += 32) {
      const uint32_t av = a4[i];
      gd = dp4a_u8_s8(gw4[i], av, gd);
      ud = dp4a_u8_s8(uw4[i], av, ud);
    }
    gd = d_warp_sum_i32(gd);
    ud = d_warp_sum_i32(ud);
    if (lane == 0) {
      const int64_t off = 128LL * static_cast<int64_t>(sa_row[bi]);
      g_acc += static_cast<float>(static_cast<int64_t>(gd) - off) * sc_row[bi];
      u_acc += static_cast<float>(static_cast<int64_t>(ud) - off) * sc_row[bi];
    }
  }
  if (lane == 0) {
    const float g = g_acc * g_srow[row];
    const float u = u_acc * u_srow[row];
    d_moe_mid[static_cast<size_t>(cell) * I + row] = d_apply_swiglu(g, u, swiglu_limit);
  }
}

// Per-cell down-input FWHT rotation in-place (for VRAM experts where `down_rot_in > 1`).
// Grid: (max_blks, n_cells), dynamic SMEM: max_rot * sizeof(float).
__global__ __launch_bounds__(256, 2) void k_fitq2_moe_mid_rot_in(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids, int n_cells, int I,
    float* __restrict__ d_moe_mid) {
  extern __shared__ float sm[];
  const int cell = blockIdx.y;
  if (cell >= n_cells) return;
  const int e = topk_ids[cell];
  if (e < 0 || e >= n_experts) return;
  const Fitq2ExpertDesc& ex = experts[e];
  if (!ex.in_vram || ex.down_rot_in <= 1) return;

  const int rot = ex.down_rot_in;
  const int n_blks = I / rot;
  const int blk_idx = blockIdx.x;
  if (blk_idx >= n_blks) return;

  const int col0 = blk_idx * rot;
  float* row = d_moe_mid + static_cast<size_t>(cell) * I + col0;
  const uint32_t* sig = ex.d_down_sig_in;

  for (int i = threadIdx.x; i < rot; i += blockDim.x) {
    float v = row[i];
    if (sig != nullptr) {
      const int c = col0 + i;
      if ((sig[c >> 5] >> (c & 31)) & 1u) v = -v;
    }
    sm[i] = v;
  }
  __syncthreads();

  d_fwht_smem_inplace(sm, rot);

  const float inv_sqrt = rsqrtf(static_cast<float>(rot));
  for (int i = threadIdx.x; i < rot; i += blockDim.x) {
    row[i] = sm[i] * inv_sqrt;
  }
}

// Grouped MoE down projection for one Fitq2Code bucket.
// When `write_tmp == 0`, scales by routing weight and atomicAdds directly into `y_out[tok, H]`.
// When `write_tmp == 1` (used when any expert has `down_rot_out > 1`), writes into `d_down_tmp[cell, H]`.
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 2) void k_fitq2_moe_down(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ down_counts,
    const int32_t* __restrict__ down_cells, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
  constexpr int kSlot = static_cast<int>(CODE);
  if (static_cast<int>(blockIdx.y) >= down_counts[kSlot]) return;

  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int W = spec.W;
  constexpr int64_t c2 = static_cast<int64_t>(spec.c256) / 128;
  constexpr float centre = spec.centre;

  __shared__ uint32_t sm_tiles[4][48];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tr_h = H >> 4;
  const int nt = blockIdx.x * 4 + warp_id;
  if (nt >= tr_h) return;

  const int cell = down_cells[kSlot * n_cells + blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];

  const int r_in = lane & 15;
  const int half = lane >> 4;
  uint32_t* sm = sm_tiles[warp_id];
  const uint32_t* streams = ex.d_down_streams;
  const float* down_srow = ex.d_down_s_row;
  const float down_unit = ex.down_unit;
  const int down_rot_in = ex.down_rot_in;
  const int down_rot_out = ex.down_rot_out;

  float f_acc = 0.0f;
  if (down_rot_in > 1) {
    const int n_blocks = I / b_a8;
    const int tiles_per_blk = b_a8 >> 4;
    const int8_t* a_row = mid_a8 + static_cast<size_t>(cell) * I;
    const float* sc_row = mid_scale + static_cast<size_t>(cell) * n_blocks;
    const int32_t* sa_row = mid_sum_a + static_cast<size_t>(cell) * n_blocks;
    for (int bi = 0; bi < n_blocks; ++bi) {
      int blk_acc = 0;
      const int kt0 = bi * tiles_per_blk;
      for (int t_off = 0; t_off < tiles_per_blk; ++t_off) {
        const int kt = kt0 + t_off;
        const uint32_t* ptr = streams + (static_cast<size_t>(kt) * tr_h + nt) * static_cast<size_t>(W);
        d_load_tile_smem<CODE>(ptr, sm, lane);
        uint32_t q0, q1;
        d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
        const uint2 a2 = reinterpret_cast<const uint2*>(a_row + (kt << 4))[half];
        blk_acc = dp4a_u8_s8(q0, a2.x, blk_acc);
        blk_acc = dp4a_u8_s8(q1, a2.y, blk_acc);
        __syncwarp();
      }
      const int sum_dot = blk_acc + __shfl_xor_sync(0xffffffffu, blk_acc, 16);
      const int64_t centered2 = 2LL * static_cast<int64_t>(sum_dot) - c2 * static_cast<int64_t>(sa_row[bi]);
      f_acc += static_cast<float>(centered2) * 0.5f * sc_row[bi];
    }
  } else {
    // Exact FP32 activation path when down_rot_in == 1 (normative FORMAT.md §4).
    const int tc_i = I >> 4;
    const float* xr = mid_f32 + static_cast<size_t>(cell) * I;
    for (int kt = 0; kt < tc_i; ++kt) {
      const uint32_t* ptr = streams + (static_cast<size_t>(kt) * tr_h + nt) * static_cast<size_t>(W);
      d_load_tile_smem<CODE>(ptr, sm, lane);
      uint32_t q0, q1;
      d_decode_lane_2quads<CODE>(sm, r_in, half, q0, q1);
      const float* xp = xr + (kt << 4) + (half << 3);
      const float4 x0 = *reinterpret_cast<const float4*>(xp);
      const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
      f_acc += (static_cast<float>((q0 >> 0) & 0xFFu) - centre) * x0.x;
      f_acc += (static_cast<float>((q0 >> 8) & 0xFFu) - centre) * x0.y;
      f_acc += (static_cast<float>((q0 >> 16) & 0xFFu) - centre) * x0.z;
      f_acc += (static_cast<float>((q0 >> 24) & 0xFFu) - centre) * x0.w;
      f_acc += (static_cast<float>((q1 >> 0) & 0xFFu) - centre) * x1.x;
      f_acc += (static_cast<float>((q1 >> 8) & 0xFFu) - centre) * x1.y;
      f_acc += (static_cast<float>((q1 >> 16) & 0xFFu) - centre) * x1.z;
      f_acc += (static_cast<float>((q1 >> 24) & 0xFFu) - centre) * x1.w;
      __syncwarp();
    }
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 16);
  }

  if (half == 0) {
    const int row = (nt << 4) + r_in;
    const float val = f_acc * (down_srow[row] * down_unit);
    if (use_tmp_for_rot_out && down_rot_out > 1) {
      d_down_tmp[static_cast<size_t>(cell) * H + row] = val;
    } else {
      atomicAdd(&y_out[static_cast<size_t>(tok) * H + row], topk_weights[cell] * val);
    }
  }
}

__global__ __launch_bounds__(128, 4) void k_fitq2_moe_down_plain8(
    const Fitq2ExpertDesc* __restrict__ experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int top_k,
    const int32_t* __restrict__ down_counts,
    const int32_t* __restrict__ down_cells, int n_cells,
    const int8_t* __restrict__ mid_a8,
    const float* __restrict__ mid_scale,
    const int32_t* __restrict__ mid_sum_a,
    const float* __restrict__ mid_f32,
    int H, int I, int b_a8,
    float* __restrict__ y_out,
    float* __restrict__ d_down_tmp,
    int use_tmp_for_rot_out) {
  if (static_cast<int>(blockIdx.y) >= down_counts[0]) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= H) return;

  const int cell = down_cells[blockIdx.y];
  const int tok = cell / top_k;
  const int e = topk_ids[cell];
  const Fitq2ExpertDesc& ex = experts[e];
  const uint8_t* wr = ex.d_down_u8 + static_cast<size_t>(row) * I;

  float f_acc = 0.0f;
  if (ex.down_rot_in > 1) {
    const int n_blocks = I / b_a8;
    const int8_t* ar = mid_a8 + static_cast<size_t>(cell) * I;
    const float* sc_row = mid_scale + static_cast<size_t>(cell) * n_blocks;
    const int32_t* sa_row = mid_sum_a + static_cast<size_t>(cell) * n_blocks;
    for (int bi = 0; bi < n_blocks; ++bi) {
      const int c0 = bi * b_a8;
      int32_t dot = 0;
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(wr + c0);
      const uint32_t* a4 = reinterpret_cast<const uint32_t*>(ar + c0);
      const int n4 = b_a8 >> 2;
      for (int i = lane; i < n4; i += 32) dot = dp4a_u8_s8(w4[i], a4[i], dot);
      dot = d_warp_sum_i32(dot);
      if (lane == 0) {
        f_acc += static_cast<float>(static_cast<int64_t>(dot) - 128LL * static_cast<int64_t>(sa_row[bi])) * sc_row[bi];
      }
    }
  } else {
    const float* xr = mid_f32 + static_cast<size_t>(cell) * I;
    for (int c = lane; c < I; c += 32) f_acc += (static_cast<float>(wr[c]) - 128.0f) * xr[c];
    f_acc = d_warp_sum_f32(f_acc);
  }
  if (lane == 0) {
    const float val = f_acc * ex.d_down_s_row[row];
    if (use_tmp_for_rot_out && ex.down_rot_out > 1) {
      d_down_tmp[static_cast<size_t>(cell) * H + row] = val;
    } else {
      atomicAdd(&y_out[static_cast<size_t>(tok) * H + row], topk_weights[cell] * val);
    }
  }
}

// Inverse output rotation + weighted scatter-add for MoE experts with `down_rot_out > 1`.
__global__ __launch_bounds__(256, 2) void k_fitq2_moe_down_inv_rot_scatter(
    const Fitq2ExpertDesc* __restrict__ experts, int n_experts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int top_k, int n_cells, int H,
    const float* __restrict__ d_down_tmp,
    float* __restrict__ y_out) {
  extern __shared__ float sm[];
  const int cell = blockIdx.y;
  if (cell >= n_cells) return;
  const int e = topk_ids[cell];
  if (e < 0 || e >= n_experts) return;
  const Fitq2ExpertDesc& ex = experts[e];
  if (!ex.in_vram || ex.down_rot_out <= 1) return;

  const int rot = ex.down_rot_out;
  const int n_blks = H / rot;
  const int blk_idx = blockIdx.x;
  if (blk_idx >= n_blks) return;

  const int col0 = blk_idx * rot;
  const float* src = d_down_tmp + static_cast<size_t>(cell) * H + col0;
  for (int i = threadIdx.x; i < rot; i += blockDim.x) sm[i] = src[i];
  __syncthreads();

  d_fwht_smem_inplace(sm, rot);

  const int tok = cell / top_k;
  const float w = topk_weights[cell];
  const float inv_sqrt = rsqrtf(static_cast<float>(rot));
  const uint32_t* sig = ex.d_down_sig_out;
  float* dst = y_out + static_cast<size_t>(tok) * H + col0;

  for (int i = threadIdx.x; i < rot; i += blockDim.x) {
    float v = sm[i] * inv_sqrt;
    if (sig != nullptr) {
      const int c = col0 + i;
      if ((sig[c >> 5] >> (c & 31)) & 1u) v = -v;
    }
    atomicAdd(&dst[i], w * v);
  }
}

// ---- GPU Table Gather Kernels (`exact` F32/F16/BF16, `int8row`, `packedrow` all 15 codes) ----

__global__ __launch_bounds__(128, 4) void k_fitq2_table_gather_simple(
    Fitq2TableDesc tbl, const int64_t* __restrict__ row_ids, int count, float* __restrict__ out) {
  const int item = blockIdx.y;
  if (item >= count) return;
  const int64_t r = row_ids[item];
  if (r < 0 || r >= tbl.rows) return;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= tbl.dim) return;

  float v = 0.0f;
  if (tbl.kind == StorageKind::Int8Row) {
    const float sc = d_f16_to_f32(tbl.d_scales_f16[r]);
    v = sc * (static_cast<float>(tbl.d_u8[static_cast<size_t>(r) * tbl.dim + col]) - 128.0f);
  } else if (tbl.kind == StorageKind::Exact) {
    const size_t idx = static_cast<size_t>(r) * tbl.dim + col;
    if (tbl.exact_dtype == ExactDtype::F32) {
      v = reinterpret_cast<const float*>(tbl.d_u8)[idx];
    } else if (tbl.exact_dtype == ExactDtype::F16) {
      v = d_f16_to_f32(reinterpret_cast<const uint16_t*>(tbl.d_u8)[idx]);
    } else if (tbl.exact_dtype == ExactDtype::BF16) {
      v = d_bf16_to_f32(reinterpret_cast<const uint16_t*>(tbl.d_u8)[idx]);
    }
  }
  out[static_cast<size_t>(item) * tbl.dim + col] = v;
}

// 1 warp per (item, ring) with SMEM word cache (zero stack array -> 0 B spill!).
template <Fitq2Code CODE>
__global__ __launch_bounds__(128, 4) void k_fitq2_table_gather_packedrow(
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ scales_f16,
    int64_t rows, int dim, float unit,
    const int64_t* __restrict__ row_ids, int count,
    float* __restrict__ out) {
  constexpr Fitq2CodeSpec spec = fitq2_code_spec_value(CODE);
  constexpr int V = spec.V;
  constexpr int nq = V >> 2;

  __shared__ uint32_t sm_w[4][48];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nfull = dim / 256;
  const int rem = dim % 256;
  const int nrings = nfull + (rem > 0 ? 1 : 0);
  const int rw = row_words(dim, spec);

  const int global_warp = blockIdx.x * 4 + warp_id;
  if (global_warp >= count * nrings) return;
  const int item = global_warp / nrings;
  const int ri = global_warp - item * nrings;
  const int64_t r = row_ids[item];
  if (r < 0 || r >= rows) return;

  const int nvals = (ri < nfull) ? 256 : rem;
  const int ns = nvals / V;
  const RingWordCounts rc = ring_word_counts(ns, spec);
  const int nw = rc.total();
  const uint32_t* src_w = streams + static_cast<size_t>(r) * rw + static_cast<size_t>(ri) * spec.W;
  uint32_t* sm = sm_w[warp_id];
  for (int i = lane; i < nw; i += 32) sm[i] = src_w[i];
  __syncwarp();

  const float sc = d_f16_to_f32(scales_f16[r]);
  const uint32_t* wf = sm + rc.w_c;
  float* dst_base = out + static_cast<size_t>(item) * dim + ri * 256;

  for (int t = lane; t < ns; t += 32) {
    const uint32_t st = extract_coarse_window(sm, rc.w_c, ns, spec.kS_c, spec.L, t);
    const int ph = t & 3;
    const uint32_t A = st * d_fitq2_k0(ph);
    const uint32_t Bw = st * d_fitq2_k1(ph);
    const uint32_t fw = spec.is_split() ? extract_fine_word(wf, t, spec.f_bits) : 0u;
    #pragma unroll
    for (int qi = 0; qi < nq; ++qi) {
      const uint32_t cw = decode_coarse_quad(spec.family, A, Bw, qi);
      uint32_t q_pack = cw;
      if constexpr (spec.f_bits > 0) {
        q_pack = static_cast<uint32_t>(spec.sc) * cw + static_cast<uint32_t>(spec.delta) * fw;
      }
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const uint8_t qv = static_cast<uint8_t>((q_pack >> (8 * e)) & 0xFFu);
        dst_base[t * V + 4 * qi + e] = dequant_q_f32(qv, spec, unit, sc);
      }
    }
  }
}

// ---- Dispatch Helpers ----

template <typename Fn>
cudaError_t dispatch_fitq2_code(Fitq2Code code, Fn&& fn) {
  switch (code) {
    case Fitq2Code::FQ0P5:  return fn.template operator()<Fitq2Code::FQ0P5>();
    case Fitq2Code::FQ0P75: return fn.template operator()<Fitq2Code::FQ0P75>();
    case Fitq2Code::FQ1:    return fn.template operator()<Fitq2Code::FQ1>();
    case Fitq2Code::FQ1P25: return fn.template operator()<Fitq2Code::FQ1P25>();
    case Fitq2Code::FQ1P5:  return fn.template operator()<Fitq2Code::FQ1P5>();
    case Fitq2Code::FQ1P75: return fn.template operator()<Fitq2Code::FQ1P75>();
    case Fitq2Code::FQ2:    return fn.template operator()<Fitq2Code::FQ2>();
    case Fitq2Code::FQ2P5:  return fn.template operator()<Fitq2Code::FQ2P5>();
    case Fitq2Code::FQ3:    return fn.template operator()<Fitq2Code::FQ3>();
    case Fitq2Code::FQ3P5:  return fn.template operator()<Fitq2Code::FQ3P5>();
    case Fitq2Code::FQ4:    return fn.template operator()<Fitq2Code::FQ4>();
    case Fitq2Code::FQ4P5:  return fn.template operator()<Fitq2Code::FQ4P5>();
    case Fitq2Code::FQ5:    return fn.template operator()<Fitq2Code::FQ5>();
    case Fitq2Code::FQ5P5:  return fn.template operator()<Fitq2Code::FQ5P5>();
    case Fitq2Code::FQ6:    return fn.template operator()<Fitq2Code::FQ6>();
    default: return cudaErrorInvalidValue;
  }
}

template <typename T>
cudaError_t grow_buf(T*& ptr, size_t& cap, size_t need) {
  if (need <= cap && ptr != nullptr) return cudaSuccess;
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
    cap = 0;
  }
  const size_t alloc_n = (need < 256u) ? 256u : need;
  const cudaError_t err = cudaMalloc(&ptr, alloc_n * sizeof(T));
  if (err != cudaSuccess) return err;
  cap = alloc_n;
  return cudaSuccess;
}

}  // namespace

// ---- Fitq2ActScratch ----

Fitq2ActScratch::~Fitq2ActScratch() { release(); }

Fitq2ActScratch::Fitq2ActScratch(Fitq2ActScratch&& o) noexcept {
  *this = std::move(o);
}

Fitq2ActScratch& Fitq2ActScratch::operator=(Fitq2ActScratch&& o) noexcept {
  if (this == &o) return *this;
  release();
  device = o.device;
  cap_a8_bytes = o.cap_a8_bytes;
  cap_meta_elems = o.cap_meta_elems;
  cap_rot_floats = o.cap_rot_floats;
  cap_cells = o.cap_cells;
  cap_moe_gu_floats = o.cap_moe_gu_floats;
  cap_moe_mid_floats = o.cap_moe_mid_floats;
  cap_moe_down_floats = o.cap_moe_down_floats;
  cap_mid_a8_bytes = o.cap_mid_a8_bytes;
  cap_mid_meta_elems = o.cap_mid_meta_elems;
  d_a8 = o.d_a8;
  d_scale = o.d_scale;
  d_sum_a = o.d_sum_a;
  d_rot_tmp = o.d_rot_tmp;
  d_mid_a8 = o.d_mid_a8;
  d_mid_scale = o.d_mid_scale;
  d_mid_sum_a = o.d_mid_sum_a;
  d_gu_counts = o.d_gu_counts;
  d_down_counts = o.d_down_counts;
  d_gu_cells = o.d_gu_cells;
  d_down_cells = o.d_down_cells;
  d_moe_gu = o.d_moe_gu;
  d_moe_mid = o.d_moe_mid;
  d_moe_down_tmp = o.d_moe_down_tmp;

  o.device = -1;
  o.cap_a8_bytes = o.cap_meta_elems = o.cap_rot_floats = o.cap_cells = 0;
  o.cap_moe_gu_floats = o.cap_moe_mid_floats = o.cap_moe_down_floats = 0;
  o.cap_mid_a8_bytes = o.cap_mid_meta_elems = 0;
  o.d_a8 = nullptr;
  o.d_scale = nullptr;
  o.d_sum_a = nullptr;
  o.d_rot_tmp = nullptr;
  o.d_mid_a8 = nullptr;
  o.d_mid_scale = nullptr;
  o.d_mid_sum_a = nullptr;
  o.d_gu_counts = nullptr;
  o.d_down_counts = nullptr;
  o.d_gu_cells = nullptr;
  o.d_down_cells = nullptr;
  o.d_moe_gu = nullptr;
  o.d_moe_mid = nullptr;
  o.d_moe_down_tmp = nullptr;
  return *this;
}

void Fitq2ActScratch::release() {
  if (device >= 0) {
    int prev = -1;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != device) {
      cudaSetDevice(device);
    }
    auto fre = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    fre(d_a8);
    fre(d_scale);
    fre(d_sum_a);
    fre(d_rot_tmp);
    fre(d_mid_a8);
    fre(d_mid_scale);
    fre(d_mid_sum_a);
    fre(d_gu_counts);
    fre(d_down_counts);
    fre(d_gu_cells);
    fre(d_down_cells);
    fre(d_moe_gu);
    fre(d_moe_mid);
    fre(d_moe_down_tmp);
    if (prev >= 0 && prev != device) cudaSetDevice(prev);
  }
  device = -1;
  cap_a8_bytes = cap_meta_elems = cap_rot_floats = cap_cells = 0;
  cap_moe_gu_floats = cap_moe_mid_floats = cap_moe_down_floats = 0;
  cap_mid_a8_bytes = cap_mid_meta_elems = 0;
}

cudaError_t Fitq2ActScratch::ensure_linear(int max_rows, int max_dim, int min_a8_block) {
  int cur_dev = 0;
  cudaError_t err = cudaGetDevice(&cur_dev);
  if (err != cudaSuccess) return err;
  if (device >= 0 && device != cur_dev) release();
  device = cur_dev;

  const size_t need_a8 = static_cast<size_t>(max_rows) * static_cast<size_t>(max_dim);
  const int blk = (min_a8_block > 0) ? min_a8_block : 16;
  const size_t need_meta = static_cast<size_t>(max_rows) * static_cast<size_t>((max_dim + blk - 1) / blk);
  if ((err = grow_buf(d_a8, cap_a8_bytes, need_a8)) != cudaSuccess) return err;
  size_t c_sc = cap_meta_elems, c_sa = cap_meta_elems;
  if ((err = grow_buf(d_scale, c_sc, need_meta)) != cudaSuccess) return err;
  if ((err = grow_buf(d_sum_a, c_sa, need_meta)) != cudaSuccess) return err;
  cap_meta_elems = std::min(c_sc, c_sa);
  if ((err = grow_buf(d_rot_tmp, cap_rot_floats, need_a8)) != cudaSuccess) return err;
  return cudaSuccess;
}

cudaError_t Fitq2ActScratch::ensure_moe(int max_rows, int top_k, int hidden_dim, int inter_dim,
                                        bool need_gu_buf, bool need_down_tmp) {
  cudaError_t err = ensure_linear(max_rows, std::max(hidden_dim, inter_dim), 16);
  if (err != cudaSuccess) return err;

  const size_t n_cells = static_cast<size_t>(max_rows) * static_cast<size_t>(top_k);
  if (d_gu_counts == nullptr) {
    if ((err = cudaMalloc(&d_gu_counts, 16 * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_down_counts, 16 * sizeof(int32_t))) != cudaSuccess) return err;
  }
  if (n_cells > cap_cells || d_gu_cells == nullptr) {
    if (d_gu_cells) cudaFree(d_gu_cells);
    if (d_down_cells) cudaFree(d_down_cells);
    d_gu_cells = nullptr;
    d_down_cells = nullptr;
    cap_cells = 0;
    const size_t alloc_c = std::max<size_t>(n_cells, 64u);
    if ((err = cudaMalloc(&d_gu_cells, 16u * alloc_c * sizeof(int32_t))) != cudaSuccess) return err;
    if ((err = cudaMalloc(&d_down_cells, 16u * alloc_c * sizeof(int32_t))) != cudaSuccess) return err;
    cap_cells = alloc_c;
  }
  const size_t need_mid = n_cells * static_cast<size_t>(inter_dim);
  if ((err = grow_buf(d_moe_mid, cap_moe_mid_floats, need_mid)) != cudaSuccess) return err;
  if ((err = grow_buf(d_mid_a8, cap_mid_a8_bytes, need_mid)) != cudaSuccess) return err;
  const size_t need_mid_meta = n_cells * static_cast<size_t>((inter_dim + 15) / 16);
  size_t c_msc = cap_mid_meta_elems, c_msa = cap_mid_meta_elems;
  if ((err = grow_buf(d_mid_scale, c_msc, need_mid_meta)) != cudaSuccess) return err;
  if ((err = grow_buf(d_mid_sum_a, c_msa, need_mid_meta)) != cudaSuccess) return err;
  cap_mid_meta_elems = std::min(c_msc, c_msa);

  if (need_gu_buf) {
    if ((err = grow_buf(d_moe_gu, cap_moe_gu_floats, n_cells * 2u * static_cast<size_t>(inter_dim))) != cudaSuccess) {
      return err;
    }
  }
  if (need_down_tmp) {
    if ((err = grow_buf(d_moe_down_tmp, cap_moe_down_floats, n_cells * static_cast<size_t>(hidden_dim))) != cudaSuccess) {
      return err;
    }
  }
  return cudaSuccess;
}

// ---- Public Launch Functions ----

cudaError_t launch_fitq2_rot_in_f32(const float* d_x, int M, int K,
                                    const uint32_t* d_sig_in, int rot_in,
                                    float* d_out, cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (rot_in <= 1) {
    if (d_out != d_x) {
      return cudaMemcpyAsync(d_out, d_x, static_cast<size_t>(M) * K * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream);
    }
    return cudaSuccess;
  }
  if ((K % rot_in) != 0 || (rot_in & (rot_in - 1)) != 0 || rot_in > 4096) {
    return cudaErrorInvalidValue;
  }
  const int n_blks = K / rot_in;
  const int threads = std::min(256, std::max(32, rot_in >> 1));
  const size_t smem = static_cast<size_t>(rot_in) * sizeof(float);
  k_fitq2_rot_in<float><<<dim3(n_blks, M), threads, smem, stream>>>(d_x, M, K, d_sig_in, rot_in, d_out);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_rot_in_f16_to_f32(const __half* d_x, int M, int K,
                                           const uint32_t* d_sig_in, int rot_in,
                                           float* d_out, cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (rot_in <= 1) {
    const size_t n = static_cast<size_t>(M) * K;
    const int blocks = static_cast<int>((n + 255u) / 256u);
    k_fitq2_cast_f16_to_f32<<<blocks, 256, 0, stream>>>(d_x, d_out, n);
    return cudaGetLastError();
  }
  if ((K % rot_in) != 0 || (rot_in & (rot_in - 1)) != 0 || rot_in > 4096) {
    return cudaErrorInvalidValue;
  }
  const int n_blks = K / rot_in;
  const int threads = std::min(256, std::max(32, rot_in >> 1));
  const size_t smem = static_cast<size_t>(rot_in) * sizeof(float);
  k_fitq2_rot_in<__half><<<dim3(n_blks, M), threads, smem, stream>>>(d_x, M, K, d_sig_in, rot_in, d_out);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_quantize_a8(const float* d_x, int M, int K, int b_a8,
                                     int8_t* d_a8, float* d_scale, int32_t* d_sum_a,
                                     cudaStream_t stream) {
  if (M <= 0 || K <= 0) return cudaSuccess;
  if (b_a8 <= 0 || (K % b_a8) != 0) return cudaErrorInvalidValue;
  const int total_warps = M * (K / b_a8);
  const int blocks = (total_warps + 3) / 4;
  k_fitq2_quantize_a8<<<blocks, 128, 0, stream>>>(d_x, M, K, b_a8, d_a8, d_scale, d_sum_a);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_inv_rot_out_f32(const float* d_y_in, int M, int N,
                                         const uint32_t* d_sig_out, int rot_out,
                                         float* d_y_out, bool add_to_y,
                                         cudaStream_t stream) {
  if (M <= 0 || N <= 0 || rot_out <= 1) return cudaSuccess;
  if ((N % rot_out) != 0 || (rot_out & (rot_out - 1)) != 0 || rot_out > 4096) {
    return cudaErrorInvalidValue;
  }
  const int n_blks = N / rot_out;
  const int threads = std::min(256, std::max(32, rot_out >> 1));
  const size_t smem = static_cast<size_t>(rot_out) * sizeof(float);
  k_fitq2_inv_rot_out<<<dim3(n_blks, M), threads, smem, stream>>>(
      d_y_in, M, N, d_sig_out, rot_out, d_y_out, add_to_y ? 1 : 0);
  return cudaGetLastError();
}

cudaError_t launch_fitq2_linear_prequant_a8(const Fitq2MatDesc& mat,
                                            const int8_t* d_a8, const float* d_scale, const int32_t* d_sum_a,
                                            int M, int b_a8,
                                            float* d_y_out, Fitq2ActScratch& scratch,
                                            bool add_to_y, cudaStream_t stream) {
  if (!mat.valid() || M <= 0) return cudaErrorInvalidValue;
  const bool need_rot_out = (mat.rot_out > 1);
  float* target = d_y_out;
  int target_add = add_to_y ? 1 : 0;
  if (need_rot_out) {
    const cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), 16);
    if (err != cudaSuccess) return err;
    target = scratch.d_rot_tmp;
    target_add = 0;
  }

  cudaError_t err = cudaSuccess;
  if (mat.kind == StorageKind::Packed) {
    if ((mat.N % 16) != 0 || (mat.K % 16) != 0 || (b_a8 % 16) != 0) return cudaErrorInvalidValue;
    const int tr_n = mat.N >> 4;
    err = dispatch_fitq2_code(mat.code, [&]<Fitq2Code CODE>() -> cudaError_t {
      if (M == 1 && tr_n < 128 && (mat.K / b_a8) >= 4) {
        k_fitq2_packed_a8_smalln<CODE><<<tr_n, 128, 0, stream>>>(
            mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
            mat.N, mat.K, b_a8, mat.unit, target_add);
      } else if (M == 1) {
        const dim3 grid((tr_n + 3) / 4, 1);
        k_fitq2_packed_a8<CODE, 1><<<grid, 128, 0, stream>>>(
            mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
            M, mat.N, mat.K, b_a8, mat.unit, target_add);
      } else {
        const dim3 grid((tr_n + 3) / 4, (M + 3) / 4);
        k_fitq2_packed_a8<CODE, 4><<<grid, 128, 0, stream>>>(
            mat.d_streams, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
            M, mat.N, mat.K, b_a8, mat.unit, target_add);
      }
      return cudaGetLastError();
    });
  } else if (mat.kind == StorageKind::Plain8) {
    const dim3 grid((mat.N + 3) / 4, M);
    k_fitq2_plain8_a8<<<grid, 128, 0, stream>>>(
        mat.d_u8, mat.d_s_row, d_a8, d_scale, d_sum_a, target,
        M, mat.N, mat.K, b_a8, target_add);
    err = cudaGetLastError();
  } else {
    return cudaErrorInvalidValue;
  }
  if (err != cudaSuccess) return err;

  if (need_rot_out) {
    err = launch_fitq2_inv_rot_out_f32(target, M, mat.N, mat.d_sig_out, mat.rot_out, d_y_out, add_to_y, stream);
  }
  return err;
}

cudaError_t launch_fitq2_linear_f32(const Fitq2MatDesc& mat,
                                    const float* d_x, int M,
                                    float* d_y_out, Fitq2ActScratch& scratch,
                                    bool use_a8, bool add_to_y, bool force_a8,
                                    cudaStream_t stream) {
  if (!mat.valid() || M <= 0) return cudaErrorInvalidValue;
  const bool do_a8 = (mat.kind != StorageKind::Exact) && (force_a8 || (use_a8 && mat.rot_in > 1));

  if (do_a8) {
    const int b_a8 = static_cast<int>(effective_a8_block_size(mat.K, mat.a8_block_size));
    cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), b_a8);
    if (err != cudaSuccess) return err;
    const float* x_qsrc = d_x;
    if (mat.rot_in > 1) {
      err = launch_fitq2_rot_in_f32(d_x, M, mat.K, mat.d_sig_in, mat.rot_in, scratch.d_rot_tmp, stream);
      if (err != cudaSuccess) return err;
      x_qsrc = scratch.d_rot_tmp;
    }
    err = launch_fitq2_quantize_a8(x_qsrc, M, mat.K, b_a8, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, stream);
    if (err != cudaSuccess) return err;
    return launch_fitq2_linear_prequant_a8(
        mat, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, d_y_out, scratch, add_to_y, stream);
  }

  // Exact FP32-activation path (normative for rot_in == 1 or StorageKind::Exact).
  const float* x_use = d_x;
  if (mat.rot_in > 1) {
    cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), 16);
    if (err != cudaSuccess) return err;
    err = launch_fitq2_rot_in_f32(d_x, M, mat.K, mat.d_sig_in, mat.rot_in, scratch.d_rot_tmp, stream);
    if (err != cudaSuccess) return err;
    x_use = scratch.d_rot_tmp;
  }

  const bool need_rot_out = (mat.rot_out > 1);
  float* target = d_y_out;
  int target_add = add_to_y ? 1 : 0;
  if (need_rot_out) {
    cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), 16);
    if (err != cudaSuccess) return err;
    if (x_use == scratch.d_rot_tmp) {
      // Both rot_in > 1 and rot_out > 1 on exact path: write to d_y_out first if !add_to_y, else require scratch.
      if (!add_to_y) {
        target = d_y_out;
        target_add = 0;
      } else {
        // Use d_moe_down_tmp as secondary temp if needed, or grow it cleanly.
        err = grow_buf(scratch.d_moe_down_tmp, scratch.cap_moe_down_floats, static_cast<size_t>(M) * mat.N);
        if (err != cudaSuccess) return err;
        target = scratch.d_moe_down_tmp;
        target_add = 0;
      }
    } else {
      target = scratch.d_rot_tmp;
      target_add = 0;
    }
  }

  cudaError_t err = cudaSuccess;
  if (mat.kind == StorageKind::Packed) {
    const int tr_n = mat.N >> 4;
    const dim3 grid((tr_n + 3) / 4, M);
    err = dispatch_fitq2_code(mat.code, [&]<Fitq2Code CODE>() -> cudaError_t {
      k_fitq2_packed_exact<CODE><<<grid, 128, 0, stream>>>(
          mat.d_streams, mat.d_s_row, x_use, target, M, mat.N, mat.K, mat.unit, target_add);
      return cudaGetLastError();
    });
  } else if (mat.kind == StorageKind::Plain8) {
    const dim3 grid((mat.N + 3) / 4, M);
    k_fitq2_plain8_exact<<<grid, 128, 0, stream>>>(
        mat.d_u8, mat.d_s_row, x_use, target, M, mat.N, mat.K, target_add);
    err = cudaGetLastError();
  } else if (mat.kind == StorageKind::Exact) {
    const dim3 grid((mat.N + 3) / 4, M);
    k_fitq2_exact_mat<<<grid, 128, 0, stream>>>(
        mat.d_u8, mat.exact_dtype, x_use, target, M, mat.N, mat.K, target_add);
    err = cudaGetLastError();
  } else {
    return cudaErrorInvalidValue;
  }
  if (err != cudaSuccess) return err;

  if (need_rot_out) {
    err = launch_fitq2_inv_rot_out_f32(target, M, mat.N, mat.d_sig_out, mat.rot_out, d_y_out, add_to_y, stream);
  }
  return err;
}

cudaError_t launch_fitq2_linear_f16(const Fitq2MatDesc& mat,
                                    const __half* d_x, int M,
                                    float* d_y_out, Fitq2ActScratch& scratch,
                                    bool use_a8, bool add_to_y, bool force_a8,
                                    cudaStream_t stream) {
  if (!mat.valid() || M <= 0) return cudaErrorInvalidValue;
  cudaError_t err = scratch.ensure_linear(M, std::max(mat.K, mat.N), 16);
  if (err != cudaSuccess) return err;
  const bool do_a8 = (mat.kind != StorageKind::Exact) && (force_a8 || (use_a8 && mat.rot_in > 1));
  if (do_a8) {
    const int b_a8 = static_cast<int>(effective_a8_block_size(mat.K, mat.a8_block_size));
    err = launch_fitq2_rot_in_f16_to_f32(d_x, M, mat.K, mat.d_sig_in, mat.rot_in, scratch.d_rot_tmp, stream);
    if (err != cudaSuccess) return err;
    err = launch_fitq2_quantize_a8(scratch.d_rot_tmp, M, mat.K, b_a8, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, stream);
    if (err != cudaSuccess) return err;
    return launch_fitq2_linear_prequant_a8(
        mat, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, d_y_out, scratch, add_to_y, stream);
  }
  err = launch_fitq2_rot_in_f16_to_f32(d_x, M, mat.K, nullptr, 1, scratch.d_rot_tmp, stream);
  if (err != cudaSuccess) return err;
  return launch_fitq2_linear_f32(mat, scratch.d_rot_tmp, M, d_y_out, scratch, false, add_to_y, false, stream);
}

cudaError_t launch_fitq2_moe_routed_f32(const Fitq2MoeLayerMeta& meta,
                                        const float* d_x, int M,
                                        const int32_t* d_topk_ids, const float* d_topk_weights, int top_k,
                                        float* d_y_out, Fitq2ActScratch& scratch,
                                        bool add_to_y, float swiglu_limit,
                                        cudaStream_t stream) {
  if (M <= 0 || top_k <= 0) return cudaSuccess;
  if (!add_to_y) {
    const cudaError_t zerr = cudaMemsetAsync(d_y_out, 0, static_cast<size_t>(M) * meta.hidden_dim * sizeof(float), stream);
    if (zerr != cudaSuccess) return zerr;
  }
  if (meta.gu_code_mask == 0 || meta.down_code_mask == 0 || meta.d_experts == nullptr) {
    return cudaSuccess;  // All experts CPU-offloaded
  }

  const int H = meta.hidden_dim;
  const int I = meta.inter_dim;
  const int n_cells = M * top_k;
  const int b_a8_h = static_cast<int>(effective_a8_block_size(H, meta.a8_block_size));
  const int b_a8_i = static_cast<int>(effective_a8_block_size(I, meta.a8_block_size));

  cudaError_t err = scratch.ensure_moe(M, top_k, H, I, meta.any_gu_rot_out || meta.any_split_gu, meta.any_down_rot_out);
  if (err != cudaSuccess) return err;

  // 1. Rotate & Block-128 A8-quantize input activations ONCE for all tokens (shared across all experts).
  const float* x_qsrc = d_x;
  if (meta.shared_gu_rot_in && meta.gu_rot_in > 1) {
    err = launch_fitq2_rot_in_f32(d_x, M, H, meta.d_shared_gu_sig_in, meta.gu_rot_in, scratch.d_rot_tmp, stream);
    if (err != cudaSuccess) return err;
    x_qsrc = scratch.d_rot_tmp;
  }
  err = launch_fitq2_quantize_a8(x_qsrc, M, H, b_a8_h, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, stream);
  if (err != cudaSuccess) return err;

  // 2. Bucket VRAM cells by gate_up code and down code (zero D2H sync).
  k_fitq2_moe_bucket<<<1, 256, 0, stream>>>(
      meta.d_experts, meta.n_experts, d_topk_ids, n_cells,
      scratch.d_gu_counts, scratch.d_down_counts, scratch.d_gu_cells, scratch.d_down_cells);
  if ((err = cudaGetLastError()) != cudaSuccess) return err;

  // 3. Launch mixed-code grouped gate_up + SwiGLU kernels (only for active bits in gu_code_mask: 1..3 launches!).
  const int tr_i = I >> 4;
  for (int slot = 0; slot < 16; ++slot) {
    if ((meta.gu_code_mask & (1u << slot)) == 0u) continue;
    if (slot == 0) {
      const dim3 grid((I + 3) / 4, n_cells);
      k_fitq2_moe_gate_up_plain8<<<grid, 128, 0, stream>>>(
          meta.d_experts, d_topk_ids, top_k,
          scratch.d_gu_counts, scratch.d_gu_cells, n_cells,
          scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
          H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    } else {
      const dim3 grid((tr_i + 3) / 4, n_cells);
      err = dispatch_fitq2_code(static_cast<Fitq2Code>(slot), [&]<Fitq2Code CODE>() -> cudaError_t {
        k_fitq2_moe_gate_up_fused<CODE><<<grid, 128, 0, stream>>>(
            meta.d_experts, d_topk_ids, top_k,
            scratch.d_gu_counts, scratch.d_gu_cells, n_cells,
            scratch.d_a8, scratch.d_scale, scratch.d_sum_a,
            H, I, b_a8_h, swiglu_limit, scratch.d_moe_mid);
        return cudaGetLastError();
      });
      if (err != cudaSuccess) return err;
    }
  }

  // 4. Per-cell down_rot_in FWHT + Block-128 A8 quantization of intermediate activations.
  // Use the largest power-of-2 <= min(I, 4096) for SMEM sizing (safe upper bound for any expert's down_rot_in).
  int max_down_rot = 1;
  while ((max_down_rot << 1) <= I && (max_down_rot << 1) <= 4096 && ((I % (max_down_rot << 1)) == 0)) {
    max_down_rot <<= 1;
  }
  if (max_down_rot > 1) {
    // Max possible blocks per cell is I / 16 (smallest rot > 1 in FITQ 2.0 is >= 16; safe lower bound 16).
    const int max_blks = std::max(1, I / 16);
    const int threads = std::min(256, std::max(32, max_down_rot >> 1));
    const size_t smem = static_cast<size_t>(max_down_rot) * sizeof(float);
    k_fitq2_moe_mid_rot_in<<<dim3(max_blks, n_cells), threads, smem, stream>>>(
        meta.d_experts, meta.n_experts, d_topk_ids, n_cells, I, scratch.d_moe_mid);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
  }
  err = launch_fitq2_quantize_a8(
      scratch.d_moe_mid, n_cells, I, b_a8_i,
      scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, stream);
  if (err != cudaSuccess) return err;

  // 5. Launch mixed-code grouped down projection kernels (1..3 launches, zero D2H sync).
  const int tr_h = H >> 4;
  const int use_tmp = meta.any_down_rot_out ? 1 : 0;
  for (int slot = 0; slot < 16; ++slot) {
    if ((meta.down_code_mask & (1u << slot)) == 0u) continue;
    if (slot == 0) {
      const dim3 grid((H + 3) / 4, n_cells);
      k_fitq2_moe_down_plain8<<<grid, 128, 0, stream>>>(
          meta.d_experts, d_topk_ids, d_topk_weights, top_k,
          scratch.d_down_counts, scratch.d_down_cells, n_cells,
          scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
          H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    } else {
      const dim3 grid((tr_h + 3) / 4, n_cells);
      err = dispatch_fitq2_code(static_cast<Fitq2Code>(slot), [&]<Fitq2Code CODE>() -> cudaError_t {
        k_fitq2_moe_down<CODE><<<grid, 128, 0, stream>>>(
            meta.d_experts, d_topk_ids, d_topk_weights, top_k,
            scratch.d_down_counts, scratch.d_down_cells, n_cells,
            scratch.d_mid_a8, scratch.d_mid_scale, scratch.d_mid_sum_a, scratch.d_moe_mid,
            H, I, b_a8_i, d_y_out, scratch.d_moe_down_tmp, use_tmp);
        return cudaGetLastError();
      });
      if (err != cudaSuccess) return err;
    }
  }

  // 6. Optional inverse output rotation + weighted scatter for experts with `down_rot_out > 1`.
  if (meta.any_down_rot_out) {
    int max_out_rot = 1;
    while ((max_out_rot << 1) <= H && (max_out_rot << 1) <= 4096 && ((H % (max_out_rot << 1)) == 0)) {
      max_out_rot <<= 1;
    }
    if (max_out_rot > 1) {
      const int max_blks = std::max(1, H / 16);
      const int threads = std::min(256, std::max(32, max_out_rot >> 1));
      const size_t smem = static_cast<size_t>(max_out_rot) * sizeof(float);
      k_fitq2_moe_down_inv_rot_scatter<<<dim3(max_blks, n_cells), threads, smem, stream>>>(
          meta.d_experts, meta.n_experts, d_topk_ids, d_topk_weights,
          top_k, n_cells, H, scratch.d_moe_down_tmp, d_y_out);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
    }
  }
  return cudaSuccess;
}

cudaError_t launch_fitq2_table_gather_f32(const Fitq2TableDesc& tbl,
                                          const int64_t* d_row_ids, int count,
                                          float* d_out, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  if (tbl.rows <= 0 || tbl.dim <= 0 || d_row_ids == nullptr || d_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (tbl.kind == StorageKind::PackedRow) {
    const int nrings = (tbl.dim + 255) / 256;
    const int total_warps = count * nrings;
    const int blocks = (total_warps + 3) / 4;
    return dispatch_fitq2_code(tbl.code, [&]<Fitq2Code CODE>() -> cudaError_t {
      k_fitq2_table_gather_packedrow<CODE><<<blocks, 128, 0, stream>>>(
          tbl.d_streams, tbl.d_scales_f16, tbl.rows, tbl.dim, tbl.unit,
          d_row_ids, count, d_out);
      return cudaGetLastError();
    });
  }
  if (tbl.kind == StorageKind::Int8Row || tbl.kind == StorageKind::Exact) {
    const dim3 grid((tbl.dim + 127) / 128, count);
    k_fitq2_table_gather_simple<<<grid, 128, 0, stream>>>(tbl, d_row_ids, count, d_out);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

// ---- Comprehensive Synthetic GPU + CPU AVX2 Parity Check (`vx gpu-kcheck --synthetic`) ----

namespace {

// Helper: zeroes normative ring pad bits in random test streams so pad-bit checks pass cleanly.
void mask_ring_pad_bits(std::vector<uint32_t>& words, size_t n_rings, int nvals, const Fitq2CodeSpec& spec) {
  const int ns = nvals / spec.V;
  const RingWordCounts rc = ring_word_counts(ns, spec);
  const int nw = rc.total();
  const int cpad = 32 * rc.w_c - ns * spec.kS_c;
  const uint32_t cmask = (cpad > 0) ? ((1u << cpad) - 1u) : 0u;
  for (size_t r = 0; r < n_rings; ++r) {
    uint32_t* w = words.data() + r * static_cast<size_t>(nw);
    if (cpad > 0) w[rc.w_c - 1] &= ~cmask;
    if (spec.f_bits == 1 && (ns % 8) == 4) {
      w[rc.w_c + rc.w_f - 1] &= ~0xF0F0F0F0u;
    } else if (spec.f_bits == 3 && (ns % 8) == 4) {
      w[rc.w_c + rc.w_f - 2] &= ~0xC0C0C0C0u;
      w[rc.w_c + rc.w_f - 1] &= ~0xC0C0C0C0u;
    }
  }
}

struct SynthPackedHost {
  Fitq2Code code = Fitq2Code::None;
  int N = 0;
  int K = 0;
  float unit = 0.0f;
  int rot_in = 1;
  int rot_out = 1;
  std::vector<uint32_t> streams;
  std::vector<float> s_row;
  std::vector<uint32_t> sig_in;
  std::vector<uint32_t> sig_out;

  static SynthPackedHost make(Fitq2Code c, int N_, int K_, int rot_in_, int rot_out_, std::mt19937& rng) {
    SynthPackedHost m;
    const Fitq2CodeSpec* sp = fitq2_code_spec(c);
    m.code = c;
    m.N = N_;
    m.K = K_;
    m.unit = default_unit_f32(*sp);
    m.rot_in = rot_in_;
    m.rot_out = rot_out_;
    const size_t n_tiles = static_cast<size_t>(K_ / 16) * static_cast<size_t>(N_ / 16);
    m.streams.resize(n_tiles * static_cast<size_t>(sp->W));
    for (auto& w : m.streams) w = rng();
    mask_ring_pad_bits(m.streams, n_tiles, 256, *sp);
    m.s_row.resize(static_cast<size_t>(N_));
    std::uniform_real_distribution<float> sdist(0.05f, 0.45f);
    for (auto& s : m.s_row) s = sdist(rng);
    if (rot_in_ > 1) {
      m.sig_in.resize(static_cast<size_t>((K_ + 31) / 32));
      for (auto& w : m.sig_in) w = rng();
    }
    if (rot_out_ > 1) {
      m.sig_out.resize(static_cast<size_t>((N_ + 31) / 32));
      for (auto& w : m.sig_out) w = rng();
    }
    return m;
  }

  cpu::CpuMatView cpu_view() const {
    cpu::CpuMatView v;
    v.kind = StorageKind::Packed;
    v.code = code;
    v.N = N;
    v.K = K;
    v.unit = unit;
    v.rot_in = rot_in;
    v.rot_out = rot_out;
    v.a8_block_size = 128;
    v.streams = streams.data();
    v.s_row = s_row.data();
    v.sig_in = sig_in.empty() ? nullptr : sig_in.data();
    v.sig_out = sig_out.empty() ? nullptr : sig_out.data();
    return v;
  }
};

struct DevPackedHolder {
  uint32_t* d_streams = nullptr;
  float* d_s_row = nullptr;
  uint32_t* d_sig_in = nullptr;
  uint32_t* d_sig_out = nullptr;
  Fitq2MatDesc desc{};

  ~DevPackedHolder() { release(); }
  void release() {
    if (d_streams) cudaFree(d_streams);
    if (d_s_row) cudaFree(d_s_row);
    if (d_sig_in) cudaFree(d_sig_in);
    if (d_sig_out) cudaFree(d_sig_out);
    d_streams = nullptr;
    d_s_row = nullptr;
    d_sig_in = nullptr;
    d_sig_out = nullptr;
  }
  bool upload(const SynthPackedHost& h) {
    release();
    if (cudaMalloc(&d_streams, h.streams.size() * sizeof(uint32_t)) != cudaSuccess) return false;
    if (cudaMalloc(&d_s_row, h.s_row.size() * sizeof(float)) != cudaSuccess) return false;
    if (cudaMemcpy(d_streams, h.streams.data(), h.streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(d_s_row, h.s_row.data(), h.s_row.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (!h.sig_in.empty()) {
      if (cudaMalloc(&d_sig_in, h.sig_in.size() * sizeof(uint32_t)) != cudaSuccess) return false;
      if (cudaMemcpy(d_sig_in, h.sig_in.data(), h.sig_in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    if (!h.sig_out.empty()) {
      if (cudaMalloc(&d_sig_out, h.sig_out.size() * sizeof(uint32_t)) != cudaSuccess) return false;
      if (cudaMemcpy(d_sig_out, h.sig_out.data(), h.sig_out.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    desc.kind = StorageKind::Packed;
    desc.code = h.code;
    desc.N = h.N;
    desc.K = h.K;
    desc.unit = h.unit;
    desc.rot_in = h.rot_in;
    desc.rot_out = h.rot_out;
    desc.a8_block_size = 128;
    desc.d_streams = d_streams;
    desc.d_s_row = d_s_row;
    desc.d_sig_in = d_sig_in;
    desc.d_sig_out = d_sig_out;
    return true;
  }
};

void compute_max_err(const std::vector<float>& a, const std::vector<float>& b,
                     float& out_max_abs, float& out_rel_l2) {
  double max_abs = 0.0;
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > max_abs) max_abs = d;
    diff_sq += d * d;
    ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  out_max_abs = static_cast<float>(max_abs);
  out_rel_l2 = (ref_sq > 0.0) ? static_cast<float>(std::sqrt(diff_sq / ref_sq)) : 0.0f;
}

// Normative FP64 reference matmul for a synthetic packed matrix (decode -> unrotate in FP64 -> GEMM in FP64).
std::vector<float> ref_fp64_packed_gemm(const SynthPackedHost& h, const std::vector<float>& x, int M) {
  const Fitq2CodeSpec* sp = fitq2_code_spec(h.code);
  const int N = h.N, K = h.K;
  const int tr_n = N / 16, tc_n = K / 16;
  std::vector<float> w_rot(static_cast<size_t>(N) * K);
  uint8_t q[256];
  for (int kt = 0; kt < tc_n; ++kt) {
    for (int nt = 0; nt < tr_n; ++nt) {
      const uint32_t* tw = h.streams.data() + (static_cast<size_t>(kt) * tr_n + nt) * sp->W;
      decode_ring(tw, 256, *sp, q);
      for (int lr = 0; lr < 16; ++lr) {
        const int r = nt * 16 + lr;
        for (int lc = 0; lc < 16; ++lc) {
          w_rot[static_cast<size_t>(r) * K + kt * 16 + lc] = dequant_q_f32(q[lr * 16 + lc], *sp, h.unit, h.s_row[r]);
        }
      }
    }
  }
  std::vector<float> w_orig(w_rot.size());
#if !defined(__CUDA_ARCH__)
  unrotate_matrix_fp64_to_fp32(
      w_rot.data(), N, K,
      h.sig_in.empty() ? nullptr : h.sig_in.data(), h.rot_in,
      h.sig_out.empty() ? nullptr : h.sig_out.data(), h.rot_out,
      w_orig.data());
#endif

  std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < N; ++r) {
      double acc = 0.0;
      for (int c = 0; c < K; ++c) {
        acc += static_cast<double>(w_orig[static_cast<size_t>(r) * K + c]) *
               static_cast<double>(x[static_cast<size_t>(m) * K + c]);
      }
      y[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
    }
  }
  return y;
}

}  // namespace

int run_fitq2_moe_synthetic_kcheck(int device) {
  if (cudaSetDevice(device) != cudaSuccess) {
    std::printf("FAIL fitq2_moe: cudaSetDevice(%d) failed\n", device);
    return 1;
  }

  int failures = 0;
  std::mt19937 rng(20260930u);
  std::normal_distribution<float> ndist(0.0f, 1.0f);
  Fitq2ActScratch scratch;

  // ---- 1. All 15 unified FITQ 2.0 codes (fq0p5..fq6): Decode M=1, M=4 & Prefill M=32 + Block-128 A8 + rot_in/rot_out ----
  {
    const int N = 128;
    const int K = 512;  // 4 A8 blocks -> exercises small-N 4-warp Split-K on M=1!
    const int max_M = 32;
    std::vector<float> h_x(static_cast<size_t>(max_M) * K);
    for (auto& v : h_x) v = ndist(rng);
    float* d_x = nullptr;
    float* d_y = nullptr;
    if (cudaMalloc(&d_x, h_x.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, static_cast<size_t>(max_M) * N * sizeof(float)) != cudaSuccess) {
      std::printf("FAIL fitq2_moe: cudaMalloc failed\n");
      if (d_x) cudaFree(d_x);
      if (d_y) cudaFree(d_y);
      return 1;
    }
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    int passed_15 = 0;
    float worst_gpu_cpu = 0.0f;
    float worst_a8_rel = 0.0f;

    for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
      const Fitq2Code code = kFitq2CodeSpecs[ci].code;
      const SynthPackedHost hm = SynthPackedHost::make(code, N, K, /*rot_in=*/256, /*rot_out=*/128, rng);
      DevPackedHolder dm;
      if (!dm.upload(hm)) {
        std::printf("FAIL fitq2_moe: upload failed for %s\n", kFitq2CodeSpecs[ci].name);
        ++failures;
        continue;
      }

      bool code_ok = true;
      for (int M : {1, 4, 32}) {
        const cudaError_t err = launch_fitq2_linear_f32(dm.desc, d_x, M, d_y, scratch, true, false, false, nullptr);
        cudaDeviceSynchronize();
        if (err != cudaSuccess) {
          std::printf("FAIL fitq2_moe %s M=%d: launch error %s\n",
                      kFitq2CodeSpecs[ci].name, M, cudaGetErrorString(err));
          code_ok = false;
          continue;
        }
        std::vector<float> h_gpu(static_cast<size_t>(M) * N);
        cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<float> h_cpu(static_cast<size_t>(M) * N);
        cpu::linear_f32(hm.cpu_view(), h_x.data(), M, h_cpu.data(), true, false, false,
                        vx::offload::cpu::select_isa());

        float max_abs = 0.0f, rel_l2 = 0.0f;
        compute_max_err(h_gpu, h_cpu, max_abs, rel_l2);
        worst_gpu_cpu = std::max(worst_gpu_cpu, max_abs);
        if (max_abs > 1e-3f || rel_l2 > 5e-4f) {
          std::printf("FAIL fitq2_moe %s M=%d GPU vs CPU AVX2: max_abs=%.6f rel_l2=%.6f\n",
                      kFitq2CodeSpecs[ci].name, M, max_abs, rel_l2);
          code_ok = false;
        }

        // Also check against unrotated FP64 reference on M=4 (A8 quantization error < 3% rel L2).
        if (M == 4) {
          const std::vector<float> h_ref = ref_fp64_packed_gemm(hm, h_x, M);
          float rmax = 0.0f, rrel = 0.0f;
          compute_max_err(h_gpu, h_ref, rmax, rrel);
          worst_a8_rel = std::max(worst_a8_rel, rrel);
          if (rrel > 0.03f) {
            std::printf("FAIL fitq2_moe %s M=%d GPU A8 vs FP64 ref: rel_l2=%.6f\n",
                        kFitq2CodeSpecs[ci].name, M, rrel);
            code_ok = false;
          }
        }
      }
      if (code_ok) ++passed_15;
      else ++failures;
    }

    // Also verify large-N path (N=2560 -> N/16=160 >= 128) & exact rot_in=1 path on representative codes.
    bool extra_ok = true;
    for (Fitq2Code c : {Fitq2Code::FQ0P5, Fitq2Code::FQ3P5, Fitq2Code::FQ6}) {
      // Exact rot_in=1 path vs FP64 reference (must match to < 1e-4!)
      const SynthPackedHost hm_ex = SynthPackedHost::make(c, 128, 256, 1, 1, rng);
      DevPackedHolder dm_ex;
      dm_ex.upload(hm_ex);
      cudaError_t err = launch_fitq2_linear_f32(dm_ex.desc, d_x, 4, d_y, scratch, true, false, false, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> h_gpu(4u * 128u);
      cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
      const std::vector<float> h_ref = ref_fp64_packed_gemm(hm_ex, h_x, 4);
      float emax = 0.0f, erel = 0.0f;
      compute_max_err(h_gpu, h_ref, emax, erel);
      if (err != cudaSuccess || erel > 1e-4f) {
        std::printf("FAIL fitq2_moe exact rot_in=1 %s: rel_l2=%.6f\n", fitq2_code_name(c), erel);
        extra_ok = false;
        ++failures;
      }

      // Large-N (N=2560, M=1)
      const SynthPackedHost hm_lg = SynthPackedHost::make(c, 2560, 512, 256, 1, rng);
      DevPackedHolder dm_lg;
      dm_lg.upload(hm_lg);
      float* d_y_lg = nullptr;
      cudaMalloc(&d_y_lg, 2560u * sizeof(float));
      err = launch_fitq2_linear_f32(dm_lg.desc, d_x, 1, d_y_lg, scratch, true, false, false, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> h_gpu_lg(2560u);
      cudaMemcpy(h_gpu_lg.data(), d_y_lg, 2560u * sizeof(float), cudaMemcpyDeviceToHost);
      cudaFree(d_y_lg);
      std::vector<float> h_cpu_lg(2560u);
      cpu::linear_f32(hm_lg.cpu_view(), h_x.data(), 1, h_cpu_lg.data(), true, false, false,
                      vx::offload::cpu::select_isa());
      float lmax = 0.0f, lrel = 0.0f;
      compute_max_err(h_gpu_lg, h_cpu_lg, lmax, lrel);
      if (err != cudaSuccess || lmax > 1e-3f || lrel > 5e-4f) {
        std::printf("FAIL fitq2_moe large-N %s: max_abs=%.6f rel_l2=%.6f\n", fitq2_code_name(c), lmax, lrel);
        extra_ok = false;
        ++failures;
      }
    }

    // ---- 2. Plain8 (A8 with rot_in=256/rot_out=128 AND exact rot_in=1) ----
    bool plain8_ok = true;
    {
      std::vector<uint8_t> h_u8(static_cast<size_t>(N) * K);
      for (auto& b : h_u8) b = static_cast<uint8_t>(rng() & 0xFFu);
      std::vector<float> h_sr(static_cast<size_t>(N));
      std::uniform_real_distribution<float> sdist(0.002f, 0.01f);
      for (auto& s : h_sr) s = sdist(rng);
      std::vector<uint32_t> h_si(static_cast<size_t>(K / 32));
      std::vector<uint32_t> h_so(static_cast<size_t>(N / 32));
      for (auto& w : h_si) w = rng();
      for (auto& w : h_so) w = rng();

      uint8_t* d_u8 = nullptr;
      float* d_sr = nullptr;
      uint32_t *d_si = nullptr, *d_so = nullptr;
      cudaMalloc(&d_u8, h_u8.size());
      cudaMalloc(&d_sr, h_sr.size() * sizeof(float));
      cudaMalloc(&d_si, h_si.size() * sizeof(uint32_t));
      cudaMalloc(&d_so, h_so.size() * sizeof(uint32_t));
      cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_sr, h_sr.data(), h_sr.size() * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_si, h_si.data(), h_si.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_so, h_so.data(), h_so.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      Fitq2MatDesc pd{};
      pd.kind = StorageKind::Plain8;
      pd.N = N;
      pd.K = K;
      pd.rot_in = 256;
      pd.rot_out = 128;
      pd.a8_block_size = 128;
      pd.d_u8 = d_u8;
      pd.d_s_row = d_sr;
      pd.d_sig_in = d_si;
      pd.d_sig_out = d_so;

      cpu::CpuMatView pc{};
      pc.kind = StorageKind::Plain8;
      pc.N = N;
      pc.K = K;
      pc.rot_in = 256;
      pc.rot_out = 128;
      pc.a8_block_size = 128;
      pc.u8 = h_u8.data();
      pc.s_row = h_sr.data();
      pc.sig_in = h_si.data();
      pc.sig_out = h_so.data();

      for (int M : {1, 16}) {
        cudaError_t err = launch_fitq2_linear_f32(pd, d_x, M, d_y, scratch, true, false, false, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> hg(static_cast<size_t>(M) * N), hc(static_cast<size_t>(M) * N);
        cudaMemcpy(hg.data(), d_y, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cpu::linear_f32(pc, h_x.data(), M, hc.data(), true, false, false, vx::offload::cpu::select_isa());
        float ma = 0.0f, rl = 0.0f;
        compute_max_err(hg, hc, ma, rl);
        if (err != cudaSuccess || ma > 1e-3f || rl > 5e-4f) {
          std::printf("FAIL fitq2_moe plain8 M=%d: max_abs=%.6f rel_l2=%.6f\n", M, ma, rl);
          plain8_ok = false;
          ++failures;
        }
      }
      cudaFree(d_u8);
      cudaFree(d_sr);
      cudaFree(d_si);
      cudaFree(d_so);
    }

    cudaFree(d_x);
    cudaFree(d_y);
    std::printf("%s fitq2_moe dense all-15 codes (%d/15) + plain8 + exact + large-N: worst_gpu_cpu=%.2e, worst_a8_vs_fp64_rel=%.4f\n",
                (passed_15 == kNumFitq2Codes && extra_ok && plain8_ok) ? "ok  " : "FAIL",
                passed_15, worst_gpu_cpu, worst_a8_rel);
  }

  // ---- 3. Mixed 3-code grouped MoE dispatch (Qwen4Exp fused SwiGLU hybrid VRAM+CPU & DS41 split w1/w3 clamped limit=10.0) ----
  auto run_moe_case = [&](const char* label, const Fitq2Code codes[3], float swiglu_limit,
                          int down_rot_out, bool hybrid_cpu_offload, bool fused_gu) {
    const int n_exp = 6;
    const int H = 256;
    const int I = 128;
    const int M = 8;
    const int top_k = 3;

    std::vector<uint32_t> shared_sig(static_cast<size_t>(H / 32));
    for (auto& w : shared_sig) w = rng();
    uint32_t* d_shared_sig = nullptr;
    cudaMalloc(&d_shared_sig, shared_sig.size() * sizeof(uint32_t));
    cudaMemcpy(d_shared_sig, shared_sig.data(), shared_sig.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    std::vector<SynthPackedHost> h_gu, h_up, h_dn;
    std::vector<DevPackedHolder> d_gu(n_exp), d_up(n_exp), d_dn(n_exp);
    std::vector<Fitq2ExpertDesc> h_edesc(n_exp);
    std::vector<cpu::CpuExpertView> cpu_ex(n_exp);
    std::vector<uint8_t> cpu_mask(n_exp, 0);

    Fitq2MoeLayerMeta meta{};
    meta.n_experts = n_exp;
    meta.hidden_dim = H;
    meta.inter_dim = I;
    meta.a8_block_size = 128;
    meta.shared_gu_rot_in = true;
    meta.gu_rot_in = 256;
    meta.d_shared_gu_sig_in = d_shared_sig;
    meta.any_down_rot_out = (down_rot_out > 1);
    meta.any_split_gu = !fused_gu;

    h_gu.reserve(n_exp);
    h_up.reserve(n_exp);
    h_dn.reserve(n_exp);
    for (int e = 0; e < n_exp; ++e) {
      const Fitq2Code c_gu = codes[e % 3];
      const Fitq2Code c_dn = codes[(e + 1) % 3];
      h_gu.push_back(SynthPackedHost::make(c_gu, fused_gu ? (2 * I) : I, H, 256, 1, rng));
      h_gu.back().sig_in = shared_sig;
      if (!fused_gu) {
        h_up.push_back(SynthPackedHost::make(c_gu, I, H, 256, 1, rng));
        h_up.back().sig_in = shared_sig;
      }
      h_dn.push_back(SynthPackedHost::make(c_dn, H, I, 128, down_rot_out, rng));

      cpu_ex[e].fused_gate_up = fused_gu;
      if (fused_gu) {
        cpu_ex[e].gate_up = h_gu.back().cpu_view();
      } else {
        cpu_ex[e].gate = h_gu.back().cpu_view();
        cpu_ex[e].up = h_up.back().cpu_view();
      }
      cpu_ex[e].down = h_dn.back().cpu_view();

      const bool in_vram = !hybrid_cpu_offload || (e < 4);  // 4 VRAM + 2 CPU-offloaded cold experts
      cpu_mask[e] = in_vram ? 0 : 1;
      h_edesc[e].in_vram = in_vram ? 1 : 0;
      h_edesc[e].fused_gate_up = fused_gu ? 1 : 0;
      if (in_vram) {
        d_gu[e].upload(h_gu.back());
        if (!fused_gu) d_up[e].upload(h_up.back());
        d_dn[e].upload(h_dn.back());
        h_edesc[e].gu_code = c_gu;
        h_edesc[e].up_code = c_gu;
        h_edesc[e].down_code = c_dn;
        h_edesc[e].gu_kind = StorageKind::Packed;
        h_edesc[e].down_kind = StorageKind::Packed;
        h_edesc[e].gu_unit = h_gu.back().unit;
        h_edesc[e].up_unit = fused_gu ? h_gu.back().unit : h_up.back().unit;
        h_edesc[e].down_unit = h_dn.back().unit;
        h_edesc[e].gu_rot_in = 256;
        h_edesc[e].gu_rot_out = 1;
        h_edesc[e].down_rot_in = 128;
        h_edesc[e].down_rot_out = down_rot_out;
        h_edesc[e].d_gu_streams = d_gu[e].d_streams;
        h_edesc[e].d_gu_s_row = d_gu[e].d_s_row;
        h_edesc[e].d_gu_sig_in = d_shared_sig;
        if (!fused_gu) {
          h_edesc[e].d_up_streams = d_up[e].d_streams;
          h_edesc[e].d_up_s_row = d_up[e].d_s_row;
        }
        h_edesc[e].d_down_streams = d_dn[e].d_streams;
        h_edesc[e].d_down_s_row = d_dn[e].d_s_row;
        h_edesc[e].d_down_sig_in = d_dn[e].d_sig_in;
        h_edesc[e].d_down_sig_out = d_dn[e].d_sig_out;
        meta.gu_code_mask |= static_cast<uint16_t>(1u << static_cast<int>(c_gu));
        meta.down_code_mask |= static_cast<uint16_t>(1u << static_cast<int>(c_dn));
      }
    }

    Fitq2ExpertDesc* d_edesc = nullptr;
    cudaMalloc(&d_edesc, n_exp * sizeof(Fitq2ExpertDesc));
    cudaMemcpy(d_edesc, h_edesc.data(), n_exp * sizeof(Fitq2ExpertDesc), cudaMemcpyHostToDevice);
    meta.d_experts = d_edesc;

    std::vector<float> h_x(static_cast<size_t>(M) * H);
    for (auto& v : h_x) v = ndist(rng) * (swiglu_limit > 0.0f ? 6.0f : 0.5f);
    std::vector<int32_t> h_ids(static_cast<size_t>(M) * top_k);
    std::vector<float> h_wts(static_cast<size_t>(M) * top_k);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < top_k; ++k) {
        h_ids[static_cast<size_t>(m) * top_k + k] = (m + k * 2) % n_exp;
        h_wts[static_cast<size_t>(m) * top_k + k] = 0.25f + 0.15f * static_cast<float>(k);
      }
    }

    float *d_x = nullptr, *d_y = nullptr, *d_wts = nullptr;
    int32_t* d_ids = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, static_cast<size_t>(M) * H * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_wts, h_wts.size() * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice);

    const cudaError_t err = launch_fitq2_moe_routed_f32(
        meta, d_x, M, d_ids, d_wts, top_k, d_y, scratch, false, swiglu_limit, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> h_combined(static_cast<size_t>(M) * H);
    cudaMemcpy(h_combined.data(), d_y, h_combined.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // If hybrid VRAM+CPU, add CPU-offloaded cold experts on top of GPU VRAM output!
    if (hybrid_cpu_offload) {
      cpu::moe_routed_experts_f32(cpu_ex.data(), n_exp, h_x.data(), M, h_ids.data(), h_wts.data(), top_k,
                                  h_combined.data(), true, swiglu_limit, cpu_mask.data(),
                                  vx::offload::cpu::select_isa());
    }

    // Full CPU AVX2 reference across ALL 6 experts.
    std::vector<float> h_ref(static_cast<size_t>(M) * H, 0.0f);
    cpu::moe_routed_experts_f32(cpu_ex.data(), n_exp, h_x.data(), M, h_ids.data(), h_wts.data(), top_k,
                                h_ref.data(), false, swiglu_limit, nullptr,
                                vx::offload::cpu::select_isa());

    float ma = 0.0f, rl = 0.0f;
    compute_max_err(h_combined, h_ref, ma, rl);
    const bool ok = (err == cudaSuccess) && (ma < 2e-2f) && (rl < 1e-3f);
    if (!ok) ++failures;
    std::printf("%s fitq2_moe mixed-3-code %s (%s+%s+%s, %s, limit=%.1f, rot_out=%d, %s): max_abs=%.2e rel_l2=%.2e\n",
                ok ? "ok  " : "FAIL", label,
                fitq2_code_name(codes[0]), fitq2_code_name(codes[1]), fitq2_code_name(codes[2]),
                fused_gu ? "fused-gu" : "split-w1/w3",
                swiglu_limit, down_rot_out, hybrid_cpu_offload ? "hybrid-VRAM+CPU" : "all-VRAM",
                ma, rl);

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_edesc);
    cudaFree(d_shared_sig);
  };

  {
    const Fitq2Code c_qwen[3] = {Fitq2Code::FQ2, Fitq2Code::FQ3, Fitq2Code::FQ4};
    run_moe_case("qwen4exp", c_qwen, 0.0f, 1, /*hybrid_cpu_offload=*/true, /*fused_gu=*/true);
    const Fitq2Code c_ds41[3] = {Fitq2Code::FQ0P5, Fitq2Code::FQ3P5, Fitq2Code::FQ6};
    run_moe_case("ds41", c_ds41, 10.0f, 128, /*hybrid_cpu_offload=*/false, /*fused_gu=*/false);
  }

  // ---- 4. Table gather (`packedrow` all 15 codes on dim=256 & dim=320 tail ring, `int8row`, `exact` BF16/F16) ----
  {
    int tbl_pass = 0;
    int tbl_total = 0;
    const int64_t n_rows = 16;
    const std::vector<int64_t> row_ids = {0, 3, 7, 15, 2, 11};
    const int count = static_cast<int>(row_ids.size());
    int64_t* d_rids = nullptr;
    cudaMalloc(&d_rids, row_ids.size() * sizeof(int64_t));
    cudaMemcpy(d_rids, row_ids.data(), row_ids.size() * sizeof(int64_t), cudaMemcpyHostToDevice);

    // PackedRow across all 15 codes (dim=256 Engram shape + dim=320 PLE tail-ring shape)
    for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
      const Fitq2CodeSpec& sp = kFitq2CodeSpecs[ci];
      const int dim = (sp.V == 16) ? 320 : 288;  // tests full 256 ring + 64/32 tail ring!
      const int rw = row_words(dim, sp);
      std::vector<uint32_t> h_w(static_cast<size_t>(n_rows) * rw);
      for (auto& w : h_w) w = rng();
      const int nfull = dim / 256;
      const int rem = dim % 256;
      for (int64_t r = 0; r < n_rows; ++r) {
        std::vector<uint32_t> tmp(h_w.begin() + r * rw, h_w.begin() + (r + 1) * rw);
        if (nfull > 0) {
          std::vector<uint32_t> fpart(tmp.begin(), tmp.begin() + nfull * sp.W);
          mask_ring_pad_bits(fpart, static_cast<size_t>(nfull), 256, sp);
          std::copy(fpart.begin(), fpart.end(), tmp.begin());
        }
        if (rem > 0) {
          std::vector<uint32_t> rpart(tmp.begin() + nfull * sp.W, tmp.end());
          mask_ring_pad_bits(rpart, 1, rem, sp);
          std::copy(rpart.begin(), rpart.end(), tmp.begin() + nfull * sp.W);
        }
        std::copy(tmp.begin(), tmp.end(), h_w.begin() + r * rw);
      }
      std::vector<uint16_t> h_sc(static_cast<size_t>(n_rows));
      for (int64_t r = 0; r < n_rows; ++r) h_sc[r] = cpu::f32_to_f16_bits(0.1f + 0.02f * static_cast<float>(r));

      uint32_t* d_w = nullptr;
      uint16_t* d_sc = nullptr;
      float* d_out = nullptr;
      cudaMalloc(&d_w, h_w.size() * sizeof(uint32_t));
      cudaMalloc(&d_sc, h_sc.size() * sizeof(uint16_t));
      cudaMalloc(&d_out, static_cast<size_t>(count) * dim * sizeof(float));
      cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
      cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

      Fitq2TableDesc td{};
      td.kind = StorageKind::PackedRow;
      td.code = sp.code;
      td.rows = n_rows;
      td.dim = dim;
      td.unit = default_unit_f32(sp);
      td.d_streams = d_w;
      td.d_scales_f16 = d_sc;

      cpu::CpuTableView tc{};
      tc.kind = StorageKind::PackedRow;
      tc.code = sp.code;
      tc.rows = n_rows;
      tc.dim = dim;
      tc.unit = td.unit;
      tc.streams = h_w.data();
      tc.scales_f16 = h_sc.data();

      const cudaError_t err = launch_fitq2_table_gather_f32(td, d_rids, count, d_out, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> hg(static_cast<size_t>(count) * dim), hc(static_cast<size_t>(count) * dim);
      cudaMemcpy(hg.data(), d_out, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cpu::table_lookup_rows_f32(tc, row_ids.data(), count, hc.data(), vx::offload::cpu::select_isa());

      float ma = 0.0f, rl = 0.0f;
      compute_max_err(hg, hc, ma, rl);
      ++tbl_total;
      if (err == cudaSuccess && ma <= 1e-5f) ++tbl_pass;
      else {
        std::printf("FAIL fitq2_moe packedrow %s dim=%d: max_abs=%.6f\n", sp.name, dim, ma);
        ++failures;
      }
      cudaFree(d_w);
      cudaFree(d_sc);
      cudaFree(d_out);
    }

    // Int8Row & Exact BF16 (dim=256)
    {
      const int dim = 256;
      std::vector<uint8_t> h_u8(static_cast<size_t>(n_rows) * dim);
      for (auto& b : h_u8) b = static_cast<uint8_t>(rng() & 0xFFu);
      std::vector<uint16_t> h_sc(static_cast<size_t>(n_rows));
      for (int64_t r = 0; r < n_rows; ++r) h_sc[r] = cpu::f32_to_f16_bits(0.01f + 0.003f * static_cast<float>(r));

      uint8_t* d_u8 = nullptr;
      uint16_t* d_sc = nullptr;
      float* d_out = nullptr;
      cudaMalloc(&d_u8, h_u8.size());
      cudaMalloc(&d_sc, h_sc.size() * sizeof(uint16_t));
      cudaMalloc(&d_out, static_cast<size_t>(count) * dim * sizeof(float));
      cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice);
      cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

      Fitq2TableDesc td{};
      td.kind = StorageKind::Int8Row;
      td.rows = n_rows;
      td.dim = dim;
      td.d_u8 = d_u8;
      td.d_scales_f16 = d_sc;

      cpu::CpuTableView tc{};
      tc.kind = StorageKind::Int8Row;
      tc.rows = n_rows;
      tc.dim = dim;
      tc.u8 = h_u8.data();
      tc.scales_f16 = h_sc.data();

      const cudaError_t err = launch_fitq2_table_gather_f32(td, d_rids, count, d_out, nullptr);
      cudaDeviceSynchronize();
      std::vector<float> hg(static_cast<size_t>(count) * dim), hc(static_cast<size_t>(count) * dim);
      cudaMemcpy(hg.data(), d_out, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cpu::table_lookup_rows_f32(tc, row_ids.data(), count, hc.data(), vx::offload::cpu::select_isa());

      float ma = 0.0f, rl = 0.0f;
      compute_max_err(hg, hc, ma, rl);
      ++tbl_total;
      if (err == cudaSuccess && ma <= 1e-6f) ++tbl_pass;
      else {
        std::printf("FAIL fitq2_moe int8row dim=256: max_abs=%.6f\n", ma);
        ++failures;
      }

      // Exact BF16
      std::vector<uint16_t> h_bf16(static_cast<size_t>(n_rows) * dim);
      for (auto& b : h_bf16) {
        const float f = ndist(rng);
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, 4);
        b = static_cast<uint16_t>(bits >> 16);
      }
      uint16_t* d_bf16 = nullptr;
      cudaMalloc(&d_bf16, h_bf16.size() * sizeof(uint16_t));
      cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
      Fitq2TableDesc tbf{};
      tbf.kind = StorageKind::Exact;
      tbf.exact_dtype = ExactDtype::BF16;
      tbf.rows = n_rows;
      tbf.dim = dim;
      tbf.d_u8 = reinterpret_cast<const uint8_t*>(d_bf16);
      cpu::CpuTableView cbf{};
      cbf.kind = StorageKind::Exact;
      cbf.exact_dtype = ExactDtype::BF16;
      cbf.rows = n_rows;
      cbf.dim = dim;
      cbf.u8 = reinterpret_cast<const uint8_t*>(h_bf16.data());

      const cudaError_t err2 = launch_fitq2_table_gather_f32(tbf, d_rids, count, d_out, nullptr);
      cudaDeviceSynchronize();
      cudaMemcpy(hg.data(), d_out, hg.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cpu::table_lookup_rows_f32(cbf, row_ids.data(), count, hc.data(), vx::offload::cpu::select_isa());
      compute_max_err(hg, hc, ma, rl);
      ++tbl_total;
      if (err2 == cudaSuccess && ma == 0.0f) ++tbl_pass;
      else {
        std::printf("FAIL fitq2_moe exact BF16 dim=256: max_abs=%.6f\n", ma);
        ++failures;
      }

      cudaFree(d_bf16);
      cudaFree(d_u8);
      cudaFree(d_sc);
      cudaFree(d_out);
    }

    cudaFree(d_rids);
    std::printf("%s fitq2_moe table gather (packedrow all-15 w/ tail ring + int8row + exact BF16): %d/%d passed\n",
                (tbl_pass == tbl_total) ? "ok  " : "FAIL", tbl_pass, tbl_total);
  }

  return failures;
}

}  // namespace vx::fitq2::gpu
