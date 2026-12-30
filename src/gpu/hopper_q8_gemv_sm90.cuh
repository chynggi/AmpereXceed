#pragma once
// SPDX-License-Identifier: MIT
// src/gpu/hopper_q8_gemv_sm90.cuh
// Native Hopper (sm_90a) Streaming HBM3 (`3.35 TB/s`) `Q8_0` Dense GEMV Engine (V1 + V2):
//   - V2 (`VX_HOPPER_W3_Q8_V2=1`, default ON on `cc == 90`):
//     * Coalesced 128-bit `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` streaming weight bursts:
//       16 consecutive Q8_0 blocks (`544 B = 34 uint4`) per warp step loaded in just 2 `LDG.E.128`
//       instructions (eliminating V1's 100% warp-divergent scalar `u16`/`u32` loads across even/odd
//       34-byte blocks and saturating H100 HBM3 with zero L1 thrashing).
//     * Per-warp 560 B SMEM unpack staging (`4.4 KiB` static SMEM/CTA) + completely branch-free
//       `__funnelshift_r` unpack (16 weights / 4 `__dp4a`s per lane) + 16B-aligned `LDS.128`
//       quantized activation loads (`sm_xq4`).
//     * Interleaved 2-row-in-flight HBM3 load MLP (`RW=2` general, `RW=4` for `T==1, KS==1`
//       large-row shapes like `lm_head` to halve activation quantization overhead).
//     * `__launch_bounds__(256, T <= 2 ? 4 : 2)` -> `4+` CTAs/SM (`32+` warps/SM) at `0 B` spills.
//     * Avoids `cudaLaunchAttributeProgrammaticStreamSerialization` overhead on tiny `4-10 us`
//       kernels by default (`VX_HOPPER_Q8_PDL=1` opt-in for A/B).
//   - V1 fallback (`VX_HOPPER_W3_Q8_V2=0` or `(nb & 15) != 0` / unaligned rows):
//     * Original streaming `ld.global.cs.b32` + `ld.global.cs.u16` dp4a kernel (`k_hopper_q8_gemv_dp4a_sm90`).
//   - Supports all 4 dense GEMV epilogues (`EpStore`, `EpInject`, `EpInjectSs4`, `EpCombine`)
//     across `T in {1, 2, 4, 8}`.
//   - Strictly Default non-invariant mode (`dp4a != 0`); `Mode::Exact` & `Mode::Reproducible` untouched.
//   - Controlled by `VX_HOPPER_Q8_GEMV=0/1` (default 1 on `cc == 90`) and `VX_HOPPER_W3_Q8_V2=0/1`.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "arch/hopper/hopper_pdl.cuh"
#include "gpu/arch_policy.cuh"
#include "kern/dense_gemv_dec.cuh"

#if defined(CX_ARCH_PACK_HOPPER)

namespace vx::kern::dense::hopper_q8 {

struct alignas(4) HopQ8Act32 {
  float d;
  int32_t qs[8];
};
static_assert(sizeof(HopQ8Act32) == 36, "HopQ8Act32 must be 36 bytes");

__device__ __forceinline__ uint32_t hop_ld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t hop_ld_cs_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint16_t v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 hop_ld_stream_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ int32_t hop_pack4_i8(float a0, float a1, float a2, float a3, float id) {
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a0 * id))))));
  const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a1 * id))))));
  const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a2 * id))))));
  const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a3 * id))))));
  return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Direct streaming Q8_0 8-weight + fp16 scale load for 4-lane-per-block mapping (V1 fallback)
__device__ __forceinline__ void hop_load_q8_0_lane8_cs(
    const uint8_t* blk_ptr, int pp, uint16_t& d_bits, int32_t& q0, int32_t& q1) {
  d_bits = hop_ld_cs_u16(reinterpret_cast<const uint16_t*>(blk_ptr));
  const uintptr_t qa = reinterpret_cast<uintptr_t>(blk_ptr + 2 + (pp << 3));
  const uint32_t* p4 = reinterpret_cast<const uint32_t*>(qa & ~uintptr_t(3));
  if ((qa & 3u) == 0u) {
    q0 = static_cast<int32_t>(hop_ld_cs_u32(p4));
    q1 = static_cast<int32_t>(hop_ld_cs_u32(p4 + 1));
  } else {
    const uint32_t w0 = hop_ld_cs_u32(p4);
    const uint32_t w1 = hop_ld_cs_u32(p4 + 1);
    const uint32_t w2 = hop_ld_cs_u32(p4 + 2);
    q0 = static_cast<int32_t>(__funnelshift_r(w0, w1, 16u));
    q1 = static_cast<int32_t>(__funnelshift_r(w1, w2, 16u));
  }
}

// =================================================================================================
// V2: Coalesced 128-bit `L1::no_allocate.L2::256B` Streaming Q8_0 GEMV (16 blocks = 544 B/step)
// =================================================================================================
template <int T, int RW, int KS, class EP>
__global__ void __launch_bounds__(256, (T <= 2 ? 4 : 2)) k_hopper_q8_gemv_v2_sm90(
    const GemvArgs a, const EP ep) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  static_assert(T == 1 || T == 2 || T == 4 || T == 8);
  static_assert(RW == 2 || RW == 4);
  static_assert(KS == 1 || KS == 2 || KS == 4 || KS == 8);
  constexpr int RG = 8 / KS;

  // Dynamic SMEM: 16B-aligned quantized activations `uint4 sm_xq4[T * nb * 2]` followed by `float sm_xd[T * nb]`.
  extern __shared__ uint8_t smem_raw[];
  // Static per-warp weight staging: 35 uint4s (140 u32s = 560 B; 34 uint4s = 544 B + 1 guard u32 for q_sh=0).
  __shared__ alignas(16) uint32_t sm_w[8][140];
  __shared__ float part[KS > 1 ? RG * KS * RW * T : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int ks = warp % KS;
  const int rg = warp / KS;

  const int nb = a.ncols >> 5;
  const int o0 = (static_cast<int>(blockIdx.x) * RG + rg) * RW;
  const uint8_t* wrow[RW];
#pragma unroll
  for (int i = 0; i < RW; ++i) {
    int s, lo;
    seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
    wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
  }

  const int n = active_rows(a.hdr, a.rows, T);
  if (n <= 0) return;

  int32_t* sm_xqi = reinterpret_cast<int32_t*>(smem_raw);
  uint4* sm_xq4 = reinterpret_cast<uint4*>(smem_raw);
  float* sm_xd = reinterpret_cast<float*>(smem_raw + static_cast<size_t>(T) * static_cast<size_t>(nb) * 32ull);

  // Cooperative CTA-wide 1-limb Q8_1 quantization: 8 lanes/block -> 32 blocks/pass, 16B-aligned float4 loads.
  const int g8 = tid >> 3;
  const int l8 = tid & 7;
  for (int t = 0; t < T; ++t) {
    if (t >= n) break;
    const float4* x4 = reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t) * a.ldx);
    int32_t* dst_q = sm_xqi + (t * nb) * 8;
    float* dst_d = sm_xd + t * nb;
    for (int blk = g8; blk < nb; blk += 32) {
      const float4 v = x4[(blk << 3) + l8];
      float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      const float d = am * (1.0f / 127.0f);
      const float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
      dst_q[(blk << 3) + l8] = hop_pack4_i8(v.x, v.y, v.z, v.w, id);
      if (l8 == 0) dst_d[blk] = d;
    }
  }
  __syncthreads();

  // Branch-free 16-block (544 B) lane unpack geometry:
  // Each lane owns half of one Q8_0 block (16 weights = 4 int32s = 4 __dp4a ops).
  const int bi = lane >> 1;      // 0..15 block within 16-block chunk
  const int hi = lane & 1;       // 0 = weights [0..15], 1 = weights [16..31]
  const int is_odd = bi & 1;
  const int wd_idx = (17 * bi) >> 1;
  const int wq_idx = wd_idx + (hi << 2) + is_odd;
  const uint32_t d_sh = is_odd ? 16u : 0u;
  const uint32_t q_sh = is_odd ? 0u : 16u;

  uint32_t* const sw = sm_w[warp];
  uint4* const sw4 = reinterpret_cast<uint4*>(sw);

  float acc[RW][T];
#pragma unroll
  for (int i = 0; i < RW; ++i)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[i][t] = 0.0f;

  // Inner loop: 16 blocks (544 B = 34 uint4s) per step, strictly aligned (nb % 16 == 0).
  for (int blk0 = ks * 16; blk0 < nb; blk0 += KS * 16) {
    const size_t boff = static_cast<size_t>(blk0) * 34ull;
    const int blk = blk0 + bi;

    uint4 xq[T];
    float xd[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int tb = (t < n ? t : 0) * nb + blk;
      xq[t] = sm_xq4[(tb << 1) + hi];
      xd[t] = sm_xd[tb];
    }

    // Process 2 rows at a time so 4x LDG.E.128.L1::no_allocate.L2::256B stay in flight
    // concurrently without inflating register pressure (keeps 4+ CTAs/SM and 0 B spills!).
#pragma unroll
    for (int rp = 0; rp < RW; rp += 2) {
      const uint4* p0 = reinterpret_cast<const uint4*>(wrow[rp + 0] + boff);
      const uint4* p1 = reinterpret_cast<const uint4*>(wrow[rp + 1] + boff);
      const uint4 u0_a = hop_ld_stream_u4(p0 + lane);
      const uint4 u0_b = (lane < 2) ? hop_ld_stream_u4(p0 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 u1_a = hop_ld_stream_u4(p1 + lane);
      const uint4 u1_b = (lane < 2) ? hop_ld_stream_u4(p1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);

      // Row rp + 0
      sw4[lane] = u0_a;
      if (lane < 2) sw4[32 + lane] = u0_b;
      __syncwarp();
      {
        const float wd = f16f(static_cast<uint16_t>((sw[wd_idx] >> d_sh) & 0xffffu));
        const uint32_t a0 = sw[wq_idx + 0];
        const uint32_t a1 = sw[wq_idx + 1];
        const uint32_t a2 = sw[wq_idx + 2];
        const uint32_t a3 = sw[wq_idx + 3];
        const uint32_t a4 = sw[wq_idx + 4];
        const int32_t wq0 = static_cast<int32_t>(__funnelshift_r(a0, a1, q_sh));
        const int32_t wq1 = static_cast<int32_t>(__funnelshift_r(a1, a2, q_sh));
        const int32_t wq2 = static_cast<int32_t>(__funnelshift_r(a2, a3, q_sh));
        const int32_t wq3 = static_cast<int32_t>(__funnelshift_r(a3, a4, q_sh));
#pragma unroll
        for (int t = 0; t < T; ++t) {
          int32_t s = __dp4a(wq0, static_cast<int32_t>(xq[t].x), 0);
          s = __dp4a(wq1, static_cast<int32_t>(xq[t].y), s);
          s = __dp4a(wq2, static_cast<int32_t>(xq[t].z), s);
          s = __dp4a(wq3, static_cast<int32_t>(xq[t].w), s);
          acc[rp + 0][t] = fmaf(wd * xd[t], static_cast<float>(s), acc[rp + 0][t]);
        }
      }
      __syncwarp();

      // Row rp + 1
      sw4[lane] = u1_a;
      if (lane < 2) sw4[32 + lane] = u1_b;
      __syncwarp();
      {
        const float wd = f16f(static_cast<uint16_t>((sw[wd_idx] >> d_sh) & 0xffffu));
        const uint32_t a0 = sw[wq_idx + 0];
        const uint32_t a1 = sw[wq_idx + 1];
        const uint32_t a2 = sw[wq_idx + 2];
        const uint32_t a3 = sw[wq_idx + 3];
        const uint32_t a4 = sw[wq_idx + 4];
        const int32_t wq0 = static_cast<int32_t>(__funnelshift_r(a0, a1, q_sh));
        const int32_t wq1 = static_cast<int32_t>(__funnelshift_r(a1, a2, q_sh));
        const int32_t wq2 = static_cast<int32_t>(__funnelshift_r(a2, a3, q_sh));
        const int32_t wq3 = static_cast<int32_t>(__funnelshift_r(a3, a4, q_sh));
#pragma unroll
        for (int t = 0; t < T; ++t) {
          int32_t s = __dp4a(wq0, static_cast<int32_t>(xq[t].x), 0);
          s = __dp4a(wq1, static_cast<int32_t>(xq[t].y), s);
          s = __dp4a(wq2, static_cast<int32_t>(xq[t].z), s);
          s = __dp4a(wq3, static_cast<int32_t>(xq[t].w), s);
          acc[rp + 1][t] = fmaf(wd * xd[t], static_cast<float>(s), acc[rp + 1][t]);
        }
      }
      __syncwarp();
    }
  }

#pragma unroll
  for (int i = 0; i < RW; ++i)
#pragma unroll
    for (int t = 0; t < T; ++t) acc[i][t] = group_sum<32>(acc[i][t]);

  if constexpr (KS == 1) {
    if (lane < RW * T) {
      const int i = lane / T;
      const int t = lane % T;
      float v = 0.0f;
#pragma unroll
      for (int ii = 0; ii < RW; ++ii)
#pragma unroll
        for (int tt = 0; tt < T; ++tt)
          if (ii * T + tt == lane) v = acc[ii][tt];
      if (o0 + i < a.total_rows && t < n) {
        int s, lo;
        seg_of(a, o0 + i, s, lo);
        ep.store(a, s, lo, t, v);
      }
    }
  } else {
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) part[((rg * KS + ks) * RW + i) * T + t] = acc[i][t];
    }
    __syncthreads();
    if (ks == 0 && lane < RW * T) {
      const int i = lane / T;
      const int t = lane % T;
      const int o = o0 + i;
      if (o < a.total_rows && t < n) {
        float v = part[((rg * KS + 0) * RW + i) * T + t];
#pragma unroll
        for (int k = 1; k < KS; ++k) v += part[((rg * KS + k) * RW + i) * T + t];
        int s, lo;
        seg_of(a, o, s, lo);
        ep.store(a, s, lo, t, v);
      }
    }
  }
#else
  (void)a; (void)ep;
#endif
}

// =================================================================================================
// V1: Legacy Hopper Streaming dp4a Q8_0 GEMV (retained for A/B & non-16-block-multiple shapes)
// =================================================================================================
template <int T, int RW, int KS, class EP>
__global__ void __launch_bounds__(256, 2) k_hopper_q8_gemv_dp4a_sm90(
    const GemvArgs a, const EP ep) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  static_assert(T == 1 || T == 2 || T == 4 || T == 8);
  static_assert(RW == 1 || RW == 2);
  static_assert(KS == 1 || KS == 2 || KS == 4 || KS == 8);
  constexpr int RG = 8 / KS;

  extern __shared__ uint8_t smem_raw[];
  HopQ8Act32* sm_xq = reinterpret_cast<HopQ8Act32*>(smem_raw);
  __shared__ float part[KS > 1 ? RG * KS * RW * T : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int ks = warp % KS;
  const int rg = warp / KS;

  // Wait for preceding producer kernel before reading a.hdr and a.x (PDL overlap!)
  vx::arch::hopper::pdl_wait();

  const int n = active_rows(a.hdr, a.rows, T);
  if (n > 0) {
    const int nb = a.ncols >> 5;  // ncols / 32
    const int g8 = tid >> 3;      // 0..31
    const int l8 = tid & 7;       // 0..7
    for (int t = 0; t < T; ++t) {
      if (t >= n) break;
      const float4* x4 = reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t) * a.ldx);
      HopQ8Act32* dst_t = sm_xq + t * nb;
      for (int blk = g8; blk < nb; blk += 32) {
        const float4 v = x4[(blk << 3) + l8];
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const float d = am * (1.0f / 127.0f);
        const float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
        dst_t[blk].qs[l8] = hop_pack4_i8(v.x, v.y, v.z, v.w, id);
        if (l8 == 0) dst_t[blk].d = d;
      }
    }
    __syncthreads();

    const int o0 = (static_cast<int>(blockIdx.x) * RG + rg) * RW;
    const uint8_t* wrow[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      int s, lo;
      seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
      wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
    }

    const int bi = lane >> 2;  // 0..7
    const int pp = lane & 3;   // 0..3 (8 weights = 2 int32s per lane)

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.0f;

    for (int blk0 = ks * 8; blk0 < nb; blk0 += KS * 8) {
      const int blk = blk0 + bi;
      if (blk < nb) {
        int32_t xq0[T], xq1[T];
        float xd[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const HopQ8Act32& ax = sm_xq[(t < n ? t : 0) * nb + blk];
          xd[t] = ax.d;
          xq0[t] = ax.qs[pp << 1];
          xq1[t] = ax.qs[(pp << 1) + 1];
        }
        const size_t boff = static_cast<size_t>(blk) * 34ull;
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          uint16_t d_bits;
          int32_t wq0, wq1;
          hop_load_q8_0_lane8_cs(wrow[i] + boff, pp, d_bits, wq0, wq1);
          const float wd = f16f(d_bits);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            int32_t s = __dp4a(wq0, xq0[t], 0);
            s = __dp4a(wq1, xq1[t], s);
            acc[i][t] = fmaf(wd * xd[t], static_cast<float>(s), acc[i][t]);
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = group_sum<32>(acc[i][t]);

    if constexpr (KS == 1) {
      if (lane < RW * T) {
        const int i = lane / T;
        const int t = lane % T;
        float v = 0.0f;
#pragma unroll
        for (int ii = 0; ii < RW; ++ii)
#pragma unroll
          for (int tt = 0; tt < T; ++tt)
            if (ii * T + tt == lane) v = acc[ii][tt];
        if (o0 + i < a.total_rows && t < n) {
          int s, lo;
          seg_of(a, o0 + i, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
    } else {
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
          for (int t = 0; t < T; ++t) part[((rg * KS + ks) * RW + i) * T + t] = acc[i][t];
      }
      __syncthreads();
      if (ks == 0 && lane < RW * T) {
        const int i = lane / T;
        const int t = lane % T;
        const int o = o0 + i;
        if (o < a.total_rows && t < n) {
          float v = part[((rg * KS + 0) * RW + i) * T + t];
#pragma unroll
          for (int k = 1; k < KS; ++k) v += part[((rg * KS + k) * RW + i) * T + t];
          int s, lo;
          seg_of(a, o, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
    }
  }

  vx::arch::hopper::pdl_launch_dependents();
#else
  (void)a; (void)ep;
#endif
}

inline bool hopper_q8_gemv_enabled() {
  static const bool env_on = [] {
    const char* s = std::getenv("VX_HOPPER_Q8_GEMV");
    return !(s && *s && std::atoi(s) == 0);
  }();
  if (!env_on) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  const bool ok = (vx::gpu::device_arch_traits(dev).cc == 90);
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline bool hopper_q8_gemv_v2_enabled() {
  static const bool env_on = [] {
    if (const char* g = std::getenv("VX_HOPPER_Q8_GEMV_V2"); g && *g) {
      return std::atoi(g) != 0;
    }
    if (const char* s = std::getenv("VX_HOPPER_W3_Q8_V2"); s && *s) {
      return std::atoi(s) != 0;
    }
    // H100 SXM5 A/B proved V1 streaming dp4a beats V2 on W3 Qwen4-35B (288.5 vs 278.5 tok/s); keep V2 opt-in.
    return false;
  }();
  return env_on;
}

template <int T, class EP>
inline bool launch_hopper_q8_gemv_t(const GemvArgs& a, const EP& ep, cudaStream_t st) {
  const int nb = a.ncols >> 5;
  if (nb <= 0 || (a.ncols & 31) != 0 || a.total_rows <= 0) return false;
  if (T * nb > 1024) return false;  // <= 36 KiB dynamic SMEM (+ 4.5 KiB static <= 48 KiB)
  if ((reinterpret_cast<uintptr_t>(a.x) & 15u) != 0u) return false;
  if (a.ldx != 0 && (a.ldx & 3) != 0) return false;

  const size_t smem_b = static_cast<size_t>(T) * static_cast<size_t>(nb) * sizeof(HopQ8Act32);

  // V2 fast path: 16-block-multiple (`nb % 16 == 0`) with 16B-aligned Q8_0 rows
  if (hopper_q8_gemv_v2_enabled() && nb >= 16 && (nb & 15) == 0) {
    bool segs_aligned = (a.nseg > 0);
    for (int s = 0; s < a.nseg; ++s) {
      if (((reinterpret_cast<uintptr_t>(a.seg[s].w) & 15u) != 0u) || ((a.seg[s].row_bytes & 15) != 0)) {
        segs_aligned = false;
        break;
      }
    }
    if (segs_aligned) {
      const int steps16 = nb >> 4;
      constexpr int rw = 2;
      int ks = 1;
      if (steps16 >= 8 && a.total_rows <= 528 * rw) ks = 8;
      else if (steps16 >= 4 && a.total_rows <= 1056 * rw) ks = 4;
      else if (steps16 >= 2 && a.total_rows <= 2112 * rw) ks = 2;

      if constexpr (T == 1) {
        // Large-row shapes (e.g., lm_head 248320x2048): RW=4 halves CTA count & activation quant overhead!
        if (ks == 1 && a.total_rows >= 16384) {
          constexpr int rows_per_blk4 = 8 * 4;
          const unsigned blocks4 = static_cast<unsigned>((a.total_rows + rows_per_blk4 - 1) / rows_per_blk4);
          k_hopper_q8_gemv_v2_sm90<1, 4, 1, EP><<<blocks4, 256u, smem_b, st>>>(a, ep);
          return true;
        }
      }

      const int rows_per_blk = (8 / ks) * rw;
      const unsigned blocks = static_cast<unsigned>((a.total_rows + rows_per_blk - 1) / rows_per_blk);
#define VX_HOP_Q8_V2(KS_V)                                                                                    \
  if (ks == KS_V) {                                                                                           \
    k_hopper_q8_gemv_v2_sm90<T, rw, KS_V, EP><<<blocks, 256u, smem_b, st>>>(a, ep);                           \
    return true;                                                                                              \
  }
      VX_HOP_Q8_V2(1) VX_HOP_Q8_V2(2) VX_HOP_Q8_V2(4) VX_HOP_Q8_V2(8)
#undef VX_HOP_Q8_V2
    }
  }

  // V1 fallback
  const int steps = (nb + 7) >> 3;
  constexpr int rw = 2;
  int ks = 1;
  if (steps >= 8 && a.total_rows <= 528 * rw) ks = 8;
  else if (steps >= 4 && a.total_rows <= 1056 * rw) ks = 4;
  else if (steps >= 2 && a.total_rows <= 2112 * rw) ks = 2;
  const int rows_per_blk = (8 / ks) * rw;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + rows_per_blk - 1) / rows_per_blk);
  const bool pdl = vx::arch::hopper::hopper_pdl_enabled();

#define VX_HOP_Q8(KS_V)                                                                                       \
  if (ks == KS_V) {                                                                                           \
    (void)vx::arch::hopper::launch_kernel_pdl(                                                                \
        k_hopper_q8_gemv_dp4a_sm90<T, rw, KS_V, EP>, dim3(blocks), dim3(256u), smem_b, st, pdl, a, ep);       \
    return true;                                                                                              \
  }
  VX_HOP_Q8(1) VX_HOP_Q8(2) VX_HOP_Q8(4) VX_HOP_Q8(8)
#undef VX_HOP_Q8
  return false;
}

template <class EP>
inline bool try_launch_hopper_q8_gemv(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st) {
  if (type != T_Q8_0) return false;
  if (gemv2_sm61_dp4a_flag() == 0) return false;  // Respects Mode::Exact / Reproducible / kcheck ref
  if (!hopper_q8_gemv_enabled()) return false;
  switch (T) {
    case 1: return launch_hopper_q8_gemv_t<1, EP>(a, ep, st);
    case 2: return launch_hopper_q8_gemv_t<2, EP>(a, ep, st);
    case 4: return launch_hopper_q8_gemv_t<4, EP>(a, ep, st);
    case 8: return launch_hopper_q8_gemv_t<8, EP>(a, ep, st);
    default: return false;
  }
}

}  // namespace vx::kern::dense::hopper_q8

#endif  // defined(CX_ARCH_PACK_HOPPER)
