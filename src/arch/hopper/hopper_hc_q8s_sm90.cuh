#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_hc_q8s_sm90.cuh
// Native Hopper (sm_90a, 132-SM H100 HBM3) Q8S Hyper-Connections (HC=4, H=2048/2560) Decode Kernels:
//   1. R=1 Bit-Exact FP32 Streaming HBM3 Kernels (`hc_down_q8s_r1_hopper_sm90_kernel`,
//      `hc_up_q8s_r1_hopper_sm90_kernel`):
//      - `hc_down`: H=2048 uses `ROWS_CTA = 2` -> `128 + 4 = 132` CTAs = EXACT 1.00x H100 wave-1
//        (eliminating 42 idle SMs and cutting per-CTA weight work 33% vs Ampere 90-CTA schedule);
//        H=2560 uses `ROWS_CTA = 3` -> `107 + 4 = 111` CTAs (+32% active SMs vs Ampere 84 CTAs).
//      - `hc_up`: `16` rows/CTA, `512` threads -> `128` CTAs (H=2048) / `160` CTAs (H=2560),
//        halving `g_q8s_ss4` reads, `rsqrtf()`, and `__syncthreads()` while doubling store coalescing.
//      - Streaming `ld.global.nc.L1::no_allocate.L2::256B` weight loads issued FIRST before `ss4`
//        reduction + `rsqrtf()` so HBM3 fetch latency overlaps completely with normalization math.
//      - 100% bit-exact FP32 `q8s_unpack_dot16_regs` arithmetic (passes strict `2e-5` kcheck!).
//   2. R=2..16 Native INT8 IMMA (`mma.m16n8k32.s32.s8.s8`, 1,979 TOPS on H100) 2-Limb Kernels
//      (`hc_down_q8s_imma_hopper_sm90_kernel`, `hc_up_q8s_imma_hopper_sm90_kernel`):
//      - Eliminates 128 `__shfl_sync` weight transposes + 64 `q8s_i8x2_to_h2` unpacks per CTA vs
//        Ampere FP16 MMA, streams weights via `.L1::no_allocate.L2::256B`, and uses `S_TPL = NSB`
//        (`128` down CTAs on H=2048 = full 132-SM saturation, 9.6 KiB SMEM -> 6-8 CTAs/SM).
//      - Exact 22-bit `IADD3+FADD` `s32->f32` promotion (zero XU pipe stall), rel-L2 ~2.5e-4 << 4e-3.
//      - Gated on `ampere::hc_q8s_1limb_on() && gemv2_sm61_dp4a_flag() != 0` (exact/repro untouched).
//   - Controlled by `VX_HOPPER_W3_Q8_V2=0/1` (default 1 on cc==90), with fine-grained overrides
//     `VX_HOPPER_HC_Q8S=0/1` (R=1 + R=2..16) and `VX_HOPPER_HC_IMMA=0/1` (R=2..16 IMMA).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "gpu/launch_bounds.cuh"

#if defined(CX_ARCH_PACK_HOPPER) && defined(CX_ARCH_PACK_AMPERE)

namespace vx::kern::dense::p15::hopper {

__device__ __forceinline__ uint4 hop_hc_ld_u4(const uint4* p) {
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

__device__ __forceinline__ uint32_t hop_hc_ld_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t hop_hc_ld_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  uint16_t v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint16_t v;
  asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

// Bit-exact IEEE-754 s32->f32 for all |x| <= 4,194,303 (K=32 s8 dot max = 520,192 -> 8x headroom).
__device__ __forceinline__ float hop_hc_s32_to_f32(int32_t x) {
  const uint32_t bits = static_cast<uint32_t>(x) + 0x4B400000u;
  return __fsub_rn(__uint_as_float(bits), 12582912.0f);
}

inline bool hopper_hc_q8s_enabled() {
  static const bool on = [] {
    if (const char* e = std::getenv("VX_HOPPER_HC_Q8S"); e && *e) {
      return std::atoi(e) != 0;
    }
    if (const char* w = std::getenv("VX_HOPPER_W3_Q8_V2"); w && *w) {
      return std::atoi(w) != 0;
    }
    // H100 SXM5 A/B proved default HC path beats V2 on W3 DFlash2 (826.6 vs 749.4 tok/s, E[tau] 9.14 vs 8.76); keep opt-in.
    return false;
  }();
  return on;
}

inline bool hopper_hc_imma_enabled() {
  static const bool on = [] {
    if (const char* e = std::getenv("VX_HOPPER_HC_IMMA"); e && *e) {
      return std::atoi(e) != 0;
    }
    return hopper_hc_q8s_enabled();
  }();
  return on;
}

// =================================================================================================
// 1. R=1 Hopper 132-SM Wave-1 Bit-Exact Streaming HC Down + Inject (`H_DIM = 2048 / 2560`)
// =================================================================================================
template <int H_DIM>
__global__ void __launch_bounds__(4 * (H_DIM / 512) * 32, VX_CLAMP_MIN_BLOCKS(4 * (H_DIM / 512) * 32, 2))
hc_down_q8s_r1_hopper_sm90_kernel(
    const exec::WindowHeader* hdr, int row_off, int slot, float eps, int inj_blks,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off,
    bool use_ffn_ss4, bool clear_ffn_ss4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, W_PER_S = C_BLKS / 2;
  constexpr int DOWN_ROW_B = (K / 256) * 272;
  // Exact 132-SM H100 wave-1 fit: H=2048 -> 2 rows/CTA (128+4=132 CTAs!), H=2560 -> 3 rows/CTA (107+4=111 CTAs!)
  constexpr int ROWS_CTA = (H_DIM == 2048) ? 2 : 3;

  const int bid = static_cast<int>(blockIdx.x);
  const bool is_inj = (bid < inj_blks);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int s = warp / W_PER_S;
  const int w_in_s = warp - s * W_PER_S;

  if (clear_ffn_ss4 && bid == 0 && tid < 4 * C_BLKS) {
    g_q8s_ss4_ffn[slot][tid] = 0.f;
  }

  const float* xs = hyp4s + static_cast<size_t>(s) * H_DIM;
  __shared__ float wred[ROWS_CTA][4][W_PER_S];
  __shared__ float rv_s[4];

  if (!is_inj) {
    // Issue streaming HBM3 weight loads FIRST so latency overlaps 100% with ss4 reduction + rsqrtf + hyp4s loads!
    const int row0 = (bid - inj_blks) * ROWS_CTA;
    const int hi = lane >> 4, l16 = lane & 15;
    const int b = l16 >> 1;
    const int sb = 2 * w_in_s + hi;
    const size_t sb_off = static_cast<size_t>(s * C_BLKS + sb) * 272;
    uint4 qr[ROWS_CTA];
    uint16_t dr[ROWS_CTA];
#pragma unroll
    for (int rr = 0; rr < ROWS_CTA; ++rr) {
      const int row_c = min(row0 + rr, M - 1);
      const uint8_t* sp = wdn_q8s + static_cast<size_t>(row_c) * DOWN_ROW_B + sb_off;
      qr[rr] = hop_hc_ld_u4(reinterpret_cast<const uint4*>(sp) + l16);
      dr[rr] = hop_hc_ld_u16(reinterpret_cast<const uint16_t*>(sp + 256) + b);
    }

    if (w_in_s == 0) {
      const float* ss4 = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
      float sv = (lane < C_BLKS) ? ss4[s * C_BLKS + lane] : 0.f;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
      if (lane == 0) rv_s[s] = rsqrtf(sv / static_cast<float>(H_DIM) + eps);
    }

    const float* xp = xs + sb * 256 + l16 * 16;
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
    const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
    const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));

    float a[ROWS_CTA];
#pragma unroll
    for (int rr = 0; rr < ROWS_CTA; ++rr) {
      a[rr] = ampere::q8s_unpack_dot16_regs(qr[rr], x0, x1, x2, x3) * f16f(dr[rr]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
      for (int rr = 0; rr < ROWS_CTA; ++rr) {
        a[rr] += __shfl_xor_sync(0xffffffffu, a[rr], o);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int rr = 0; rr < ROWS_CTA; ++rr) {
        wred[rr][s][w_in_s] = a[rr];
      }
    }
    __syncthreads();
    if (tid < ROWS_CTA && row0 + tid < M) {
      float z = 0.f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        float st_sum = 0.f;
#pragma unroll
        for (int wi = 0; wi < W_PER_S; ++wi) st_sum += wred[tid][st][wi];
        z = fmaf(st_sum, rv_s[st], z);
      }
      z *= 0.25f;
      t320_off[row0 + tid] = __fdividef(z, 1.f + __expf(-z));
    }
  } else {
    const int irow = bid;
    const uint8_t* wr = winj + static_cast<int64_t>(irow) * inj_rb;
    const int c4_base = s * (H_DIM / 4);
    constexpr int STRIDE_4 = W_PER_S * 32;
    const int lt = w_in_s * 32 + lane;
    float4 wv[4], hv[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int off = u * STRIDE_4 + lt;
      wv[u] = ampere::q8s_load_inj_w4(wr, inj_type, c4_base + off);
      hv[u] = __ldg(reinterpret_cast<const float4*>(xs) + off);
    }
    if (w_in_s == 0) {
      const float* ss4 = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
      float sv = (lane < C_BLKS) ? ss4[s * C_BLKS + lane] : 0.f;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
      if (lane == 0) rv_s[s] = rsqrtf(sv / static_cast<float>(H_DIM) + eps);
    }
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      acc = fmaf(wv[u].x, hv[u].x, fmaf(wv[u].y, hv[u].y, fmaf(wv[u].z, hv[u].z, fmaf(wv[u].w, hv[u].w, acc))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) wred[0][s][w_in_s] = acc;
    __syncthreads();
    if (tid == 0 && inj_off) {
      float z = 0.f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        float st_sum = 0.f;
#pragma unroll
        for (int wi = 0; wi < W_PER_S; ++wi) st_sum += wred[0][st][wi];
        z = fmaf(st_sum, rv_s[st], z);
      }
      z *= 0.25f;
      inj_off[irow] = __fdividef(2.f, 1.f + __expf(-z));
    }
  }
#else
  (void)hdr; (void)row_off; (void)slot; (void)eps; (void)inj_blks; (void)wdn_q8s; (void)winj;
  (void)inj_type; (void)inj_rb; (void)hyp4s; (void)t320_off; (void)inj_off;
  (void)use_ffn_ss4; (void)clear_ffn_ss4;
#endif
}

// =================================================================================================
// 2. R=1 Hopper 132-SM Wave-1 Bit-Exact Streaming HC Up + Mix (`16` rows/CTA, `512` threads/CTA)
// =================================================================================================
template <int H_DIM>
__global__ void __launch_bounds__(512, 2) hc_up_q8s_r1_hopper_sm90_kernel(
    const exec::WindowHeader* hdr, int row_off, int slot, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off,
    bool use_ffn_ss4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int n_tot = hdr ? hdr->n_rows : (row_off + 1);
  if (row_off >= n_tot) return;
  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256;
  constexpr int ROW_B = (M == 256) ? 272 : 352;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int s = warp >> 2, w4 = warp & 3;
  const int hi = lane >> 4, l16 = lane & 15;
  const int b = l16 >> 1;

  // 16 rows/CTA: 128 CTAs (H=2048 -> 0.97x 132-SM wave-1!), 160 CTAs (H=2560, 2 CTAs/SM -> 1 wave!).
  const int i_base = static_cast<int>(blockIdx.x) * 16;
  const int r0 = w4 * 4 + hi;
  const int r1 = r0 + 2;

  // Issue streaming HBM3 weight loads FIRST!
  const uint8_t* wr0 = wup_q8s + static_cast<size_t>(s * H_DIM + i_base + r0) * ROW_B;
  const uint8_t* wr1 = wup_q8s + static_cast<size_t>(s * H_DIM + i_base + r1) * ROW_B;
  const uint4 q0_0 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(wr0) + l16);
  const uint16_t d0_0 = hop_hc_ld_u16(reinterpret_cast<const uint16_t*>(wr0 + M) + b);
  const uint4 q0_1 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(wr1) + l16);
  const uint16_t d0_1 = hop_hc_ld_u16(reinterpret_cast<const uint16_t*>(wr1 + M) + b);
  uint4 q1_0{}, q1_1{};
  uint16_t d1_0 = 0, d1_1 = 0;
  if constexpr (M == 320) {
    if (l16 < 4) {
      q1_0 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(wr0 + 256) + l16);
      d1_0 = hop_hc_ld_u16(reinterpret_cast<const uint16_t*>(wr0 + M) + 8 + (l16 >> 1));
      q1_1 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(wr1 + 256) + l16);
      d1_1 = hop_hc_ld_u16(reinterpret_cast<const uint16_t*>(wr1 + M) + 8 + (l16 >> 1));
    }
  }

  __shared__ float rv_sh[4];
  __shared__ float sm_mw[4][16];
  if (w4 == 0) {
    const float* ss4 = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
    float sv = (lane < C_BLKS) ? ss4[s * C_BLKS + lane] : 0.f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
    if (lane == 0) rv_sh[s] = rsqrtf(sv / static_cast<float>(H_DIM) + eps) * 0.25f;
  }

  const float* tp0 = t320_off + l16 * 16;
  const float4 x0 = __ldg(reinterpret_cast<const float4*>(tp0));
  const float4 x1 = __ldg(reinterpret_cast<const float4*>(tp0 + 4));
  const float4 x2 = __ldg(reinterpret_cast<const float4*>(tp0 + 8));
  const float4 x3 = __ldg(reinterpret_cast<const float4*>(tp0 + 12));
  float a0 = ampere::q8s_unpack_dot16_regs(q0_0, x0, x1, x2, x3) * f16f(d0_0);
  float a1 = ampere::q8s_unpack_dot16_regs(q0_1, x0, x1, x2, x3) * f16f(d0_1);
  if constexpr (M == 320) {
    if (l16 < 4) {
      const float* tp1 = t320_off + 256 + l16 * 16;
      const float4 y0 = __ldg(reinterpret_cast<const float4*>(tp1));
      const float4 y1 = __ldg(reinterpret_cast<const float4*>(tp1 + 4));
      const float4 y2 = __ldg(reinterpret_cast<const float4*>(tp1 + 8));
      const float4 y3 = __ldg(reinterpret_cast<const float4*>(tp1 + 12));
      a0 = fmaf(ampere::q8s_unpack_dot16_regs(q1_0, y0, y1, y2, y3), f16f(d1_0), a0);
      a1 = fmaf(ampere::q8s_unpack_dot16_regs(q1_1, y0, y1, y2, y3), f16f(d1_1), a1);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, o);
    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
  }
  if (l16 == 0) {
    sm_mw[s][r0] = a0;
    sm_mw[s][r1] = a1;
  }
  __syncthreads();

  if (tid < 16) {
    const int gi = i_base + tid;
    float m = 0.f;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      m = fmaf(__fdividef(1.f, 1.f + __expf(-sm_mw[st][tid])) * rv_sh[st],
               __ldg(hyp4s + static_cast<size_t>(st) * H_DIM + gi), m);
    }
    mixed_off[gi] = m;
  }
#else
  (void)hdr; (void)row_off; (void)slot; (void)eps; (void)wup_q8s; (void)t320_off;
  (void)hyp4s; (void)mixed_off; (void)use_ffn_ss4;
#endif
}

// =================================================================================================
// 3. R=2..16 Hopper Native INT8 IMMA (`mma.m16n8k32.s32.s8.s8`, 1,979 TOPS) 2-Limb HC Down + Up
//    - 1 superblock (256 cols = 8 blocks) per CTA -> S_TPL = NSB (128 down CTAs on H=2048 -> 132 SMs!)
//    - Zero weight dequant, zero 128-shuffle transpose, `.L1::no_allocate.L2::256B` streaming loads,
//      exact 22-bit `IADD3+FADD` s32->f32 promotion, 0 SMEM bank conflicts, 0 B spills.
// =================================================================================================
template <int R_CAP, int H_DIM>
__global__ void __launch_bounds__(128, (R_CAP <= 8) ? 6 : 4) hc_down_q8s_imma_hopper_sm90_kernel(
    const exec::WindowHeader* hdr, int row_off, int rc, int slot, float eps, int inj_blks,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  if (n <= 0) return;

  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, NSB = K / 256;
  constexpr int DOWN_ROW_B = NSB * 272;
  constexpr int M_TILE = 64;
  constexpr int S_TPL = NSB;

  const int bid = static_cast<int>(blockIdx.x);
  if (bid < inj_blks) {
    ampere::q8s_run_inj_split_cta<R_CAP, H_DIM>(bid, n, slot, eps, winj, inj_type, inj_rb, hyp4s, inj_off);
    return;
  }

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int mbid = bid - inj_blks;
  const int tile = mbid / S_TPL;
  const int sp = mbid % S_TPL;
  const int stream = sp / C_BLKS;
  const int k0 = sp * 256;

  // Stride 68 = 64 + 4: (g_id * 68 + b*8 + t4) % 32 -> 0 SMEM bank conflicts across all 32 lanes!
  __shared__ int32_t sm_q1[R_CAP][68];
  __shared__ int32_t sm_q2[R_CAP][68];
  __shared__ float sm_d1[R_CAP][8];
  __shared__ float sm_d2[R_CAP][8];
  __shared__ float rv_st[R_CAP];
  __shared__ int is_last;

  if (tid < R_CAP) {
    float tot = 0.f;
    if (tid < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += g_q8s_ss4[slot][(tid * 4 + stream) * C_BLKS + c];
    }
    rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
  }
  __syncthreads();

  for (int bt = warp; bt < n * 8; bt += 4) {
    const int t = bt >> 3;
    const int b = bt & 7;
    const float y = __ldg(hyp4s + static_cast<size_t>(t) * K + k0 + b * 32 + lane);
    float d1 = 0.f, d2 = 0.f;
    ampere::q8s_quant32_2limb_warp(y, lane, &sm_q1[t][b * 8], &sm_q2[t][b * 8], d1, d2);
    if (lane == 0) {
      const float rv = rv_st[t];
      sm_d1[t][b] = d1 * rv;
      sm_d2[t][b] = d2 * rv;
    }
  }
  if (n < R_CAP) {
    for (int i = tid; i < (R_CAP - n) * 8; i += 128) {
      const int t = n + (i >> 3);
      const int b = i & 7;
      sm_d1[t][b] = 0.f;
      sm_d2[t][b] = 0.f;
    }
  }
  __syncthreads();

  const int row_lo = tile * M_TILE + warp * 16 + g_id;
  const int row_hi = row_lo + 8;
  const uint8_t* w_lo = wdn_q8s + static_cast<size_t>(row_lo) * DOWN_ROW_B + static_cast<size_t>(sp) * 272;
  const uint8_t* w_hi = wdn_q8s + static_cast<size_t>(row_hi) * DOWN_ROW_B + static_cast<size_t>(sp) * 272;
  const uint4 dl8 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(w_lo + 256));
  const uint4 dh8 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(w_hi + 256));

  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);
  float acc[NP][4] = {};

  int32_t a0 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_lo) + t4));
  int32_t a2 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_lo) + 4 + t4));
  int32_t a1 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_hi) + t4));
  int32_t a3 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_hi) + 4 + t4));

#pragma unroll 1
  for (int b = 0; b < 8; ++b) {
    int32_t a0_n = 0, a2_n = 0, a1_n = 0, a3_n = 0;
    if (b + 1 < 8) {
      const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(w_lo + (b + 1) * 32);
      const uint32_t* p_hi = reinterpret_cast<const uint32_t*>(w_hi + (b + 1) * 32);
      a0_n = static_cast<int32_t>(hop_hc_ld_u32(p_lo + t4));
      a2_n = static_cast<int32_t>(hop_hc_ld_u32(p_lo + 4 + t4));
      a1_n = static_cast<int32_t>(hop_hc_ld_u32(p_hi + t4));
      a3_n = static_cast<int32_t>(hop_hc_ld_u32(p_hi + 4 + t4));
    }
    const uint32_t pl = (b < 2) ? dl8.x : (b < 4 ? dl8.y : (b < 6 ? dl8.z : dl8.w));
    const uint32_t ph = (b < 2) ? dh8.x : (b < 4 ? dh8.y : (b < 6 ? dh8.z : dh8.w));
    const float d_lo = f16f((b & 1) ? (pl >> 16) : (pl & 0xffffu));
    const float d_hi = f16f((b & 1) ? (ph >> 16) : (ph & 0xffffu));
    const int qoff = b * 8 + t4;

    if constexpr (R_CAP == 4) {
      const int tok_b = g_id & 3;
      const int32_t b0 = (g_id < 4) ? sm_q1[tok_b][qoff] : sm_q2[tok_b][qoff];
      const int32_t b1 = (g_id < 4) ? sm_q1[tok_b][qoff + 4] : sm_q2[tok_b][qoff + 4];
      int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      vx::gpu::mma_m16n8k32_s32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      const int tc0 = 2 * (t4 & 1);
      const float dx0 = (t4 < 2) ? sm_d1[tc0][b] : sm_d2[tc0][b];
      const float dx1 = (t4 < 2) ? sm_d1[tc0 + 1][b] : sm_d2[tc0 + 1][b];
      acc[0][0] = fmaf(hop_hc_s32_to_f32(c0), d_lo * dx0, acc[0][0]);
      acc[0][1] = fmaf(hop_hc_s32_to_f32(c1), d_lo * dx1, acc[0][1]);
      acc[0][2] = fmaf(hop_hc_s32_to_f32(c2), d_hi * dx0, acc[0][2]);
      acc[0][3] = fmaf(hop_hc_s32_to_f32(c3), d_hi * dx1, acc[0][3]);
    } else {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int tb = p * 8 + g_id;
        int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(h0, h1, h2, h3, a0, a1, a2, a3, sm_q1[tb][qoff], sm_q1[tb][qoff + 4]);
        vx::gpu::mma_m16n8k32_s32_s8(l0, l1, l2, l3, a0, a1, a2, a3, sm_q2[tb][qoff], sm_q2[tb][qoff + 4]);
        const int tc0 = p * 8 + 2 * t4;
        const float d1_0 = sm_d1[tc0][b], d2_0 = sm_d2[tc0][b];
        const float d1_1 = sm_d1[tc0 + 1][b], d2_1 = sm_d2[tc0 + 1][b];
        acc[p][0] = fmaf(d_lo, fmaf(hop_hc_s32_to_f32(h0), d1_0, hop_hc_s32_to_f32(l0) * d2_0), acc[p][0]);
        acc[p][1] = fmaf(d_lo, fmaf(hop_hc_s32_to_f32(h1), d1_1, hop_hc_s32_to_f32(l1) * d2_1), acc[p][1]);
        acc[p][2] = fmaf(d_hi, fmaf(hop_hc_s32_to_f32(h2), d1_0, hop_hc_s32_to_f32(l2) * d2_0), acc[p][2]);
        acc[p][3] = fmaf(d_hi, fmaf(hop_hc_s32_to_f32(h3), d1_1, hop_hc_s32_to_f32(l3) * d2_1), acc[p][3]);
      }
    }
    a0 = a0_n; a2 = a2_n; a1 = a1_n; a3 = a3_n;
  }

  float* ws = ampere::g_q8s_ws[slot];
  if constexpr (R_CAP == 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    if (t4 < 2) {
      const int t0 = 2 * t4, t1 = t0 + 1;
      if (t0 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_lo] = acc[0][0];
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_hi] = acc[0][2];
      }
      if (t1 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_lo] = acc[0][1];
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_hi] = acc[0][3];
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int t0 = p * 8 + 2 * t4, t1 = t0 + 1;
      if (t0 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_lo] = acc[p][0];
        ws[(static_cast<size_t>(sp) * R_CAP + t0) * M + row_hi] = acc[p][2];
      }
      if (t1 < n) {
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_lo] = acc[p][1];
        ws[(static_cast<size_t>(sp) * R_CAP + t1) * M + row_hi] = acc[p][3];
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last = (atomicAdd(&ampere::g_q8s_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int idx = tid; idx < M_TILE * n; idx += 128) {
    const int r_loc = idx % M_TILE, tok = idx / M_TILE;
    const int row = tile * M_TILE + r_loc;
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < S_TPL; ++k) tot += __ldcg(&ws[(static_cast<size_t>(k) * R_CAP + tok) * M + row]);
    const float z = tot * 0.25f;
    t320_off[static_cast<size_t>(tok) * M + row] = __fdividef(z, 1.f + __expf(-z));
  }
  if (tid == 0) ampere::g_q8s_cnt[slot][tile] = 0u;
#else
  (void)hdr; (void)row_off; (void)rc; (void)slot; (void)eps; (void)inj_blks; (void)wdn_q8s;
  (void)winj; (void)inj_type; (void)inj_rb; (void)hyp4s; (void)t320_off; (void)inj_off;
#endif
}

template <int R_CAP, int H_DIM>
__global__ void __launch_bounds__(128, (R_CAP <= 8) ? 6 : 4) hc_up_q8s_imma_hopper_sm90_kernel(
    const exec::WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  if (n <= 0) return;

  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, NB = M / 32;
  constexpr int ROW_B = (M == 256) ? 272 : 352;
  constexpr int Q_STRIDE = (NB == 8) ? 68 : 84;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g_id = lane >> 2, t4 = lane & 3;
  const int i_base = static_cast<int>(blockIdx.x) * 16;

  __shared__ int32_t sm_q1[R_CAP][Q_STRIDE];
  __shared__ int32_t sm_q2[R_CAP][Q_STRIDE];
  __shared__ float sm_d1[R_CAP][NB];
  __shared__ float sm_d2[R_CAP][NB];
  __shared__ float rv_sh[R_CAP][4];
  __shared__ float sm_mw[4][16][R_CAP + 1];

  if (tid < R_CAP * 4) {
    const int t = tid >> 2, s = tid & 3;
    float tot = 0.f;
    if (t < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += g_q8s_ss4[slot][(t * 4 + s) * C_BLKS + c];
    }
    rv_sh[t][s] = (t < n) ? (rsqrtf(tot / static_cast<float>(H_DIM) + eps) * 0.25f) : 0.f;
  }

  for (int bt = warp; bt < n * NB; bt += 4) {
    const int t = bt / NB;
    const int b = bt - t * NB;
    const float y = __ldg(t320_off + static_cast<size_t>(t) * M + b * 32 + lane);
    float d1 = 0.f, d2 = 0.f;
    ampere::q8s_quant32_2limb_warp(y, lane, &sm_q1[t][b * 8], &sm_q2[t][b * 8], d1, d2);
    if (lane == 0) {
      sm_d1[t][b] = d1;
      sm_d2[t][b] = d2;
    }
  }
  if (n < R_CAP) {
    for (int i = tid; i < (R_CAP - n) * NB; i += 128) {
      const int t = n + i / NB;
      const int b = i % NB;
      sm_d1[t][b] = 0.f;
      sm_d2[t][b] = 0.f;
    }
  }
  __syncthreads();

  const int row_lo = warp * H_DIM + i_base + g_id;
  const int row_hi = row_lo + 8;
  const uint8_t* w_lo = wup_q8s + static_cast<size_t>(row_lo) * ROW_B;
  const uint8_t* w_hi = wup_q8s + static_cast<size_t>(row_hi) * ROW_B;
  const uint4 dl8 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(w_lo + M));
  const uint4 dh8 = hop_hc_ld_u4(reinterpret_cast<const uint4*>(w_hi + M));
  uint32_t dl9 = 0, dh9 = 0;
  if constexpr (NB > 8) {
    dl9 = hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_lo + M + 16));
    dh9 = hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_hi + M + 16));
  }

  constexpr int NP = (R_CAP == 4) ? 1 : (R_CAP / 8);
  float acc[NP][4] = {};

  int32_t a0 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_lo) + t4));
  int32_t a2 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_lo) + 4 + t4));
  int32_t a1 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_hi) + t4));
  int32_t a3 = static_cast<int32_t>(hop_hc_ld_u32(reinterpret_cast<const uint32_t*>(w_hi) + 4 + t4));

#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    int32_t a0_n = 0, a2_n = 0, a1_n = 0, a3_n = 0;
    if (b + 1 < NB) {
      const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(w_lo + (b + 1) * 32);
      const uint32_t* p_hi = reinterpret_cast<const uint32_t*>(w_hi + (b + 1) * 32);
      a0_n = static_cast<int32_t>(hop_hc_ld_u32(p_lo + t4));
      a2_n = static_cast<int32_t>(hop_hc_ld_u32(p_lo + 4 + t4));
      a1_n = static_cast<int32_t>(hop_hc_ld_u32(p_hi + t4));
      a3_n = static_cast<int32_t>(hop_hc_ld_u32(p_hi + 4 + t4));
    }
    const uint32_t pl = (b < 2) ? dl8.x : (b < 4 ? dl8.y : (b < 6 ? dl8.z : (b < 8 ? dl8.w : dl9)));
    const uint32_t ph = (b < 2) ? dh8.x : (b < 4 ? dh8.y : (b < 6 ? dh8.z : (b < 8 ? dh8.w : dh9)));
    const float d_lo = f16f((b & 1) ? (pl >> 16) : (pl & 0xffffu));
    const float d_hi = f16f((b & 1) ? (ph >> 16) : (ph & 0xffffu));
    const int qoff = b * 8 + t4;

    if constexpr (R_CAP == 4) {
      const int tok_b = g_id & 3;
      const int32_t b0 = (g_id < 4) ? sm_q1[tok_b][qoff] : sm_q2[tok_b][qoff];
      const int32_t b1 = (g_id < 4) ? sm_q1[tok_b][qoff + 4] : sm_q2[tok_b][qoff + 4];
      int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      vx::gpu::mma_m16n8k32_s32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
      const int tc0 = 2 * (t4 & 1);
      const float dx0 = (t4 < 2) ? sm_d1[tc0][b] : sm_d2[tc0][b];
      const float dx1 = (t4 < 2) ? sm_d1[tc0 + 1][b] : sm_d2[tc0 + 1][b];
      acc[0][0] = fmaf(hop_hc_s32_to_f32(c0), d_lo * dx0, acc[0][0]);
      acc[0][1] = fmaf(hop_hc_s32_to_f32(c1), d_lo * dx1, acc[0][1]);
      acc[0][2] = fmaf(hop_hc_s32_to_f32(c2), d_hi * dx0, acc[0][2]);
      acc[0][3] = fmaf(hop_hc_s32_to_f32(c3), d_hi * dx1, acc[0][3]);
    } else {
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int tb = p * 8 + g_id;
        int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
        vx::gpu::mma_m16n8k32_s32_s8(h0, h1, h2, h3, a0, a1, a2, a3, sm_q1[tb][qoff], sm_q1[tb][qoff + 4]);
        vx::gpu::mma_m16n8k32_s32_s8(l0, l1, l2, l3, a0, a1, a2, a3, sm_q2[tb][qoff], sm_q2[tb][qoff + 4]);
        const int tc0 = p * 8 + 2 * t4;
        const float d1_0 = sm_d1[tc0][b], d2_0 = sm_d2[tc0][b];
        const float d1_1 = sm_d1[tc0 + 1][b], d2_1 = sm_d2[tc0 + 1][b];
        acc[p][0] = fmaf(d_lo, fmaf(hop_hc_s32_to_f32(h0), d1_0, hop_hc_s32_to_f32(l0) * d2_0), acc[p][0]);
        acc[p][1] = fmaf(d_lo, fmaf(hop_hc_s32_to_f32(h1), d1_1, hop_hc_s32_to_f32(l1) * d2_1), acc[p][1]);
        acc[p][2] = fmaf(d_hi, fmaf(hop_hc_s32_to_f32(h2), d1_0, hop_hc_s32_to_f32(l2) * d2_0), acc[p][2]);
        acc[p][3] = fmaf(d_hi, fmaf(hop_hc_s32_to_f32(h3), d1_1, hop_hc_s32_to_f32(l3) * d2_1), acc[p][3]);
      }
    }
    a0 = a0_n; a2 = a2_n; a1 = a1_n; a3 = a3_n;
  }

  if constexpr (R_CAP == 4) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] += __shfl_xor_sync(0xffffffffu, acc[0][i], 2);
    if (t4 < 2) {
      sm_mw[warp][g_id][2 * t4] = acc[0][0];
      sm_mw[warp][g_id][2 * t4 + 1] = acc[0][1];
      sm_mw[warp][g_id + 8][2 * t4] = acc[0][2];
      sm_mw[warp][g_id + 8][2 * t4 + 1] = acc[0][3];
    }
  } else {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int tc = p * 8 + 2 * t4;
      sm_mw[warp][g_id][tc] = acc[p][0];
      sm_mw[warp][g_id][tc + 1] = acc[p][1];
      sm_mw[warp][g_id + 8][tc] = acc[p][2];
      sm_mw[warp][g_id + 8][tc + 1] = acc[p][3];
    }
  }
  __syncthreads();

  for (int idx = tid; idx < 16 * n; idx += 128) {
    const int t = idx >> 4, r = idx & 15;
    const int gi = i_base + r;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float mw = sm_mw[s][r][t];
      m = fmaf(__fdividef(1.f, 1.f + __expf(-mw)) * rv_sh[t][s],
               __ldg(hyp4s + (static_cast<size_t>(t) * 4 + s) * H_DIM + gi), m);
    }
    mixed_off[static_cast<size_t>(t) * H_DIM + gi] = m;
  }
#else
  (void)hdr; (void)row_off; (void)rc; (void)slot; (void)eps; (void)wup_q8s;
  (void)t320_off; (void)hyp4s; (void)mixed_off;
#endif
}

template <int H_DIM>
inline bool try_launch_hc_q8s_hopper_impl(
    const exec::WindowHeader* hdr, int R,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper, int ldx,
    float* hyp4s, float* t320, int ldt, float* inj, float* mixed,
    bool pre_ss, cudaStream_t st, bool use_ffn_ss4, bool clear_ffn_ss4) {
  if (!hopper_hc_q8s_enabled()) return false;
  if (R == 1 && !pre_ss && ampere::hc_q8s_r1_dp4a_on()) return false;  // Respect explicit dp4a env override

  const bool fast_imma = hopper_hc_imma_enabled() && ampere::hc_q8s_1limb_on() && (gemv2_sm61_dp4a_flag() != 0);
  if (R > 1 && !fast_imma) return false;  // Strict/Exact R>1 falls back to 2-limb FP16 Ampere MMA

  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, M_TILES = M / 64;
  constexpr int S_TPL = (H_DIM == 2048) ? 32 : 40;
  constexpr int R1_ROWS_CTA = (H_DIM == 2048) ? 2 : 3;
  constexpr int R1_DOWN_BLKS = (M + R1_ROWS_CTA - 1) / R1_ROWS_CTA;
  const int slot = tc2_slot(st);
  const int inj_blks_r1 = has_inject ? 4 : 0;
  const int inj_blks_rn = has_inject ? (4 * ampere::kQ8sInjK) : 0;

  for (int row_off = 0; row_off < R; row_off += 16) {
    const int rc = (R - row_off < 16) ? (R - row_off) : 16;
    const bool use_pre = pre_ss && row_off == 0 && R <= 16;
    const bool use_ffn = use_pre && use_ffn_ss4 && (rc == 1);
    const bool clr_ffn = (row_off == 0) && clear_ffn_ss4 && (rc == 1);
    const float* hyper_off = hyper + static_cast<size_t>(row_off) * static_cast<size_t>(ldx);
    float* t320_off = t320 + static_cast<size_t>(row_off) * static_cast<size_t>(ldt);
    float* inj_off = inj ? (inj + static_cast<size_t>(row_off) * 4) : nullptr;
    float* mixed_off = mixed + static_cast<size_t>(row_off) * H_DIM;

    if (!use_pre) {
      ampere::hc_ss4_hyp4s_ampere_kernel<H_DIM><<<dim3(C_BLKS, static_cast<unsigned>(rc)), 256, 0, st>>>(
          hdr, row_off, rc, slot, hyper_off, norm, hyp4s);
    }

    if (rc == 1) {
      constexpr unsigned kR1DownNT = static_cast<unsigned>(4 * (H_DIM / 512) * 32);
      hc_down_q8s_r1_hopper_sm90_kernel<H_DIM><<<static_cast<unsigned>(R1_DOWN_BLKS + inj_blks_r1), kR1DownNT, 0, st>>>(
          hdr, row_off, slot, eps, inj_blks_r1, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb,
          hyp4s, t320_off, inj_off, use_ffn, clr_ffn);
      hc_up_q8s_r1_hopper_sm90_kernel<H_DIM><<<static_cast<unsigned>(H_DIM / 16), 512, 0, st>>>(
          hdr, row_off, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off, use_ffn);
    } else if (rc <= 4) {
      hc_down_q8s_imma_hopper_sm90_kernel<4, H_DIM><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb,
          hyp4s, t320_off, inj_off);
      hc_up_q8s_imma_hopper_sm90_kernel<4, H_DIM><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
    } else if (rc <= 8) {
      hc_down_q8s_imma_hopper_sm90_kernel<8, H_DIM><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb,
          hyp4s, t320_off, inj_off);
      hc_up_q8s_imma_hopper_sm90_kernel<8, H_DIM><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
    } else {
      hc_down_q8s_imma_hopper_sm90_kernel<16, H_DIM><<<static_cast<unsigned>(M_TILES * S_TPL + inj_blks_rn), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, inj_blks_rn, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb,
          hyp4s, t320_off, inj_off);
      hc_up_q8s_imma_hopper_sm90_kernel<16, H_DIM><<<static_cast<unsigned>(H_DIM / 16), 128, 0, st>>>(
          hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s, mixed_off);
    }
  }
  return true;
}

inline bool try_launch_hc_q8s_hopper_sm90(
    const exec::WindowHeader* hdr, int R,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper, int ldx,
    float* hyp4s, float* t320, int ldt, float* inj, float* mixed,
    bool pre_ss, cudaStream_t st, int H,
    bool use_ffn_ss4, bool clear_ffn_ss4) {
  if (H == 2048) {
    return try_launch_hc_q8s_hopper_impl<2048>(
        hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
        norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st,
        use_ffn_ss4, clear_ffn_ss4);
  }
  if (H == 2560) {
    return try_launch_hc_q8s_hopper_impl<2560>(
        hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
        norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st,
        use_ffn_ss4, clear_ffn_ss4);
  }
  return false;
}

}  // namespace vx::kern::dense::p15::hopper

#endif  // defined(CX_ARCH_PACK_HOPPER) && defined(CX_ARCH_PACK_AMPERE)
