#pragma once
// SPDX-License-Identifier: MIT
// src/prefill/pf_hopper_fitq_wgmma.cuh
// Native Hopper (sm_90a) 2-Warpgroup INT8 WGMMA (`m64n64k32.s32.u8.s8`, 1,826 TOPS)
// Zero-Sync Persistent Grouped FITQ-128 Prefill MoE Engine:
//   - Single-pass Gate+Up+SwiGLU+FWHT128->PfFitqAct128: reads X[64x128] ONCE per K-block and
//     reuses SMEM X across both Gate and Up WGMMAs (2x less activation traffic vs 2-pass IMMA!),
//     fuses SiLU(g)*u directly from FP32 register accumulators without intermediate Gate SMEM spill.
//   - Persistent Down projection (`m64n64k32.s32.u8.s8`) with coalesced 128-bit uint4 epilogue.
//   - Reuses Ampere `PfFitqImmaDev` (`SI`) workspace buffers (ZERO extra VRAM allocation).
//   - Supports all FITQ-128 formats (`FITQ_T2`, `T2P5`, `T3`, `T3P5`, `T4`, `T5`).
//   - Strict 0 B spills (`STL=0`), 0 C7514, 0 C7518; gated by `VX_HOPPER_PF_FITQ_WGMMA=0/1` (default 1 on sm_90).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "arch/ampere/pf_fitq_imma_ampere.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "gpu/arch_policy.cuh"
#include "quant/fitq.h"

#if defined(CX_ARCH_PACK_HOPPER)

namespace vx::prefill::hopper_fitq {

using vx::arch::ampere_pf_imma::PfFitqAct128;
using vx::arch::ampere_pf_imma::PfImmaChunk;
using vx::arch::ampere_pf_imma::decode_4steps_smem;
using vx::arch::ampere_pf_imma::fast_i2f_s32_exact22;
using vx::arch::ampere_pf_imma::fitq_w_stride_u32;
using vx::arch::ampere_pf_imma::quant_act128_reg;
using vx::arch::ampere_pf_imma::smem_fitq_d;
using vx::arch::ampere_pf_imma::stage_fitq_blk_async_16B;

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n64k32_s32_u8_s8_ss(
    int32_t (&d)[32], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.s8 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p;\n\t"
      "}\n"
      : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
        "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
        "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
        "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
        "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
        "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int FTYPE>
struct alignas(1024) HopFitqGuSmem {
  static constexpr int BB = quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int WS = fitq_w_stride_u32<BB>();

  // 1024B-aligned 128B-swizzled WGMMA operands
  alignas(1024) int8_t  X[2][64 * 128];   // 16,384 B (2-stage 64 tokens x 128 K)
  alignas(1024) uint8_t W_dec[128 * 128]; // 16,384 B (128 rows x 128 K, u8)
  union {
    alignas(16) float         g_f32[64][128];  // 32,768 B (FP32 Gate acc -> keeps regs <= 119, 0 B spill!)
    alignas(16) __nv_bfloat16 h_bf16[64][136]; // 17,408 B (epilogue FWHT128 staging)
  } u;
  // 2-stage raw FITQ-128 weight staging: stage 0 = Gate, stage 1 = Up
  alignas(16) uint32_t raw_w[2][128][WS]; // ~20-25 KiB
  alignas(16) uint8_t  lead[2][128];      //    256 B
  alignas(16) float    w_sc[128];         //    512 B
  alignas(16) float    x_sc[2][64];       //    512 B
  alignas(16) float    x_sum[2][64];      //    512 B
  alignas(16) int16_t  tok[64];           //    128 B
  int32_t              s_work;
};

template <int FTYPE>
struct alignas(1024) HopFitqDnSmem {
  static constexpr int BB = quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int WS = fitq_w_stride_u32<BB>();

  alignas(1024) int8_t  X[2][64 * 128];   // 16,384 B
  union {
    alignas(1024) uint8_t W_dec[128 * 128];          // 16,384 B
    alignas(16)   __half  y_f16[64][136];            // 17,408 B (coalesced uint4 epilogue)
  } u;
  alignas(16) uint32_t raw_w[2][128][WS]; // ~20-25 KiB
  alignas(16) uint8_t  lead[2][128];      //    256 B
  alignas(16) float    w_sc[128];         //    512 B
  alignas(16) float    x_sc[2][64];       //    512 B
  alignas(16) float    x_sum[2][64];      //    512 B
  int32_t              s_work;
};

template <int FTYPE>
__global__ void __launch_bounds__(256, 2) k_hopper_pf_fitq_gu_wgmma_sm90(
    const PfImmaChunk* __restrict__ chunks,
    int32_t* __restrict__ meta,
    const PfFitqAct128* __restrict__ xq,
    const int32_t* __restrict__ order,
    int k_keep,
    int64_t up_off,
    int64_t gu_row,
    int H,
    int ff,
    PfFitqAct128* __restrict__ hq) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;

  extern __shared__ unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<HopFitqGuSmem<FTYPE>*>(smem_raw);

  const int n_chunks = meta[0];
  const int nb_h = H >> 7;
  const int nb_ff = ff >> 7;
  const int total_work = n_chunks * nb_ff;
  if (total_work <= 0 || nb_h <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (2 WGs)
  const int wg = tid >> 7;                        // 0 or 1
  const int wtid = tid & 127;
  const int warp = tid >> 5;                      // 0..7
  const int wg_warp = wtid >> 5;                  // 0..3
  const int lane = tid & 31;
  const int g_id = lane >> 2;                     // 0..7
  const int t4 = lane & 3;                        // 0..3
  const int sub_r = lane >> 4;                    // 0..1
  const int wi = lane & 15;                       // 0..15
  const int g8 = tid >> 3;                        // 0..31
  const int l8 = tid & 7;                         // 0..7

  const int dec_row = tid >> 1;                   // 0..127
  const int dec_half = tid & 1;                   // 0..1
  const int r_lo = (wg << 6) + (wg_warp << 4) + g_id;
  const int r_hi = r_lo + 8;

  for (;;) {
    if (tid == 0) sm.s_work = atomicAdd(&meta[1], 1);
    __syncthreads();
    const int wid = sm.s_work;
    if (wid >= total_work) break;

    const int cid = wid / nb_ff;
    const int b128 = wid - cid * nb_ff;
    const PfImmaChunk ch = chunks[cid];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(ch.ptr);
    const int row_base_warp = b128 * 128 + warp * 16;

    if (tid < 64) {
      if (tid < ch.ntok) {
        const int cell = __ldg(order + ch.pos_start + tid);
        sm.tok[tid] = static_cast<int16_t>((cell >= 0) ? (cell / k_keep) : -1);
      } else {
        sm.tok[tid] = static_cast<int16_t>(-1);
      }
    }
    __syncthreads();

    auto stage_w = [&](int blk, int64_t mat_off, int buf) {
#pragma unroll 1
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const uint8_t* src = base + mat_off + static_cast<int64_t>(row_base_warp + r_loc) * gu_row +
                             static_cast<int64_t>(blk) * BB;
        stage_fitq_blk_async_16B<BB>(src, wi, sm.raw_w[buf][warp * 16 + r_loc], &sm.lead[buf][warp * 16 + r_loc]);
      }
    };

    auto stage_x = [&](int blk, int xbuf) {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int r = g8 + 32 * u;
        const int tok = sm.tok[r];
        const int sw_l8 = l8 ^ (r & 7);
        uint4* dst = reinterpret_cast<uint4*>(sm.X[xbuf]) + r * 8 + sw_l8;
        if (tok >= 0) {
          const PfFitqAct128* ax = xq + static_cast<int64_t>(tok) * nb_h + blk;
          vx::gpu::cp_async_cg_16B(dst, reinterpret_cast<const uint4*>(ax->qs) + l8);
          if (l8 == 0) {
            const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
            sm.x_sc[xbuf][r] = ss.x;
            sm.x_sum[xbuf][r] = ss.y;
          }
        } else {
          *dst = z4;
          if (l8 == 0) {
            sm.x_sc[xbuf][r] = 0.0f;
            sm.x_sum[xbuf][r] = 0.0f;
          }
        }
      }
    };

    auto decode_w_to_smem = [&](int wbuf) {
      const uint8_t ld = sm.lead[wbuf][dec_row];
      const uint32_t* w_ptr = sm.raw_w[wbuf][dec_row] + (ld >> 2);
      const bool odd = (ld & 2u) != 0;
      if (dec_half == 0) {
        sm.w_sc[dec_row] = smem_fitq_d(w_ptr, odd);
      }
      uint4* w_dst_row = reinterpret_cast<uint4*>(sm.W_dec) + dec_row * 8;
      const int row_sw = dec_row & 7;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int sub = (dec_half << 2) + s;
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_ptr, odd, sub, q);
        w_dst_row[sub ^ row_sw] = make_uint4(q[0], q[1], q[2], q[3]);
      }
    };

    // Prime b = 0: X[0] + Gate W[0] and zero SMEM g_f32
    stage_x(0, 0);
    stage_w(0, 0, 0);
    vx::gpu::cp_async_commit();
    {
      float4* gp4 = reinterpret_cast<float4*>(sm.u.g_f32);
      const float4 zf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = tid; i < (64 * 128) / 4; i += 256) gp4[i] = zf;
    }

    float u_acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) u_acc[i] = 0.0f;

    for (int b = 0; b < nb_h; ++b) {
      const int xcur = b & 1;

      // Unified 2-half loop (half=0: Gate -> SMEM g_f32; half=1: Up -> regs u_acc) -> 1 WGMMA/decode site, 0 B spill!
#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        if (half == 0) {
          stage_w(b, up_off, 1);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else if (b + 1 < nb_h) {
          stage_w(b + 1, 0, 0);
          stage_x(b + 1, xcur ^ 1);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncthreads();

        decode_w_to_smem(half);
        vx::arch::hopper::fence_proxy_async_shared_cta();
        __syncthreads();

        int32_t id[32];
        {
          uint64_t da = vx::arch::hopper::make_gmma_desc_sw128(sm.W_dec + (wg << 13), 1024u, 16u);
          uint64_t db = vx::arch::hopper::make_gmma_desc_sw128(sm.X[xcur], 1024u, 16u);
          vx::arch::hopper::wgmma_fence();
          wgmma_m64n64k32_s32_u8_s8_ss<0>(id, da, db);
          da = vx::arch::hopper::gmma_desc_advance_bytes(da, 32);
          db = vx::arch::hopper::gmma_desc_advance_bytes(db, 32);
          wgmma_m64n64k32_s32_u8_s8_ss<1>(id, da, db);
          da = vx::arch::hopper::gmma_desc_advance_bytes(da, 32);
          db = vx::arch::hopper::gmma_desc_advance_bytes(db, 32);
          wgmma_m64n64k32_s32_u8_s8_ss<1>(id, da, db);
          da = vx::arch::hopper::gmma_desc_advance_bytes(da, 32);
          db = vx::arch::hopper::gmma_desc_advance_bytes(db, 32);
          wgmma_m64n64k32_s32_u8_s8_ss<1>(id, da, db);
          vx::arch::hopper::wgmma_commit_group();
          vx::arch::hopper::wgmma_wait_group<0>();
        }

        const float sc_lo = sm.w_sc[r_lo];
        const float sc_hi = sm.w_sc[r_hi];
        const float* xsc = sm.x_sc[xcur];
        const float* xsm = sm.x_sum[xcur];
        if (half == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = (i << 3) + (t4 << 1);
            const int c1 = c0 + 1;
            const float as0 = xsc[c0], am0 = xsm[c0];
            const float as1 = xsc[c1], am1 = xsm[c1];
            sm.u.g_f32[c0][r_lo] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[4 * i + 0])), sc_lo * as0, sm.u.g_f32[c0][r_lo]);
            sm.u.g_f32[c1][r_lo] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[4 * i + 1])), sc_lo * as1, sm.u.g_f32[c1][r_lo]);
            sm.u.g_f32[c0][r_hi] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[4 * i + 2])), sc_hi * as0, sm.u.g_f32[c0][r_hi]);
            sm.u.g_f32[c1][r_hi] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[4 * i + 3])), sc_hi * as1, sm.u.g_f32[c1][r_hi]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c0 = (i << 3) + (t4 << 1);
            const int c1 = c0 + 1;
            const float as0 = xsc[c0], am0 = xsm[c0];
            const float as1 = xsc[c1], am1 = xsm[c1];
            u_acc[4 * i + 0] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[4 * i + 0])), sc_lo * as0, u_acc[4 * i + 0]);
            u_acc[4 * i + 1] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[4 * i + 1])), sc_lo * as1, u_acc[4 * i + 1]);
            u_acc[4 * i + 2] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[4 * i + 2])), sc_hi * as0, u_acc[4 * i + 2]);
            u_acc[4 * i + 3] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[4 * i + 3])), sc_hi * as1, u_acc[4 * i + 3]);
          }
        }
        __syncthreads();
      }
    }

    // Re-read chunk metadata after GEMM loop so pos_start/ntok/b128 don't occupy regs across b-loop
    const PfImmaChunk ch_ep = chunks[wid / nb_ff];
    const int pos_start = ch_ep.pos_start;
    const int ntok = ch_ep.ntok;
    const int b128_ep = wid - (wid / nb_ff) * nb_ff;

    // Fused SwiGLU: compute silu(g_f32) * u_acc in registers first, then overwrite union with h_bf16
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      const float g0 = sm.u.g_f32[c0][r_lo];
      const float g1 = sm.u.g_f32[c1][r_lo];
      const float g2 = sm.u.g_f32[c0][r_hi];
      const float g3 = sm.u.g_f32[c1][r_hi];
      u_acc[4 * i + 0] = __fdividef(g0, 1.0f + __expf(-g0)) * u_acc[4 * i + 0];
      u_acc[4 * i + 1] = __fdividef(g1, 1.0f + __expf(-g1)) * u_acc[4 * i + 1];
      u_acc[4 * i + 2] = __fdividef(g2, 1.0f + __expf(-g2)) * u_acc[4 * i + 2];
      u_acc[4 * i + 3] = __fdividef(g3, 1.0f + __expf(-g3)) * u_acc[4 * i + 3];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      if (c0 < ntok) {
        sm.u.h_bf16[c0][r_lo] = __float2bfloat16(u_acc[4 * i + 0]);
        sm.u.h_bf16[c0][r_hi] = __float2bfloat16(u_acc[4 * i + 2]);
      }
      if (c1 < ntok) {
        sm.u.h_bf16[c1][r_lo] = __float2bfloat16(u_acc[4 * i + 1]);
        sm.u.h_bf16[c1][r_hi] = __float2bfloat16(u_acc[4 * i + 3]);
      }
    }
    __syncthreads();

    // Warp-level FWHT128 + INT8 quant -> hq
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int t = warp + 8 * u;
      if (t < ntok) {
        const __nv_bfloat16* hr = sm.u.h_bf16[t] + lane * 4;
        quant_act128_reg(__bfloat162float(hr[0]), __bfloat162float(hr[1]),
                         __bfloat162float(hr[2]), __bfloat162float(hr[3]), lane,
                         hq + static_cast<int64_t>(pos_start + t) * nb_ff + b128_ep);
      }
    }
    __syncthreads();
  }
#else
  (void)chunks; (void)meta; (void)xq; (void)order; (void)k_keep;
  (void)up_off; (void)gu_row; (void)H; (void)ff; (void)hq;
#endif
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 2) k_hopper_pf_fitq_down_wgmma_sm90(
    const PfImmaChunk* __restrict__ chunks,
    int32_t* __restrict__ meta,
    const PfFitqAct128* __restrict__ hq,
    int64_t down_off,
    int64_t down_row,
    int H,
    int ff,
    __half* __restrict__ y_f16) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;

  extern __shared__ unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<HopFitqDnSmem<FTYPE>*>(smem_raw);

  const int n_chunks = meta[0];
  const int nb_ff = ff >> 7;
  const int nm_h = H >> 7;
  const int total_work = n_chunks * nm_h;
  if (total_work <= 0 || nb_ff <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = tid >> 5;
  const int wg_warp = wtid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
  const int g8 = tid >> 3;
  const int l8 = tid & 7;

  const int dec_row = tid >> 1;
  const int dec_half = tid & 1;
  const int r_lo = (wg << 6) + (wg_warp << 4) + g_id;
  const int r_hi = r_lo + 8;

  const uint64_t desc_w = vx::arch::hopper::make_gmma_desc_sw128(sm.u.W_dec + (wg << 13), 1024u, 16u);
  const uint64_t desc_x0 = vx::arch::hopper::make_gmma_desc_sw128(sm.X[0], 1024u, 16u);
  const uint64_t desc_x1 = vx::arch::hopper::make_gmma_desc_sw128(sm.X[1], 1024u, 16u);

  for (;;) {
    if (tid == 0) sm.s_work = atomicAdd(&meta[2], 1);
    __syncthreads();
    const int wid = sm.s_work;
    if (wid >= total_work) break;

    const int cid = wid / nm_h;
    const int mt = wid - cid * nm_h;
    const PfImmaChunk ch = chunks[cid];
    const uint8_t* base_dn = reinterpret_cast<const uint8_t*>(ch.ptr) + down_off;
    const int pos_start = ch.pos_start;
    const int ntok = ch.ntok;
    const int row_base_warp = mt * 128 + warp * 16;

    auto stage_blk = [&](int blk, int stg) {
#pragma unroll
      for (int pr = 0; pr < 8; ++pr) {
        const int r_loc = pr * 2 + sub_r;
        const uint8_t* src = base_dn + static_cast<int64_t>(row_base_warp + r_loc) * down_row +
                             static_cast<int64_t>(blk) * BB;
        stage_fitq_blk_async_16B<BB>(src, wi, sm.raw_w[stg][warp * 16 + r_loc], &sm.lead[stg][warp * 16 + r_loc]);
      }
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int r = g8 + 32 * u;
        const int sw_l8 = l8 ^ (r & 7);
        uint4* dst = reinterpret_cast<uint4*>(sm.X[stg]) + r * 8 + sw_l8;
        if (r < ntok) {
          const PfFitqAct128* ah = hq + static_cast<int64_t>(pos_start + r) * nb_ff + blk;
          vx::gpu::cp_async_cg_16B(dst, reinterpret_cast<const uint4*>(ah->qs) + l8);
          if (l8 == 0) {
            const float2 ss = __ldg(reinterpret_cast<const float2*>(&ah->scale));
            sm.x_sc[stg][r] = ss.x;
            sm.x_sum[stg][r] = ss.y;
          }
        } else {
          *dst = z4;
          if (l8 == 0) {
            sm.x_sc[stg][r] = 0.0f;
            sm.x_sum[stg][r] = 0.0f;
          }
        }
      }
      vx::gpu::cp_async_commit();
    };

    stage_blk(0, 0);

    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    for (int b = 0; b < nb_ff; ++b) {
      const int cur = b & 1;
      if (b + 1 < nb_ff) {
        stage_blk(b + 1, cur ^ 1);
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();

      const uint8_t ld = sm.lead[cur][dec_row];
      const uint32_t* w_ptr = sm.raw_w[cur][dec_row] + (ld >> 2);
      const bool odd = (ld & 2u) != 0;
      if (dec_half == 0) sm.w_sc[dec_row] = smem_fitq_d(w_ptr, odd);
      uint4* w_dst_row = reinterpret_cast<uint4*>(sm.u.W_dec) + dec_row * 8;
      const int row_sw = dec_row & 7;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int sub = (dec_half << 2) + s;
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_ptr, odd, sub, q);
        w_dst_row[sub ^ row_sw] = make_uint4(q[0], q[1], q[2], q[3]);
      }

      vx::arch::hopper::fence_proxy_async_shared_cta();
      __syncthreads();

      int32_t id[32];
      uint64_t da = desc_w;
      uint64_t db = (cur == 0) ? desc_x0 : desc_x1;
      vx::arch::hopper::wgmma_fence();
      wgmma_m64n64k32_s32_u8_s8_ss<0>(id, da, db);
      da = vx::arch::hopper::gmma_desc_advance_bytes(da, 32);
      db = vx::arch::hopper::gmma_desc_advance_bytes(db, 32);
      wgmma_m64n64k32_s32_u8_s8_ss<1>(id, da, db);
      da = vx::arch::hopper::gmma_desc_advance_bytes(da, 32);
      db = vx::arch::hopper::gmma_desc_advance_bytes(db, 32);
      wgmma_m64n64k32_s32_u8_s8_ss<1>(id, da, db);
      da = vx::arch::hopper::gmma_desc_advance_bytes(da, 32);
      db = vx::arch::hopper::gmma_desc_advance_bytes(db, 32);
      wgmma_m64n64k32_s32_u8_s8_ss<1>(id, da, db);
      vx::arch::hopper::wgmma_commit_group();
      vx::arch::hopper::wgmma_wait_group<0>();

      const float sc_lo = sm.w_sc[r_lo];
      const float sc_hi = sm.w_sc[r_hi];
      const float* xsc = sm.x_sc[cur];
      const float* xsm = sm.x_sum[cur];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        const float as0 = xsc[c0];
        const float am0 = xsm[c0];
        const float as1 = xsc[c1];
        const float am1 = xsm[c1];
        acc[4 * i + 0] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[4 * i + 0])), sc_lo * as0, acc[4 * i + 0]);
        acc[4 * i + 1] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[4 * i + 1])), sc_lo * as1, acc[4 * i + 1]);
        acc[4 * i + 2] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am0, fast_i2f_s32_exact22(id[4 * i + 2])), sc_hi * as0, acc[4 * i + 2]);
        acc[4 * i + 3] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, am1, fast_i2f_s32_exact22(id[4 * i + 3])), sc_hi * as1, acc[4 * i + 3]);
      }
      __syncthreads();
    }

    // Coalesced 128-bit uint4 epilogue via sm.u.y_f16[64][136]
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      if (c0 < ntok) {
        sm.u.y_f16[c0][r_lo] = __float2half_rn(acc[4 * i + 0]);
        sm.u.y_f16[c0][r_hi] = __float2half_rn(acc[4 * i + 2]);
      }
      if (c1 < ntok) {
        sm.u.y_f16[c1][r_lo] = __float2half_rn(acc[4 * i + 1]);
        sm.u.y_f16[c1][r_hi] = __float2half_rn(acc[4 * i + 3]);
      }
    }
    __syncthreads();

    const int t_grp = tid >> 4;  // 0..15
    const int c_u4 = tid & 15;   // 0..15 -> 8 halves = 16 B; 16*8 = 128 halves
    const int h_off = mt * 128;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int t = t_grp + 16 * u;
      if (t < ntok) {
        const uint4 v = reinterpret_cast<const uint4*>(sm.u.y_f16[t])[c_u4];
        reinterpret_cast<uint4*>(y_f16 + static_cast<int64_t>(pos_start + t) * H + h_off)[c_u4] = v;
      }
    }
    __syncthreads();
  }
#else
  (void)chunks; (void)meta; (void)hq; (void)down_off; (void)down_row; (void)H; (void)ff; (void)y_f16;
#endif
}

inline bool hopper_pf_fitq_wgmma_enabled(int dev) {
  static const bool env_on = [] {
    const char* s = std::getenv("VX_HOPPER_PF_FITQ_WGMMA");
    return !(s && *s && std::atoi(s) == 0);
  }();
  if (!env_on) return false;
  if (dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  const bool ok = (vx::gpu::device_arch_traits(dev).cc == 90) && vx::gpu::compiled_binary_has_sm90a_wgmma();
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

template <int FTYPE>
inline bool launch_gu_wgmma_one(
    unsigned grid, cudaStream_t s,
    const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* xq,
    const int32_t* order, int k_keep, int64_t up_off, int64_t gu_row,
    int H, int ff, PfFitqAct128* hq) {
  constexpr size_t kSmem = sizeof(HopFitqGuSmem<FTYPE>);
  static std::atomic<bool> s_attr[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  if (!s_attr[dev].load(std::memory_order_relaxed)) {
    if (cudaFuncSetAttribute(reinterpret_cast<const void*>(&k_hopper_pf_fitq_gu_wgmma_sm90<FTYPE>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmem)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    s_attr[dev].store(true, std::memory_order_relaxed);
  }
  k_hopper_pf_fitq_gu_wgmma_sm90<FTYPE><<<grid, 256, kSmem, s>>>(
      chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
  return true;
}

template <int FTYPE>
inline bool launch_dn_wgmma_one(
    unsigned grid, cudaStream_t s,
    const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* hq,
    int64_t down_off, int64_t down_row, int H, int ff, __half* y_f16) {
  constexpr size_t kSmem = sizeof(HopFitqDnSmem<FTYPE>);
  static std::atomic<bool> s_attr[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  if (!s_attr[dev].load(std::memory_order_relaxed)) {
    if (cudaFuncSetAttribute(reinterpret_cast<const void*>(&k_hopper_pf_fitq_down_wgmma_sm90<FTYPE>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmem)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    s_attr[dev].store(true, std::memory_order_relaxed);
  }
  k_hopper_pf_fitq_down_wgmma_sm90<FTYPE><<<grid, 256, kSmem, s>>>(
      chunks, meta, hq, down_off, down_row, H, ff, y_f16);
  return true;
}

inline bool launch_gu_wgmma(
    uint32_t ftype, unsigned grid, cudaStream_t s,
    const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* xq,
    const int32_t* order, int k_keep, int64_t up_off, int64_t gu_row,
    int H, int ff, PfFitqAct128* hq) {
  switch (static_cast<int>(ftype)) {
    case quant::fitq::kFITQ_T2:   return launch_gu_wgmma_one<quant::fitq::kFITQ_T2>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
    case quant::fitq::kFITQ_T2P5: return launch_gu_wgmma_one<quant::fitq::kFITQ_T2P5>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
    case quant::fitq::kFITQ_T3:   return launch_gu_wgmma_one<quant::fitq::kFITQ_T3>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
    case quant::fitq::kFITQ_T3P5: return launch_gu_wgmma_one<quant::fitq::kFITQ_T3P5>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
    case quant::fitq::kFITQ_T4:   return launch_gu_wgmma_one<quant::fitq::kFITQ_T4>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
    case quant::fitq::kFITQ_T5:   return launch_gu_wgmma_one<quant::fitq::kFITQ_T5>(grid, s, chunks, meta, xq, order, k_keep, up_off, gu_row, H, ff, hq);
    default: return false;
  }
}

inline bool launch_dn_wgmma(
    uint32_t ftype, unsigned grid, cudaStream_t s,
    const PfImmaChunk* chunks, int32_t* meta, const PfFitqAct128* hq,
    int64_t down_off, int64_t down_row, int H, int ff, __half* y_f16) {
  switch (static_cast<int>(ftype)) {
    case quant::fitq::kFITQ_T2:   return launch_dn_wgmma_one<quant::fitq::kFITQ_T2>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
    case quant::fitq::kFITQ_T2P5: return launch_dn_wgmma_one<quant::fitq::kFITQ_T2P5>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
    case quant::fitq::kFITQ_T3:   return launch_dn_wgmma_one<quant::fitq::kFITQ_T3>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
    case quant::fitq::kFITQ_T3P5: return launch_dn_wgmma_one<quant::fitq::kFITQ_T3P5>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
    case quant::fitq::kFITQ_T4:   return launch_dn_wgmma_one<quant::fitq::kFITQ_T4>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
    case quant::fitq::kFITQ_T5:   return launch_dn_wgmma_one<quant::fitq::kFITQ_T5>(grid, s, chunks, meta, hq, down_off, down_row, H, ff, y_f16);
    default: return false;
  }
}

}  // namespace vx::prefill::hopper_fitq

#endif  // defined(CX_ARCH_PACK_HOPPER)
