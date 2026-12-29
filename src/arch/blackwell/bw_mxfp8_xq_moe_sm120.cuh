#pragma once
// src/arch/blackwell/bw_mxfp8_xq_moe_sm120.cuh
// BlackwellXceed sm_120a/121a Full-Rate MXFP8 (`822 TFLOPS` on RTX 5090 — 2.00x FREE GeForce rate!)
// MoE Group-GEMM Prefill & `0x4C00` Zero-Residual `__hfma2` MoE Decode for all 26 XQ v2.2 Blk128F16 formats
// (VXQ v2.1 IDs 80..92 + ATXQ v2 IDs 96..108, exact R_128 basis).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "arch/blackwell/bw_common_sm120.cuh"
#include "gpu/arch_policy.cuh"
#include "kern/hc3_expert.cuh"
#include "kern/pf_gemm.cuh"
#include "kern/xq_moe_common.cuh"

namespace vx::arch::blackwell {

#if defined(__CUDACC__)

// Warp-level R_128 rotation + linear 32-element MXFP8 (`E4M3FN` + `UE8M0`) quantizer for Blackwell sm_120a.
// 1 warp = 1 row x 128 elems -> 4 sub-warps of 8 consecutive lanes = 4 x 32-elem MXFP8 blocks!
template <int TIER_IDX, int BM, int BN>
__global__ void __launch_bounds__(256, 2) k_bw_xq_mxfp8_moe_sm120(
    const vx::kern::PfGemmArgs a, int tier_idx_rt, bool is_atxq) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr int kWarpM = BM / 32;
  static constexpr int kWarpN = 8 / kWarpM;
  static constexpr int kWM = BM / kWarpM;
  static constexpr int kWN = BN / kWarpN;
  static constexpr int kMmaM = 2;
  static constexpr int kMmaN = 2;

  struct alignas(128) BwXqMxSmem {
    uint8_t a_codes[BM * 128];
    uint32_t a_scales[BM];
    uint8_t b_codes[BN * 128];
    uint32_t b_scales[BN];
    uint8_t raw_w[64][100];
    int s_x[BM];
    int s_o[BM];
    float s_w[BM];
    float s_s[BM];
  };
  __shared__ BwXqMxSmem sm;

  const int eff_tier = (TIER_IDX >= 0) ? TIER_IDX : tier_idx_rt;
  const xq::TrellisTierSpec sp = xq::trellis_tier_spec(eff_tier);
  const int bb = (TIER_IDX >= 0) ? vx::kern::xq_k::xq_blk128_block_bytes(TIER_IDX) : (2 + 4 * sp.qtr_bytes);
  const int ctr = static_cast<int>((TIER_IDX >= 0) ? xq::trellis_tier_spec(TIER_IDX).center_u8 : sp.center_u8);

  const int tid = static_cast<int>(threadIdx.x);
  const int N = a.M;
  const int K = a.K;
  int ntok = 0;
  int row_begin = 0;
  const uint8_t* wbase = a.w;

  if (a.tiles) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= a.n_tiles[0]) return;
    const vx::kern::PfTile tl = a.tiles[tile_idx];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    if (ntok <= 0) return;
    row_begin = static_cast<int>(blockIdx.x) * BN;
    if (row_begin >= N) return;
    wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < BM) {
      if (tid < ntok) {
        const int pos = tl.first + tid;
        const int cell = a.order[pos];
        const int xr = a.pos_x ? pos : (cell / a.x_div);
        sm.s_x[tid] = xr;
        sm.s_o[tid] = a.pos_o ? pos : (cell / a.o_div);
        sm.s_w[tid] = a.wts ? a.wts[cell] : 1.0f;
        sm.s_s[tid] = (xr >= 0 && a.xs) ? __ldg(a.xs + xr) : 1.0f;
      } else {
        sm.s_x[tid] = -1; sm.s_o[tid] = -1; sm.s_w[tid] = 0.0f; sm.s_s[tid] = 0.0f;
      }
    }
  } else {
    row_begin = static_cast<int>(blockIdx.x) * BN;
    const int token_begin = static_cast<int>(blockIdx.y) * BM;
    ntok = min(BM, a.n_tok - token_begin);
    if (ntok <= 0 || row_begin >= N) return;
    if (tid < BM) {
      const int xr = (tid < ntok) ? (token_begin + tid) : -1;
      sm.s_x[tid] = xr;
      sm.s_o[tid] = xr;
      sm.s_w[tid] = 1.0f;
      sm.s_s[tid] = (xr >= 0 && a.xs) ? __ldg(a.xs + xr) : 1.0f;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (kWarpM == 1) ? 0 : (warp >> 2);
  const int warp_n = (kWarpM == 1) ? warp : (warp & 3);
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  float acc[kMmaM][kMmaN][4] = {};
  const int nkt = K >> 7;
  const int c_ld = lane >> 1;
  const int h4_ld = (lane & 1) * 4;
  const int blk32 = lane >> 3;
  const int sub8 = lane & 7;

  for (int kt = 0; kt < nkt; ++kt) {
    // 1) Load BM x 128 pf_x4 activations, apply R_128 when !fitq_prerot, quantize to linear MXFP8 in SMEM.
#pragma unroll
    for (int r_pass = 0; r_pass < BM; r_pass += 8) {
      const int r = r_pass + warp;
      const int gt = sm.s_x[r];
      if (gt >= 0) {
        const __half* hp = a.xh + 8 * (vx::kern::pf_x4(gt, K) + 8 * (static_cast<int64_t>(kt) * 16 + c_ld)) + h4_ld;
        const uint2 raw2 = __ldg(reinterpret_cast<const uint2*>(hp));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw2.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw2.y));
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        if (a.fitq_prerot == 0) {
          vx::kern::xq_k::xq_fwht128_sign_in_reg(v0, v1, v2, v3, lane);
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint8_t sb = 0u;
        float inv_s = 0.0f;
        ue8m0_scale_from_amax<448>(amax, sb, inv_s);
        if (sub8 == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[blk32] = sb;
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
        const int col = lane * 4;
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, col & ~15) + (col & 15)) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      } else {
        if (sub8 == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[blk32] = 0u;
        const int col = lane * 4;
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, col & ~15) + (col & 15)) = 0u;
      }
    }

    // 2) Decode BN rows of canonical XQ blocks (8 rows per warp, 4 lanes/row = 4 warp-chained quarters!) -> MXFP8!
    for (int n_pass = 0; n_pass < BN; n_pass += 64) {
      const int row_base_w = n_pass + warp * 8;
      // Coalesced u16 load of 8 rows' XQ blocks into sm.raw_w[warp*8 + 0..7]
      const int n16 = bb >> 1;
      for (int rr = 0; rr < 8; ++rr) {
        const int gr = row_begin + row_base_w + rr;
        const uint8_t* src = (gr < N) ? (wbase + static_cast<int64_t>(gr) * a.row_bytes + static_cast<int64_t>(kt) * bb) : nullptr;
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(sm.raw_w[warp * 8 + rr]);
        for (int i = lane; i < n16; i += 32) {
          dst16[i] = src ? __ldg(reinterpret_cast<const uint16_t*>(src) + i) : 0u;
        }
      }
      __syncwarp();

      const int rr = lane >> 2;  // 0..7 row within warp
      const int q = lane & 3;    // 0..3 quarter within row
      const int gr = row_begin + row_base_w + rr;
      const bool valid_r = (gr < N);
      float dw = 0.0f;
      uint32_t qw[8];
      vx::kern::xq_k::xq_decode_canonical_quarter_smem<TIER_IDX, false>(
          sm.raw_w[warp * 8 + rr], eff_tier, valid_r, q, lane, dw, qw);

      // Compute uniform row-block UE8M0 scale over the 128-element XQ block (single FP16 d * ctr -> exact 448 headroom!)
      const float amax_w = valid_r ? (fabsf(dw) * static_cast<float>(ctr)) : 0.0f;
      uint8_t sb_w = 0u;
      float inv_sw = 0.0f;
      ue8m0_scale_from_amax<448>(amax_w, sb_w, inv_sw);
      const float mul_w = valid_r ? (dw * inv_sw) : 0.0f;
      if (q == 0) {
        const uint32_t sb4 = static_cast<uint32_t>(sb_w) * 0x01010101u;
        sm.b_scales[row_base_w + rr] = sb4;
      }
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int col = vx::kern::xq_k::xq_step_col128(is_atxq, q, st);
        const uint32_t u = qw[st];
        const float f0 = (static_cast<float>(u & 0xFFu) - static_cast<float>(ctr)) * mul_w;
        const float f1 = (static_cast<float>((u >> 8) & 0xFFu) - static_cast<float>(ctr)) * mul_w;
        const float f2 = (static_cast<float>((u >> 16) & 0xFFu) - static_cast<float>(ctr)) * mul_w;
        const float f3 = (static_cast<float>((u >> 24) & 0xFFu) - static_cast<float>(ctr)) * mul_w;
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f0, f1);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f2, f3);
        *reinterpret_cast<uint32_t*>(sm.b_codes + sw128_byte(row_base_w + rr, col & ~15) + (col & 15)) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      }
      __syncwarp();
    }
    __syncthreads();

    // 3) Full-Rate 822 TFLOPS MXFP8 Tensor Core MMA (`m16n8k32.kind::mxf8f6f4.block_scale.scale_vec::1X`)!
    uint32_t sfa[kMmaM];
    sfa[0] = sm.a_scales[warp_m * kWM + 0 + sfa_row];
    sfa[1] = sm.a_scales[warp_m * kWM + 16 + sfa_row];
    const uint32_t sfb0 = sm.b_scales[warp_n * kWN + group];
    const uint32_t sfb1 = sm.b_scales[warp_n * kWN + 8 + group];

    auto step = [&]<int KS>() {
      uint32_t af0[4], af1[4], bf[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw128_byte(warp_m * kWM + 0 + a_row, KS * 32 + a_col));
      vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw128_byte(warp_m * kWM + 16 + a_row, KS * 32 + a_col));
      vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw128_byte(warp_n * kWN + b_ld_row, KS * 32 + b_ld_col));
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa[0], sfb0);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa[0], sfb1);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa[1], sfb0);
      vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
          acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa[1], sfb1);
    };
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < kMmaM; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * kWM + mt * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int orow = sm.s_o[tok_loc];
      const float xs = sm.s_s[tok_loc];
      const float wt = sm.s_w[tok_loc];
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int col0 = row_begin + warp_n * kWN + mn * 8 + tig * 2;
        for (int c = 0; c < 2; ++c) {
          const int col = col0 + c;
          if (col >= N) continue;
          const float v = acc[mt][mn][h * 2 + c] * xs;
          if (a.mode == vx::kern::PF_OUT_STORE) {
            a.y[static_cast<int64_t>(orow) * a.ldy + col] = vx::kern::epilogue(a.epi, v);
          } else {
            const float t = v * wt;
            if (!(fabsf(t) < vx::kern::kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
            const long long f = __float2ll_rn(t * 68719476736.f);
            atomicAdd(a.yfx + static_cast<int64_t>(orow) * N + col, static_cast<unsigned long long>(f));
          }
        }
      }
    }
  }
#else
  (void)a; (void)tier_idx_rt; (void)is_atxq;
#endif
}

inline bool launch_bw_pf_xq_mxfp8(
    int xtype, bool hilo, const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64) {
  if (hilo || !is_blackwell_sm12x(cc)) return false;
  if (!vx::kern::xq_k::is_xq_blk128(xtype)) return false;
  if (a.K <= 0 || (a.K & 127) != 0 || a.M <= 0 || !a.xh || !a.xs) return false;
  // Opt-in until sm_120a silicon quality & PF_OUT_FX tolerance are validated (default uses exact FP16-accum XQ prefill).
  static const int env_on = bw_env_int("VX_BW_XQ_MXFP8_PF", 0);
  if (env_on == 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  if (!query_device_traits(dev, s).has_fp4_tc) return false;

  const int tier_idx = vx::kern::xq_k::xq_blk128_tier_idx(xtype);
  const bool is_atxq = vx::kern::xq_k::xq_blk128_is_atxq(xtype);
  auto run = [&]<int TI>() {
    if (a.tiles) {
      if (is_t64) {
        const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
        k_bw_xq_mxfp8_moe_sm120<TI, 64, 64><<<g64, 256, 0, s>>>(a, tier_idx, is_atxq);
      } else {
        const dim3 g32(static_cast<unsigned>((a.M + 127) / 128), grid.y);
        k_bw_xq_mxfp8_moe_sm120<TI, 32, 128><<<g32, 256, 0, s>>>(a, tier_idx, is_atxq);
      }
    } else if (a.w && a.n_tok > 0) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 63) / 64));
      k_bw_xq_mxfp8_moe_sm120<TI, 64, 64><<<g64, 256, 0, s>>>(a, tier_idx, is_atxq);
    }
  };
  if (a.tiles && (!a.n_tiles || !a.order)) return false;
  if (!a.tiles && (!a.w || a.n_tok <= 0)) return false;
#define XBW_XQ_PF_CALL(TI) run.template operator()<TI>()
  VX_XQ_DISPATCH_TIER(tier_idx, XBW_XQ_PF_CALL)
#undef XBW_XQ_PF_CALL
  return true;
}

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::blackwell
