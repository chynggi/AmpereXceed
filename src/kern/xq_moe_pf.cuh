#pragma once
// Direct Tensor-Core MoE Group-GEMM & Dense Prefill Kernel (`pf_gemm_xq_kernel`) for all 26 XQ v2.2 Blk128F16
// formats (VXQ v2.1 IDs 80..92 + ATXQ v2 IDs 96..108).
//
// Features:
//   - Works on EVERY GPU (`sm_70` Volta `mma.m8n8k4`, `sm_75..sm_120a` `mma.m16n8k8`, `sm_61` FMA) via `PfAcc`.
//   - Exact integer `center_u8` -> ZERO fractional residual (`0.00000`) & ZERO `s_xsum` tracking!
//   - Supports BOTH routed-expert Group-GEMM (`a.tiles`) AND dense prefill (`!a.tiles`),
//     BOTH `HILO=true` (Exact/Reproducible 2-limb) and `HILO=false` (Fast 1-limb),
//     BOTH `PF_OUT_STORE` and `PF_OUT_FX` weighted fixed-point combine, and pre-rotated `a.fitq_prerot`!
//   - Per-thread block staged in SMEM `sm_w[128][100]` (12.8 KiB) -> 0 B register spill across all 26 tiers!
#include "kern/pf_gemm.cuh"
#include "kern/xq_moe_common.cuh"

namespace vx::kern::xq_k {

template <int TIER_IDX, bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3)
pf_gemm_xq_kernel(const PfGemmArgs a, int tier_idx_rt, bool is_atxq) {
  const int eff_tier = (TIER_IDX >= 0) ? TIER_IDX : tier_idx_rt;
  const xq::TrellisTierSpec sp = xq::trellis_tier_spec(eff_tier);
  const int bb = (TIER_IDX >= 0) ? xq_blk128_block_bytes(TIER_IDX) : (2 + 4 * sp.qtr_bytes);
  const int qb = (TIER_IDX >= 0) ? xq::trellis_tier_spec(TIER_IDX).qtr_bytes : sp.qtr_bytes;
  const int kS_c = (TIER_IDX >= 0) ? xq::trellis_tier_spec(TIER_IDX).kS_c : sp.kS_c;
  const uint32_t ctr = static_cast<uint32_t>((TIER_IDX >= 0) ? xq::trellis_tier_spec(TIER_IDX).center_u8 : sp.center_u8);
  const uint32_t bias_h = 0x6400u + ctr;
  const uint32_t bias_h2 = bias_h | (bias_h << 16);

  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok];
  __shared__ __align__(16) uint4 sm_xh[4][16][8];
  __shared__ __align__(16) PfFitqXlSmem<HILO> sm_xl;
  __shared__ __align__(4) uint8_t sm_w[kPfThreads][100];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int ntok = 0;
  const uint8_t* mat = nullptr;
  if (a.tiles) {
    if (static_cast<int>(blockIdx.y) >= *a.n_tiles) return;
    const PfTile tl = a.tiles[blockIdx.y];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    mat = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < kPfTok) {
      if (tid < ntok) {
        const int pos = tl.first + tid, cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      } else {
        s_x[tid] = -1, s_o[tid] = -1, s_w[tid] = 0.f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
    ntok = min(kPfTok, a.n_tok - t0);
    mat = a.w;
    if (tid < kPfTok) {
      const int xr = tid < ntok ? t0 + tid : -1;
      s_x[tid] = xr, s_o[tid] = xr, s_w[tid] = 1.f;
    }
  }
  if (ntok <= 0) return;
  if (tid < kPfTok) s_s[tid] = s_x[tid] >= 0 ? a.xs[s_x[tid]] : 0.f;
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  const int rd = rv ? rowA : 0;
  const uint8_t* wrow = mat + static_cast<int64_t>(rd) * a.row_bytes;

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int B128 = a.K >> 7;
  const int c8_lane = lane >> 1;
  const int e0_lane = (lane & 1) * 4;
  const bool use_xl = HILO && (a.xl != nullptr);

#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    // All 4 warps cooperatively rotate the tile's <= 32 tokens for block b into SMEM B-fragments.
    for (int t = warp; t < kPfTok; t += kPfWarps) {
      const int xr = s_x[t];
      if (xr >= 0) {
        const int64_t off = 8 * pf_x4(xr, a.K) + 64 * static_cast<int64_t>(16 * b + c8_lane) + e0_lane;
        const uint2 hraw = __ldg(reinterpret_cast<const uint2*>(a.xh + off));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hraw.y));
        float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
        if (use_xl) {
          const uint2 lraw = __ldg(reinterpret_cast<const uint2*>(a.xl + off));
          const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.x));
          const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&lraw.y));
          v0 += l0.x;
          v1 += l0.y;
          v2 += l1.x;
          v3 += l1.y;
        }
        if (a.fitq_prerot == 0) {
          pf_fwht128_sign_reg(v0, v1, v2, v3, lane);
        }
        v0 *= 0.0625f;
        v1 *= 0.0625f;
        v2 *= 0.0625f;
        v3 *= 0.0625f;
        const __half h0 = pf_flush(v0), h1 = pf_flush(v1), h2 = pf_flush(v2), h3 = pf_flush(v3);
        __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
        dh[0] = h0;
        dh[1] = h1;
        dh[2] = h2;
        dh[3] = h3;
        if constexpr (HILO) {
          __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
          dl[0] = pf_flush(v0 - __half2float(h0));
          dl[1] = pf_flush(v1 - __half2float(h1));
          dl[2] = pf_flush(v2 - __half2float(h2));
          dl[3] = pf_flush(v3 - __half2float(h3));
        }
      } else {
        __half* dh = reinterpret_cast<__half*>(&sm_xh[t >> 3][c8_lane][t & 7]) + e0_lane;
        dh[0] = dh[1] = dh[2] = dh[3] = __float2half_rn(0.f);
        if constexpr (HILO) {
          __half* dl = reinterpret_cast<__half*>(&sm_xl.data[t >> 3][c8_lane][t & 7]) + e0_lane;
          dl[0] = dl[1] = dl[2] = dl[3] = __float2half_rn(0.f);
        }
      }
    }
    __syncthreads();

    if (wr0 < a.M) {
      // Stage this thread's 128-element canonical XQ block (2-byte aligned, <= 98 B) into sm_w[tid] (0 B spill).
      const uint8_t* gblk = wrow + static_cast<int64_t>(b) * bb;
      uint16_t* dst16 = reinterpret_cast<uint16_t*>(sm_w[tid]);
      const uint16_t* src16 = reinterpret_cast<const uint16_t*>(gblk);
      const int n16 = bb >> 1;
      for (int i = 0; i < n16; ++i) dst16[i] = __ldg(src16 + i);

      const float d = xq::f16_to_f32(dst16[0]);
      const float sv = rv ? (d * 16.0f) : 0.f;
      const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

      const uint8_t* pay = sm_w[tid] + 2;
      const uint32_t t0 = xq::quarter_coarse_tail(pay + 0 * qb, kS_c);
      const uint32_t t1 = xq::quarter_coarse_tail(pay + 1 * qb, kS_c);
      const uint32_t t2 = xq::quarter_coarse_tail(pay + 2 * qb, kS_c);

      PfAcc sub_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) pf_acc_zero(sub_acc[nb]);

#pragma unroll
      for (int st4 = 0; st4 < 8; ++st4) {
        uint32_t q0, q1, q2, q3;
        if (!is_atxq) {
          // VXQ column layout: st4=0..3 -> q=st4, steps 0..3; st4=4..7 -> q=st4-4, steps 4..7!
          const int q_cur = st4 & 3;
          const int s0 = (st4 & 4);
          const uint32_t pt = (q_cur == 0) ? 0u : ((q_cur == 1) ? t0 : ((q_cur == 2) ? t1 : t2));
          const uint8_t* qp = pay + q_cur * qb;
          q0 = xq_decode_single_step_u8<TIER_IDX>(qp, pt, s0 + 0, eff_tier);
          q1 = xq_decode_single_step_u8<TIER_IDX>(qp, pt, s0 + 1, eff_tier);
          q2 = xq_decode_single_step_u8<TIER_IDX>(qp, pt, s0 + 2, eff_tier);
          q3 = xq_decode_single_step_u8<TIER_IDX>(qp, pt, s0 + 3, eff_tier);
        } else {
          // ATXQ column layout: st4=0..7 -> step st4 across q=0,1,2,3!
          q0 = xq_decode_single_step_u8<TIER_IDX>(pay + 0 * qb, 0u, st4, eff_tier);
          q1 = xq_decode_single_step_u8<TIER_IDX>(pay + 1 * qb, t0, st4, eff_tier);
          q2 = xq_decode_single_step_u8<TIER_IDX>(pay + 2 * qb, t1, st4, eff_tier);
          q3 = xq_decode_single_step_u8<TIER_IDX>(pay + 3 * qb, t2, st4, eff_tier);
        }

        uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
        pf_bytes_h2(q0, bias_h2, c0, c1);
        pf_bytes_h2(q1, bias_h2, c2, c3);
        pf_bytes_h2(q2, bias_h2, c4, c5);
        pf_bytes_h2(q3, bias_h2, c6, c7);
        PfA8 a8_0, a8_1;
        pf_prep_a8(a8_0, c0, c1, c2, c3);
        pf_prep_a8(a8_1, c4, c5, c6, c7);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint4 xh0 = sm_xh[nb][2 * st4 + 0][j];
          const uint4 xh1 = sm_xh[nb][2 * st4 + 1][j];
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
          if constexpr (HILO) {
            const uint4 xl0 = sm_xl.data[nb][2 * st4 + 0][j];
            const uint4 xl1 = sm_xl.data[nb][2 * st4 + 1][j];
            pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
          }
        }
      }

#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8];
        pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
        }
      }
    }
    __syncthreads();
  }

  if (wr0 >= a.M) return;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

inline void launch_pf_gemm_xq(uint32_t type, const PfGemmArgs& a, dim3 grid, bool use_hilo, cudaStream_t s) {
  const int tier_idx = xq_blk128_tier_idx(static_cast<int>(type));
  const bool is_atxq = xq_blk128_is_atxq(static_cast<int>(type));
#define VX_XQ_PF_CALL(TI)                                                                         \
  do {                                                                                            \
    if (use_hilo) pf_gemm_xq_kernel<TI, true><<<grid, kPfThreads, 0, s>>>(a, tier_idx, is_atxq);  \
    else          pf_gemm_xq_kernel<TI, false><<<grid, kPfThreads, 0, s>>>(a, tier_idx, is_atxq); \
  } while (0)
  VX_XQ_DISPATCH_TIER(tier_idx, VX_XQ_PF_CALL)
#undef VX_XQ_PF_CALL
}

}  // namespace vx::kern::xq_k
