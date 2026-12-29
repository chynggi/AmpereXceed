#pragma once
// HC3 Grouped MoE Decode / SpecTree Kernels for all 26 XQ v2.2 Blk128F16 formats (VXQ v2.1 80..92 + ATXQ v2 96..108).
//
// Roofline Architecture:
//   - Zero extra VRAM: reuses hc3::Scratch::xq / sc.hq directly via fitq_k::FitqAct128 (identical R_128 basis!).
//   - 100% warp active: 2 rows per warp (16 rows/CTA), each half-warp = 4 blocks x 4 warp-chained quarters (0 __syncthreads() in K-loop!).
//   - Zero xsum: emits exact symmetric int8x4 (`[-center_u8..+center_u8]`) -> pure `dp4a.s32.s32` with 0 `sum_a` correction!
//   - nc==1 fast path fuses Gate (half-warp 0) + Up (half-warp 1) on the EXACT same FitqAct128 L1 broadcast (2x act reuse!).
//   - Streaming `ld.global.cs.nc.u32` weight loads preserve L2 for activations & dense weights.
//   - 8 compile-time folded hot tiers (T2..T6 + T4F) + `-1` universal fallback = 100% coverage & 0 B stack spill!
#include "kern/fitq_common.cuh"
#include "kern/xq_moe_common.cuh"

namespace vx::kern::xq_k {

template <int TIER_IDX, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
xq_hc3_gulop_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                    const fitq_k::FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                    int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out,
                    int tier_idx_rt, bool is_atxq) {
  constexpr int kMaxBB = (TIER_IDX >= 0) ? xq_blk128_block_bytes(TIER_IDX) : kXqMaxBlockBytes;
  constexpr int kSmWordsPerHalfWarp = (4 * kMaxBB + 7) / 4;

  __shared__ uint32_t sm_w[16][kSmWordsPerHalfWarp];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int eff_tier = (TIER_IDX >= 0) ? TIER_IDX : tier_idx_rt;
  const int bb = (TIER_IDX >= 0) ? xq_blk128_block_bytes(TIER_IDX) : xq_blk128_block_bytes(eff_tier);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;

  const int nb = n_embd >> 7;
  const int stride = static_cast<int>(gridDim.x);

  int unit_base = 0;
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1) {
        // Fused Gate (r_sub=0) + Up (r_sub=1) per warp: 8 paired rows/CTA, 2x L1 activation reuse!
        const int row_tiles = (n_ff + 7) >> 3;
        const int first_rt = ((static_cast<int>(blockIdx.x) - unit_base) % stride + stride) % stride;
        const fitq_k::FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;

        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int j = rt * 8 + warp;
          const bool valid = j < n_ff;
          const int jc = valid ? j : (n_ff - 1);
          const bool is_up = (r_sub != 0);
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(jc) * gu_row;

          float acc0 = 0.0f;
          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = xq_stage_bytes_halfwarp<true>(w_ptr + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
            __syncwarp();

            const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
            float sc = 0.0f;
            uint32_t sw[8];
            xq_decode_canonical_quarter_smem<TIER_IDX, true>(sm_bytes + bi * bb, eff_tier, bi < rem, q, lane, sc, sw);

            int32_t isum = 0;
            const fitq_k::FitqAct128* ax = nullptr;
            if (bi < rem) {
              ax = xq0 + (b0 + bi);
              if (!is_atxq) {
                const int4 x0 = __ldg(reinterpret_cast<const int4*>(ax->qs + 4 * q));
                const int4 x1 = __ldg(reinterpret_cast<const int4*>(ax->qs + 16 + 4 * q));
                isum = dp4a_s8s8(static_cast<int32_t>(sw[0]), x0.x, isum);
                isum = dp4a_s8s8(static_cast<int32_t>(sw[1]), x0.y, isum);
                isum = dp4a_s8s8(static_cast<int32_t>(sw[2]), x0.z, isum);
                isum = dp4a_s8s8(static_cast<int32_t>(sw[3]), x0.w, isum);
                isum = dp4a_s8s8(static_cast<int32_t>(sw[4]), x1.x, isum);
                isum = dp4a_s8s8(static_cast<int32_t>(sw[5]), x1.y, isum);
                isum = dp4a_s8s8(static_cast<int32_t>(sw[6]), x1.z, isum);
                isum = dp4a_s8s8(static_cast<int32_t>(sw[7]), x1.w, isum);
              } else {
#pragma unroll
                for (int st = 0; st < 8; ++st) {
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[st]), __ldg(ax->qs + 4 * st + q), isum);
                }
              }
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            float v = (bi < rem && q == 0) ? (static_cast<float>(isum) * (sc * __ldg(&ax->scale))) : 0.0f;
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            acc0 += v;
            __syncwarp();
          }
          if (valid && l16 == 0) {
            (is_up ? up_out : gate_out)[static_cast<int64_t>(ec) * n_ff + j] = acc0;
          }
        }
        unit_base += row_tiles;
      } else {
        // Grouped multi-token path: 16 rows/CTA (flattens 2*n_ff rows), reusing decoded symmetric s8 weights across nc tokens!
        const int total_rows = 2 * n_ff;
        const int row_tiles = (total_rows + 15) >> 4;
        const int first_rt = ((static_cast<int>(blockIdx.x) - unit_base) % stride + stride) % stride;
        int toks[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];

        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 16 + r_slot;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = xq_stage_bytes_halfwarp<true>(w_ptr + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
            __syncwarp();

            const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
            float sc = 0.0f;
            uint32_t sw[8];
            xq_decode_canonical_quarter_smem<TIER_IDX, true>(sm_bytes + bi * bb, eff_tier, bi < rem, q, lane, sc, sw);

            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;

            if (bi < rem) {
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  const fitq_k::FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  int32_t isum = 0;
                  if (!is_atxq) {
                    const int4 x0 = __ldg(reinterpret_cast<const int4*>(ax->qs + 4 * q));
                    const int4 x1 = __ldg(reinterpret_cast<const int4*>(ax->qs + 16 + 4 * q));
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[0]), x0.x, isum);
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[1]), x0.y, isum);
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[2]), x0.z, isum);
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[3]), x0.w, isum);
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[4]), x1.x, isum);
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[5]), x1.y, isum);
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[6]), x1.z, isum);
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[7]), x1.w, isum);
                  } else {
#pragma unroll
                    for (int st = 0; st < 8; ++st) {
                      isum = dp4a_s8s8(static_cast<int32_t>(sw[st]), __ldg(ax->qs + 4 * st + q), isum);
                    }
                  }
                  idot[c] = isum;
                }
              }
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                float v = 0.0f;
                if (bi < rem && q == 0) {
                  const fitq_k::FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  v = static_cast<float>(isum) * (sc * __ldg(&ax->scale));
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                acc[c] += v;
              }
            }
            __syncwarp();
          }

          if (valid && l16 == 0) {
            float* dst = is_up ? up_out : gate_out;
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) dst[static_cast<int64_t>(ec + c) * n_ff + j] = acc[c];
            }
          }
        }
        unit_base += row_tiles;
      }
    }
  }
}

// Grouped expert Down kernel: 16 output rows/CTA, 100% warp active, zero-xsum symmetric dp4a.s32.s32, 0 B spill.
template <int TIER_IDX, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
xq_hc3_exp_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                       const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                       const fitq_k::FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                       int n_ff, int n_embd, float* __restrict__ dbuf,
                       int tier_idx_rt, bool is_atxq) {
  constexpr int kMaxBB = (TIER_IDX >= 0) ? xq_blk128_block_bytes(TIER_IDX) : kXqMaxBlockBytes;
  constexpr int kSmWordsPerHalfWarp = (4 * kMaxBB + 7) / 4;

  __shared__ uint32_t sm_w[16][kSmWordsPerHalfWarp];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int eff_tier = (TIER_IDX >= 0) ? TIER_IDX : tier_idx_rt;
  const int bb = (TIER_IDX >= 0) ? xq_blk128_block_bytes(TIER_IDX) : xq_blk128_block_bytes(eff_tier);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;

  const int o = static_cast<int>(blockIdx.x) * 16 + r_slot;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;

  for (int g = static_cast<int>(blockIdx.y); g < n_groups; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(oc) * d_row;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1) {
        const fitq_k::FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = xq_stage_bytes_halfwarp<true>(wrow + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
          __syncwarp();

          const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
          float sc = 0.0f;
          uint32_t sw[8];
          xq_decode_canonical_quarter_smem<TIER_IDX, true>(sm_bytes + bi * bb, eff_tier, bi < rem, q, lane, sc, sw);

          int32_t isum = 0;
          const fitq_k::FitqAct128* ah = nullptr;
          if (bi < rem) {
            ah = hq0 + (b0 + bi);
            if (!is_atxq) {
              const int4 h0 = __ldg(reinterpret_cast<const int4*>(ah->qs + 4 * q));
              const int4 h1 = __ldg(reinterpret_cast<const int4*>(ah->qs + 16 + 4 * q));
              isum = dp4a_s8s8(static_cast<int32_t>(sw[0]), h0.x, isum);
              isum = dp4a_s8s8(static_cast<int32_t>(sw[1]), h0.y, isum);
              isum = dp4a_s8s8(static_cast<int32_t>(sw[2]), h0.z, isum);
              isum = dp4a_s8s8(static_cast<int32_t>(sw[3]), h0.w, isum);
              isum = dp4a_s8s8(static_cast<int32_t>(sw[4]), h1.x, isum);
              isum = dp4a_s8s8(static_cast<int32_t>(sw[5]), h1.y, isum);
              isum = dp4a_s8s8(static_cast<int32_t>(sw[6]), h1.z, isum);
              isum = dp4a_s8s8(static_cast<int32_t>(sw[7]), h1.w, isum);
            } else {
#pragma unroll
              for (int st = 0; st < 8; ++st) {
                isum = dp4a_s8s8(static_cast<int32_t>(sw[st]), __ldg(ah->qs + 4 * st + q), isum);
              }
            }
          }
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          float v = (bi < rem && q == 0) ? (static_cast<float>(isum) * (sc * __ldg(&ah->scale))) : 0.0f;
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          acc0 += v;
          __syncwarp();
        }
        if (valid && l16 == 0) {
          dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = acc0;
        }
      } else {
        float acc[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = xq_stage_bytes_halfwarp<true>(wrow + static_cast<int64_t>(b0) * bb, rem * bb, l16, sm_w[r_slot]);
          __syncwarp();

          const uint8_t* sm_bytes = reinterpret_cast<const uint8_t*>(sm_w[r_slot]) + lead;
          float sc = 0.0f;
          uint32_t sw[8];
          xq_decode_canonical_quarter_smem<TIER_IDX, true>(sm_bytes + bi * bb, eff_tier, bi < rem, q, lane, sc, sw);

          int32_t idot[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;

          if (bi < rem) {
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const fitq_k::FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                int32_t isum = 0;
                if (!is_atxq) {
                  const int4 h0 = __ldg(reinterpret_cast<const int4*>(ah->qs + 4 * q));
                  const int4 h1 = __ldg(reinterpret_cast<const int4*>(ah->qs + 16 + 4 * q));
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[0]), h0.x, isum);
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[1]), h0.y, isum);
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[2]), h0.z, isum);
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[3]), h0.w, isum);
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[4]), h1.x, isum);
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[5]), h1.y, isum);
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[6]), h1.z, isum);
                  isum = dp4a_s8s8(static_cast<int32_t>(sw[7]), h1.w, isum);
                } else {
#pragma unroll
                  for (int st = 0; st < 8; ++st) {
                    isum = dp4a_s8s8(static_cast<int32_t>(sw[st]), __ldg(ah->qs + 4 * st + q), isum);
                  }
                }
                idot[c] = isum;
              }
            }
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              float v = 0.0f;
              if (bi < rem && q == 0) {
                const fitq_k::FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                v = static_cast<float>(isum) * (sc * __ldg(&ah->scale));
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              acc[c] += v;
            }
          }
          __syncwarp();
        }
        if (valid && l16 == 0) {
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = acc[c];
          }
        }
      }
    }
  }
}

inline void launch_xq_hc3_gulop(
    int type, unsigned nb, cudaStream_t s,
    const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr, const int* ent_tok,
    const fitq_k::FitqAct128* xq, int64_t up_off, int64_t gu_row,
    int n_ff, int n_embd, float* gate_out, float* up_out) {
  const int tier_idx = xq_blk128_tier_idx(type);
  const bool is_atxq = xq_blk128_is_atxq(type);
#define VX_XQ_HC3_GU_CALL(TI)                                                                                     \
  xq_hc3_gulop_kernel<TI, 4><<<nb, 256, 0, s>>>(                                                                  \
      grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, gate_out, up_out, tier_idx, is_atxq)
  VX_XQ_DISPATCH_TIER(tier_idx, VX_XQ_HC3_GU_CALL)
#undef VX_XQ_HC3_GU_CALL
}

inline void launch_xq_hc3_exp_down(
    int type, unsigned dn_gy, cudaStream_t s,
    const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr, const int* ent_dst,
    const fitq_k::FitqAct128* hq, int64_t down_off, int64_t d_row,
    int n_ff, int n_embd, float* dbuf) {
  const int tier_idx = xq_blk128_tier_idx(type);
  const bool is_atxq = xq_blk128_is_atxq(type);
  const dim3 grid(static_cast<unsigned>((n_embd + 15) / 16), dn_gy);
#define VX_XQ_HC3_DN_CALL(TI)                                                                                     \
  xq_hc3_exp_down_kernel<TI, 4><<<grid, 256, 0, s>>>(                                                             \
      grp_ptr, grp_start, n_groups_ptr, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf, tier_idx, is_atxq)
  VX_XQ_DISPATCH_TIER(tier_idx, VX_XQ_HC3_DN_CALL)
#undef VX_XQ_HC3_DN_CALL
}

}  // namespace vx::kern::xq_k
