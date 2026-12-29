#pragma once
// SPDX-License-Identifier: MIT
// src/gpu/hopper_fitq_hc3_sm90.cuh
// Native Hopper (sm_90a) Streaming HBM3 + PDL Grouped FITQ-128 MoE Decode & DFlash2 Verify Kernels:
//   - Eliminates Ampere's global atomicAdd + __threadfence() hq barrier and serial group looping
//     at R=16 (DFlash2) by assigning full grid.y = max_groups across H100's 132 SMs.
//   - 2-kernel PDL pipeline (`GU -> PDL -> Down`):
//       1) `k_hopper_fitq_hc3_gu_sm90`: streams FITQ-128 Gate & Up weights (`ld.global.cs.nc.u32`),
//          computes SiLU(g)*u directly into L2-resident `hbuf_entries` (16 KiB @ R=1, <=256 KiB @ R=16
//          inside H100's 50 MiB L2!), signals `pdl_launch_dependents()`.
//       2) `k_hopper_fitq_hc3_down_sm90`: `pdl_wait()`, fuses in-prologue L2 -> SMEM FWHT128+INT8
//          quantization of `hbuf_entries` directly into `__shared__ FitqAct128 sm_hq` (ZERO `hq`
//          HBM write/read, ZERO global atomics, ZERO extra quant kernel launch!), streams Down
//          weights via `ld.global.cs.nc.u32`, writes `dbuf`, signals `pdl_launch_dependents()`.
//   - Supports all FITQ-128 formats (`FITQ_T2..T5`), `R=1` (RAW) and `R=2..16` (DFlash2 verify).
//   - Strict 0 B spills (`STL=0`); controlled by `VX_HOPPER_FITQ_HC3=0/1` (default 1 on `cc == 90`).

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "arch/hopper/hopper_pdl.cuh"
#include "gpu/arch_policy.cuh"
#include "kern/fitq_common.cuh"
#include "kern/hc3_expert.cuh"
#include "quant/fitq.h"

#if defined(CX_ARCH_PACK_HOPPER)

namespace vx::gpu::hopper_fitq_hc3 {

using vx::kern::fitq_k::FitqAct128;
using vx::kern::fitq_k::decode_4steps_smem;
using vx::kern::fitq_k::dp4a_u8s8;
using vx::kern::fitq_k::fitq_smem_d;
using vx::kern::fitq_k::quant_act128_in_reg;
using vx::kern::fitq_k::stage_fitq_bytes_warp;

template <int FTYPE, bool SINGLE_TOK, int NC_MAX, int ROWS_PER_W>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4)
k_hopper_fitq_hc3_gu_sm90(
    const unsigned long long* CX_PDL_RESTRICT grp_ptr,
    const int* CX_PDL_RESTRICT grp_start,
    const int* CX_PDL_RESTRICT n_groups_ptr,
    const int* CX_PDL_RESTRICT ent_tok,
    const FitqAct128* CX_PDL_RESTRICT xq,
    int64_t up_off,
    int64_t gu_row,
    int n_ff,
    int n_embd,
    float* __restrict__ hbuf_entries) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWords = (4 * BB + 12) >> 2;

  __shared__ uint32_t sm_wg[4][kSmWords];
  __shared__ uint32_t sm_wu[4][kSmWords];

  vx::arch::hopper::pdl_wait();

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  const int e0 = (g < ng) ? grp_start[g] : 0;
  const int e1 = (g < ng) ? grp_start[g + 1] : 0;
  if (g < ng && e1 > e0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;   // 0..3 (4 FITQ blocks in parallel per warp)
  const int sub = lane & 7;   // 0..7 (16 weights per lane)
  const int nb = n_embd >> 7;
  const int j_base = static_cast<int>(blockIdx.x) * (4 * ROWS_PER_W) + warp * ROWS_PER_W;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

  for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(NC_MAX, e1 - ec);
    if constexpr (SINGLE_TOK) {
      const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
#pragma unroll
      for (int rw = 0; rw < ROWS_PER_W; ++rw) {
        const int j = j_base + rw;
        if (j >= n_ff) break;
        const uint8_t* wg_row = base + static_cast<int64_t>(j) * gu_row;
        const uint8_t* wu_row = wg_row + up_off;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lg = stage_fitq_bytes_warp<true>(wg_row + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_wg[warp]);
          const int lu = stage_fitq_bytes_warp<true>(wu_row + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_wu[warp]);
          __syncwarp();
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig = 0, iu = 0;
          const FitqAct128* ax = nullptr;
          if (bi < rem) {
            const int bg_off = lg + bi * BB;
            const int bu_off = lu + bi * BB;
            sc_g = fitq_smem_d(sm_wg[warp], bg_off >> 2, (bg_off & 2) != 0);
            sc_u = fitq_smem_d(sm_wu[warp], bu_off >> 2, (bu_off & 2) != 0);
            uint32_t qg[4], qu[4];
            decode_4steps_smem<FTYPE>(sm_wg[warp], bg_off >> 2, (bg_off & 2) != 0, sub, qg);
            decode_4steps_smem<FTYPE>(sm_wu[warp], bu_off >> 2, (bu_off & 2) != 0, sub, qu);
            ax = xq0 + (b0 + bi);
            const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
            ig = dp4a_u8s8(qg[0], xq4.x, ig);
            ig = dp4a_u8s8(qg[1], xq4.y, ig);
            ig = dp4a_u8s8(qg[2], xq4.z, ig);
            ig = dp4a_u8s8(qg[3], xq4.w, ig);
            iu = dp4a_u8s8(qu[0], xq4.x, iu);
            iu = dp4a_u8s8(qu[1], xq4.y, iu);
            iu = dp4a_u8s8(qu[2], xq4.z, iu);
            iu = dp4a_u8s8(qu[3], xq4.w, iu);
          }
          __syncwarp();
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 4);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 4);
          float vg = 0.0f, vu = 0.0f;
          if (bi < rem && sub == 0) {
            const float sa = __ldg(&ax->sum_a);
            const float sx = __ldg(&ax->scale);
            vg = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(ig)) * (sc_g * sx);
            vu = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(iu)) * (sc_u * sx);
          }
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 8);
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 16);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 8);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 16);
          acc_g += vg;
          acc_u += vu;
        }
        if (lane == 0) {
          hbuf_entries[static_cast<int64_t>(ec) * n_ff + j] = vx::kern::silu_f(acc_g) * acc_u;
        }
      }
    } else {
      int toks[NC_MAX];
#pragma unroll
      for (int c = 0; c < NC_MAX; ++c) {
        toks[c] = (c < nc) ? ent_tok[ec + c] : 0;
      }
#pragma unroll 1
      for (int rw = 0; rw < ROWS_PER_W; ++rw) {
        const int j = j_base + rw;
        if (j >= n_ff) break;
        const uint8_t* wg_row = base + static_cast<int64_t>(j) * gu_row;
        const uint8_t* wu_row = wg_row + up_off;
        float acc_g[NC_MAX], acc_u[NC_MAX];
#pragma unroll
        for (int c = 0; c < NC_MAX; ++c) {
          acc_g[c] = 0.0f;
          acc_u[c] = 0.0f;
        }
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lg = stage_fitq_bytes_warp<true>(wg_row + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_wg[warp]);
          const int lu = stage_fitq_bytes_warp<true>(wu_row + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_wu[warp]);
          __syncwarp();
          float sc_g = 0.0f, sc_u = 0.0f;
          uint32_t qg[4] = {0u, 0u, 0u, 0u};
          uint32_t qu[4] = {0u, 0u, 0u, 0u};
          if (bi < rem) {
            const int bg_off = lg + bi * BB;
            const int bu_off = lu + bi * BB;
            sc_g = fitq_smem_d(sm_wg[warp], bg_off >> 2, (bg_off & 2) != 0);
            sc_u = fitq_smem_d(sm_wu[warp], bu_off >> 2, (bu_off & 2) != 0);
            decode_4steps_smem<FTYPE>(sm_wg[warp], bg_off >> 2, (bg_off & 2) != 0, sub, qg);
            decode_4steps_smem<FTYPE>(sm_wu[warp], bu_off >> 2, (bu_off & 2) != 0, sub, qu);
          }
          __syncwarp();
#pragma unroll
          for (int c = 0; c < NC_MAX; ++c) {
            if (c < nc) {
              int32_t sg = 0, su = 0;
              const FitqAct128* ax = nullptr;
              if (bi < rem) {
                ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                sg = dp4a_u8s8(qg[0], xq4.x, 0);
                sg = dp4a_u8s8(qg[1], xq4.y, sg);
                sg = dp4a_u8s8(qg[2], xq4.z, sg);
                sg = dp4a_u8s8(qg[3], xq4.w, sg);
                su = dp4a_u8s8(qu[0], xq4.x, 0);
                su = dp4a_u8s8(qu[1], xq4.y, su);
                su = dp4a_u8s8(qu[2], xq4.z, su);
                su = dp4a_u8s8(qu[3], xq4.w, su);
              }
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 1);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 2);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 4);
              float vg = 0.0f, vu = 0.0f;
              if (bi < rem && sub == 0) {
                const float sa = __ldg(&ax->sum_a);
                const float sx = __ldg(&ax->scale);
                vg = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(sg)) * (sc_g * sx);
                vu = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(su)) * (sc_u * sx);
              }
              vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 8);
              vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 16);
              vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 8);
              vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 16);
              acc_g[c] += vg;
              acc_u[c] += vu;
            }
          }
        }
        if (lane == 0) {
#pragma unroll
          for (int c = 0; c < NC_MAX; ++c) {
            if (c < nc) {
              hbuf_entries[static_cast<int64_t>(ec + c) * n_ff + j] = vx::kern::silu_f(acc_g[c]) * acc_u[c];
            }
          }
        }
      }
    }
  }
  }

  vx::arch::hopper::pdl_launch_dependents();
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_tok;
  (void)xq; (void)up_off; (void)gu_row; (void)n_ff; (void)n_embd; (void)hbuf_entries;
#endif
}

// Fused L2-to-SMEM FWHT128+INT8 quant + FITQ-128 Down projection (ZERO hq HBM traffic, ZERO global atomics!)
template <int FTYPE, bool SINGLE_TOK, int NC_MAX, int ROWS_PER_W>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4)
k_hopper_fitq_hc3_down_sm90(
    const unsigned long long* CX_PDL_RESTRICT grp_ptr,
    const int* CX_PDL_RESTRICT grp_start,
    const int* CX_PDL_RESTRICT n_groups_ptr,
    const int* CX_PDL_RESTRICT ent_dst,
    const float* CX_PDL_RESTRICT hbuf_entries,
    int64_t down_off,
    int64_t d_row,
    int n_ff,
    int n_embd,
    float* __restrict__ dbuf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWords = (4 * BB + 12) >> 2;
  constexpr int kMaxNbFf = 8;  // supports n_ff <= 1024 (Qwen4-35B n_ff=512 -> nb_ff=4)

  __shared__ uint32_t sm_w[4][kSmWords];
  __shared__ FitqAct128 sm_hq[SINGLE_TOK ? 1 : NC_MAX][kMaxNbFf];

  vx::arch::hopper::pdl_wait();

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  const int e0 = (g < ng) ? grp_start[g] : 0;
  const int e1 = (g < ng) ? grp_start[g + 1] : 0;
  if (g < ng && e1 > e0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb_ff = n_ff >> 7;
  const int o_base = static_cast<int>(blockIdx.x) * (4 * ROWS_PER_W) + warp * ROWS_PER_W;
  const uint8_t* base_dn = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;

  for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(NC_MAX, e1 - ec);

    // 1) In-prologue L2-hot hbuf_entries -> SMEM FitqAct128 (4 warps quantize 4 blocks in parallel!)
    const int total_blks = nc * nb_ff;
    for (int blk_i = warp; blk_i < total_blks; blk_i += 4) {
      const int c = blk_i / nb_ff;
      const int b = blk_i - c * nb_ff;
      const float* hr = hbuf_entries + static_cast<int64_t>(ec + c) * n_ff + (b << 7);
      const float4 hv = *reinterpret_cast<const float4*>(hr + (lane << 2));
      quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, &sm_hq[c][b]);
    }
    __syncthreads();

    // 2) Stream Down weights with ld.global.cs.nc.u32 and dot against SMEM sm_hq
    if constexpr (SINGLE_TOK) {
      const int dst_slot = ent_dst[ec];
#pragma unroll
      for (int rw = 0; rw < ROWS_PER_W; ++rw) {
        const int o = o_base + rw;
        if (o >= n_embd) break;
        const uint8_t* wrow = base_dn + static_cast<int64_t>(o) * d_row;
        float acc = 0.0f;
        for (int b0 = 0; b0 < nb_ff; b0 += 4) {
          const int rem = min(4, nb_ff - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t isum = 0;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            sc = fitq_smem_d(sm_w[warp], boff >> 2, (boff & 2) != 0);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], boff >> 2, (boff & 2) != 0, sub, q);
            const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[0][b0 + bi].qs)[sub];
            isum = dp4a_u8s8(q[0], hq4.x, isum);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
          }
          __syncwarp();
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = 0.0f;
          if (bi < rem && sub == 0) {
            const FitqAct128& ah = sm_hq[0][b0 + bi];
            v = __fmaf_rn(-Tr::kCentre, ah.sum_a, static_cast<float>(isum)) * (sc * ah.scale);
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc += v;
        }
        if (lane == 0) {
          dbuf[static_cast<int64_t>(dst_slot) * n_embd + o] = acc;
        }
      }
    } else {
      int dsts[NC_MAX];
#pragma unroll
      for (int c = 0; c < NC_MAX; ++c) {
        dsts[c] = (c < nc) ? ent_dst[ec + c] : 0;
      }
#pragma unroll
      for (int rw = 0; rw < ROWS_PER_W; ++rw) {
        const int o = o_base + rw;
        if (o >= n_embd) break;
        const uint8_t* wrow = base_dn + static_cast<int64_t>(o) * d_row;
        float acc[NC_MAX];
#pragma unroll
        for (int c = 0; c < NC_MAX; ++c) acc[c] = 0.0f;
        for (int b0 = 0; b0 < nb_ff; b0 += 4) {
          const int rem = min(4, nb_ff - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t idot[NC_MAX];
#pragma unroll
          for (int c = 0; c < NC_MAX; ++c) idot[c] = 0;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            sc = fitq_smem_d(sm_w[warp], boff >> 2, (boff & 2) != 0);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], boff >> 2, (boff & 2) != 0, sub, q);
#pragma unroll
            for (int c = 0; c < NC_MAX; ++c) {
              if (c < nc) {
                const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[c][b0 + bi].qs)[sub];
                int32_t isum = dp4a_u8s8(q[0], hq4.x, 0);
                isum = dp4a_u8s8(q[1], hq4.y, isum);
                isum = dp4a_u8s8(q[2], hq4.z, isum);
                idot[c] = dp4a_u8s8(q[3], hq4.w, isum);
              }
            }
          }
          __syncwarp();
#pragma unroll
          for (int c = 0; c < NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = 0.0f;
              if (bi < rem && sub == 0) {
                const FitqAct128& ah = sm_hq[c][b0 + bi];
                v = __fmaf_rn(-Tr::kCentre, ah.sum_a, static_cast<float>(isum)) * (sc * ah.scale);
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc[c] += v;
            }
          }
        }
        if (lane == 0) {
#pragma unroll
          for (int c = 0; c < NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(dsts[c]) * n_embd + o] = acc[c];
          }
        }
      }
    }
    if (!SINGLE_TOK && (ec + nc < e1)) __syncthreads();
  }
  }

  vx::arch::hopper::pdl_launch_dependents();
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_dst;
  (void)hbuf_entries; (void)down_off; (void)d_row; (void)n_ff; (void)n_embd; (void)dbuf;
#endif
}

inline bool hopper_fitq_hc3_enabled() {
  static const bool env_on = [] {
    const char* s = std::getenv("VX_HOPPER_FITQ_HC3");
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

template <int FTYPE>
inline void launch_gu_fmt(
    int R, int max_groups, cudaStream_t s, bool pdl,
    const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr,
    const int* ent_tok, const FitqAct128* xq, int64_t up_off, int64_t gu_row,
    int n_ff, int n_embd, float* hbuf_entries) {
  if (R <= 1) {
    const dim3 g(static_cast<unsigned>((n_ff + 7) / 8), static_cast<unsigned>(max_groups));
    (void)vx::arch::hopper::launch_kernel_pdl(
        k_hopper_fitq_hc3_gu_sm90<FTYPE, true, 1, 2>, g, dim3(128u), 0u, s, pdl,
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
  } else {
    const dim3 g(static_cast<unsigned>((n_ff + 15) / 16), static_cast<unsigned>(max_groups));
    (void)vx::arch::hopper::launch_kernel_pdl(
        k_hopper_fitq_hc3_gu_sm90<FTYPE, false, 8, 4>, g, dim3(128u), 0u, s, pdl,
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
  }
}

template <int FTYPE>
inline void launch_dn_fmt(
    int R, int max_groups, cudaStream_t s, bool pdl,
    const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr,
    const int* ent_dst, const float* hbuf_entries, int64_t down_off, int64_t d_row,
    int n_ff, int n_embd, float* dbuf) {
  const dim3 g(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
  if (R <= 1) {
    (void)vx::arch::hopper::launch_kernel_pdl(
        k_hopper_fitq_hc3_down_sm90<FTYPE, true, 1, 4>, g, dim3(128u), 0u, s, pdl,
        grp_ptr, grp_start, n_groups_ptr, ent_dst, hbuf_entries, down_off, d_row, n_ff, n_embd, dbuf);
  } else {
    (void)vx::arch::hopper::launch_kernel_pdl(
        k_hopper_fitq_hc3_down_sm90<FTYPE, false, 8, 4>, g, dim3(128u), 0u, s, pdl,
        grp_ptr, grp_start, n_groups_ptr, ent_dst, hbuf_entries, down_off, d_row, n_ff, n_embd, dbuf);
  }
}

inline bool try_launch_hopper_fitq_hc3(
    int gu_type, int down_type, int R, int cells,
    int64_t slab_gu, int64_t down_row, const vx::kern::Dims& d,
    float* hbuf, float* dbuf, const vx::kern::hc3::Scratch& sc,
    cudaStream_t s, bool skip_prep, const void* xq_override,
    const float* direct_ybuf, bool allow_fused_gu_swiglu) {
  if (!skip_prep || !allow_fused_gu_swiglu || direct_ybuf != nullptr) return false;
  if (!hopper_fitq_hc3_enabled()) return false;
  if (!sc.groups || !sc.xq || !hbuf || !dbuf) return false;
  if (R < 1 || R > 16 || cells <= 0) return false;
  if (d.ff <= 0 || d.ff > 1024 || (d.ff & 127) != 0) return false;
  if (d.H <= 0 || (d.H & 127) != 0) return false;
  if (!quant::fitq::is_fitq(gu_type) || !quant::fitq::is_fitq(down_type)) return false;

  const int64_t gu_row = slab_gu / d.ff;
  if (gu_row <= 0 || slab_gu != static_cast<int64_t>(d.ff) * gu_row) return false;

  const int max_groups = std::min(cells, std::max(1, d.n_expert));
  const FitqAct128* xq = xq_override ? static_cast<const FitqAct128*>(xq_override)
                                     : reinterpret_cast<const FitqAct128*>(sc.xq);
  const auto* G = sc.groups;
  const bool pdl = vx::arch::hopper::hopper_pdl_enabled();

  switch (gu_type) {
    case quant::fitq::kFITQ_T2:   launch_gu_fmt<quant::fitq::kFITQ_T2>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab_gu, gu_row, d.ff, d.H, hbuf); break;
    case quant::fitq::kFITQ_T2P5: launch_gu_fmt<quant::fitq::kFITQ_T2P5>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab_gu, gu_row, d.ff, d.H, hbuf); break;
    case quant::fitq::kFITQ_T3:   launch_gu_fmt<quant::fitq::kFITQ_T3>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab_gu, gu_row, d.ff, d.H, hbuf); break;
    case quant::fitq::kFITQ_T3P5: launch_gu_fmt<quant::fitq::kFITQ_T3P5>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab_gu, gu_row, d.ff, d.H, hbuf); break;
    case quant::fitq::kFITQ_T4:   launch_gu_fmt<quant::fitq::kFITQ_T4>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab_gu, gu_row, d.ff, d.H, hbuf); break;
    case quant::fitq::kFITQ_T5:   launch_gu_fmt<quant::fitq::kFITQ_T5>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, xq, slab_gu, gu_row, d.ff, d.H, hbuf); break;
    default: return false;
  }

  switch (down_type) {
    case quant::fitq::kFITQ_T2:   launch_dn_fmt<quant::fitq::kFITQ_T2>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab_gu, down_row, d.ff, d.H, dbuf); break;
    case quant::fitq::kFITQ_T2P5: launch_dn_fmt<quant::fitq::kFITQ_T2P5>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab_gu, down_row, d.ff, d.H, dbuf); break;
    case quant::fitq::kFITQ_T3:   launch_dn_fmt<quant::fitq::kFITQ_T3>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab_gu, down_row, d.ff, d.H, dbuf); break;
    case quant::fitq::kFITQ_T3P5: launch_dn_fmt<quant::fitq::kFITQ_T3P5>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab_gu, down_row, d.ff, d.H, dbuf); break;
    case quant::fitq::kFITQ_T4:   launch_dn_fmt<quant::fitq::kFITQ_T4>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab_gu, down_row, d.ff, d.H, dbuf); break;
    case quant::fitq::kFITQ_T5:   launch_dn_fmt<quant::fitq::kFITQ_T5>(R, max_groups, s, pdl, G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab_gu, down_row, d.ff, d.H, dbuf); break;
    default: return false;
  }

  return true;
}

}  // namespace vx::gpu::hopper_fitq_hc3

#endif  // defined(CX_ARCH_PACK_HOPPER)
