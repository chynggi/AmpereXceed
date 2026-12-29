#pragma once
// SPDX-License-Identifier: MIT
// src/prefill/pf_hopper_qsa_sm90.cuh
// Native Hopper (sm_90a) 2-Warpgroup Warp-Specialized FP16 WGMMA (`m64n64k16.f32.f16.f16`, 923 TFLOPS)
// Prefill QSA Attention Engine (`HD = 256`, ALL 5 KV modes `F16 / Int8 / Q4 / K16V8 / K8V4`, VRAM + RAM hybrid):
//   1. Exact Br-Way Sorted-Union Sparse QSA (`Br = 8` for G=8 -> 64/64 = 100% WGMMA M-fill, `Bc = 64`):
//      - 4x less KV HBM reads vs Ampere Br=2 (`Bc=32`) sparse QSA, zero approximation (exact deduplicated sorted union).
//      - 2-WG Warp Specialization (`WG1` Producer 40 regs merges sorted union + loads K/V into 128B-swizzled SMEM
//        100% overlapped with `WG0` Consumer 216 regs executing 16x Q*K^T SS-WGMMA + Online Softmax + 16x P*V RS-WGMMA!).
//      - ~99 KiB dynamic SMEM + 32,768 regs/CTA -> 2 CTAs/SM on H100 (227 KiB SMEM / 65,536 regs).
//   2. Dense Causal FlashAttention-3 (`Br = 64, Bc = 64, HD = 256`):
//      - Reverse causal Q-tile scheduling, same 2-WG 99 KiB SMEM pipeline (2 CTAs/SM).
//   - Strict 0 B spills (`STL=0`), 0 C7514, 0 C7518; gated by `VX_HOPPER_PF_QSA_WGMMA=0/1` (default 1 on sm_90).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "arch/ampere/pf_attn_gdn_sm86.h"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "gpu/arch_policy.cuh"
#include "kern/kcommon.cuh"
#include "kern/kv_q4.cuh"
#include "kern/kv_q8.cuh"

#if defined(CX_ARCH_PACK_HOPPER)

namespace vx::prefill::hopper_qsa {

using vx::arch::ampere_pf_attn_sm86::QsaSm86Params;

struct alignas(1024) HopQsaSparseSmem {
  alignas(1024) __half Q[4][64 * 64];   // 32,768 B (128B swizzled, 64 Q-rows x 256 HD)
  alignas(1024) __half K[4][64 * 64];   // 32,768 B (128B swizzled, 64 K-toks x 256 HD)
  alignas(1024) __half V[4][64 * 64];   // 32,768 B (128B swizzled, 64 V-toks x 256 HD)
  alignas(16)   float    qdown[64];     //    256 B
  alignas(16)   int32_t  u_tok[64];     //    256 B
  alignas(16)   int64_t  row_enc[64];   //    512 B (precomputed KV offsets in SMEM -> 0 spills in WG1!)
  alignas(8)    uint64_t u_mask[2][8];  //    128 B (double-buffered exact 64-bit union mask per row)
  alignas(8)    int32_t  u_cnt[2];      //      8 B
  alignas(16)   int32_t  run_beg[8];    //     32 B
  alignas(16)   int32_t  run_end[8];    //     32 B
  int32_t                n_runs;
  alignas(8)    uint64_t k_bar;
  alignas(8)    uint64_t v_bar;
  alignas(8)    uint64_t k_empty;
  alignas(8)    uint64_t v_empty;
};

struct alignas(1024) HopQsaDenseSmem {
  alignas(1024) __half Q[4][64 * 64];   // 32,768 B
  alignas(1024) __half K[4][64 * 64];   // 32,768 B
  alignas(1024) __half V[4][64 * 64];   // 32,768 B
  alignas(16)   float    qdown[64];     //    256 B
  alignas(16)   int32_t  pos[64];       //    256 B
  alignas(16)   int64_t  row_enc[64];   //    512 B (precomputed KV offsets in SMEM -> 0 spills in WG1!)
  alignas(16)   int32_t  run_beg[64];   //    256 B
  alignas(16)   int32_t  run_end[64];   //    256 B
  int32_t                n_runs;
  alignas(8)    uint64_t k_bar;
  alignas(8)    uint64_t v_bar;
  alignas(8)    uint64_t k_empty;
  alignas(8)    uint64_t v_empty;
};

#if VX_ARCH_HAS_HOPPER_WGMMA

__device__ __forceinline__ uint32_t hqsa_h2u(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ int hqsa_page_of(int32_t e) {
  return static_cast<int>(vx::exec::kv_slot(static_cast<uint32_t>(e)));
}

__device__ __forceinline__ int64_t hqsa_kv_base_off(const QsaSm86Params& qp, int j) {
  const int64_t np = qp.n_vram_pages > 0 ? qp.n_vram_pages : qp.n_pages_total;
  return (((static_cast<int64_t>(qp.ql) * np) * qp.page) * qp.kv_heads + j) * qp.hd;
}
__device__ __forceinline__ int64_t hqsa_kv_base_off_ram(const QsaSm86Params& qp, int j) {
  return (((static_cast<int64_t>(qp.ql) * qp.n_ram_pages) * qp.page) * qp.kv_heads + j) * qp.hd;
}
__device__ __forceinline__ long long hqsa_kv_row_enc(const QsaSm86Params& qp, int page_id, int rem, int64_t sstep) {
  const int np_v = qp.n_vram_pages > 0 ? qp.n_vram_pages : qp.n_pages_total;
  if (qp.k_ram != nullptr && qp.n_ram_pages > 0 && page_id >= np_v) {
    return ~(static_cast<long long>((page_id - np_v) * qp.page + rem) * static_cast<long long>(sstep));
  }
  return static_cast<long long>(page_id * qp.page + rem) * static_cast<long long>(sstep);
}

__device__ __forceinline__ uint4 hqsa_ld_u4_cs(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

template <vx::KvMode KM, bool IS_V>
__device__ __forceinline__ uint4 hqsa_load_kv_half8(
    const QsaSm86Params& qp, bool has_ram, int j, int64_t base_off, long long row_enc, int col) {
  constexpr bool cur_i8 = IS_V ? (KM == vx::KvMode::Int8 || KM == vx::KvMode::K16V8)
                               : (KM == vx::KvMode::Int8 || KM == vx::KvMode::K8V4);
  constexpr bool cur_q4 = IS_V ? (KM == vx::KvMode::Q4 || KM == vx::KvMode::K8V4)
                               : (KM == vx::KvMode::Q4);
  const bool is_ram = has_ram && (row_enc < 0);
  const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_enc) : static_cast<int64_t>(row_enc);
  const int64_t bo = is_ram ? hqsa_kv_base_off_ram(qp, j) : base_off;
  const int64_t e0 = bo + rb_dec + col;
  if constexpr (cur_i8) {
    const int8_t* src = static_cast<const int8_t*>(
        IS_V ? (is_ram ? qp.v_ram : qp.v) : (is_ram ? qp.k_ram : qp.k));
    const __half* sc = IS_V ? (is_ram ? qp.v_scale_ram : qp.v_scale)
                            : (is_ram ? qp.k_scale_ram : qp.k_scale);
    return vx::kern::kvq8_half8(src, sc, e0);
  } else if constexpr (cur_q4) {
    const uint8_t* src = static_cast<const uint8_t*>(
        IS_V ? (is_ram ? qp.v_ram : qp.v) : (is_ram ? qp.k_ram : qp.k));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(
        IS_V ? (is_ram ? qp.v_scale_ram : qp.v_scale) : (is_ram ? qp.k_scale_ram : qp.k_scale));
    return vx::kern::kvq4_half8(src, sc, e0);
  } else {
    const __half* src = static_cast<const __half*>(
        IS_V ? (is_ram ? qp.v_ram : qp.v) : (is_ram ? qp.k_ram : qp.k)) + e0;
    return hqsa_ld_u4_cs(src);
  }
}

// =================================================================================================
// 1. Exact Br-Way Sorted-Union Sparse QSA Attention (`Bc = 64`, `HD = 256`, 2-WG Warp-Specialized WGMMA)
// =================================================================================================
template <int G, int BR, vx::KvMode KM>
__global__ void __launch_bounds__(256, 1) k_hopper_qsa_sparse_wgmma_sm90(QsaSm86Params qp, int n_rows_arg) {
  static_assert(BR >= 1 && BR <= 8 && (BR * G) <= 64, "BR * G must fit 64 WGMMA Q-rows");
  constexpr int kHD = 256;
  constexpr int kBC = 64;
  constexpr float kNegInf = -1e30f;

  extern __shared__ uint8_t raw_smem[];
  HopQsaSparseSmem& sm = *reinterpret_cast<HopQsaSparseSmem*>(raw_smem);

  const int n_rows = (n_rows_arg > 0) ? n_rows_arg : qp.hdr->n_rows;
  const int base_r = static_cast<int>(blockIdx.x) * BR;
  if (base_r >= n_rows) return;
  const int br_here = min(BR, n_rows - base_r);

  const int j = static_cast<int>(blockIdx.y);
  const int h0 = j * G;
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int warp_all = tid >> 5;                  // 0..7
  const int lane_all = tid & 31;                  // 0..31

  // 1) All 256 threads cooperatively load & overflow-proof-scale Q[0..BR*G-1, 0..255] into 128B-swizzled sm.Q
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(kHD));
  const int total_q = br_here * G;
  for (int qr_idx = warp_all; qr_idx < 64; qr_idx += 8) {
    float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float qm = 0.f;
    if (qr_idx < total_q) {
      const int loc_r = qr_idx / G;
      const int loc_h = qr_idx - loc_r * G;
      const float* qp_row = qp.q + (static_cast<int64_t>(base_r + loc_r) * qp.q_heads + (h0 + loc_h)) * kHD +
                            lane_all * 8;
      const float4 v0 = *reinterpret_cast<const float4*>(qp_row);
      const float4 v1 = *reinterpret_cast<const float4*>(qp_row + 4);
      qv[0] = v0.x; qv[1] = v0.y; qv[2] = v0.z; qv[3] = v0.w;
      qv[4] = v1.x; qv[5] = v1.y; qv[6] = v1.z; qv[7] = v1.w;
#pragma unroll
      for (int e = 0; e < 8; ++e) qm = fmaxf(qm, fabsf(qv[e]));
    }
    qm = vx::kern::warp_max_pos_f32(qm);
    int qe = 0, shift = 0;
    if (qm > 0.f && isfinite(qm)) {
      frexpf(qm, &qe);
      shift = min(100, max(-114, 0 - qe));
    }
    const float qup = ldexpf(1.f, shift);
    if (lane_all == 0) sm.qdown[qr_idx] = ldexpf(scale_log2, -shift);
    const int sl = lane_all >> 3;                          // 0..3 (which 64-elem slice of HD=256)
    const uint32_t col_b = static_cast<uint32_t>((lane_all & 7) << 4);
    const uint4 qh4 = make_uint4(
        hqsa_h2u(__floats2half2_rn(qv[0] * qup, qv[1] * qup)),
        hqsa_h2u(__floats2half2_rn(qv[2] * qup, qv[3] * qup)),
        hqsa_h2u(__floats2half2_rn(qv[4] * qup, qv[5] * qup)),
        hqsa_h2u(__floats2half2_rn(qv[6] * qup, qv[7] * qup)));
    *reinterpret_cast<uint4*>(
        reinterpret_cast<uint8_t*>(sm.Q[sl]) +
        vx::arch::hopper::gmma_sw128_2d_byte_offset(static_cast<uint32_t>(qr_idx), col_b)) = qh4;
  }

  // 2) Partition [0, br_here) into contiguous same-request runs + init mbarriers
  if (tid == 0) {
    int nr = 0;
    int s_i = 0;
    while (s_i < br_here) {
      const int req0 = qp.rows[base_r + s_i].req;
      int e_i = s_i + 1;
      while (e_i < br_here && qp.rows[base_r + e_i].req == req0) ++e_i;
      sm.run_beg[nr] = s_i;
      sm.run_end[nr] = e_i;
      ++nr;
      s_i = e_i;
    }
    sm.n_runs = nr;
    vx::arch::hopper::mbarrier_init(&sm.k_bar, 128u);
    vx::arch::hopper::mbarrier_init(&sm.v_bar, 128u);
    vx::arch::hopper::mbarrier_init(&sm.k_empty, 128u);
    vx::arch::hopper::mbarrier_init(&sm.v_empty, 128u);
  }
  vx::arch::hopper::fence_proxy_async_shared_cta();
  __syncthreads();

  const int wg = tid >> 7;        // 0 = Consumer, 1 = Producer
  const int wtid = tid & 127;
  const int n_runs = sm.n_runs;

  // ===============================================================================================
  // WG1: KV Producer + Exact Br-Way Sorted-Union Merger (56 regs/thread -> 0 B spills, 2 CTAs/SM!)
  // ===============================================================================================
  if (wg == 1) {
    vx::arch::hopper::warpgroup_reg_dealloc<56>();

    const bool has_ram = (qp.k_ram != nullptr);
    // Bit-packed producer state (bit0: k_emp_phase, bit1: v_emp_phase, bit2: k_in_flight, bit3: v_in_flight)
    uint32_t st = 0u;
    int global_iter = 0;

    for (int run = 0; run < n_runs; ++run) {
      const int rb = sm.run_beg[run];
      const int re = sm.run_end[run];
      const int run_len = re - rb;
      const vx::exec::RequestSlot rs = qp.slots[qp.rows[base_r + rb].req];
      const int32_t* bt = qp.block_table + rs.kv_table + qp.ql * qp.bt_stride;

      constexpr int kInf = 0x7fffffff;
      int p_cur = 0;
      int n_cur = 0;
      const int32_t* tok_ptr = nullptr;
      int cur_tok = kInf;
      if (wtid < BR && wtid < run_len) {
        const int r_glob = base_r + rb + wtid;
        n_cur = qp.n_sel[r_glob];
        tok_ptr = qp.sel + static_cast<int64_t>(r_glob) * qp.sel_stride;
        cur_tok = (n_cur > 0) ? __ldg(tok_ptr) : kInf;
      }

      for (;;) {
        const int slot = global_iter & 1;
        if (st & 4u) {
          vx::arch::hopper::mbarrier_wait_parity(&sm.k_empty, st & 1u);
          st = (st ^ 1u) & ~4u;
        }

        if (wtid < 32) {
          uint64_t my_mask = 0ull;
          int cnt = 0;
          for (int step = 0; step < kBC; ++step) {
            int mn = cur_tok;
            if constexpr (BR >= 2) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
            if constexpr (BR >= 4) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
            if constexpr (BR >= 8) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, 4));
            // Broadcast lane 0's reduced minimum to all 32 lanes BEFORE the loop-exit branch:
            // lanes [BR..31] hold cur_tok=kInf and would otherwise break at step=0 and park at
            // `bar.sync 1, 128` while lanes [0..BR-1] loop to step=1 and deadlock at shfl.sync(0xffffffff).
            mn = __shfl_sync(0xffffffffu, mn, 0);
            if (mn == kInf) break;
            if (wtid == 0) sm.u_tok[step] = mn;
            if (wtid < BR && cur_tok == mn) {
              my_mask |= (1ull << step);
              ++p_cur;
              cur_tok = (p_cur < n_cur) ? __ldg(tok_ptr + p_cur) : kInf;
            }
            ++cnt;
          }
          if (wtid < BR) sm.u_mask[slot][wtid] = my_mask;
          if (wtid == 0) sm.u_cnt[slot] = cnt;
        }
        asm volatile("bar.sync 1, 128;\n" ::: "memory");

        const int cnt = sm.u_cnt[slot];
        if (cnt <= 0) {
          vx::arch::hopper::fence_proxy_async_shared_cta();
          vx::arch::hopper::mbarrier_arrive(&sm.k_bar);
          st |= 4u;
          ++global_iter;
          break;
        }

        // Compute all 64 KV row offsets ONCE into SMEM (64 threads in parallel, 0 live regs across K/V loops!)
        if (wtid < 64) {
          long long renc = 0;
          if (wtid < cnt) {
            const int ti = sm.u_tok[wtid];
            const int pmask = qp.page - 1;
            const bool p2 = (qp.page > 0) && ((qp.page & pmask) == 0);
            const int pg = p2 ? (ti >> (__ffs(qp.page) - 1)) : (ti / qp.page);
            const int rem = p2 ? (ti & pmask) : (ti % qp.page);
            const int page_id = hqsa_page_of(bt[pg]);
            const int64_t sstep = static_cast<int64_t>(qp.kv_heads) * kHD;
            renc = has_ram ? hqsa_kv_row_enc(qp, page_id, rem, sstep)
                           : (static_cast<long long>(page_id * qp.page + rem) * static_cast<long long>(sstep));
          }
          sm.row_enc[wtid] = static_cast<int64_t>(renc);
        }
        asm volatile("bar.sync 1, 128;\n" ::: "memory");

        // Load K[0..cnt-1, 0..255] -> 128B-swizzled sm.K[0..3] (#pragma unroll 1 prevents reg-hoist spill!)
        {
          const int64_t base_off = hqsa_kv_base_off(qp, j);
          const int r_base = wtid >> 4;
          const int c8 = wtid & 15;
          const int sl0 = c8 >> 3;
          const int sl1 = sl0 + 2;
          const int col0 = c8 << 3;
          const uint32_t col_b = static_cast<uint32_t>((c8 & 7) << 4);
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
          for (int u = 0; u < 8; ++u) {
            const int k_row = r_base + (u << 3);
            const uint32_t sw_b = vx::arch::hopper::gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_b);
            const bool ok = (k_row < cnt);
            const long long renc = ok ? static_cast<long long>(sm.row_enc[k_row]) : 0ll;
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.K[sl0]) + sw_b) =
                ok ? hqsa_load_kv_half8<KM, false>(qp, has_ram, j, base_off, renc, col0) : z4;
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.K[sl1]) + sw_b) =
                ok ? hqsa_load_kv_half8<KM, false>(qp, has_ram, j, base_off, renc, col0 + 128) : z4;
          }
        }
        vx::arch::hopper::fence_proxy_async_shared_cta();
        vx::arch::hopper::mbarrier_arrive(&sm.k_bar);
        st |= 4u;

        if (st & 8u) {
          vx::arch::hopper::mbarrier_wait_parity(&sm.v_empty, (st >> 1) & 1u);
          st = (st ^ 2u) & ~8u;
        }

        // Load V[0..cnt-1, 0..255] -> 128B-swizzled sm.V[0..3]
        {
          const int64_t base_off = hqsa_kv_base_off(qp, j);
          const int r_base = wtid >> 4;
          const int c8 = wtid & 15;
          const int sl0 = c8 >> 3;
          const int sl1 = sl0 + 2;
          const int col0 = c8 << 3;
          const uint32_t col_b = static_cast<uint32_t>((c8 & 7) << 4);
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
          for (int u = 0; u < 8; ++u) {
            const int k_row = r_base + (u << 3);
            const uint32_t sw_b = vx::arch::hopper::gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_b);
            const bool ok = (k_row < cnt);
            const long long renc = ok ? static_cast<long long>(sm.row_enc[k_row]) : 0ll;
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.V[sl0]) + sw_b) =
                ok ? hqsa_load_kv_half8<KM, true>(qp, has_ram, j, base_off, renc, col0) : z4;
            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.V[sl1]) + sw_b) =
                ok ? hqsa_load_kv_half8<KM, true>(qp, has_ram, j, base_off, renc, col0 + 128) : z4;
          }
        }
        vx::arch::hopper::fence_proxy_async_shared_cta();
        vx::arch::hopper::mbarrier_arrive(&sm.v_bar);
        st |= 8u;
        ++global_iter;
      }
    }
    return;
  }

  // ===============================================================================================
  // WG0: WGMMA Consumer (200 regs/thread -> 128*(200+56)=32,768 regs/CTA = 2 CTAs/SM, 0 B spills!)
  // ===============================================================================================
  vx::arch::hopper::warpgroup_reg_alloc<200>();

  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  uint32_t k_phase = 0u;
  uint32_t v_phase = 0u;
  int global_iter = 0;

  for (int run = 0; run < n_runs; ++run) {
    const int um0_idx = ((r0 / G) >= sm.run_beg[run] && (r0 / G) < sm.run_end[run]) ? ((r0 / G) - sm.run_beg[run]) : -1;
    const int um1_idx = ((r1 / G) >= sm.run_beg[run] && (r1 / G) < sm.run_end[run]) ? ((r1 / G) - sm.run_beg[run]) : -1;

    float o_acc[4][32];
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
      for (int i = 0; i < 32; ++i) o_acc[sl][i] = 0.0f;
    }
    float m_row0 = kNegInf, m_row1 = kNegInf;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    for (;;) {
      const int slot = global_iter & 1;
      vx::arch::hopper::mbarrier_wait_parity(&sm.k_bar, k_phase);
      k_phase ^= 1u;

      const int cnt = sm.u_cnt[slot];
      if (cnt <= 0) {
        vx::arch::hopper::mbarrier_arrive(&sm.k_empty);
        ++global_iter;
        break;
      }

      // 1) 16x SS FP16 WGMMA: S[64x64] = Q[64x256] * K[64x256]^T (scoped descriptors -> 0 live regs in softmax!)
      float s_acc[32];
      {
        const uint64_t dq0 = vx::arch::hopper::make_gmma_desc_sw128(sm.Q[0], 1024u, 16u);
        const uint64_t dk0 = vx::arch::hopper::make_gmma_desc_sw128(sm.K[0], 1024u, 16u);
        vx::arch::hopper::wgmma_fence();
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<0, 0, 0>(s_acc, dq0 + 0ull, dk0 + 0ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 2ull, dk0 + 2ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 4ull, dk0 + 4ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 6ull, dk0 + 6ull);
#pragma unroll
        for (int sl = 1; sl < 4; ++sl) {
          const uint64_t q_s = dq0 + static_cast<uint64_t>(sl) * 512ull;
          const uint64_t k_s = dk0 + static_cast<uint64_t>(sl) * 512ull;
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 0ull, k_s + 0ull);
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 2ull, k_s + 2ull);
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 4ull, k_s + 4ull);
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 6ull, k_s + 6ull);
        }
        vx::arch::hopper::wgmma_commit_group();
        vx::arch::hopper::wgmma_wait_group<0>();
      }

      const uint64_t um0 = (um0_idx >= 0) ? sm.u_mask[slot][um0_idx] : 0ull;
      const uint64_t um1 = (um1_idx >= 0) ? sm.u_mask[slot][um1_idx] : 0ull;
      const float qd0 = sm.qdown[r0];
      const float qd1 = sm.qdown[r1];
      vx::arch::hopper::mbarrier_arrive(&sm.k_empty);

      // 2) Exact Masked Online Softmax in registers + P_reg packing
      float loc_max0 = kNegInf, loc_max1 = kNegInf;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        s_acc[4 * i + 0] = ((um0 >> c0) & 1ull) ? (s_acc[4 * i + 0] * qd0) : kNegInf;
        s_acc[4 * i + 1] = ((um0 >> c1) & 1ull) ? (s_acc[4 * i + 1] * qd0) : kNegInf;
        s_acc[4 * i + 2] = ((um1 >> c0) & 1ull) ? (s_acc[4 * i + 2] * qd1) : kNegInf;
        s_acc[4 * i + 3] = ((um1 >> c1) & 1ull) ? (s_acc[4 * i + 3] * qd1) : kNegInf;
        loc_max0 = fmaxf(loc_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        loc_max1 = fmaxf(loc_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
      loc_max0 = fmaxf(loc_max0, __shfl_xor_sync(0xffffffffu, loc_max0, 1));
      loc_max0 = fmaxf(loc_max0, __shfl_xor_sync(0xffffffffu, loc_max0, 2));
      loc_max1 = fmaxf(loc_max1, __shfl_xor_sync(0xffffffffu, loc_max1, 1));
      loc_max1 = fmaxf(loc_max1, __shfl_xor_sync(0xffffffffu, loc_max1, 2));

      const float new_m0 = fmaxf(m_row0, loc_max0);
      const float new_m1 = fmaxf(m_row1, loc_max1);
      const float alpha0 = (new_m0 > m_row0 && l_row0 > 0.0f) ? exp2f(m_row0 - new_m0) : 1.0f;
      const float alpha1 = (new_m1 > m_row1 && l_row1 > 0.0f) ? exp2f(m_row1 - new_m1) : 1.0f;

      if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o_acc[sl][4 * i + 0] *= alpha0;
            o_acc[sl][4 * i + 1] *= alpha0;
            o_acc[sl][4 * i + 2] *= alpha1;
            o_acc[sl][4 * i + 3] *= alpha1;
          }
        }
      }

      const bool nm0_ok = (new_m0 > -1e29f);
      const bool nm1_ok = (new_m1 > -1e29f);
      float loc_sum0 = 0.0f, loc_sum1 = 0.0f;
      uint32_t p_reg[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int i0 = ks << 1;
        const int i1 = i0 + 1;
        const float p00 = (nm0_ok && s_acc[4 * i0 + 0] > -1e29f) ? exp2f(s_acc[4 * i0 + 0] - new_m0) : 0.0f;
        const float p01 = (nm0_ok && s_acc[4 * i0 + 1] > -1e29f) ? exp2f(s_acc[4 * i0 + 1] - new_m0) : 0.0f;
        const float p10 = (nm1_ok && s_acc[4 * i0 + 2] > -1e29f) ? exp2f(s_acc[4 * i0 + 2] - new_m1) : 0.0f;
        const float p11 = (nm1_ok && s_acc[4 * i0 + 3] > -1e29f) ? exp2f(s_acc[4 * i0 + 3] - new_m1) : 0.0f;
        const float p02 = (nm0_ok && s_acc[4 * i1 + 0] > -1e29f) ? exp2f(s_acc[4 * i1 + 0] - new_m0) : 0.0f;
        const float p03 = (nm0_ok && s_acc[4 * i1 + 1] > -1e29f) ? exp2f(s_acc[4 * i1 + 1] - new_m0) : 0.0f;
        const float p12 = (nm1_ok && s_acc[4 * i1 + 2] > -1e29f) ? exp2f(s_acc[4 * i1 + 2] - new_m1) : 0.0f;
        const float p13 = (nm1_ok && s_acc[4 * i1 + 3] > -1e29f) ? exp2f(s_acc[4 * i1 + 3] - new_m1) : 0.0f;
        loc_sum0 += (p00 + p01) + (p02 + p03);
        loc_sum1 += (p10 + p11) + (p12 + p13);
        p_reg[ks][0] = hqsa_h2u(__floats2half2_rn(p00, p01));
        p_reg[ks][1] = hqsa_h2u(__floats2half2_rn(p10, p11));
        p_reg[ks][2] = hqsa_h2u(__floats2half2_rn(p02, p03));
        p_reg[ks][3] = hqsa_h2u(__floats2half2_rn(p12, p13));
      }
      loc_sum0 += __shfl_xor_sync(0xffffffffu, loc_sum0, 1);
      loc_sum0 += __shfl_xor_sync(0xffffffffu, loc_sum0, 2);
      loc_sum1 += __shfl_xor_sync(0xffffffffu, loc_sum1, 1);
      loc_sum1 += __shfl_xor_sync(0xffffffffu, loc_sum1, 2);
      l_row0 = fmaf(l_row0, alpha0, loc_sum0);
      l_row1 = fmaf(l_row1, alpha1, loc_sum1);
      m_row0 = new_m0;
      m_row1 = new_m1;

      // 3) 16x RS FP16 WGMMA: O[64x256] += P[64x64] * V[64x256]
      vx::arch::hopper::mbarrier_wait_parity(&sm.v_bar, v_phase);
      v_phase ^= 1u;

      {
        const uint64_t dv0 = vx::arch::hopper::make_gmma_desc_sw128(sm.V[0], 1024u, 16u);
        vx::arch::hopper::wgmma_fence();
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
          const uint64_t dv_s = dv0 + static_cast<uint64_t>(sl) * 512ull;
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv_s + 0ull);
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv_s + 128ull);
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv_s + 256ull);
          vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv_s + 384ull);
        }
        vx::arch::hopper::wgmma_commit_group();
        vx::arch::hopper::wgmma_wait_group<0>();
      }
      vx::arch::hopper::mbarrier_arrive(&sm.v_empty);
      ++global_iter;
    }

    // 4) Epilogue: normalize by 1/l_row, apply sigmoid(gate), store to qp.att
    if (um0_idx >= 0) {
      const int tok_r0 = r0 / G;
      const float inv0 = (l_row0 > 0.f) ? (1.f / l_row0) : 0.f;
      const int gr0 = base_r + tok_r0;
      const int gh0 = h0 + (r0 - tok_r0 * G);
      const float* gate = qp.qg + static_cast<int64_t>(gr0) * qp.q_heads * kHD * 2 + static_cast<int64_t>(gh0) * 2 * kHD + kHD;
      float* out = qp.att + static_cast<int64_t>(gr0) * qp.q_heads * kHD + static_cast<int64_t>(gh0) * kHD;
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int dd = (sl << 6) + (i << 3) + (t4 << 1);
          out[dd]     = o_acc[sl][4 * i + 0] * inv0 * vx::kern::sigmoid_f(__ldg(gate + dd));
          out[dd + 1] = o_acc[sl][4 * i + 1] * inv0 * vx::kern::sigmoid_f(__ldg(gate + dd + 1));
        }
      }
    }
    if (um1_idx >= 0) {
      const int tok_r1 = r1 / G;
      const float inv1 = (l_row1 > 0.f) ? (1.f / l_row1) : 0.f;
      const int gr1 = base_r + tok_r1;
      const int gh1 = h0 + (r1 - tok_r1 * G);
      const float* gate = qp.qg + static_cast<int64_t>(gr1) * qp.q_heads * kHD * 2 + static_cast<int64_t>(gh1) * 2 * kHD + kHD;
      float* out = qp.att + static_cast<int64_t>(gr1) * qp.q_heads * kHD + static_cast<int64_t>(gh1) * kHD;
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int dd = (sl << 6) + (i << 3) + (t4 << 1);
          out[dd]     = o_acc[sl][4 * i + 2] * inv1 * vx::kern::sigmoid_f(__ldg(gate + dd));
          out[dd + 1] = o_acc[sl][4 * i + 3] * inv1 * vx::kern::sigmoid_f(__ldg(gate + dd + 1));
        }
      }
    }
  }
}

// =================================================================================================
// 2. Dense Causal FlashAttention-3 (`Br = 64, Bc = 64, HD = 256`, 2-WG Warp-Specialized FP16 WGMMA)
// =================================================================================================
template <vx::KvMode KM>
__global__ void __launch_bounds__(256, 1) k_hopper_qsa_dense_fa3_d256_sm90(QsaSm86Params qp, int n_rows_arg) {
  constexpr int kHD = 256;
  constexpr int kBR = 64;
  constexpr int kBC = 64;
  constexpr float kNegInf = -1e30f;

  extern __shared__ uint8_t raw_smem[];
  HopQsaDenseSmem& sm = *reinterpret_cast<HopQsaDenseSmem*>(raw_smem);

  const int n_rows = (n_rows_arg > 0) ? n_rows_arg : qp.hdr->n_rows;
  // Reverse Q-tile schedule: longest causal tiles launch first!
  const int rev_bx = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
  const int r0_cta = rev_bx * kBR;
  if (r0_cta >= n_rows) return;
  const int br_here = min(kBR, n_rows - r0_cta);

  const int h = static_cast<int>(blockIdx.y);
  const int G = qp.q_heads / qp.kv_heads;
  const int j = h / G;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_all = tid >> 5;
  const int lane_all = tid & 31;

  if (tid < kBR) {
    sm.pos[tid] = (tid < br_here) ? qp.rows[r0_cta + tid].pos : -1;
  }

  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(kHD));
  for (int lr = warp_all; lr < kBR; lr += 8) {
    float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float qm = 0.f;
    if (lr < br_here) {
      const float* qr = qp.q + (static_cast<int64_t>(r0_cta + lr) * qp.q_heads + h) * kHD + lane_all * 8;
      const float4 v0 = *reinterpret_cast<const float4*>(qr);
      const float4 v1 = *reinterpret_cast<const float4*>(qr + 4);
      qv[0] = v0.x; qv[1] = v0.y; qv[2] = v0.z; qv[3] = v0.w;
      qv[4] = v1.x; qv[5] = v1.y; qv[6] = v1.z; qv[7] = v1.w;
#pragma unroll
      for (int e = 0; e < 8; ++e) qm = fmaxf(qm, fabsf(qv[e]));
    }
    qm = vx::kern::warp_max_pos_f32(qm);
    int qe = 0, shift = 0;
    if (qm > 0.f && isfinite(qm)) {
      frexpf(qm, &qe);
      shift = min(100, max(-114, 0 - qe));
    }
    const float qup = ldexpf(1.f, shift);
    if (lane_all == 0) sm.qdown[lr] = ldexpf(scale_log2, -shift);
    const int sl = lane_all >> 3;
    const uint32_t col_b = static_cast<uint32_t>((lane_all & 7) << 4);
    const uint4 qh4 = make_uint4(
        hqsa_h2u(__floats2half2_rn(qv[0] * qup, qv[1] * qup)),
        hqsa_h2u(__floats2half2_rn(qv[2] * qup, qv[3] * qup)),
        hqsa_h2u(__floats2half2_rn(qv[4] * qup, qv[5] * qup)),
        hqsa_h2u(__floats2half2_rn(qv[6] * qup, qv[7] * qup)));
    *reinterpret_cast<uint4*>(
        reinterpret_cast<uint8_t*>(sm.Q[sl]) +
        vx::arch::hopper::gmma_sw128_2d_byte_offset(static_cast<uint32_t>(lr), col_b)) = qh4;
  }

  if (tid == 0) {
    int nr = 0;
    int s_i = 0;
    while (s_i < br_here) {
      const int req0 = qp.rows[r0_cta + s_i].req;
      int e_i = s_i + 1;
      while (e_i < br_here && qp.rows[r0_cta + e_i].req == req0) ++e_i;
      sm.run_beg[nr] = s_i;
      sm.run_end[nr] = e_i;
      ++nr;
      s_i = e_i;
    }
    sm.n_runs = nr;
    vx::arch::hopper::mbarrier_init(&sm.k_bar, 128u);
    vx::arch::hopper::mbarrier_init(&sm.v_bar, 128u);
    vx::arch::hopper::mbarrier_init(&sm.k_empty, 128u);
    vx::arch::hopper::mbarrier_init(&sm.v_empty, 128u);
  }
  vx::arch::hopper::fence_proxy_async_shared_cta();
  __syncthreads();

  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int n_runs = sm.n_runs;

  if (wg == 1) {
    vx::arch::hopper::warpgroup_reg_dealloc<56>();
    const int r_base = wtid >> 4;
    const int c8 = wtid & 15;
    const int sl0 = c8 >> 3;
    const int sl1 = sl0 + 2;
    const int col0 = c8 << 3;
    const int col1 = col0 + 128;
    const uint32_t col_b = static_cast<uint32_t>((c8 & 7) << 4);

    const int64_t base_off = hqsa_kv_base_off(qp, j);
    const int64_t sstep = static_cast<int64_t>(qp.kv_heads) * kHD;
    const int pmask = qp.page - 1;
    const bool p2 = (qp.page > 0) && ((qp.page & pmask) == 0);
    const int pshift = p2 ? (__ffs(qp.page) - 1) : 0;
    const bool has_ram = (qp.k_ram != nullptr);

    uint32_t k_emp_phase = 0u;
    uint32_t v_emp_phase = 0u;
    bool k_in_flight = false;
    bool v_in_flight = false;

    for (int run = 0; run < n_runs; ++run) {
      const int rb = sm.run_beg[run];
      const int re = sm.run_end[run];
      int max_pos = -1;
      for (int i = rb; i < re; ++i) max_pos = max(max_pos, sm.pos[i]);
      if (max_pos < 0) continue;

      const vx::exec::RequestSlot rs = qp.slots[qp.rows[r0_cta + rb].req];
      const int32_t* bt = qp.block_table + rs.kv_table + qp.ql * qp.bt_stride;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

      for (int c0 = 0; c0 <= max_pos; c0 += kBC) {
        if (k_in_flight) {
          vx::arch::hopper::mbarrier_wait_parity(&sm.k_empty, k_emp_phase);
          k_emp_phase ^= 1u;
          k_in_flight = false;
        }

        if (wtid < 64) {
          const int ti = c0 + wtid;
          long long renc = 0;
          if (ti <= max_pos) {
            const int pg = p2 ? (ti >> pshift) : (ti / qp.page);
            const int rem = p2 ? (ti & pmask) : (ti % qp.page);
            const int page_id = hqsa_page_of(bt[pg]);
            renc = has_ram ? hqsa_kv_row_enc(qp, page_id, rem, sstep)
                           : (static_cast<long long>(page_id * qp.page + rem) * static_cast<long long>(sstep));
          }
          sm.row_enc[wtid] = static_cast<int64_t>(renc);
        }
        asm volatile("bar.sync 1, 128;\n" ::: "memory");

#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
          const int k_row = r_base + (u << 3);
          const uint32_t sw_b = vx::arch::hopper::gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_b);
          const bool ok = (c0 + k_row <= max_pos);
          const long long renc = ok ? static_cast<long long>(sm.row_enc[k_row]) : 0ll;
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.K[sl0]) + sw_b) =
              ok ? hqsa_load_kv_half8<KM, false>(qp, has_ram, j, base_off, renc, col0) : z4;
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.K[sl1]) + sw_b) =
              ok ? hqsa_load_kv_half8<KM, false>(qp, has_ram, j, base_off, renc, col1) : z4;
        }
        vx::arch::hopper::fence_proxy_async_shared_cta();
        vx::arch::hopper::mbarrier_arrive(&sm.k_bar);
        k_in_flight = true;

        if (v_in_flight) {
          vx::arch::hopper::mbarrier_wait_parity(&sm.v_empty, v_emp_phase);
          v_emp_phase ^= 1u;
          v_in_flight = false;
        }

#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
          const int k_row = r_base + (u << 3);
          const uint32_t sw_b = vx::arch::hopper::gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_b);
          const bool ok = (c0 + k_row <= max_pos);
          const long long renc = ok ? static_cast<long long>(sm.row_enc[k_row]) : 0ll;
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.V[sl0]) + sw_b) =
              ok ? hqsa_load_kv_half8<KM, true>(qp, has_ram, j, base_off, renc, col0) : z4;
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sm.V[sl1]) + sw_b) =
              ok ? hqsa_load_kv_half8<KM, true>(qp, has_ram, j, base_off, renc, col1) : z4;
        }
        vx::arch::hopper::fence_proxy_async_shared_cta();
        vx::arch::hopper::mbarrier_arrive(&sm.v_bar);
        v_in_flight = true;
      }
    }
    return;
  }

  vx::arch::hopper::warpgroup_reg_alloc<200>();

  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const uint64_t dq0 = vx::arch::hopper::make_gmma_desc_sw128(sm.Q[0], 1024u, 16u);
  const uint64_t dk0 = vx::arch::hopper::make_gmma_desc_sw128(sm.K[0], 1024u, 16u);
  const uint64_t dv0 = vx::arch::hopper::make_gmma_desc_sw128(sm.V[0], 1024u, 16u);

  uint32_t k_phase = 0u;
  uint32_t v_phase = 0u;

  for (int run = 0; run < n_runs; ++run) {
    const int rb = sm.run_beg[run];
    const int re = sm.run_end[run];
    int max_pos = -1;
    for (int i = rb; i < re; ++i) max_pos = max(max_pos, sm.pos[i]);
    if (max_pos < 0) continue;

    const bool ok0 = (r0 >= rb && r0 < re);
    const bool ok1 = (r1 >= rb && r1 < re);
    const int pos0 = sm.pos[r0];
    const int pos1 = sm.pos[r1];

    float o_acc[4][32];
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
      for (int i = 0; i < 32; ++i) o_acc[sl][i] = 0.0f;
    }
    float m_row0 = kNegInf, m_row1 = kNegInf;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    for (int c0 = 0; c0 <= max_pos; c0 += kBC) {
      vx::arch::hopper::mbarrier_wait_parity(&sm.k_bar, k_phase);
      k_phase ^= 1u;

      float s_acc[32];
      vx::arch::hopper::wgmma_fence();
      vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<0, 0, 0>(s_acc, dq0 + 0ull, dk0 + 0ull);
      vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 2ull, dk0 + 2ull);
      vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 4ull, dk0 + 4ull);
      vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 6ull, dk0 + 6ull);
#pragma unroll
      for (int sl = 1; sl < 4; ++sl) {
        const uint64_t q_s = dq0 + static_cast<uint64_t>(sl) * 512ull;
        const uint64_t k_s = dk0 + static_cast<uint64_t>(sl) * 512ull;
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 0ull, k_s + 0ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 2ull, k_s + 2ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 4ull, k_s + 4ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, q_s + 6ull, k_s + 6ull);
      }
      vx::arch::hopper::wgmma_commit_group();
      vx::arch::hopper::wgmma_wait_group<0>();
      vx::arch::hopper::mbarrier_arrive(&sm.k_empty);

      const float qd0 = sm.qdown[r0];
      const float qd1 = sm.qdown[r1];

      float loc_max0 = kNegInf, loc_max1 = kNegInf;
      const bool full_valid = ok0 && ok1 && ((c0 + kBC - 1) <= min(pos0, pos1));
      if (full_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          s_acc[4 * i + 0] *= qd0;
          s_acc[4 * i + 1] *= qd0;
          s_acc[4 * i + 2] *= qd1;
          s_acc[4 * i + 3] *= qd1;
          loc_max0 = fmaxf(loc_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
          loc_max1 = fmaxf(loc_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int kp0 = c0 + (i << 3) + (t4 << 1);
          const int kp1 = kp0 + 1;
          s_acc[4 * i + 0] = (ok0 && kp0 <= pos0) ? (s_acc[4 * i + 0] * qd0) : kNegInf;
          s_acc[4 * i + 1] = (ok0 && kp1 <= pos0) ? (s_acc[4 * i + 1] * qd0) : kNegInf;
          s_acc[4 * i + 2] = (ok1 && kp0 <= pos1) ? (s_acc[4 * i + 2] * qd1) : kNegInf;
          s_acc[4 * i + 3] = (ok1 && kp1 <= pos1) ? (s_acc[4 * i + 3] * qd1) : kNegInf;
          loc_max0 = fmaxf(loc_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
          loc_max1 = fmaxf(loc_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
        }
      }
      loc_max0 = fmaxf(loc_max0, __shfl_xor_sync(0xffffffffu, loc_max0, 1));
      loc_max0 = fmaxf(loc_max0, __shfl_xor_sync(0xffffffffu, loc_max0, 2));
      loc_max1 = fmaxf(loc_max1, __shfl_xor_sync(0xffffffffu, loc_max1, 1));
      loc_max1 = fmaxf(loc_max1, __shfl_xor_sync(0xffffffffu, loc_max1, 2));

      const float new_m0 = fmaxf(m_row0, loc_max0);
      const float new_m1 = fmaxf(m_row1, loc_max1);
      const float alpha0 = (new_m0 > m_row0 && l_row0 > 0.0f) ? exp2f(m_row0 - new_m0) : 1.0f;
      const float alpha1 = (new_m1 > m_row1 && l_row1 > 0.0f) ? exp2f(m_row1 - new_m1) : 1.0f;

      if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o_acc[sl][4 * i + 0] *= alpha0;
            o_acc[sl][4 * i + 1] *= alpha0;
            o_acc[sl][4 * i + 2] *= alpha1;
            o_acc[sl][4 * i + 3] *= alpha1;
          }
        }
      }

      const bool nm0_ok = (new_m0 > -1e29f);
      const bool nm1_ok = (new_m1 > -1e29f);
      float loc_sum0 = 0.0f, loc_sum1 = 0.0f;
      uint32_t p_reg[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int i0 = ks << 1;
        const int i1 = i0 + 1;
        const float p00 = (nm0_ok && s_acc[4 * i0 + 0] > -1e29f) ? exp2f(s_acc[4 * i0 + 0] - new_m0) : 0.0f;
        const float p01 = (nm0_ok && s_acc[4 * i0 + 1] > -1e29f) ? exp2f(s_acc[4 * i0 + 1] - new_m0) : 0.0f;
        const float p10 = (nm1_ok && s_acc[4 * i0 + 2] > -1e29f) ? exp2f(s_acc[4 * i0 + 2] - new_m1) : 0.0f;
        const float p11 = (nm1_ok && s_acc[4 * i0 + 3] > -1e29f) ? exp2f(s_acc[4 * i0 + 3] - new_m1) : 0.0f;
        const float p02 = (nm0_ok && s_acc[4 * i1 + 0] > -1e29f) ? exp2f(s_acc[4 * i1 + 0] - new_m0) : 0.0f;
        const float p03 = (nm0_ok && s_acc[4 * i1 + 1] > -1e29f) ? exp2f(s_acc[4 * i1 + 1] - new_m0) : 0.0f;
        const float p12 = (nm1_ok && s_acc[4 * i1 + 2] > -1e29f) ? exp2f(s_acc[4 * i1 + 2] - new_m1) : 0.0f;
        const float p13 = (nm1_ok && s_acc[4 * i1 + 3] > -1e29f) ? exp2f(s_acc[4 * i1 + 3] - new_m1) : 0.0f;
        loc_sum0 += (p00 + p01) + (p02 + p03);
        loc_sum1 += (p10 + p11) + (p12 + p13);
        p_reg[ks][0] = hqsa_h2u(__floats2half2_rn(p00, p01));
        p_reg[ks][1] = hqsa_h2u(__floats2half2_rn(p10, p11));
        p_reg[ks][2] = hqsa_h2u(__floats2half2_rn(p02, p03));
        p_reg[ks][3] = hqsa_h2u(__floats2half2_rn(p12, p13));
      }
      loc_sum0 += __shfl_xor_sync(0xffffffffu, loc_sum0, 1);
      loc_sum0 += __shfl_xor_sync(0xffffffffu, loc_sum0, 2);
      loc_sum1 += __shfl_xor_sync(0xffffffffu, loc_sum1, 1);
      loc_sum1 += __shfl_xor_sync(0xffffffffu, loc_sum1, 2);
      l_row0 = fmaf(l_row0, alpha0, loc_sum0);
      l_row1 = fmaf(l_row1, alpha1, loc_sum1);
      m_row0 = new_m0;
      m_row1 = new_m1;

      vx::arch::hopper::mbarrier_wait_parity(&sm.v_bar, v_phase);
      v_phase ^= 1u;

      vx::arch::hopper::wgmma_fence();
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
        const uint64_t dv_s = dv0 + static_cast<uint64_t>(sl) * 512ull;
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv_s + 0ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv_s + 128ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv_s + 256ull);
        vx::arch::hopper::wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[sl], p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv_s + 384ull);
      }
      vx::arch::hopper::wgmma_commit_group();
      vx::arch::hopper::wgmma_wait_group<0>();
      vx::arch::hopper::mbarrier_arrive(&sm.v_empty);
    }

    if (ok0) {
      const float inv0 = (l_row0 > 0.f) ? (1.f / l_row0) : 0.f;
      const int gr0 = r0_cta + r0;
      const float* gate = qp.qg + static_cast<int64_t>(gr0) * qp.q_heads * kHD * 2 + static_cast<int64_t>(h) * 2 * kHD + kHD;
      float* out = qp.att + static_cast<int64_t>(gr0) * qp.q_heads * kHD + static_cast<int64_t>(h) * kHD;
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int dd = (sl << 6) + (i << 3) + (t4 << 1);
          out[dd]     = o_acc[sl][4 * i + 0] * inv0 * vx::kern::sigmoid_f(__ldg(gate + dd));
          out[dd + 1] = o_acc[sl][4 * i + 1] * inv0 * vx::kern::sigmoid_f(__ldg(gate + dd + 1));
        }
      }
    }
    if (ok1) {
      const float inv1 = (l_row1 > 0.f) ? (1.f / l_row1) : 0.f;
      const int gr1 = r0_cta + r1;
      const float* gate = qp.qg + static_cast<int64_t>(gr1) * qp.q_heads * kHD * 2 + static_cast<int64_t>(h) * 2 * kHD + kHD;
      float* out = qp.att + static_cast<int64_t>(gr1) * qp.q_heads * kHD + static_cast<int64_t>(h) * kHD;
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int dd = (sl << 6) + (i << 3) + (t4 << 1);
          out[dd]     = o_acc[sl][4 * i + 2] * inv1 * vx::kern::sigmoid_f(__ldg(gate + dd));
          out[dd + 1] = o_acc[sl][4 * i + 3] * inv1 * vx::kern::sigmoid_f(__ldg(gate + dd + 1));
        }
      }
    }
  }
}

#else

template <int G, int BR, vx::KvMode KM>
__global__ void k_hopper_qsa_sparse_wgmma_sm90(QsaSm86Params, int) {}
template <vx::KvMode KM>
__global__ void k_hopper_qsa_dense_fa3_d256_sm90(QsaSm86Params, int) {}

#endif  // VX_ARCH_HAS_HOPPER_WGMMA

inline bool hopper_pf_qsa_wgmma_enabled(int dev) {
  static const bool env_on = [] {
    const char* s = std::getenv("VX_HOPPER_PF_QSA_WGMMA");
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

template <int G, int BR, vx::KvMode KM>
inline bool launch_sparse_one(int dev, int n_rows, const QsaSm86Params& qp, cudaStream_t s) {
  constexpr size_t kSmem = sizeof(HopQsaSparseSmem);
  static std::atomic<bool> s_attr[64]{};
  if (!s_attr[dev].load(std::memory_order_relaxed)) {
    if (cudaFuncSetAttribute(reinterpret_cast<const void*>(&k_hopper_qsa_sparse_wgmma_sm90<G, BR, KM>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmem)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    s_attr[dev].store(true, std::memory_order_relaxed);
  }
  const dim3 grid(static_cast<unsigned>((n_rows + BR - 1) / BR), static_cast<unsigned>(qp.kv_heads));
  k_hopper_qsa_sparse_wgmma_sm90<G, BR, KM><<<grid, 256, kSmem, s>>>(qp, n_rows);
  return true;
}

template <vx::KvMode KM>
inline bool launch_dense_one(int dev, int n_rows, const QsaSm86Params& qp, cudaStream_t s) {
  constexpr size_t kSmem = sizeof(HopQsaDenseSmem);
  static std::atomic<bool> s_attr[64]{};
  if (!s_attr[dev].load(std::memory_order_relaxed)) {
    if (cudaFuncSetAttribute(reinterpret_cast<const void*>(&k_hopper_qsa_dense_fa3_d256_sm90<KM>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmem)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    s_attr[dev].store(true, std::memory_order_relaxed);
  }
  const dim3 grid(static_cast<unsigned>((n_rows + 63) / 64), static_cast<unsigned>(qp.q_heads));
  k_hopper_qsa_dense_fa3_d256_sm90<KM><<<grid, 256, kSmem, s>>>(qp, n_rows);
  return true;
}

template <int G, int BR>
inline bool dispatch_sparse_km(int dev, int n_rows, const QsaSm86Params& qp, cudaStream_t s) {
  switch (qp.kv_mode) {
    case vx::KvMode::F16:   return launch_sparse_one<G, BR, vx::KvMode::F16>(dev, n_rows, qp, s);
    case vx::KvMode::Int8:  return launch_sparse_one<G, BR, vx::KvMode::Int8>(dev, n_rows, qp, s);
    case vx::KvMode::Q4:    return launch_sparse_one<G, BR, vx::KvMode::Q4>(dev, n_rows, qp, s);
    case vx::KvMode::K16V8: return launch_sparse_one<G, BR, vx::KvMode::K16V8>(dev, n_rows, qp, s);
    case vx::KvMode::K8V4:  return launch_sparse_one<G, BR, vx::KvMode::K8V4>(dev, n_rows, qp, s);
    default: return false;
  }
}

// Explicit sparse QSA routing knob (`VX_HOPPER_QSA_SPARSE_MODE`):
//   - auto (default): keep Hopper Dense Causal FA3 WGMMA ALWAYS ON (`7.97 ms`), route sparse QSA
//                     `G <= 8` (`2,4,6,8`) to `sm_86` `BR=2` (`m16n8k16`, ZERO zero-padding at
//                     `BR=2 * G=8 = 16` rows, 25-cycle parallel 2-way merge, 43 KiB SMEM -> 4+ CTAs/SM;
//                     avoids 8-way union bloat & 75% zero-padding of `m64` WGMMA -> 402 ms -> ~149 ms!).
//                     For `G == 12` (unsupported by `sm_86` `G<=8`), keep Hopper `BR=4` (`48/64` fill).
//   - sm86          : always fall back to `sm_86` / Ampere sparse QSA (keeps Hopper Dense FA3 on).
//   - br2 / br4 / br8: force Hopper WGMMA sparse QSA with explicit `BR` (for live H100 A/B).
enum class HopperQsaSparseMode : int {
  Auto = 0,
  Sm86 = 1,
  Br2 = 2,
  Br4 = 3,
  Br8 = 4,
};

inline HopperQsaSparseMode hopper_qsa_sparse_mode() {
  static const HopperQsaSparseMode mode = [] {
    const char* s = std::getenv("VX_HOPPER_QSA_SPARSE_MODE");
    if (!s || !*s) return HopperQsaSparseMode::Auto;
    char buf[16]{};
    size_t n = 0;
    while (s[n] && n + 1 < sizeof(buf)) {
      buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[n])));
      ++n;
    }
    buf[n] = '\0';
    if (std::strcmp(buf, "auto") == 0) return HopperQsaSparseMode::Auto;
    if (std::strcmp(buf, "sm86") == 0 || std::strcmp(buf, "ampere") == 0 ||
        std::strcmp(buf, "off") == 0 || std::strcmp(buf, "0") == 0) {
      return HopperQsaSparseMode::Sm86;
    }
    if (std::strcmp(buf, "br2") == 0 || std::strcmp(buf, "2") == 0) return HopperQsaSparseMode::Br2;
    if (std::strcmp(buf, "br4") == 0 || std::strcmp(buf, "4") == 0) return HopperQsaSparseMode::Br4;
    if (std::strcmp(buf, "br8") == 0 || std::strcmp(buf, "8") == 0) return HopperQsaSparseMode::Br8;
    return HopperQsaSparseMode::Auto;
  }();
  return mode;
}

inline int hopper_qsa_sparse_selected_br(int G) {
  if (G != 2 && G != 4 && G != 6 && G != 8 && G != 12) return 0;
  switch (hopper_qsa_sparse_mode()) {
    case HopperQsaSparseMode::Auto:
      // G <= 8: sm_86 BR=2 m16n8k16 beats m64 WGMMA (0% zero-padding at G=8, 25-cycle parallel merge, 43 KiB SMEM).
      return (G == 12) ? 4 : 0;
    case HopperQsaSparseMode::Sm86:
      return 0;
    case HopperQsaSparseMode::Br2:
      return 2;
    case HopperQsaSparseMode::Br4:
      return 4;
    case HopperQsaSparseMode::Br8:
      return (G * 8 <= 64) ? 8 : 4;
  }
  return 0;
}

inline bool hopper_qsa_sparse_wants_hopper(int G) {
  return hopper_qsa_sparse_selected_br(G) > 0;
}

inline bool try_launch_qsa_hopper_sm90(
    int dev, int optin_smem, bool is_dense_causal, int n_rows, bool hilo,
    const QsaSm86Params& qp, cudaStream_t s) {
  if (hilo || n_rows <= 0 || qp.hd != 256 || qp.kv_heads <= 0 || (qp.q_heads % qp.kv_heads) != 0) return false;
  if (!hopper_pf_qsa_wgmma_enabled(dev)) return false;
  if (optin_smem < static_cast<int>(sizeof(HopQsaSparseSmem))) return false;
  if (is_dense_causal) {
    switch (qp.kv_mode) {
      case vx::KvMode::F16:   return launch_dense_one<vx::KvMode::F16>(dev, n_rows, qp, s);
      case vx::KvMode::Int8:  return launch_dense_one<vx::KvMode::Int8>(dev, n_rows, qp, s);
      case vx::KvMode::Q4:    return launch_dense_one<vx::KvMode::Q4>(dev, n_rows, qp, s);
      case vx::KvMode::K16V8: return launch_dense_one<vx::KvMode::K16V8>(dev, n_rows, qp, s);
      case vx::KvMode::K8V4:  return launch_dense_one<vx::KvMode::K8V4>(dev, n_rows, qp, s);
      default: return false;
    }
  }
  const int G = qp.q_heads / qp.kv_heads;
  const int br = hopper_qsa_sparse_selected_br(G);
  if (br <= 0) return false;
  if (br == 2) {
    switch (G) {
      case 8:  return dispatch_sparse_km<8, 2>(dev, n_rows, qp, s);
      case 6:  return dispatch_sparse_km<6, 2>(dev, n_rows, qp, s);
      case 4:  return dispatch_sparse_km<4, 2>(dev, n_rows, qp, s);
      case 2:  return dispatch_sparse_km<2, 2>(dev, n_rows, qp, s);
      case 12: return dispatch_sparse_km<12, 2>(dev, n_rows, qp, s);
      default: return false;
    }
  }
  if (br == 4) {
    switch (G) {
      case 8:  return dispatch_sparse_km<8, 4>(dev, n_rows, qp, s);
      case 6:  return dispatch_sparse_km<6, 4>(dev, n_rows, qp, s);
      case 4:  return dispatch_sparse_km<4, 4>(dev, n_rows, qp, s);
      case 2:  return dispatch_sparse_km<2, 4>(dev, n_rows, qp, s);
      case 12: return dispatch_sparse_km<12, 4>(dev, n_rows, qp, s);
      default: return false;
    }
  }
  switch (G) {
    case 8:  return dispatch_sparse_km<8, 8>(dev, n_rows, qp, s);
    case 6:  return dispatch_sparse_km<6, 8>(dev, n_rows, qp, s);
    case 4:  return dispatch_sparse_km<4, 8>(dev, n_rows, qp, s);
    case 2:  return dispatch_sparse_km<2, 8>(dev, n_rows, qp, s);
    case 12: return dispatch_sparse_km<12, 4>(dev, n_rows, qp, s);
    default: return false;
  }
}

}  // namespace vx::prefill::hopper_qsa

#endif  // defined(CX_ARCH_PACK_HOPPER)
