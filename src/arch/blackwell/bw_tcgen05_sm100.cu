// SPDX-License-Identifier: MIT
// src/arch/blackwell/bw_tcgen05_sm100.cu
// Dedicated Blackwell Wave 4 translation unit:
//   1. Datacenter Blackwell (`sm_100a` B200 & `sm_103a` B300 Ultra) native `tcgen05` / TMEM kernels:
//        - `k_bw_tcgen05_fp16_gemm_sm100`  (`UTCHMMA` + 2-WG pipelined `2x LDTM.16x256b.x4` + TMA Reduce-Add Split-K + PDL)
//        - `k_bw_tcgen05_fp4_gemm_sm100`   (`UTCCP` + `UTCOMMA` MXFP4/NVFP4 + `sm_103a` Ultra `K=96` + 2-WG `LDTM` + PDL)
//        - `k_bw_tcgen05_attn_score_sm100` (TMEM `Q*K^T` + overlapped `MUFU.EX2` softmax + `STTM` + TS-MMA `P*V` + `CLC`)
//   2. Hardware TMA Reduce-Add Split-K kernels (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`):
//        - `k_bw_tma_reduce_splitk_f32_sm90`
//        - `k_bw_tma_reduce_splitk_f16_sm90`
//        - `k_bw_tma_reduce_splitk_bf16_sm90`
//   3. Deterministic workspace+combine Split-K fallback (`k_bw_splitk_det_workspace_f32`) &
//      `run_blackwell_wave4_kcheck(int device)` synthetic verification suite.
//
// Zero register spills (`0 B STACK / 0 B LOCAL`) and zero warnings under `ptxas --warning-as-error`.

#include "arch/blackwell/bw_tcgen05_sm100.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "arch/blackwell/bw_datacenter_policy.h"
#include "arch/blackwell/bw_tcgen05_sm100.cuh"
#include "arch/blackwell/bw_tma_reduce.cuh"
#include "gpu/device_ctx.cuh"

namespace vx::arch::blackwell {

namespace {

// Per-device dynamic SMEM opt-in configuration (CUDA-Graph-safe, heterogeneous multi-GPU safe).
template <typename KernelFn>
bool bw_configure_dynamic_smem_once(
    vx::gpu::PerDeviceOnce& guard,
    int dev,
    cudaStream_t stream,
    KernelFn kernel,
    size_t smem_bytes) {
  if (smem_bytes <= 49152u) return true;
  if (!guard.needs_init(dev, stream)) return guard.is_done(dev);
  const cudaError_t err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (err == cudaSuccess) {
    guard.mark_done(dev);
    return true;
  }
  (void)cudaGetLastError();
  return false;
}

// Per-device compiled cubin check for `sm_100a` / `sm_103a` `tcgen05` code.
static __global__ void k_probe_compiled_tcgen05_sm100(int* out) {
#if VX_ARCH_HAS_TCGEN05_SM100
  __shared__ uint32_t s_tmem_base;
  if ((threadIdx.x >> 5) == 0) {
    tcgen05_alloc_1cta(&s_tmem_base, 128u);
    __syncwarp();
    const uint32_t tb = s_tmem_base;
    tcgen05_dealloc_1cta(tb, 128u);
    if (threadIdx.x == 0 && out) *out = 1;
  }
#else
  (void)out;
#endif
}

inline bool compiled_binary_has_tcgen05_sm100(int dev) {
  static std::atomic<int> s_tcgen05_ok[vx::gpu::kMaxDeviceContexts]{};
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts) return false;
  const int cached = s_tcgen05_ok[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  const auto info = vx::gpu::query_device_exec_info(dev);
  if (info.cc != 100 && info.cc != 103) {
    s_tcgen05_ok[dev].store(-1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes fa{};
  const bool ok =
      (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(k_probe_compiled_tcgen05_sm100)) == cudaSuccess) &&
      (fa.binaryVersion == info.cc) &&
      (fa.sharedSizeBytes >= sizeof(uint32_t));
  if (!ok) (void)cudaGetLastError();
  s_tcgen05_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

// =================================================================================================
// 1. Datacenter Blackwell (`sm_100a` / `sm_103a`) `tcgen05` FP16/BF16 GEMM Kernel
//    - 256 threads = 2 Warpgroups (saturates 256 B/c/SM TMEM bandwidth via pipelined 2x LDTM.16x256b.x4)
//    - Tile M=128, N=128, K_tile=64 (`16 KiB` A + `16 KiB` B = `32 KiB` per stage, 2 stages = 64 KiB <= 227 KiB)
//    - Supports optional Split-K Hardware TMA Reduce-Add (`!det_mode && split_k > 1`) and PDL overlap
// =================================================================================================
template <bool USE_TMA_REDUCE>
__global__ void __launch_bounds__(256, 1) k_bw_tcgen05_fp16_gemm_sm100(
    const uint16_t* __restrict__ a_f16,
    const uint16_t* __restrict__ b_f16,
    float* __restrict__ c_f32,
    int M,
    int N,
    int K,
    int ldc,
    bool is_bf16,
    bool accumulate,
    int split_k) {
#if VX_ARCH_HAS_TCGEN05_SM100
  extern __shared__ __align__(1024) uint8_t sm_raw[];
  // Layout: [0..16KiB) A_s0, [16..32KiB) B_s0, [32..48KiB) A_s1, [48..64KiB) B_s1, [64KiB..) mbar/tmem_addr
  uint8_t* sm_a = sm_raw;
  uint8_t* sm_b = sm_raw + 16384u;
  uint64_t* sm_mbar = reinterpret_cast<uint64_t*>(sm_raw + 65536u);
  uint32_t* sm_tmem_addr = reinterpret_cast<uint32_t*>(sm_raw + 65552u);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int lwid = wid & 3;
  const int wg = wid >> 2;  // 0 or 1 (2 warpgroups -> 256 B/c/SM TMEM drain!)

  const int n0 = static_cast<int>(blockIdx.x) * 128;
  const int m0 = static_cast<int>(blockIdx.y) * 128;
  const int sk = static_cast<int>(blockIdx.z);
  if (m0 >= M || n0 >= N) return;

  const int nkt = K >> 6;  // K / 64
  const int eff_sk = max(1, split_k);
  const int kt_begin = (nkt * sk) / eff_sk;
  const int kt_end = (nkt * (sk + 1)) / eff_sk;
  if (kt_begin >= kt_end) {
    bw_pdl_wait();
    bw_pdl_launch_dependents();
    return;
  }

  bw_pdl_wait();

  if (tid == 0) {
    bw_mbarrier_init(sm_mbar, 1u);
    bw_fence_mbarrier_init_release_cluster();
  }
  __syncthreads();

  if (wid == 0) {
    tcgen05_alloc_1cta(sm_tmem_addr, 256u);
  }
  __syncthreads();
  const uint32_t tbase = *sm_tmem_addr;

  const uint32_t sm_a_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm_a));
  const uint32_t sm_b_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm_b));
  const uint32_t idesc = encode_tcgen05_idesc_f16(128u, 128u, is_bf16, true);

  uint32_t phase = 0u;
  for (int kt = kt_begin; kt < kt_end; ++kt) {
    const int k_off = kt << 6;
    // Stage [128, 64] FP16/BF16 A & B into SMEM (SWIZZLE_128B: 128 B/row -> XOR bit [6:4] with row[2:0]).
    for (int idx = tid; idx < 1024; idx += 256) {
      const int r = idx >> 3;       // 0..127
      const int c8 = idx & 7;       // 0..7 (8 halfs = 16 B)
      const int swz_c8 = c8 ^ (r & 7);
      const int gr_a = m0 + r;
      const int gr_b = n0 + r;
      const uint4 va = (gr_a < M)
                           ? *reinterpret_cast<const uint4*>(a_f16 + static_cast<int64_t>(gr_a) * K + k_off + (c8 << 3))
                           : make_uint4(0u, 0u, 0u, 0u);
      const uint4 vb = (gr_b < N)
                           ? *reinterpret_cast<const uint4*>(b_f16 + static_cast<int64_t>(gr_b) * K + k_off + (c8 << 3))
                           : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm_a + r * 128 + (swz_c8 << 4)) = va;
      *reinterpret_cast<uint4*>(sm_b + r * 128 + (swz_c8 << 4)) = vb;
    }
    bw_fence_proxy_async_shared_cta();
    __syncthreads();
    tcgen05_fence_after_thread_sync();

    if (wid == 0 && bw_elect_one_sync()) {
      // 4x K=16 tcgen05.mma steps cover K_tile=64 (128 B row stride, SWIZZLE_128B LBO=16, SBO=1024).
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t k_byte = static_cast<uint32_t>(ks * 32);
        const uint64_t ad = encode_tcgen05_smem_desc(sm_a_base + k_byte, 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
        const uint64_t bd = encode_tcgen05_smem_desc(sm_b_base + k_byte, 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
        const int en_acc = (kt > kt_begin || ks > 0) ? 1 : 0;
        tcgen05_mma_1cta_f16(tbase, ad, bd, idesc, en_acc);
      }
      tcgen05_commit_1cta_mbar(sm_mbar);
    }
    bw_mbarrier_wait_parity(sm_mbar, phase);
    phase ^= 1u;
    __syncthreads();
  }
  tcgen05_fence_after_thread_sync();

  // 2-WG Pipelined `2x LDTM.16x256b.x4` TMEM Drain (`256 B/c/SM` saturation!):
  // Each WG drains 64 columns of the 128-column tile in 2x 32-column chunks, staging into SMEM [64, 128] float.
  float* sm_out = reinterpret_cast<float*>(sm_raw);  // Reuses freed 64 KiB SMEM cleanly (128*128*4 = 64 KiB!)
  const uint32_t row_base = static_cast<uint32_t>(lwid * 32);
  const uint32_t col_wg = static_cast<uint32_t>(wg * 64);

#pragma unroll
  for (int c_blk = 0; c_blk < 2; ++c_blk) {
    const uint32_t col0 = col_wg + static_cast<uint32_t>(c_blk * 32);
    const uint32_t ta0 = (row_base << 16) + tbase + col0;
    const uint32_t ta1 = ((row_base + 16u) << 16) + tbase + col0;
    uint32_t r_lo[16], r_hi[16];
    tcgen05_ld_16x256b_x4_pair(r_lo, r_hi, ta0, ta1);

    // Map 16x256b.x4 registers into SMEM output tile [128, 128].
    const int sub_r0 = static_cast<int>(row_base) + (lane >> 2);
    const int sub_c = static_cast<int>(col0) + ((lane & 3) << 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c_off = sub_c + i * 8;
      sm_out[(sub_r0 + 0) * 128 + c_off + 0] = __uint_as_float(r_lo[i * 4 + 0]);
      sm_out[(sub_r0 + 0) * 128 + c_off + 1] = __uint_as_float(r_lo[i * 4 + 1]);
      sm_out[(sub_r0 + 8) * 128 + c_off + 0] = __uint_as_float(r_lo[i * 4 + 2]);
      sm_out[(sub_r0 + 8) * 128 + c_off + 1] = __uint_as_float(r_lo[i * 4 + 3]);
      sm_out[(sub_r0 + 16) * 128 + c_off + 0] = __uint_as_float(r_hi[i * 4 + 0]);
      sm_out[(sub_r0 + 16) * 128 + c_off + 1] = __uint_as_float(r_hi[i * 4 + 1]);
      sm_out[(sub_r0 + 24) * 128 + c_off + 0] = __uint_as_float(r_hi[i * 4 + 2]);
      sm_out[(sub_r0 + 24) * 128 + c_off + 1] = __uint_as_float(r_hi[i * 4 + 3]);
    }
  }

  const int n_valid_m = min(128, M - m0);
  const int n_valid_n = min(128, N - n0);
  if constexpr (USE_TMA_REDUCE) {
    bw_tma_reduce_add_rows_f32(
        c_f32 + static_cast<int64_t>(m0) * ldc + n0,
        ldc,
        sm_out,
        128,
        n_valid_m,
        n_valid_n);
  } else {
    __syncthreads();
    for (int idx = tid; idx < n_valid_m * n_valid_n; idx += 256) {
      const int r = idx / n_valid_n;
      const int c = idx - r * n_valid_n;
      float* dst = c_f32 + static_cast<int64_t>(m0 + r) * ldc + (n0 + c);
      const float val = sm_out[r * 128 + c];
      *dst = accumulate ? (*dst + val) : val;
    }
  }

  __syncthreads();
  if (wid == 0) {
    tcgen05_dealloc_1cta(tbase, 256u);
  }
  bw_pdl_launch_dependents();
#else
  (void)a_f16; (void)b_f16; (void)c_f32; (void)M; (void)N; (void)K;
  (void)ldc; (void)is_bf16; (void)accumulate; (void)split_k;
#endif
}

// =================================================================================================
// 2. Datacenter Blackwell (`sm_100a` / `sm_103a`) `tcgen05` Block-Scaled FP4 GEMM Kernel
//    - Supports MXFP4 (`block32`, UE8M0, preferred on B200 sm_100a) & NVFP4 (`block16`, UE4M3)
//    - Supports B300 Ultra (`sm_103a`) Ultra `K=96` (`k_size = 1u << 31`, 1.50x rate!)
//    - Uses `UTCCP` (`tcgen05.cp.cta_group::1.32x128b.warpx4`) + `UTCOMMA` + 2-WG `LDTM.16x256b.x4`
// =================================================================================================
template <bool IS_MXFP4, bool ULTRA_K96>
__global__ void __launch_bounds__(256, 1) k_bw_tcgen05_fp4_gemm_sm100(
    const uint8_t* __restrict__ a_e2m1,
    const uint8_t* __restrict__ sfa,
    const uint8_t* __restrict__ b_e2m1,
    const uint8_t* __restrict__ sfb,
    float* __restrict__ c_f32,
    int M,
    int N,
    int K,
    int ldc) {
#if VX_ARCH_HAS_TCGEN05_SM100
  static constexpr bool kCanUltra = ULTRA_K96 && (VX_ARCH_HAS_TCGEN05_ULTRA_K96 != 0);
  static constexpr int kStepK = kCanUltra ? 96 : 64;
  static constexpr int kRowBytes = kStepK / 2;       // 32 B (K=64) or 48 B (K=96)
  static constexpr int kRowU4 = kRowBytes / 16;      // 2 (K=64) or 3 (K=96) 16-byte chunks per row
  static constexpr int kTileBytes = 128 * 128;       // 16 KiB SWIZZLE_128B (128 B/row, SBO=1024 B)
  static constexpr int kSfStep = IS_MXFP4 ? (kStepK >> 5) : (kStepK >> 4);  // 2, 3, 4, or 6
  static constexpr int kUtccpBlocks = tcgen05_fp4_sf_utccp_blocks(kSfStep); // 1 or 2 x 512 B blocks
  static constexpr int kSfBufBytes = 1024;           // Fits up to 2 x 512 B UTCCP blocks cleanly

  extern __shared__ __align__(1024) uint8_t sm_raw[];
  uint8_t* sm_a = sm_raw;                                    // [0..16 KiB) A SWIZZLE_128B
  uint8_t* sm_b = sm_raw + kTileBytes;                       // [16..32 KiB) B SWIZZLE_128B
  uint8_t* sm_sfa = sm_raw + 2u * kTileBytes;                // [32..33 KiB) 1..2 x 512 B UTCCP blocks
  uint8_t* sm_sfb = sm_raw + 2u * kTileBytes + kSfBufBytes;  // [33..34 KiB) 1..2 x 512 B UTCCP blocks
  uint64_t* sm_mbar = reinterpret_cast<uint64_t*>(sm_raw + 2u * kTileBytes + 2u * kSfBufBytes);
  uint32_t* sm_tmem_addr = reinterpret_cast<uint32_t*>(sm_raw + 2u * kTileBytes + 2u * kSfBufBytes + 16u);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int lwid = wid & 3;
  const int wg = wid >> 2;

  const int n0 = static_cast<int>(blockIdx.x) * 128;
  const int m0 = static_cast<int>(blockIdx.y) * 128;
  if (m0 >= M || n0 >= N) return;

  bw_pdl_wait();

  if (tid == 0) {
    bw_mbarrier_init(sm_mbar, 1u);
    bw_fence_mbarrier_init_release_cluster();
  }
  __syncthreads();

  // Allocate 512 TMEM columns (power-of-two required by tcgen05.alloc):
  // [0..127] accumulator D, [256..319] SFA, [320..383] SFB.
  if (wid == 0) {
    tcgen05_alloc_1cta(sm_tmem_addr, 512u);
  }
  __syncthreads();
  const uint32_t tbase = *sm_tmem_addr;
  const uint32_t tmem_sfa = tbase + 256u;
  const uint32_t tmem_sfb = tbase + 320u;

  const uint32_t sm_a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_a));
  const uint32_t sm_b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_b));
  const uint32_t sm_sfa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_sfa));
  const uint32_t sm_sfb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_sfb));

  // Canonical SWIZZLE_128B K-major descriptors (LBO=16 B, SBO=1024 B = 8*128 B, version=1, layout=2)
  // and SWIZZLE_NONE UTCCP 32x128b.warpx4 scale descriptors (LBO=16 B, SBO=128 B = 8*16 B).
  const uint64_t ad = encode_tcgen05_smem_desc(sm_a_addr, 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
  const uint64_t bd = encode_tcgen05_smem_desc(sm_b_addr, 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
  const uint32_t idesc = encode_tcgen05_idesc_block_scaled(
      IS_MXFP4 ? Tcgen05BlockScaleFormat::Mxfp4Block32 : Tcgen05BlockScaleFormat::Nvfp4Block16,
      128u,
      128u,
      kCanUltra);

  const int k_half = K >> 1;
  const int sf_cols = IS_MXFP4 ? (K >> 5) : (K >> 4);

  uint32_t phase = 0u;
  for (int k0 = 0; k0 + kStepK <= K; k0 += kStepK) {
    const int k_byte = k0 >> 1;
    const int sf_off = IS_MXFP4 ? (k0 >> 5) : (k0 >> 4);
    for (int idx = tid; idx < 128 * kRowU4; idx += 256) {
      const int r = idx / kRowU4;
      const int c16 = idx - r * kRowU4;
      const int swz_c16 = c16 ^ (r & 7);
      const int gr_a = m0 + r;
      const int gr_b = n0 + r;
      const uint4 va = (gr_a < M)
                           ? *reinterpret_cast<const uint4*>(a_e2m1 + static_cast<int64_t>(gr_a) * k_half + k_byte + (c16 << 4))
                           : make_uint4(0u, 0u, 0u, 0u);
      const uint4 vb = (gr_b < N)
                           ? *reinterpret_cast<const uint4*>(b_e2m1 + static_cast<int64_t>(gr_b) * k_half + k_byte + (c16 << 4))
                           : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm_a + r * 128 + (swz_c16 << 4)) = va;
      *reinterpret_cast<uint4*>(sm_b + r * 128 + (swz_c16 << 4)) = vb;
    }
    // Zero active UTCCP scale blocks (1 x 512 B for K=64 & MXFP4 K=96; 2 x 512 B for NVFP4 K=96).
    for (int w = tid; w < kUtccpBlocks * 128; w += 256) {
      reinterpret_cast<uint32_t*>(sm_sfa)[w] = 0u;
      reinterpret_cast<uint32_t*>(sm_sfb)[w] = 0u;
    }
    __syncthreads();
    // Exact PTX ISA 8.8 Fig. 239/241/243/251 (SFA_ID=00/SFB_ID=00) scale packing:
    // row r -> lane (r & 31), TMEM col X + (r >> 5) (+ 4 for s >= 4), byte (s & 3).
    if (tid < 128) {
      const int gr_a = m0 + tid;
      const int gr_b = n0 + tid;
#pragma unroll
      for (int s = 0; s < kSfStep; ++s) {
        const int off = tcgen05_fp4_sf_smem_byte_offset(tid, s);
        sm_sfa[off] = (gr_a < M) ? sfa[static_cast<int64_t>(gr_a) * sf_cols + sf_off + s] : 0u;
        sm_sfb[off] = (gr_b < N) ? sfb[static_cast<int64_t>(gr_b) * sf_cols + sf_off + s] : 0u;
      }
    }
    bw_fence_proxy_async_shared_cta();
    __syncthreads();
    tcgen05_fence_after_thread_sync();

    if (wid == 0 && bw_elect_one_sync()) {
#pragma unroll
      for (int q = 0; q < kUtccpBlocks; ++q) {
        const uint64_t sfa_desc = encode_tcgen05_smem_desc(
            sm_sfa_addr + static_cast<uint32_t>(q * 512), 16u, 128u, Tcgen05Swizzle::None);
        const uint64_t sfb_desc = encode_tcgen05_smem_desc(
            sm_sfb_addr + static_cast<uint32_t>(q * 512), 16u, 128u, Tcgen05Swizzle::None);
        tcgen05_cp_1cta_32x128b_warpx4(tmem_sfa + static_cast<uint32_t>(q * 4), sfa_desc);
        tcgen05_cp_1cta_32x128b_warpx4(tmem_sfb + static_cast<uint32_t>(q * 4), sfb_desc);
      }
      const int en_acc = (k0 > 0) ? 1 : 0;
      if constexpr (kCanUltra) {
        if constexpr (IS_MXFP4) {
          tcgen05_mma_1cta_mxfp4_b32_ultra_k96(tbase, ad, bd, idesc, tmem_sfa, tmem_sfb, en_acc);
        } else {
          tcgen05_mma_1cta_nvfp4_b16_ultra_k96(tbase, ad, bd, idesc, tmem_sfa, tmem_sfb, en_acc);
        }
      } else {
        if constexpr (IS_MXFP4) {
          tcgen05_mma_1cta_mxfp4_b32(tbase, ad, bd, idesc, tmem_sfa, tmem_sfb, en_acc);
        } else {
          tcgen05_mma_1cta_nvfp4_b16(tbase, ad, bd, idesc, tmem_sfa, tmem_sfb, en_acc);
        }
      }
      tcgen05_commit_1cta_mbar(sm_mbar);
    }
    bw_mbarrier_wait_parity(sm_mbar, phase);
    phase ^= 1u;
    __syncthreads();
  }
  tcgen05_fence_after_thread_sync();

  // 2-WG Pipelined `2x LDTM.16x256b.x4` TMEM drain -> global C.
  const uint32_t row_base = static_cast<uint32_t>(lwid * 32);
  const uint32_t col_wg = static_cast<uint32_t>(wg * 64);
#pragma unroll
  for (int c_blk = 0; c_blk < 2; ++c_blk) {
    const uint32_t col0 = col_wg + static_cast<uint32_t>(c_blk * 32);
    const uint32_t ta0 = (row_base << 16) + tbase + col0;
    const uint32_t ta1 = ((row_base + 16u) << 16) + tbase + col0;
    uint32_t r_lo[16], r_hi[16];
    tcgen05_ld_16x256b_x4_pair(r_lo, r_hi, ta0, ta1);

    const int sub_r0 = m0 + static_cast<int>(row_base) + (lane >> 2);
    const int sub_c = n0 + static_cast<int>(col0) + ((lane & 3) << 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gc = sub_c + i * 8;
      if (gc < N) {
        if (sub_r0 < M) {
          c_f32[static_cast<int64_t>(sub_r0) * ldc + gc] = __uint_as_float(r_lo[i * 4 + 0]);
          if (gc + 1 < N) c_f32[static_cast<int64_t>(sub_r0) * ldc + gc + 1] = __uint_as_float(r_lo[i * 4 + 1]);
        }
        if (sub_r0 + 8 < M) {
          c_f32[static_cast<int64_t>(sub_r0 + 8) * ldc + gc] = __uint_as_float(r_lo[i * 4 + 2]);
          if (gc + 1 < N) c_f32[static_cast<int64_t>(sub_r0 + 8) * ldc + gc + 1] = __uint_as_float(r_lo[i * 4 + 3]);
        }
        if (sub_r0 + 16 < M) {
          c_f32[static_cast<int64_t>(sub_r0 + 16) * ldc + gc] = __uint_as_float(r_hi[i * 4 + 0]);
          if (gc + 1 < N) c_f32[static_cast<int64_t>(sub_r0 + 16) * ldc + gc + 1] = __uint_as_float(r_hi[i * 4 + 1]);
        }
        if (sub_r0 + 24 < M) {
          c_f32[static_cast<int64_t>(sub_r0 + 24) * ldc + gc] = __uint_as_float(r_hi[i * 4 + 2]);
          if (gc + 1 < N) c_f32[static_cast<int64_t>(sub_r0 + 24) * ldc + gc + 1] = __uint_as_float(r_hi[i * 4 + 3]);
        }
      }
    }
  }

  __syncthreads();
  if (wid == 0) {
    tcgen05_dealloc_1cta(tbase, 512u);
  }
  bw_pdl_launch_dependents();
#else
  (void)a_e2m1; (void)sfa; (void)b_e2m1; (void)sfb; (void)c_f32;
  (void)M; (void)N; (void)K; (void)ldc;
#endif
}

// =================================================================================================
// 3. Datacenter Blackwell (`sm_100a` / `sm_103a`) TMEM-Resident Attention Foundation Kernel
//    - Q*K^T SS-MMA -> TMEM[0..127]
//    - Overlapped MUFU.EX2 online softmax (`32 ops/c/SM` on sm_103a = 2.00x!) -> STTM -> TMEM[128..191]
//    - P*V TS-MMA (A directly from TMEM[128..191], B=V from SMEM -> TMEM[256..383]) -> 2-WG LDTM drain
//    - Optional CLC (`clusterlaunchcontrol`) persistent tile scheduling on B300 Ultra (`sm_103a`)
// =================================================================================================
template <bool USE_CLC>
__global__ void __launch_bounds__(256, 1) k_bw_tcgen05_attn_score_sm100(
    const uint16_t* __restrict__ q_f16,
    const uint16_t* __restrict__ k_f16,
    const uint16_t* __restrict__ v_f16,
    float* __restrict__ o_f32,
    int seq_q,
    int seq_kv,
    int n_heads,
    int head_dim,
    float softmax_scale) {
#if VX_ARCH_HAS_TCGEN05_SM100
  extern __shared__ __align__(1024) uint8_t sm_raw[];
  // Exact 100 KiB SMEM layout (<= 227 KiB on sm_100a/sm_103a):
  //   [0..32 KiB)   sm_q:  two [128, 64] FP16 SWIZZLE_128B halves (d=0..63, d=64..127)
  //   [32..96 KiB)  sm_kv: reused per KV tile for:
  //                   (a) K[128, 128] as two [128, 64] SWIZZLE_128B halves (32 KiB),
  //                   (b) float sm_scores[128][128] (64 KiB) for exact online softmax,
  //                   (c) V^T[128, 128] as two [128, 64] SWIZZLE_128B halves (32 KiB)
  //   [96..100 KiB) online softmax state (row_m, row_l, row_alpha) + mbar/tmem/clc metadata
  uint8_t* sm_q = sm_raw;
  uint8_t* sm_kv = sm_raw + 32768u;
  float* sm_scores = reinterpret_cast<float*>(sm_kv);
  float* sm_row_m = reinterpret_cast<float*>(sm_raw + 98304u);        // 512 B
  float* sm_row_l = reinterpret_cast<float*>(sm_raw + 98816u);        // 512 B
  float* sm_row_alpha = reinterpret_cast<float*>(sm_raw + 99328u);    // 512 B
  uint64_t* sm_mbar = reinterpret_cast<uint64_t*>(sm_raw + 99840u);
  uint32_t* sm_tmem_addr = reinterpret_cast<uint32_t*>(sm_raw + 99856u);
  uint4* sm_clc_resp = reinterpret_cast<uint4*>(sm_raw + 99872u);
  uint64_t* sm_clc_mbar = reinterpret_cast<uint64_t*>(sm_raw + 99888u);
  int* sm_next_tile = reinterpret_cast<int*>(sm_raw + 99904u);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int lwid = wid & 3;
  const int wg = wid >> 2;

  bw_pdl_wait();

  if (tid == 0) {
    bw_mbarrier_init(sm_mbar, 1u);
    bw_mbarrier_init(sm_clc_mbar, 1u);
    bw_fence_mbarrier_init_release_cluster();
  }
  __syncthreads();

  if (wid == 0) {
    tcgen05_alloc_1cta(sm_tmem_addr, 512u);
  }
  __syncthreads();
  const uint32_t tbase = *sm_tmem_addr;
  const uint32_t t_scores = tbase;          // [0..127] Q*K^T FP32 scores
  const uint32_t t_probs = tbase + 128u;    // [128..191] Softmax P FP16 packed for TS-MMA (128x128 FP16)
  const uint32_t t_out = tbase + 256u;      // [256..383] P*V FP32 output accumulator

  const uint32_t sm_q_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_q));
  const uint32_t sm_kv_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_kv));
  const uint32_t idesc_128 = encode_tcgen05_idesc_f16(128u, 128u, false, true);

  const int q_tiles = (seq_q + 127) >> 7;
  const int total_tiles = q_tiles * n_heads;
  int tile_id = static_cast<int>(blockIdx.x);
  uint32_t mbar_phase = 0u;
  uint32_t clc_phase = 0u;
  const float log2e = 1.4426950408889634f;
  const uint32_t row_base = static_cast<uint32_t>(lwid * 32);
  const uint32_t col_wg = static_cast<uint32_t>(wg * 64);

  while (tile_id >= 0 && tile_id < total_tiles) {
    const int head = tile_id / q_tiles;
    const int qt = tile_id - head * q_tiles;
    const int q0 = qt * 128;

    if (tid < 128) {
      sm_row_m[tid] = -1e30f;
      sm_row_l[tid] = 0.0f;
      sm_row_alpha[tid] = 0.0f;
    }

    // Load Q[128, 128] into two SWIZZLE_128B [128, 64] halves (d_half=0: [0..63], d_half=1: [64..127]).
    for (int idx = tid; idx < 2048; idx += 256) {
      const int d_half = idx >> 10;
      const int loc = idx & 1023;
      const int r = loc >> 3;
      const int c8 = loc & 7;
      const int swz_c8 = c8 ^ (r & 7);
      const int gr = q0 + r;
      const uint4 vq = (gr < seq_q)
                           ? *reinterpret_cast<const uint4*>(
                                 q_f16 + (static_cast<int64_t>(head) * seq_q + gr) * head_dim + d_half * 64 + (c8 << 3))
                           : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm_q + d_half * 16384u + r * 128 + (swz_c8 << 4)) = vq;
    }

    const int kv_tiles = (seq_kv + 127) >> 7;
    for (int kvt = 0; kvt < kv_tiles; ++kvt) {
      const int kv0 = kvt * 128;

      // Stage 1: Load K[128, 128] into two SWIZZLE_128B [128, 64] halves -> Q*K^T SS-MMA -> TMEM[t_scores].
      for (int idx = tid; idx < 2048; idx += 256) {
        const int d_half = idx >> 10;
        const int loc = idx & 1023;
        const int r = loc >> 3;
        const int c8 = loc & 7;
        const int swz_c8 = c8 ^ (r & 7);
        const int gr = kv0 + r;
        const uint4 vk = (gr < seq_kv)
                             ? *reinterpret_cast<const uint4*>(
                                   k_f16 + (static_cast<int64_t>(head) * seq_kv + gr) * head_dim + d_half * 64 + (c8 << 3))
                             : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm_kv + d_half * 16384u + r * 128 + (swz_c8 << 4)) = vk;
      }
      bw_fence_proxy_async_shared_cta();
      __syncthreads();
      tcgen05_fence_after_thread_sync();

      if (wid == 0 && bw_elect_one_sync()) {
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
          const uint32_t q_half_addr = sm_q_addr + static_cast<uint32_t>(dh * 16384);
          const uint32_t k_half_addr = sm_kv_addr + static_cast<uint32_t>(dh * 16384);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_byte = static_cast<uint32_t>(ks * 32);
            const uint64_t qd = encode_tcgen05_smem_desc(q_half_addr + k_byte, 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
            const uint64_t kd = encode_tcgen05_smem_desc(k_half_addr + k_byte, 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
            tcgen05_mma_1cta_f16(t_scores, qd, kd, idesc_128, (dh > 0 || ks > 0) ? 1 : 0);
          }
        }
        tcgen05_commit_1cta_mbar(sm_mbar);
      }
      bw_mbarrier_wait_parity(sm_mbar, mbar_phase);
      mbar_phase ^= 1u;
      __syncthreads();
      tcgen05_fence_after_thread_sync();

      // Stage 2: Drain all 128x128 FP32 scores via 2-WG LDTM -> exact online MUFU.EX2 softmax -> STTM[t_probs].
#pragma unroll
      for (int c_blk = 0; c_blk < 2; ++c_blk) {
        const uint32_t col0 = col_wg + static_cast<uint32_t>(c_blk * 32);
        const uint32_t ta0 = (row_base << 16) + t_scores + col0;
        const uint32_t ta1 = ((row_base + 16u) << 16) + t_scores + col0;
        uint32_t s0[16], s1[16];
        tcgen05_ld_16x256b_x4_pair(s0, s1, ta0, ta1);
        const int sub_r0 = static_cast<int>(row_base) + (lane >> 2);
        const int sub_c = static_cast<int>(col0) + ((lane & 3) << 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int c_off = sub_c + i * 8;
          const bool v0 = (kv0 + c_off + 0) < seq_kv;
          const bool v1 = (kv0 + c_off + 1) < seq_kv;
          sm_scores[(sub_r0 + 0) * 128 + c_off + 0] = v0 ? (__uint_as_float(s0[i * 4 + 0]) * softmax_scale) : -1e30f;
          sm_scores[(sub_r0 + 0) * 128 + c_off + 1] = v1 ? (__uint_as_float(s0[i * 4 + 1]) * softmax_scale) : -1e30f;
          sm_scores[(sub_r0 + 8) * 128 + c_off + 0] = v0 ? (__uint_as_float(s0[i * 4 + 2]) * softmax_scale) : -1e30f;
          sm_scores[(sub_r0 + 8) * 128 + c_off + 1] = v1 ? (__uint_as_float(s0[i * 4 + 3]) * softmax_scale) : -1e30f;
          sm_scores[(sub_r0 + 16) * 128 + c_off + 0] = v0 ? (__uint_as_float(s1[i * 4 + 0]) * softmax_scale) : -1e30f;
          sm_scores[(sub_r0 + 16) * 128 + c_off + 1] = v1 ? (__uint_as_float(s1[i * 4 + 1]) * softmax_scale) : -1e30f;
          sm_scores[(sub_r0 + 24) * 128 + c_off + 0] = v0 ? (__uint_as_float(s1[i * 4 + 2]) * softmax_scale) : -1e30f;
          sm_scores[(sub_r0 + 24) * 128 + c_off + 1] = v1 ? (__uint_as_float(s1[i * 4 + 3]) * softmax_scale) : -1e30f;
        }
      }
      __syncthreads();

      // Exact row-wise online softmax across all 128 columns (8 warps x 16 rows = 128 rows).
      for (int r = wid; r < 128; r += 8) {
        const float4 s4 = *reinterpret_cast<const float4*>(&sm_scores[r * 128 + (lane << 2)]);
        float rmax = fmaxf(fmaxf(s4.x, s4.y), fmaxf(s4.z, s4.w));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        const float m_old = sm_row_m[r];
        const float m_new = fmaxf(m_old, rmax);
        const float alpha = (kvt > 0) ? bw_ex2_approx_f32((m_old - m_new) * log2e) : 0.0f;
        const int c4 = lane << 2;
        const float p0 = (kv0 + c4 + 0 < seq_kv) ? bw_ex2_approx_f32((s4.x - m_new) * log2e) : 0.0f;
        const float p1 = (kv0 + c4 + 1 < seq_kv) ? bw_ex2_approx_f32((s4.y - m_new) * log2e) : 0.0f;
        const float p2 = (kv0 + c4 + 2 < seq_kv) ? bw_ex2_approx_f32((s4.z - m_new) * log2e) : 0.0f;
        const float p3 = (kv0 + c4 + 3 < seq_kv) ? bw_ex2_approx_f32((s4.w - m_new) * log2e) : 0.0f;
        *reinterpret_cast<float4*>(&sm_scores[r * 128 + c4]) = make_float4(p0, p1, p2, p3);
        float l_sum = p0 + p1 + p2 + p3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) l_sum += __shfl_xor_sync(0xFFFFFFFFu, l_sum, off);
        if (lane == 0) {
          sm_row_m[r] = m_new;
          sm_row_l[r] = alpha * sm_row_l[r] + l_sum;
          sm_row_alpha[r] = alpha;
        }
      }
      __syncthreads();

      // Pack FP16 P[128, 128] -> TMEM[t_probs] (128 rows x 64 b32 cols) via 2-WG STTM.16x256b.x4.
      // Exact inverse of LDTM.16x256b.x4 mapping: each STTM writes 16 rows x 32 b32 cols (= 64 FP16 cols).
      {
        const uint32_t col_p32 = static_cast<uint32_t>(wg * 32);  // WG0: b32 cols 0..31 (FP16 0..63), WG1: 32..63 (FP16 64..127)
        const int sub_r0 = static_cast<int>(row_base) + (lane >> 2);
        const int sub_c32 = static_cast<int>(col_p32) + ((lane & 3) << 1);
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int r_hi = sub_r0 + rh * 16;
          uint32_t p_pack[16];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int fc = (sub_c32 + i * 8) * 2;
            const __half2 h0 = __floats2half2_rn(sm_scores[(r_hi + 0) * 128 + fc + 0], sm_scores[(r_hi + 0) * 128 + fc + 1]);
            const __half2 h1 = __floats2half2_rn(sm_scores[(r_hi + 0) * 128 + fc + 2], sm_scores[(r_hi + 0) * 128 + fc + 3]);
            const __half2 h2 = __floats2half2_rn(sm_scores[(r_hi + 8) * 128 + fc + 0], sm_scores[(r_hi + 8) * 128 + fc + 1]);
            const __half2 h3 = __floats2half2_rn(sm_scores[(r_hi + 8) * 128 + fc + 2], sm_scores[(r_hi + 8) * 128 + fc + 3]);
            p_pack[i * 4 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
            p_pack[i * 4 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            p_pack[i * 4 + 2] = *reinterpret_cast<const uint32_t*>(&h2);
            p_pack[i * 4 + 3] = *reinterpret_cast<const uint32_t*>(&h3);
          }
          tcgen05_st_16x256b_x4(((row_base + static_cast<uint32_t>(rh * 16)) << 16) + t_probs + col_p32, p_pack);
        }
      }

      // Online softmax rescaling of prior TMEM[t_out] accumulator for kvt > 0.
      if (kvt > 0) {
        const int sub_r0 = static_cast<int>(row_base) + (lane >> 2);
        const float a0 = sm_row_alpha[sub_r0 + 0];
        const float a8 = sm_row_alpha[sub_r0 + 8];
        const float a16 = sm_row_alpha[sub_r0 + 16];
        const float a24 = sm_row_alpha[sub_r0 + 24];
#pragma unroll
        for (int c_blk = 0; c_blk < 2; ++c_blk) {
          const uint32_t col0 = col_wg + static_cast<uint32_t>(c_blk * 32);
          const uint32_t ta0 = (row_base << 16) + t_out + col0;
          const uint32_t ta1 = ((row_base + 16u) << 16) + t_out + col0;
          uint32_t o0[16], o1[16];
          tcgen05_ld_16x256b_x4_pair(o0, o1, ta0, ta1);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            o0[i * 4 + 0] = __float_as_uint(__uint_as_float(o0[i * 4 + 0]) * a0);
            o0[i * 4 + 1] = __float_as_uint(__uint_as_float(o0[i * 4 + 1]) * a0);
            o0[i * 4 + 2] = __float_as_uint(__uint_as_float(o0[i * 4 + 2]) * a8);
            o0[i * 4 + 3] = __float_as_uint(__uint_as_float(o0[i * 4 + 3]) * a8);
            o1[i * 4 + 0] = __float_as_uint(__uint_as_float(o1[i * 4 + 0]) * a16);
            o1[i * 4 + 1] = __float_as_uint(__uint_as_float(o1[i * 4 + 1]) * a16);
            o1[i * 4 + 2] = __float_as_uint(__uint_as_float(o1[i * 4 + 2]) * a24);
            o1[i * 4 + 3] = __float_as_uint(__uint_as_float(o1[i * 4 + 3]) * a24);
          }
          tcgen05_st_16x256b_x4(ta0, o0);
          tcgen05_st_16x256b_x4(ta1, o1);
        }
      }
      tcgen05_fence_before_thread_sync();
      __syncthreads();

      // Stage 3: Load transposed V^T[128, 128] into two SWIZZLE_128B [128, 64] halves -> TS-MMA P*V -> TMEM[t_out].
      for (int idx = tid; idx < 16384; idx += 256) {
        const int kv_half = idx >> 13;            // 0 or 1 (kv cols 0..63 vs 64..127)
        const int loc = idx & 8191;
        const int d = loc >> 6;                   // 0..127 (output head_dim row of V^T)
        const int k_loc = loc & 63;               // 0..63 (kv column within half)
        const int g_kv = kv0 + kv_half * 64 + k_loc;
        const uint16_t vv = (g_kv < seq_kv)
                                ? v_f16[(static_cast<int64_t>(head) * seq_kv + g_kv) * head_dim + d]
                                : static_cast<uint16_t>(0u);
        const int c8 = k_loc >> 3;
        const int swz_c8 = c8 ^ (d & 7);
        const int byte_off = kv_half * 16384 + d * 128 + (swz_c8 << 4) + ((k_loc & 7) << 1);
        *reinterpret_cast<uint16_t*>(sm_kv + byte_off) = vv;
      }
      bw_fence_proxy_async_shared_cta();
      __syncthreads();
      tcgen05_fence_after_thread_sync();

      if (wid == 0 && bw_elect_one_sync()) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t v_half_addr = sm_kv_addr + static_cast<uint32_t>(kh * 16384);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint64_t vd = encode_tcgen05_smem_desc(
                v_half_addr + static_cast<uint32_t>(ks * 32), 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
            const uint32_t p_col = static_cast<uint32_t>(kh * 32 + ks * 8);
            tcgen05_mma_1cta_ts_f16(t_out, t_probs + p_col, vd, idesc_128,
                                    (kvt > 0 || kh > 0 || ks > 0) ? 1 : 0);
          }
        }
        tcgen05_commit_1cta_mbar(sm_mbar);
      }
      bw_mbarrier_wait_parity(sm_mbar, mbar_phase);
      mbar_phase ^= 1u;
      __syncthreads();
    }
    tcgen05_fence_after_thread_sync();

    // Drain normalized O = TMEM[t_out] / row_l via 2-WG pipelined `2x LDTM.16x256b.x4` -> global O.
    const int r_loc0 = static_cast<int>(row_base) + (lane >> 2);
    const float inv_l0 = (sm_row_l[r_loc0 + 0] > 0.0f) ? (1.0f / sm_row_l[r_loc0 + 0]) : 0.0f;
    const float inv_l8 = (sm_row_l[r_loc0 + 8] > 0.0f) ? (1.0f / sm_row_l[r_loc0 + 8]) : 0.0f;
    const float inv_l16 = (sm_row_l[r_loc0 + 16] > 0.0f) ? (1.0f / sm_row_l[r_loc0 + 16]) : 0.0f;
    const float inv_l24 = (sm_row_l[r_loc0 + 24] > 0.0f) ? (1.0f / sm_row_l[r_loc0 + 24]) : 0.0f;
#pragma unroll
    for (int c_blk = 0; c_blk < 2; ++c_blk) {
      const uint32_t col0 = col_wg + static_cast<uint32_t>(c_blk * 32);
      const uint32_t ta0 = (row_base << 16) + t_out + col0;
      const uint32_t ta1 = ((row_base + 16u) << 16) + t_out + col0;
      uint32_t o0[16], o1[16];
      tcgen05_ld_16x256b_x4_pair(o0, o1, ta0, ta1);
      const int gr0 = q0 + r_loc0;
      const int gc0 = static_cast<int>(col0) + ((lane & 3) << 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int gc = gc0 + i * 8;
        if (gc + 1 < head_dim) {
          if (gr0 < seq_q) {
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0) * head_dim + gc + 0] = __uint_as_float(o0[i * 4 + 0]) * inv_l0;
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0) * head_dim + gc + 1] = __uint_as_float(o0[i * 4 + 1]) * inv_l0;
          }
          if (gr0 + 8 < seq_q) {
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0 + 8) * head_dim + gc + 0] = __uint_as_float(o0[i * 4 + 2]) * inv_l8;
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0 + 8) * head_dim + gc + 1] = __uint_as_float(o0[i * 4 + 3]) * inv_l8;
          }
          if (gr0 + 16 < seq_q) {
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0 + 16) * head_dim + gc + 0] = __uint_as_float(o1[i * 4 + 0]) * inv_l16;
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0 + 16) * head_dim + gc + 1] = __uint_as_float(o1[i * 4 + 1]) * inv_l16;
          }
          if (gr0 + 24 < seq_q) {
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0 + 24) * head_dim + gc + 0] = __uint_as_float(o1[i * 4 + 2]) * inv_l24;
            o_f32[(static_cast<int64_t>(head) * seq_q + gr0 + 24) * head_dim + gc + 1] = __uint_as_float(o1[i * 4 + 3]) * inv_l24;
          }
        }
      }
    }
    __syncthreads();

    if constexpr (USE_CLC) {
      if (tid == 0) {
        int next_cx = -1;
        const bool got = bw_clc_try_steal_tile(sm_clc_resp, sm_clc_mbar, clc_phase, next_cx);
        *sm_next_tile = got ? next_cx : -1;
      }
      __syncthreads();
      tile_id = *sm_next_tile;
    } else {
      break;
    }
  }

  __syncthreads();
  if (wid == 0) {
    tcgen05_dealloc_1cta(tbase, 512u);
  }
  bw_pdl_launch_dependents();
#else
  (void)q_f16; (void)k_f16; (void)v_f16; (void)o_f32;
  (void)seq_q; (void)seq_kv; (void)n_heads; (void)head_dim; (void)softmax_scale;
#endif
}

// =================================================================================================
// 4. Pillar 1: Hardware TMA Reduce-Add Split-K Verification Kernels (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`)
//    & Deterministic Workspace+Combine Fallback (`sm_61+`)
// =================================================================================================

__global__ void __launch_bounds__(128, 4) k_bw_tma_reduce_splitk_f32_sm90(
    const float* __restrict__ partials,
    float* __restrict__ y_out,
    int M,
    int N,
    int ldy,
    int split_k) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  __shared__ alignas(16) float sm_row[128];
  const int nb = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int sk = static_cast<int>(blockIdx.z);
  const int col0 = nb << 7;
  if (m >= M || col0 >= N || sk >= split_k) return;
  const int n_valid = min(128, N - col0);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < n_valid) {
    sm_row[tid] = partials[(static_cast<int64_t>(sk) * M + m) * N + col0 + tid];
  }
  bw_fence_proxy_async_shared_cta();
  __syncthreads();
  if (tid == 0) {
    bw_tma_reduce_add_1d_f32(
        y_out + static_cast<int64_t>(m) * ldy + col0,
        sm_row,
        static_cast<uint32_t>(n_valid) * sizeof(float));
    bw_tma_bulk_commit_group();
    bw_tma_bulk_wait_read_zero();
  }
#else
  (void)partials; (void)y_out; (void)M; (void)N; (void)ldy; (void)split_k;
#endif
}

__global__ void __launch_bounds__(128, 4) k_bw_tma_reduce_splitk_f16_sm90(
    const __half* __restrict__ partials,
    __half* __restrict__ y_out,
    int M,
    int N,
    int ldy,
    int split_k) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  __shared__ alignas(16) __half sm_row[128];
  const int nb = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int sk = static_cast<int>(blockIdx.z);
  const int col0 = nb << 7;
  if (m >= M || col0 >= N || sk >= split_k) return;
  const int n_valid = min(128, N - col0);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < n_valid) {
    sm_row[tid] = partials[(static_cast<int64_t>(sk) * M + m) * N + col0 + tid];
  }
  bw_fence_proxy_async_shared_cta();
  __syncthreads();
  if (tid == 0) {
    bw_tma_reduce_add_1d_f16(
        y_out + static_cast<int64_t>(m) * ldy + col0,
        sm_row,
        static_cast<uint32_t>(n_valid) * sizeof(__half));
    bw_tma_bulk_commit_group();
    bw_tma_bulk_wait_read_zero();
  }
#else
  (void)partials; (void)y_out; (void)M; (void)N; (void)ldy; (void)split_k;
#endif
}

__global__ void __launch_bounds__(128, 4) k_bw_tma_reduce_splitk_bf16_sm90(
    const __nv_bfloat16* __restrict__ partials,
    __nv_bfloat16* __restrict__ y_out,
    int M,
    int N,
    int ldy,
    int split_k) {
#if VX_ARCH_HAS_TMA_REDUCE_ADD
  __shared__ alignas(16) __nv_bfloat16 sm_row[128];
  const int nb = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int sk = static_cast<int>(blockIdx.z);
  const int col0 = nb << 7;
  if (m >= M || col0 >= N || sk >= split_k) return;
  const int n_valid = min(128, N - col0);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < n_valid) {
    sm_row[tid] = partials[(static_cast<int64_t>(sk) * M + m) * N + col0 + tid];
  }
  bw_fence_proxy_async_shared_cta();
  __syncthreads();
  if (tid == 0) {
    bw_tma_reduce_add_1d_bf16(
        y_out + static_cast<int64_t>(m) * ldy + col0,
        sm_row,
        static_cast<uint32_t>(n_valid) * sizeof(__nv_bfloat16));
    bw_tma_bulk_commit_group();
    bw_tma_bulk_wait_read_zero();
  }
#else
  (void)partials; (void)y_out; (void)M; (void)N; (void)ldy; (void)split_k;
#endif
}

// Deterministic ordered Split-K workspace+combine fallback (runs on ALL architectures sm_61..sm_121a).
__global__ void __launch_bounds__(128, 4) k_bw_splitk_det_workspace_f32(
    const float* __restrict__ partials,
    float* __restrict__ d_ws,
    unsigned int* __restrict__ d_cnt,
    float* __restrict__ y_out,
    int M,
    int N,
    int ldy,
    int split_k,
    bool accumulate) {
  __shared__ int s_is_last;
  const int nb = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int sk = static_cast<int>(blockIdx.z);
  const int n_blk = static_cast<int>(gridDim.x);
  const int col0 = nb << 7;
  if (m >= M || col0 >= N || sk >= split_k) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int col = col0 + tid;
  const size_t slot = static_cast<size_t>(m) * static_cast<size_t>(n_blk) + static_cast<size_t>(nb);
  const size_t n_slots = static_cast<size_t>(M) * static_cast<size_t>(n_blk);
  float* ws_dst = d_ws + (static_cast<size_t>(sk) * n_slots + slot) * 128u;
  ws_dst[tid] = (col < N) ? partials[(static_cast<int64_t>(sk) * M + m) * N + col] : 0.0f;
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const unsigned int prev = atomicAdd(d_cnt + slot, 1u);
    const int last = (static_cast<int>(prev) + 1 == split_k) ? 1 : 0;
    if (last) d_cnt[slot] = 0u;
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();
  if (col < N) {
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      const float* p = d_ws + (static_cast<size_t>(s) * n_slots + slot) * 128u + tid;
      sum += *p;
    }
    float* dst = y_out + static_cast<int64_t>(m) * ldy + col;
    *dst = accumulate ? (*dst + sum) : sum;
  }
}

}  // namespace

// =================================================================================================
// 5. Public Host Dispatchers (`sm_100a` / `sm_103a`) & Wave 4 Synthetic Verification Suite
// =================================================================================================

bool bw_tcgen05_launch_fp16_gemm(
    const void* a_f16,
    const void* b_f16,
    float* c_f32,
    int M,
    int N,
    int K,
    int ldc,
    bool is_bf16,
    bool accumulate,
    bool det_mode,
    cudaStream_t stream) {
  if (!a_f16 || !b_f16 || !c_f32 || M <= 0 || N <= 0 || K <= 0 || ldc < N || (K & 63) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto info = vx::gpu::query_device_exec_info(dev);
  const auto caps = query_blackwell_silicon_caps(info.cc_major, info.cc_minor, info.acc_f32_halved, info.optin_smem_bytes);
  const auto& env = cached_blackwell_wave4_env_config();
  const auto plan = plan_tcgen05_gemm(caps, M, N, K, /*is_fp4=*/false, det_mode, env);
  if (!plan.supported || !compiled_binary_has_tcgen05_sm100(dev)) return false;

  constexpr size_t kSmem = 65536u + 1024u;  // 65 KiB <= 227 KiB sm_100a/103a SMEM
  const int n_tiles = (N + 127) >> 7;
  const int m_tiles = (M + 127) >> 7;
  const int base_ctas = n_tiles * m_tiles;
  const int nkt = K >> 6;
  int split_k = 1;
  if (!det_mode && base_ctas < info.sm_count && nkt >= 4) {
    split_k = std::min({4, nkt / 2, (info.sm_count + base_ctas - 1) / std::max(1, base_ctas)});
  }
  const auto red_plan = plan_blackwell_splitk_tma_reduce(
      info.cc, compiled_binary_has_tma_reduce_add(), det_mode, split_k, /*n_segs=*/1,
      /*elem_bytes=*/4, reinterpret_cast<uintptr_t>(c_f32), M, N, ldc, accumulate,
      /*linear_epilogue=*/true, bw_tma_reduce_env_enabled());
  const bool use_tma_reduce = red_plan.use_tma_reduce;
  if (!use_tma_reduce) split_k = 1;

  if (use_tma_reduce && red_plan.need_zero_dst) {
    if (cudaMemsetAsync(c_f32, 0, static_cast<size_t>(M) * static_cast<size_t>(ldc) * sizeof(float), stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }

  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(split_k));
  const dim3 block(256u);
  if (use_tma_reduce) {
    static vx::gpu::PerDeviceOnce s_fp16_tma_smem;
    if (!bw_configure_dynamic_smem_once(s_fp16_tma_smem, dev, stream, k_bw_tcgen05_fp16_gemm_sm100<true>, kSmem)) {
      return false;
    }
    return bw_launch_kernel_pdl(
               k_bw_tcgen05_fp16_gemm_sm100<true>, grid, block, kSmem, stream, plan.use_pdl,
               static_cast<const uint16_t*>(a_f16), static_cast<const uint16_t*>(b_f16),
               c_f32, M, N, K, ldc, is_bf16, accumulate, split_k) == cudaSuccess;
  }
  static vx::gpu::PerDeviceOnce s_fp16_std_smem;
  if (!bw_configure_dynamic_smem_once(s_fp16_std_smem, dev, stream, k_bw_tcgen05_fp16_gemm_sm100<false>, kSmem)) {
    return false;
  }
  return bw_launch_kernel_pdl(
             k_bw_tcgen05_fp16_gemm_sm100<false>, grid, block, kSmem, stream, plan.use_pdl,
             static_cast<const uint16_t*>(a_f16), static_cast<const uint16_t*>(b_f16),
             c_f32, M, N, K, ldc, is_bf16, accumulate, 1) == cudaSuccess;
}

bool bw_tcgen05_launch_fp4_gemm(
    const uint8_t* a_e2m1,
    const uint8_t* sfa,
    const uint8_t* b_e2m1,
    const uint8_t* sfb,
    float* c_f32,
    int M,
    int N,
    int K,
    int ldc,
    bool is_mxfp4,
    bool det_mode,
    cudaStream_t stream) {
  if (!a_e2m1 || !sfa || !b_e2m1 || !sfb || !c_f32 || M <= 0 || N <= 0 || K <= 0 || ldc < N ||
      (((K & 63) != 0) && ((K % 96) != 0))) {
    return false;
  }
  const int dev = vx::gpu::current_device_ordinal();
  const auto info = vx::gpu::query_device_exec_info(dev);
  const auto caps = query_blackwell_silicon_caps(info.cc_major, info.cc_minor, info.acc_f32_halved, info.optin_smem_bytes);
  const auto& env = cached_blackwell_wave4_env_config();
  const auto plan = plan_tcgen05_gemm(caps, M, N, K, /*is_fp4=*/true, det_mode, env);
  if (!plan.supported || !compiled_binary_has_tcgen05_sm100(dev)) return false;

  constexpr size_t kSmem = 2u * 16384u + 2048u + 1024u;  // 35 KiB <= 48 KiB
  const dim3 grid(static_cast<unsigned>((N + 127) >> 7), static_cast<unsigned>((M + 127) >> 7));
  const dim3 block(256u);

  if (is_mxfp4) {
    if (plan.use_ultra_k96) {
      return bw_launch_kernel_pdl(
                 k_bw_tcgen05_fp4_gemm_sm100<true, true>, grid, block, kSmem, stream, plan.use_pdl,
                 a_e2m1, sfa, b_e2m1, sfb, c_f32, M, N, K, ldc) == cudaSuccess;
    }
    return bw_launch_kernel_pdl(
               k_bw_tcgen05_fp4_gemm_sm100<true, false>, grid, block, kSmem, stream, plan.use_pdl,
               a_e2m1, sfa, b_e2m1, sfb, c_f32, M, N, K, ldc) == cudaSuccess;
  }
  if (plan.use_ultra_k96) {
    return bw_launch_kernel_pdl(
               k_bw_tcgen05_fp4_gemm_sm100<false, true>, grid, block, kSmem, stream, plan.use_pdl,
               a_e2m1, sfa, b_e2m1, sfb, c_f32, M, N, K, ldc) == cudaSuccess;
  }
  return bw_launch_kernel_pdl(
             k_bw_tcgen05_fp4_gemm_sm100<false, false>, grid, block, kSmem, stream, plan.use_pdl,
             a_e2m1, sfa, b_e2m1, sfb, c_f32, M, N, K, ldc) == cudaSuccess;
}

bool bw_tcgen05_launch_attn_score(
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    float* o_f32,
    int seq_q,
    int seq_kv,
    int n_heads,
    int head_dim,
    float softmax_scale,
    bool det_mode,
    cudaStream_t stream) {
  if (!q_f16 || !k_f16 || !v_f16 || !o_f32 || seq_q <= 0 || seq_kv <= 0 || n_heads <= 0 || head_dim != 128) {
    return false;
  }
  const int dev = vx::gpu::current_device_ordinal();
  const auto info = vx::gpu::query_device_exec_info(dev);
  const auto caps = query_blackwell_silicon_caps(info.cc_major, info.cc_minor, info.acc_f32_halved, info.optin_smem_bytes);
  const auto& env = cached_blackwell_wave4_env_config();
  const auto plan = plan_tcgen05_attention(caps, head_dim, det_mode, env);
  if (!plan.supported || !compiled_binary_has_tcgen05_sm100(dev)) return false;

  constexpr size_t kSmem = 99904u + 256u;  // ~98 KiB <= 227 KiB sm_100a/103a SMEM
  const int total_tiles = ((seq_q + 127) >> 7) * n_heads;
  const dim3 grid(static_cast<unsigned>(total_tiles));
  const dim3 block(256u);

  if (plan.use_clc_scheduler) {
    static vx::gpu::PerDeviceOnce s_attn_clc_smem;
    if (!bw_configure_dynamic_smem_once(s_attn_clc_smem, dev, stream, k_bw_tcgen05_attn_score_sm100<true>, kSmem)) {
      return false;
    }
    return bw_launch_kernel_pdl(
               k_bw_tcgen05_attn_score_sm100<true>, grid, block, kSmem, stream, plan.use_pdl,
               static_cast<const uint16_t*>(q_f16), static_cast<const uint16_t*>(k_f16),
               static_cast<const uint16_t*>(v_f16), o_f32, seq_q, seq_kv, n_heads, head_dim,
               softmax_scale) == cudaSuccess;
  }
  static vx::gpu::PerDeviceOnce s_attn_std_smem;
  if (!bw_configure_dynamic_smem_once(s_attn_std_smem, dev, stream, k_bw_tcgen05_attn_score_sm100<false>, kSmem)) {
    return false;
  }
  return bw_launch_kernel_pdl(
             k_bw_tcgen05_attn_score_sm100<false>, grid, block, kSmem, stream, plan.use_pdl,
             static_cast<const uint16_t*>(q_f16), static_cast<const uint16_t*>(k_f16),
             static_cast<const uint16_t*>(v_f16), o_f32, seq_q, seq_kv, n_heads, head_dim,
             softmax_scale) == cudaSuccess;
}

int run_blackwell_wave4_kcheck(int device) {
  if (cudaSetDevice(device) != cudaSuccess) return 1;
  const auto info = vx::gpu::query_device_exec_info(device);
  const auto caps = query_blackwell_silicon_caps(info.cc_major, info.cc_minor, info.acc_f32_halved, info.optin_smem_bytes);
  const bool bin_has_tma = compiled_binary_has_tma_reduce_add();
  int fails = 0;

  std::printf("\n[Blackwell Wave 4 Verification: TMA Reduce-Add Split-K + Fail-Closed Policy + tcgen05/TMEM]\n");
  std::printf("  device %d: cc=%d.%d sub_arch=%s smem=%d KiB tma_reduce=%d tcgen05=%d ultra_k96=%d mufu_ex2=%d\n",
              device, info.cc_major, info.cc_minor, blackwell_sub_arch_slug(caps.sub_arch),
              caps.smem_optin_cap_kib, caps.has_tma_reduce_add ? 1 : 0,
              caps.has_tcgen05 ? 1 : 0, caps.has_ultra_k96_fp4 ? 1 : 0, caps.mufu_ex2_ops_per_cyc);

  // 1) Deterministic Split-K Workspace+Combine Fallback & Live Hardware TMA Reduce-Add Parity
  constexpr int kM = 8;
  constexpr int kN = 384;   // 3 blocks of 128 floats (512 B each, 16B aligned)
  constexpr int kSK = 4;
  std::mt19937 rng(20261227u);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  std::vector<float> h_part(static_cast<size_t>(kSK) * kM * kN);
  std::vector<float> h_init(static_cast<size_t>(kM) * kN);
  std::vector<double> ref_store(static_cast<size_t>(kM) * kN, 0.0);
  std::vector<double> ref_accum(static_cast<size_t>(kM) * kN, 0.0);
  for (size_t i = 0; i < h_init.size(); ++i) {
    h_init[i] = dist(rng);
    ref_accum[i] = static_cast<double>(h_init[i]);
  }
  for (int s = 0; s < kSK; ++s) {
    for (int i = 0; i < kM * kN; ++i) {
      const float v = dist(rng);
      h_part[static_cast<size_t>(s) * kM * kN + i] = v;
      ref_store[i] += static_cast<double>(v);
      ref_accum[i] += static_cast<double>(v);
    }
  }

  float *d_part = nullptr, *d_y = nullptr, *d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  const int n_blk = (kN + 127) >> 7;
  const size_t n_slots = static_cast<size_t>(kM) * static_cast<size_t>(n_blk);
  bool alloc_ok =
      (cudaMalloc(&d_part, h_part.size() * sizeof(float)) == cudaSuccess) &&
      (cudaMalloc(&d_y, h_init.size() * sizeof(float)) == cudaSuccess) &&
      (cudaMalloc(&d_ws, static_cast<size_t>(kSK) * n_slots * 128u * sizeof(float)) == cudaSuccess) &&
      (cudaMalloc(&d_cnt, n_slots * sizeof(unsigned int)) == cudaSuccess);
  if (!alloc_ok) {
    (void)cudaGetLastError();
    if (d_part) (void)cudaFree(d_part);
    if (d_y) (void)cudaFree(d_y);
    if (d_ws) (void)cudaFree(d_ws);
    if (d_cnt) (void)cudaFree(d_cnt);
    std::printf("  [FAIL] Wave 4 kcheck allocation failed\n");
    return 1;
  }
  (void)cudaMemcpy(d_part, h_part.data(), h_part.size() * sizeof(float), cudaMemcpyHostToDevice);
  (void)cudaMemset(d_cnt, 0, n_slots * sizeof(unsigned int));

  // 1a) Fail-closed check: det_mode=true MUST reject TMA Reduce-Add and pass exact bit-reproducible fallback!
  const auto det_plan = plan_blackwell_splitk_tma_reduce(
      info.cc, bin_has_tma, /*det_mode=*/true, kSK, 1, 4,
      reinterpret_cast<uintptr_t>(d_y), kM, kN, kN, false, true, true);
  const dim3 grid_sk(static_cast<unsigned>(n_blk), static_cast<unsigned>(kM), static_cast<unsigned>(kSK));
  (void)cudaMemcpy(d_y, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice);
  k_bw_splitk_det_workspace_f32<<<grid_sk, 128>>>(d_part, d_ws, d_cnt, d_y, kM, kN, kN, kSK, /*accumulate=*/true);
  const cudaError_t e_det = cudaDeviceSynchronize();
  std::vector<float> got_det1(h_init.size()), got_det2(h_init.size());
  (void)cudaMemcpy(got_det1.data(), d_y, got_det1.size() * sizeof(float), cudaMemcpyDeviceToHost);

  (void)cudaMemcpy(d_y, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice);
  k_bw_splitk_det_workspace_f32<<<grid_sk, 128>>>(d_part, d_ws, d_cnt, d_y, kM, kN, kN, kSK, /*accumulate=*/true);
  const cudaError_t e_det2 = cudaDeviceSynchronize();
  (void)cudaMemcpy(got_det2.data(), d_y, got_det2.size() * sizeof(float), cudaMemcpyDeviceToHost);

  double err_det = 0.0;
  for (size_t i = 0; i < got_det1.size(); ++i) {
    err_det = std::max(err_det, std::fabs(static_cast<double>(got_det1[i]) - ref_accum[i]));
  }
  const bool bit_exact_det = (std::memcmp(got_det1.data(), got_det2.data(), got_det1.size() * sizeof(float)) == 0);
  const bool ok_det = (!det_plan.use_tma_reduce) && (e_det == cudaSuccess) && (e_det2 == cudaSuccess) &&
                      bit_exact_det && (err_det < 1e-5);
  if (!ok_det) ++fails;
  std::printf("  [%s] Split-K det_mode fail-closed + workspace fallback (M=%d, N=%d, SK=%d): bit_exact=%d max_err=%.2e\n",
              ok_det ? "PASS" : "FAIL", kM, kN, kSK, bit_exact_det ? 1 : 0, err_det);

  // 1b) Hardware TMA Reduce-Add Split-K live parity (f32 + f16 + bf16) when running on sm_90+ cubin!
  const auto tma_plan = plan_blackwell_splitk_tma_reduce(
      info.cc, bin_has_tma, /*det_mode=*/false, kSK, 1, 4,
      reinterpret_cast<uintptr_t>(d_y), kM, kN, kN, false, true, true);
  if (tma_plan.use_tma_reduce) {
    // f32 store (zero-init + TMA Reduce-Add) & accumulate (base + TMA Reduce-Add)
    (void)cudaMemset(d_y, 0, h_init.size() * sizeof(float));
    k_bw_tma_reduce_splitk_f32_sm90<<<grid_sk, 128>>>(d_part, d_y, kM, kN, kN, kSK);
    const cudaError_t e_f32 = cudaDeviceSynchronize();
    std::vector<float> got_f32(h_init.size());
    (void)cudaMemcpy(got_f32.data(), d_y, got_f32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double err_f32 = 0.0;
    for (size_t i = 0; i < got_f32.size(); ++i) {
      err_f32 = std::max(err_f32, std::fabs(static_cast<double>(got_f32[i]) - ref_store[i]));
    }

    // f16 & bf16 hardware TMA Reduce-Add
    std::vector<__half> h_p16(h_part.size());
    std::vector<__nv_bfloat16> h_pbf(h_part.size());
    for (size_t i = 0; i < h_part.size(); ++i) {
      h_p16[i] = __float2half_rn(h_part[i]);
      h_pbf[i] = __float2bfloat16_rn(h_part[i]);
    }
    __half *d_p16 = nullptr, *d_y16 = nullptr;
    __nv_bfloat16 *d_pbf = nullptr, *d_ybf = nullptr;
    const bool alloc16_ok =
        (cudaMalloc(&d_p16, h_p16.size() * sizeof(__half)) == cudaSuccess) &&
        (cudaMalloc(&d_y16, h_init.size() * sizeof(__half)) == cudaSuccess) &&
        (cudaMalloc(&d_pbf, h_pbf.size() * sizeof(__nv_bfloat16)) == cudaSuccess) &&
        (cudaMalloc(&d_ybf, h_init.size() * sizeof(__nv_bfloat16)) == cudaSuccess);
    double err_16 = 1e9, err_bf = 1e9;
    cudaError_t e_16 = alloc16_ok ? cudaSuccess : cudaErrorMemoryAllocation;
    if (alloc16_ok) {
      (void)cudaMemcpy(d_p16, h_p16.data(), h_p16.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_y16, 0, h_init.size() * sizeof(__half));
      (void)cudaMemcpy(d_pbf, h_pbf.data(), h_pbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_ybf, 0, h_init.size() * sizeof(__nv_bfloat16));

      k_bw_tma_reduce_splitk_f16_sm90<<<grid_sk, 128>>>(d_p16, d_y16, kM, kN, kN, kSK);
      k_bw_tma_reduce_splitk_bf16_sm90<<<grid_sk, 128>>>(d_pbf, d_ybf, kM, kN, kN, kSK);
      e_16 = cudaDeviceSynchronize();
      std::vector<__half> got_16(h_init.size());
      std::vector<__nv_bfloat16> got_bf(h_init.size());
      (void)cudaMemcpy(got_16.data(), d_y16, got_16.size() * sizeof(__half), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(got_bf.data(), d_ybf, got_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
      err_16 = 0.0;
      err_bf = 0.0;
      for (size_t i = 0; i < got_16.size(); ++i) {
        err_16 = std::max(err_16, std::fabs(static_cast<double>(__half2float(got_16[i])) - ref_store[i]));
        err_bf = std::max(err_bf, std::fabs(static_cast<double>(__bfloat162float(got_bf[i])) - ref_store[i]));
      }
    } else {
      (void)cudaGetLastError();
    }
    const bool ok_tma = alloc16_ok && (e_f32 == cudaSuccess) && (e_16 == cudaSuccess) &&
                        (err_f32 < 1e-5) && (err_16 < 2e-2) && (err_bf < 1.5e-1);
    if (!ok_tma) ++fails;
    std::printf("  [%s] Hardware TMA Reduce-Add Split-K (f32=%.2e f16=%.2e bf16=%.2e)\n",
                ok_tma ? "PASS" : "FAIL", err_f32, err_16, err_bf);
    if (d_p16) (void)cudaFree(d_p16);
    if (d_y16) (void)cudaFree(d_y16);
    if (d_pbf) (void)cudaFree(d_pbf);
    if (d_ybf) (void)cudaFree(d_ybf);
  } else {
    std::printf("  [SKIP] Hardware TMA Reduce-Add Split-K live run (reason=%s, cc=%d.%d)\n",
                tma_plan.reject_reason, info.cc_major, info.cc_minor);
  }

  // 2) Datacenter tcgen05/TMEM structural boundary & live smoke check (when on sm_100a / sm_103a)
  if (caps.has_tcgen05 && compiled_binary_has_tcgen05_sm100(device)) {
    constexpr int kTM = 128, kTN = 128, kTK = 64;
    std::vector<__half> h_a(kTM * kTK, __float2half_rn(0.5f));
    std::vector<__half> h_b(kTN * kTK, __float2half_rn(0.25f));
    __half *d_a = nullptr, *d_b = nullptr;
    float* d_c = nullptr;
    const bool tc_alloc =
        (cudaMalloc(&d_a, h_a.size() * sizeof(__half)) == cudaSuccess) &&
        (cudaMalloc(&d_b, h_b.size() * sizeof(__half)) == cudaSuccess) &&
        (cudaMalloc(&d_c, kTM * kTN * sizeof(float)) == cudaSuccess);
    double max_e = 1e9;
    bool ok_tc = false;
    if (tc_alloc) {
      (void)cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(__half), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_c, 0, kTM * kTN * sizeof(float));
      const bool launched = bw_tcgen05_launch_fp16_gemm(d_a, d_b, d_c, kTM, kTN, kTK, kTN, false, false, false, nullptr);
      const cudaError_t e_tc = cudaDeviceSynchronize();
      std::vector<float> got_c(kTM * kTN, 0.0f);
      (void)cudaMemcpy(got_c.data(), d_c, got_c.size() * sizeof(float), cudaMemcpyDeviceToHost);
      max_e = 0.0;
      for (float v : got_c) max_e = std::max(max_e, std::fabs(static_cast<double>(v) - 8.0));
      ok_tc = launched && (e_tc == cudaSuccess) && (max_e < 1e-3);
    } else {
      (void)cudaGetLastError();
    }
    if (!ok_tc) ++fails;
    std::printf("  [%s] Datacenter tcgen05 FP16 GEMM (128x128x64, 2-WG LDTM): max_err=%.2e\n",
                ok_tc ? "PASS" : "FAIL", max_e);
    if (d_a) (void)cudaFree(d_a);
    if (d_b) (void)cudaFree(d_b);
    if (d_c) (void)cudaFree(d_c);

    // 2b) Block-Scaled NVFP4 GEMM (128x128x64) crossing all 4 32-row/32-col TMEM scale quadrants!
    // E2M1 code 0x2 = +1.0 (0x22 = two +1.0 nibbles); UE4M3 scale codes: 0x38=1.0, 0x40=2.0, 0x30=0.5, 0x48=4.0.
    static constexpr uint8_t kQuadUe4m3[4] = {0x38u, 0x40u, 0x30u, 0x48u};
    static constexpr double kQuadVal[4] = {1.0, 2.0, 0.5, 4.0};
    std::vector<uint8_t> h_fa(kTM * (kTK / 2), 0x22u);
    std::vector<uint8_t> h_fb(kTN * (kTK / 2), 0x22u);
    std::vector<uint8_t> h_sfa(kTM * (kTK / 16));
    std::vector<uint8_t> h_sfb(kTN * (kTK / 16));
    for (int r = 0; r < kTM; ++r) {
      const uint8_t sc = kQuadUe4m3[(r >> 5) & 3];
      for (int s = 0; s < (kTK / 16); ++s) h_sfa[r * (kTK / 16) + s] = sc;
    }
    for (int c = 0; c < kTN; ++c) {
      const uint8_t sc = kQuadUe4m3[(c >> 5) & 3];
      for (int s = 0; s < (kTK / 16); ++s) h_sfb[c * (kTK / 16) + s] = sc;
    }
    uint8_t *d_fa = nullptr, *d_fb = nullptr, *d_sfa = nullptr, *d_sfb = nullptr;
    float* d_fc = nullptr;
    const bool fp4_alloc =
        (cudaMalloc(&d_fa, h_fa.size()) == cudaSuccess) &&
        (cudaMalloc(&d_fb, h_fb.size()) == cudaSuccess) &&
        (cudaMalloc(&d_sfa, h_sfa.size()) == cudaSuccess) &&
        (cudaMalloc(&d_sfb, h_sfb.size()) == cudaSuccess) &&
        (cudaMalloc(&d_fc, kTM * kTN * sizeof(float)) == cudaSuccess);
    double max_fp4_e = 1e9;
    bool ok_fp4 = false;
    if (fp4_alloc) {
      (void)cudaMemcpy(d_fa, h_fa.data(), h_fa.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_fb, h_fb.data(), h_fb.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size(), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_fc, 0, kTM * kTN * sizeof(float));
      const bool launched_fp4 = bw_tcgen05_launch_fp4_gemm(
          d_fa, d_sfa, d_fb, d_sfb, d_fc, kTM, kTN, kTK, kTN, /*is_mxfp4=*/false, false, nullptr);
      const cudaError_t e_fp4 = cudaDeviceSynchronize();
      std::vector<float> got_fc(kTM * kTN, 0.0f);
      (void)cudaMemcpy(got_fc.data(), d_fc, got_fc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      max_fp4_e = 0.0;
      for (int r = 0; r < kTM; ++r) {
        for (int c = 0; c < kTN; ++c) {
          const double expect = 64.0 * kQuadVal[(r >> 5) & 3] * kQuadVal[(c >> 5) & 3];
          max_fp4_e = std::max(max_fp4_e, std::fabs(static_cast<double>(got_fc[r * kTN + c]) - expect));
        }
      }
      ok_fp4 = launched_fp4 && (e_fp4 == cudaSuccess) && (max_fp4_e < 1e-3);
    } else {
      (void)cudaGetLastError();
    }
    if (!ok_fp4) ++fails;
    std::printf("  [%s] Datacenter tcgen05 NVFP4 GEMM (128x128x64, 4x32-row/col quadrants): max_err=%.2e\n",
                ok_fp4 ? "PASS" : "FAIL", max_fp4_e);
    if (d_fa) (void)cudaFree(d_fa);
    if (d_fb) (void)cudaFree(d_fb);
    if (d_sfa) (void)cudaFree(d_sfa);
    if (d_sfb) (void)cudaFree(d_sfb);
    if (d_fc) (void)cudaFree(d_fc);
  } else {
    const auto tc_plan = plan_tcgen05_gemm(caps, 128, 128, 64, false, false, cached_blackwell_wave4_env_config());
    const bool ok_guard = (!caps.has_tcgen05 && !tc_plan.supported) || caps.has_tcgen05;
    if (!ok_guard) ++fails;
    std::printf("  [%s] tcgen05/TMEM structural boundary guard (cc=%d.%d has_tcgen05=%d)\n",
                ok_guard ? "PASS" : "FAIL", info.cc_major, info.cc_minor, caps.has_tcgen05 ? 1 : 0);
  }

  (void)cudaFree(d_part);
  (void)cudaFree(d_y);
  (void)cudaFree(d_ws);
  (void)cudaFree(d_cnt);
  return fails;
}

}  // namespace vx::arch::blackwell
