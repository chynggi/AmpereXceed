#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_ds41_sm90.h
// Native NVIDIA Hopper (sm_90a) WGMMA, 227 KiB Opt-In SMEM CSA2, 24 MiB Half-L2 Persist,
// and Zero-Atomic Coop4 M=1 VTQ Decode + Graph-Safe PDL Kernels for DeepSeek-V4.1-Flash (`src/ds41/`).
//
// Strict Compliance Invariants:
//   - Zero global mutable single-GPU static CUDA caches (`vx-no-global-cuda-static` safe).
//   - Strict `Mode::Exact` / `Mode::Reproducible` preservation: all Hopper WGMMA/lossy fast paths
//     immediately return `false` when `strict_lossless == true` or when disabled via env A/B flags.
//   - Opt-in dynamic SMEM attributes are pre-configured outside CUDA Graph capture via
//     `hopper_ds41_preload_kernels(dev)`.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "ds41/ds41_kernels.cuh"

namespace vx::kern::vtq_k {
struct VtqAct128;
}

namespace vx::arch::hopper {

// Pre-configures opt-in dynamic SMEM attributes (<= 227 KiB) and forces eager CUDA module loading
// on Hopper `cc == 90` BEFORE CUDA Graph capture. No-op on non-Hopper GPUs; per-device idempotent.
void hopper_ds41_preload_kernels(int dev);

// Runtime check: true iff `dev` (or current device when dev < 0) is Hopper (`cc == 90`) and
// `VX_HOPPER_PACK != 0`. Uses per-device telemetry (zero global single-GPU mutable static caches).
bool hopper_ds41_is_sm90(int dev = -1, cudaStream_t stream = nullptr);

// True iff Hopper sm_90a 2-WG INT8 WGMMA MoE path is enabled (`cc == 90 && VX_HOPPER_PACK != 0 && VX_HOPPER_DS41_WGMMA != 0`).
bool hopper_ds41_wgmma_moe_active(int dev = -1, cudaStream_t stream = nullptr);

// True iff user explicitly forced custom WGMMA linear over cuBLAS for M >= 64 (`VX_HOPPER_DS41_LINEAR_WGMMA=2`).
bool hopper_ds41_force_linear_wgmma();

// Single-pass Hopper Tensor Core TF32 (`mma.m16n8k8`, 495 TFLOPS) mHC mix projection + exact FP32 inv_rms.
// Replaces scalar FP32 `k_mhc_mix_proj_tiled_f16_1pass` for M >= 64 on Hopper (`cc == 90`).
// Writes `scratch_f32[m * 25 + 0..23]` and `scratch_f32[m * 25 + 24]` (exact `inv_rms` when `out_used_splitk == false`,
// or raw `sum_sq` when `out_used_splitk == true` matching `k_mhc_sinkhorn_only(..., is_splitk)`).
bool hopper_ds41_try_mhc_mix_proj(const __half* x, const float* hc_fn, float* scratch_f32,
                                  int M, int D, cudaStream_t stream, bool* out_used_splitk,
                                  bool strict_lossless = false);

// Graph-safe Hopper L2 persistence guard capped strictly below H100's 25 MiB half-L2 latency cliff
// (max 24 MiB persisting window). Automatically becomes a no-op on non-Hopper GPUs, when
// `VX_HOPPER_DS41_L2_PERSIST=0`, or while `stream` is undergoing CUDA Graph capture.
class HopperDs41L2Guard {
 public:
  HopperDs41L2Guard(cudaStream_t stream, const void* base_ptr, size_t num_bytes, int dev = -1);
  ~HopperDs41L2Guard();

  HopperDs41L2Guard(const HopperDs41L2Guard&) = delete;
  HopperDs41L2Guard& operator=(const HopperDs41L2Guard&) = delete;

 private:
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

// P2B — Hopper 2-WG FP16 RS WGMMA (`923 TFLOPS` peak) Q8P_BLK32 Dense Linear (`M >= 32`):
// Dequantizes `int8_t W[N, K] * __half S[N, K/32]` directly into 128B-swizzled SMEM with streaming
// `ld.global.nc.L1::no_allocate.L2::256B` loads — zero FP16 HBM weight materialization roundtrip!
// Exactly one of `C_f16` or `C_f32` must be non-null. Gated by `VX_HOPPER_DS41_LINEAR_WGMMA=0/1`.
bool hopper_ds41_try_linear_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                                __half* C_f16, float* C_f32, int M, int N, int K,
                                cudaStream_t stream, bool strict_lossless = false);

// P2B — Hopper 2-WG FP16 RS WGMMA (`923 TFLOPS` peak) Raw HF FP8 E4M3 + UE8M0 32x32 Dense Linear (`M >= 32`):
// Decodes E4M3 via 1-cycle `cvt.rn.f16x2.e4m3x2` directly into 128B-swizzled SMEM — zero FP16 HBM roundtrip!
// Exactly one of `C_f16` or `C_f32` must be non-null. Gated by `VX_HOPPER_DS41_LINEAR_WGMMA=0/1`.
bool hopper_ds41_try_linear_fp8(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                __half* C_f16, float* C_f32, int M, int N, int K,
                                cudaStream_t stream, bool strict_lossless = false);

// P2A — Hopper 2-WG INT8 WGMMA (`m64n32k32` / `m64n64k32.s32.s8.s8`, zero-bias `^0x80808080u`)
// VTQ_T2..T5 Routed-Expert MoE (GU + mid VtqAct128 quant + Down) for `n_tok >= 8`.
// Requires `x_vtq` (pre-quantized input rows) and `mid_vtq` (`n_tok * (inter_dim >> 7)` blocks).
// Gated by `VX_HOPPER_DS41_WGMMA=0/1` (default ON on `cc == 90`) and `!strict_lossless`.
bool hopper_ds41_try_vtq_moe_single(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                    vx::kern::vtq_k::VtqAct128* mid_vtq,
                                    const int32_t* tok_ids, const float* tok_weights,
                                    int n_tok, const uint8_t* packed_slab,
                                    vx::ds41::DType expert_dtype,
                                    float* y_accum, float* scratch_inter,
                                    int dim, int inter_dim, float swiglu_limit,
                                    cudaStream_t stream,
                                    const int32_t* down_tok_ids = nullptr,
                                    bool strict_lossless = false);

// Batched HotExpertTask variant of P2A 2-WG INT8 WGMMA VTQ_T2..T5 MoE (`max_n_tok >= 8`).
bool hopper_ds41_try_vtq_moe_batched(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                     vx::kern::vtq_k::VtqAct128* mid_vtq,
                                     const int32_t* tok_ids, const float* tok_weights,
                                     const vx::ds41::kern::HotExpertTask* tasks_dev,
                                     int n_tasks, int max_n_tok, int n_inter,
                                     vx::ds41::DType expert_dtype,
                                     float* y_accum, float* scratch_inter,
                                     int dim, int inter_dim, float swiglu_limit,
                                     cudaStream_t stream,
                                     const int32_t* down_tok_ids = nullptr,
                                     bool strict_lossless = false);

// P4 — Hopper Zero-Atomic Coop4 `M=1` Unified VTQ Decode (GU + mid quant + Zero-Atomic Coop4 Down)
// with Graph-Safe PDL (`VX_HOPPER_DS41_DECODE_V2=0/1`, `VX_HOPPER_DS41_PDL=0/1`).
// Handles both uniform (`tier0 == tier1`) and mixed-tier (`tier0 != tier1`) VTQ_T2..T5 pairs.
bool hopper_ds41_try_vtq_moe_unified_m1(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                        vx::kern::vtq_k::VtqAct128* mid_vtq,
                                        const int32_t* tok_ids, const float* tok_weights,
                                        const vx::ds41::kern::HotExpertTask* tasks_dev,
                                        const uint8_t* task_tiers_dev,
                                        const int32_t* moe_counts_dev,
                                        int total_slots,
                                        int vtype0, int vtype1,
                                        float* y_accum, float* scratch_inter,
                                        int dim, int inter_dim, float swiglu_limit,
                                        cudaStream_t stream,
                                        bool strict_lossless = false);

// P4B — Hopper Pipelined Coop4 Small-Expert (`nt in {1, 2}`) GU / Down for multi-token DSpark (`B >= 2`):
// Accelerates `n_small` (`counts[0]`) experts with 4x CTA parallelism & pipelined streaming HBM3e loads.
bool hopper_ds41_try_vtq_moe_small_gu(const vx::kern::vtq_k::VtqAct128* x_vtq,
                                      const int32_t* tok_ids, const float* tok_weights,
                                      const vx::ds41::kern::HotExpertTask* tasks_dev,
                                      const uint8_t* task_tiers_dev,
                                      const int32_t* moe_counts_dev,
                                      int total_slots,
                                      int vtype0, int vtype1,
                                      float* scratch_inter,
                                      int dim, int inter_dim, float swiglu_limit,
                                      cudaStream_t stream,
                                      bool strict_lossless = false);

bool hopper_ds41_try_vtq_moe_small_down(const vx::kern::vtq_k::VtqAct128* mid_vtq,
                                        const int32_t* tok_ids,
                                        const vx::ds41::kern::HotExpertTask* tasks_dev,
                                        const uint8_t* task_tiers_dev,
                                        const int32_t* moe_counts_dev,
                                        int total_slots,
                                        int vtype0, int vtype1,
                                        float* y_accum,
                                        int dim, int inter_dim,
                                        bool direct_store,
                                        cudaStream_t stream,
                                        bool strict_lossless = false);

// P3A — Hopper 227 KiB Opt-In SMEM `BM=64 x BN=128` 2-WG FP16 RS WGMMA CSA2 Indexer (`head_dim == 128`).
// Gated by `VX_HOPPER_DS41_CSA2=0/1` (default ON on `cc == 90`) and `!strict_lossless`.
bool hopper_ds41_try_csa2_indexer_score(const __half* q_idx, const __half* k_cache,
                                        const float* weights, const uint8_t* candidate_mask,
                                        float* scores_out, int seqlen, int start_pos,
                                        int compress_len, int compress_ratio,
                                        int n_local_heads, int head_dim,
                                        cudaStream_t stream, bool strict_lossless = false);

// P3B — Hopper 227 KiB Opt-In SMEM `BK=32/64` 2-Stage `cp.async` + `ldmatrix.x4` / `ldmatrix.x4.trans`
// CSA2 Sparse Attention (`head_dim == 512`, `SK = 1..32`, zero scalar 16-bit V-transpose!).
// Direct & Device-Args (CUDA Graph) overloads. Gated by `VX_HOPPER_DS41_CSA2=0/1` and `!strict_lossless`.
bool hopper_ds41_try_csa2_sparse_attn_d512(const __half* q, const __half* win_kv, int win_len,
                                           const __half* comp_kv, int comp_len,
                                           const float* attn_sink, const int32_t* topk_idxs,
                                           __half* out, float* part_o, float* part_max, float* part_sum,
                                           int M, int H, int total_topk, int SK, float softmax_scale,
                                           cudaStream_t stream, bool strict_lossless = false,
                                           const int32_t* d_slot_ids = nullptr,
                                           size_t win_slot_stride = 0,
                                           size_t comp_slot_stride = 0,
                                           const int32_t* d_comp_lens = nullptr);

bool hopper_ds41_try_csa2_sparse_attn_d512_dev(const __half* q, const __half* win_kv,
                                               const int* d_win_len, int fixed_win_len,
                                               const __half* comp_kv, const int* d_comp_len, int fixed_comp_len,
                                               const float* attn_sink, const int32_t* topk_idxs,
                                               __half* out, float* part_o, float* part_max, float* part_sum,
                                               int M, int H, const int* d_total_topk, int SK,
                                               float softmax_scale, cudaStream_t stream,
                                               bool strict_lossless = false);

// Full Synthetic Parity Suite verifying ALL Hopper sm_90a DS4.1 kernels (Q8P & FP8 WGMMA linear,
// VTQ_T2..T5 GU+Down INT8 WGMMA, CSA2 D=128 Indexer, CSA2 D=512 Sparse Attn SK=1..32, and
// Zero-Atomic Coop4 M=1 VTQ Down + PDL) against FP64/FP32 reference (`relL2 <= 1e-3`).
// Returns 0 on pass (or clean skip on `cc != 90`), non-zero failure count otherwise.
int run_hopper_ds41_sm90_kcheck(int dev = 0);

}  // namespace vx::arch::hopper
