// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_kernels.cu
// Dedicated Hopper (sm_90a) translation unit for:
//   - FITQ 2.0 Prefill WGMMA INT8 (`m64n64k32.s32.s8.s8`) & Decode HBM3 (3.35 TB/s) + PDL
//   - Warp-Specialized FP8 E4M3 WGMMA GEMM (`m64n64k32.f32.e4m3.e4m3`) + TMA 2D + 50 MiB L2 + PDL
//   - Warp-Specialized FlashAttention-3 (`D=128`) & MLA (`D_qk=192, D_v=128`) + 228 KiB SMEM + TMA + PDL
//   - MoE Grouped FP8 WGMMA (+ fused SwiGLU) + TMA Expert Slabs + 50 MiB L2 + PDL
//   - Comprehensive `run_hopper_sm90_kcheck(int device)` synthetic parity suite
//
// Compiled ONLY for `CX_HOPPER_CUDA_ARCHS` (`90a-real`) so non-Hopper builds pay zero compile cost.

#include "arch/hopper/hopper_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "arch/hopper/hopper_fitq2_sm90.cuh"
#include "arch/hopper/hopper_fp8_sm90.cuh"
#include "arch/hopper/hopper_nvfp4_e4m3_sm90.cuh"
#include "arch/hopper/hopper_fa3_d128_sm90.cuh"
#include "arch/hopper/hopper_m5_mxfp4_sm90.cuh"
#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "fitq/fitq2_codec.h"
#include "gpu/device_ctx.cuh"
#include "quant/nvfp4.h"

namespace vx::arch::hopper {

namespace {

// Per-device dynamic SMEM opt-in helper (CUDA-Graph-safe, heterogeneous multi-GPU safe).
template <typename KernelFn>
bool configure_dynamic_smem_once(vx::gpu::PerDeviceOnce& guard, int dev, cudaStream_t s,
                                 KernelFn kernel, size_t smem_bytes) {
  if (smem_bytes <= 49152u) return true;
  if (!guard.needs_init(dev, s)) return guard.is_done(dev);
  const cudaError_t err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (err == cudaSuccess) {
    guard.mark_done(dev);
    return true;
  }
  (void)cudaGetLastError();
  return false;
}

// Hopper Cycle 6+ launcher supporting optional PDL + 2x1 Cluster TMA Multicast via cudaLaunchKernelEx.
template <typename KernelFn, typename... Args>
inline cudaError_t launch_kernel_pdl_cluster(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    bool use_cluster_2x1,
    Args&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;

  cudaLaunchAttribute attrs[2]{};
  unsigned n_attrs = 0u;
  if (enable_pdl) {
    attrs[n_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[n_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++n_attrs;
  }
  if (use_cluster_2x1) {
    attrs[n_attrs].id = cudaLaunchAttributeClusterDimension;
    attrs[n_attrs].val.clusterDim.x = 2u;
    attrs[n_attrs].val.clusterDim.y = 1u;
    attrs[n_attrs].val.clusterDim.z = 1u;
    ++n_attrs;
  }
  cfg.attrs = (n_attrs > 0u) ? attrs : nullptr;
  cfg.numAttrs = n_attrs;
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

// Synthetic PDL producer/consumer test kernels used by `run_hopper_sm90_kcheck`.
__global__ void __launch_bounds__(128, 4) k_hopper_pdl_producer_kcheck(
    const float* __restrict__ in_buf,
    float* CX_PDL_RESTRICT mid_buf,
    int n) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < n) {
    mid_buf[idx] = in_buf[idx] * 2.5f + 1.25f;
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4) k_hopper_pdl_consumer_kcheck(
    const float* CX_PDL_RESTRICT mid_buf,
    float* CX_PDL_RESTRICT out_buf,
    int n) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  pdl_wait();
  if (idx < n) {
    out_buf[idx] = mid_buf[idx] * 0.5f - 0.125f;
  }
  pdl_launch_dependents();
}

// Synthetic TMA 2D round-trip kernel verifying dynamic `cuTensorMapEncodeTiled` + `cp.async.bulk.tensor.2d`
// + 128B swizzle bijection on real sm_90a silicon.
__global__ void __launch_bounds__(128, 2) k_hopper_tma_sw128_roundtrip_kcheck(
    const __grid_constant__ HopperTensorMap tmap_src,
    uint8_t* __restrict__ dst_linear,
    int rows,
    int cols) {
#if VX_ARCH_HAS_HOPPER_TMA
  struct alignas(1024) Smem {
    alignas(1024) uint8_t tile[64 * 128];
    alignas(8) uint64_t mbar;
  };
  __shared__ Smem sm;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) mbarrier_init(&sm.mbar, 1u);
  fence_proxy_async_shared_cta();
  __syncthreads();

  const int r0 = static_cast<int>(blockIdx.y) * 64;
  const int c0 = static_cast<int>(blockIdx.x) * 128;
  if (tid == 0) {
    mbarrier_arrive_expect_tx(&sm.mbar, 64u * 128u);
    tma_load_2d(sm.tile, &tmap_src, c0, r0, &sm.mbar);
  }
  mbarrier_wait_parity(&sm.mbar, 0u);
  __syncthreads();

  // Un-swizzle via `gmma_sw128_2d_byte_offset` and write linear verification output.
  for (int idx = tid; idx < 64 * 8; idx += 128) {
    const int r = idx >> 3;
    const int c16 = idx & 7;
    if (r0 + r < rows && c0 + (c16 << 4) + 16 <= cols) {
      const uint4 v = *reinterpret_cast<const uint4*>(
          sm.tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r), static_cast<uint32_t>(c16 << 4)));
      *reinterpret_cast<uint4*>(dst_linear + static_cast<int64_t>(r0 + r) * cols + c0 + (c16 << 4)) = v;
    }
  }
#else
  (void)tmap_src; (void)dst_linear; (void)rows; (void)cols;
#endif
}

// Host IEEE FP8 E4M3FN encoder/decoder for synthetic kcheck golden reference verification.
uint8_t host_f32_to_e4m3(float v) {
  if (!std::isfinite(v)) return 0u;
  const uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
  float a = std::fabs(v);
  if (a >= 448.0f) return sign | 0x7Eu;
  if (a < 0.0009765625f) return sign;
  uint32_t bits = 0u;
  std::memcpy(&bits, &a, sizeof(bits));
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  if (exp < -6) {
    const int mant = std::clamp(static_cast<int>(std::lrintf(a * 512.0f)), 0, 7);
    return sign | static_cast<uint8_t>(mant);
  }
  const int e4 = exp + 7;
  const uint32_t mant23 = bits & 0x7FFFFFu;
  const uint32_t r = mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u);
  int e_out = e4;
  int mant = static_cast<int>((r >> 20) & 7u);
  if (r & 0x800000u) {
    mant = 0;
    ++e_out;
  }
  if (e_out > 15 || (e_out == 15 && mant >= 7)) return sign | 0x7Eu;
  return sign | static_cast<uint8_t>((e_out << 3) | mant);
}

float host_e4m3_to_f32(uint8_t b) {
  const float s = (b & 0x80u) ? -1.0f : 1.0f;
  const int e = (b >> 3) & 0xFu;
  const int m = b & 0x7u;
  if (e == 15 && m == 7) return 0.0f;
  if (e == 0) return s * (static_cast<float>(m) / 512.0f);
  return s * std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

double eval_rel_l2(const std::vector<double>& ref, const std::vector<float>& got) {
  if (ref.size() != got.size() || ref.empty()) return 1.0;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) return 1.0;
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

struct HopperStripBuf {
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
};

HopperStripBuf get_hopper_strip_scratch(int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts) return {};
  struct Slot {
    std::mutex mu;
    HopperStripBuf buf{};
    bool owner_bound = false;
    cudaStream_t owner_stream = nullptr;
  };
  static Slot slots[vx::gpu::kMaxDeviceContexts]{};
  auto& sl = slots[dev];
  std::lock_guard<std::mutex> lk(sl.mu);
  if (sl.buf.ptr) {
    // Exclusively bind the per-device strip scratch to one owning stream so concurrent streams
    // (e.g., text compute_stream_ + vision --mmproj stream) never race on the shared buffer.
    return (sl.owner_bound && sl.owner_stream == stream) ? sl.buf : HopperStripBuf{};
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return {};
  }
  size_t free_b = 0, tot_b = 0;
  if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return {};
  }
  size_t want = (free_b >= (2ull << 30)) ? (288ull << 20) : (64ull << 20);
  if (free_b < (512ull << 20)) want = 32ull << 20;
  if (free_b < (192ull << 20)) return {};
  uint8_t* p = nullptr;
  if (cudaMalloc(&p, want) != cudaSuccess || !p) {
    (void)cudaGetLastError();
    return {};
  }
  sl.buf.ptr = p;
  sl.buf.bytes = want;
  sl.owner_bound = true;
  sl.owner_stream = stream;
  return sl.buf;
}

HopperStripBuf get_hopper_fa3_splitkv_scratch(int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts) return {};
  struct Slot {
    std::mutex mu;
    HopperStripBuf buf{};
    bool owner_bound = false;
    cudaStream_t owner_stream = nullptr;
  };
  static Slot slots[vx::gpu::kMaxDeviceContexts]{};
  auto& sl = slots[dev];
  std::lock_guard<std::mutex> lk(sl.mu);
  if (sl.buf.ptr) {
    return (sl.owner_bound && sl.owner_stream == stream) ? sl.buf : HopperStripBuf{};
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return {};
  }
  size_t free_b = 0, tot_b = 0;
  if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return {};
  }
  size_t want = (free_b >= (2ull << 30)) ? (64ull << 20) : (16ull << 20);
  if (free_b < (256ull << 20)) return {};
  uint8_t* p = nullptr;
  if (cudaMalloc(&p, want) != cudaSuccess || !p) {
    (void)cudaGetLastError();
    return {};
  }
  sl.buf.ptr = p;
  sl.buf.bytes = want;
  sl.owner_bound = true;
  sl.owner_stream = stream;
  return sl.buf;
}

template <uint8_t CODE_U8>
bool dispatch_fitq2_unpack_strip(
    const uint32_t* streams, int NT_total, int nt_offset, int nt_strip, int K,
    int8_t* d_w_s8, bool use_pdl, bool wait_pdl, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((nt_strip + 3) >> 2), static_cast<unsigned>(K >> 7));
  return launch_kernel_pdl(
             k_hopper_fitq2_unpack_strip_s8_sm90<CODE_U8>, grid, dim3(256u), 0u, stream, use_pdl,
             streams, NT_total, nt_offset, nt_strip, K, d_w_s8, wait_pdl) == cudaSuccess;
}

template <uint8_t CODE_U8>
bool dispatch_fitq2_prefill_code(
    const HopperTensorMap& tmap_x,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool use_tma,
    bool add_to_y,
    bool use_pdl,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>((R + 63) >> 6));
  const dim3 block(128u);
  const cudaError_t err = launch_kernel_pdl(
      k_hopper_fitq2_wgmma_s8_sm90<CODE_U8>, grid, block, 0u, stream, use_pdl,
      tmap_x, streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,
      R, N, K, ld_y, use_tma, add_to_y);
  return err == cudaSuccess;
}

template <uint8_t CODE_U8>
bool dispatch_fitq2_decode_code(
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    bool use_pdl,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>(R));
  const dim3 block(128u);
  const cudaError_t err = launch_kernel_pdl(
      k_hopper_fitq2_decode_hbm3_pdl_sm90<CODE_U8>, grid, block, 0u, stream, use_pdl,
      streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,
      R, N, K, ld_y, add_to_y);
  return err == cudaSuccess;
}

}  // namespace

bool hopper_launch_fitq2_prefill_wgmma(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    cudaStream_t stream) {
  if (R <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true)) return false;

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  HopperTensorMap tmap_x{};
  bool use_tma = false;
  if (hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma, true)) {
    use_tma = tma_encode_tiled_2d(
        tmap_x, x_i8, HopperTmaDataType::Uint8,
        static_cast<uint64_t>(K), static_cast<uint64_t>(R), static_cast<uint64_t>(K),
        128u, 64u, GmmaSwizzleMode::Swizzle128B);
  }

  switch (static_cast<vx::fitq2::Fitq2Code>(code_v2)) {
#define VX_HOP_FQ2_PF(C)                                                                       \
  case vx::fitq2::Fitq2Code::C:                                                                \
    return dispatch_fitq2_prefill_code<static_cast<uint8_t>(vx::fitq2::Fitq2Code::C)>(         \
        tmap_x, streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,                     \
        R, N, K, ld_y, use_tma, add_to_y, use_pdl, stream);
    VX_HOP_FQ2_PF(FQ0P5)
    VX_HOP_FQ2_PF(FQ0P75)
    VX_HOP_FQ2_PF(FQ1)
    VX_HOP_FQ2_PF(FQ1P25)
    VX_HOP_FQ2_PF(FQ1P5)
    VX_HOP_FQ2_PF(FQ1P75)
    VX_HOP_FQ2_PF(FQ2)
    VX_HOP_FQ2_PF(FQ2P5)
    VX_HOP_FQ2_PF(FQ3)
    VX_HOP_FQ2_PF(FQ3P5)
    VX_HOP_FQ2_PF(FQ4)
    VX_HOP_FQ2_PF(FQ4P5)
    VX_HOP_FQ2_PF(FQ5)
    VX_HOP_FQ2_PF(FQ5P5)
    VX_HOP_FQ2_PF(FQ6)
#undef VX_HOP_FQ2_PF
    default: return false;
  }
}

namespace {

inline int hopper_env_v2_mode(const char* name) {
  const char* s = std::getenv(name);
  if (!s || !*s) return 1;  // 1 = auto V2 (128x256 on large grids, 128x128 V2 on small grids)
  if (s[0] == '0' || s[0] == 'f' || s[0] == 'F' || s[0] == 'n' || s[0] == 'N') return 0;  // Cycle 7
  if (s[0] == '2') return 2;  // Force 128x256 V2
  return 1;
}

inline int cached_hopper_fp8_v2_mode() {
  static const int kMode = hopper_env_v2_mode("VX_HOPPER_FP8_WGMMA_V2");
  return kMode;
}

inline int cached_hopper_fitq2_v2_mode() {
  static const int kMode = hopper_env_v2_mode("VX_HOPPER_FITQ2_WGMMA_V2");
  return kMode;
}

inline bool hopper_env_bool_default_on(const char* name) {
  const char* s = std::getenv(name);
  if (!s || !*s) return true;
  if (s[0] == '0' || s[0] == 'f' || s[0] == 'F' || s[0] == 'n' || s[0] == 'N') return false;
  return true;
}

inline bool hopper_env_bool_default_off(const char* name) {
  const char* s = std::getenv(name);
  if (!s || !*s) return false;
  if (s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y') return true;
  return false;
}

inline bool cached_hopper_mxfp8_wgmma_enabled() {
  static const bool kEnabled = hopper_env_bool_default_on("VX_HOPPER_MXFP8_WGMMA");
  return kEnabled;
}

inline bool cached_hopper_skip_f16_cast_enabled() {
  // H100 SXM5 A/B proved reusing L2-resident F16 activations beats reading 2x F32 bytes (10,977 vs 10,818 tok/s).
  static const bool kEnabled = hopper_env_bool_default_off("VX_HOPPER_SKIP_F16_CAST");
  return kEnabled;
}

inline HopperPersistentGemmPlan plan_hopper_persistent_gemm_bn256(
    int M, int N, int K, int sm_count, const HopperEnvConfig& env) {
  HopperPersistentGemmPlan p{};
  if (M <= 0 || N <= 0 || K <= 0) return p;
  p.m_tiles = (M + 127) >> 7;
  p.n_tiles = (N + 255) >> 8;
  p.total_tiles = p.m_tiles * p.n_tiles;
  const int sms = std::max(1, sm_count);
  // Keep active A stripe inside H100's 25 MiB local half-L2 (avoids 32 MB latency cliff):
  p.group_m = (p.m_tiles >= 8) ? 8 : std::max(1, p.m_tiles);
  p.use_persistent = (env.enable_persistent_gemm != HopperTriState::Off);
  if (!p.use_persistent) {
    p.launch_ctas = p.total_tiles;
    p.use_cluster_2x1 = false;
    return p;
  }
  const bool hw_cluster_ok = (p.m_tiles >= 4) && ((p.m_tiles & 1) == 0) &&
                             (p.total_tiles >= 64) && (sms >= 2);
  const bool forced_cluster = (env.enable_cluster_multicast == HopperTriState::On) &&
                              (p.m_tiles >= 2) && ((p.m_tiles & 1) == 0) && (sms >= 2);
  p.use_cluster_2x1 = (env.enable_cluster_multicast != HopperTriState::Off) &&
                      (hw_cluster_ok || forced_cluster);
  if (p.use_cluster_2x1) {
    if ((p.group_m & 1) != 0) p.group_m = std::max(2, p.group_m & ~1);
    const int total_pairs = (p.m_tiles >> 1) * p.n_tiles;
    const int max_clusters = sms >> 1;
    const int launch_clusters = std::max(1, std::min(total_pairs, max_clusters));
    p.launch_ctas = launch_clusters << 1;
  } else {
    p.launch_ctas = std::max(1, std::min(p.total_tiles, sms));
  }
  return p;
}

bool hopper_launch_fitq2_prefill_wgmma_ex_impl(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    const uint32_t* out_signs,
    float unit,
    bool fuse_rot128,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    const HopperOutSeg4& out_segs,
    int R,
    int N,
    int K,
    bool add_to_y,
    int cluster_override,
    cudaStream_t stream,
    int v2_mode_override = -1) {
  if (!streams || !s_row || !x_i8 || !x_scale || R <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 127) != 0) {
    return false;
  }
  if (fuse_rot128 && (N & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  HopperEnvConfig env = cached_hopper_env_config();
  if (cluster_override == 0) env.enable_cluster_multicast = HopperTriState::Off;
  else if (cluster_override == 1) env.enable_cluster_multicast = HopperTriState::On;
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true)) return false;

  const int v2_mode = (v2_mode_override >= 0) ? v2_mode_override : cached_hopper_fitq2_v2_mode();
  const auto strip = get_hopper_strip_scratch(dev, stream);
  if (!strip.ptr) return false;
  const int max_rows_raw = static_cast<int>(strip.bytes / static_cast<size_t>(K));
  const int max_rows = (v2_mode > 0 && max_rows_raw >= 256) ? (max_rows_raw & ~255) : (max_rows_raw & ~127);
  if (max_rows < 128) return false;

  HopperTensorMap tmap_a{};
  if (!tma_encode_tiled_2d(tmap_a, x_i8, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(R), static_cast<uint64_t>(K),
                           128u, 128u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  static vx::gpu::PerDeviceOnce s_fq2_128_smem[2];
  static vx::gpu::PerDeviceOnce s_fq2_128_v2_smem[2];
  static vx::gpu::PerDeviceOnce s_fq2_256_v2_smem[2];
  constexpr size_t kSmemNoRot = 4u * (16384u + 16384u) + 2048u;           // 130 KiB (Cycle 7 4 stages)
  constexpr size_t kSmemRot = 132u * 1024u + 128u * 128u * sizeof(float); // 196 KiB (Cycle 7 +64 KiB sm_ep)
  constexpr size_t kSmem128V2NoRot = 162u * 1024u;                        // 162 KiB (V2 5 stages)
  constexpr size_t kSmem128V2Rot = 162u * 1024u + 32u * 1024u;            // 194 KiB (V2 5 stages +32 KiB warp sm_ep)
  constexpr size_t kSmem256V2NoRot = 193u * 1024u;                        // 193 KiB (V2 128x256 4 stages)
  constexpr size_t kSmem256V2Rot = 193u * 1024u + 32u * 1024u;            // 225 KiB (V2 128x256 4 stages +32 KiB sm_ep)

  const auto spec = vx::fitq2::fitq2_code_spec_value(static_cast<vx::fitq2::Fitq2Code>(code_v2));
  const float eff_centre = (spec.q_max > 127) ? (spec.centre - 128.0f) : spec.centre;
  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  const int NT_total = N >> 4;
  int8_t* d_w_s8 = reinterpret_cast<int8_t*>(strip.ptr);

  for (int row_off = 0; row_off < N; row_off += max_rows) {
    const int n_strip = std::min(max_rows, N - row_off);
    const int nt_off = row_off >> 4;
    const int nt_strip = n_strip >> 4;
    const bool wait_pdl = (row_off > 0);
    bool up_ok = false;
    switch (static_cast<vx::fitq2::Fitq2Code>(code_v2)) {
#define VX_HOP_FQ2_UP(C)                                                                         \
  case vx::fitq2::Fitq2Code::C:                                                                  \
    up_ok = dispatch_fitq2_unpack_strip<static_cast<uint8_t>(vx::fitq2::Fitq2Code::C)>(          \
        streams, NT_total, nt_off, nt_strip, K, d_w_s8, use_pdl, wait_pdl, stream);              \
    break;
      VX_HOP_FQ2_UP(FQ0P5)
      VX_HOP_FQ2_UP(FQ0P75)
      VX_HOP_FQ2_UP(FQ1)
      VX_HOP_FQ2_UP(FQ1P25)
      VX_HOP_FQ2_UP(FQ1P5)
      VX_HOP_FQ2_UP(FQ1P75)
      VX_HOP_FQ2_UP(FQ2)
      VX_HOP_FQ2_UP(FQ2P5)
      VX_HOP_FQ2_UP(FQ3)
      VX_HOP_FQ2_UP(FQ3P5)
      VX_HOP_FQ2_UP(FQ4)
      VX_HOP_FQ2_UP(FQ4P5)
      VX_HOP_FQ2_UP(FQ5)
      VX_HOP_FQ2_UP(FQ5P5)
      VX_HOP_FQ2_UP(FQ6)
#undef VX_HOP_FQ2_UP
      default: return false;
    }
    if (!up_ok) return false;

    HopperTensorMap tmap_b{};
    if (!tma_encode_tiled_2d(tmap_b, d_w_s8, HopperTmaDataType::Uint8,
                             static_cast<uint64_t>(K), static_cast<uint64_t>(n_strip), static_cast<uint64_t>(K),
                             128u, 128u, GmmaSwizzleMode::Swizzle128B)) {
      return false;
    }

    const auto gplan256 = plan_hopper_persistent_gemm_bn256(R, n_strip, K, tel.sm_count, env);
    const bool use_256_v2 = (v2_mode >= 2 && n_strip >= 256) ||
                            (v2_mode == 1 && n_strip >= 256 &&
                             gplan256.total_tiles >= std::max(1, (tel.sm_count * 3) / 4));

    if (use_256_v2) {
      const size_t kSmem256 = fuse_rot128 ? kSmem256V2Rot : kSmem256V2NoRot;
      const dim3 grid(static_cast<unsigned>(gplan256.launch_ctas));
      const dim3 block(384u);
      if (gplan256.use_cluster_2x1) {
        if (!configure_dynamic_smem_once(
                s_fq2_256_v2_smem[1], dev, stream, k_hopper_fitq2_wgmma_s8_128x256_v2_sm90<true>, kSmem256V2Rot) ||
            launch_kernel_pdl_cluster(
                k_hopper_fitq2_wgmma_s8_128x256_v2_sm90<true>, grid, block, kSmem256, stream, use_pdl, true,
                tmap_a, tmap_b, s_row, out_signs, unit, eff_centre, x_scale, x_sum, x_wsum,
                R, n_strip, row_off, K, gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m,
                fuse_rot128, out_segs, add_to_y) != cudaSuccess) {
          return false;
        }
      } else {
        if (!configure_dynamic_smem_once(
                s_fq2_256_v2_smem[0], dev, stream, k_hopper_fitq2_wgmma_s8_128x256_v2_sm90<false>, kSmem256V2Rot) ||
            launch_kernel_pdl_cluster(
                k_hopper_fitq2_wgmma_s8_128x256_v2_sm90<false>, grid, block, kSmem256, stream, use_pdl, false,
                tmap_a, tmap_b, s_row, out_signs, unit, eff_centre, x_scale, x_sum, x_wsum,
                R, n_strip, row_off, K, gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m,
                fuse_rot128, out_segs, add_to_y) != cudaSuccess) {
          return false;
        }
      }
    } else if (v2_mode >= 1) {
      const auto gplan = plan_hopper_persistent_gemm(R, n_strip, K, tel.sm_count, env);
      const size_t kSmem128 = fuse_rot128 ? kSmem128V2Rot : kSmem128V2NoRot;
      const dim3 grid(static_cast<unsigned>(gplan.launch_ctas));
      const dim3 block(384u);
      if (gplan.use_cluster_2x1) {
        if (!configure_dynamic_smem_once(
                s_fq2_128_v2_smem[1], dev, stream, k_hopper_fitq2_wgmma_s8_128x128_v2_sm90<true>, kSmem128V2Rot) ||
            launch_kernel_pdl_cluster(
                k_hopper_fitq2_wgmma_s8_128x128_v2_sm90<true>, grid, block, kSmem128, stream, use_pdl, true,
                tmap_a, tmap_b, s_row, out_signs, unit, eff_centre, x_scale, x_sum, x_wsum,
                R, n_strip, row_off, K, gplan.m_tiles, gplan.n_tiles, gplan.group_m,
                fuse_rot128, out_segs, add_to_y) != cudaSuccess) {
          return false;
        }
      } else {
        if (!configure_dynamic_smem_once(
                s_fq2_128_v2_smem[0], dev, stream, k_hopper_fitq2_wgmma_s8_128x128_v2_sm90<false>, kSmem128V2Rot) ||
            launch_kernel_pdl_cluster(
                k_hopper_fitq2_wgmma_s8_128x128_v2_sm90<false>, grid, block, kSmem128, stream, use_pdl, false,
                tmap_a, tmap_b, s_row, out_signs, unit, eff_centre, x_scale, x_sum, x_wsum,
                R, n_strip, row_off, K, gplan.m_tiles, gplan.n_tiles, gplan.group_m,
                fuse_rot128, out_segs, add_to_y) != cudaSuccess) {
          return false;
        }
      }
    } else {
      // Exact Cycle 7 baseline (VX_HOPPER_FITQ2_WGMMA_V2=0)
      const auto gplan = plan_hopper_persistent_gemm(R, n_strip, K, tel.sm_count, env);
      const size_t kSmem = fuse_rot128 ? kSmemRot : kSmemNoRot;
      const dim3 grid(static_cast<unsigned>(gplan.launch_ctas));
      const dim3 block(384u);
      if (gplan.use_cluster_2x1) {
        if (!configure_dynamic_smem_once(
                s_fq2_128_smem[1], dev, stream, k_hopper_fitq2_wgmma_s8_128x128_sm90<true>, kSmemRot) ||
            launch_kernel_pdl_cluster(
                k_hopper_fitq2_wgmma_s8_128x128_sm90<true>, grid, block, kSmem, stream, use_pdl, true,
                tmap_a, tmap_b, s_row, out_signs, unit, eff_centre, x_scale, x_sum, x_wsum,
                R, n_strip, row_off, K, gplan.m_tiles, gplan.n_tiles, gplan.group_m,
                fuse_rot128, out_segs, add_to_y) != cudaSuccess) {
          return false;
        }
      } else {
        if (!configure_dynamic_smem_once(
                s_fq2_128_smem[0], dev, stream, k_hopper_fitq2_wgmma_s8_128x128_sm90<false>, kSmemRot) ||
            launch_kernel_pdl_cluster(
                k_hopper_fitq2_wgmma_s8_128x128_sm90<false>, grid, block, kSmem, stream, use_pdl, false,
                tmap_a, tmap_b, s_row, out_signs, unit, eff_centre, x_scale, x_sum, x_wsum,
                R, n_strip, row_off, K, gplan.m_tiles, gplan.n_tiles, gplan.group_m,
                fuse_rot128, out_segs, add_to_y) != cudaSuccess) {
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

bool hopper_launch_fitq2_prefill_wgmma_ex(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    const uint32_t* out_signs,
    float unit,
    bool fuse_rot128,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    const HopperOutSeg4& out_segs,
    int R,
    int N,
    int K,
    bool add_to_y,
    cudaStream_t stream) {
  return hopper_launch_fitq2_prefill_wgmma_ex_impl(
      code_v2, streams, s_row, out_signs, unit, fuse_rot128,
      x_i8, x_scale, x_sum, x_wsum, out_segs, R, N, K, add_to_y, -1, stream);
}

bool hopper_launch_fitq2_decode_hbm3(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    cudaStream_t stream) {
  if (R <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (env.enable_hopper_pack == HopperTriState::Off) return false;

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  switch (static_cast<vx::fitq2::Fitq2Code>(code_v2)) {
#define VX_HOP_FQ2_DEC(C)                                                                      \
  case vx::fitq2::Fitq2Code::C:                                                                \
    return dispatch_fitq2_decode_code<static_cast<uint8_t>(vx::fitq2::Fitq2Code::C)>(          \
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,                             \
        R, N, K, ld_y, add_to_y, use_pdl, stream);
    VX_HOP_FQ2_DEC(FQ0P5)
    VX_HOP_FQ2_DEC(FQ0P75)
    VX_HOP_FQ2_DEC(FQ1)
    VX_HOP_FQ2_DEC(FQ1P25)
    VX_HOP_FQ2_DEC(FQ1P5)
    VX_HOP_FQ2_DEC(FQ1P75)
    VX_HOP_FQ2_DEC(FQ2)
    VX_HOP_FQ2_DEC(FQ2P5)
    VX_HOP_FQ2_DEC(FQ3)
    VX_HOP_FQ2_DEC(FQ3P5)
    VX_HOP_FQ2_DEC(FQ4)
    VX_HOP_FQ2_DEC(FQ4P5)
    VX_HOP_FQ2_DEC(FQ5)
    VX_HOP_FQ2_DEC(FQ5P5)
    VX_HOP_FQ2_DEC(FQ6)
#undef VX_HOP_FQ2_DEC
    default: return false;
  }
}

bool hopper_launch_fp8_wgmma_gemm(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    const float* sfa_blk128,
    const float* sfb_blk128,
    float scale_ab,
    float* c_out,
    int M,
    int N,
    int K,
    int ldc,
    bool use_block_scale_128,
    cudaStream_t stream) {
  if (!a_e4m3 || !b_e4m3 || !c_out || M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true)) return false;

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  HopperL2PersistGuard l2_guard(
      stream, tel, env, HopperWorkloadKind::Prefill,
      const_cast<uint8_t*>(a_e4m3), static_cast<size_t>(M) * static_cast<size_t>(K));

  // Cycle 10 Persistent 3-WG 128x256 / 128x128 V2 fast path for native FP8 GEMMs (M >= 65, N >= 128).
  const int v2_mode = cached_hopper_fp8_v2_mode();
  if (v2_mode >= 1 && M >= 65 && N >= 128) {
    HopperTensorMap tmap_a128{}, tmap_b128{};
    if (tma_encode_tiled_2d(tmap_a128, a_e4m3, HopperTmaDataType::Uint8,
                            static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<uint64_t>(K),
                            128u, 128u, GmmaSwizzleMode::Swizzle128B) &&
        tma_encode_tiled_2d(tmap_b128, b_e4m3, HopperTmaDataType::Uint8,
                            static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<uint64_t>(K),
                            128u, 128u, GmmaSwizzleMode::Swizzle128B)) {
      const HopperOutSeg4 seg = HopperOutSeg4::single(c_out, N, ldc, scale_ab);
      const auto gplan256 = plan_hopper_persistent_gemm_bn256(M, N, K, tel.sm_count, env);
      const bool use_256 = (v2_mode >= 2 && N >= 256) ||
                           (N >= 256 && gplan256.total_tiles >= std::max(1, (tel.sm_count * 3) / 4));
      if (!use_block_scale_128 || sfb_blk128 == nullptr) {
        if (!use_block_scale_128) {
          static vx::gpu::PerDeviceOnce s_fp8_ts_256_smem[2];
          static vx::gpu::PerDeviceOnce s_fp8_ts_128_smem[2];
          constexpr size_t kSmem256Ts = 4u * (16384u + 32768u) + 2048u;
          constexpr size_t kSmem128Ts = 5u * (16384u + 16384u) + 2048u;
          if (use_256) {
            const dim3 g(static_cast<unsigned>(gplan256.launch_ctas));
            if (gplan256.use_cluster_2x1) {
              if (configure_dynamic_smem_once(s_fp8_ts_256_smem[1], dev, stream,
                                              k_hopper_fp8_wgmma_128x256_v2_sm90<true, false>, kSmem256Ts) &&
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x256_v2_sm90<true, false>, g, dim3(384u), kSmem256Ts, stream,
                      use_pdl, true, tmap_a128, tmap_b128, nullptr, nullptr, M, N, 0, 0, K,
                      gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, seg, false) == cudaSuccess) {
                return true;
              }
            } else {
              if (configure_dynamic_smem_once(s_fp8_ts_256_smem[0], dev, stream,
                                              k_hopper_fp8_wgmma_128x256_v2_sm90<false, false>, kSmem256Ts) &&
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x256_v2_sm90<false, false>, g, dim3(384u), kSmem256Ts, stream,
                      use_pdl, false, tmap_a128, tmap_b128, nullptr, nullptr, M, N, 0, 0, K,
                      gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, seg, false) == cudaSuccess) {
                return true;
              }
            }
          } else {
            const auto gplan = plan_hopper_persistent_gemm(M, N, K, tel.sm_count, env);
            const dim3 g(static_cast<unsigned>(gplan.launch_ctas));
            if (gplan.use_cluster_2x1) {
              if (configure_dynamic_smem_once(s_fp8_ts_128_smem[1], dev, stream,
                                              k_hopper_fp8_wgmma_128x128_v2_sm90<true, false>, kSmem128Ts) &&
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x128_v2_sm90<true, false>, g, dim3(384u), kSmem128Ts, stream,
                      use_pdl, true, tmap_a128, tmap_b128, nullptr, nullptr, M, N, 0, 0, K,
                      gplan.m_tiles, gplan.n_tiles, gplan.group_m, seg, false) == cudaSuccess) {
                return true;
              }
            } else {
              if (configure_dynamic_smem_once(s_fp8_ts_128_smem[0], dev, stream,
                                              k_hopper_fp8_wgmma_128x128_v2_sm90<false, false>, kSmem128Ts) &&
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x128_v2_sm90<false, false>, g, dim3(384u), kSmem128Ts, stream,
                      use_pdl, false, tmap_a128, tmap_b128, nullptr, nullptr, M, N, 0, 0, K,
                      gplan.m_tiles, gplan.n_tiles, gplan.group_m, seg, false) == cudaSuccess) {
                return true;
              }
            }
          }
        }
      } else {
        // Block-128 scaled native FP8: transpose sfb[N, nb128] -> sfb_t[nb128, sfb_stride] in strip scratch!
        const int nb128 = K >> 7;
        const int sfb_stride = use_256 ? ((N + 255) & ~255) : ((N + 127) & ~127);
        const size_t sfb_bytes = static_cast<size_t>(nb128) * static_cast<size_t>(sfb_stride) * sizeof(float);
        const auto strip = get_hopper_strip_scratch(dev, stream);
        if (strip.ptr && strip.bytes >= sfb_bytes) {
          float* d_sfb_t = reinterpret_cast<float*>(strip.ptr);
          const int t_grid = std::min(4096, (nb128 * sfb_stride + 255) / 256);
          if (launch_kernel_pdl(k_hopper_transpose_sfb_pad_sm90<0>,
                                dim3(static_cast<unsigned>(t_grid)), dim3(256u), 0u, stream, use_pdl,
                                sfb_blk128, d_sfb_t, N, nb128, sfb_stride) == cudaSuccess) {
            static vx::gpu::PerDeviceOnce s_fp8_bs_256_smem[2];
            static vx::gpu::PerDeviceOnce s_fp8_bs_128_smem[2];
            constexpr size_t kSmem256Bs = 4u * (16384u + 32768u) + 8u * 1024u + 2048u;
            constexpr size_t kSmem128Bs = 5u * (16384u + 16384u) + 10u * 512u + 2048u;
            if (use_256) {
              const dim3 g(static_cast<unsigned>(gplan256.launch_ctas));
              if (gplan256.use_cluster_2x1) {
                if (configure_dynamic_smem_once(s_fp8_bs_256_smem[1], dev, stream,
                                                k_hopper_fp8_wgmma_128x256_v2_sm90<true, true>, kSmem256Bs) &&
                    launch_kernel_pdl_cluster(
                        k_hopper_fp8_wgmma_128x256_v2_sm90<true, true>, g, dim3(384u), kSmem256Bs, stream,
                        use_pdl, true, tmap_a128, tmap_b128, sfa_blk128, d_sfb_t, M, N, sfb_stride, 0, K,
                        gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, seg, false) == cudaSuccess) {
                  return true;
                }
              } else {
                if (configure_dynamic_smem_once(s_fp8_bs_256_smem[0], dev, stream,
                                                k_hopper_fp8_wgmma_128x256_v2_sm90<false, true>, kSmem256Bs) &&
                    launch_kernel_pdl_cluster(
                        k_hopper_fp8_wgmma_128x256_v2_sm90<false, true>, g, dim3(384u), kSmem256Bs, stream,
                        use_pdl, false, tmap_a128, tmap_b128, sfa_blk128, d_sfb_t, M, N, sfb_stride, 0, K,
                        gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, seg, false) == cudaSuccess) {
                  return true;
                }
              }
            } else {
              const auto gplan = plan_hopper_persistent_gemm(M, N, K, tel.sm_count, env);
              const dim3 g(static_cast<unsigned>(gplan.launch_ctas));
              if (gplan.use_cluster_2x1) {
                if (configure_dynamic_smem_once(s_fp8_bs_128_smem[1], dev, stream,
                                                k_hopper_fp8_wgmma_128x128_v2_sm90<true, true>, kSmem128Bs) &&
                    launch_kernel_pdl_cluster(
                        k_hopper_fp8_wgmma_128x128_v2_sm90<true, true>, g, dim3(384u), kSmem128Bs, stream,
                        use_pdl, true, tmap_a128, tmap_b128, sfa_blk128, d_sfb_t, M, N, sfb_stride, 0, K,
                        gplan.m_tiles, gplan.n_tiles, gplan.group_m, seg, false) == cudaSuccess) {
                  return true;
                }
              } else {
                if (configure_dynamic_smem_once(s_fp8_bs_128_smem[0], dev, stream,
                                                k_hopper_fp8_wgmma_128x128_v2_sm90<false, true>, kSmem128Bs) &&
                    launch_kernel_pdl_cluster(
                        k_hopper_fp8_wgmma_128x128_v2_sm90<false, true>, g, dim3(384u), kSmem128Bs, stream,
                        use_pdl, false, tmap_a128, tmap_b128, sfa_blk128, d_sfb_t, M, N, sfb_stride, 0, K,
                        gplan.m_tiles, gplan.n_tiles, gplan.group_m, seg, false) == cudaSuccess) {
                  return true;
                }
              }
            }
          }
        }
      }
    }
  }

  HopperTensorMap tmap_a{};
  HopperTensorMap tmap_b{};
  if (!tma_encode_tiled_2d(tmap_a, a_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<uint64_t>(K),
                           128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_b, b_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<uint64_t>(K),
                           128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>((M + 63) >> 6));
  const dim3 block(256u);

  if (use_block_scale_128) {
    static vx::gpu::PerDeviceOnce s_fp8_bs_smem;
    constexpr size_t kSmem = 65536u + 1024u;  // 65 KiB (register facc[32]!)
    if (!configure_dynamic_smem_once(s_fp8_bs_smem, dev, stream, k_hopper_fp8_wgmma_gemm_sm90<true>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fp8_wgmma_gemm_sm90<true>, grid, block, kSmem, stream, use_pdl,
               tmap_a, tmap_b, sfa_blk128, sfb_blk128, scale_ab, c_out, M, N, K, ldc) == cudaSuccess;
  } else {
    static vx::gpu::PerDeviceOnce s_fp8_ts_smem;
    constexpr size_t kSmem = 65536u + 1024u;  // 65 KiB
    if (!configure_dynamic_smem_once(s_fp8_ts_smem, dev, stream, k_hopper_fp8_wgmma_gemm_sm90<false>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fp8_wgmma_gemm_sm90<false>, grid, block, kSmem, stream, use_pdl,
               tmap_a, tmap_b, nullptr, nullptr, scale_ab, c_out, M, N, K, ldc) == cudaSuccess;
  }
}

bool hopper_launch_fa3_mla_wgmma(
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    float* o_out_f32,
    int seq_q,
    int seq_kv,
    int n_heads_q,
    int n_heads_kv,
    int d_qk,
    int d_v,
    int q_pos_offset,
    float softmax_scale,
    bool causal,
    cudaStream_t stream) {
  if (!q_f16 || !k_f16 || !v_f16 || !o_out_f32 || seq_q <= 0 || seq_kv <= 0 || n_heads_q <= 0 || n_heads_kv <= 0) {
    return false;
  }
  const bool is_fa3_128 = (d_qk == 128 && d_v == 128);
  const bool is_mla_192 = (d_qk == 192 && d_v == 128);
  if (!is_fa3_128 && !is_mla_192) return false;

  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_fa3_mla, true)) return false;

  HopperTensorMap tmap_q{}, tmap_k{}, tmap_v{};
  const uint64_t q_rows = static_cast<uint64_t>(n_heads_q) * static_cast<uint64_t>(seq_q);
  const uint64_t kv_rows = static_cast<uint64_t>(n_heads_kv) * static_cast<uint64_t>(seq_kv);
  if (!tma_encode_tiled_2d(tmap_q, q_f16, HopperTmaDataType::Float16,
                           static_cast<uint64_t>(d_qk), q_rows, static_cast<uint64_t>(d_qk) * 2u,
                           64u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_k, k_f16, HopperTmaDataType::Float16,
                           static_cast<uint64_t>(d_qk), kv_rows, static_cast<uint64_t>(d_qk) * 2u,
                           64u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_v, v_f16, HopperTmaDataType::Float16,
                           static_cast<uint64_t>(d_v), kv_rows, static_cast<uint64_t>(d_v) * 2u,
                           64u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  const dim3 grid(static_cast<unsigned>((seq_q + 63) >> 6), static_cast<unsigned>(n_heads_q));
  const dim3 block(256u);

  if (is_fa3_128) {
    static vx::gpu::PerDeviceOnce s_fa3_smem;
    // Q(16 KiB) + 3*K(48 KiB) + 3*V(48 KiB) + O(32 KiB) + mbar(1 KiB) = 145 KiB <= 227 KiB SMEM!
    constexpr size_t kSmem = 16384u + 3u * 16384u + 3u * 16384u + 32768u + 1024u;
    if (!configure_dynamic_smem_once(s_fa3_smem, dev, stream, k_hopper_fa3_mla_wgmma_sm90<128, 128, 3>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fa3_mla_wgmma_sm90<128, 128, 3>, grid, block, kSmem, stream, use_pdl,
               tmap_q, tmap_k, tmap_v, o_out_f32, seq_q, seq_kv, n_heads_q, n_heads_kv,
               q_pos_offset, softmax_scale, causal) == cudaSuccess;
  } else {
    static vx::gpu::PerDeviceOnce s_mla_smem;
    // Q(24 KiB) + 3*K(72 KiB) + 3*V(48 KiB) + O(32 KiB) + mbar(1 KiB) = 177 KiB <= 227 KiB SMEM!
    constexpr size_t kSmem = 24576u + 3u * 24576u + 3u * 16384u + 32768u + 1024u;
    if (!configure_dynamic_smem_once(s_mla_smem, dev, stream, k_hopper_fa3_mla_wgmma_sm90<192, 128, 3>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fa3_mla_wgmma_sm90<192, 128, 3>, grid, block, kSmem, stream, use_pdl,
               tmap_q, tmap_k, tmap_v, o_out_f32, seq_q, seq_kv, n_heads_q, n_heads_kv,
               q_pos_offset, softmax_scale, causal) == cudaSuccess;
  }
}

bool hopper_launch_moe_grouped_fp8(
    const uint8_t* x_e4m3,
    int total_tokens,
    const uint8_t* w_gate_slab_e4m3,
    const uint8_t* w_up_slab_e4m3,
    int n_experts,
    const HopperMoeGroupTileDesc* d_tiles,
    int n_tiles,
    const float* expert_scale_gate,
    const float* expert_scale_up,
    float* y_out,
    int N,
    int K,
    int ldy,
    bool fuse_swiglu,
    cudaStream_t stream) {
  if (!x_e4m3 || !w_gate_slab_e4m3 || !d_tiles || !y_out ||
      total_tokens <= 0 || n_experts <= 0 || n_tiles <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) {
    return false;
  }
  if (fuse_swiglu && !w_up_slab_e4m3) return false;

  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_moe_grouped, true)) return false;

  HopperTensorMap tmap_x{}, tmap_wg{}, tmap_wu{};
  if (!tma_encode_tiled_2d(tmap_x, x_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(total_tokens),
                           static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  const uint64_t slab_rows = static_cast<uint64_t>(n_experts) * static_cast<uint64_t>(N);
  if (!tma_encode_tiled_2d(tmap_wg, w_gate_slab_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), slab_rows,
                           static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (fuse_swiglu) {
    if (!tma_encode_tiled_2d(tmap_wu, w_up_slab_e4m3, HopperTmaDataType::Uint8,
                             static_cast<uint64_t>(K), slab_rows,
                             static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
      return false;
    }
  } else {
    tmap_wu = tmap_wg;
  }

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  HopperL2PersistGuard l2_guard(
      stream, tel, env, HopperWorkloadKind::MoeGrouped,
      const_cast<uint8_t*>(x_e4m3), static_cast<size_t>(total_tokens) * static_cast<size_t>(K));

  const auto* k_tiles = reinterpret_cast<const HopperMoeGroupTile*>(d_tiles);
  const dim3 grid(static_cast<unsigned>(n_tiles));
  const dim3 block(256u);

  if (fuse_swiglu) {
    static vx::gpu::PerDeviceOnce s_moe_glu_smem;
    constexpr size_t kSmem = 3u * (3u * 8192u) + 1024u;  // 73 KiB
    if (!configure_dynamic_smem_once(s_moe_glu_smem, dev, stream, k_hopper_moe_grouped_fp8_wgmma_sm90<true>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_moe_grouped_fp8_wgmma_sm90<true>, grid, block, kSmem, stream, use_pdl,
               tmap_x, tmap_wg, tmap_wu, k_tiles, n_tiles, expert_scale_gate, expert_scale_up,
               y_out, N, K, ldy) == cudaSuccess;
  } else {
    static vx::gpu::PerDeviceOnce s_moe_lin_smem;
    constexpr size_t kSmem = 3u * (2u * 8192u) + 2048u;  // 50 KiB
    if (!configure_dynamic_smem_once(s_moe_lin_smem, dev, stream, k_hopper_moe_grouped_fp8_wgmma_sm90<false>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_moe_grouped_fp8_wgmma_sm90<false>, grid, block, kSmem, stream, use_pdl,
               tmap_x, tmap_wg, tmap_wu, k_tiles, n_tiles, expert_scale_gate, expert_scale_up,
               y_out, N, K, ldy) == cudaSuccess;
  }
}

bool hopper_launch_fa3_mla_fp8kv_wgmma(
    const uint8_t* q_e4m3,
    const uint8_t* k_e4m3,
    const uint8_t* v_e4m3,
    const int32_t* page_table,
    int page_size,
    int total_kv_rows,
    const float* q_scales,
    const float* k_scales,
    const float* v_scales,
    int kv_scale_stride,
    int scale_block_tokens,
    float* o_out_f32,
    int seq_q,
    int seq_kv,
    int n_heads_q,
    int n_heads_kv,
    int d_qk,
    int d_v,
    int q_pos_offset,
    float softmax_scale,
    bool causal,
    cudaStream_t stream) {
  if (!q_e4m3 || !k_e4m3 || !v_e4m3 || !o_out_f32 ||
      seq_q <= 0 || seq_kv <= 0 || n_heads_q <= 0 || n_heads_kv <= 0) {
    return false;
  }
  if (!((d_qk == 128 && d_v == 128) || (d_qk == 192 && d_v == 128))) return false;
  if (page_table != nullptr && (page_size <= 0 || (page_size & 63) != 0)) return false;

  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_fp8_kv, true)) return false;

  const uint64_t q_rows = static_cast<uint64_t>(n_heads_q) * static_cast<uint64_t>(seq_q);
  const uint64_t kv_rows = (total_kv_rows > 0)
                               ? static_cast<uint64_t>(total_kv_rows)
                               : (static_cast<uint64_t>(n_heads_kv) * static_cast<uint64_t>(seq_kv));

  HopperTensorMap tmap_q{}, tmap_k{}, tmap_v{};
  if (!tma_encode_tiled_2d(tmap_q, q_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(d_qk), q_rows, static_cast<uint64_t>(d_qk),
                           64u, 64u, GmmaSwizzleMode::Swizzle64B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_k, k_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(d_qk), kv_rows, static_cast<uint64_t>(d_qk),
                           64u, 64u, GmmaSwizzleMode::Swizzle64B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_v, v_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(d_v), kv_rows, static_cast<uint64_t>(d_v),
                           128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  const dim3 grid(static_cast<unsigned>((seq_q + 63) >> 6), static_cast<unsigned>(n_heads_q));
  const dim3 block(256u);

  if (d_qk == 128) {
    static vx::gpu::PerDeviceOnce s_fa3_fp8_smem;
    // Q(8 KiB) + 3*K(24 KiB) + 3*V_raw(24 KiB) + 3*V_t(24 KiB) + P(4 KiB) + O(32 KiB) + mbar(2 KiB) = 118 KiB <= 227 KiB!
    constexpr size_t kSmem = 8192u + 3u * 8192u + 3u * 8192u + 3u * 8192u + 4096u + 32768u + 2048u;
    if (!configure_dynamic_smem_once(s_fa3_fp8_smem, dev, stream, k_hopper_fa3_mla_fp8kv_wgmma_sm90<128, 128, 3>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fa3_mla_fp8kv_wgmma_sm90<128, 128, 3>, grid, block, kSmem, stream, use_pdl,
               tmap_q, tmap_k, tmap_v, page_table, page_size, q_scales, k_scales, v_scales,
               kv_scale_stride, scale_block_tokens, o_out_f32, seq_q, seq_kv, n_heads_q, n_heads_kv,
               q_pos_offset, softmax_scale, causal) == cudaSuccess;
  } else {
    static vx::gpu::PerDeviceOnce s_mla_fp8_smem;
    // Q(12 KiB) + 3*K(36 KiB) + 3*V_raw(24 KiB) + 3*V_t(24 KiB) + P(4 KiB) + O(32 KiB) + mbar(2 KiB) = 134 KiB <= 227 KiB!
    constexpr size_t kSmem = 12288u + 3u * 12288u + 3u * 8192u + 3u * 8192u + 4096u + 32768u + 2048u;
    if (!configure_dynamic_smem_once(s_mla_fp8_smem, dev, stream, k_hopper_fa3_mla_fp8kv_wgmma_sm90<192, 128, 3>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fa3_mla_fp8kv_wgmma_sm90<192, 128, 3>, grid, block, kSmem, stream, use_pdl,
               tmap_q, tmap_k, tmap_v, page_table, page_size, q_scales, k_scales, v_scales,
               kv_scale_stride, scale_block_tokens, o_out_f32, seq_q, seq_kv, n_heads_q, n_heads_kv,
               q_pos_offset, softmax_scale, causal) == cudaSuccess;
  }
}

namespace {

template <bool IS_MXFP4>
bool hopper_launch_w4a8_linear_impl(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    bool is_sp,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream,
    int cluster_override = -1,
    int v2_mode_override = -1) {
  if (!d_w || (!d_x_f32 && !d_x_f16) || N <= 0 || K <= 0 || M <= 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  HopperEnvConfig env = cached_hopper_env_config();
  if (cluster_override == 0) env.enable_cluster_multicast = HopperTriState::Off;
  else if (cluster_override == 1) env.enable_cluster_multicast = HopperTriState::On;
  const auto plan = plan_hopper_w4a8_dispatch(M, N, K, IS_MXFP4, tel, env);
  if (plan.mode == HopperW4A8Mode::Fallback) return false;

  const size_t eff_rb = (row_stride_bytes > 0)
                            ? row_stride_bytes
                            : (IS_MXFP4 ? (static_cast<size_t>(K >> 5) * kHopperMxfp4BlockBytes)
                                        : (static_cast<size_t>(K >> 6) * kHopperNvfp4BlockBytes));
  const auto* x16 = static_cast<const __half*>(d_x_f16);
  const int eff_ldx = (ldx > 0) ? ldx : K;

  if (plan.mode == HopperW4A8Mode::DecodeHbm3Pdl && M <= 8) {
    const dim3 grid(static_cast<unsigned>((N + 3) >> 2));
    const dim3 block(128u);
    if (M == 1) {
      return launch_kernel_pdl(
                 k_hopper_w4a8_decode_hbm3_pdl_sm90<IS_MXFP4, 1>, grid, block, 0u, stream, plan.use_pdl,
                 d_w, eff_rb, is_sp, d_x_f32, x16, eff_ldx, M, N, K, out_segs, accumulate) == cudaSuccess;
    } else if (M <= 4) {
      return launch_kernel_pdl(
                 k_hopper_w4a8_decode_hbm3_pdl_sm90<IS_MXFP4, 4>, grid, block, 0u, stream, plan.use_pdl,
                 d_w, eff_rb, is_sp, d_x_f32, x16, eff_ldx, M, N, K, out_segs, accumulate) == cudaSuccess;
    } else {
      return launch_kernel_pdl(
                 k_hopper_w4a8_decode_hbm3_pdl_sm90<IS_MXFP4, 8>, grid, block, 0u, stream, plan.use_pdl,
                 d_w, eff_rb, is_sp, d_x_f32, x16, eff_ldx, M, N, K, out_segs, accumulate) == cudaSuccess;
    }
  }

  // Prefill / Batched W4A8-FP8 WGMMA (`M >= 16`, `K % 128 == 0`, requires activation FP8 scratch)
  if (plan.mode != HopperW4A8Mode::PrefillWgmmaFp8 || !d_scratch || scratch_bytes < plan.act_scratch_bytes) {
    return false;
  }
  const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  uint8_t* d_a_e4m3 = static_cast<uint8_t*>(d_scratch);
  float* d_sfa = reinterpret_cast<float*>(d_a_e4m3 + al256(static_cast<size_t>(M) * static_cast<size_t>(K)));

  // Step 1: Quantize activations -> Block-128 FP8 E4M3 + sfa[M, K/128] (32 blocks/CTA, STG.128 + PDL).
  const int q_grid = std::min(4096, (M * nb128 + 31) / 32);
  const cudaError_t q_err = (x16 != nullptr)
      ? launch_kernel_pdl(k_hopper_quantize_act_e4m3_128_sm90<true>,
                          dim3(static_cast<unsigned>(q_grid)), dim3(256u), 0u, stream, plan.use_pdl,
                          d_x_f32, x16, eff_ldx, M, K, d_a_e4m3, d_sfa)
      : launch_kernel_pdl(k_hopper_quantize_act_e4m3_128_sm90<false>,
                          dim3(static_cast<unsigned>(q_grid)), dim3(256u), 0u, stream, plan.use_pdl,
                          d_x_f32, x16, eff_ldx, M, K, d_a_e4m3, d_sfa);
  if (q_err != cudaSuccess) return false;

  // Step 2a (M >= 65): Persistent 132-CTA + Optional 2x1 Cluster TMA Multicast FP8 QGMMA!
  if (M >= 65) {
    const int v2_mode = (v2_mode_override >= 0) ? v2_mode_override : cached_hopper_fp8_v2_mode();
    const auto strip = get_hopper_strip_scratch(dev, stream);
    const size_t bytes_per_row = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float);
    const size_t sfb_pad_reserve = al256(static_cast<size_t>(nb128) * 256u * sizeof(float)) + 256u;
    const size_t usable_strip = (strip.ptr && strip.bytes > sfb_pad_reserve) ? (strip.bytes - sfb_pad_reserve) : 0u;
    const int max_rows_raw = (usable_strip > 0u) ? static_cast<int>(usable_strip / bytes_per_row) : 0;
    const int max_rows = (v2_mode > 0 && max_rows_raw >= 256) ? (max_rows_raw & ~255) : (max_rows_raw & ~127);
    if (max_rows >= 128) {
      HopperTensorMap tmap_a128{};
      static vx::gpu::PerDeviceOnce s_fp8_128_smem[2];
      static vx::gpu::PerDeviceOnce s_fp8_128_v2_smem[2];
      static vx::gpu::PerDeviceOnce s_fp8_256_v2_smem[2];
      constexpr size_t kSmem128 = 4u * (16384u + 16384u) + 8u * 512u + 2048u;        // 134 KiB (Cycle 7)
      constexpr size_t kSmem128V2 = 5u * (16384u + 16384u) + 10u * 512u + 2048u;     // 167 KiB (V2 5-stage)
      constexpr size_t kSmem256V2 = 4u * (16384u + 32768u) + 8u * 1024u + 2048u;     // 202 KiB (V2 128x256)
      if (tma_encode_tiled_2d(tmap_a128, d_a_e4m3, HopperTmaDataType::Uint8,
                              static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                              static_cast<uint64_t>(K), 128u, 128u, GmmaSwizzleMode::Swizzle128B)) {
        uint8_t* d_w_e4m3 = strip.ptr;
        bool all_ok = true;
        for (int row_off = 0; row_off < N; row_off += max_rows) {
          const int n_strip = std::min(max_rows, N - row_off);
          const size_t w_bytes = al256(static_cast<size_t>(n_strip) * static_cast<size_t>(K));
          float* d_sfb_t = reinterpret_cast<float*>(d_w_e4m3 + w_bytes);

          const auto gplan256 = plan_hopper_persistent_gemm_bn256(M, n_strip, K, tel.sm_count, env);
          const bool use_256_v2 = (v2_mode >= 2 && n_strip >= 256) ||
                                  (v2_mode == 1 && n_strip >= 256 &&
                                   gplan256.total_tiles >= std::max(1, (tel.sm_count * 3) / 4));
          const int sfb_stride = use_256_v2 ? ((n_strip + 255) & ~255) : ((n_strip + 127) & ~127);

          if (v2_mode >= 1) {
            const int total_jobs = ((sfb_stride + 7) >> 3) * nb128;
            const int up_grid = std::min(4096, (total_jobs + 7) / 8);
            if (launch_kernel_pdl(
                    k_hopper_unpack_w4_strip_e4m3_v2_sm90<IS_MXFP4>,
                    dim3(static_cast<unsigned>(up_grid)), dim3(256u), 0u, stream, plan.use_pdl,
                    d_w, eff_rb, N, row_off, n_strip, sfb_stride, K, is_sp, d_w_e4m3, d_sfb_t,
                    /*wait_before_write=*/(row_off > 0)) != cudaSuccess) {
              all_ok = false;
              break;
            }
          } else {
            const int total_jobs = ((n_strip + 7) >> 3) * nb128;
            const int up_grid = std::min(4096, (total_jobs + 7) / 8);
            if (launch_kernel_pdl(
                    k_hopper_unpack_w4_strip_e4m3_sm90<IS_MXFP4>,
                    dim3(static_cast<unsigned>(up_grid)), dim3(256u), 0u, stream, plan.use_pdl,
                    d_w, eff_rb, N, row_off, n_strip, K, is_sp, d_w_e4m3, d_sfb_t,
                    /*wait_before_write=*/(row_off > 0)) != cudaSuccess) {
              all_ok = false;
              break;
            }
          }

          HopperTensorMap tmap_b128{};
          if (!tma_encode_tiled_2d(tmap_b128, d_w_e4m3, HopperTmaDataType::Uint8,
                                   static_cast<uint64_t>(K), static_cast<uint64_t>(n_strip),
                                   static_cast<uint64_t>(K), 128u, 128u, GmmaSwizzleMode::Swizzle128B)) {
            all_ok = false;
            break;
          }

          if (use_256_v2) {
            const dim3 grid256(static_cast<unsigned>(gplan256.launch_ctas));
            if (gplan256.use_cluster_2x1) {
              if (!configure_dynamic_smem_once(
                      s_fp8_256_v2_smem[1], dev, stream, k_hopper_fp8_wgmma_128x256_v2_sm90<true, true>, kSmem256V2) ||
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x256_v2_sm90<true, true>, grid256, dim3(384u), kSmem256V2, stream,
                      plan.use_pdl, true,
                      tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                      gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, out_segs, accumulate) != cudaSuccess) {
                all_ok = false;
                break;
              }
            } else {
              if (!configure_dynamic_smem_once(
                      s_fp8_256_v2_smem[0], dev, stream, k_hopper_fp8_wgmma_128x256_v2_sm90<false, true>, kSmem256V2) ||
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x256_v2_sm90<false, true>, grid256, dim3(384u), kSmem256V2, stream,
                      plan.use_pdl, false,
                      tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                      gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, out_segs, accumulate) != cudaSuccess) {
                all_ok = false;
                break;
              }
            }
          } else if (v2_mode >= 1) {
            const auto gplan = plan_hopper_persistent_gemm(M, n_strip, K, tel.sm_count, env);
            const dim3 grid128(static_cast<unsigned>(gplan.launch_ctas));
            if (gplan.use_cluster_2x1) {
              if (!configure_dynamic_smem_once(
                      s_fp8_128_v2_smem[1], dev, stream, k_hopper_fp8_wgmma_128x128_v2_sm90<true, true>, kSmem128V2) ||
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x128_v2_sm90<true, true>, grid128, dim3(384u), kSmem128V2, stream,
                      plan.use_pdl, true,
                      tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                      gplan.m_tiles, gplan.n_tiles, gplan.group_m, out_segs, accumulate) != cudaSuccess) {
                all_ok = false;
                break;
              }
            } else {
              if (!configure_dynamic_smem_once(
                      s_fp8_128_v2_smem[0], dev, stream, k_hopper_fp8_wgmma_128x128_v2_sm90<false, true>, kSmem128V2) ||
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x128_v2_sm90<false, true>, grid128, dim3(384u), kSmem128V2, stream,
                      plan.use_pdl, false,
                      tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                      gplan.m_tiles, gplan.n_tiles, gplan.group_m, out_segs, accumulate) != cudaSuccess) {
                all_ok = false;
                break;
              }
            }
          } else {
            // Exact Cycle 7 baseline (VX_HOPPER_FP8_WGMMA_V2=0)
            const auto gplan = plan_hopper_persistent_gemm(M, n_strip, K, tel.sm_count, env);
            const dim3 grid128(static_cast<unsigned>(gplan.launch_ctas));
            if (gplan.use_cluster_2x1) {
              if (!configure_dynamic_smem_once(
                      s_fp8_128_smem[1], dev, stream, k_hopper_fp8_wgmma_128x128_outseg_sm90<true>, kSmem128) ||
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x128_outseg_sm90<true>, grid128, dim3(384u), kSmem128, stream,
                      plan.use_pdl, true,
                      tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, row_off, K,
                      gplan.m_tiles, gplan.n_tiles, gplan.group_m, out_segs, accumulate) != cudaSuccess) {
                all_ok = false;
                break;
              }
            } else {
              if (!configure_dynamic_smem_once(
                      s_fp8_128_smem[0], dev, stream, k_hopper_fp8_wgmma_128x128_outseg_sm90<false>, kSmem128) ||
                  launch_kernel_pdl_cluster(
                      k_hopper_fp8_wgmma_128x128_outseg_sm90<false>, grid128, dim3(384u), kSmem128, stream,
                      plan.use_pdl, false,
                      tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, row_off, K,
                      gplan.m_tiles, gplan.n_tiles, gplan.group_m, out_segs, accumulate) != cudaSuccess) {
                all_ok = false;
                break;
              }
            }
          }
        }
        if (all_ok) return true;
      }
    }
  }

  // Step 2b (M = 16..64 or fallback): Direct warp-specialized W4A8-FP8 WGMMA!
  HopperTensorMap tmap_a{};
  if (!tma_encode_tiled_2d(tmap_a, d_a_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                           static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  static vx::gpu::PerDeviceOnce s_w4_smem[2];
  constexpr size_t kSmem = 3u * (8192u + 8192u + 256u) + 16384u + 2048u;
  auto kernel = k_hopper_w4a8_wgmma_gemm_sm90<IS_MXFP4>;
  if (!configure_dynamic_smem_once(s_w4_smem[IS_MXFP4 ? 1 : 0], dev, stream, kernel, kSmem)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>((M + 63) >> 6));
  const dim3 block(256u);
  return launch_kernel_pdl(
             kernel, grid, block, kSmem, stream, plan.use_pdl,
             tmap_a, d_sfa, d_w, eff_rb, is_sp, M, N, K, out_segs, accumulate) == cudaSuccess;
}

}  // namespace

bool hopper_launch_nvfp4_w4a8_linear(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    bool is_sp,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream) {
  return hopper_launch_w4a8_linear_impl<false>(
      d_w, row_stride_bytes, N, K, d_x_f32, ldx, d_x_f16, M,
      out_segs, accumulate, is_sp, d_scratch, scratch_bytes, stream);
}

bool hopper_launch_mxfp4_w4a8_linear(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream) {
  return hopper_launch_w4a8_linear_impl<true>(
      d_w, row_stride_bytes, N, K, d_x_f32, ldx, d_x_f16, M,
      out_segs, accumulate, false, d_scratch, scratch_bytes, stream);
}

namespace {

bool hopper_launch_mxfp8_linear_impl(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream,
    int cluster_override = -1,
    int v2_mode_override = -1) {
  if (!d_w || (!d_x_f32 && !d_x_f16) || N <= 0 || K <= 0 || M < 16 || (K & 127) != 0) return false;
  if (!cached_hopper_mxfp8_wgmma_enabled()) return false;

  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  HopperEnvConfig env = cached_hopper_env_config();
  if (cluster_override == 0) env.enable_cluster_multicast = HopperTriState::Off;
  else if (cluster_override == 1) env.enable_cluster_multicast = HopperTriState::On;
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma, true)) {
    return false;
  }

  const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t a_bytes = al256(static_cast<size_t>(M) * static_cast<size_t>(K));
  const size_t sfa_bytes = al256(static_cast<size_t>(M) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t act_scratch_bytes = a_bytes + sfa_bytes;
  if (!d_scratch || scratch_bytes < act_scratch_bytes) return false;

  const size_t bytes_per_row = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float);
  const size_t sfb_pad_reserve = al256(static_cast<size_t>(nb128) * 256u * sizeof(float)) + 256u;
  HopperStripBuf strip = get_hopper_strip_scratch(dev, stream);
  if (!strip.ptr && scratch_bytes > act_scratch_bytes + sfb_pad_reserve) {
    strip.ptr = static_cast<uint8_t*>(d_scratch) + act_scratch_bytes;
    strip.bytes = scratch_bytes - act_scratch_bytes;
  }
  const size_t usable_strip = (strip.ptr && strip.bytes > sfb_pad_reserve) ? (strip.bytes - sfb_pad_reserve) : 0u;
  const int max_rows_raw = (usable_strip > 0u) ? static_cast<int>(usable_strip / bytes_per_row) : 0;
  const int max_rows = (max_rows_raw >= 256) ? (max_rows_raw & ~255) : (max_rows_raw & ~127);
  if (max_rows < 128) return false;

  uint8_t* d_a_e4m3 = static_cast<uint8_t*>(d_scratch);
  float* d_sfa = reinterpret_cast<float*>(d_a_e4m3 + a_bytes);
  HopperTensorMap tmap_a128{};
  if (!tma_encode_tiled_2d(tmap_a128, d_a_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                           static_cast<uint64_t>(K), 128u, 128u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  const size_t eff_rb = (row_stride_bytes > 0)
                            ? row_stride_bytes
                            : (static_cast<size_t>(K >> 5) * kHopperMxfp8BlockBytes);
  const auto* x16 = static_cast<const __half*>(d_x_f16);
  const int eff_ldx = (ldx > 0) ? ldx : K;
  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);

  // Step 1: Quantize activations -> Block-128 FP8 E4M3 + sfa[M, K/128] (direct from F32 when d_x_f16 == nullptr).
  const int q_grid = std::min(4096, (M * nb128 + 31) / 32);
  const cudaError_t q_err = (x16 != nullptr)
      ? launch_kernel_pdl(k_hopper_quantize_act_e4m3_128_sm90<true>,
                          dim3(static_cast<unsigned>(q_grid)), dim3(256u), 0u, stream, use_pdl,
                          d_x_f32, x16, eff_ldx, M, K, d_a_e4m3, d_sfa)
      : launch_kernel_pdl(k_hopper_quantize_act_e4m3_128_sm90<false>,
                          dim3(static_cast<unsigned>(q_grid)), dim3(256u), 0u, stream, use_pdl,
                          d_x_f32, x16, eff_ldx, M, K, d_a_e4m3, d_sfa);
  if (q_err != cudaSuccess) return false;

  // Step 2: Strip-unpack MXFP8 -> Block-128 E4M3 + sfb_t, then run Persistent 128x256 V2 / 128x128 V2 QGMMA!
  static vx::gpu::PerDeviceOnce s_mxfp8_128_v2_smem[2];
  static vx::gpu::PerDeviceOnce s_mxfp8_256_v2_smem[2];
  constexpr size_t kSmem128V2 = 5u * (16384u + 16384u) + 10u * 512u + 2048u;     // 167 KiB (V2 5-stage)
  constexpr size_t kSmem256V2 = 4u * (16384u + 32768u) + 8u * 1024u + 2048u;     // 202 KiB (V2 128x256)
  const int v2_mode = (v2_mode_override >= 0) ? v2_mode_override : cached_hopper_fp8_v2_mode();
  uint8_t* d_w_e4m3 = strip.ptr;

  for (int row_off = 0; row_off < N; row_off += max_rows) {
    const int n_strip = std::min(max_rows, N - row_off);
    const size_t w_bytes = al256(static_cast<size_t>(n_strip) * static_cast<size_t>(K));
    float* d_sfb_t = reinterpret_cast<float*>(d_w_e4m3 + w_bytes);

    const auto gplan256 = plan_hopper_persistent_gemm_bn256(M, n_strip, K, tel.sm_count, env);
    const bool use_256_v2 = (v2_mode >= 2 && n_strip >= 256) ||
                            (v2_mode == 1 && n_strip >= 256 &&
                             gplan256.total_tiles >= std::max(1, (tel.sm_count * 3) / 4));
    const int sfb_stride = use_256_v2 ? ((n_strip + 255) & ~255) : ((n_strip + 127) & ~127);

    const int total_jobs = ((sfb_stride + 7) >> 3) * nb128;
    const int up_grid = std::min(4096, (total_jobs + 7) / 8);
    if (launch_kernel_pdl(
            k_hopper_unpack_mxfp8_strip_e4m3_sm90<0>,
            dim3(static_cast<unsigned>(up_grid)), dim3(256u), 0u, stream, use_pdl,
            d_w, eff_rb, N, row_off, n_strip, sfb_stride, K, d_w_e4m3, d_sfb_t,
            /*wait_before_write=*/(row_off > 0)) != cudaSuccess) {
      return false;
    }

    HopperTensorMap tmap_b128{};
    if (!tma_encode_tiled_2d(tmap_b128, d_w_e4m3, HopperTmaDataType::Uint8,
                             static_cast<uint64_t>(K), static_cast<uint64_t>(n_strip),
                             static_cast<uint64_t>(K), 128u, 128u, GmmaSwizzleMode::Swizzle128B)) {
      return false;
    }

    if (use_256_v2) {
      const dim3 grid256(static_cast<unsigned>(gplan256.launch_ctas));
      if (gplan256.use_cluster_2x1) {
        if (!configure_dynamic_smem_once(
                s_mxfp8_256_v2_smem[1], dev, stream, k_hopper_fp8_wgmma_128x256_v2_sm90<true, true>, kSmem256V2) ||
            launch_kernel_pdl_cluster(
                k_hopper_fp8_wgmma_128x256_v2_sm90<true, true>, grid256, dim3(384u), kSmem256V2, stream,
                use_pdl, true,
                tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, out_segs, accumulate) != cudaSuccess) {
          return false;
        }
      } else {
        if (!configure_dynamic_smem_once(
                s_mxfp8_256_v2_smem[0], dev, stream, k_hopper_fp8_wgmma_128x256_v2_sm90<false, true>, kSmem256V2) ||
            launch_kernel_pdl_cluster(
                k_hopper_fp8_wgmma_128x256_v2_sm90<false, true>, grid256, dim3(384u), kSmem256V2, stream,
                use_pdl, false,
                tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                gplan256.m_tiles, gplan256.n_tiles, gplan256.group_m, out_segs, accumulate) != cudaSuccess) {
          return false;
        }
      }
    } else {
      const auto gplan = plan_hopper_persistent_gemm(M, n_strip, K, tel.sm_count, env);
      const dim3 grid128(static_cast<unsigned>(gplan.launch_ctas));
      if (gplan.use_cluster_2x1) {
        if (!configure_dynamic_smem_once(
                s_mxfp8_128_v2_smem[1], dev, stream, k_hopper_fp8_wgmma_128x128_v2_sm90<true, true>, kSmem128V2) ||
            launch_kernel_pdl_cluster(
                k_hopper_fp8_wgmma_128x128_v2_sm90<true, true>, grid128, dim3(384u), kSmem128V2, stream,
                use_pdl, true,
                tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                gplan.m_tiles, gplan.n_tiles, gplan.group_m, out_segs, accumulate) != cudaSuccess) {
          return false;
        }
      } else {
        if (!configure_dynamic_smem_once(
                s_mxfp8_128_v2_smem[0], dev, stream, k_hopper_fp8_wgmma_128x128_v2_sm90<false, true>, kSmem128V2) ||
            launch_kernel_pdl_cluster(
                k_hopper_fp8_wgmma_128x128_v2_sm90<false, true>, grid128, dim3(384u), kSmem128V2, stream,
                use_pdl, false,
                tmap_a128, tmap_b128, d_sfa, d_sfb_t, M, n_strip, sfb_stride, row_off, K,
                gplan.m_tiles, gplan.n_tiles, gplan.group_m, out_segs, accumulate) != cudaSuccess) {
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

bool hopper_launch_mxfp8_linear(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream) {
  return hopper_launch_mxfp8_linear_impl(
      d_w, row_stride_bytes, N, K, d_x_f32, ldx, d_x_f16, M,
      out_segs, accumulate, d_scratch, scratch_bytes, stream);
}

bool hopper_can_skip_f16_cast(
    uint32_t ggml_type,
    int M,
    int K,
    size_t scratch_bytes,
    bool is_sp_known_false,
    cudaStream_t stream) {
  if (!cached_hopper_skip_f16_cast_enabled()) return false;
  if (M < 32 || K <= 0 || (K & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  if (!tel.is_hopper_exact()) return false;
  const auto& env = cached_hopper_env_config();
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma, true)) {
    return false;
  }

  const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t act_need = al256(static_cast<size_t>(M) * static_cast<size_t>(K)) +
                          al256(static_cast<size_t>(M) * static_cast<size_t>(nb128) * sizeof(float));
  if (scratch_bytes < act_need) return false;

  const int t = static_cast<int>(ggml_type);
  if (vx::quant::nvfp4::is_nvfp4(t)) {
    if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_w4a8_fp8, true)) return false;
    // `dispatch_nvfp4_linear_sm120` only dispatches `NVFP4-SP` to Hopper W4A8 WGMMA for `M >= 65`;
    // `M = 1..64` runs `k_hopper_nvfp4_sp_m1_sm90` / `k_hopper_nvfp4_sp_tc_sm90`, which REQUIRE `d_x_f16`!
    return is_sp_known_false ? (M >= 32) : (M >= 65);
  }
  if (vx::quant::nvfp4::is_mxfp4(t)) {
    return hopper_feature_enabled(env.enable_hopper_pack, env.enable_w4a8_fp8, true);
  }
  if (vx::quant::nvfp4::is_mxfp8(t)) {
    if (!cached_hopper_mxfp8_wgmma_enabled()) return false;
    const size_t bytes_per_row = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float);
    const size_t sfb_pad_reserve = al256(static_cast<size_t>(nb128) * 256u * sizeof(float)) + 256u;
    const size_t min_strip_bytes = 128u * bytes_per_row + sfb_pad_reserve;
    const auto strip = get_hopper_strip_scratch(dev, stream);
    const size_t avail_strip = strip.ptr
                                   ? strip.bytes
                                   : ((scratch_bytes > act_need) ? (scratch_bytes - act_need) : 0u);
    return avail_strip >= min_strip_bytes;
  }
  return false;
}

bool hopper_launch_moe_grouped_w4a8(
    bool is_mxfp4,
    const uint8_t* x_e4m3,
    const float* sfa_blk128,
    int total_tokens,
    const uint8_t* w_gate_slab,
    const uint8_t* w_up_slab,
    size_t row_stride_bytes,
    int n_experts,
    const HopperMoeGroupTileDesc* d_tiles,
    int n_tiles,
    const float* expert_scale_gate,
    const float* expert_scale_up,
    float* y_out,
    int N,
    int K,
    int ldy,
    bool fuse_swiglu,
    cudaStream_t stream) {
  if (!x_e4m3 || !w_gate_slab || !d_tiles || !y_out ||
      total_tokens <= 0 || n_experts <= 0 || n_tiles <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) {
    return false;
  }
  if (fuse_swiglu && !w_up_slab) return false;

  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_w4a8_fp8, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_moe_grouped, true)) {
    return false;
  }

  HopperTensorMap tmap_x{};
  if (!tma_encode_tiled_2d(tmap_x, x_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(total_tokens),
                           static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  const size_t eff_rb = (row_stride_bytes > 0)
                            ? row_stride_bytes
                            : (is_mxfp4 ? (static_cast<size_t>(K >> 5) * kHopperMxfp4BlockBytes)
                                        : (static_cast<size_t>(K >> 6) * kHopperNvfp4BlockBytes));
  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  HopperL2PersistGuard l2_guard(
      stream, tel, env, HopperWorkloadKind::MoeGrouped,
      const_cast<uint8_t*>(x_e4m3), static_cast<size_t>(total_tokens) * static_cast<size_t>(K));

  const auto* k_tiles = reinterpret_cast<const HopperMoeGroupTile*>(d_tiles);
  const dim3 grid(static_cast<unsigned>(n_tiles));
  const dim3 block(256u);

  auto launch_variant = [&]<bool MX, bool GLU>(vx::gpu::PerDeviceOnce& guard) -> bool {
    // 2 * (X 8K + Wg 8K + optional Wu 8K) + facc_g 16K + optional facc_u 16K + scales/mbar 3K
    constexpr size_t kSmem = GLU ? (2u * 24576u + 32768u + 3072u) : (2u * 16384u + 16384u + 3072u);
    auto kfn = k_hopper_moe_grouped_w4a8_wgmma_sm90<MX, GLU>;
    if (!configure_dynamic_smem_once(guard, dev, stream, kfn, kSmem)) return false;
    return launch_kernel_pdl(
               kfn, grid, block, kSmem, stream, use_pdl,
               tmap_x, sfa_blk128, w_gate_slab, w_up_slab, eff_rb, n_experts,
               k_tiles, n_tiles, expert_scale_gate, expert_scale_up, y_out, N, K, ldy) == cudaSuccess;
  };

  static vx::gpu::PerDeviceOnce s_moe_w4_smem[4];
  if (!is_mxfp4 && !fuse_swiglu) return launch_variant.template operator()<false, false>(s_moe_w4_smem[0]);
  if (!is_mxfp4 && fuse_swiglu)  return launch_variant.template operator()<false, true>(s_moe_w4_smem[1]);
  if (is_mxfp4 && !fuse_swiglu)  return launch_variant.template operator()<true, false>(s_moe_w4_smem[2]);
  return launch_variant.template operator()<true, true>(s_moe_w4_smem[3]);
}

bool hopper_launch_moe_decode_w4a8(
    bool is_mxfp4,
    const uint8_t* w_slab,
    size_t row_stride_bytes,
    const float* x_f32,
    int ldx,
    const int32_t* expert_ids,
    const float* expert_scales,
    int n_routed_pairs,
    int top_k,
    int n_experts,
    int N,
    int K,
    float* y_out,
    int ldy,
    cudaStream_t stream) {
  if (!w_slab || !x_f32 || !expert_ids || !y_out ||
      n_routed_pairs <= 0 || n_experts <= 0 || N <= 0 || K <= 0) {
    return false;
  }
  if ((is_mxfp4 && (K & 31) != 0) || (!is_mxfp4 && (K & 63) != 0)) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_w4a8_fp8, true)) return false;

  const size_t eff_rb = (row_stride_bytes > 0)
                            ? row_stride_bytes
                            : (is_mxfp4 ? (static_cast<size_t>(K >> 5) * kHopperMxfp4BlockBytes)
                                        : (static_cast<size_t>(K >> 6) * kHopperNvfp4BlockBytes));
  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  const dim3 grid(static_cast<unsigned>((N + 3) >> 2), static_cast<unsigned>(n_routed_pairs));
  const dim3 block(128u);
  if (is_mxfp4) {
    return launch_kernel_pdl(
               k_hopper_moe_decode_w4a8_hbm3_pdl_sm90<true>, grid, block, 0u, stream, use_pdl,
               w_slab, eff_rb, x_f32, ldx > 0 ? ldx : K, expert_ids, expert_scales,
               top_k, n_experts, N, K, y_out, ldy > 0 ? ldy : N) == cudaSuccess;
  }
  return launch_kernel_pdl(
             k_hopper_moe_decode_w4a8_hbm3_pdl_sm90<false>, grid, block, 0u, stream, use_pdl,
             w_slab, eff_rb, x_f32, ldx > 0 ? ldx : K, expert_ids, expert_scales,
             top_k, n_experts, N, K, y_out, ldy > 0 ? ldy : N) == cudaSuccess;
}

// =================================================================================================
// Comprehensive Hopper sm_90a Synthetic Kernel Parity Suite (`vx dense kcheck` & `vx gpu-kcheck`)
// Guarded to execute on Hopper (`cc == 90`); cleanly skips on non-Hopper GPUs (e.g. V100 sm_70).
// =================================================================================================

namespace {

bool hopper_launch_fa3_d128_prefill_impl(
    bool kv_int8,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* d_attn_out,
    const void* d_k_scale,
    const void* d_v_scale,
    const int32_t* d_block_table,
    int split_override_force,
    cudaStream_t stream) {
  if (M <= 0 || n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 ||
      !d_q || !d_k_cache || !d_v_cache || !d_attn_out) {
    return false;
  }
  if (kv_int8 && (!d_k_scale || !d_v_scale)) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto& env = cached_hopper_env_config();
  const auto tel = query_hopper_telemetry(dev);
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_fa3_dense, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_fa3_mla, true)) {
    return false;
  }

  const int split_ovr = (split_override_force >= 0) ? split_override_force : env.fa3_splitkv_override;
  auto sp_plan = plan_hopper_fa3_d128_splitkv(
      M, prefix_len, n_head, n_head_kv, is_sliding, sliding_window, tel.sm_count, 16, split_ovr);

  float* d_part_o = nullptr;
  float* d_part_m = nullptr;
  float* d_part_l = nullptr;
  const size_t n_rows = static_cast<size_t>(M) * static_cast<size_t>(n_head);
  if (sp_plan.n_splits > 1) {
    const auto sp_buf = get_hopper_fa3_splitkv_scratch(dev, stream);
    const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
    const size_t bytes_per_sp = n_rows * (128u * sizeof(float) + 2u * sizeof(float));
    int max_cap = 1;
    if (sp_buf.ptr && sp_buf.bytes > 1024u && bytes_per_sp > 0u) {
      max_cap = static_cast<int>(std::min<size_t>(16u, (sp_buf.bytes - 1024u) / bytes_per_sp));
    }
    sp_plan = plan_hopper_fa3_d128_splitkv(
        M, prefix_len, n_head, n_head_kv, is_sliding, sliding_window,
        tel.sm_count, std::max(1, max_cap), split_ovr);
    if (sp_plan.n_splits > 1 && sp_buf.ptr) {
      const size_t o_bytes = al256(n_rows * static_cast<size_t>(sp_plan.n_splits) * 128u * sizeof(float));
      const size_t ml_bytes = al256(n_rows * static_cast<size_t>(sp_plan.n_splits) * sizeof(float));
      if (o_bytes + 2u * ml_bytes <= sp_buf.bytes) {
        d_part_o = reinterpret_cast<float*>(sp_buf.ptr);
        d_part_m = reinterpret_cast<float*>(sp_buf.ptr + o_bytes);
        d_part_l = reinterpret_cast<float*>(sp_buf.ptr + o_bytes + ml_bytes);
      } else {
        sp_plan.n_splits = 1;
      }
    } else {
      sp_plan.n_splits = 1;
    }
  }

  constexpr size_t kFa3Smem = 3u * (2u * 16384u) + 1024u;  // 97 KiB (Q[32K]+2*K[32K]+2*V[32K]+slots -> 2 CTAs/SM!)
  static vx::gpu::PerDeviceOnce s_fa3_d128_smem[8];
  const dim3 grid(static_cast<unsigned>(n_head_kv),
                  static_cast<unsigned>(sp_plan.n_qt),
                  static_cast<unsigned>(sp_plan.n_splits));
  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  const auto* ks = static_cast<const __half*>(d_k_scale);
  const auto* vs = static_cast<const __half*>(d_v_scale);
  const bool has_softcap = (softcap > 0.0f);
  const bool split_kv = (sp_plan.n_splits > 1);

  auto launch_fa3 = [&]<bool I8, bool SC, bool SP>() -> bool {
    constexpr int kIdx = (I8 ? 4 : 0) | (SC ? 2 : 0) | (SP ? 1 : 0);
    auto kfn = k_hopper_fa3_d128_wgmma_sm90<I8, SC, SP>;
    if (!configure_dynamic_smem_once(s_fa3_d128_smem[kIdx], dev, stream, kfn, kFa3Smem)) {
      return false;
    }
    if (launch_kernel_pdl(
            kfn, grid, dim3(256u), kFa3Smem, stream, use_pdl,
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, ks, vs, d_block_table,
            sp_plan.n_splits, d_part_o, d_part_m, d_part_l) != cudaSuccess) {
      return false;
    }
    if constexpr (SP) {
      const dim3 cgrid(static_cast<unsigned>((n_rows + 7u) / 8u));
      if (launch_kernel_pdl(
              k_hopper_fa3_splitkv_combine_d128, cgrid, dim3(256u), 0u, stream, use_pdl,
              d_part_o, d_part_m, d_part_l, static_cast<int>(n_rows), sp_plan.n_splits,
              d_attn_out) != cudaSuccess) {
        return false;
      }
    }
    return true;
  };

  if (kv_int8) {
    if (has_softcap) {
      return split_kv ? launch_fa3.template operator()<true, true, true>()
                      : launch_fa3.template operator()<true, true, false>();
    }
    return split_kv ? launch_fa3.template operator()<true, false, true>()
                    : launch_fa3.template operator()<true, false, false>();
  } else {
    if (has_softcap) {
      return split_kv ? launch_fa3.template operator()<false, true, true>()
                      : launch_fa3.template operator()<false, true, false>();
    }
    return split_kv ? launch_fa3.template operator()<false, false, true>()
                    : launch_fa3.template operator()<false, false, false>();
  }
}

}  // namespace

bool hopper_launch_fa3_d128_prefill(
    bool kv_int8,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* d_attn_out,
    const void* d_k_scale,
    const void* d_v_scale,
    const int32_t* d_block_table,
    cudaStream_t stream) {
  return hopper_launch_fa3_d128_prefill_impl(
      kv_int8, d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_attn_out, d_k_scale, d_v_scale, d_block_table, -1, stream);
}

bool hopper_launch_m5_moe_mxfp4_up(
    int ng_max, int K, int M,
    const uint64_t* ptr_up, const int* starts, const int* cell_row,
    const int* exp_ff_opt, const float* x_f32, void* act_q_scratch, float* h_out, int h_stride,
    cudaStream_t stream, const int* d_counts, int R_hint, int n_cells_hint) {
  if (ng_max <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 ||
      !ptr_up || !starts || !cell_row || !x_f32 || !act_q_scratch || !h_out) {
    return false;
  }
  if (R_hint <= 0 || R_hint < 32) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto& env = cached_hopper_env_config();
  const auto tel = query_hopper_telemetry(dev);
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_moe_grouped, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_w4a8_fp8, true)) {
    return false;
  }

  constexpr size_t kM5Smem = 2u * (8192u + 16384u) + 4096u;  // 52 KiB (BM=64, BN=128, 2 stages)
  static vx::gpu::PerDeviceOnce s_m5_up_smem;
  if (!configure_dynamic_smem_once(s_m5_up_smem, dev, stream,
                                   k_hopper_m5_moe_mxfp4_wgmma_sm90<false, false>, kM5Smem)) {
    return false;
  }

  auto* act_q = static_cast<HopperE4m3Act128*>(act_q_scratch);
  const int nb_k = K >> 7;
  const int total_blks = R_hint * nb_k;
  k_hopper_m5_quant_act_e4m3<false><<<(total_blks + 3) >> 2, 128u, 0u, stream>>>(
      x_f32, K, R_hint, K, 0.0f, nullptr, act_q);

  const int avg_cells = (n_cells_hint > 0) ? ((n_cells_hint + ng_max - 1) / ng_max) : 64;
  const int z_tiles = std::clamp((avg_cells + 63) / 64, 1, 8);
  const dim3 grid(static_cast<unsigned>((M + 127) >> 7),
                  static_cast<unsigned>(std::min(ng_max, 512)),
                  static_cast<unsigned>(z_tiles));
  return launch_kernel_pdl(
             k_hopper_m5_moe_mxfp4_wgmma_sm90<false, false>,
             grid, dim3(128u), kM5Smem, stream, /*use_pdl=*/false,
             ng_max, K, M, ptr_up, starts, cell_row, static_cast<const float*>(nullptr),
             exp_ff_opt, act_q, nb_k, h_out, h_stride > 0 ? h_stride : M, d_counts) == cudaSuccess;
}



bool hopper_launch_m5_moe_mxfp4_down(
    int ng_max, int K, int M, bool atomic_out,
    const uint64_t* ptr_down, const int* starts, const int* cell_row, const float* cell_w,
    const int* exp_ff_opt, const float* h_f32, void* act_q_scratch, int h_stride, float* z_out,
    cudaStream_t stream, const int* d_counts, int R_hint, int n_cells_hint,
    bool fuse_relu2, float clamp_c) {
  if (ng_max <= 0 || K <= 0 || M <= 0 || (K & 63) != 0 ||
      !ptr_down || !starts || !cell_row || !h_f32 || !act_q_scratch || !z_out) {
    return false;
  }
  if (R_hint <= 0 || R_hint < 32 || n_cells_hint <= 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto& env = cached_hopper_env_config();
  const auto tel = query_hopper_telemetry(dev);
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_moe_grouped, true) ||
      !hopper_feature_enabled(env.enable_hopper_pack, env.enable_w4a8_fp8, true)) {
    return false;
  }

  constexpr size_t kM5Smem = 2u * (8192u + 16384u) + 4096u;  // 52 KiB (BM=64, BN=128, 2 stages)
  static vx::gpu::PerDeviceOnce s_m5_dn_at_smem, s_m5_dn_na_smem;
  if (atomic_out) {
    if (!configure_dynamic_smem_once(s_m5_dn_at_smem, dev, stream,
                                     k_hopper_m5_moe_mxfp4_wgmma_sm90<true, true>, kM5Smem)) {
      return false;
    }
  } else {
    if (!configure_dynamic_smem_once(s_m5_dn_na_smem, dev, stream,
                                     k_hopper_m5_moe_mxfp4_wgmma_sm90<true, false>, kM5Smem)) {
      return false;
    }
  }

  auto* act_q = static_cast<HopperE4m3Act128*>(act_q_scratch);
  const int nb_k = (K + 127) >> 7;
  const int act_ld = h_stride > 0 ? h_stride : K;
  const int total_blks = n_cells_hint * nb_k;
  if (fuse_relu2) {
    k_hopper_m5_quant_act_e4m3<true><<<(total_blks + 3) >> 2, 128u, 0u, stream>>>(
        h_f32, act_ld, n_cells_hint, K, clamp_c, d_counts, act_q, ng_max, starts, exp_ff_opt);
  } else {
    k_hopper_m5_quant_act_e4m3<false><<<(total_blks + 3) >> 2, 128u, 0u, stream>>>(
        h_f32, act_ld, n_cells_hint, K, 0.0f, d_counts, act_q, ng_max, starts, exp_ff_opt);
  }

  const int avg_cells = (n_cells_hint + ng_max - 1) / ng_max;
  const int z_tiles = std::clamp((avg_cells + 63) / 64, 1, 8);
  const dim3 grid(static_cast<unsigned>((M + 127) >> 7),
                  static_cast<unsigned>(std::min(ng_max, 512)),
                  static_cast<unsigned>(z_tiles));
  // Strict stream serialization after quant_act_e4m3 (zero PDL overlap race on d_counts/act_q!)
  if (atomic_out) {
    return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_wgmma_sm90<true, true>,
                             grid, dim3(128u), kM5Smem, stream, /*use_pdl=*/false,
                             ng_max, K, M, ptr_down, starts, cell_row, cell_w,
                             exp_ff_opt, act_q, nb_k, z_out, M, d_counts) == cudaSuccess;
  } else {
    return launch_kernel_pdl(k_hopper_m5_moe_mxfp4_wgmma_sm90<true, false>,
                             grid, dim3(128u), kM5Smem, stream, /*use_pdl=*/false,
                             ng_max, K, M, ptr_down, starts, cell_row, cell_w,
                             exp_ff_opt, act_q, nb_k, z_out, M, d_counts) == cudaSuccess;
  }
}

int run_hopper_sm90_kcheck(int device) {
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] hopper sm_90a kcheck: cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  const auto info = vx::gpu::query_device_exec_info(device);
  if (info.cc != 90) {
    std::printf("skip hopper sm_90a native WGMMA/TMA/PDL kcheck (device %d is sm_%d%d, requires sm_90)\n",
                device, info.cc_major, info.cc_minor);
    return 0;
  }

  int failures = 0;
  std::mt19937 rng(0x90A02026u);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  // ---- 1. Dynamic Zero-libcuda TMA 2D + 128B Swizzle Round-Trip ----
  {
    const int rows = 128, cols = 256;
    std::vector<uint8_t> h_src(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    uint8_t *d_src = nullptr, *d_dst = nullptr;
    (void)cudaMalloc(&d_src, h_src.size());
    (void)cudaMalloc(&d_dst, h_src.size());
    (void)cudaMemcpy(d_src, h_src.data(), h_src.size(), cudaMemcpyHostToDevice);
    (void)cudaMemset(d_dst, 0, h_src.size());

    HopperTensorMap tmap{};
    const bool enc_ok = tma_encode_tiled_2d(
        tmap, d_src, HopperTmaDataType::Uint8,
        static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols),
        128u, 64u, GmmaSwizzleMode::Swizzle128B);
    bool rt_ok = false;
    if (enc_ok) {
      k_hopper_tma_sw128_roundtrip_kcheck<<<dim3(cols / 128, rows / 64), 128>>>(tmap, d_dst, rows, cols);
      if (cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<uint8_t> h_got(h_src.size(), 0u);
        (void)cudaMemcpy(h_got.data(), d_dst, h_got.size(), cudaMemcpyDeviceToHost);
        rt_ok = (h_got == h_src);
      }
    }
    (void)cudaFree(d_src);
    (void)cudaFree(d_dst);
    if (!rt_ok) ++failures;
    std::printf(" [%s] Hopper sm_90a Dynamic TMA 2D (cuTensorMapEncodeTiled + 128B Swizzle Round-Trip)\n",
                rt_ok ? "PASS" : "FAIL");
  }

  // ---- 2. Programmatic Dependent Launch (PDL) Producer -> Consumer Overlap Parity ----
  {
    const int n = 4096;
    std::vector<float> h_in(n), h_got(n, 0.0f);
    for (int i = 0; i < n; ++i) h_in[i] = nd(rng);
    float *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
    (void)cudaMalloc(&d_in, n * sizeof(float));
    (void)cudaMalloc(&d_mid, n * sizeof(float));
    (void)cudaMalloc(&d_out, n * sizeof(float));
    (void)cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemset(d_mid, 0, n * sizeof(float));
    (void)cudaMemset(d_out, 0, n * sizeof(float));

    const dim3 grid((n + 127) / 128);
    const cudaError_t e0 = launch_kernel_pdl(
        k_hopper_pdl_producer_kcheck, grid, dim3(128), 0, nullptr, true, d_in, d_mid, n);
    const cudaError_t e1 = launch_kernel_pdl(
        k_hopper_pdl_consumer_kcheck, grid, dim3(128), 0, nullptr, true, d_mid, d_out, n);
    const cudaError_t es = cudaDeviceSynchronize();
    bool ok_pdl = (e0 == cudaSuccess && e1 == cudaSuccess && es == cudaSuccess);
    if (ok_pdl) {
      (void)cudaMemcpy(h_got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost);
      for (int i = 0; i < n; ++i) {
        const float exp_v = (h_in[i] * 2.5f + 1.25f) * 0.5f - 0.125f;
        if (std::fabs(h_got[i] - exp_v) > 1e-5f) {
          ok_pdl = false;
          break;
        }
      }
    }
    (void)cudaFree(d_in); (void)cudaFree(d_mid); (void)cudaFree(d_out);
    if (!ok_pdl) ++failures;
    std::printf(" [%s] Hopper sm_90a PDL (griddepcontrol producer -> consumer exact parity)\n",
                ok_pdl ? "PASS" : "FAIL");
  }

  // ---- 3. Warp-Specialized FP8 E4M3 WGMMA GEMM (Tensor-Scaled & Block-128 Scaled) ----
  {
    const int M = 128, N = 128, K = 256, n_blks = K / 128;
    std::vector<uint8_t> h_a(static_cast<size_t>(M) * K), h_b(static_cast<size_t>(N) * K);
    std::vector<float> h_sfa(static_cast<size_t>(M) * n_blks), h_sfb(static_cast<size_t>(N) * n_blks);
    for (auto& v : h_a) v = host_f32_to_e4m3(nd(rng) * 3.0f);
    for (auto& v : h_b) v = host_f32_to_e4m3(nd(rng) * 3.0f);
    for (auto& v : h_sfa) v = 0.25f + std::fabs(nd(rng));
    for (auto& v : h_sfb) v = 0.25f + std::fabs(nd(rng));

    std::vector<double> ref_ts(static_cast<size_t>(M) * N, 0.0);
    std::vector<double> ref_bs(static_cast<size_t>(M) * N, 0.0);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc_t = 0.0, acc_b = 0.0;
        for (int b = 0; b < n_blks; ++b) {
          double sub = 0.0;
          for (int k = b * 128; k < (b + 1) * 128; ++k) {
            sub += static_cast<double>(host_e4m3_to_f32(h_a[static_cast<size_t>(m) * K + k])) *
                   static_cast<double>(host_e4m3_to_f32(h_b[static_cast<size_t>(n) * K + k]));
          }
          acc_t += sub;
          acc_b += sub * static_cast<double>(h_sfa[static_cast<size_t>(m) * n_blks + b]) *
                         static_cast<double>(h_sfb[static_cast<size_t>(n) * n_blks + b]);
        }
        ref_ts[static_cast<size_t>(m) * N + n] = acc_t * 0.75;
        ref_bs[static_cast<size_t>(m) * N + n] = acc_b;
      }
    }

    uint8_t *d_a = nullptr, *d_b = nullptr;
    float *d_sfa = nullptr, *d_sfb = nullptr, *d_c = nullptr;
    (void)cudaMalloc(&d_a, h_a.size());
    (void)cudaMalloc(&d_b, h_b.size());
    (void)cudaMalloc(&d_sfa, h_sfa.size() * sizeof(float));
    (void)cudaMalloc(&d_sfb, h_sfb.size() * sizeof(float));
    (void)cudaMalloc(&d_c, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> h_got(static_cast<size_t>(M) * N, 0.0f);
    double rel_ts = 1.0, rel_bs = 1.0;
    if (hopper_launch_fp8_wgmma_gemm(d_a, d_b, nullptr, nullptr, 0.75f, d_c, M, N, K, N, false, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(h_got.data(), d_c, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_ts = eval_rel_l2(ref_ts, h_got);
    }
    if (hopper_launch_fp8_wgmma_gemm(d_a, d_b, d_sfa, d_sfb, 1.0f, d_c, M, N, K, N, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(h_got.data(), d_c, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_bs = eval_rel_l2(ref_bs, h_got);
    }
    (void)cudaFree(d_a); (void)cudaFree(d_b); (void)cudaFree(d_sfa); (void)cudaFree(d_sfb); (void)cudaFree(d_c);
    // Hopper QGMMA (`wgmma.e4m3`) accumulates internally in 14-bit FP22 (13-bit mantissa -> 2^-13 = 1.22e-4 quantum).
    const bool ok_fp8 = (rel_ts < 4e-4) && (rel_bs < 4e-4);
    if (!ok_fp8) ++failures;
    std::printf(" [%s] Hopper sm_90a FP8 E4M3 WGMMA GEMM (128x128x256): tensor relL2=%.2e | blk128 relL2=%.2e\n",
                ok_fp8 ? "PASS" : "FAIL", rel_ts, rel_bs);
  }

  // ---- 4. Warp-Specialized FlashAttention-3 (D=128) & MLA (D_qk=192, D_v=128) ----
  auto run_fa3_case = [&](const char* label, int d_qk, int d_v) {
    const int n_hq = 4, n_hkv = 2, sq = 128, skv = 128;
    const float sc = 1.0f / std::sqrt(static_cast<float>(d_qk));
    std::vector<__half> h_q(static_cast<size_t>(n_hq) * sq * d_qk);
    std::vector<__half> h_k(static_cast<size_t>(n_hkv) * skv * d_qk);
    std::vector<__half> h_v(static_cast<size_t>(n_hkv) * skv * d_v);
    for (auto& x : h_q) x = __float2half_rn(nd(rng) * 0.6f);
    for (auto& x : h_k) x = __float2half_rn(nd(rng) * 0.6f);
    for (auto& x : h_v) x = __float2half_rn(nd(rng) * 0.6f);

    std::vector<double> ref_o(static_cast<size_t>(n_hq) * sq * d_v, 0.0);
    for (int hq = 0; hq < n_hq; ++hq) {
      const int hkv = hq / (n_hq / n_hkv);
      for (int q = 0; q < sq; ++q) {
        std::vector<double> scores(skv, -1e30);
        double mx = -1e30;
        for (int k = 0; k <= q; ++k) {
          double dot = 0.0;
          for (int d = 0; d < d_qk; ++d) {
            dot += static_cast<double>(__half2float(h_q[(static_cast<size_t>(hq) * sq + q) * d_qk + d])) *
                   static_cast<double>(__half2float(h_k[(static_cast<size_t>(hkv) * skv + k) * d_qk + d]));
          }
          scores[k] = dot * sc;
          mx = std::max(mx, scores[k]);
        }
        double lsum = 0.0;
        for (int k = 0; k <= q; ++k) {
          scores[k] = std::exp(scores[k] - mx);
          lsum += scores[k];
        }
        for (int d = 0; d < d_v; ++d) {
          double acc = 0.0;
          for (int k = 0; k <= q; ++k) {
            acc += (scores[k] / lsum) *
                   static_cast<double>(__half2float(h_v[(static_cast<size_t>(hkv) * skv + k) * d_v + d]));
          }
          ref_o[(static_cast<size_t>(hq) * sq + q) * d_v + d] = acc;
        }
      }
    }

    __half *dev_q = nullptr, *dev_k = nullptr, *dev_v = nullptr;
    float* dev_o = nullptr;
    (void)cudaMalloc(&dev_q, h_q.size() * sizeof(__half));
    (void)cudaMalloc(&dev_k, h_k.size() * sizeof(__half));
    (void)cudaMalloc(&dev_v, h_v.size() * sizeof(__half));
    (void)cudaMalloc(&dev_o, ref_o.size() * sizeof(float));
    (void)cudaMemcpy(dev_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_k, h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_v, h_v.data(), h_v.size() * sizeof(__half), cudaMemcpyHostToDevice);

    double rel = 1.0;
    if (hopper_launch_fa3_mla_wgmma(dev_q, dev_k, dev_v, dev_o, sq, skv, n_hq, n_hkv, d_qk, d_v, 0, sc, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> h_got(ref_o.size(), 0.0f);
      (void)cudaMemcpy(h_got.data(), dev_o, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel = eval_rel_l2(ref_o, h_got);
    }
    (void)cudaFree(dev_q); (void)cudaFree(dev_k); (void)cudaFree(dev_v); (void)cudaFree(dev_o);
    const bool ok = (rel < 2e-3);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a %s (D_qk=%d D_v=%d causal, 228KiB SMEM TMA+WGMMA): relL2=%.2e\n",
                ok ? "PASS" : "FAIL", label, d_qk, d_v, rel);
  };
  run_fa3_case("FlashAttention-3", 128, 128);
  run_fa3_case("MLA Attention", 192, 128);

  // ---- 5. FITQ 2.0 WGMMA INT8 Prefill (M=64) & HBM3 PDL Decode (M=1) Parity ----
  {
    const int R_pf = 64, N = 64, K = 256, n_blks = K / 128;
    const vx::fitq2::Fitq2Code test_codes[] = {
        vx::fitq2::Fitq2Code::FQ1,
        vx::fitq2::Fitq2Code::FQ2,
        vx::fitq2::Fitq2Code::FQ3,
        vx::fitq2::Fitq2Code::FQ4,
        vx::fitq2::Fitq2Code::FQ5,
        vx::fitq2::Fitq2Code::FQ6,
    };
    std::vector<int8_t> h_xi8(static_cast<size_t>(R_pf) * K);
    std::vector<float> h_xsc(static_cast<size_t>(R_pf) * n_blks);
    std::vector<int32_t> h_xsum(static_cast<size_t>(R_pf) * n_blks, 0);
    std::vector<float> h_xwsum(R_pf, 0.0f);
    for (int r = 0; r < R_pf; ++r) {
      double ws = 0.0;
      for (int b = 0; b < n_blks; ++b) {
        h_xsc[static_cast<size_t>(r) * n_blks + b] = 0.01f + 0.02f * std::fabs(nd(rng));
        int32_t s = 0;
        for (int k = 0; k < 128; ++k) {
          const int8_t q = static_cast<int8_t>(static_cast<int>(rng() % 201u) - 100);
          h_xi8[static_cast<size_t>(r) * K + b * 128 + k] = q;
          s += q;
        }
        h_xsum[static_cast<size_t>(r) * n_blks + b] = s;
        ws += static_cast<double>(h_xsc[static_cast<size_t>(r) * n_blks + b]) * static_cast<double>(s);
      }
      h_xwsum[r] = static_cast<float>(ws);
    }
    std::vector<float> h_srow(N);
    for (float& s : h_srow) s = 0.05f + 0.1f * std::fabs(nd(rng));

    int8_t* d_xi8 = nullptr;
    float *d_xsc = nullptr, *d_xwsum = nullptr, *d_srow = nullptr, *d_ypf = nullptr, *d_ydec = nullptr;
    int32_t* d_xsum = nullptr;
    (void)cudaMalloc(&d_xi8, h_xi8.size());
    (void)cudaMalloc(&d_xsc, h_xsc.size() * sizeof(float));
    (void)cudaMalloc(&d_xsum, h_xsum.size() * sizeof(int32_t));
    (void)cudaMalloc(&d_xwsum, h_xwsum.size() * sizeof(float));
    (void)cudaMalloc(&d_srow, h_srow.size() * sizeof(float));
    (void)cudaMalloc(&d_ypf, static_cast<size_t>(R_pf) * N * sizeof(float));
    (void)cudaMalloc(&d_ydec, static_cast<size_t>(N) * sizeof(float));
    (void)cudaMemcpy(d_xi8, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xsum, h_xsum.data(), h_xsum.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xwsum, h_xwsum.data(), h_xwsum.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(float), cudaMemcpyHostToDevice);

    bool all_fq2_ok = true;
    double max_rel_pf = 0.0, max_rel_dec = 0.0;
    for (const auto code : test_codes) {
      const auto spec = vx::fitq2::fitq2_code_spec_value(code);
      const float unit = vx::fitq2::default_unit_f32(spec);
      const int KT = K / 16, NT = N / 16;
      std::vector<uint32_t> h_streams(static_cast<size_t>(KT) * NT * spec.W);
      for (uint32_t& w : h_streams) w = rng();

      // Golden FP64 decode via canonical fitq2_codec.h
      std::vector<float> h_w(static_cast<size_t>(N) * K, 0.0f);
      uint8_t tile_q[256];
      for (int kt = 0; kt < KT; ++kt) {
        for (int nt = 0; nt < NT; ++nt) {
          vx::fitq2::decode_ring(
              h_streams.data() + (static_cast<size_t>(kt) * NT + nt) * spec.W,
              256, spec, tile_q);
          for (int lr = 0; lr < 16; ++lr) {
            for (int lc = 0; lc < 16; ++lc) {
              const int gr = nt * 16 + lr;
              const int gc = kt * 16 + lc;
              h_w[static_cast<size_t>(gr) * K + gc] =
                  vx::fitq2::dequant_q_f32(tile_q[lr * 16 + lc], spec, unit, h_srow[gr]);
            }
          }
        }
      }

      std::vector<double> ref_pf(static_cast<size_t>(R_pf) * N, 0.0);
      for (int r = 0; r < R_pf; ++r) {
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int b = 0; b < n_blks; ++b) {
            const double sc = h_xsc[static_cast<size_t>(r) * n_blks + b];
            for (int k = b * 128; k < (b + 1) * 128; ++k) {
              acc += (static_cast<double>(h_xi8[static_cast<size_t>(r) * K + k]) * sc) *
                     static_cast<double>(h_w[static_cast<size_t>(n) * K + k]);
            }
          }
          ref_pf[static_cast<size_t>(r) * N + n] = acc;
        }
      }
      std::vector<double> ref_dec(ref_pf.begin(), ref_pf.begin() + N);

      uint32_t* d_st = nullptr;
      (void)cudaMalloc(&d_st, h_streams.size() * sizeof(uint32_t));
      (void)cudaMemcpy(d_st, h_streams.data(), h_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      double r_pf = 1.0, r_dec = 1.0;
      if (hopper_launch_fitq2_prefill_wgmma(static_cast<uint8_t>(code), d_st, d_srow, unit,
                                            d_xi8, d_xsc, d_xsum, d_xwsum, d_ypf, R_pf, N, K, N, false, nullptr) &&
          cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<float> got_pf(static_cast<size_t>(R_pf) * N, 0.0f);
        (void)cudaMemcpy(got_pf.data(), d_ypf, got_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
        r_pf = eval_rel_l2(ref_pf, got_pf);
      }
      if (hopper_launch_fitq2_decode_hbm3(static_cast<uint8_t>(code), d_st, d_srow, unit,
                                          d_xi8, d_xsc, d_xsum, d_xwsum, d_ydec, 1, N, K, N, false, nullptr) &&
          cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<float> got_dec(N, 0.0f);
        (void)cudaMemcpy(got_dec.data(), d_ydec, got_dec.size() * sizeof(float), cudaMemcpyDeviceToHost);
        r_dec = eval_rel_l2(ref_dec, got_dec);
      }
      (void)cudaFree(d_st);
      max_rel_pf = std::max(max_rel_pf, r_pf);
      max_rel_dec = std::max(max_rel_dec, r_dec);
      if (r_pf >= 1e-4 || r_dec >= 1e-4) all_fq2_ok = false;
    }
    (void)cudaFree(d_xi8); (void)cudaFree(d_xsc); (void)cudaFree(d_xsum);
    (void)cudaFree(d_xwsum); (void)cudaFree(d_srow); (void)cudaFree(d_ypf); (void)cudaFree(d_ydec);
    if (!all_fq2_ok) ++failures;
    std::printf(" [%s] Hopper sm_90a FITQ 2.0 (fq1..fq6) WGMMA-s8 Prefill maxRelL2=%.2e | HBM3-PDL Decode maxRelL2=%.2e\n",
                all_fq2_ok ? "PASS" : "FAIL", max_rel_pf, max_rel_dec);
  }

  // ---- 6. MoE Grouped FP8 WGMMA + Fused SwiGLU (TMA Expert Slabs + 50 MiB L2 + PDL) ----
  {
    const int E = 4, N = 128, K = 256, tok_per_e = 64, tot_tok = E * tok_per_e;
    std::vector<uint8_t> h_x(static_cast<size_t>(tot_tok) * K);
    std::vector<uint8_t> h_wg(static_cast<size_t>(E) * N * K);
    std::vector<uint8_t> h_wu(static_cast<size_t>(E) * N * K);
    std::vector<float> h_sg(E), h_su(E);
    for (auto& v : h_x) v = host_f32_to_e4m3(nd(rng) * 2.0f);
    for (auto& v : h_wg) v = host_f32_to_e4m3(nd(rng) * 1.5f);
    for (auto& v : h_wu) v = host_f32_to_e4m3(nd(rng) * 1.5f);
    for (int e = 0; e < E; ++e) {
      h_sg[e] = 0.4f + 0.1f * e;
      h_su[e] = 0.5f + 0.05f * e;
    }

    std::vector<HopperMoeGroupTileDesc> h_tiles;
    for (int e = 0; e < E; ++e) {
      for (int nt = 0; nt < N; nt += 64) {
        h_tiles.push_back({e, e * tok_per_e, tok_per_e, nt});
      }
    }
    std::vector<double> ref_y(static_cast<size_t>(tot_tok) * N, 0.0);
    for (int e = 0; e < E; ++e) {
      for (int t = 0; t < tok_per_e; ++t) {
        const int row = e * tok_per_e + t;
        for (int n = 0; n < N; ++n) {
          double dg = 0.0, du = 0.0;
          for (int k = 0; k < K; ++k) {
            const double xv = host_e4m3_to_f32(h_x[static_cast<size_t>(row) * K + k]);
            dg += xv * host_e4m3_to_f32(h_wg[(static_cast<size_t>(e) * N + n) * K + k]);
            du += xv * host_e4m3_to_f32(h_wu[(static_cast<size_t>(e) * N + n) * K + k]);
          }
          const double gv = dg * h_sg[e];
          const double uv = du * h_su[e];
          ref_y[static_cast<size_t>(row) * N + n] = (gv / (1.0 + std::exp(-gv))) * uv;
        }
      }
    }

    uint8_t *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr;
    float *d_sg = nullptr, *d_su = nullptr, *d_y = nullptr;
    HopperMoeGroupTileDesc* d_tiles = nullptr;
    (void)cudaMalloc(&d_x, h_x.size());
    (void)cudaMalloc(&d_wg, h_wg.size());
    (void)cudaMalloc(&d_wu, h_wu.size());
    (void)cudaMalloc(&d_sg, h_sg.size() * sizeof(float));
    (void)cudaMalloc(&d_su, h_su.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_y.size() * sizeof(float));
    (void)cudaMalloc(&d_tiles, h_tiles.size() * sizeof(HopperMoeGroupTileDesc));
    (void)cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_su, h_su.data(), h_su.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(HopperMoeGroupTileDesc), cudaMemcpyHostToDevice);

    double rel_moe = 1.0;
    if (hopper_launch_moe_grouped_fp8(
            d_x, tot_tok, d_wg, d_wu, E, d_tiles, static_cast<int>(h_tiles.size()),
            d_sg, d_su, d_y, N, K, N, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got_y(ref_y.size(), 0.0f);
      (void)cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_moe = eval_rel_l2(ref_y, got_y);
    }
    (void)cudaFree(d_x); (void)cudaFree(d_wg); (void)cudaFree(d_wu);
    (void)cudaFree(d_sg); (void)cudaFree(d_su); (void)cudaFree(d_y); (void)cudaFree(d_tiles);
    // Hopper QGMMA 14-bit FP22 quantum propagated through SwiGLU (silu(g) * u).
    const bool ok_moe = (rel_moe < 6e-4);
    if (!ok_moe) ++failures;
    std::printf(" [%s] Hopper sm_90a MoE Grouped FP8 WGMMA+SwiGLU (E=%d N=%d K=%d): relL2=%.2e\n",
                ok_moe ? "PASS" : "FAIL", E, N, K, rel_moe);
  }

  // ---- 7. NVFP4 -> W4A8-FP8 Prefill (Canonical 36B & NVFP4-SP 288B) + Decode HBM3-PDL (M=1, M=4) ----
  {
    const int M_pf = 64, M_dec = 4, N = 128, K = 256;
    const int nb64 = K / 64;
    const size_t rb = static_cast<size_t>(nb64) * kHopperNvfp4BlockBytes;
    const float weight_scale_2 = 0.375f;

    std::vector<float> h_x(static_cast<size_t>(M_pf) * K);
    for (float& v : h_x) v = nd(rng);
    std::vector<float> h_w_src(static_cast<size_t>(N) * K);
    for (float& v : h_w_src) v = nd(rng) * 1.5f;

    std::vector<uint8_t> h_w_can(static_cast<size_t>(N) * rb, 0u);
    std::vector<float> h_w_deq(static_cast<size_t>(N) * K, 0.0f);
    for (int n = 0; n < N; ++n) {
      for (int b = 0; b < nb64; ++b) {
        vx::quant::nvfp4::encode_block_nvfp4(
            h_w_src.data() + static_cast<size_t>(n) * K + b * 64,
            weight_scale_2,
            h_w_can.data() + static_cast<size_t>(n) * rb + static_cast<size_t>(b) * kHopperNvfp4BlockBytes);
        vx::quant::nvfp4::decode_block_nvfp4(
            h_w_can.data() + static_cast<size_t>(n) * rb + static_cast<size_t>(b) * kHopperNvfp4BlockBytes,
            weight_scale_2,
            h_w_deq.data() + static_cast<size_t>(n) * K + b * 64);
      }
    }
    // Pack identical NVFP4-SP [8x64] super-tile layout.
    std::vector<uint8_t> h_w_sp(h_w_can.size(), 0u);
    for (int mt = 0; mt < N / 8; ++mt) {
      for (int b = 0; b < nb64; ++b) {
        uint8_t* td = h_w_sp.data() + (static_cast<size_t>(mt) * nb64 + b) * kHopperNvfp4TileBytes;
        for (int rj = 0; rj < 8; ++rj) {
          const uint8_t* src_blk = h_w_can.data() + static_cast<size_t>(mt * 8 + rj) * rb +
                                   static_cast<size_t>(b) * kHopperNvfp4BlockBytes;
          std::memcpy(td + rj * 4, src_blk, 4);
          std::memcpy(td + 32 + rj * 32, src_blk + 4, 32);
        }
      }
    }

    std::vector<double> ref_pf(static_cast<size_t>(M_pf) * N, 0.0);
    for (int m = 0; m < M_pf; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(h_x[static_cast<size_t>(m) * K + k]) *
                 static_cast<double>(h_w_deq[static_cast<size_t>(n) * K + k]);
        }
        ref_pf[static_cast<size_t>(m) * N + n] = acc;
      }
    }
    std::vector<double> ref_m1(ref_pf.begin(), ref_pf.begin() + N);
    std::vector<double> ref_m4(ref_pf.begin(), ref_pf.begin() + static_cast<size_t>(M_dec) * N);

    uint8_t *d_w_can = nullptr, *d_w_sp = nullptr, *d_scratch = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    const size_t scratch_b = 1ull << 20;
    (void)cudaMalloc(&d_w_can, h_w_can.size());
    (void)cudaMalloc(&d_w_sp, h_w_sp.size());
    (void)cudaMalloc(&d_scratch, scratch_b);
    (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_pf.size() * sizeof(float));
    (void)cudaMemcpy(d_w_can, h_w_can.data(), h_w_can.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w_sp, h_w_sp.data(), h_w_sp.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    const HopperOutSeg4 seg = HopperOutSeg4::single(d_y, N, N, weight_scale_2);
    double rel_pf_can = 1.0, rel_pf_sp = 1.0, rel_m1 = 1.0, rel_m4 = 1.0;
    if (hopper_launch_nvfp4_w4a8_linear(d_w_can, rb, N, K, d_x, K, nullptr, M_pf, seg, false, false, d_scratch, scratch_b, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(ref_pf.size(), 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_pf_can = eval_rel_l2(ref_pf, got);
    }
    if (hopper_launch_nvfp4_w4a8_linear(d_w_sp, rb, N, K, d_x, K, nullptr, M_pf, seg, false, true, d_scratch, scratch_b, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(ref_pf.size(), 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_pf_sp = eval_rel_l2(ref_pf, got);
    }
    if (hopper_launch_nvfp4_w4a8_linear(d_w_sp, rb, N, K, d_x, K, nullptr, 1, seg, false, true, d_scratch, scratch_b, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(N, 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_m1 = eval_rel_l2(ref_m1, got);
    }
    if (hopper_launch_nvfp4_w4a8_linear(d_w_can, rb, N, K, d_x, K, nullptr, M_dec, seg, false, false, d_scratch, scratch_b, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(static_cast<size_t>(M_dec) * N, 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_m4 = eval_rel_l2(ref_m4, got);
    }
    (void)cudaFree(d_w_can); (void)cudaFree(d_w_sp); (void)cudaFree(d_scratch);
    (void)cudaFree(d_x); (void)cudaFree(d_y);

    // W4A8-FP8 quantizes activations + sub-block-rescaled weights to E4M3 (~1-3% relL2); decode is exact FP32 (~1e-6).
    const bool ok_nv = (rel_pf_can < 4e-2) && (rel_pf_sp < 4e-2) && (rel_m1 < 1e-4) && (rel_m4 < 1e-4);
    if (!ok_nv) ++failures;
    std::printf(" [%s] Hopper sm_90a NVFP4 W4A8-FP8 WGMMA (can=%.2e sp=%.2e) | HBM3-PDL Decode (M1=%.2e M4=%.2e)\n",
                ok_nv ? "PASS" : "FAIL", rel_pf_can, rel_pf_sp, rel_m1, rel_m4);
  }

  // ---- 8. MXFP4 -> W4A8-FP8 Prefill (Exact 2-op Shift E2M1->E4M3 WGMMA) + Decode HBM3-PDL (M=1, M=4) ----
  {
    const int M_pf = 64, M_dec = 4, N = 128, K = 256;
    const int nb32 = K / 32;
    const size_t rb = static_cast<size_t>(nb32) * kHopperMxfp4BlockBytes;

    std::vector<float> h_x(static_cast<size_t>(M_pf) * K);
    for (float& v : h_x) v = nd(rng);
    std::vector<float> h_w_src(static_cast<size_t>(N) * K);
    for (float& v : h_w_src) v = nd(rng) * 1.5f;

    std::vector<uint8_t> h_w_mx(static_cast<size_t>(N) * rb, 0u);
    std::vector<float> h_w_deq(static_cast<size_t>(N) * K, 0.0f);
    for (int n = 0; n < N; ++n) {
      vx::quant::nvfp::quantize_row_mxfp4(
          h_w_src.data() + static_cast<size_t>(n) * K, K, h_w_mx.data() + static_cast<size_t>(n) * rb);
      for (int b = 0; b < nb32; ++b) {
        vx::quant::nvfp4::decode_block_mxfp4(
            h_w_mx.data() + static_cast<size_t>(n) * rb + static_cast<size_t>(b) * kHopperMxfp4BlockBytes,
            h_w_deq.data() + static_cast<size_t>(n) * K + b * 32);
      }
    }

    std::vector<double> ref_pf(static_cast<size_t>(M_pf) * N, 0.0);
    for (int m = 0; m < M_pf; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(h_x[static_cast<size_t>(m) * K + k]) *
                 static_cast<double>(h_w_deq[static_cast<size_t>(n) * K + k]);
        }
        ref_pf[static_cast<size_t>(m) * N + n] = acc;
      }
    }
    std::vector<double> ref_m1(ref_pf.begin(), ref_pf.begin() + N);
    std::vector<double> ref_m4(ref_pf.begin(), ref_pf.begin() + static_cast<size_t>(M_dec) * N);

    uint8_t *d_w = nullptr, *d_scratch = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    const size_t scratch_b = 1ull << 20;
    (void)cudaMalloc(&d_w, h_w_mx.size());
    (void)cudaMalloc(&d_scratch, scratch_b);
    (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_pf.size() * sizeof(float));
    (void)cudaMemcpy(d_w, h_w_mx.data(), h_w_mx.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    const HopperOutSeg4 seg = HopperOutSeg4::single(d_y, N, N, 1.0f);
    double rel_pf = 1.0, rel_m1 = 1.0, rel_m4 = 1.0;
    if (hopper_launch_mxfp4_w4a8_linear(d_w, rb, N, K, d_x, K, nullptr, M_pf, seg, false, d_scratch, scratch_b, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(ref_pf.size(), 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_pf = eval_rel_l2(ref_pf, got);
    }
    if (hopper_launch_mxfp4_w4a8_linear(d_w, rb, N, K, d_x, K, nullptr, 1, seg, false, d_scratch, scratch_b, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(N, 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_m1 = eval_rel_l2(ref_m1, got);
    }
    if (hopper_launch_mxfp4_w4a8_linear(d_w, rb, N, K, d_x, K, nullptr, M_dec, seg, false, d_scratch, scratch_b, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(static_cast<size_t>(M_dec) * N, 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_m4 = eval_rel_l2(ref_m4, got);
    }
    (void)cudaFree(d_w); (void)cudaFree(d_scratch); (void)cudaFree(d_x); (void)cudaFree(d_y);

    const bool ok_mx = (rel_pf < 3e-2) && (rel_m1 < 1e-4) && (rel_m4 < 1e-4);
    if (!ok_mx) ++failures;
    std::printf(" [%s] Hopper sm_90a MXFP4 W4A8-FP8 WGMMA (pf=%.2e) | HBM3-PDL Decode (M1=%.2e M4=%.2e)\n",
                ok_mx ? "PASS" : "FAIL", rel_pf, rel_m1, rel_m4);
  }

  // ---- 9. MoE Grouped W4A8-FP8 (MXFP4 + Fused SwiGLU) & MoE Decode HBM3-PDL ----
  {
    const int E = 2, N = 64, K = 256, tok_per_e = 64, tot_tok = E * tok_per_e;
    const int nb128 = K / 128, nb32 = K / 32;
    const size_t rb = static_cast<size_t>(nb32) * kHopperMxfp4BlockBytes;

    std::vector<uint8_t> h_x_e4(static_cast<size_t>(tot_tok) * K);
    std::vector<float> h_sfa(static_cast<size_t>(tot_tok) * nb128, 1.0f);
    std::vector<float> h_x_f32(static_cast<size_t>(tot_tok) * K);
    for (int t = 0; t < tot_tok; ++t) {
      for (int b = 0; b < nb128; ++b) {
        h_sfa[static_cast<size_t>(t) * nb128 + b] = 0.05f + 0.05f * std::fabs(nd(rng));
        for (int k = 0; k < 128; ++k) {
          const uint8_t q = host_f32_to_e4m3(nd(rng) * 3.0f);
          h_x_e4[static_cast<size_t>(t) * K + b * 128 + k] = q;
          h_x_f32[static_cast<size_t>(t) * K + b * 128 + k] =
              host_e4m3_to_f32(q) * h_sfa[static_cast<size_t>(t) * nb128 + b];
        }
      }
    }

    std::vector<uint8_t> h_wg(static_cast<size_t>(E) * N * rb, 0u);
    std::vector<uint8_t> h_wu(static_cast<size_t>(E) * N * rb, 0u);
    std::vector<float> h_wg_deq(static_cast<size_t>(E) * N * K, 0.0f);
    std::vector<float> h_wu_deq(static_cast<size_t>(E) * N * K, 0.0f);
    std::vector<float> tmp_row(K);
    for (int r = 0; r < E * N; ++r) {
      for (float& v : tmp_row) v = nd(rng) * 1.2f;
      vx::quant::nvfp::quantize_row_mxfp4(tmp_row.data(), K, h_wg.data() + static_cast<size_t>(r) * rb);
      for (int b = 0; b < nb32; ++b) {
        vx::quant::nvfp4::decode_block_mxfp4(
            h_wg.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * kHopperMxfp4BlockBytes,
            h_wg_deq.data() + static_cast<size_t>(r) * K + b * 32);
      }
      for (float& v : tmp_row) v = nd(rng) * 1.2f;
      vx::quant::nvfp::quantize_row_mxfp4(tmp_row.data(), K, h_wu.data() + static_cast<size_t>(r) * rb);
      for (int b = 0; b < nb32; ++b) {
        vx::quant::nvfp4::decode_block_mxfp4(
            h_wu.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * kHopperMxfp4BlockBytes,
            h_wu_deq.data() + static_cast<size_t>(r) * K + b * 32);
      }
    }

    std::vector<float> h_sg = {0.75f, 0.5f};
    std::vector<float> h_su = {0.5f, 0.8f};
    std::vector<HopperMoeGroupTileDesc> h_tiles = {{0, 0, tok_per_e, 0}, {1, tok_per_e, tok_per_e, 0}};
    std::vector<double> ref_glu(static_cast<size_t>(tot_tok) * N, 0.0);
    std::vector<double> ref_dec_e1(N, 0.0);
    for (int e = 0; e < E; ++e) {
      for (int t = 0; t < tok_per_e; ++t) {
        const int row = e * tok_per_e + t;
        for (int n = 0; n < N; ++n) {
          double dg = 0.0, du = 0.0;
          for (int k = 0; k < K; ++k) {
            const double xv = h_x_f32[static_cast<size_t>(row) * K + k];
            dg += xv * h_wg_deq[(static_cast<size_t>(e) * N + n) * K + k];
            du += xv * h_wu_deq[(static_cast<size_t>(e) * N + n) * K + k];
          }
          const double gv = dg * h_sg[e];
          const double uv = du * h_su[e];
          ref_glu[static_cast<size_t>(row) * N + n] = (gv / (1.0 + std::exp(-gv))) * uv;
          if (e == 1 && t == 0) ref_dec_e1[n] = gv;
        }
      }
    }

    uint8_t *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr;
    float *d_sfa = nullptr, *d_xf = nullptr, *d_sg = nullptr, *d_su = nullptr, *d_y = nullptr, *d_yd = nullptr;
    HopperMoeGroupTileDesc* d_tiles = nullptr;
    int32_t* d_eids = nullptr;
    const int32_t h_eid = 1;
    (void)cudaMalloc(&d_x, h_x_e4.size());
    (void)cudaMalloc(&d_sfa, h_sfa.size() * sizeof(float));
    (void)cudaMalloc(&d_xf, h_x_f32.size() * sizeof(float));
    (void)cudaMalloc(&d_wg, h_wg.size());
    (void)cudaMalloc(&d_wu, h_wu.size());
    (void)cudaMalloc(&d_sg, h_sg.size() * sizeof(float));
    (void)cudaMalloc(&d_su, h_su.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_glu.size() * sizeof(float));
    (void)cudaMalloc(&d_yd, static_cast<size_t>(N) * sizeof(float));
    (void)cudaMalloc(&d_tiles, h_tiles.size() * sizeof(HopperMoeGroupTileDesc));
    (void)cudaMalloc(&d_eids, sizeof(int32_t));
    (void)cudaMemcpy(d_x, h_x_e4.data(), h_x_e4.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xf, h_x_f32.data(), h_x_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_su, h_su.data(), h_su.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(HopperMoeGroupTileDesc), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_eids, &h_eid, sizeof(int32_t), cudaMemcpyHostToDevice);

    double rel_mg = 1.0, rel_md = 1.0;
    if (hopper_launch_moe_grouped_w4a8(
            true, d_x, d_sfa, tot_tok, d_wg, d_wu, rb, E, d_tiles, static_cast<int>(h_tiles.size()),
            d_sg, d_su, d_y, N, K, N, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(ref_glu.size(), 0.0f);
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_mg = eval_rel_l2(ref_glu, got);
    }
    if (hopper_launch_moe_decode_w4a8(
            true, d_wg, rb, d_xf + static_cast<size_t>(tok_per_e) * K, K, d_eids, d_sg,
            1, 1, E, N, K, d_yd, N, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got(N, 0.0f);
      (void)cudaMemcpy(got.data(), d_yd, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_md = eval_rel_l2(ref_dec_e1, got);
    }
    (void)cudaFree(d_x); (void)cudaFree(d_sfa); (void)cudaFree(d_xf);
    (void)cudaFree(d_wg); (void)cudaFree(d_wu); (void)cudaFree(d_sg); (void)cudaFree(d_su);
    (void)cudaFree(d_y); (void)cudaFree(d_yd); (void)cudaFree(d_tiles); (void)cudaFree(d_eids);

    const bool ok_mw4 = (rel_mg < 2e-3) && (rel_md < 1e-4);
    if (!ok_mw4) ++failures;
    std::printf(" [%s] Hopper sm_90a MoE W4A8-FP8 Grouped+SwiGLU (relL2=%.2e) | Routed Decode (relL2=%.2e)\n",
                ok_mw4 ? "PASS" : "FAIL", rel_mg, rel_md);
  }

  // ---- 10. FP8 E4M3 KV FlashAttention-3 (D=128, Paged+Block-Scaled) & MLA (D_qk=192, D_v=128) ----
  auto run_fp8kv_case = [&](const char* label, int d_qk, int d_v, bool use_paged) {
    const int n_hq = 2, n_hkv = 1, sq = 64, skv = 128, page_sz = 64;
    const int n_kv_blks = skv / 64;
    const float sc = 1.0f / std::sqrt(static_cast<float>(d_qk));

    std::vector<uint8_t> h_q(static_cast<size_t>(n_hq) * sq * d_qk);
    std::vector<uint8_t> h_k(static_cast<size_t>(n_hkv) * skv * d_qk);
    std::vector<uint8_t> h_v(static_cast<size_t>(n_hkv) * skv * d_v);
    for (auto& v : h_q) v = host_f32_to_e4m3(nd(rng) * 1.5f);
    for (auto& v : h_k) v = host_f32_to_e4m3(nd(rng) * 1.5f);
    for (auto& v : h_v) v = host_f32_to_e4m3(nd(rng) * 1.5f);

    std::vector<float> h_qsc = {0.8f, 1.1f};
    std::vector<float> h_ksc = {0.6f, 0.9f};
    std::vector<float> h_vsc = {0.75f, 1.25f};

    // Reorder physical pages (page 0 -> phys 1, page 1 -> phys 0) when testing paged KV TMA!
    std::vector<int32_t> h_pt = {1, 0};
    std::vector<uint8_t> h_k_dev = h_k;
    std::vector<uint8_t> h_v_dev = h_v;
    if (use_paged) {
      std::fill(h_k_dev.begin(), h_k_dev.end(), uint8_t{0});
      std::fill(h_v_dev.begin(), h_v_dev.end(), uint8_t{0});
      for (int lp = 0; lp < 2; ++lp) {
        const int pp = h_pt[lp];
        std::memcpy(h_k_dev.data() + static_cast<size_t>(pp) * page_sz * d_qk,
                    h_k.data() + static_cast<size_t>(lp) * page_sz * d_qk,
                    static_cast<size_t>(page_sz) * d_qk);
        std::memcpy(h_v_dev.data() + static_cast<size_t>(pp) * page_sz * d_v,
                    h_v.data() + static_cast<size_t>(lp) * page_sz * d_v,
                    static_cast<size_t>(page_sz) * d_v);
      }
    }

    std::vector<double> ref_o(static_cast<size_t>(n_hq) * sq * d_v, 0.0);
    for (int h = 0; h < n_hq; ++h) {
      for (int q = 0; q < sq; ++q) {
        std::vector<double> logits(skv, -1e30);
        double m = -1e30;
        for (int kv = 0; kv <= q && kv < skv; ++kv) {
          const int blk = kv / 64;
          double dot = 0.0;
          for (int d = 0; d < d_qk; ++d) {
            dot += static_cast<double>(host_e4m3_to_f32(h_q[(static_cast<size_t>(h) * sq + q) * d_qk + d])) *
                   static_cast<double>(host_e4m3_to_f32(h_k[static_cast<size_t>(kv) * d_qk + d]));
          }
          logits[kv] = dot * static_cast<double>(sc) * static_cast<double>(h_qsc[h]) * static_cast<double>(h_ksc[blk]);
          m = std::max(m, logits[kv]);
        }
        double l = 0.0;
        std::vector<double> probs(skv, 0.0);
        for (int kv = 0; kv <= q && kv < skv; ++kv) {
          probs[kv] = std::exp(logits[kv] - m);
          l += probs[kv];
        }
        for (int d = 0; d < d_v; ++d) {
          double acc = 0.0;
          for (int kv = 0; kv <= q && kv < skv; ++kv) {
            const int blk = kv / 64;
            acc += probs[kv] * static_cast<double>(h_vsc[blk]) *
                   static_cast<double>(host_e4m3_to_f32(h_v[static_cast<size_t>(kv) * d_v + d]));
          }
          ref_o[(static_cast<size_t>(h) * sq + q) * d_v + d] = (l > 0.0) ? (acc / l) : 0.0;
        }
      }
    }

    uint8_t *dev_q = nullptr, *dev_k = nullptr, *dev_v = nullptr;
    float *dev_qsc = nullptr, *dev_ksc = nullptr, *dev_vsc = nullptr, *dev_o = nullptr;
    int32_t* dev_pt = nullptr;
    (void)cudaMalloc(&dev_q, h_q.size());
    (void)cudaMalloc(&dev_k, h_k_dev.size());
    (void)cudaMalloc(&dev_v, h_v_dev.size());
    (void)cudaMalloc(&dev_qsc, h_qsc.size() * sizeof(float));
    (void)cudaMalloc(&dev_ksc, h_ksc.size() * sizeof(float));
    (void)cudaMalloc(&dev_vsc, h_vsc.size() * sizeof(float));
    (void)cudaMalloc(&dev_o, ref_o.size() * sizeof(float));
    (void)cudaMemcpy(dev_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_k, h_k_dev.data(), h_k_dev.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_v, h_v_dev.data(), h_v_dev.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_qsc, h_qsc.data(), h_qsc.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_ksc, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_vsc, h_vsc.data(), h_vsc.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (use_paged) {
      (void)cudaMalloc(&dev_pt, h_pt.size() * sizeof(int32_t));
      (void)cudaMemcpy(dev_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    double rel = 1.0;
    if (hopper_launch_fa3_mla_fp8kv_wgmma(
            dev_q, dev_k, dev_v, dev_pt, use_paged ? page_sz : 0, n_hkv * skv,
            dev_qsc, dev_ksc, dev_vsc, n_kv_blks, 64, dev_o,
            sq, skv, n_hq, n_hkv, d_qk, d_v, 0, sc, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> h_got(ref_o.size(), 0.0f);
      (void)cudaMemcpy(h_got.data(), dev_o, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel = eval_rel_l2(ref_o, h_got);
    }
    (void)cudaFree(dev_q); (void)cudaFree(dev_k); (void)cudaFree(dev_v);
    (void)cudaFree(dev_qsc); (void)cudaFree(dev_ksc); (void)cudaFree(dev_vsc); (void)cudaFree(dev_o);
    if (dev_pt) (void)cudaFree(dev_pt);

    // P is quantized to E4M3 (3-bit mantissa) -> relL2 ~1e-2 vs FP64 exact softmax.
    const bool ok = (rel < 3.5e-2);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a FP8-E4M3-KV %s (D_qk=%d D_v=%d paged=%d, QGMMA): relL2=%.2e\n",
                ok ? "PASS" : "FAIL", label, d_qk, d_v, use_paged ? 1 : 0, rel);
  };
  run_fp8kv_case("FlashAttention-3", 128, 128, true);
  run_fp8kv_case("MLA Attention", 192, 128, false);

  // ---- 7. Mistral-5 Grouped MXFP4 MoE QGMMA (Up + Atomic Down with Fused Clamped ReLU^2) ----
  {
    const int ng = 3, K = 256, FF = 256, R = 96;
    const float clamp_c = 2.5f;
    std::vector<int> h_starts = {0, 35, 70, 96};
    std::vector<int> h_cell_row(R);
    std::vector<float> h_cell_w(R);
    for (int i = 0; i < R; ++i) {
      h_cell_row[i] = (i * 7) % R;
      h_cell_w[i] = 0.25f + 0.05f * static_cast<float>(i % 7);
    }
    std::vector<float> h_x(static_cast<size_t>(R) * K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.3f;

    auto pack_mxfp4_mat = [](int rows, int cols, uint32_t seed, std::vector<float>& ref_f32) {
      const int nb32 = cols >> 5;
      const size_t rb = static_cast<size_t>(nb32) * kHopperMxfp4BlockBytes;
      std::vector<uint8_t> raw(static_cast<size_t>(rows) * rb, 0u);
      ref_f32.assign(static_cast<size_t>(rows) * cols, 0.0f);
      std::mt19937 lrng(seed);
      std::normal_distribution<float> lnd(0.0f, 1.0f);
      std::vector<float> tmp(cols);
      for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < cols; ++k) tmp[k] = lnd(lrng) * 1.2f;
        vx::quant::nvfp::quantize_row_mxfp4(tmp.data(), cols, raw.data() + static_cast<size_t>(r) * rb);
        for (int b = 0; b < nb32; ++b) {
          vx::quant::nvfp::dequant_block_mxfp4(
              raw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * kHopperMxfp4BlockBytes,
              ref_f32.data() + static_cast<size_t>(r) * cols + b * 32);
        }
      }
      return raw;
    };

    std::vector<uint8_t*> dev_wup(ng, nullptr), dev_wdn(ng, nullptr);
    std::vector<uint64_t> h_pup(ng, 0ull), h_pdn(ng, 0ull);
    std::vector<std::vector<float>> ref_wup(ng), ref_wdn(ng);
    for (int g = 0; g < ng; ++g) {
      auto raw_u = pack_mxfp4_mat(FF, K, 1001u + g * 17u, ref_wup[g]);
      auto raw_d = pack_mxfp4_mat(K, FF, 2003u + g * 29u, ref_wdn[g]);
      (void)cudaMalloc(&dev_wup[g], raw_u.size());
      (void)cudaMalloc(&dev_wdn[g], raw_d.size());
      (void)cudaMemcpy(dev_wup[g], raw_u.data(), raw_u.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dev_wdn[g], raw_d.data(), raw_d.size(), cudaMemcpyHostToDevice);
      h_pup[g] = reinterpret_cast<uint64_t>(dev_wup[g]);
      h_pdn[g] = reinterpret_cast<uint64_t>(dev_wdn[g]);
    }

    auto cpu_clamped_relu2 = [](double x, double c) -> double {
      if (x <= 0.0) return 0.0;
      if (c > 0.0) {
        const double y = c * std::tanh(x / c);
        return y * y;
      }
      return x * x;
    };

    std::vector<double> ref_h(static_cast<size_t>(R) * FF, 0.0);
    std::vector<double> ref_z(static_cast<size_t>(R) * K, 0.0);
    std::vector<double> ref_z_unclamped(static_cast<size_t>(R) * K, 0.0);
    for (int g = 0; g < ng; ++g) {
      for (int c = h_starts[g]; c < h_starts[g + 1]; ++c) {
        const int sr = h_cell_row[c];
        for (int m = 0; m < FF; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += static_cast<double>(h_x[sr * K + k]) * ref_wup[g][m * K + k];
          ref_h[c * FF + m] = acc;
        }
        for (int m = 0; m < K; ++m) {
          double acc_cl = 0.0;
          double acc_uc = 0.0;
          for (int k = 0; k < FF; ++k) {
            const double hv = ref_h[c * FF + k];
            const double wv = ref_wdn[g][m * FF + k];
            acc_cl += cpu_clamped_relu2(hv, static_cast<double>(clamp_c)) * wv;
            acc_uc += cpu_clamped_relu2(hv, 0.0) * wv;
          }
          ref_z[sr * K + m] += acc_cl * static_cast<double>(h_cell_w[c]);
          ref_z_unclamped[sr * K + m] += acc_uc * static_cast<double>(h_cell_w[c]);
        }
      }
    }

    uint64_t *d_pup = nullptr, *d_pdn = nullptr;
    int *d_st = nullptr, *d_cr = nullptr;
    float *d_cw = nullptr, *d_x = nullptr, *d_h = nullptr, *d_z = nullptr;
    (void)cudaMalloc(&d_pup, ng * sizeof(uint64_t));
    (void)cudaMalloc(&d_pdn, ng * sizeof(uint64_t));
    (void)cudaMalloc(&d_st, h_starts.size() * sizeof(int));
    (void)cudaMalloc(&d_cr, h_cell_row.size() * sizeof(int));
    (void)cudaMalloc(&d_cw, h_cell_w.size() * sizeof(float));
    (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
    (void)cudaMalloc(&d_h, static_cast<size_t>(R) * FF * sizeof(float));
    (void)cudaMalloc(&d_z, static_cast<size_t>(R) * K * sizeof(float));
    (void)cudaMemcpy(d_pup, h_pup.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_pdn, h_pdn.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_st, h_starts.data(), h_starts.size() * sizeof(int), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_cr, h_cell_row.data(), h_cell_row.size() * sizeof(int), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_cw, h_cell_w.data(), h_cell_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemset(d_z, 0, static_cast<size_t>(R) * K * sizeof(float));

    void *d_zq = nullptr, *d_hq = nullptr;
    (void)cudaMalloc(&d_zq, static_cast<size_t>(R) * (K >> 7) * sizeof(HopperE4m3Act128));
    (void)cudaMalloc(&d_hq, static_cast<size_t>(R) * (FF >> 7) * sizeof(HopperE4m3Act128));
    double rel_u = 1.0, rel_d = 1.0, rel_d_uc = 1.0;
    if (hopper_launch_m5_moe_mxfp4_up(ng, K, FF, d_pup, d_st, d_cr, nullptr, d_x, d_zq, d_h, FF, nullptr, nullptr, R, R) &&
        hopper_launch_m5_moe_mxfp4_down(ng, FF, K, true, d_pdn, d_st, d_cr, d_cw, nullptr, d_h, d_hq, FF, d_z, nullptr, nullptr, R, R, true, clamp_c) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got_h(static_cast<size_t>(R) * FF, 0.0f);
      std::vector<float> got_z(static_cast<size_t>(R) * K, 0.0f);
      (void)cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(got_z.data(), d_z, got_z.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_u = eval_rel_l2(ref_h, got_h);
      rel_d = eval_rel_l2(ref_z, got_z);
      (void)cudaMemset(d_z, 0, static_cast<size_t>(R) * K * sizeof(float));
      if (hopper_launch_m5_moe_mxfp4_down(ng, FF, K, true, d_pdn, d_st, d_cr, d_cw, nullptr, d_h, d_hq, FF, d_z, nullptr, nullptr, R, R, true, 0.0f) &&
          cudaDeviceSynchronize() == cudaSuccess) {
        (void)cudaMemcpy(got_z.data(), d_z, got_z.size() * sizeof(float), cudaMemcpyDeviceToHost);
        rel_d_uc = eval_rel_l2(ref_z_unclamped, got_z);
      }
    }
    for (int g = 0; g < ng; ++g) { (void)cudaFree(dev_wup[g]); (void)cudaFree(dev_wdn[g]); }
    (void)cudaFree(d_pup); (void)cudaFree(d_pdn); (void)cudaFree(d_st); (void)cudaFree(d_cr);
    (void)cudaFree(d_cw); (void)cudaFree(d_x); (void)cudaFree(d_h); (void)cudaFree(d_z);
    (void)cudaFree(d_zq); (void)cudaFree(d_hq);
    const bool ok = (rel_u < 3.5e-2) && (rel_d < 7.5e-2) && (rel_d_uc < 7.5e-2);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a M5 Grouped MXFP4 MoE QGMMA (kBN=128 E4M3 Up+FusedReLU2-Down): relL2_up=%.2e relL2_dn_tanh=%.2e relL2_dn_unclamped=%.2e\n",
                ok ? "PASS" : "FAIL", rel_u, rel_d, rel_d_uc);
  }

  // Test 13: Flash-422B Pruned Ragged MXFP4 MoE (D_lat=1536, exp_ff={7168,4096,1792,64,0}, Low-M R=32 + 2WG/1WG WGMMA R=128)
  {
    constexpr int ng = 5;
    constexpr int D_lat = 1536;
    constexpr int max_ff = 7168;
    const int h_exp_ff[ng] = {7168, 4096, 1792, 64, 0};
    const float clamp_c = 16.0f;

    auto pack_mxfp4_mat = [](int rows, int cols, uint32_t seed, std::vector<float>& ref_f32) {
      const int nb32 = cols >> 5;
      const size_t rb = static_cast<size_t>(nb32) * kHopperMxfp4BlockBytes;
      std::vector<uint8_t> raw(static_cast<size_t>(rows) * rb, 0u);
      ref_f32.assign(static_cast<size_t>(rows) * cols, 0.0f);
      std::mt19937 lrng(seed);
      std::normal_distribution<float> lnd(0.0f, 0.25f);
      std::vector<float> tmp(cols);
      for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < cols; ++k) tmp[k] = lnd(lrng);
        vx::quant::nvfp::quantize_row_mxfp4(tmp.data(), cols, raw.data() + static_cast<size_t>(r) * rb);
        for (int b = 0; b < nb32; ++b) {
          vx::quant::nvfp::dequant_block_mxfp4(
              raw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * kHopperMxfp4BlockBytes,
              ref_f32.data() + static_cast<size_t>(r) * cols + b * 32);
        }
      }
      return raw;
    };

    auto cpu_clamped_relu2 = [](double x, double c) -> double {
      if (x <= 0.0) return 0.0;
      if (c > 0.0) {
        const double y = c * std::tanh(x / c);
        return y * y;
      }
      return x * x;
    };

    std::vector<uint8_t*> dev_wup(ng, nullptr), dev_wdn(ng, nullptr);
    std::vector<uint64_t> h_pup(ng, 0ull), h_pdn(ng, 0ull);
    std::vector<std::vector<float>> ref_wup(ng), ref_wdn(ng);
    for (int g = 0; g < ng; ++g) {
      if (h_exp_ff[g] <= 0) continue;
      auto raw_u = pack_mxfp4_mat(h_exp_ff[g], D_lat, 4221u + g * 31u, ref_wup[g]);
      auto raw_d = pack_mxfp4_mat(D_lat, h_exp_ff[g], 5223u + g * 43u, ref_wdn[g]);
      (void)cudaMalloc(&dev_wup[g], raw_u.size());
      (void)cudaMalloc(&dev_wdn[g], raw_d.size());
      (void)cudaMemcpy(dev_wup[g], raw_u.data(), raw_u.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dev_wdn[g], raw_d.data(), raw_d.size(), cudaMemcpyHostToDevice);
      h_pup[g] = reinterpret_cast<uint64_t>(dev_wup[g]);
      h_pdn[g] = reinterpret_cast<uint64_t>(dev_wdn[g]);
    }

    uint64_t *d_pup = nullptr, *d_pdn = nullptr;
    int* d_eff = nullptr;
    (void)cudaMalloc(&d_pup, ng * sizeof(uint64_t));
    (void)cudaMalloc(&d_pdn, ng * sizeof(uint64_t));
    (void)cudaMalloc(&d_eff, ng * sizeof(int));
    (void)cudaMemcpy(d_pup, h_pup.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_pdn, h_pdn.data(), ng * sizeof(uint64_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_eff, h_exp_ff, ng * sizeof(int), cudaMemcpyHostToDevice);

    double worst_up_lowm = 1.0, worst_dn_lowm = 1.0;
    double worst_up_2wg = 1.0, worst_dn_2wg = 1.0, worst_dn_1wg = 1.0;
    bool all_finite = true;

    // Case A: Low-M (`R=32`, `n_cells=15 <= ng * 4`, hits `lowm_{up,down}_sm90` with `nb=48` SMEM)
    // Case B: Prefill WGMMA (`R=128`, `n_cells=128 > ng * 4`, hits `wgmma_2wg_sm90` AND `wgmma_sm90`!)
    for (int mode = 0; mode < 2; ++mode) {
      const int R = (mode == 0) ? 32 : 128;
      const std::vector<int> h_starts = (mode == 0) ? std::vector<int>{0, 3, 6, 9, 12, 15}
                                                    : std::vector<int>{0, 26, 52, 78, 104, 128};
      const int n_cells = h_starts.back();
      std::vector<int> h_cell_row(n_cells);
      std::vector<float> h_cell_w(n_cells);
      for (int i = 0; i < n_cells; ++i) {
        h_cell_row[i] = (i * 5 + 3) % R;
        h_cell_w[i] = 0.2f + 0.07f * static_cast<float>(i % 5);
      }
      std::vector<float> h_x(static_cast<size_t>(R) * D_lat);
      for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.8f;

      // Exact FP64 CPU reference for ragged Up + Down (pruned eff_ff == 0 contributes exactly 0).
      std::vector<double> ref_h(static_cast<size_t>(n_cells) * max_ff, 0.0);
      std::vector<double> ref_z(static_cast<size_t>(R) * D_lat, 0.0);
      for (int g = 0; g < ng; ++g) {
        const int ff = h_exp_ff[g];
        if (ff <= 0) continue;
        for (int c = h_starts[g]; c < h_starts[g + 1]; ++c) {
          const int sr = h_cell_row[c];
          for (int m = 0; m < ff; ++m) {
            double acc = 0.0;
            const float* wp = ref_wup[g].data() + static_cast<size_t>(m) * D_lat;
            const float* xp = h_x.data() + static_cast<size_t>(sr) * D_lat;
            for (int k = 0; k < D_lat; ++k) acc += static_cast<double>(xp[k]) * static_cast<double>(wp[k]);
            ref_h[static_cast<size_t>(c) * max_ff + m] = acc;
          }
          for (int m = 0; m < D_lat; ++m) {
            double acc = 0.0;
            const float* wp = ref_wdn[g].data() + static_cast<size_t>(m) * ff;
            for (int k = 0; k < ff; ++k) {
              acc += cpu_clamped_relu2(ref_h[static_cast<size_t>(c) * max_ff + k], static_cast<double>(clamp_c)) *
                     static_cast<double>(wp[k]);
            }
            ref_z[static_cast<size_t>(sr) * D_lat + m] += acc * static_cast<double>(h_cell_w[c]);
          }
        }
      }

      int *d_st = nullptr, *d_cr = nullptr;
      float *d_cw = nullptr, *d_x = nullptr, *d_h = nullptr, *d_z = nullptr;
      void *d_zq = nullptr, *d_hq = nullptr;
      (void)cudaMalloc(&d_st, h_starts.size() * sizeof(int));
      (void)cudaMalloc(&d_cr, h_cell_row.size() * sizeof(int));
      (void)cudaMalloc(&d_cw, h_cell_w.size() * sizeof(float));
      (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
      (void)cudaMalloc(&d_h, static_cast<size_t>(n_cells) * max_ff * sizeof(float));
      (void)cudaMalloc(&d_z, static_cast<size_t>(R) * D_lat * sizeof(float));
      (void)cudaMalloc(&d_zq, static_cast<size_t>(R) * (D_lat >> 7) * sizeof(HopperE4m3Act128));
      (void)cudaMalloc(&d_hq, static_cast<size_t>(n_cells) * ((max_ff + 127) >> 7) * sizeof(HopperE4m3Act128));
      (void)cudaMemcpy(d_st, h_starts.data(), h_starts.size() * sizeof(int), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cr, h_cell_row.data(), h_cell_row.size() * sizeof(int), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_cw, h_cell_w.data(), h_cell_w.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

      // Poison ENTIRE d_h with NaN so any OOB read past per-expert eff_k (including 64-aligned eff_k=64 & eff_k=0) fails!
      std::vector<float> h_nan(static_cast<size_t>(n_cells) * max_ff, std::nanf(""));
      (void)cudaMemcpy(d_h, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_z, 0, static_cast<size_t>(R) * D_lat * sizeof(float));

      if (hopper_launch_m5_moe_mxfp4_up_2wg(ng, D_lat, max_ff, d_pup, d_st, d_cr, d_eff, d_x, d_zq, d_h, max_ff, nullptr, nullptr, R, n_cells) &&
          hopper_launch_m5_moe_mxfp4_down_2wg(ng, max_ff, D_lat, true, d_pdn, d_st, d_cr, d_cw, d_eff, d_h, d_hq, max_ff, d_z, nullptr, nullptr, R, n_cells, true, clamp_c) &&
          cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<float> got_h(static_cast<size_t>(n_cells) * max_ff, 0.0f);
        std::vector<float> got_z(static_cast<size_t>(R) * D_lat, 0.0f);
        (void)cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(got_z.data(), d_z, got_z.size() * sizeof(float), cudaMemcpyDeviceToHost);

        double eu2 = 0.0, ru2 = 0.0;
        for (int g = 0; g < ng; ++g) {
          const int ff = h_exp_ff[g];
          for (int c = h_starts[g]; c < h_starts[g + 1]; ++c) {
            for (int m = 0; m < ff; ++m) {
              const float v = got_h[static_cast<size_t>(c) * max_ff + m];
              if (!std::isfinite(v)) all_finite = false;
              const double d = static_cast<double>(v) - ref_h[static_cast<size_t>(c) * max_ff + m];
              eu2 += d * d;
              ru2 += ref_h[static_cast<size_t>(c) * max_ff + m] * ref_h[static_cast<size_t>(c) * max_ff + m];
            }
          }
        }
        const double ru = (ru2 > 0.0) ? std::sqrt(eu2 / ru2) : std::sqrt(eu2);
        for (float v : got_z) if (!std::isfinite(v)) all_finite = false;
        const double rd = eval_rel_l2(ref_z, got_z);
        if (mode == 0) { worst_up_lowm = ru; worst_dn_lowm = rd; }
        else { worst_up_2wg = ru; worst_dn_2wg = rd; }

        // On R=128 also verify 1-WG WGMMA Down (`hopper_launch_m5_moe_mxfp4_down`) on the same NaN-tailed d_h!
        if (mode == 1) {
          (void)cudaMemset(d_z, 0, static_cast<size_t>(R) * D_lat * sizeof(float));
          if (hopper_launch_m5_moe_mxfp4_down(ng, max_ff, D_lat, true, d_pdn, d_st, d_cr, d_cw, d_eff, d_h, d_hq, max_ff, d_z, nullptr, nullptr, R, n_cells, true, clamp_c) &&
              cudaDeviceSynchronize() == cudaSuccess) {
            (void)cudaMemcpy(got_z.data(), d_z, got_z.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (float v : got_z) if (!std::isfinite(v)) all_finite = false;
            worst_dn_1wg = eval_rel_l2(ref_z, got_z);
          }
        }
      }

      (void)cudaFree(d_st); (void)cudaFree(d_cr); (void)cudaFree(d_cw); (void)cudaFree(d_x);
      (void)cudaFree(d_h); (void)cudaFree(d_z); (void)cudaFree(d_zq); (void)cudaFree(d_hq);
    }

    for (int g = 0; g < ng; ++g) {
      if (dev_wup[g]) (void)cudaFree(dev_wup[g]);
      if (dev_wdn[g]) (void)cudaFree(dev_wdn[g]);
    }
    (void)cudaFree(d_pup); (void)cudaFree(d_pdn); (void)cudaFree(d_eff);
    const bool ok = all_finite && (worst_up_lowm < 3.5e-2) && (worst_dn_lowm < 7.5e-2) &&
                    (worst_up_2wg < 3.5e-2) && (worst_dn_2wg < 7.5e-2) && (worst_dn_1wg < 7.5e-2);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a Test 13 Flash-422B Ragged MXFP4 MoE (D_lat=1536 ff={7168,4096,1792,64,0}, NaN-tail): lowm_up=%.2e lowm_dn=%.2e 2wg_up=%.2e 2wg_dn=%.2e 1wg_dn=%.2e\n",
                ok ? "PASS" : "FAIL", worst_up_lowm, worst_dn_lowm, worst_up_2wg, worst_dn_2wg, worst_dn_1wg);
  }

  // Test 14: Hopper sm_90a Dense Prefill FA3 D=128 RS WGMMA (KV_INT8 GQA=4 SWA+softcap+paged & KV_F16 causal)
  {
    constexpr int M = 140;
    constexpr int prefix_len = 36;
    constexpr int total_kv = prefix_len + M;
    constexpr int n_head = 8;
    constexpr int n_head_kv = 2;
    constexpr int gqa = n_head / n_head_kv;
    constexpr int D = 128;
    constexpr float scale = 1.0f / 11.3137085f;
    constexpr float softcap = 50.0f;
    constexpr int swin = 96;
    constexpr int n_blocks = (total_kv + 15) / 16;

    std::mt19937 fa3_rng(424242u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> h_q(static_cast<size_t>(M) * n_head * D);
    std::vector<float> h_kf(static_cast<size_t>(total_kv) * n_head_kv * D);
    std::vector<float> h_vf(static_cast<size_t>(total_kv) * n_head_kv * D);
    for (auto& v : h_q) v = dist(fa3_rng);
    for (auto& v : h_kf) v = dist(fa3_rng);
    for (auto& v : h_vf) v = dist(fa3_rng);

    // Paged block table (shuffled!) for INT8 KV SWA + softcap test
    std::vector<int32_t> h_bt(n_blocks);
    for (int b = 0; b < n_blocks; ++b) h_bt[b] = n_blocks - 1 - b;
    const int n_slots = n_blocks * 16;
    std::vector<int8_t> h_ki8(static_cast<size_t>(n_slots) * n_head_kv * D, 0);
    std::vector<int8_t> h_vi8(static_cast<size_t>(n_slots) * n_head_kv * D, 0);
    std::vector<__half> h_ks(static_cast<size_t>(n_slots) * n_head_kv, __float2half(0.0f));
    std::vector<__half> h_vs(static_cast<size_t>(n_slots) * n_head_kv, __float2half(0.0f));
    std::vector<__half> h_kf16(static_cast<size_t>(total_kv) * n_head_kv * D);
    std::vector<__half> h_vf16(static_cast<size_t>(total_kv) * n_head_kv * D);
    std::vector<float> h_kdq(h_kf.size(), 0.0f), h_vdq(h_vf.size(), 0.0f);

    for (int t = 0; t < total_kv; ++t) {
      const int slot = (h_bt[t >> 4] << 4) + (t & 15);
      for (int hkv = 0; hkv < n_head_kv; ++hkv) {
        float kmx = 0.0f, vmx = 0.0f;
        for (int d = 0; d < D; ++d) {
          const size_t idx = (static_cast<size_t>(t) * n_head_kv + hkv) * D + d;
          h_kf16[idx] = __float2half_rn(h_kf[idx]);
          h_vf16[idx] = __float2half_rn(h_vf[idx]);
          kmx = std::max(kmx, std::fabs(h_kf[idx]));
          vmx = std::max(vmx, std::fabs(h_vf[idx]));
        }
        const __half ksh = __float2half_rn(kmx / 127.0f);
        const __half vsh = __float2half_rn(vmx / 127.0f);
        const float ksf = __half2float(ksh);
        const float vsf = __half2float(vsh);
        const size_t sh_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        h_ks[sh_idx] = ksh;
        h_vs[sh_idx] = vsh;
        for (int d = 0; d < D; ++d) {
          const size_t src_i = (static_cast<size_t>(t) * n_head_kv + hkv) * D + d;
          const size_t dst_i = sh_idx * D + d;
          const int kq = (ksf > 0.0f) ? std::clamp(static_cast<int>(std::lrint(h_kf[src_i] / ksf)), -127, 127) : 0;
          const int vq = (vsf > 0.0f) ? std::clamp(static_cast<int>(std::lrint(h_vf[src_i] / vsf)), -127, 127) : 0;
          h_ki8[dst_i] = static_cast<int8_t>(kq);
          h_vi8[dst_i] = static_cast<int8_t>(vq);
          h_kdq[src_i] = static_cast<float>(kq) * ksf;
          h_vdq[src_i] = static_cast<float>(vq) * vsf;
        }
      }
    }

    auto cpu_ref = [&](const std::vector<float>& Ksrc, const std::vector<float>& Vsrc,
                       bool is_sw, float cap) {
      std::vector<double> out(static_cast<size_t>(M) * n_head * D, 0.0);
      for (int m = 0; m < M; ++m) {
        const int qp = prefix_len + m;
        const int tmin = is_sw ? std::max(0, qp - swin + 1) : 0;
        for (int h = 0; h < n_head; ++h) {
          const int hkv = h / gqa;
          std::vector<double> sc(qp - tmin + 1, 0.0);
          double mx = -1e30;
          for (int t = tmin; t <= qp; ++t) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
              dot += static_cast<double>(h_q[(static_cast<size_t>(m) * n_head + h) * D + d]) *
                     static_cast<double>(Ksrc[(static_cast<size_t>(t) * n_head_kv + hkv) * D + d]);
            }
            dot *= static_cast<double>(scale);
            if (cap > 0.0f) dot = static_cast<double>(cap) * std::tanh(dot / static_cast<double>(cap));
            sc[t - tmin] = dot;
            mx = std::max(mx, dot);
          }
          double sum = 0.0;
          for (double& x : sc) { x = std::exp(x - mx); sum += x; }
          for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int t = tmin; t <= qp; ++t) {
              acc += sc[t - tmin] * static_cast<double>(Vsrc[(static_cast<size_t>(t) * n_head_kv + hkv) * D + d]);
            }
            out[(static_cast<size_t>(m) * n_head + h) * D + d] = acc / sum;
          }
        }
      }
      return out;
    };

    const auto ref_i8 = cpu_ref(h_kdq, h_vdq, true, softcap);
    const auto ref_f16 = cpu_ref(h_kf, h_vf, false, 0.0f);

    float *d_q = nullptr, *d_o = nullptr;
    int8_t *d_ki8 = nullptr, *d_vi8 = nullptr;
    __half *d_ks = nullptr, *d_vs = nullptr, *d_kf16 = nullptr, *d_vf16 = nullptr;
    int32_t* d_bt = nullptr;
    (void)cudaMalloc(&d_q, h_q.size() * sizeof(float));
    (void)cudaMalloc(&d_o, h_q.size() * sizeof(float));
    (void)cudaMalloc(&d_ki8, h_ki8.size());
    (void)cudaMalloc(&d_vi8, h_vi8.size());
    (void)cudaMalloc(&d_ks, h_ks.size() * sizeof(__half));
    (void)cudaMalloc(&d_vs, h_vs.size() * sizeof(__half));
    (void)cudaMalloc(&d_kf16, h_kf16.size() * sizeof(__half));
    (void)cudaMalloc(&d_vf16, h_vf16.size() * sizeof(__half));
    (void)cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
    (void)cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ki8, h_ki8.data(), h_ki8.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vi8, h_vi8.data(), h_vi8.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_kf16, h_kf16.data(), h_kf16.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vf16, h_vf16.data(), h_vf16.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    double rel_i8 = 1.0, rel_f16 = 1.0, rel_i8_sp = 1.0, rel_f16_sp = 1.0;
    std::vector<float> got(h_q.size(), 0.0f);
    if (hopper_launch_fa3_d128_prefill_impl(true, d_q, d_ki8, d_vi8, M, prefix_len, n_head, n_head_kv,
                                            scale, softcap, true, swin, n_slots, d_o, d_ks, d_vs, d_bt, 1, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_i8 = eval_rel_l2(ref_i8, got);
    }
    if (hopper_launch_fa3_d128_prefill_impl(true, d_q, d_ki8, d_vi8, M, prefix_len, n_head, n_head_kv,
                                            scale, softcap, true, swin, n_slots, d_o, d_ks, d_vs, d_bt, 4, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_i8_sp = eval_rel_l2(ref_i8, got);
    }
    if (hopper_launch_fa3_d128_prefill_impl(false, d_q, d_kf16, d_vf16, M, prefix_len, n_head, n_head_kv,
                                            scale, 0.0f, false, 0, total_kv, d_o, nullptr, nullptr, nullptr, 1, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_f16 = eval_rel_l2(ref_f16, got);
    }
    if (hopper_launch_fa3_d128_prefill_impl(false, d_q, d_kf16, d_vf16, M, prefix_len, n_head, n_head_kv,
                                            scale, 0.0f, false, 0, total_kv, d_o, nullptr, nullptr, nullptr, 4, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_f16_sp = eval_rel_l2(ref_f16, got);
    }
    (void)cudaFree(d_q); (void)cudaFree(d_o); (void)cudaFree(d_ki8); (void)cudaFree(d_vi8);
    (void)cudaFree(d_ks); (void)cudaFree(d_vs); (void)cudaFree(d_kf16); (void)cudaFree(d_vf16); (void)cudaFree(d_bt);
    const bool ok = (rel_i8 < 5.0e-3) && (rel_f16 < 5.0e-3) && (rel_i8_sp < 5.0e-3) && (rel_f16_sp < 5.0e-3);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a Dense FA3 D=128 Ping-Pong + Split-KV (INT8-SWA+Paged+Cap: sp1=%.2e sp4=%.2e | FP16: sp1=%.2e sp4=%.2e)\n",
                ok ? "PASS" : "FAIL", rel_i8, rel_i8_sp, rel_f16, rel_f16_sp);
  }

  // Test 15: Cycle 6 Persistent 132-CTA & 2x1 Cluster TMA Multicast FITQ 2.0 128x128 WGMMA
  //          (both direct float2 epilogue and fused inv_rot128 + out_signs on disjoint sm_ep!)
  {
    const int R_ex = 512, N_ex = 256, K_ex = 256, n_blks = K_ex / 128;
    const auto code = vx::fitq2::Fitq2Code::FQ2;
    const auto spec = vx::fitq2::fitq2_code_spec_value(code);
    const float unit = vx::fitq2::default_unit_f32(spec);
    const int KT = K_ex / 16, NT = N_ex / 16;

    std::vector<int8_t> h_xi8(static_cast<size_t>(R_ex) * K_ex);
    std::vector<float> h_xsc(static_cast<size_t>(R_ex) * n_blks);
    std::vector<int32_t> h_xsum(static_cast<size_t>(R_ex) * n_blks, 0);
    std::vector<float> h_xwsum(R_ex, 0.0f);
    for (int r = 0; r < R_ex; ++r) {
      double ws = 0.0;
      for (int b = 0; b < n_blks; ++b) {
        h_xsc[static_cast<size_t>(r) * n_blks + b] = 0.01f + 0.02f * std::fabs(nd(rng));
        int32_t s = 0;
        for (int k = 0; k < 128; ++k) {
          const int8_t q = static_cast<int8_t>(static_cast<int>(rng() % 201u) - 100);
          h_xi8[static_cast<size_t>(r) * K_ex + b * 128 + k] = q;
          s += q;
        }
        h_xsum[static_cast<size_t>(r) * n_blks + b] = s;
        ws += static_cast<double>(h_xsc[static_cast<size_t>(r) * n_blks + b]) * static_cast<double>(s);
      }
      h_xwsum[r] = static_cast<float>(ws);
    }
    std::vector<float> h_srow(N_ex);
    for (float& s : h_srow) s = 0.05f + 0.1f * std::fabs(nd(rng));
    std::vector<uint32_t> h_streams(static_cast<size_t>(KT) * NT * spec.W);
    for (uint32_t& w : h_streams) w = rng();
    std::vector<uint32_t> h_signs(N_ex / 32);
    for (uint32_t& s : h_signs) s = rng();

    std::vector<float> h_w(static_cast<size_t>(N_ex) * K_ex, 0.0f);
    uint8_t tile_q[256];
    for (int kt = 0; kt < KT; ++kt) {
      for (int nt = 0; nt < NT; ++nt) {
        vx::fitq2::decode_ring(
            h_streams.data() + (static_cast<size_t>(kt) * NT + nt) * spec.W, 256, spec, tile_q);
        for (int lr = 0; lr < 16; ++lr) {
          for (int lc = 0; lc < 16; ++lc) {
            h_w[static_cast<size_t>(nt * 16 + lr) * K_ex + kt * 16 + lc] =
                vx::fitq2::dequant_q_f32(tile_q[lr * 16 + lc], spec, unit, h_srow[nt * 16 + lr]);
          }
        }
      }
    }

    std::vector<double> ref_plain(static_cast<size_t>(R_ex) * N_ex, 0.0);
    std::vector<double> ref_rot(static_cast<size_t>(R_ex) * N_ex, 0.0);
    for (int r = 0; r < R_ex; ++r) {
      for (int n = 0; n < N_ex; ++n) {
        double acc = 0.0;
        for (int b = 0; b < n_blks; ++b) {
          const double sc = h_xsc[static_cast<size_t>(r) * n_blks + b];
          for (int k = b * 128; k < (b + 1) * 128; ++k) {
            acc += (static_cast<double>(h_xi8[static_cast<size_t>(r) * K_ex + k]) * sc) *
                   static_cast<double>(h_w[static_cast<size_t>(n) * K_ex + k]);
          }
        }
        ref_plain[static_cast<size_t>(r) * N_ex + n] = acc;
      }
      // Golden inv_rot128 (FWHT-128 / sqrt(128)) + out_signs
      for (int blk = 0; blk < N_ex; blk += 128) {
        double buf[128];
        for (int i = 0; i < 128; ++i) buf[i] = ref_plain[static_cast<size_t>(r) * N_ex + blk + i];
        for (int len = 1; len < 128; len <<= 1) {
          for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
              const double u = buf[i + j], v = buf[i + j + len];
              buf[i + j] = u + v;
              buf[i + j + len] = u - v;
            }
          }
        }
        const double inv_s = 1.0 / std::sqrt(128.0);
        for (int i = 0; i < 128; ++i) {
          const int gn = blk + i;
          const bool neg = ((h_signs[gn >> 5] >> (gn & 31)) & 1u) != 0u;
          ref_rot[static_cast<size_t>(r) * N_ex + gn] = (neg ? -1.0 : 1.0) * (buf[i] * inv_s);
        }
      }
    }

    int8_t* d_xi8 = nullptr;
    uint32_t *d_st = nullptr, *d_sg = nullptr;
    float *d_xsc = nullptr, *d_xwsum = nullptr, *d_srow = nullptr, *d_y = nullptr;
    int32_t* d_xsum = nullptr;
    (void)cudaMalloc(&d_xi8, h_xi8.size());
    (void)cudaMalloc(&d_st, h_streams.size() * sizeof(uint32_t));
    (void)cudaMalloc(&d_sg, h_signs.size() * sizeof(uint32_t));
    (void)cudaMalloc(&d_xsc, h_xsc.size() * sizeof(float));
    (void)cudaMalloc(&d_xsum, h_xsum.size() * sizeof(int32_t));
    (void)cudaMalloc(&d_xwsum, h_xwsum.size() * sizeof(float));
    (void)cudaMalloc(&d_srow, h_srow.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_plain.size() * sizeof(float));
    (void)cudaMemcpy(d_xi8, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_st, h_streams.data(), h_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sg, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xsum, h_xsum.data(), h_xsum.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xwsum, h_xwsum.data(), h_xwsum.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(float), cudaMemcpyHostToDevice);

    const HopperOutSeg4 seg = HopperOutSeg4::single(d_y, N_ex, N_ex, 1.0f);
    std::vector<float> got(ref_plain.size(), 0.0f);
    double r_p0 = 1.0, r_p1 = 1.0, r_r1 = 1.0, r_v2_256 = 1.0, r_v2_256_rot = 1.0;
    if (hopper_launch_fitq2_prefill_wgmma_ex_impl(
            static_cast<uint8_t>(code), d_st, d_srow, nullptr, unit, false,
            d_xi8, d_xsc, d_xsum, d_xwsum, seg, R_ex, N_ex, K_ex, false, 0, nullptr, 1) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_p0 = eval_rel_l2(ref_plain, got);
    }
    if (hopper_launch_fitq2_prefill_wgmma_ex_impl(
            static_cast<uint8_t>(code), d_st, d_srow, nullptr, unit, false,
            d_xi8, d_xsc, d_xsum, d_xwsum, seg, R_ex, N_ex, K_ex, false, 1, nullptr, 1) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_p1 = eval_rel_l2(ref_plain, got);
    }
    if (hopper_launch_fitq2_prefill_wgmma_ex_impl(
            static_cast<uint8_t>(code), d_st, d_srow, d_sg, unit, true,
            d_xi8, d_xsc, d_xsum, d_xwsum, seg, R_ex, N_ex, K_ex, false, 1, nullptr, 1) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_r1 = eval_rel_l2(ref_rot, got);
    }
    if (hopper_launch_fitq2_prefill_wgmma_ex_impl(
            static_cast<uint8_t>(code), d_st, d_srow, nullptr, unit, false,
            d_xi8, d_xsc, d_xsum, d_xwsum, seg, R_ex, N_ex, K_ex, false, 1, nullptr, 2) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_v2_256 = eval_rel_l2(ref_plain, got);
    }
    if (hopper_launch_fitq2_prefill_wgmma_ex_impl(
            static_cast<uint8_t>(code), d_st, d_srow, d_sg, unit, true,
            d_xi8, d_xsc, d_xsum, d_xwsum, seg, R_ex, N_ex, K_ex, false, 1, nullptr, 2) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_v2_256_rot = eval_rel_l2(ref_rot, got);
    }
    (void)cudaFree(d_xi8); (void)cudaFree(d_st); (void)cudaFree(d_sg); (void)cudaFree(d_xsc);
    (void)cudaFree(d_xsum); (void)cudaFree(d_xwsum); (void)cudaFree(d_srow); (void)cudaFree(d_y);
    const bool ok = (r_p0 < 1e-4) && (r_p1 < 1e-4) && (r_r1 < 1e-4) && (r_v2_256 < 1e-4) && (r_v2_256_rot < 1e-4);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a FITQ2 V2 128x128+128x256 Persistent+Cluster2x1 (512x256x256): 128_1cta=%.2e 128_cl=%.2e 128_rot=%.2e 256_cl=%.2e 256_rot=%.2e\n",
                ok ? "PASS" : "FAIL", r_p0, r_p1, r_r1, r_v2_256, r_v2_256_rot);
  }

  // Test 16: Cycle 10 Persistent 132-CTA & 2x1 Cluster TMA Multicast NVFP4-SP 128x128 + 128x256 FP8 QGMMA
  {
    const int M_ex = 512, N_ex = 256, K_ex = 256, nb64 = K_ex / 64;
    const size_t rb = static_cast<size_t>(nb64) * kHopperNvfp4BlockBytes;
    const float ws2 = 0.375f;
    std::vector<float> h_x(static_cast<size_t>(M_ex) * K_ex);
    std::vector<float> h_w_src(static_cast<size_t>(N_ex) * K_ex);
    for (float& v : h_x) v = nd(rng);
    for (float& v : h_w_src) v = nd(rng) * 1.5f;

    std::vector<uint8_t> h_w_can(static_cast<size_t>(N_ex) * rb, 0u);
    std::vector<float> h_w_deq(static_cast<size_t>(N_ex) * K_ex, 0.0f);
    for (int n = 0; n < N_ex; ++n) {
      for (int b = 0; b < nb64; ++b) {
        vx::quant::nvfp4::encode_block_nvfp4(
            h_w_src.data() + static_cast<size_t>(n) * K_ex + b * 64, ws2,
            h_w_can.data() + static_cast<size_t>(n) * rb + static_cast<size_t>(b) * kHopperNvfp4BlockBytes);
        vx::quant::nvfp4::decode_block_nvfp4(
            h_w_can.data() + static_cast<size_t>(n) * rb + static_cast<size_t>(b) * kHopperNvfp4BlockBytes, ws2,
            h_w_deq.data() + static_cast<size_t>(n) * K_ex + b * 64);
      }
    }
    std::vector<uint8_t> h_w_sp(h_w_can.size(), 0u);
    for (int mt = 0; mt < N_ex / 8; ++mt) {
      for (int b = 0; b < nb64; ++b) {
        uint8_t* td = h_w_sp.data() + (static_cast<size_t>(mt) * nb64 + b) * kHopperNvfp4TileBytes;
        for (int rj = 0; rj < 8; ++rj) {
          const uint8_t* src_blk = h_w_can.data() + static_cast<size_t>(mt * 8 + rj) * rb +
                                   static_cast<size_t>(b) * kHopperNvfp4BlockBytes;
          std::memcpy(td + rj * 4, src_blk, 4);
          std::memcpy(td + 32 + rj * 32, src_blk + 4, 32);
        }
      }
    }

    std::vector<double> ref_y(static_cast<size_t>(M_ex) * N_ex, 0.0);
    for (int m = 0; m < M_ex; ++m) {
      for (int n = 0; n < N_ex; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K_ex; ++k) {
          acc += static_cast<double>(h_x[static_cast<size_t>(m) * K_ex + k]) *
                 static_cast<double>(h_w_deq[static_cast<size_t>(n) * K_ex + k]);
        }
        ref_y[static_cast<size_t>(m) * N_ex + n] = acc;
      }
    }

    uint8_t *d_w = nullptr, *d_scr = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    const size_t scr_b = 2ull << 20;
    (void)cudaMalloc(&d_w, h_w_sp.size());
    (void)cudaMalloc(&d_scr, scr_b);
    (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_y.size() * sizeof(float));
    (void)cudaMemcpy(d_w, h_w_sp.data(), h_w_sp.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    const HopperOutSeg4 seg = HopperOutSeg4::single(d_y, N_ex, N_ex, ws2);
    std::vector<float> got(ref_y.size(), 0.0f);
    double r_c0 = 1.0, r_c1 = 1.0, r_256_0 = 1.0, r_256_1 = 1.0;
    if (hopper_launch_w4a8_linear_impl<false>(d_w, rb, N_ex, K_ex, d_x, K_ex, nullptr, M_ex, seg, false, true, d_scr, scr_b, nullptr, 0, 1) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_c0 = eval_rel_l2(ref_y, got);
    }
    if (hopper_launch_w4a8_linear_impl<false>(d_w, rb, N_ex, K_ex, d_x, K_ex, nullptr, M_ex, seg, false, true, d_scr, scr_b, nullptr, 1, 1) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_c1 = eval_rel_l2(ref_y, got);
    }
    if (hopper_launch_w4a8_linear_impl<false>(d_w, rb, N_ex, K_ex, d_x, K_ex, nullptr, M_ex, seg, false, true, d_scr, scr_b, nullptr, 0, 2) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_256_0 = eval_rel_l2(ref_y, got);
    }
    if (hopper_launch_w4a8_linear_impl<false>(d_w, rb, N_ex, K_ex, d_x, K_ex, nullptr, M_ex, seg, false, true, d_scr, scr_b, nullptr, 1, 2) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_256_1 = eval_rel_l2(ref_y, got);
    }
    (void)cudaFree(d_w); (void)cudaFree(d_scr); (void)cudaFree(d_x); (void)cudaFree(d_y);
    const bool ok = (r_c0 < 4e-2) && (r_c1 < 4e-2) && (r_256_0 < 4e-2) && (r_256_1 < 4e-2);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a NVFP4-SP V2 128x128+128x256 FP8 QGMMA (512x256x256): 128_1cta=%.2e 128_cl=%.2e 256_1cta=%.2e 256_cl=%.2e\n",
                ok ? "PASS" : "FAIL", r_c0, r_c1, r_256_0, r_256_1);
  }

  // Test 17: Cycle 11 Native Hopper MXFP8 (33 B/32 elems) 128x128 + 128x256 FP8 WGMMA parity + TFLOPS microbench
  {
    const int M_mx = 256, N_mx = 512, K_mx = 512, nb32 = K_mx / 32;
    const size_t rb = static_cast<size_t>(nb32) * kHopperMxfp8BlockBytes;
    const float out_sc = 0.75f;
    std::vector<float> h_x(static_cast<size_t>(M_mx) * K_mx);
    for (float& v : h_x) v = nd(rng) * 1.25f;

    // Construct synthetic MXFP8 weights exercising:
    //   - shift = 0 (dominant sub-blocks), shift = 1..7 (rescaled sub-blocks), large shift (>= 10),
    //   - subnormal E4M3FN elements (0x01..0x07 / 0x81..0x87), and 0xFF zero-scale sub-blocks.
    std::vector<uint8_t> h_w(static_cast<size_t>(N_mx) * rb, 0u);
    std::vector<float> h_w_deq(static_cast<size_t>(N_mx) * K_mx, 0.0f);
    for (int n = 0; n < N_mx; ++n) {
      for (int b = 0; b < nb32; ++b) {
        uint8_t* blk = h_w.data() + static_cast<size_t>(n) * rb + static_cast<size_t>(b) * kHopperMxfp8BlockBytes;
        const int sb = b & 3;
        if ((n & 31) == 7 && sb == 2) {
          blk[0] = 0xFFu;  // Explicit 0xFF zero-scale sub-block
        } else {
          const int base_e = 123 + ((n + (b >> 2)) & 3);
          const int delta = (sb == 0) ? 0 : ((sb == 1) ? 1 : ((sb == 2) ? 3 : (((n & 7) == 0) ? 12 : 2)));
          blk[0] = static_cast<uint8_t>(base_e - delta);
        }
        for (int i = 0; i < 32; ++i) {
          if ((i & 15) == 13 && (n & 7) == 3) {
            // Subnormal E4M3FN byte (+/- 1..7 * 2^-9)
            blk[1 + i] = static_cast<uint8_t>(((i & 1) ? 0x80u : 0x00u) | static_cast<uint8_t>(1 + ((n + i) % 7)));
          } else {
            blk[1 + i] = host_f32_to_e4m3(nd(rng) * 3.0f);
          }
        }
        vx::quant::nvfp4::decode_block_mxfp8(blk, h_w_deq.data() + static_cast<size_t>(n) * K_mx + b * 32);
      }
    }

    std::vector<double> ref_y(static_cast<size_t>(M_mx) * N_mx, 0.0);
    for (int m = 0; m < M_mx; ++m) {
      for (int n = 0; n < N_mx; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K_mx; ++k) {
          acc += static_cast<double>(h_x[static_cast<size_t>(m) * K_mx + k]) *
                 static_cast<double>(h_w_deq[static_cast<size_t>(n) * K_mx + k]);
        }
        ref_y[static_cast<size_t>(m) * N_mx + n] = acc * static_cast<double>(out_sc);
      }
    }

    auto eval_max_abs = [&](const std::vector<float>& got) -> double {
      double mx = 0.0;
      for (size_t i = 0; i < ref_y.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        mx = std::max(mx, std::fabs(static_cast<double>(got[i]) - ref_y[i]));
      }
      return mx;
    };

    uint8_t *d_w = nullptr, *d_scr = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    const size_t scr_b = 4ull << 20;
    (void)cudaMalloc(&d_w, h_w.size());
    (void)cudaMalloc(&d_scr, scr_b);
    (void)cudaMalloc(&d_x, h_x.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_y.size() * sizeof(float));
    (void)cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);

    const HopperOutSeg4 seg = HopperOutSeg4::single(d_y, N_mx, N_mx, out_sc);
    std::vector<float> got(ref_y.size(), 0.0f);
    double r_128_0 = 1.0, r_128_1 = 1.0, r_256_0 = 1.0, r_256_1 = 1.0, max_err_256 = 1e30;
    if (hopper_launch_mxfp8_linear_impl(d_w, rb, N_mx, K_mx, d_x, K_mx, nullptr, M_mx, seg, false, d_scr, scr_b, nullptr, 0, 0) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_128_0 = eval_rel_l2(ref_y, got);
    }
    if (hopper_launch_mxfp8_linear_impl(d_w, rb, N_mx, K_mx, d_x, K_mx, nullptr, M_mx, seg, false, d_scr, scr_b, nullptr, 1, 0) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_128_1 = eval_rel_l2(ref_y, got);
    }
    if (hopper_launch_mxfp8_linear_impl(d_w, rb, N_mx, K_mx, d_x, K_mx, nullptr, M_mx, seg, false, d_scr, scr_b, nullptr, 0, 2) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_256_0 = eval_rel_l2(ref_y, got);
    }
    if (hopper_launch_mxfp8_linear_impl(d_w, rb, N_mx, K_mx, d_x, K_mx, nullptr, M_mx, seg, false, d_scr, scr_b, nullptr, 1, 2) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      r_256_1 = eval_rel_l2(ref_y, got);
      max_err_256 = eval_max_abs(got);
    }
    (void)cudaFree(d_w); (void)cudaFree(d_scr); (void)cudaFree(d_x); (void)cudaFree(d_y);

    // Timed 4096 x 5120 x 5120 H100 MXFP8 WGMMA TFLOPS microbench
    double mx_tflops = 0.0;
    float mx_ms = 0.0f;
    {
      constexpr int Mb = 4096, Nb = 5120, Kb = 5120;
      const size_t rb_b = static_cast<size_t>(Kb >> 5) * kHopperMxfp8BlockBytes;
      const size_t w_b = static_cast<size_t>(Nb) * rb_b;
      const size_t x_b = static_cast<size_t>(Mb) * static_cast<size_t>(Kb) * sizeof(float);
      const size_t y_b = static_cast<size_t>(Mb) * static_cast<size_t>(Nb) * sizeof(float);
      const size_t s_b = 32ull << 20;
      uint8_t *db_w = nullptr, *db_scr = nullptr;
      float *db_x = nullptr, *db_y = nullptr;
      if (cudaMalloc(&db_w, w_b) == cudaSuccess &&
          cudaMalloc(&db_scr, s_b) == cudaSuccess &&
          cudaMalloc(&db_x, x_b) == cudaSuccess &&
          cudaMalloc(&db_y, y_b) == cudaSuccess) {
        (void)cudaMemset(db_w, 0x38, w_b);  // Valid UE8M0 (e=56) + valid E4M3FN (+1.0)
        (void)cudaMemset(db_x, 0x3C, x_b);  // Valid finite normal FP32 (~0.0115f)
        const HopperOutSeg4 bseg = HopperOutSeg4::single(db_y, Nb, Nb, 1.0f);
        bool bench_ok = true;
        for (int it = 0; it < 3 && bench_ok; ++it) {
          bench_ok = hopper_launch_mxfp8_linear(db_w, rb_b, Nb, Kb, db_x, Kb, nullptr, Mb, bseg, false, db_scr, s_b, nullptr);
        }
        (void)cudaDeviceSynchronize();
        if (bench_ok) {
          cudaEvent_t ev0 = nullptr, ev1 = nullptr;
          (void)cudaEventCreate(&ev0);
          (void)cudaEventCreate(&ev1);
          constexpr int kIters = 10;
          (void)cudaEventRecord(ev0, nullptr);
          for (int it = 0; it < kIters && bench_ok; ++it) {
            bench_ok = hopper_launch_mxfp8_linear(db_w, rb_b, Nb, Kb, db_x, Kb, nullptr, Mb, bseg, false, db_scr, s_b, nullptr);
          }
          (void)cudaEventRecord(ev1, nullptr);
          (void)cudaEventSynchronize(ev1);
          float tot_ms = 0.0f;
          if (bench_ok && cudaEventElapsedTime(&tot_ms, ev0, ev1) == cudaSuccess && tot_ms > 0.0f) {
            mx_ms = tot_ms / static_cast<float>(kIters);
            mx_tflops = (2.0 * static_cast<double>(Mb) * static_cast<double>(Nb) * static_cast<double>(Kb)) /
                        (static_cast<double>(mx_ms) * 1e9);
          }
          if (ev0) (void)cudaEventDestroy(ev0);
          if (ev1) (void)cudaEventDestroy(ev1);
        }
      } else {
        (void)cudaGetLastError();
      }
      if (db_w) (void)cudaFree(db_w);
      if (db_scr) (void)cudaFree(db_scr);
      if (db_x) (void)cudaFree(db_x);
      if (db_y) (void)cudaFree(db_y);
    }

    const bool ok = (r_128_0 < 4e-2) && (r_128_1 < 4e-2) && (r_256_0 < 4e-2) && (r_256_1 < 4e-2) &&
                    std::isfinite(max_err_256);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a MXFP8 Native 128x128+128x256 FP8 WGMMA (256x512x512): 128_1cta=%.2e 128_cl=%.2e 256_1cta=%.2e 256_cl=%.2e max_err=%.2e | MXFP8 WGMMA TFLOPS (4096x5120x5120): %.1f TFLOPS (%.2f ms)\n",
                ok ? "PASS" : "FAIL", r_128_0, r_128_1, r_256_0, r_256_1, max_err_256, mx_tflops, mx_ms);
  }

  return failures;
}

}  // namespace vx::arch::hopper
