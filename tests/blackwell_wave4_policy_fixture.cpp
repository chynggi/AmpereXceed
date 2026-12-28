// Host verification fixture for 40-GPU Silicon Atlas Wave 4:
//   Pillar 1: Blackwell / Hopper TMA Reduce-Add Split-K fail-closed dispatch policy
//   Pillar 2: Consumer GeForce sm_120a MXFP8 blk32 2.00x rule + FP6 0.50x fuse boundary
//   Pillar 3: Datacenter Blackwell B200 (sm_100a) & B300 Ultra (sm_103a) tcgen05/TMEM
//             descriptor bit-exactness, structural sm_120a vs sm_100a/103a boundaries,
//             GEMM & Attention policy planning, execution_tier, and probe JSON round-trip.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "arch/blackwell/bw_datacenter_policy.h"
#include "arch/execution_tier.h"
#include "gpu/arch_policy.cuh"
#include "probe/probe.h"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_fail;
  } else {
    std::printf("[PASS] %s\n", msg);
  }
}

}  // namespace

int main() {
  using namespace vx::arch::blackwell;

  // ===============================================================================================
  // 1. Structural Hardware Boundaries Across All Blackwell Sub-Archs & Pre-Blackwell GPUs
  // ===============================================================================================
  {
    const auto rtx5090 = query_blackwell_silicon_caps(12, 0, /*acc_f32_halved=*/true);
    const auto pro6000 = query_blackwell_silicon_caps(12, 0, /*acc_f32_halved=*/false);
    const auto spark = query_blackwell_silicon_caps(12, 1, /*acc_f32_halved=*/true);
    const auto b200 = query_blackwell_silicon_caps(10, 0, /*acc_f32_halved=*/false);
    const auto b300 = query_blackwell_silicon_caps(10, 3, /*acc_f32_halved=*/false);
    const auto h100 = query_blackwell_silicon_caps(9, 0, /*acc_f32_halved=*/false);
    const auto rtx3060 = query_blackwell_silicon_caps(8, 6, /*acc_f32_halved=*/true);
    const auto v100 = query_blackwell_silicon_caps(7, 0, /*acc_f32_halved=*/false);

    // sm_120a Consumer (RTX 5090): NO tcgen05/TMEM, 99 KiB SMEM, MXFP8 2x required, FP6 fused 0.5x!
    check(rtx5090.sub_arch == BlackwellSubArch::ConsumerSm120 &&
              rtx5090.is_blackwell && !rtx5090.is_datacenter_blackwell &&
              !rtx5090.has_tcgen05 && !rtx5090.has_tmem && rtx5090.tmem_bw_b_per_cyc == 0 &&
              rtx5090.smem_optin_cap_bytes == 101376 && rtx5090.smem_optin_cap_kib == 99 &&
              rtx5090.has_stmatrix_x4_trans && rtx5090.has_tma_reduce_add &&
              rtx5090.mxfp8_2x_required && !rtx5090.fp6_f32_full_rate &&
              !rtx5090.has_ultra_k96_fp4 && !rtx5090.prefer_clc_scheduling &&
              rtx5090.mufu_ex2_ops_per_cyc == 16,
          "T1.1: Consumer RTX 5090 sm_120a enforces no tcgen05/TMEM, 99 KiB SMEM, MXFP8 2x required, FP6 0.5x fused");

    // sm_120a Workstation (RTX PRO 6000): NO tcgen05/TMEM, 99 KiB SMEM, full-rate FP32 & FP6!
    check(pro6000.sub_arch == BlackwellSubArch::WorkstationSm120 &&
              !pro6000.has_tcgen05 && !pro6000.has_tmem &&
              pro6000.smem_optin_cap_kib == 99 &&
              !pro6000.mxfp8_2x_required && pro6000.fp6_f32_full_rate &&
              pro6000.has_tma_reduce_add,
          "T1.2: Workstation RTX PRO 6000 sm_120a has no tcgen05/TMEM, 99 KiB SMEM, full-rate FP6");

    // sm_121a DGX Spark GB10 UMA
    check(spark.sub_arch == BlackwellSubArch::SparkUmaSm121 &&
              !spark.has_tcgen05 && !spark.has_tmem && spark.smem_optin_cap_kib == 99 &&
              spark.has_tma_reduce_add && spark.mxfp8_2x_required && !spark.fp6_f32_full_rate,
          "T1.3: DGX Spark GB10 sm_121a has no tcgen05/TMEM, 99 KiB SMEM, TMA Reduce-Add");

    // sm_100a B200 Datacenter: tcgen05 + TMEM (256 B/c/SM), 227 KiB SMEM, PDL (-352 ns), MXFP4 preferred!
    check(b200.sub_arch == BlackwellSubArch::DatacenterB200Sm100 &&
              b200.is_blackwell && b200.is_datacenter_blackwell &&
              b200.has_tcgen05 && b200.has_tmem && b200.tmem_bw_b_per_cyc == 256 &&
              b200.smem_optin_cap_bytes == 232448 && b200.smem_optin_cap_kib == 227 &&
              b200.has_tma_reduce_add && b200.fp6_f32_full_rate && !b200.mxfp8_2x_required &&
              b200.prefer_mxfp4_over_nvfp4 && !b200.has_ultra_k96_fp4 && !b200.prefer_clc_scheduling &&
              b200.mufu_ex2_ops_per_cyc == 16 && b200.pdl_overlap_ns == 352 &&
              b200.tensormap_replace_cyc == 756,
          "T1.4: Datacenter B200 sm_100a enables tcgen05/TMEM (256 B/c/SM), 227 KiB SMEM, PDL 352ns, MXFP4 preference");

    // sm_103a B300 Ultra: tcgen05 + TMEM, Ultra K=96 FP4, MUFU.EX2 2x (32 ops/c/SM), CLC, 297c tensormap.replace!
    check(b300.sub_arch == BlackwellSubArch::DatacenterB300Sm103 &&
              b300.is_blackwell && b300.is_datacenter_blackwell &&
              b300.has_tcgen05 && b300.has_tmem && b300.tmem_bw_b_per_cyc == 256 &&
              b300.smem_optin_cap_bytes == 232448 && b300.smem_optin_cap_kib == 227 &&
              b300.has_tma_reduce_add && b300.has_ultra_k96_fp4 && b300.prefer_clc_scheduling &&
              !b300.prefer_mxfp4_over_nvfp4 && b300.mufu_ex2_ops_per_cyc == 32 &&
              b300.pdl_overlap_ns == 448 && b300.tensormap_replace_cyc == 297,
          "T1.5: Datacenter B300 Ultra sm_103a enables Ultra K=96 FP4, 2x MUFU.EX2 (32), CLC, 448ns PDL, 297c tensormap");

    // Hopper & Pre-Hopper boundaries
    check(!h100.is_blackwell && !h100.has_tcgen05 && h100.has_tma_reduce_add && h100.smem_optin_cap_kib == 227,
          "T1.6: Hopper sm_90a supports TMA Reduce-Add & 227 KiB SMEM without tcgen05");
    check(!rtx3060.is_blackwell && !rtx3060.has_tcgen05 && !rtx3060.has_tma_reduce_add && rtx3060.smem_optin_cap_kib == 99,
          "T1.7: Ampere sm_86 rejects tcgen05 & TMA Reduce-Add with 99 KiB SMEM");
    check(!v100.is_blackwell && !v100.has_tcgen05 && !v100.has_tma_reduce_add && v100.smem_optin_cap_kib == 96,
          "T1.8: Volta sm_70 rejects tcgen05 & TMA Reduce-Add with 96 KiB SMEM");

    // Synchronized arch_policy.cuh helpers (cc = major * 10 + minor)
    check(vx::gpu::arch_has_tcgen05(100) && vx::gpu::arch_has_tcgen05(103) &&
              !vx::gpu::arch_has_tcgen05(120) && !vx::gpu::arch_has_tcgen05(121) &&
              !vx::gpu::arch_has_tcgen05(90),
          "T1.9: arch_policy::arch_has_tcgen05 strictly matches sm_100a/sm_103a only");
    check(vx::gpu::arch_has_ultra_k96_fp4(103) && !vx::gpu::arch_has_ultra_k96_fp4(100) &&
              !vx::gpu::arch_has_ultra_k96_fp4(120) &&
              vx::gpu::arch_mufu_ex2_ops_per_cyc(103) == 32 &&
              vx::gpu::arch_mufu_ex2_ops_per_cyc(100) == 16 &&
              vx::gpu::arch_mufu_ex2_ops_per_cyc(120) == 16,
          "T1.10: arch_policy Ultra K=96 & MUFU.EX2 2x helpers match sm_103a only");
  }

  // ===============================================================================================
  // 2. Pillar 1: Exhaustive Fail-Closed TMA Reduce-Add Split-K Planner Matrix
  // ===============================================================================================
  {
    const uintptr_t aligned_ptr = 0x10000u;
    const uintptr_t misaligned_ptr = 0x10004u;

    // Valid accept cases: sm_120a / sm_100a / sm_103a / sm_90a
    const auto ok_over = plan_blackwell_splitk_tma_reduce(
        120, true, false, 4, 1, 4, aligned_ptr, 16, 4096, 4096, /*accumulate=*/false, /*linear=*/true);
    check(ok_over.use_tma_reduce && ok_over.need_zero_dst && ok_over.row_bytes == 16384u &&
              std::strcmp(ok_over.reject_reason, "ok") == 0,
          "T2.1: TMA Reduce-Add accepts sm_120a non-det Split-K overwrite (need_zero_dst=true)");

    const auto ok_acc_strided = plan_blackwell_splitk_tma_reduce(
        100, true, false, 8, 1, 4, aligned_ptr, 8, 256, 512, /*accumulate=*/true, /*linear=*/true);
    check(ok_acc_strided.use_tma_reduce && !ok_acc_strided.need_zero_dst && ok_acc_strided.row_bytes == 1024u,
          "T2.2: TMA Reduce-Add accepts sm_100a strided 16B-aligned accumulate=true (need_zero_dst=false)");

    const auto ok_f16 = plan_blackwell_splitk_tma_reduce(
        103, true, false, 4, 1, 2, aligned_ptr, 4, 128, 128, false, true, true, /*allow_fp16_reduce=*/true);
    check(ok_f16.use_tma_reduce && ok_f16.need_zero_dst && ok_f16.row_bytes == 256u,
          "T2.3: TMA Reduce-Add accepts FP16/BF16 when explicitly opted in with 16B alignment");

    // Every mandatory fail-closed rejection gate:
    const auto r_det = plan_blackwell_splitk_tma_reduce(120, true, /*det=*/true, 4, 1, 4, aligned_ptr, 16, 256, 256, false, true);
    check(!r_det.use_tma_reduce && std::strcmp(r_det.reject_reason, "det_mode") == 0,
          "T2.4: Fail-closed rejects det_mode=true -> deterministic workspace+combine");

    const auto r_cc = plan_blackwell_splitk_tma_reduce(86, true, false, 4, 1, 4, aligned_ptr, 16, 256, 256, false, true);
    check(!r_cc.use_tma_reduce && std::strcmp(r_cc.reject_reason, "arch_lt_sm90") == 0,
          "T2.5: Fail-closed rejects sm_86 (cc < 90)");

    const auto r_bin = plan_blackwell_splitk_tma_reduce(120, /*bin=*/false, false, 4, 1, 4, aligned_ptr, 16, 256, 256, false, true);
    check(!r_bin.use_tma_reduce && std::strcmp(r_bin.reject_reason, "binary_lacks_sm90") == 0,
          "T2.6: Fail-closed rejects missing sm_90+ binary image");

    const auto r_sk = plan_blackwell_splitk_tma_reduce(120, true, false, /*sk=*/1, 1, 4, aligned_ptr, 16, 256, 256, false, true);
    check(!r_sk.use_tma_reduce && std::strcmp(r_sk.reject_reason, "split_k_lt_2") == 0,
          "T2.7: Fail-closed rejects split_k < 2");

    const auto r_seg = plan_blackwell_splitk_tma_reduce(120, true, false, 4, /*n_segs=*/2, 4, aligned_ptr, 16, 256, 256, false, true);
    check(!r_seg.use_tma_reduce && std::strcmp(r_seg.reject_reason, "multi_segment") == 0,
          "T2.8: Fail-closed rejects multi-segment output");

    const auto r_nl = plan_blackwell_splitk_tma_reduce(120, true, false, 4, 1, 4, aligned_ptr, 16, 256, 256, false, /*linear=*/false);
    check(!r_nl.use_tma_reduce && std::strcmp(r_nl.reject_reason, "nonlinear_epilogue") == 0,
          "T2.9: Fail-closed rejects non-linear epilogue (e.g. SiLU/GeLU)");

    const auto r_eb = plan_blackwell_splitk_tma_reduce(120, true, false, 4, 1, /*elem_bytes=*/2, aligned_ptr, 16, 256, 256, false, true);
    check(!r_eb.use_tma_reduce && std::strcmp(r_eb.reject_reason, "unsupported_elem_bytes") == 0,
          "T2.10: Fail-closed rejects 2-byte output without explicit fp16/bf16 opt-in");

    const auto r_ptr = plan_blackwell_splitk_tma_reduce(120, true, false, 4, 1, 4, misaligned_ptr, 16, 256, 256, false, true);
    check(!r_ptr.use_tma_reduce && std::strcmp(r_ptr.reject_reason, "dst_not_16b_aligned") == 0,
          "T2.11: Fail-closed rejects non-16B aligned dst pointer");

    const auto r_wid = plan_blackwell_splitk_tma_reduce(120, true, false, 4, 1, 4, aligned_ptr, 16, /*N=*/258, 258, false, true);
    check(!r_wid.use_tma_reduce && std::strcmp(r_wid.reject_reason, "stride_or_width_not_16b") == 0,
          "T2.12: Fail-closed rejects non-16B aligned row width (N=258 f32)");

    const auto r_str = plan_blackwell_splitk_tma_reduce(120, true, false, 4, 1, 4, aligned_ptr, 16, 256, /*ldy=*/512, /*acc=*/false, true);
    check(!r_str.use_tma_reduce && std::strcmp(r_str.reject_reason, "strided_non_accumulate") == 0,
          "T2.13: Fail-closed rejects strided non-accumulate (prevents clobbering padding cols)");

    const auto r_env = plan_blackwell_splitk_tma_reduce(120, true, false, 4, 1, 4, aligned_ptr, 16, 256, 256, false, true, /*env=*/false);
    check(!r_env.use_tma_reduce && std::strcmp(r_env.reject_reason, "env_disabled") == 0,
          "T2.14: Fail-closed respects VX_BW_TMA_REDUCE_ADD=0 kill-switch");
  }

  // ===============================================================================================
  // 3. Pillar 3: Datacenter `tcgen05` SMEM & Instruction Descriptor Bit-Exact Verification
  // ===============================================================================================
  {
    const uint64_t desc = encode_tcgen05_smem_desc(0x4000u, 16u, 1024u, Tcgen05Swizzle::Swizzle128B);
    const auto f = decode_tcgen05_smem_desc(desc);
    check(f.start_addr_bytes == 0x4000u && f.lbo_bytes == 16u && f.sbo_bytes == 1024u &&
              f.version == 1u && f.swizzle_raw == 2u,
          "T3.1: tcgen05 64-bit SMEM descriptor encodes/decodes addr/LBO/SBO/version=1/SWIZZLE_128B bit-exactly");

    const uint32_t id_f16 = encode_tcgen05_idesc_f16(128u, 128u, /*is_bf16=*/false, /*acc_f32=*/true);
    const uint32_t id_bf16 = encode_tcgen05_idesc_f16(128u, 128u, /*is_bf16=*/true, /*acc_f32=*/true);
    check((id_f16 & (1u << 4)) != 0u && ((id_f16 >> 17) & 0x3Fu) == 16u && ((id_f16 >> 24) & 0x1Fu) == 8u &&
              ((id_f16 >> 7) & 7u) == 0u && ((id_bf16 >> 7) & 7u) == 1u && ((id_bf16 >> 10) & 7u) == 1u,
          "T3.2: tcgen05 FP16/BF16 Instruction Descriptor bit layout (c_fmt, a/b_fmt, M=128, N=128)");

    const uint32_t id_nvfp4_64 = encode_tcgen05_idesc_block_scaled(Tcgen05BlockScaleFormat::Nvfp4Block16, 128u, 128u, false);
    const uint32_t id_nvfp4_96 = encode_tcgen05_idesc_block_scaled(Tcgen05BlockScaleFormat::Nvfp4Block16, 128u, 128u, true);
    const uint32_t id_mxfp4_96 = encode_tcgen05_idesc_block_scaled(Tcgen05BlockScaleFormat::Mxfp4Block32, 128u, 128u, true);
    const uint32_t id_mxfp8 = encode_tcgen05_idesc_block_scaled(Tcgen05BlockScaleFormat::Mxfp8Block32, 128u, 128u, /*ultra_k96=*/true);
    check((id_nvfp4_64 & (1u << 23)) == 0u && (id_nvfp4_64 & (1u << 31)) == 0u &&
              (id_nvfp4_96 & (1u << 23)) == 0u && (id_nvfp4_96 & (1u << 31)) != 0u &&
              (id_mxfp4_96 & (1u << 23)) != 0u && (id_mxfp4_96 & (1u << 31)) != 0u &&
              (id_mxfp8 & (1u << 23)) != 0u && (id_mxfp8 & (1u << 31)) == 0u,
          "T3.3: tcgen05 block-scaled idesc bit[23] (UE4M3=0 vs UE8M0=1) & sm_103a Ultra K=96 bit[31] (FP4 only)");

    // Exact PTX ISA 8.8 Fig. 239/241/243/251 UTCCP scale-factor byte offsets across all 4 32-row quadrants:
    //   row r -> block (s>>2), lane (r&31), TMEM col X + (r>>5), byte (s&3).
    check(tcgen05_fp4_sf_utccp_blocks(2) == 1 && tcgen05_fp4_sf_utccp_blocks(3) == 1 &&
              tcgen05_fp4_sf_utccp_blocks(4) == 1 && tcgen05_fp4_sf_utccp_blocks(6) == 2 &&
              tcgen05_fp4_sf_smem_byte_offset(0, 0) == 0 &&
              tcgen05_fp4_sf_smem_byte_offset(0, 3) == 3 &&
              tcgen05_fp4_sf_smem_byte_offset(31, 0) == 496 &&
              tcgen05_fp4_sf_smem_byte_offset(32, 0) == 4 &&
              tcgen05_fp4_sf_smem_byte_offset(32, 3) == 7 &&
              tcgen05_fp4_sf_smem_byte_offset(64, 0) == 8 &&
              tcgen05_fp4_sf_smem_byte_offset(96, 0) == 12 &&
              tcgen05_fp4_sf_smem_byte_offset(127, 3) == 511 &&
              tcgen05_fp4_sf_smem_byte_offset(0, 4) == 512 &&
              tcgen05_fp4_sf_smem_byte_offset(32, 5) == 517 &&
              tcgen05_fp4_sf_smem_byte_offset(127, 5) == 1021,
          "T3.4: tcgen05 FP4 UTCCP scale-factor SMEM/TMEM packing matches PTX ISA 8.8 Fig 239/241/243/251 across all 128 rows");
  }

  // ===============================================================================================
  // 4. Pillar 3: Datacenter tcgen05 GEMM & Attention Policy Planners (sm_120a vs sm_100a vs sm_103a)
  // ===============================================================================================
  {
    const auto rtx5090 = query_blackwell_silicon_caps(12, 0, true);
    const auto b200 = query_blackwell_silicon_caps(10, 0, false);
    const auto b300 = query_blackwell_silicon_caps(10, 3, false);
    const BlackwellWave4EnvConfig env_auto{};

    const auto p_5090 = plan_tcgen05_gemm(rtx5090, 512, 4096, 4096, true, false, env_auto);
    check(!p_5090.supported && std::strcmp(p_5090.reject_reason, "no_tcgen05_tmem") == 0,
          "T4.1: plan_tcgen05_gemm rejects sm_120a consumer (no tcgen05/TMEM)");

    const auto p_b200 = plan_tcgen05_gemm(b200, 512, 4096, 4096, /*is_fp4=*/true, /*det=*/false, env_auto);
    check(p_b200.supported && p_b200.use_2cta_cluster && p_b200.use_pdl &&
              p_b200.prefer_mxfp4 && !p_b200.use_ultra_k96 && !p_b200.use_clc_scheduler &&
              p_b200.bk == 64 && p_b200.epilogue_warpgroups == 2 &&
              p_b200.use_tma_reduce_splitk && p_b200.smem_bytes <= b200.smem_optin_cap_bytes,
          "T4.2: B200 sm_100a FP4 plan selects MXFP4 (+97 MHz TDP), PDL, 2-WG LDTM, K=64, 2CTA");

    const auto p_b300_k96 = plan_tcgen05_gemm(b300, 512, 4096, 3072, /*is_fp4=*/true, /*det=*/false, env_auto);
    const auto p_b300_only96 = plan_tcgen05_gemm(b300, 128, 128, 96, /*is_fp4=*/true, /*det=*/false, env_auto);
    const auto p_b300_det = plan_tcgen05_gemm(b300, 512, 4096, 3072, /*is_fp4=*/true, /*det=*/true, env_auto);
    check(p_b300_k96.supported && p_b300_k96.use_ultra_k96 && p_b300_k96.bk == 96 &&
              p_b300_k96.use_clc_scheduler && p_b300_k96.use_pdl && !p_b300_k96.prefer_mxfp4 &&
              p_b300_k96.use_tma_reduce_splitk && p_b300_only96.supported && p_b300_only96.bk == 96,
          "T4.3: B300 Ultra sm_103a FP4 plan enables Ultra K=96 (incl. K=96 multiple), CLC, PDL");
    check(p_b300_det.supported && !p_b300_det.use_clc_scheduler && !p_b300_det.use_tma_reduce_splitk,
          "T4.4: B300 Ultra det_mode=true disables non-deterministic CLC stealing & TMA Reduce-Add");

    const auto a_5090 = plan_tcgen05_attention(rtx5090, 128, false, env_auto);
    const auto a_b200 = plan_tcgen05_attention(b200, 128, false, env_auto);
    const auto a_b300 = plan_tcgen05_attention(b300, 128, false, env_auto);
    check(!a_5090.supported &&
              a_b200.supported && a_b200.use_ts_mma_pv && a_b200.mufu_ex2_ops_per_cyc == 16 &&
              a_b200.softmax_ex2_batch == 8 && !a_b200.use_clc_scheduler &&
              a_b300.supported && a_b300.use_ts_mma_pv && a_b300.mufu_ex2_ops_per_cyc == 32 &&
              a_b300.softmax_ex2_batch == 16 && a_b300.use_clc_scheduler &&
              a_b300.smem_bytes <= b300.smem_optin_cap_bytes,
          "T4.5: tcgen05 Attention plan rejects sm_120a, scales MUFU.EX2 batch 8->16 & enables CLC on sm_103a");
  }

  // ===============================================================================================
  // 5. Execution Tier & `vx probe --json` Round-Trip Serialization of Wave 4 Telemetry
  // ===============================================================================================
  {
    const auto st_100 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 10, 0);
    const auto st_103 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 10, 3);
    const auto st_120 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 12, 0);
    if (vx::arch::is_pack_compiled("blackwell")) {
      check(std::string(st_100.summary).find("tcgen05") != std::string::npos &&
                std::string(st_103.summary).find("K=96") != std::string::npos &&
                std::string(st_120.summary).find("tcgen05") == std::string::npos,
            "T5.1: execution_tier distinguishes sm_100a/sm_103a tcgen05 from sm_120a warp-MMA");
    }

    vx::probe::Result orig{};
    orig.engine_version = "1.0.1-test";
    orig.fingerprint = "wave4_rt_fp";
    {
      vx::probe::GpuInfo g{};
      g.index = 0;
      g.name = "NVIDIA B300 Ultra";
      g.cc_major = 10;
      g.cc_minor = 3;
      g.optin_smem_bytes = 232448;
      g.acc_f32_halved = false;
      const auto c = query_blackwell_silicon_caps(g.cc_major, g.cc_minor, g.acc_f32_halved, g.optin_smem_bytes);
      g.silicon_sub_arch = blackwell_sub_arch_slug(c.sub_arch);
      g.smem_optin_cap_kib = c.smem_optin_cap_kib;
      g.has_tcgen05 = c.has_tcgen05;
      g.has_tma_reduce_add = c.has_tma_reduce_add;
      g.mxfp8_2x_required = c.mxfp8_2x_required;
      g.fp6_f32_full_rate = c.fp6_f32_full_rate;
      g.has_ultra_k96_fp4 = c.has_ultra_k96_fp4;
      g.prefer_mxfp4_over_nvfp4 = c.prefer_mxfp4_over_nvfp4;
      g.prefer_clc_scheduling = c.prefer_clc_scheduling;
      g.mufu_ex2_ops_per_cyc = c.mufu_ex2_ops_per_cyc;
      orig.gpus.push_back(g);
    }
    const std::string js = vx::probe::to_json(orig);
    vx::probe::Result parsed{};
    const bool ok_parse = vx::probe::from_json(js, parsed);
    check(ok_parse && parsed.gpus.size() == 1 &&
              parsed.gpus[0].silicon_sub_arch == "blackwell_b300_ultra_sm103a" &&
              parsed.gpus[0].smem_optin_cap_kib == 227 &&
              parsed.gpus[0].has_tcgen05 && parsed.gpus[0].has_tma_reduce_add &&
              !parsed.gpus[0].mxfp8_2x_required && parsed.gpus[0].fp6_f32_full_rate &&
              parsed.gpus[0].has_ultra_k96_fp4 && !parsed.gpus[0].prefer_mxfp4_over_nvfp4 &&
              parsed.gpus[0].prefer_clc_scheduling && parsed.gpus[0].mufu_ex2_ops_per_cyc == 32,
          "T5.2: vx::probe::to_json / from_json round-trips all 10 Wave 4 silicon capability fields");
  }

  if (g_fail > 0) {
    std::fprintf(stderr, "blackwell_wave4_policy_fixture: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("blackwell_wave4_policy_fixture: ALL PASSED\n");
  return 0;
}
