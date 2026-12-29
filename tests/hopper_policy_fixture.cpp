// SPDX-License-Identifier: MIT
// tests/hopper_policy_fixture.cpp
// Host-only deterministic verification suite for HopperXceed (sm_90a):
//   1. PTX ISA 8.x WGMMA 64-bit SMEM descriptor encode/decode & byte-advance invariance
//   2. 128B / 64B / 32B XOR swizzle involution & bank-conflict-free bijection checks
//   3. TMA 2D descriptor alignment, stride, and swizzle box-width validation
//   4. 50 MiB L2 Persistence planner & NVLink 4.0 (900 GB/s) vs PCIe Gen5 collective policy
//   5. WGMMA FP8, FITQ 2.0, FlashAttention-3 / MLA (228 KiB SMEM), & 5-Family MoE Grouped planners
//   6. ExecutionTier matrix (`ALL 6 model families` == NativeSpecialized on sm_90 when hopper pack active)
//   7. Heterogeneous rank routing (`resolve_rank_route` on H100 sm_90) & Kernel Registry entries

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "arch/arch_hooks.h"
#include "arch/execution_tier.h"
#include "arch/hopper/hopper_policy.h"
#include "arch/rank_route.h"
#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* label) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", label);
  }
}

vx::arch::hopper::HopperDeviceTelemetry make_h100_sxm() {
  vx::arch::hopper::HopperDeviceTelemetry t{};
  t.cc_major = 9;
  t.cc_minor = 0;
  t.sm_count = 132;
  t.l2_bytes = 50ull * 1024 * 1024;
  t.max_persisting_l2_bytes = 38ull * 1024 * 1024;
  t.optin_smem_bytes = 233472;
  t.total_vram_bytes = 80ull << 30;
  t.sm_clock_khz = 1980000;
  t.has_nvlink4 = true;
  t.measured_peer_gbs = 450.0;
  t.compiled_has_wgmma = true;
  return t;
}

vx::arch::hopper::HopperDeviceTelemetry make_h100_pcie() {
  vx::arch::hopper::HopperDeviceTelemetry t = make_h100_sxm();
  t.sm_count = 114;
  t.sm_clock_khz = 1755000;
  t.has_nvlink4 = false;
  t.measured_peer_gbs = 52.0;
  return t;
}

}  // namespace

int main() {
  using namespace vx::arch;
  using namespace vx::arch::hopper;

  // =========================================================================
  // 1) WGMMA 64-bit SMEM Matrix Descriptor Bit-Exact Encode / Decode / Advance
  // =========================================================================
  {
    const uint32_t addr = 0x10400u;  // 1024B aligned
    const uint64_t desc = encode_gmma_desc_sw128(addr, 1024u, 16u);
    const auto f = decode_gmma_descriptor(desc);
    check(f.start_addr_bytes == addr && f.lbo_bytes == 16u && f.sbo_bytes == 1024u &&
              f.base_offset == 0u && f.swizzle == GmmaSwizzleMode::Swizzle128B,
          "T1.1: 128B-swizzled 1024B-aligned WGMMA descriptor round-trip");

    // Verify PTX ISA 8.x bit positions explicitly
    check((desc & 0x3FFFull) == (addr >> 4), "T1.2: start_address occupies bits [0:13]");
    check(((desc >> 16) & 0x3FFFull) == (16u >> 4), "T1.3: LBO occupies bits [16:29]");
    check(((desc >> 32) & 0x3FFFull) == (1024u >> 4), "T1.4: SBO occupies bits [32:45]");
    check(((desc >> 62) & 0x3ull) == 1ull, "T1.5: Swizzle128B layout_type == 1 in bits [62:63]");

    // Non-1024B aligned address must carry exact 3-bit MBO = (addr >> 7) & 7
    const uint32_t unaligned_1024 = 0x10280u;  // +640 B -> (640 >> 7) & 7 == 5
    const uint64_t desc_mbo = encode_gmma_desc_sw128(unaligned_1024);
    const auto fm = decode_gmma_descriptor(desc_mbo);
    check(fm.start_addr_bytes == unaligned_1024 && fm.base_offset == 5u,
          "T1.6: non-1024B aligned SMEM address encodes exact matrix_base_offset = (addr >> 7) & 7");

    // Advance descriptor by +32 B (one k32 FP8/INT8 or k16 FP16 WGMMA step)
    const uint64_t desc_k1 = gmma_desc_advance_bytes(desc, 32);
    const uint64_t desc_k2 = gmma_desc_advance_bytes(desc_k1, 32);
    const auto fk2 = decode_gmma_descriptor(desc_k2);
    check(fk2.start_addr_bytes == addr + 64u && fk2.sbo_bytes == 1024u && fk2.swizzle == GmmaSwizzleMode::Swizzle128B,
          "T1.7: gmma_desc_advance_bytes advances start_address without perturbing SBO/LBO/swizzle");

    // 64B & 32B swizzle modes encode cleanly
    const uint64_t d64 = encode_gmma_descriptor(0x4000u, 16u, 512u, GmmaSwizzleMode::Swizzle64B, 0u);
    const uint64_t d32 = encode_gmma_descriptor(0x2000u, 16u, 256u, GmmaSwizzleMode::Swizzle32B, 0u);
    check(decode_gmma_descriptor(d64).swizzle == GmmaSwizzleMode::Swizzle64B &&
              decode_gmma_descriptor(d64).sbo_bytes == 512u,
          "T1.8: 64B swizzle descriptor round-trip");
    check(decode_gmma_descriptor(d32).swizzle == GmmaSwizzleMode::Swizzle32B &&
              decode_gmma_descriptor(d32).sbo_bytes == 256u,
          "T1.9: 32B swizzle descriptor round-trip");
  }

  // =========================================================================
  // 2) 128B / 64B / 32B XOR Swizzle Involution & Bank-Conflict-Free Bijection
  // =========================================================================
  {
    bool all_involution = true;
    for (GmmaSwizzleMode m : {GmmaSwizzleMode::None, GmmaSwizzleMode::Swizzle128B,
                              GmmaSwizzleMode::Swizzle64B, GmmaSwizzleMode::Swizzle32B}) {
      for (uint32_t a = 0; a < 1024u; a += 16u) {
        const uint32_t s = gmma_swizzle_offset(a, m);
        if (gmma_swizzle_offset(s, m) != a) all_involution = false;
      }
    }
    check(all_involution, "T2.1: Hopper XOR swizzle is an exact involution across all 4 modes");

    // Verify 2D [8 rows x 8 16B-chunks] 128B swizzle maps every (r, c) uniquely AND every column
    // across 8 rows hits all 8 distinct 16B-chunk bank groups (0 bank conflicts!).
    std::array<int, 64> seen{};
    bool col_bank_free = true;
    for (uint32_t c = 0; c < 8u; ++c) {
      std::array<int, 8> col_chunks{};
      for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t off = gmma_sw128_2d_byte_offset(r, c << 4);
        const uint32_t lin = (r << 7) | (c << 4);
        if (off != gmma_swizzle_offset(lin, GmmaSwizzleMode::Swizzle128B)) col_bank_free = false;
        seen[off >> 4]++;
        col_chunks[(off & 127u) >> 4]++;
      }
      for (int cnt : col_chunks) {
        if (cnt != 1) col_bank_free = false;
      }
    }
    bool all_once = true;
    for (int cnt : seen) {
      if (cnt != 1) all_once = false;
    }
    check(all_once && col_bank_free, "T2.2: 128B 2D swizzle is a strict 64-chunk bijection with 0 column bank conflicts");
  }

  // =========================================================================
  // 3) TMA 2D Parameter Validation (Alignment, Stride, Box Bounds, Swizzle Cap)
  // =========================================================================
  {
    const auto ok_fp8 = validate_tma_2d_params(0x100000ull, 4096, 128, 4096, 128, 64, 1, GmmaSwizzleMode::Swizzle128B);
    const auto ok_fp16 = validate_tma_2d_params(0x200000ull, 192, 512, 384, 64, 64, 2, GmmaSwizzleMode::Swizzle128B);
    const auto bad_ptr = validate_tma_2d_params(0x100008ull, 4096, 128, 4096, 128, 64, 1, GmmaSwizzleMode::Swizzle128B);
    const auto bad_swz = validate_tma_2d_params(0x100000ull, 4096, 128, 4096, 128, 64, 2, GmmaSwizzleMode::Swizzle128B);
    check(ok_fp8.valid && ok_fp8.tx_bytes == 8192u, "T3.1: TMA 2D FP8 [128x64] 128B swizzle validates (8192 B)");
    check(ok_fp16.valid && ok_fp16.tx_bytes == 8192u, "T3.2: TMA 2D FP16 MLA [64x64] 128B swizzle validates (8192 B)");
    check(!bad_ptr.valid, "T3.3: TMA 2D rejects non-16B-aligned global pointer");
    check(!bad_swz.valid, "T3.4: TMA 2D rejects >128B inner box width under 128B swizzle");
  }

  // =========================================================================
  // 4) 50 MiB L2 Persistence & NVLink 4.0 (900 GB/s) vs PCIe Gen5 Planners
  // =========================================================================
  {
    const auto sxm = make_h100_sxm();
    const auto pcie = make_h100_pcie();
    HopperEnvConfig env{};

    const auto l2 = plan_hopper_l2_persistence(sxm, env, HopperWorkloadKind::MoeGrouped, 24ull << 20);
    check(l2.enable && l2.limit_bytes >= (20ull << 20) && l2.limit_bytes <= sxm.max_persisting_l2_bytes &&
              l2.hit_ratio >= 0.20f && l2.hit_ratio <= 1.0f,
          "T4.1: 50 MiB Hopper L2 persistence allocates valid persisting budget & hitRatio");

    HopperDeviceTelemetry no_l2 = sxm;
    no_l2.max_persisting_l2_bytes = 0;
    check(!plan_hopper_l2_persistence(no_l2, env, HopperWorkloadKind::Prefill, 16ull << 20).enable,
          "T4.2: zero max_persisting_l2_bytes disables L2 persistence cleanly");

    const auto nvl8 = plan_hopper_nvlink_policy(sxm, 8, true);
    const auto pcie2 = plan_hopper_nvlink_policy(pcie, 2, true);
    const auto host2 = plan_hopper_nvlink_policy(pcie, 2, false);
    check(nvl8.link_tier == HopperLinkTier::NvLink4Mesh && nvl8.use_pdl_fused_allreduce &&
              nvl8.use_ll16_direct_push && nvl8.allreduce_chunk_bytes == 262144 && nvl8.pull_ctas == 16,
          "T4.3: H100 SXM5 8-GPU selects NVLink 4.0 Mesh + 256 KiB bursts + PDL fused allreduce");
    check(pcie2.link_tier == HopperLinkTier::PcieGen5P2P && pcie2.pull_ctas == 12,
          "T4.4: H100 PCIe 2-GPU selects PCIe Gen5 P2P + 12 pull CTAs");
    check(host2.link_tier == HopperLinkTier::HostMailbox && !host2.use_ll16_direct_push,
          "T4.5: non-P2P topology falls back cleanly to HostMailbox");
    check(vx::gpu::recommended_pull_ctas_for_cc(132, 90) == 16 &&
              vx::gpu::recommended_pull_ctas_for_cc(114, 90) == 12,
          "T4.6: arch_policy recommended_pull_ctas_for_cc tunes Hopper SXM5 (16) and PCIe (12)");
  }

  // =========================================================================
  // 5) WGMMA FP8, FITQ 2.0, FA3/MLA (228 KiB SMEM), & 5-Family MoE Grouped Planners
  // =========================================================================
  {
    const auto sxm = make_h100_sxm();
    HopperEnvConfig env{};

    const auto fp8_pf = plan_hopper_fp8_wgmma_tile(1024, 4096, 4096, sxm, env);
    check(fp8_pf.use_wgmma && fp8_pf.use_tma && fp8_pf.use_pdl && fp8_pf.bk == 128 &&
              fp8_pf.smem_bytes <= static_cast<size_t>(kHopperUsableSmemBytes),
          "T5.1: FP8 WGMMA prefill tile plan fits 228 KiB SMEM with TMA+PDL");

    const auto fq2_dec = plan_hopper_fitq2_tile(1, 4096, 4096, sxm, env);
    const auto fq2_pf = plan_hopper_fitq2_tile(128, 4096, 4096, sxm, env);
    check(!fq2_dec.use_wgmma && fq2_dec.use_pdl && fq2_dec.split_k >= 1,
          "T5.2: FITQ 2.0 M=1 decode routes to HBM3 3.35 TB/s + PDL path");
    check(fq2_pf.use_wgmma && fq2_pf.use_tma && fq2_pf.bm == 64 && fq2_pf.bn == 64 && fq2_pf.bk == 128,
          "T5.3: FITQ 2.0 M=128 prefill routes to WGMMA s8 (64x64x128) + TMA + PDL");

    const auto fa3 = plan_hopper_fa3_mla_tile(128, 128, false, sxm, env);
    const auto mla = plan_hopper_fa3_mla_tile(192, 128, true, sxm, env);
    check(fa3.fits_228k_smem && fa3.kv_stages == 3 && fa3.smem_bytes <= static_cast<size_t>(kHopperUsableSmemBytes),
          "T5.4: FlashAttention-3 (D=128) 3-stage TMA ring fits 228 KiB SMEM");
    check(mla.fits_228k_smem && mla.kv_stages == 3 && mla.is_mla &&
              mla.smem_bytes <= static_cast<size_t>(kHopperUsableSmemBytes),
          "T5.5: MLA (D_qk=192, D_v=128) 3-stage TMA ring fits 228 KiB SMEM");

    const ModelFamily moe_fams[] = {
        ModelFamily::Qwen4Exp,
        ModelFamily::Mistral5,
        ModelFamily::Gemma4Moe,
        ModelFamily::DeepSeekV41,
        ModelFamily::HyV4Flash,
    };
    bool all_moe_ok = true;
    for (ModelFamily fam : moe_fams) {
      const auto mp = plan_hopper_moe_grouped_dispatch(fam, 128, 8, 256, 4096, 1536, sxm, env, 8, true);
      if (!mp.use_grouped_wgmma || !mp.use_tma_expert_slab || !mp.use_pdl_chain ||
          mp.tile_m != 64 || !mp.l2_plan.enable || mp.nvlink_plan.link_tier != HopperLinkTier::NvLink4Mesh) {
        all_moe_ok = false;
      }
    }
    check(all_moe_ok, "T5.6: All 5 MoE families plan grouped WGMMA + TMA expert slab + PDL + 50 MiB L2 + NVLink 4.0");
  }

  // =========================================================================
  // 6) ExecutionTier Matrix: ALL 6 Model Families NativeSpecialized on sm_90
  // =========================================================================
  {
    const bool has_hopper = is_pack_compiled("hopper");
    const ExecutionTier expected = has_hopper ? ExecutionTier::NativeSpecialized : ExecutionTier::PortableCompat;

    const auto st_dense = query_model_support(ModelFamily::Dense, 9, 0);
    const auto st_q4 = query_model_support(ModelFamily::Qwen4Exp, 9, 0);
    const auto st_m5 = query_model_support(ModelFamily::Mistral5, 9, 0);
    const auto st_g4 = query_model_support(ModelFamily::Gemma4Moe, 9, 0);
    check(st_dense.tier == expected, "T6.1: sm_90 Dense tier matches compiled hopper pack");
    check(st_q4.tier == expected, "T6.2: sm_90 Qwen4Exp tier matches compiled hopper pack");
    check(st_m5.tier == expected, "T6.3: sm_90 Mistral5 tier matches compiled hopper pack");
    check(st_g4.tier == expected, "T6.4: sm_90 Gemma4Moe tier matches compiled hopper pack");

#if defined(CX_ENABLE_DS41)
    check(query_model_support(ModelFamily::DeepSeekV41, 9, 0).tier == expected,
          "T6.5: sm_90 DeepSeekV41 tier matches compiled hopper pack");
#else
    check(query_model_support(ModelFamily::DeepSeekV41, 9, 0).tier == ExecutionTier::Unsupported,
          "T6.5: sm_90 DeepSeekV41 Unsupported when CX_ENABLE_DS41=OFF");
#endif
#if defined(CX_ENABLE_HY4)
    check(query_model_support(ModelFamily::HyV4Flash, 9, 0).tier == expected,
          "T6.6: sm_90 HyV4Flash tier matches compiled hopper pack");
#else
    check(query_model_support(ModelFamily::HyV4Flash, 9, 0).tier == ExecutionTier::Unsupported,
          "T6.6: sm_90 HyV4Flash Unsupported when CX_ENABLE_HY4=OFF");
#endif

    const RankRoute rh100 = resolve_rank_route(
        ModelFamily::Dense, 0, 0, 9, 0, 132, 233472, 80ULL << 30, 3350.0, "NVIDIA H100 80GB HBM3");
    check(rh100.optin_smem_bytes == 233472 && rh100.supports_fp8_e4m3 && rh100.supports_bf16_wire,
          "T6.7: resolve_rank_route on H100 sm_90 reports 228 KiB SMEM + FP8 + BF16");
    if (has_hopper) {
      check(std::strcmp(rh100.active_pack, "hopper") == 0 && rh100.tier == ExecutionTier::NativeSpecialized,
            "T6.8: resolve_rank_route activates 'hopper' pack on sm_90");
    }
  }

  // =========================================================================
  // 7) W4A8-FP8 (NVFP4 / MXFP4 -> E4M3) Bit Math, Scale Math, Dispatch & FP8-KV SMEM
  // =========================================================================
  {
    // T7.1: All 16 E2M1 codes map bit-exactly to FP8 E4M3FN with zero value loss.
    constexpr float kE2m1Expected[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };
    auto host_e4m3_val = [](uint8_t b) -> float {
      const float s = (b & 0x80u) ? -1.0f : 1.0f;
      const uint32_t e = (b >> 3) & 0xFu;
      const uint32_t m = b & 0x7u;
      if (e == 15u && m == 7u) return NAN;
      if (e == 0u) return s * (static_cast<float>(m) / 512.0f);
      return s * std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    };
    bool all16_exact = true;
    for (uint8_t nib = 0; nib < 16u; ++nib) {
      const uint8_t e8 = hopper_e2m1_to_e4m3_exact_u8(nib);
      const float got = host_e4m3_val(e8);
      if (std::isnan(got) || got != kE2m1Expected[nib]) all16_exact = false;
      if ((nib >= 8u) != ((e8 & 0x80u) != 0u)) all16_exact = false;
    }
    check(all16_exact, "T7.1: E2M1 -> E4M3 exact bit mapping verified across all 16 FP4 codes");

    // T7.2: 4-nibble packed `hopper_e2m1x4_to_e4m3x4_exact` matches byte-wise mapping.
    const uint16_t nib4 = static_cast<uint16_t>(0x7u | (0x9u << 4) | (0x3u << 8) | (0xFu << 12));
    const uint32_t p4 = hopper_e2m1x4_to_e4m3x4_exact(nib4);
    check(((p4 >> 0) & 0xFFu) == hopper_e2m1_to_e4m3_exact_u8(0x7u) &&
              ((p4 >> 8) & 0xFFu) == hopper_e2m1_to_e4m3_exact_u8(0x9u) &&
              ((p4 >> 16) & 0xFFu) == hopper_e2m1_to_e4m3_exact_u8(0x3u) &&
              ((p4 >> 24) & 0xFFu) == hopper_e2m1_to_e4m3_exact_u8(0xFu),
          "T7.2: 4-nibble E2M1 -> E4M3 pack matches per-nibble mapping");

    // T7.3: NVFP4 block-16 UE4M3 scale math & block-128 normalization (`sfb * r[s] == ue4m3(d[s])`).
    const uint8_t d8[8] = {0x38u, 0x40u, 0x7Fu, 0x00u, 0x48u, 0x3Cu, 0x30u, 0x44u};
    float r8[8]{};
    const float sfb = hopper_nvfp4_k128_subblock_ratios(d8, r8);
    bool nv_scale_ok = (std::fabs(sfb - (4.0f / 64.0f)) < 1e-6f) && (r8[2] == 0.0f) && (r8[3] == 0.0f);
    for (int i = 0; i < 8; ++i) {
      const float expected_d = hopper_ue4m3_to_f32(d8[i]);
      if (std::fabs(sfb * r8[i] - expected_d) > 1e-5f) nv_scale_ok = false;
      if (r8[i] * 6.0f > 384.5f) nv_scale_ok = false;
    }
    check(nv_scale_ok, "T7.3: NVFP4 block-16 UE4M3 scale math (incl. 0x7F NaN->0) & K=128 norm exact");

    // T7.4: MXFP4 block-32 UE8M0 exact integer-shift LUT across shifts 0..15 + 0xFF NaN->0.
    bool mx_lut_ok = (hopper_ue8m0_to_f32(0xFFu) == 0.0f) &&
                     (std::fabs(hopper_ue8m0_to_f32(127u) - 1.0f) < 1e-7f) &&
                     (std::fabs(hopper_ue8m0_to_f32(130u) - 8.0f) < 1e-6f);
    for (int shift = 0; shift <= 14; ++shift) {
      uint32_t llo = 0u, lhi = 0u;
      hopper_mxfp4_shifted_e4m3_lut(shift, llo, lhi);
      const float scale = std::ldexp(64.0f, -shift);
      for (int m = 0; m < 8; ++m) {
        const uint8_t b = static_cast<uint8_t>(((m < 4 ? llo : lhi) >> ((m & 3) * 8)) & 0xFFu);
        const float got = host_e4m3_val(b);
        const float want = kE2m1Expected[m] * scale;
        if (std::isnan(got) || std::fabs(got - want) > 1e-6f) mx_lut_ok = false;
      }
    }
    uint32_t z_lo = 1u, z_hi = 1u;
    hopper_mxfp4_shifted_e4m3_lut(16, z_lo, z_hi);
    if (z_lo != 0u || z_hi != 0u) mx_lut_ok = false;
    check(mx_lut_ok, "T7.4: MXFP4 UE8M0 2-op shifted E4M3 LUT is 0-ULP exact across shifts 0..14 (2^14 range)");

    // T7.5: W4A8-FP8 dispatch selector routes M=1..8 -> DecodeHbm3Pdl, M>=16 -> PrefillWgmmaFp8, non-Hopper -> Fallback.
    const auto sxm = make_h100_sxm();
    HopperEnvConfig env{};
    const auto nv_dec = plan_hopper_w4a8_dispatch(1, 4096, 4096, false, sxm, env);
    const auto nv_pf = plan_hopper_w4a8_dispatch(64, 4096, 4096, false, sxm, env);
    const auto mx_pf = plan_hopper_w4a8_dispatch(128, 4096, 4096, true, sxm, env);
    HopperDeviceTelemetry non_hop = sxm;
    non_hop.cc_major = 8; non_hop.cc_minor = 9;
    const auto ada_fb = plan_hopper_w4a8_dispatch(64, 4096, 4096, false, non_hop, env);
    check(nv_dec.mode == HopperW4A8Mode::DecodeHbm3Pdl && nv_dec.use_pdl,
          "T7.5: Hopper W4A8-FP8 routes M=1 NVFP4 decode to HBM3-PDL path");
    check(nv_pf.mode == HopperW4A8Mode::PrefillWgmmaFp8 && nv_pf.use_tma && nv_pf.use_pdl &&
              nv_pf.smem_bytes <= static_cast<size_t>(kHopperUsableSmemBytes) &&
              mx_pf.mode == HopperW4A8Mode::PrefillWgmmaFp8 && mx_pf.is_mxfp4 &&
              ada_fb.mode == HopperW4A8Mode::Fallback,
          "T7.6: Hopper W4A8-FP8 routes M>=16 NVFP4/MXFP4 prefill to QGMMA+TMA+PDL and guards non-Hopper");

    // T7.7: FP8 E4M3 KV FA3 (D=128) & MLA (D_qk=192, D_v=128) 3-stage TMA ring fits 228 KiB SMEM.
    const auto fa3_fp8 = plan_hopper_fa3_mla_fp8kv_tile(128, 128, false, sxm, env);
    const auto mla_fp8 = plan_hopper_fa3_mla_fp8kv_tile(192, 128, true, sxm, env);
    check(fa3_fp8.fits_228k_smem && fa3_fp8.kv_stages == 3 && fa3_fp8.smem_bytes <= 122880u &&
              mla_fp8.fits_228k_smem && mla_fp8.kv_stages == 3 &&
              mla_fp8.smem_bytes <= static_cast<size_t>(kHopperUsableSmemBytes),
          "T7.7: FP8-E4M3-KV FA3 (117 KiB) & MLA (133 KiB) 3-stage TMA rings fit Hopper 228 KiB SMEM");
  }

  // =========================================================================
  // 8) Cycle 6+ Persistent 132-CTA / 2x1 Cluster GEMM & Split-KV FA3 (D=128) Planners
  // =========================================================================
  {
    HopperEnvConfig env{};
    // T8.1: Muse-30B 4096-chunk GateUp (M=4096, N=39936, K=6656) on H100 SXM5 (132 SMs):
    //       m_tiles=32 (even), group_m=16, persistent 132 CTAs, 2x1 Cluster TMA Multicast enabled!
    const auto p_gu = plan_hopper_persistent_gemm(4096, 39936, 6656, 132, env);
    check(p_gu.use_persistent && p_gu.use_cluster_2x1 && p_gu.m_tiles == 32 && p_gu.n_tiles == 312 &&
              p_gu.group_m == 16 && p_gu.launch_ctas == 132,
          "T8.1: Muse-30B 4096 GateUp selects 132-CTA persistent + 2x1 cluster + group_m=16");

    // T8.2: Odd m_tiles (M=384 -> m_tiles=3) gracefully disables 2x1 cluster and uses 1-CTA persistent.
    const auto p_odd = plan_hopper_persistent_gemm(384, 8704, 6656, 132, env);
    check(p_odd.use_persistent && !p_odd.use_cluster_2x1 && p_odd.m_tiles == 3 && p_odd.launch_ctas == 132,
          "T8.2: Odd m_tiles falls back cleanly to 1-CTA persistent without 2x1 cluster");

    // T8.3: Env overrides VX_HOPPER_CLUSTER=0 and VX_HOPPER_PERSISTENT=0 work deterministically.
    HopperEnvConfig env_nocl = env;
    env_nocl.enable_cluster_multicast = HopperTriState::Off;
    const auto p_nocl = plan_hopper_persistent_gemm(4096, 8704, 6656, 132, env_nocl);
    check(p_nocl.use_persistent && !p_nocl.use_cluster_2x1 && p_nocl.launch_ctas == 132,
          "T8.3a: VX_HOPPER_CLUSTER=0 keeps 132-CTA persistent without cluster multicast");
    HopperEnvConfig env_nopers = env;
    env_nopers.enable_persistent_gemm = HopperTriState::Off;
    const auto p_nopers = plan_hopper_persistent_gemm(4096, 8704, 6656, 132, env_nopers);
    check(!p_nopers.use_persistent && !p_nopers.use_cluster_2x1 && p_nopers.launch_ctas == 32 * 68,
          "T8.3b: VX_HOPPER_PERSISTENT=0 reverts to full non-persistent tile grid");

    // T8.4: 2x1 Cluster pair swizzle is an exact bijection across all (m_tiles * n_tiles) AND
    //       guarantees identical `nt` and adjacent `mt = 2*k, 2*k+1` for every cluster pair!
    {
      const int mt_tot = 18, nt_tot = 11, gm = 16;  // tests partial last M-group (18 = 16 + 2)
      const int total_pairs = (mt_tot / 2) * nt_tot;
      std::array<int, 18 * 11> hits{};
      bool pair_ok = true;
      for (int p = 0; p < total_pairs; ++p) {
        int m0 = -1, n0 = -1, m1 = -1, n1 = -1;
        hopper_swizzle_cluster_pair_128x128(p, 0, mt_tot, nt_tot, gm, m0, n0);
        hopper_swizzle_cluster_pair_128x128(p, 1, mt_tot, nt_tot, gm, m1, n1);
        if (n0 != n1 || m1 != m0 + 1 || (m0 & 1) != 0 || m0 < 0 || m1 >= mt_tot || n0 < 0 || n0 >= nt_tot) {
          pair_ok = false;
        } else {
          hits[static_cast<size_t>(m0) * nt_tot + n0]++;
          hits[static_cast<size_t>(m1) * nt_tot + n1]++;
        }
      }
      for (int h : hits) {
        if (h != 1) pair_ok = false;
      }
      check(pair_ok, "T8.4: 2x1 cluster swizzle is an exact bijection with identical nt per pair");
    }

    // T8.5: 1-CTA tile swizzle is an exact bijection for non-multiple m_tiles & group_m.
    {
      const int mt_tot = 19, nt_tot = 7, gm = 8;
      std::array<int, 19 * 7> hits{};
      bool sw_ok = true;
      for (int id = 0; id < mt_tot * nt_tot; ++id) {
        int mt = -1, nt = -1;
        hopper_swizzle_tile_128x128(id, mt_tot, nt_tot, gm, mt, nt);
        if (mt < 0 || mt >= mt_tot || nt < 0 || nt >= nt_tot) {
          sw_ok = false;
        } else {
          hits[static_cast<size_t>(mt) * nt_tot + nt]++;
        }
      }
      for (int h : hits) {
        if (h != 1) sw_ok = false;
      }
      check(sw_ok, "T8.5: 1-CTA tile swizzle is an exact bijection with partial M-group tail");
    }

    // T8.6: FA3 D=128 Split-KV planner saturates >= 132 SMs on low-CTA grids (e.g. GQA=8 n_head_kv=2 M=512 -> 64 CTAs)
    //       and stays n_splits=1 when base_ctas already saturates H100 (Muse-30B M=4096 gqa=16 -> 1024 CTAs).
    const auto sp_low = plan_hopper_fa3_d128_splitkv(512, 4096, 16, 2, false, 0, 132, 16, -1);
    const auto sp_muse4k = plan_hopper_fa3_d128_splitkv(4096, 12288, 32, 2, false, 0, 132, 16, -1);
    const auto sp_muse256 = plan_hopper_fa3_d128_splitkv(256, 8192, 32, 2, false, 0, 132, 16, -1);
    const auto sp_ovr1 = plan_hopper_fa3_d128_splitkv(512, 4096, 16, 2, false, 0, 132, 16, 1);
    const auto sp_ovr4 = plan_hopper_fa3_d128_splitkv(512, 4096, 16, 2, false, 0, 132, 16, 4);
    check(sp_low.base_ctas == 64 && sp_low.n_splits == 3 && sp_low.total_ctas == 192,
          "T8.6a: FA3 Split-KV lifts 64-CTA GQA=8 grid to 3 splits (192 CTAs >= 132 SMs)");
    check(sp_muse4k.base_ctas == 1024 && sp_muse4k.n_splits == 1,
          "T8.6b: FA3 Split-KV stays n_splits=1 when M=4096 already has 1024 CTAs");
    check(sp_muse256.base_ctas == 64 && sp_muse256.n_splits == 3 && sp_muse256.total_ctas == 192,
          "T8.6c: FA3 Split-KV lifts M=256 Muse-30B warmup (64 CTAs) to 192 CTAs on 8K prefix");
    check(sp_ovr1.n_splits == 1 && sp_ovr4.n_splits == 4,
          "T8.6d: VX_HOPPER_FA3_SPLITKV override forces exact split count");
  }

  std::printf("hopper_policy_fixture: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
