// SPDX-License-Identifier: MIT
#include "arch/arch_hooks.h"
#include "kern/dense_register.h"
#include "kern/expert_lane_layout.h"
#include "kern/registry.h"

namespace vx::arch {

void register_hopper_pack_entries(vx::kern::Registry& reg) {
  using namespace vx::kern;
  // Hopper sm_90a (H100 SXM5/PCIe/NVL, H200, GH200):
  // Register native WGMMA (FP8 E4M3 / INT8 FITQ 2.0 / FP16 FA3+MLA), TMA 2D, and PDL entries.
  constexpr int kPfRmax = 1 << 24;
  CardMatch sm90_only{};
  sm90_only.cc_major = 9;
  sm90_only.cc_minor = 0;
  sm90_only.min_cc = 90;
  sm90_only.max_cc = 90;

  const Origin hopper_wgmma_origin{
      "HopperXceed sm_90a native FITQ 2.0 wgmma.s8 + NVFP4/MXFP4 W4A8-FP8 wgmma.e4m3 + Block-FP8/FP8-KV + TMA 2D + PDL",
      "src/arch/hopper/hopper_kernels.cu, hopper_wgmma.cuh, hopper_tma.cuh, hopper_pdl.cuh, hopper_fp8_sm90.cuh, hopper_fitq2_sm90.cuh, hopper_nvfp4_e4m3_sm90.cuh",
      "",
      "MIT (HopperXceed)",
      "original"};
  const Verdict hopper_verdict{
      Precision::Lossy, 1, kPfRmax, 0.0002, 0.0, false,
      "Hopper sm_90a warp-specialized WGMMA + TMA 2D + PDL (228 KiB SMEM, 50 MiB L2 Persistence, 0 B spills)",
      "sm_90a SASS (GMMA/UTMALDG/GRIDDEPCONTROL) & kcheck synthetic parity", 1.0, 0.0};

  auto add_hopper_entry = [&](const char* op, const char* impl, uint32_t fmt, bool default_only,
                              Lossy lossy, const char* feat) {
    Entry e;
    e.op = op;
    e.impl = impl;
    e.format = fmt;
    e.r_min = 1;
    e.r_max = kPfRmax;
    e.card = sm90_only;
    e.batch_invariant = false;
    e.default_mode_only = default_only;
    e.lossy = lossy;
    e.feature = feat;
    e.kcheck_compat = true;
    e.model = Cost{1.5, 0.0, 0.0, false, "model: sm_90a WGMMA + TMA + PDL"};
    e.origin = hopper_wgmma_origin;
    e.verdicts.push_back(hopper_verdict);
    reg.add(std::move(e));
  };

  // Native Hopper sm_90a FP8 E4M3, W4A8-FP8 (NVFP4/MXFP4), FP8-KV FA3/MLA, & single-limb pf_hi specialization.
  add_hopper_entry("pf_gemm_hi", "hopper_fp8_wgmma_sm90a", static_cast<uint32_t>(vx::GgmlType::MXFP8),
                   true, Lossy::DefaultOn, "pf_hi");
  add_hopper_entry("pf_gemm_hi", "hopper_nvfp4_w4a8_wgmma_sm90a", static_cast<uint32_t>(T_GGML_NVFP4),
                   true, Lossy::DefaultOn, "pf_hi");
  add_hopper_entry("pf_gemm_hi", "hopper_mxfp4_w4a8_wgmma_sm90a", static_cast<uint32_t>(T_MXFP4),
                   true, Lossy::DefaultOn, "pf_hi");
  add_hopper_entry("pf_gemm_hi", "hopper_fa3_mla_wgmma_sm90a", static_cast<uint32_t>(T_F16),
                   true, Lossy::DefaultOn, "pf_hi");
  add_hopper_entry("pf_gemm_hi", "hopper_fa3_mla_fp8kv_wgmma_sm90a", static_cast<uint32_t>(vx::GgmlType::MXFP8),
                   true, Lossy::DefaultOn, "pf_hi");

  const int fmts[] = {
      T_F32, T_BF16, T_Q8_0, T_IQ4_NL, T_Q2_0, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K,
      T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_MXFP4, T_NVFP4, T_NVFP3,
      T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_1, T_GGML_NVFP4, T_Q1_0, T_Q2_K, T_Q3_K,
      T_Q8_K, T_IQ1_S, T_IQ1_M, T_TQ1_0, T_TQ2_0,
      T_FITQ_T2, T_FITQ_T2P5, T_FITQ_T3, T_FITQ_T3P5, T_FITQ_T4, T_FITQ_T5,
      T_VTQ_T2, T_VTQ_T2P5, T_VTQ_T3, T_VTQ_T3P5, T_VTQ_T4, T_VTQ_T5,
      static_cast<int>(lane::kIQ3_XXS_L4), static_cast<int>(lane::kIQ3_S_L4), static_cast<int>(lane::kIQ2_S_L4),
      static_cast<int>(lane::kNL3_32), static_cast<int>(lane::kNL3_16), static_cast<int>(lane::kNL3_8),
      static_cast<int>(lane::kNL4_32), static_cast<int>(lane::kNL4_16)};
  for (int t : fmts) {
    add_hopper_entry("pf_gemm_hi", "s4_sm90a", static_cast<uint32_t>(t), true, Lossy::DefaultOn, "pf_hi");
  }
}

}  // namespace vx::arch
