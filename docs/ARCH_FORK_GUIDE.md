# CUDAXceed Multi-Architecture Pack & Hub-and-Spoke Fork Guide

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.ko.md">한국어</a> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.0** unifies all NVIDIA GPU generations (`sm_61` Pascal portable compatibility + **6 native specialized architectures**: `Volta sm_70`, `Turing sm_75`, `Ampere sm_80/86`, `Ada sm_89`, **`Hopper sm_90a`**, `Blackwell sm_100a/103a/120a/121a`) and all LLM/VLM model families (MoE/Hybrid + Universal Dense/VLM) into one canonical upstream codebase (Single Source of Truth, SSOT).

All **12** specialized derivative forks stay conflict-free and lightweight:
- **6 Full MoE + Dense Forks**: `VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, **`HopperXceed`**, `BlackwellXceed`
- **6 Lean Standalone Dense/VLM Forks**: `VoltaXceed-Dense` (`vxd`), `TuringXceed-Dense` (`txd`), `AmpereXceed-Dense` (`axd`), `AdaXceed-Dense` (`adx`), **`HopperXceed-Dense` (`hxd`)**, `BlackwellXceed-Dense` (`bxd`)

---

## 1. Two-Axis Build Topology (`CX_ARCH_PACKS` × `CX_MODEL_SCOPE`)

[`cmake/arch_pack.cmake`](../cmake/arch_pack.cmake) parameterizes every build along two orthogonal axes without modifying `CMakeLists.txt` or core `vx::` namespaces:

1. **Hardware Axis (`CX_ARCH_PACKS`)**:
   - **`all`** *(upstream default)*: Compiles all installed packs (`volta`, `turing`, `ampere`, `ada`, `hopper`, `blackwell`, `portable`) whose target SMs are supported by the active `VX_CUDA_ARCH` / `nvcc` version:
     - **CUDA 12.8 / 12.9**: `sm_61..sm_121a` (including Volta `sm_70`, Turing `sm_75`, Hopper `sm_90a`, Blackwell `sm_100a/103a/120a/121a`) compile together.
     - **CUDA 13.0+**: CMake skips `src/arch/volta/*.cu` when `sm_70` is absent from `nvcc --list-gpu-code`, compiling `sm_75..sm_121a` cleanly.
   - **Explicit list** (e.g. `"volta;portable"`, `"turing;portable"`, `"ampere;portable"`, `"ada;ampere;portable"`, `"hopper;ampere;portable"`, `"blackwell;ampere;portable"`): Compiles only the requested packs plus the mandatory `portable` fallback.

2. **Model Scope Axis (`CX_MODEL_SCOPE`)**:
   - **`all`** *(upstream & `*Xceed` default)*: Builds MoE/Hybrid (`qwen4exp`, `mistral5`, `gemma4`, `ds41`, `hy4`) + Universal Dense/VLM (`src/dense/`).
   - **`dense`** *(`*Xceed-Dense` lightweight fork default)*:
     - Excludes all MoE translation units and MoE host/CUDA libraries from the build graph.
     - Produces a compact `vx` binary plus the fork's compatibility alias (`vxd`, `txd`, `axd`, `adx`, `hxd`, or `bxd` via `CX_COMPAT_BIN_ALIAS`).
   - **`moe`**: Builds MoE/Hybrid families without Universal Dense (`src/dense/`).

---

## 2. Directory Layout & Runtime Multi-Pack Dispatch

Multiple architecture packs link into the **same binary** and dispatch at runtime by detected per-GPU `compute_capability` (with zero global static CUDA caches, enforced by `vx-no-global-cuda-static`):

```text
CUDAXceed (Upstream Hub · canonical binary: vx)
 ├── cmake/arch_pack.cmake             — Multi-pack & CX_MODEL_SCOPE resolver + fork/profile.cmake loader
 ├── scripts/export_fork.py            — Deterministic 12-target SSOT exporter (6 MoE + 6 lean Dense)
 ├── fork/
 │    ├── profile.cmake                — (Optional, committed ONLY in derivative MoE forks; absent in upstream)
 │    └── profiles/                    — All 12 reference profiles (-DCX_FORK_PROFILE=<name>)
 │         ├── voltaxceed.cmake
 │         ├── turingxceed.cmake
 │         ├── amperexceed.cmake
 │         ├── adaxceed.cmake
 │         ├── hopperxceed.cmake
 │         ├── blackwellxceed.cmake
 │         ├── voltaxceed-dense.cmake
 │         ├── turingxceed-dense.cmake
 │         ├── amperexceed-dense.cmake
 │         ├── adaxceed-dense.cmake
 │         ├── hopperxceed-dense.cmake
 │         └── blackwellxceed-dense.cmake
 ├── src/arch/
 │    ├── execution_tier.h             — Canonical Architecture x Model support matrix (vx arch-matrix)
 │    ├── arch_hooks.h                 — Multi-pack registry & runtime SM dispatch contracts
 │    ├── arch_registry_dispatch.cpp   — Aggregates active packs in priority order -> portable fallback
 │    ├── volta/                       — sm_70 HMMA.884, VTQ 1.0 (64..69), FITQ 2.0, Asymmetric TP+EP (70-real per-TU)
 │    ├── turing/                      — sm_75 TuringQ TQ4 IMMA.8832 (bit-sliced W4A8/W4A4), IMMA.8816, HMMA.1688 (64 KiB SMEM)
 │    ├── ampere/                      — sm_80/86 m16n8k16 & m16n8k32 IMMA, cp.async, FITQ 2.0 / FITQ-128 / FITQ 1.0
 │    ├── ada/                         — sm_89 Ada-Dual-8: AdaPair-S8 IMMA, full-rate FP8 E4M3/128, Adaptive L2
 │    ├── hopper/                      — sm_90a WGMMA (FP8/INT8/FP16), TMA, 228 KiB FA3/MLA, W4A8-FP8, PDL, 50 MiB L2
 │    ├── blackwell/                   — sm_100a/103a tcgen05/TMEM (227 KiB) & sm_120a/121a mxf4nvf4, MXFP8 0x7F 2x, TMA Reduce-Add
 │    └── portable/                    — Universal CUDA fallback pack guaranteeing Portable Compat on sm_61..sm_121a
 ├── src/dense/                        — Universal Dense/VLM engine (all 6 *-Dense engines unified, FITQ 2.0 + FITQ 1.0 + VTQ)
 ├── src/ds41/                         — Cross-OS / cross-SM DeepSeek-V4.1 CED MoE + Engram + DSpark engine
 └── src/hy4/                          — Cross-SM Hy4.1-flash Hybrid Gated-MLA (DSA+SWA) + LatentMoE + Engram + DFly2.1
```

---

## 3. Deterministic 12-Fork SSOT Export (`scripts/export_fork.py`)

`scripts/export_fork.py` exports all 12 specialized repositories deterministically from `CUDAXceed` while preserving each fork's `.git/`, `README*.md` (all 4 languages), `CHANGELOG.md`, `docs/`, and `assets/`:

```bash
# Export all 12 forks (6 MoE + 6 lean Dense) into an existing fan-out directory
python scripts/export_fork.py --target all --dest-root /path/to/fanout --sync-existing

# Export a single fork (e.g., HopperXceed or lean HopperXceed-Dense)
python scripts/export_fork.py --target hopperxceed --dest /path/to/fanout/HopperXceed --sync-existing
python scripts/export_fork.py --target hopperxceed-dense --dest /path/to/fanout/HopperXceed-Dense --sync-existing
```

- **Full MoE + Dense Forks** (`voltaxceed`, `turingxceed`, `amperexceed`, `adaxceed`, `hopperxceed`, `blackwellxceed`): Sync the managed source/build/test/script/profile trees, activate `fork/profile.cmake`, sync `LICENSE` + `THIRD_PARTY_NOTICES.md`, and render `.github/workflows/ci.yml` with the fork's brand slug.
- **Lean Standalone Dense/VLM Forks** (`voltaxceed-dense`, `turingxceed-dense`, `amperexceed-dense`, `adaxceed-dense`, `hopperxceed-dense`, `blackwellxceed-dense`): Export `src/dense/*` -> `src/*` plus the exact shared core closure (zero MoE dead weight), standalone `CMakeLists.txt` v1.1.0 (`vxd`/`txd`/`axd`/`adx`/`hxd`/`bxd` + `vx` alias), `LICENSE` + `THIRD_PARTY_NOTICES.md`, zero-spill `ptxas` audit gate, and unified GitHub Actions CI.

---

## 4. Zero-Conflict Fork ↔ Upstream Workflow

1. **In a Specialized Fork** (e.g., `VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed`, or `*-Dense`):
   - Make architecture-specific kernel changes inside `src/arch/<pack>/` (or `src/dense/` for Dense/VLM features).
   - Guard SM-specific inline PTX behind `#if __CUDA_ARCH__ == ...` (or feature macros) so multi-arch fat binaries assemble cleanly on every SM.

2. **Verification Gate Before Merging Back to `CUDAXceed`**:
   - **Host build & full unit test suite (including `vx-export-fork-selftest` across all 12 targets, `vx-hopper-policy-fixture`, `vx-silicon-atlas-policy-fixture`, `vx-blackwell-wave4-policy-fixture`, and `vx-plan-fixture` PASS 27)**:

     ```bash
     cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DVX_CUDA=OFF -DVX_WERROR=ON
     cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
     ```

   - **Multi-arch CUDA build (`-DVX_WERROR=ON`, Linux 7-arch `70;75;80;86;89;90a;120a` + Windows MSVC `/W4 /WX`)**: Zero register spills on hot kernels (`audit_ptxas_spills.py` + build-time `vx-kernel-stack-ratchet`), `<= 64 KiB` static SMEM cap (dynamic SMEM opt-in for `sm_80/90a/100a/103a`), `vx gpu-kcheck --synthetic` (`0 failures`), and `vx dense kcheck` (`0 failures`).
   - **Full-TDP physical benchmarks**:
     - Run standardized `sparkDash` (EN) + `sparkDash-KO` (`vx-prefill` 4K/16K/32K + Best-of-3 decode/speculative `T=0.0` & `T=0.7`).
     - Report throughput alongside `E[τ]`, lossless verification (`--no-relax`), and physical roofline headroom (`<2%` convergence, `CUPTI dropped=0`).

3. **Promote in Support Matrix**:
   - Once verified, update [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) and all 4 language READMEs (`README.md`, `README.ko.md`, `README.zh-CN.md`, `README.ja.md`).
   - Promote the `(ModelFamily, Architecture)` cell from `PortableCompat` (`✅`) to `NativeSpecialized` (`⭐`) and merge cleanly into `CUDAXceed`.

---

## 5. Per-Architecture Engineering Notes

- **Volta (`sm_70` — Tesla V100 16/32 GB, Titan V)**:
  - Requires CUDA 12.8–12.9 for offline `sm_70` SASS compilation.
  - Uses 1st-gen `mma.sync.aligned.m8n8k4` FP16 Tensor Cores (`HMMA.884`) and `VTQ 1.0` (`64..69`) Quadpair layouts without `cp.async` or `ldmatrix`.
- **Turing (`sm_75` — Quadro RTX 6000/8000, Titan RTX, RTX 2080 Ti, Tesla T4)**:
  - Strictly respects Turing's `64 KiB` max shared memory per SM (zero kernels exceeding `64 KiB` SMEM) without `cp.async`.
  - Exploits Turing's dedicated sub-byte Tensor Core ISA: **TuringQ (`TQ4`)** bit-sliced `W4A8`/`W4A4` via `mma.sync.aligned.m8n8k32.row.col.s32.s4.{s4,u4}.s32` (`IMMA.8832`), plus `IMMA.8816` (`INT8`) and `HMMA.1688` (`FP16`) with `0 B` spills.
- **Ampere (`sm_80` GA100 A100 / CMP 170HX & `sm_86` RTX 30-Series / A40 / A6000)**:
  - Sizes persistent/Split-K waves dynamically from detected SM count (`70` / `82` / `108` / `120–128` SMs).
  - Exploits `mma.m16n8k16` FP16/BF16, `mma.m16n8k32` INT8 (`u8×s8` for unsigned FITQ rings), `m16n8k64` INT4 TC prefill, and `STAGES=2|3` `cp.async.cg.16B` (`<= 100 KB` SMEM on `sm_86`, up to `164 KB` on `sm_80`).
- **Ada Lovelace (`sm_89` — RTX 4060–4090, L40S, RTX 6000 Ada)**:
  - Zero card-name hardcoding: dynamically probes SM count, L2 cache (`24–96 MB`), max persisting L2 budget, WDDM/TCC mode, and live `FP8 f32/f16` MMA cycle ratio (`>= 1.35` -> `F16Block128` 2× full-rate GeForce path; `< 1.35` -> `F32Direct` datacenter path).
  - Combines `AdaPair-S8` Direct-IMMA (`VTQ` decode / short-batch) with 3-stage `cp.async` `FP8 E4M3/128` QMMA (`NVFP4` / `MXFP8` / long `VTQ` prefill) and `PRMT + cvt.rn.f16x2.e4m3x2` hardware E2M1 dequantization.
- **Hopper (`sm_90a` — H100 SXM5/PCIe/NVL, H200 SXM/NVL, GH200)**:
  - Native `src/arch/hopper/` pack delivering `wgmma.mma_async` (FP8/INT8/FP16), TMA 2D async bulk transfers (`dlopen` driver entry point — zero `libcuda.so` link dep), 228 KiB dynamic SMEM FlashAttention-3 / MLA (`STL=0`), native `W4A8-FP8` (`NVFP4`/`MXFP4` -> E4M3 WGMMA), Programmatic Dependent Launch (`griddepcontrol`), 1D TMA Reduce-Add Split-K, and 50 MiB L2 persistence planning (`VX_HOPPER_*`).
  - Full-TDP H100 80GB SXM5 verified through Cycle 5 (`CUPTI dropped=0`, `0 B` spills) across FITQ 2.0 Dense, NVFP4-SP, Qwen4-35B + lossless DFlash2, and 100%-VRAM NemoChonk-Nano-95B MXFP4.
- **Blackwell (`sm_100a` B200 & `sm_103a` B300 Ultra vs `sm_120a` RTX 50-Series / PRO 6000 & `sm_121a` DGX Spark ARM64 UMA)**:
  - **Architecture Split (Datacenter vs Consumer/Workstation)**:
    - **Datacenter `sm_100a` (B200) & `sm_103a` (B300 Ultra)**: Uses 5th-gen `tcgen05`/TMEM kernels (`src/arch/blackwell/bw_datacenter_policy.h`, `bw_tcgen05_sm100.{cuh,h,cu}`), `227 KiB` opt-in SMEM per SM, 2-warpgroup `LDTM`, UTCCP scale-factor layout, Cluster Launch Control (`VX_BW_CLC`), `2× MUFU.EX2`, and `sm_103a` `K=96` FP4 MMA (`VX_BW_ULTRA_K96`, CUDA 12.9+ / PTX ISA 8.8+; CUDA 12.8 PTX ISA 8.7 `.scale_vec::4X`/`.2X` guarded cleanly).
    - **Consumer / Workstation `sm_120a` (RTX 50 / PRO 6000) & `sm_121a` (DGX Spark ARM64 UMA)**: Uses `99 KiB` SMEM cap and `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4` / `kind::mxf8f6f4` with dynamic `<30 us` `acc_f32_halved` probing, unit-scale UE8M0 (`0x7F7F7F7F`) `MXFP8` `2.00×` throughput recovery (`BXD_MXFP8_NATIVE`), FP6 `0.50×` boundary gating, and hardware 1D TMA Reduce-Add Split-K (`VX_BW_TMA_REDUCE_ADD`).
- **FITQ 2.0 Quantization (Shipped in `v1.1.0`)**:
  - Dedicated **`FITQ 2.0`** (`Container v2`, 15-code trellis, Block-128 A8 activations, Dense + MoE + CPU AVX2 hybrid offload, companion quantizer [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) is now shipped across `CUDAXceed` and all 12 forks with `0 B` spills across `sm_70..sm_120a`.
