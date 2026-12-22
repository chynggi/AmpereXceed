# AmpereXceed (`sm_80` + `sm_86`) Optimization Pack & Extension Guide

**AmpereXceed** is a dedicated **NVIDIA Ampere (`sm_80` GA100 + `sm_86` GA10x)** inference engine for **`qwen4exp`-family MoE models** (**Qwen3.8-Flash-Next** and **Qwen4-35B-A3B**).

- **Target Hardware**: **NVIDIA A100 (40/80 GB PCIe & SXM4)**, **Fully-Unlocked NVIDIA CMP 170HX (64/80 GB HBM2e)**, and **Consumer/Workstation RTX 30-Series / A40 / A6000**.
- **Platform & Core Features**: **Linux `x86_64`** with **CUDA 12.9 or CUDA 13.x**, first-class **FITQ-128** quantization, and **Co-Located DMTP** speculative decoding.

Ampere-specific defaults and kernels live under `cmake/fork_default.cmake`, `src/arch/ampere/`, and `profiles/ampere/` so upstream `CUDAXceed` updates merge cleanly:

```text
AmpereXceed (sm_80;sm_86 · cmake/fork_default.cmake -> CX_ARCH_PACK=ampere, CX_CUDA_ARCH=80-real;86-real)
 ├── src/arch/ampere/
 │    ├── arch_pack.cmake        — Ampere pack sources & sm_80/sm_86 build wiring
 │    ├── arch_decode_hooks.cuh  — Thin wrapper including hc_tc_ampere.cuh
 │    ├── hc_tc_ampere.cuh       — Native BF16 m16n8k16 2-limb router (SM-dynamic Split-K) & fused_rp_on()
 │    ├── arch_tc2_table.cuh     — Static per-shape Ampere decode TC2 table (runtime cold-L2 autotune + H=2048 mapping)
 │    ├── arch_pf_gemm_hook.cuh  — Zero-shuffle m16n8k16 T64/Dynamic-NB S4 prefill (FITQ-128 + 15 GGML formats, 2-stage cp.async)
 │    └── arch_registry_hook.cpp — Ampere arch-pack identity (pack_name() -> "ampere") & sm_80 Exact certifications
 ├── profiles/ampere/
 │    └── README.md              — A100 & CMP 170HX roofline profiles
 └── scripts/
      └── ampere_cloud_run.sh    — One-command RTX 3060 pre-validation & Vast.ai A100 verification harness
```

## Engineering Rules for GA100 (`sm_80`) Kernel Changes

1. **Dynamic SM-Count Wave Sizing (`70` / `108` / `120–128` SMs)**:
   - Never hardcode `80`-SM Volta CTA counts (`160` / `240`).
   - Always size persistent and split-K grids from `vx::arch::ampere::device_sm_count()`.
   - This prevents wave-2 tail cliffs across SW-unlocked CMP 170HX (`70` SMs), A100 (`108` SMs), and VFI full-unlocked CMP 170HX (`120–128` SMs).

2. **Exploit GA100 Hardware Advantages (`sm_80` vs `sm_86`)**:
   - **Full-rate 3rd-gen Tensor Cores**:
     - `mma.m16n8k16` FP16/**BF16** (`312 TFLOPS`, no consumer FP16-FP32 halving).
     - `mma.m16n8k32` INT8 (`s8×s8` & `u8×s8`, `624 TOPS` — maps directly onto FITQ-128 unsigned codes).
   - **164 KB SMEM/SM & 3-stage `cp.async.cg.16B`**:
     - Template `STAGES=2|3` so `STAGES=2` pre-validates cleanly on local RTX 3060 (`sm_86`, `100 KB` SMEM) while GA100 runs `STAGES=3`.
   - **40 MB L2 Cache (`30 MB` max persist)**:
     - Keep L2 persistence windows strictly bounded (`<= 20 MB` high-reuse tensors) and ABBA-verified on physical A100.

3. **Zero-Spill & Verification Gate**:
   - **Compiler & Register Hygiene**: Hot kernels must compile with `STACK:0` / `LOCAL:0` under `-Xptxas=-v` and zero warnings under `-DVX_WERROR=ON`.
   - **Runtime Parity Gates**: `CTest 9/9 PASS`, `vx gpu-kcheck` `0 failures`, `vx-prefill pf-kcheck` `0 failures`, and `--mode reproducible --check-invariance` `0 mismatches`.

## Build Commands

```bash
# Default AmpereXceed release build (GA100 sm_80 + Consumer/Workstation sm_86)
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j

# Fast GA100-only cloud build (A100 / CMP 170HX)
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# Host-only build for CTest / vx sim / vx inspect / vx plan --cards (no CUDA required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```
