# AmpereXceed

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#scope--hardware-targets"><img src="https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg" alt="Target: NVIDIA Ampere sm_80 + sm_86" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg" alt="CUDA 12.9 | 13.x" /></a>
  <a href="#verified-hardware-benchmarks"><img src="https://img.shields.io/badge/Verified-A100%20%2B%20RTX%203090%20%2B%20RTX%203060-0D9488.svg" alt="Verified Hardware" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 Ecosystem Convergence (`AmpereXceed` · `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier`)** — Synced from `CUDAXceed v1.0.0` SSOT for NVIDIA Ampere (`sm_80` A100/CMP 170HX & `sm_86` RTX 30xx).
> - Synced 1:1 from **CUDAXceed v1.0.0 SSOT** with active `fork/profile.cmake` (`ampere;portable` arch packs, `VX_CUDA_ARCH=80-real;86-real`).
> - Preserves all Ampere FITQ 1.0 + AVX-VNNI + Mistral 5 Waves 1–6 + Pixtral Vision + Gemma 4 SigLIP/Q4 FWHT optimizations, while absorbing **DeepSeek-V4.1**, **Hyper Waves 1A–2** (`st.release.sys`/`ld.acquire.sys` LL8/LL16, zero-spill `audit_ptxas_spills.py`), **#51 topology advisor**, **PR #63 sparse skip-cuBLAS**, **PR #58 `logprobs`**, and `/v1/embeddings`.
> - Includes the unified **Dense/VLM v1.0.0** engine (`vx dense`) with INT4 TC prefill, 82-SM Split-K, `fitq1_tp2_backend.cu`, `DP=2 DFlash-2`, WDDM commit guard, and clean 3-language WebUI (`~97.8 KB`).
> - Verified on Linux GCC 13.3 `-Werror` (**27/27 CTest PASS**, 0 warnings). Pre-release low-VRAM & high-VRAM Vast.ai physical benchmarks are scheduled before tagging `v1.0.0`.
<!-- XCEED_V1_CONVERGENCE_END -->

**AmpereXceed** is a standalone C++20/CUDA inference engine specialized for **NVIDIA Ampere (`sm_80` + `sm_86`)**.

It targets **A100 40/80 GB**, **Fully-Unlocked CMP 170HX 64/80 GB**, and **RTX 30-Series / A40 / A6000**:

- **Models**: **`qwen4exp`** MoE (**Qwen3.8-Flash-Next 125.7B**, **Qwen4-35B-A3B**), **`mistral5`** (**NemoChonk-Nano-95B-A7B-Preview**), and **`gemma4`** (**Gemma 4 26B-A4B MoE**).
- **Kernels & Speculation**: Native **FITQ-128** & **FITQ 1.0 (`.fitq`)** + standard GGUF kernels, plus **DFlash / DFlash2 / DMTP / Native MTP** speculative decoding.
- **Offloading & Serving**: **AVX2 / zero-copy `mmap` CPU offloading**, `--lang-guard`, and an OpenAI/Anthropic/Ollama-compatible HTTP server.

**Jump to:** [Quick Start](#quick-start) · [What's New](#whats-new-in-v073) · [Benchmarks](#verified-hardware-benchmarks) · [Optimal Multi-GPU Setup](#optimal-setup-guide-multi-gpu-tpep--dflash2--dmtp) · [Hardware Targets](#scope--hardware-targets) · [Docs](#documentation-map)

---

## Quick Start

### 1. Build

#### Linux (`x86_64`, CUDA 12.9 / 13.x, GCC 13+ or Clang 17+)

```bash
# Default release build (GA100 sm_80 + Consumer/Workstation sm_86)
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j

# Optional: GA100-only fast cloud build (A100 / CMP 170HX)
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# Optional: Host-only unit tests (14/14 CTest, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### Windows (`x86_64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.9 / 13.x)

```powershell
# Run from "x64 Native Tools Command Prompt for VS 2022" (with nvcc on PATH)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCX_CUDA_ARCH="80-real;86-real"
cmake --build build-cuda --parallel 8

# Host-only unit test suite
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

### 2. Pull Curated Models & `B=16` Drafters

```bash
# List curated Hugging Face presets (FITQ-128 models + B=16 DFlash2 & DMTP drafters)
./build-ampere/vx pull --list

# Pull Qwen4-35B-A3B FITQ 4.2bpw + distilled B=16 DFlash2 (or qwen4-dmtp-b16 for best T=0.7)
./build-ampere/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
```

### 3. Verify Kernels & Prompt Integrity

```bash
# Synthetic GPU kernel self-check (0 failures expected on sm_80 & sm_86)
./build-ampere/vx gpu-kcheck --synthetic

# Prompt checksum verification (72/72 files)
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 4. Inspect, Chat, Serve, or Benchmark

```bash
# Probe GPUs & inspect VRAM/offload plan
./build-ampere/vx probe
./build-ampere/vx plan /path/to/model-00001.gguf --notice

# Interactive chat (strict lossless greedy)
./build-ampere/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama HTTP server (Pure-PCIe / NVLink Auto-TP + Zero-Copy DFlash2)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-ampere/vx serve ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# Pure prefill benchmark (f16 KV, TTFT-separated)
./build-ampere/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4
```

```powershell
# Windows serving example (PowerShell)
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## What's New in `v0.7.3`

- **Mistral 5 Ampere `sm_86` Kernel & Offload Overhaul (Waves 1–5, PR #52)**:
  - **Flash-422B & Nano-95B Ampere Kernels**: `K <= 8192` FWHT, `Q_l = 32` MQA 256-thread tiling, zero-spill `concat2`/`rot`, Gram-16L GDP prefill, Double-FP16 TC MQA decode, FITQ 1.0 `cp.async` pipelining, `plain8` 32× coalesced SMEM epilogue, SIMD `t5` decode, and `match_any` DSA Top-K.
  - **Offload & Memory Efficiency**: Popularity-per-byte VRAM+RAM packing, `AVX-512VL+VNNI` 256-bit CPU hybrid kernels, Shortcut-MoE overlap (`VX_M5_OVERLAP_SC`), 32K single-sweep super-chunk prefill (`VX_M5_SUPER_CHUNK`), `PrefetchVirtualMemory` + token-embedding LRU, Linux high-RAM pinning safety (`VX_M5_PIN_PCT`), and `K32V16` FP32-K prefill fidelity preservation.
- **Mistral 5 Wave 6 Hybrid Offload & WDDM Tuning (PR #53)**:
  - **Intel VEX `AVX-VNNI` (`CpuIsa::AvxVnni`) + Single-Source SIMD `.inl` Deduplication**: Runtime-dispatched `_mm256_dpbusd_avx_epi32` alongside `AVX-512VL+VNNI` and `AVX2`, sharing one 7-code 16×16 tile decoder and VNNI microkernel source.
  - **Zero-Extra-DMA Prompt-Seeded VRAM LRU + `MissBurstBudget`**: Unified decode/verify LRU planner with burst-promotion throttling and shared regular/super-chunk prefill VRAM seeding.
  - **Zero-Copy Mapped Pinned GPU↔CPU Handoff + Coherent Reduce + WDDM Tuning**: `st.global.wt.u32` mapped router/`z_a8` publish, coherent `ld.global.cv` direct host reduction (`0 B` spill), WDDM command-buffer flush (`flush_wddm_stream`), and automatic eager MTP on Windows WDDM offload (`code_c1` **13.54 → 24.14–32.83 tok/s** warm / **4.41 → 10.49–16.71 tok/s** cold, `structured_c1` **35.08 → 42.06–48.02 tok/s** warm / **9.65 → 18.28–22.08 tok/s** cold on RTX 3060 12GB 95B 8.9% VRAM, `vx-prefill` 4K **1,010.8 tok/s**).

<details>
<summary><b>Previous Release Highlights (<code>v0.7.2</code> · <code>v0.7.1</code> · <code>v0.7.0</code> · <code>v0.6.1</code> · <code>v0.6.0</code> · <code>v0.5.0</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code>)</b></summary>

### `v0.7.2` — Native Mistral 5 Pixtral Vision, Vision Savings & REAP / Pruned MoE Support

- **Native Mistral 5 / NemoChonk Pixtral Vision (CPU + 1-Layer CUDA Streaming)**:
  - Full 30-layer Pixtral ViT (`VisionArch::Mistral5`) with exact adjacent-pair 2D axial RoPE, `Mistral3PatchMerger`, and `vision_language_adapter`.
  - Embedded FITQ 1.0 & standalone GGUF `mmproj` support, Tekken `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` serving, and `0 B` persistent VRAM.
  - Immutable ref-counted `VisionWeights` for safe concurrent `encode` + `sleep()`, plus FITQ companion SHA-256 verification.
  - Strict `--vision-max-tokens` grid budgets and unified `/v1/models/swap` pre-flight `mmproj` compatibility checks across Qwen 4, Gemma 4, and Mistral 5.
- **Vision Memory / VRAM / Disk Savings & Lossless FITQ Vision Stripper**:
  - Default lazy FITQ loading (`VX_VISION_LAZY=1` → `0 B` RAM/VRAM for text-only) and unified `--no-vision` / `VX_MMPROJ=off` disable controls.
  - Compact `--vision-quant int8` (`-52%` RAM) / `q4` (`-72%` RAM) / `fp16` (`--mode exact|lossless`).
  - Transactional [`scripts/fitq_strip_vision.py`](scripts/fitq_strip_vision.py) for `~1.56–1.70 GB` lossless disk savings.
- **REAP & Lossless Pruned Mistral 5 MoE Support**:
  - Generalized `E in [1..512]` (independent `mtp_E`) and heterogeneous per-layer 128-aligned `exp_ff` (`1792..7168`) for REAP and dead-neuron width-pruned NemoChonk models.

### `v0.7.1` — Production Completeness (Gemma 4 SigLIP Vision & Q4 FWHT, Mistral 5 Universal Quants, Embeddings, `n=1..16`, Runtime LoRA Hot-Load & HTTP Hardening)

- **Gemma 4 SigLIP Vision**: 27-layer Gemma 4 SigLIP Vision Encoder (CPU + CUDA), bidirectional SWA multi-image attention, and SSRF-safe remote `http(s)://` image fetching.
- **Q4/K8V4 FWHT & Engine Completeness**: 256-pt FWHT (`Q4`/`K8V4`), multi-slot DFlash + snapshot/restore, `KvTier::Ram`, `embed()`, and `sleep()`/`wake()`.
- **Mistral 5 & Qwen 4 Completeness**: Mistral 5 universal GGML quants and unified 4-state `KvRamPolicy`.
- **OpenAI / HTTP Endpoints**: `POST /v1/embeddings`, `GET /slots`, `GET /props`, Prometheus histograms, and HTTP Keep-Alive.
- **Serving Features**: `n=1..16` multi-choice, runtime LoRA hot-load/unload (`POST /v1/lora`), and fallback tokenizers/templates.

### `v0.7.0` — Native Ampere `Gemma 4 26B-A4B` MoE + `DFlash B=16`, Portable Linux Releases & Fast `mmap`/RQ-Cache Load

- **Native `gemma4` Engine**: `sm_80`/`sm_86` CUDA for `general.architecture == "gemma4"` (`25` SWA `hd=256, win=1024` + `5` Global `hd=512, K==V, 25% p-RoPE`).
- **MoE & Offload**: `128E/8A` MoE + parallel GeGLU FFN, 30+ GGML quants, 7 KV modes, 3-tier offload, and PCIe `TP+EP`.
- **Drafter & Serving**: Native `z-lab/gemma-4-26B-A4B-it-DFlash` (`B=16`) drafter, SentencePiece-BPE tokenizer, `<|channel>thought` reasoning, and `<|tool_call>` tool calling.
- **Portable Packaging**: Ubuntu 22.04 Linux tarballs (`glibc <= 2.35`, static `libstdc++`, `ldd`/`readelf` gate), official [`Dockerfile`](Dockerfile), and [`scripts/package_windows_release.ps1`](scripts/package_windows_release.ps1).
- **Consumer OOB & Fast Load**: 8–12 GB consumer OOB defaults (`slots=1`, `ctx=8K/16K`), `VX_RQ_CACHE=1`, and zero-copy `VX_MMAP_OFFLOAD=auto`.

### `v0.6.1` — Real-World Cross-Audit Hardening (4 P0 + 23 P1 Fixes)

- **Kernel & Engine Fixes**: `qwen4exp` `hc_mix` `R>16` swapped args, `mistral5` FITQ 1.0 LRU slab sync, and `mistral5` `mtp_draft_batch_impl` bounds/clamps.
- **Serve Lifecycle**: `vx serve` shutdown UAF fix, `ApiLease` non-blocking `/v1/models/swap`, and `--swap-dir` containment.
- **Guards & Tool Streaming**: FITQ/Mistral 5 lossless `[THINK]`/`Json` guards, lazy `[TOOL_CALLS]` GBNF, and XML tool-call streaming & `shared_prefix` reuse.
- **Platform Hardening**: `O(W)` penalties, Windows WDDM VRAM deduplication, UTF-8 CLI manifest (all 5 binaries), `--mmproj` VRAM budgeting, and CUDA 13.3+ `fitq.h` fix.

### `v0.6.0` — Native Ampere `Mistral 5` (`NemoChonk-Nano-95B`) + FITQ 1.0 + PCIe `TP+EP`

- **Architecture (`sm_80`/`sm_86`)**: `general.architecture == "mistral5"` (`40` blocks: `32 GDP + 8 Sparse MQA+DSA`, `4 Dense ReLU² + 28 Latent Shortcut MoE [512E/10A] + 8 Mixer-only`).
- **Weight Formats**: Native **FITQ 1.0 (`.fitq`)**, GGUF **FITQ-128 (`58..63`)**, and standard GGUF (`Q8_0`/`BF16`/`F16`/`F32`) with zero load-time swizzling.
- **Compute & Offload**: Layer-First super-chunk prefill, `128×128` IMMA, warp-register FWHT-256/512/1024, and GPU+CPU AVX2 hybrid offload.
- **PCIe Prefill AllReduce**: Zero-Sync Mapped-Host FP16 AllReduce (`2× RTX 3090` PCIe `4K` **`4,247.5 tok/s`**, `3.46×`).
- **PCIe Decode AllReduce**: Coalesced `LL128-F16` Host-Ring AllReduce (lossless MTP peak **`222.8 tok/s`**, 10-prompt avg **`162.5 tok/s`**).
- **Speculation & Tokenizer**: `Q4` draft LM shortlist, CUDA Graphs, Suffix 2.0, and **Tekken v15** rank-BPE + `[THINK]` / `[TOOL_CALLS]` / `strict:true` serving.

### `v0.5.0` — Suffix 2.0, Asymmetric KV + TurboQuant QJL, HiCache L2/L3 & Hot-Swap

- **Suffix Decoding 2.0** (`SharedSuffixPool` 256K ring): `--no-drafter` code edits **`+43.5%` (`T=0.0`) / `+41.2%` (`T=0.7`)**, `0 MB` drafter VRAM.
- **Asymmetric KV & TurboQuant**: `--kv k16v8` (`-23%`), `--kv k8v4` (`-57%`), and 1-bit QJL on `Q4` (3.4K needle-in-a-haystack **100% F16 match**).
- **Radix `HiCache` L2 RAM + L3 NVMe (`--prefix-cache-dir`)**: **`5.4×`** faster cold-restart TTFT on 3.4K ctx (bit-exact).
- **Overlap & VRAM Policy**: `VX_ASYNC_OVERLAP`, `S3-FIFO`/`LRFU` L1 VRAM, and HOBBIT mixed-precision (`--opt-in hobbit`).
- **LoRA & Live Hot-Swap**: Runtime GGUF LoRA (`--lora`, `/v1/lora`) and live Hot-Swap (`POST /v1/models/swap`, `vx ctl swap`).

### `v0.4.2` / `v0.4.1` / `v0.4.0` — Grammar Jump, Anthropic API, Quality Fixes & OOB Prefill

- **`v0.4.2`**: Lossless Grammar/Tool Jump-Forward (`+22–24%` Guided JSON), native Anthropic Messages API (`POST /v1/messages`, `/count_tokens`), `Top-N-Sigma`, and exact-marginal `XTC`.
- **`v0.4.1`**: Opt-in Korean-conversation soft English penalty (`--ko-en-penalty on`, default `off`, preserves `AI`/`GPU`/`VRAM`/`cm` and auto-disarms on EN/code/JSON/tools; [Quality Guide](docs/QUALITY_GUIDE.md)).
- **`v0.4.0`**:
  - Safe OOB sampling (`foreign leaks 292 → 0`) and strict lossless `--mode default`.
  - Unified `sm_80+` `pf_hi` OOB prefill (`2.64×` on RTX 3090 `7,715 tok/s`, `+87%` on RTX 3060 `2,843 tok/s`) plus Grouped-MoE FITQ & S3 Route Fusion (`+39–49%` `T=0.7` Prose).
  - OOB lightweight `DMTP` (`-426 MB`), dynamic `slot_lend`, and `5.5×` faster 9-TU CUDA builds.

</details>

---

## Verified Hardware Benchmarks

All decode numbers follow the standardized **`sparkDash` (EN) + `sparkDash-KO`** suite ([`benchmarks/prompts/qwen4_35b/`](benchmarks/prompts/README.md)):

- **Decode**: Reported as **Best-of-3 excluding warmup (`--reps 4`)** with `invariance_mismatches = 0`.
- **Pure Prefill**: Measured TTFT-separated via `vx-prefill` (`f16 KV`).

### 1. NVIDIA A100-SXM4-80GB (`1×` & `2× NVLink 3.0`, `sm_80`, All-HBM)

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `B=16` DFlash2 & DMTP)

| Workload (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) | Notes |
| :--- | ---: | ---: | :--- |
| **EN Struct (`T=0.0`, `--no-relax`)** | **799.8** / 765.4 tok/s | **697.1** / 653.6 tok/s | Strict lossless (`E[τ]=9.85`) |
| **KO Struct (`T=0.0`)** | 770.7 / **796.0 tok/s** | 667.1 / 650.3 tok/s | `5.1bpw` strict `795.1 tok/s` |
| **EN / KO Code (`T=0.0`)** | **736.9–788.2** / **764.9–755.0 tok/s** | **710.2–641.2** / 641.1–609.7 tok/s | `E[τ]=9.1–10.7` |
| **EN Code (`T=0.7` Lossless)** | **673.9–698.3 tok/s** | **590.9–558.5 tok/s** | Distilled `DMTP B=16` (`+16–27%`) |
| **EN / KO Prose (`T=0.0`)** | **375.3–364.2** / **333.7–337.2 tok/s** | 312.2–309.6 / 282.4–265.7 tok/s | `E[τ]=2.7–3.5` |
| **EN / KO Prose (`T=0.7` Lossless)** | **370.8–304.3** / **260.8–254.5 tok/s** | 305.6–286.4 / 210.5–223.6 tok/s | `DMTP` `+35%` vs DFlash2 (`E[τ]=4.02`) |
| **EN / KO JSON Free (`T=0.0`)** | **520.0–434.0** / **576.0–553.7 tok/s** | 451.9–377.7 / 478.0–429.5 tok/s | Unconstrained JSON |
| **EN / KO JSON Guided (`T=0.0`)** | **379.2–328.9** / **356.1–347.0 tok/s** | 347.7–294.8 / 335.3–320.1 tok/s | Strict JSON Schema GBNF |
| **Multi-Request `C8` Struct (8 users)** | **1,314 / 1,275 tok/s** *(steady 1,194/1,156)* | **946.9 / 913.2 tok/s** | Batched `DFlash2`, `149 tok/s/user` |
| **Pure Prefill `4K` (`pf_hi`)** | **18,237 / 17,667 tok/s** *(0.23 s)* | **13,247 / 12,776 tok/s** *(0.31 s)* | `vx-prefill`, `f16 KV`, `0 fail` |
| **Pure Prefill `16K` (`pf_hi,pf_far` / std)** | **18,952** *(16,470)* / **18,512** *(15,833)* | **14,028** *(11,894)* / **13,897** *(11,534)* | `0.86 s` (`2×`) / `1.17 s` (`1×`) |
| **Pure Prefill `32K` (`pf_hi,pf_far` / std)** | **18,809** *(15,893)* / **18,429** *(14,981)* | **14,176** *(11,424)* / **13,999** *(11,155)* | `1.74 s` (`2×`) / `2.31 s` (`1×`) |

#### Qwen3.8-Flash-Next 125.7B (`VX-P6-Uncensored-FITQ`, `4.2bpw` KL `0.0074` & `5.1bpw` KL `0.0029`, `100%` Lossless)

| Workload (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) | Notes |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct (`T=0.0`)** | 522.1–530.1 / **552.5–547.0 tok/s** | 429.1–352.7 / **453.7–378.2 tok/s** | `E[τ]=12.8–13.5` (`R=12`, `B=16`) |
| **EN / KO Code (`T=0.0`)** | 504.2–**522.1** / 474.9–**521.5 tok/s** | 417.7–362.8 / 383.6–373.3 tok/s | `T=0.7` EN Code `475.6 / 458.8 tok/s` |
| **EN / KO Prose (`T=0.0`)** | **297.5**–266.5 / **232.0**–223.5 tok/s | 233.4–207.7 / 186.0–140.5 tok/s | `T=0.7` `213.9 / 220.8` (`DMTP` KO +18.5%) |
| **EN Free / KO Guided JSON** | **449.4–437.2** / **368.4–330.0 tok/s** | 357.0–295.8 / 272.9–245.3 tok/s | `DMTP` Free JSON `+33%` |
| **Multi-Request `C8` Struct (8 users)** | **819.6 / 782.8 tok/s** *(steady 740.5/705.4)* | **531.0 tok/s** *(4.2bpw)* | Batched `DFlash2`, `92.6 tok/s/user` |
| **Pure Prefill `4K` (`pf_hi`)** | **10,421 / 10,015 tok/s** *(0.39 s)* | **7,106** / 3,280* tok/s | *5.1bpw on `1×` 80GB uses RAM offload |
| **Pure Prefill `16K` / `32K` (`pf_hi,pf_far`)** | **11,888 / 11,811 tok/s** *(4.2bpw)* | **8,261 / 8,361 tok/s** *(4.2bpw)* | `5.1bpw` `2×`: `11,510 / 11,432 tok/s` |

### 2. Consumer Flagship — `1×` & `2× NVIDIA RTX 3090 24GB` (`sm_86`, PCIe 4.0 x16, Linux)

#### Qwen4-35B-A3B (`v0.4.0`, `1× RTX 3090`, OOB Strict Lossless Default, `0` Foreign Leaks)

`4.2bpw` runs **100.0% All-VRAM** (`0` misses); `5.1bpw` holds **93.6–93.8% (`slots=8`, OOB Lightweight DMTP `q4=2`) / 99.6% (prefill)** in VRAM.

| Workload (`sparkDash EN / KO`, OOB Lossless) | `4.2bpw` (`100%` VRAM) | `5.1bpw` (`93.6–99.6%` VRAM) | Notes |
| :--- | ---: | ---: | :--- |
| **EN Struct (`T=0.0`, OOB lossless)** | **636.6 tok/s** *(TTFT 52 ms)* | **544.0 tok/s** *(TTFT 62 ms)* | `relax=0` default (`DMTP` 5.1bpw `483.0`) |
| **KO Struct (`T=0.0`, OOB lossless)** | **639.3 tok/s** *(TTFT 67 ms)* | **541.6 tok/s** *(TTFT 81 ms)* | Strict lossless (`invariance = 0`) |
| **EN / KO Code (`T=0.0`, OOB lossless)** | 493.6 / **605.0 tok/s** | 487.3 / **514.1 tok/s** | KO Code **`+6.0% / +4.2%`** vs `v0.3.2` |
| **EN / KO Prose (`T=0.0`, OOB lossless)** | 222.9 / **230.8 tok/s** | 243.7 / 214.2 tok/s | KO Prose `4.2bpw` **`+5.6%`** |
| **EN Free JSON (`T=0.0`)** | **393.2 tok/s** *(TTFT 80 ms)* | **333.4 tok/s** *(TTFT 96 ms)* | **`+12.5% / +10.9%`** vs `v0.3.2` |
| **EN / KO Guided JSON (`T=0.0`)** | **370.2 / 356.5 tok/s** | **308.1 / 326.8 tok/s** | Bit-exact GBNF (**`+9.6% / +11.8%` EN**) |
| **EN / KO Code (`T=0.7` Lossless `DMTP`)** | **462.3 / 526.3 tok/s** | **347.8 / 437.1 tok/s** | **`+9.1% / +11.9%`** (`4.2`), **`+24.1%`** KO (`5.1`) |
| **EN / KO Prose (`T=0.7` Lossless)** | **263.1 / 202.4** *(D2)* · **239.0 / 221.1** *(DMTP)* | **227.5 / 190.6 tok/s** *(DMTP)* | **`+39.5% ~ +48.8%`** vs `v0.3.2` |
| **Multi-Request `C2 / C4 / C8` Struct** | **907.2 / 895.5 / 832.6 tok/s** | **716.4 / 741.6** *(C2/C4)* | `4.2bpw` `C2` steady **`863.0`** (`+6.8%`) |
| **Pure Prefill `4K` OOB (`Q8→FP16` / `MODE=2`)** | **7,715** *(9,163)* tok/s *(0.53 s)* | **6,904** *(8,005)* tok/s *(0.59 s)* | **`2.64× / 2.54×`** OOB vs `v0.3.2` |
| **Pure Prefill `16K` / `32K` OOB** | **6,992 / 6,819 tok/s** *(8,160 / 7,909)* | **6,377 / 6,248 tok/s** *(7,302)* | `vx-prefill`, `f16 KV`, `0 fail` |

#### Mistral 5 — `NemoChonk-Nano-95B-A7B-Preview` (`FITQ-4.0bpw` `.fitq`, `43.5 GB`, Strict Lossless, `v0.6.0`)

| Workload (`sparkDash EN / KO`, Best-of-3) | `2× RTX 3090` PCIe `TP+EP` *(91% VRAM)* | `1× RTX 3090` *(40% VRAM + AVX2)* | Notes |
| :--- | ---: | ---: | :--- |
| **Pure Prefill `4K` / `16K` / `32K`** | **4,247.5 / 4,111.9 / 3,649.3 tok/s** | **3,143.0 / 3,092.9 / 2,979.7 tok/s** | `vx-prefill --chunk 2048` (`3.46×` `2×`) |
| **MTP Lossless `T=0.0` (10-prompt avg)** | **162.5 tok/s** *(EN 180.7 / KO 144.2)* | **111.3 tok/s** *(EN 127.9)* | `host-ll128-f16` default (`+28.5%` `2×`) |
| **EN / KO Struct (`T=0.0`, `--no-relax`)** | **222.8 / 211.0 tok/s** | **176.4 / 133.0 tok/s** | `E[τ] = 5.08` (EN) / `4.38` (KO) |
| **EN / KO Code (`T=0.0`, `--no-relax`)** | **188.0 / 184.7 tok/s** | **135.9 / 124.1 tok/s** | `E[τ] = 3.85` (EN) / `3.74` (KO) |
| **EN Free / EN·KO Guided JSON (`T=0.0`)** | **206.9** / **159.7 · 117.7 tok/s** | **137.3** / **116.2 · 73.2 tok/s** | Strict JSON Schema GBNF lossless |
| **MTP Lossless `T=0.7` (10-prompt avg)** | **140.7 tok/s** *(EN 151.1 / KO 130.3)* | **101.3 tok/s** *(EN 107.6 / KO 95.0)* | Peak EN Struct `199.9` (`2×`) / `153.5` (`1×`) |
| **AR-only (`T=0.0`, no speculative)** | **94.7 tok/s** *(EN 95.6 / KO 93.9)* | **69.2 tok/s** *(EN 69.9 / KO 68.5)* | `8/8` real-model `gpu-kcheck` `bit_diffs=0` |

### 3. Consumer Offload — `RTX 3060 12GB` (`sm_86`, Windows WDDM, PCIe 3.0 x16 + 64 GB RAM)

Zero tuning flags (`v0.4.0` OOB strict lossless, `f16 KV`, `0` foreign leaks):

- Automatic WDDM non-paging guards and Rung 2 `DFlash2 Q4=2`.
- **8-wide AVX2 rotated-activation CPU expert lane** (`210.9 us/row` on `FITQ_T4`, `11.9×` vs scalar).

#### Qwen4-35B-A3B `FITQ-4.2bpw` (`32.03 GB` model on `12 GB` VRAM)

| Workload (`sparkDash EN / KO`, OOB Lossless) | `DFlash2` OOB (`T=0.0`) | OOB Lightweight `DMTP` | Gain vs `v0.3.2` Lossless |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct (`1→200`)** | **255.0 / 256.3 tok/s** *(TTFT 155 ms)* | **231.6 tok/s** *(EN Struct)* | **`+3.8% / +6.3%`** (`DMTP` `-426 MB`) |
| **EN / KO Code (`binary_search`)** | **157.8 / 218.7 tok/s** | — | **`+20.1% / +32.7%`** |
| **EN / KO Prose (`hash map`)** | **99.8 / 83.5 tok/s** | — | **`+19.0% / +8.7%`** |
| **EN Free / EN·KO Guided JSON** | **159.4** / **151.6 · 167.0 tok/s** | — | **`+26.1%`** Free / **`+15.6% · +44.3%`** Guided |
| **EN / KO Prose (`T=0.7` Lossless)** | **90.0 tok/s** *(EN)* | **90.8 / 78.8 tok/s** | **`+34.0% / +35.0%`** EN, **`+14.1%`** KO |
| **Pure Prefill `4K` / `16K` OOB** | **`4K` `2,843.1 tok/s`** *(1.44 s)* | **`16K` `2,658.4 tok/s`** *(6.16 s)* | **`+87.0% / +80.9%`** (`H2D 13.0 GB/s`) |

- **Transparent Single-User Korean Chat Expectation (`RTX 3060 12GB`, `FITQ-4.2bpw`)**:
  - Peak `255+ tok/s` (`Struct`) and `158–219 tok/s` (`Code`) reflect high speculative acceptance (`E[τ]=7.5–9.8`).
  - Open-ended **single-user Korean Prose (`T=0.7`)** runs at **`70–84 tok/s` lossless** (`E[τ]≈2.0–2.3`) — still `2–3×` faster than standard llama.cpp offload on the same 12 GB card.
  - Pair with `--lang-guard auto` in Open WebUI / chat UIs to eliminate stray CJK characters.
  - Pass `--max-think-tokens <N>` (or per-request `reasoning_budget_tokens`) to cap long `<think>` / `<|channel>thought` chains.
- **`C8` Multi-User (`FITQ-2.2bpw`, 8 users)**: **`1,032.3 tok/s` steady** (`129.0 tok/s/user`, `1,126.7 tok/s` overlap-dec) on a single 12 GB RTX 3060!
- **Additional Verified Tiers (`@embedded MTP`, `EXIT=0`)**:
  - `FITQ-2.2bpw` (`73.5%` VRAM): EN/KO Struct **`188.1 / 187.1`**, Code **`159.1 / 167.3`**, Prose **`100.8 / 106.1 tok/s`** (`TTFT 170 ms`, `152.3 us/row`).
  - `FITQ-5.1bpw`: EN/KO Struct **`138.4 / 137.1`**, Code **`98.0 / 102.3`**, Prose **`85.5 / 74.4 tok/s`** (`235.9 us/row`).

---

## Optimal Setup Guide (Multi-GPU `TP+EP` + `DFlash2` / `DMTP`)

Choosing the right **quant tier × parallel mode × drafter** changes real-world decode speed by **`2×–3×`**, especially on **2+ GPU PCIe rigs without NVLink**.

### 1. Golden Rules for Multi-GPU Rigs

- **Prefer All-VRAM `TP+EP` + `DFlash2`/`DMTP` over `PP`**:
  - `DFlash2`/`DMTP` need all 5 target tap layers (`L20/24/28/32/36` on Qwen4-35B; `L5/15/25/35/45` on Flash-Next) on one rank, so `PP` falls back to 1-layer Native MTP.
  - **`TP+EP`** (including **Pure-PCIe Auto-TP without NVLink**) keeps all layers on every GPU, unlocking **`B=16` `DFlash2`/`DMTP`** (**`+47–80%`** over `PP` + MTP, up to **`2×+`** on code/structured).
- **Automatic Pure-PCIe `TP+EP` (`--stages auto`)**:
  - Pass `--stages auto` with `VX_DFLASH2_MODEL=<dir>`.
  - The planner applies a `0.70×` latency preference to `TP+EP` when `K ∈ {2, 4}`, `min_link >= 6.0 GB/s`, `min_spd >= 0.70 × max_spd`, and `100%` routed experts fit per rank.
  - To require `TP+EP` strictly (no single-GPU fallback), pass `--stages 0,1 --parallel tp_ep`.
- **Sizing Trick for `2× 12 GB` / `2× 16 GB`**:
  - Stepping down one FITQ tier so all ranks fit `100%` VRAM under `TP-2` + `DFlash2` beats a larger quant in `PP`/offload.
  - Standalone `DFlash2` skips loading unused `@embedded` MTP (**`~0.8 GB`** saved); add `VX_DFLASH2_Q4=2` when VRAM is tight.

### 2. Recommended Starting Combinations

| Hardware Setup | Recommended Model (`vx pull`) | Parallel Mode | Recommended Drafter | Key Tip |
| :--- | :--- | :--- | :--- | :--- |
| **1× 8 GB** (`RTX 3060 Ti / 3070`) | `qwen4-2.2bpw` *(or Gemma 4 `Q4_K_M`)* | Single `VR` Offload | `@embedded` *(or `gemma4-26b-dflash`)* | OOB `1×8192` + `KvTier::Ram` rescue (`>=1024`); `VX_MMAP_OFFLOAD=1` keeps RAM 1× |
| **1× 10–12 GB** (`RTX 3060 / 3080`) | `qwen4-4.2bpw` *(or Gemma 4 `Q4_K_M`)* | Single `VR` Offload | `qwen4-dflash2-b16` *(Code)* / `@embedded` *(Prose)* | OOB `1×16384`; auto `HOST_EMB`, `VX_RQ_CACHE=1` fast restart, AVX2 CPU lane OOB |
| **1× 24 GB** (`RTX 3090/A5000`) | `qwen4-4.2bpw` / `3.4bpw` / Gemma 4 `Q4_K_M` | Single All-VRAM | `qwen4-dflash2-b16` / `dmtp-b16` / `gemma4-26b-dflash` | Zero-Copy same-GPU; use `3.4bpw` for long ctx / `mmproj` |
| **2× 12 GB PCIe** (`2× RTX 3060 / 3080 Ti`) | **`qwen4-3.4bpw`** / **Gemma 4 `Q4_K_M`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`gemma4-26b-dflash`** | Add `VX_DFLASH2_Q4=2` when tight on Windows WDDM |
| **2× 16–24 GB PCIe** (`3090/A4000/A5000`) | **`qwen4-5.1bpw`** / **Mistral 5 `FITQ-4.0`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`dmtp-b16`** / `MTP` | High-precision All-VRAM `TP-2` + `B=16` drafter |
| **4× 16–24 GB / 2× 40–48 GB** | `flash-3.4bpw` / `4.2bpw` *(125.7B)* | **Auto-TP (`TP-4`/`2`)** | `flash-dflash2` / `flash-dmtp-b16` | On `N+1` rigs, pass `VX_DFLASH2_DEVICE=<aux>` for dedicated async drafting |
| **1× 64–80 GB** (`CMP 170HX / A100-80G`) | `flash-3.4bpw` *(64G)* / `4.2bpw` *(80G)* | Single All-HBM | `flash-dflash2` / `flash-dmtp-b16` | Or `qwen4-4.2bpw` (`697.1 tok/s`) on `1× A100` |
| **2× 80 GB NVLink** (`2× A100-SXM4`) | `qwen4` / `flash` (`4.2` or `5.1bpw`) | **NVLink `TP-2`** | `dflash2` *(T=0/C8)* / `dmtp-b16` *(T=0.7)* | Up to `799.8` (Qwen4) / `552.5 tok/s` (Flash-Next); `1,314 tok/s` `C8` |

> Confirm `(TP-EP-2)` / `(TP-EP-4)` (without `falling back to single card`) and `dflash2: LIVE engine loaded` in `vx serve` startup logs.

```bash
# 1× RTX 3070 8 GB (OOB 1×8192 + fast 1× RAM mmap + Open WebUI lang-guard)
VX_MMAP_OFFLOAD=1 \
  ./build-ampere/vx serve ./models/qwen4-2.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw-00001-of-00002.gguf \
  --lang-guard auto --max-think-tokens 2048 --host 127.0.0.1 --port 8080

# 2× RTX 3060 12 GB PCIe — All-VRAM TP-2 + DFlash2 B=16 (or swap in Gemma 4 26B-A4B + gemma4-26b-dflash)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 VX_DFLASH2_Q4=2 \
  ./build-ampere/vx serve ./models/qwen4-3.4bpw/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw-00001-of-00002.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

### 3. Which Drafter Should I Pick?

- **`DFlash2 B=16`** (`qwen4-dflash2-b16` / `flash-dflash2`) — **Default recommendation**:
  - Fastest for `T=0.0`, coding, structured output, Grammar JSON, and batched `C8`.
  - Skips unused `@embedded` MTP (`~0.8 GB` saved).
- **`DMTP B=16`** (`qwen4-dmtp-b16` / `flash-dmtp-b16`) — **Best for `T=0.7` sampling**:
  - Leads on creative prose and free JSON (`+16–35%` over DFlash2 at `T=0.7`).
  - Requires `@embedded` or `mtp.vxd` to condition `T1`.
- **Native MTP Only** *(unset `VX_DFLASH2_MODEL`; auto-discovered or `--drafter @embedded` / `mtp.vxd`)*:
  - Minimal extra VRAM; solid fallback for `PP` or tight 8–12 GB prose workloads.

---

## Scope & Hardware Targets

- **GA100 (`sm_80`)**:
  - **NVIDIA A100 40/80 GB** (PCIe 4.0 & SXM4 NVLink 3.0 `600 GB/s`, 108 SMs, 164 KB SMEM/SM).
  - **Fully-Unlocked CMP 170HX 64/80 GB** (70 SM SW-unlock or 108–128 SM VFI full-unlock, `~1,493–1,900 GB/s` HBM2e).
- **Consumer / Workstation Ampere (`sm_86`)**:
  - **RTX 3050–3090 Ti / RTX A2000–A6000 / A40** (`100 KB` SMEM/SM, full-rate `m16n8k32` INT8 TC).
  - Compiled by default alongside `sm_80` (`CX_CUDA_ARCH="80-real;86-real"`).
- **Platforms**:
  - **Linux `x86_64`** (`AVX2`/`AVX-VNNI`/`AVX-512`, CUDA 12.9 / 13.x, GCC 13+ or Clang 17+).
  - **Windows `x86_64`** (MSVC 2022 + Ninja + CUDA 12.9 / 13.x, WDDM-safe VRAM guards).
- **Models**:
  - **`qwen4exp`**: `Qwen3.8-Flash-Next 48L/512E` and `Qwen4-35B-A3B 40L/256E` (38 formats).
  - **`mistral5`**: `NemoChonk-Nano-95B-A7B-Preview` (native `.fitq` + GGUF FITQ-128 + `Q8_0`/`BF16`/`F16`/`F32` + `mistral5_mtp`).
  - **`gemma4`**: `Gemma 4 26B-A4B-it` MoE (30+ standard GGUF formats + `z-lab/gemma-4-26B-A4B-it-DFlash` `B=16`).

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | Foreign-leak prevention, `--lang-guard`, `--ko-en-penalty`, and recommended sampling recipes |
| **[profiles/ampere/README.md](profiles/ampere/README.md)** | Per-card VRAM budgets, Pure-PCIe Auto-TP rules (`--parallel tp_ep`, `VX_DFLASH2_Q4`), and card benchmarks |
| **[docs/MODELS.md](docs/MODELS.md)** | Full Qwen3.8-Flash-Next, Qwen4-35B, Mistral 5, and DFlash2/DMTP catalog |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`, strict vs relax, and `--opt-in` controls |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Complete CLI flags and public `VX_*` environment variable reference |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | Internal engine architecture and Ampere pack guide |

---

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
