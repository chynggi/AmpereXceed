# CUDAXceed v1.0.1 Release Notes — All-In-One 7-Arch Linux CUDA Tarball, Community GGUF Kernels & Agentic Serving Hardening

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.1** is the first coordinated ecosystem patch release across `CUDAXceed` and all **10 specialized derivative repositories** (`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed`, and all five lean `*-Dense` forks). Building on `v1.0.0`, this release delivers a single all-in-one 7-architecture portable Linux CUDA 12.9 tarball (`499.99 MiB << 2 GiB`) via multicall `vx` + fatbin compression, vectorized community GGUF fast-GEMV kernels (`0 B` spills across all 6 architectures), production coding-agent and HTTP server hardening, Windows UTF-8 / WDDM TDR / host RAM safety fixes, and seven merged community pull requests from four contributors.

---

## 1. Release Highlights

### 1.1 Single All-In-One 7-Arch Portable Linux CUDA Tarball (`499.99 MiB << 2 GiB`) & Release DX

- **Multicall `vx` Binary + Relative Symlinks (`VX_MULTICALL=ON` on Unix, `src/cli/multicall.h`, `vx_main.cpp`, `vx_{serve,spec,tier,pf}_main.cpp`, `CMakeLists.txt`)**: Consolidated `vx-serve`, `vx-spec`, `vx-tier`, and `vx-prefill` into one `bin/vx` binary (`545.55 MiB` across 7 SMs) dispatched by `argv[0]` basename and installed the 4 sibling commands as 2-byte relative symlinks `-> vx`, eliminating 5× CUDA fatbin duplication. Windows retains standalone `.exe` targets (`VX_MULTICALL=OFF`) while compiling the multicall dispatch code (`VX_MULTICALL_EMBED=1`) under MSVC `/W4 /WX`; lean `CX_MODEL_SCOPE=dense` forks are unaffected.
- **CUDA Fatbin Compression (`VX_CUDA_FATBIN_COMPRESS=ON`)**: Enabled `--compress-mode=size` on CUDA `>= 12.9` (`-Xfatbin=-compress-all` on older CUDA) in `CMakeLists.txt` and Dense fork CMake templates (`scripts/export_fork.py`), shrinking the single 7-arch Linux tarball to **`499.99 MiB`** (`524,275,482` B) and the Windows `sm_86` `vx.exe` to **`101.03 MiB`**.
- **All-In-One 7-Arch Linux Packaging & 4-Shard Parallel CI (`.github/workflows/release.yml`, `scripts/ci_cuda_shard.py`, `scripts/install.sh`)**:
  - Replaced the Linux 4-pack split with ONE all-in-one 7-arch tarball **`cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz`** (`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`, `glibc <= 2.35`, static `libstdc++`), enabling out-of-the-box cross-generation heterogeneous multi-GPU setups (such as `V100 + RTX 3090`, `RTX 3090 + RTX 5090`, or `RTX 4090 + RTX 5090`).
  - Added deterministic 4-shard `.cu.o` parallel compilation (`scripts/ci_cuda_shard.py`, verified live with `0` CUDA rebuilds) feeding a single link/CTest/package job so 4-vCPU GitHub Actions runners finish comfortably within the 360-minute limit.
  - Windows CI retains the 4-pack + host `.zip` matrix (all compressed via `--compress-mode=size`, `<2 GiB` each) alongside updated `scripts/package_windows_release.ps1`.
  - Updated `scripts/install.sh` to preserve relative symlinks via `readlink` + `ln -snf` and `--`-guarded every `grep` across all 11 repos.
- **Centralized Version, `vx pull`, Bundle Auto-Discovery & CLI Parity**:
  - Added `src/core/version.h` (`VX_VERSION_STR = "1.0.1"`, `print_version_banner`) and bumped `CMakeLists.txt`, `scripts/export_fork.py`, and all 10 `fork/profiles/*.cmake` to `1.0.1`.
  - Upgraded `scripts/vx_pull.py`, `scripts/install.ps1`, `Dockerfile`, and `src/dense/cli/bundle_hub.cpp` with unified 4/5/6-digit split GGUF regex matching digit width + fail-closed `1..N` completeness verification; improved automatic discovery (`src/serve/bundle_discovery.cpp`), canonicalized CLI aliases before `--config` merge (`src/serve/cli.cpp`), normalized `--kv` / `--kv-mode` (`int4`, `i4`, `kv_fp16`, `kv_int8`, `kv_q4`, `f32`, `k32`) before Dense delegation (`src/cli/vx_main.cpp`, `src/dense/cli/axd_main.cpp`), and added shared `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()` checking `is_dflash_safetensors_dir()` before GGUF open across all 4 Dense CLI commands (`run`, `serve`, `chat`, `bench-serve`).
  - Added the 4-language 147-checkpoint `karwin7664/*` Hugging Face catalog & `scripts/sync_hf_catalog.py` (`a6e40e4`), plus faster single-V100 offloading `Mistral 5` long-context prefill and decode (`34196a9`).

### 1.2 Server, Coding Agents & WebUI Hardening

- **Multi-Protocol Agentic API & Non-Blocking SSE Queues**: Strengthened OpenAI `/v1/chat/completions` & `/v1/responses`, Anthropic `/v1/messages`, and Ollama `/api/chat` & `/api/generate` across both MoE (`src/serve/`) and Dense (`src/dense/server/`) servers with structured `context_length_exceeded` error codes. Decoupled all 5 Dense SSE paths onto a per-request `BoundedStreamQueue` (`src/dense/server/openai_server.{h,cpp}`, HTTP worker performs `::send()` with restored `kSendTimeoutMs = 30000`) so a stalled client never blocks the GPU scheduler thread, and published `kv_total_pages`/`kv_free_pages` on the scheduler thread into mutex-protected `SchedStats` (`src/serve/{sched.{h,cpp},openai.cpp}`) for lock-safe `Api::health()`.
- **Strict Qwen4 Jinja `reasoning_effort` & Gemma 4 `continue_final` Fixes**: Automatically maps `"none" -> "off"` and `"medium" -> "high"` for strict Qwen4 Jinja templates while resolving `enable_thinking` override conflicts (`src/serve/openai.cpp`), and fixed Gemma 4 `continue_final == true` (`src/dense/server/openai_server.{h,cpp}`) to start `Gemma4OutputStreamParser` in content state rather than misclassifying continuation output into `reasoning_content`.
- **Fail-Closed Auth, Clean Shutdown, UTF-8 Truncation & Batch Scheduler**: Binding non-loopback addresses (`--host 0.0.0.0`) requires `--api-key <key>` or `VX_API_KEY` (or explicit `--allow-unauthenticated` opt-in for isolated local containers; `GET`/`HEAD` `/api/version` remains accessible). Guaranteed clean `SIGINT`/`SIGTERM` exit (`rc=0`) with open HTTP Keep-Alive sockets, eliminated trailing `U+FFFD` (`0 \ufffd`) on token-limit truncation, clamped per-slot DFlash `step_adv` in `src/dense/spec/batch_scheduler.{h,cpp}` to prevent false `503 kv_pool_exhausted` near KV pool cap, and expanded `tests/serve_protocol_fixture.cpp` to **`3,262` checks**.

### 1.3 Community GGUF Kernels, Loader, Windows & Multi-GPU Stability

- **Vectorized Community GGUF Fast-GEMV Kernels (`0 B` Spills Across All 6 Archs)**: Added vectorized fast GEMV kernels (`src/dense/kern/gpu_ggml_dequant_sm86.cuh`, `src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`) for `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, and `Q4_0`, verified at `0 B` spills across `sm_70/75/80/86/89/120a` and passing **`196/196` Fast-GEMV Sweep** + **`30/30` Suite 7a** (`src/dense/cli/axd_kcheck.cu`).
- **GGUF Loader, Gemma 3 SWA & Multi-GPU `TP`/`PP` Safety**: Added Gemma 3 scalar `attention.sliding_window_pattern` periodicity (`src/dense/model/dense_model.cpp`), improved multi-shard GGUF resolution & missing-shard diagnostics (`src/gguf/gguf.cpp`), added `can_use_gguf_tp()` (`src/dense/engine/tp2_engine.cu`) with automatic `PP` fallback, and enforced `vx::multi::probe_live_pair_link()` heterogeneous BAR1 P2P safety across `src/multi/multi_engine.cpp`.
- **Windows UTF-8, WDDM TDR & Host RAM Preflight Protection**: Added `vx::platform::fopen_utf8` (`_wfopen_s` on Windows in `src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}`), VT100 Unicode console + `VirtualUnlock` cache release, WDDM 2-second TDR queue-flush (`cudaStreamQuery` every 8 layers for `M >= 512` in `src/dense/engine/hybrid_engine.cu`), and unified `vx::platform::ram_probe()` host RAM preflight checks across `DeepSeek-V4.1` (`src/ds41/ds41_engram.cpp`), `Hy4.1-flash` (`src/hy4/hy4_engram.cpp`), and Dense planning (`enforce_host_ram_preflight`).

### 1.4 Upcoming `v1.1` Quantization Roadmap

> [!NOTE]
> **Upcoming `v1.1` Roadmap**: Dedicated **`FITQ 2.0`** quantization format support remains scheduled for the upcoming **`v1.1`** minor release across `CUDAXceed` and all 10 architecture forks. `v1.0.1` ships with verified `VTQ 1.0`, `TuringQ TQ4`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `MXFP8`, `NL3`/`NL4`, and 30+ community GGUF formats.

---

## 2. Integrated Community Pull Requests

Thank you to the four community contributors whose seven merged PRs are integrated into `CUDAXceed v1.0.1` and propagated across all 10 forks:

- **`@bsc00111130-droid`** (**`CUDAXceed#13`**, merged `8f21922` / commit `a08f9c2`): Prevented FITQ/VTQ exact S1 reference fallbacks from shadowing specialized `dense2` and `hc3` kernels in `src/kern/registry.{h,cpp}`, pinned with **`77` selection invariants** in `tests/plan_fixture.cpp`.
- **`@ALLOC20`** (**`VoltaXceed-Dense#13`**, merged `e440905b`, resolving `VoltaXceed-Dense#12`): Fixed `sm_70` TP=2 DFlash-2 startup crash (rank-0 full LM head + DFlash-2 with rank-1 `VisionEncoder` VRAM balance), added `sm_70` Tensor-Core GQA `k_flash_spec_m8n8k4_d128_sm70` (`168` registers, `0 B` spills), added paged KV support to `k_flash_prefill_m8n8k4_d128_sm70`, upgraded P2P AllReduce to 128-bit (`k_tpn_cta_torq_fused_norm_rot128`, `0 B` spills across `sm_70`/`sm_86`/`sm_120a`), and added hybrid host prefill.
- **`@SINANJJ-tech`** (**`CUDAXceed#12`**, merged `d5f5515`): Pioneered splitting prebuilt CUDA release archives under GitHub's `<2 GiB` asset limit into 4 architecture packs (retained for the Windows `.zip` matrix, while Linux further consolidated into one `499.99 MiB` all-in-one 7-arch multicall tarball in `v1.0.1`).
- **`@USSUERNAME`** (**`CUDAXceed#10`** merged `b357f1b` / `65e5faf`, **`CUDAXceed#11`** merged `29f0705` / `e2fc31a`, **`CUDAXceed#14`** merged `b6b773d`, & **`CUDAXceed#15`** merged `b55c3cd`): Added the initial vectorized `Q4_K` GEMV fast path + community DFlash GGUF compatibility, eliminated `U+FFFD` corruption on partial UTF-8 bytes at generation limits across both MoE (`#11`) and Dense (`#14`) servers, and added DFlash `dflash.target_layers` alias & negative-ID validation during bundle discovery (`#15`).

---

## 3. Verified Dual-Platform Test Matrix

All results below are primary measurements recorded on physical hardware (zero estimates):

| Verification Target | Platform, Hardware & Conditions | Verified Result |
| :--- | :--- | :--- |
| **Linux Host-Only Build & CTest** | GCC 13.3, `-DVX_CUDA=OFF -DVX_WERROR=ON`, `-static-libstdc++ -static-libgcc` | **157/157 targets**, `0` warnings/errors, **31/31 CTest PASS** (`vx-multicall-links`, `vx-mtp-fetch-offline`, `vx-pull-offline`, `3,262` serve protocol checks) |
| **Linux 7-Arch All-In-One CUDA 12.9 Build & Packaging** | GCC 13.3 + CUDA 12.9 (`70;75;80;86;89;90a;120a`, `-DVX_WERROR=ON`, `--compress-mode=size`, `VX_MULTICALL=ON`) | **242/242 targets**, `0` warnings/errors, **31/31 CTest PASS**, `ptxas -v` **`0 B` spills** (`k_flash_spec_m8n8k4_d128_sm70` & `k_tpn_cta_torq_fused_norm_rot128`), `bin/vx` = **`545.55 MiB`** (`572,047,312` B) + 4 relative symlinks `-> vx`, `cuobjdump` confirms all 7 SMs, `ldd` `0 libstdc++.so`, tarball **`499.99 MiB`** (`524,275,482` B `<< 2 GiB`), `install.sh` symlink install PASS |
| **Live V100 Kernel Self-Checks** | Tesla V100 (`sm_70`), Linux 7-Arch CUDA 12.9 binary | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV + Native FITQ 1.0 + Volta `m8n8k4`) |
| **Live Dual-V100 TP=2 (`Qwen3-8B`)** | 2× Tesla V100-SXM2-16GB (`sm_70`), `Qwen3-8B-Q8_0.gguf`, `T=0.0` lossless | PCIe `PIX`: **`78.31 tok/s`** · NVLink `NV2`: **`114.24 tok/s`** (bit-identical, strictly lossless) |
| **Live Dual-V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB (`sm_70`), NVLink `NV2`, `gemma4-31b-win16g-dflash.gguf`, `T=0.0` lossless | **`64.47 tok/s`** (`E[τ]=2.14`, lossless; `VisionEncoder` balanced on rank-1, `free_after=5916.8 MiB`) |
| **Live V100 MoE & Dense HTTP/SSE Soak** | Tesla V100 (`sm_70`), `VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` & Dense server | `reasoning_effort="none"` & `"medium"` HTTP `200`, clean `SIGINT` shutdown (`rc=0`), Dense HTTP/SSE soak **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 Build & CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`, `--compress-mode=size`, RTX 3060 12 GB WDDM) | **242/242 steps**, `0` errors, `0` MSVC warnings, compressed `vx.exe` = **`101.03 MiB`**, **30/30 CTest PASS** (`3,262` serve protocol checks, `axd-host-tests` `0` failures, `vx-pull-offline` PASS), standalone + Windows multicall `argv[0]` dispatch PASS |
| **Live Windows RTX 3060 Functional Suite** | Windows 11, RTX 3060 12 GB (`sm_86` WDDM) | `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV), `vx gpu-kcheck --synthetic` **`0 failure(s)`**, Korean UTF-8 path `fopen_utf8` **PASS** (`0 \ufffd`), non-loopback fail-closed **PASS**, PowerShell AST **`0` errors** |
| **Pre-Release PR Review Gate** | Codex PR Review Gate v2.1 (`gpt-6.3-astra`, 3 bounded rounds) + Final Self-Audit | Round 1 (`9/9` P1 closed) · Round 2 (`4/4` P1 closed) · Round 3 clean session (`1` P0 + `7` P1 + `2` P2 closed + 2-stage Dense delegation simplification) → Final Linux/Windows `-Werror`/`/WX` + CTest + line-by-line Self-Audit **`P0=0 / P1=0`** |

---

## 4. 10-Fork Ecosystem Patch Version Bump Map (`v1.0.0 → v1.0.1`)

All 10 specialized derivative repositories are deterministically synchronized from `CUDAXceed v1.0.1` via `scripts/export_fork.py --target all --sync-existing` (verified by `tests/test_export_fork.py` — `ALL 10 TARGETS PASS`) and receive a coordinated patch bump to **`v1.0.1`**:

| Repository | Scope | Target SM (`CX_ARCH_PACKS`) | Binary / Alias | Version Bump |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ symlinks/suite) | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | Lean Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ symlinks/suite) | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | Lean Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ symlinks/suite) | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | Lean Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ symlinks/suite) | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | Lean Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ symlinks/suite) | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | Lean Dense/VLM | `sm_120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
