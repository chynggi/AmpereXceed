# AmpereXceed (한국어)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#주요-타깃-하드웨어"><img src="https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg" alt="Target: NVIDIA Ampere sm_80 + sm_86" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg" alt="CUDA 12.9 | 13.x" /></a>
  <a href="#실기-하드웨어-벤치마크"><img src="https://img.shields.io/badge/Verified-A100%20%2B%20RTX%203090%20%2B%20RTX%203060-0D9488.svg" alt="Verified Hardware" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 생태계 통합 수렴 (`AmpereXceed` · `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier`)** — NVIDIA Ampere (`sm_80` A100/CMP 170HX 및 `sm_86` RTX 30xx) 전용으로 `CUDAXceed v1.0.0` SSOT에서 동기화되었습니다.
> - **CUDAXceed v1.0.0 SSOT**에서 `fork/profile.cmake`(`ampere;portable` 팩, `VX_CUDA_ARCH=80-real;86-real`)로 1:1 동기화했습니다.
> - 기존 Ampere FITQ 1.0 + AVX-VNNI + Mistral 5 Waves 1–6 + Pixtral Vision + Gemma 4 SigLIP/Q4 FWHT 최적화를 100% 보존하면서 **DeepSeek-V4.1**, **Hyper Waves 1A–2**(`st.release.sys`/`ld.acquire.sys` LL8/LL16, zero-spill `audit_ptxas_spills.py`), **#51 토폴로지 어드바이저**, **PR #63 sparse skip-cuBLAS**, **PR #58 `logprobs`**, `/v1/embeddings`를 흡수했습니다.
> - INT4 TC 프리필, 82-SM Split-K, `fitq1_tp2_backend.cu`, `DP=2 DFlash-2`, WDDM 커밋 가드 및 경량 3개국어 WebUI가 통합된 **Dense/VLM v1.0.0**(`vx dense`)을 포함합니다.
> - Linux GCC 13.3 `-Werror` **27/27 CTest PASS**(경고 0건)를 통과했으며, 정식 `v1.0.0` 태그·배포 전 저용량/고용량 Vast.ai 실측 벤치마크를 진행할 예정입니다.
<!-- XCEED_V1_CONVERGENCE_END -->

**AmpereXceed**는 **NVIDIA Ampere (`sm_80` + `sm_86`)** 전용 독립형 C++20/CUDA 추론 엔진입니다.

**A100 40/80 GB**, **풀언락 CMP 170HX 64/80 GB**, **RTX 30시리즈 / A40 / A6000**을 타깃으로 아래 구성을 지원합니다:

- **지원 모델**: **`qwen4exp`** MoE(**Qwen3.8-Flash-Next 125.7B**, **Qwen4-35B-A3B**), **`mistral5`**(**NemoChonk-Nano-95B-A7B-Preview**), **`gemma4`**(**Gemma 4 26B-A4B MoE**).
- **커널 · 투기 디코딩**: 네이티브 **FITQ-128** · **FITQ 1.0 (`.fitq`)** 및 표준 GGUF 커널, **DFlash / DFlash2 / DMTP / Native MTP** 투기 디코딩.
- **오프로드 · 서빙**: **AVX2 / 제로카피 `mmap` CPU 오프로드**, `--lang-guard`, OpenAI/Anthropic/Ollama 호환 HTTP 서버.

**빠른 이동:** [빠른 시작](#빠른-시작) · [v0.7.3 신기능](#v073-주요-변경-사항) · [실기 벤치마크](#실기-하드웨어-벤치마크) · [멀티 GPU 최적 조합](#gpu-구성별-최적-조합-가이드-tpep--dflash2--dmtp) · [타깃 하드웨어](#주요-타깃-하드웨어) · [상세 문서](#상세-문서-안내)

---

## 빠른 시작

### 1. 빌드

#### Linux (`x86_64`, CUDA 12.9 / 13.x, GCC 13+ 또는 Clang 17+)

```bash
# 기본 릴리즈 빌드 (GA100 sm_80 + 소비자/워크스테이션 sm_86 동시 포함)
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j

# 선택: GA100 단독 고속 빌드 (클라우드 A100 / CMP 170HX 전용)
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# 선택: 호스트 단위 테스트 (14/14 CTest, GPU 불필요)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### Windows (`x86_64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.9 / 13.x)

```powershell
# "x64 Native Tools Command Prompt for VS 2022" (nvcc PATH 포함)에서 실행
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCX_CUDA_ARCH="80-real;86-real"
cmake --build build-cuda --parallel 8

# 호스트 단위 테스트 실행
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

### 2. 양자화 모델 및 `B=16` 드래프터 다운로드

```bash
# 큐레이션 Hugging Face 프리셋 목록 확인 (FITQ-128 모델 + B=16 DFlash2/DMTP)
./build-ampere/vx pull --list

# Qwen4-35B-A3B FITQ 4.2bpw + 자체 증류 B=16 DFlash2 (T=0.7 최적화는 qwen4-dmtp-b16)
./build-ampere/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
```

### 3. 커널 및 프롬프트 무결성 검증

```bash
# 합성 GPU 커널 자가 점검 (sm_80 / sm_86 모두 0 failure)
./build-ampere/vx gpu-kcheck --synthetic

# 벤치마크 프롬프트 SHA-256 검증 (72/72 파일)
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 4. 점검 · 대화 · 서빙 · 벤치마크 실행

```bash
# GPU 프로브 및 VRAM/오프로드 계획 확인
./build-ampere/vx probe
./build-ampere/vx plan /path/to/model-00001.gguf --notice

# 터미널 대화형 실행 (엄격 무손실 그리디)
./build-ampere/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama 호환 HTTP 서버 (Pure-PCIe / NVLink Auto-TP + Zero-Copy DFlash2)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-ampere/vx serve ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# 순수 프리필 벤치마크 (f16 KV, TTFT 분리 측정)
./build-ampere/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4
```

```powershell
# Windows 서빙 실행 예시 (PowerShell)
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## `v0.7.3` 주요 변경 사항

- **Mistral 5 Ampere `sm_86` 커널·오프로드 대개편 (Waves 1–5, PR #52)**:
  - **Flash-422B & Nano-95B Ampere 커널**: `K <= 8192` FWHT, `Q_l = 32` MQA 256-스레드 타일링, 0-스필 `concat2`/`rot`, Gram-16L GDP 프리필, Double-FP16 TC MQA 디코드, FITQ 1.0 `cp.async` 파이프라이닝, `plain8` 32× 병합 SMEM 에필로그, SIMD `t5` 디코드, `match_any` DSA Top-K.
  - **오프로드 · 메모리 효율화**: 바이트당 인기도(pop/byte) 기반 VRAM+RAM 패킹, `AVX-512VL+VNNI` 256-bit CPU 하이브리드 커널, Shortcut-MoE 중첩(`VX_M5_OVERLAP_SC`), 32K 1-스윕 슈퍼청크 프리필(`VX_M5_SUPER_CHUNK`), `PrefetchVirtualMemory` + 토큰 임베딩 LRU, Linux 대용량 RAM 고정 안전 가드(`VX_M5_PIN_PCT`), `K32V16` 프리필 FP32-K 정밀도 보존.
- **Mistral 5 Wave 6 하이브리드 오프로드 & WDDM 튜닝 (PR #53)**:
  - **Intel VEX `AVX-VNNI`(`CpuIsa::AvxVnni`) + 단일 소스 SIMD `.inl` 통합**: `AVX-512VL+VNNI`·`AVX2`와 함께 런타임 분기 `_mm256_dpbusd_avx_epi32`를 추가하고 7종 16×16 타일 디코더·VNNI 마이크로커널을 단일 소스로 중복 제거.
  - **추가 DMA 없는 프롬프트 시드 VRAM LRU + `MissBurstBudget`**: 버스트 승격 제한이 포함된 통합 디코드/검증 LRU 플래너와 일반·슈퍼청크 프리필 공용 VRAM 사전 예열.
  - **제로카피 Mapped Pinned GPU↔CPU 핸드오프 + Coherent Reduce + WDDM 튜닝**: `st.global.wt.u32` mapped 라우터/`z_a8` 게시, `ld.global.cv` 일관성 직접 호스트 리덕션(스필 `0 B`), WDDM 커맨드 버퍼 즉시 플러시(`flush_wddm_stream`), Windows WDDM 오프로드 시 자동 eager MTP 적용(RTX 3060 12GB 95B 8.9% VRAM 기준 `code_c1` 웜 **13.54 → 24.14–32.83 tok/s** / 콜드 **4.41 → 10.49–16.71 tok/s**, `structured_c1` 웜 **35.08 → 42.06–48.02 tok/s** / 콜드 **9.65 → 18.28–22.08 tok/s**, `vx-prefill` 4K **1,010.8 tok/s**).

<details>
<summary><b>이전 릴리스 주요 성과 (<code>v0.7.2</code> · <code>v0.7.1</code> · <code>v0.7.0</code> · <code>v0.6.1</code> · <code>v0.6.0</code> · <code>v0.5.0</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code>)</b></summary>

### `v0.7.2` — 네이티브 Mistral 5 Pixtral 비전, 비전 메모리·디스크 절감 & REAP/프루닝 MoE 지원

- **네이티브 Mistral 5 / NemoChonk Pixtral 비전 인코더 (CPU + 1레이어 CUDA 스트리밍)**:
  - 30레이어 Pixtral ViT(`VisionArch::Mistral5`), 인접 쌍 2D 축 RoPE, `Mistral3PatchMerger`, `vision_language_adapter` 지원.
  - 내장 FITQ 1.0 및 단독 GGUF `mmproj` 양쪽 지원, Tekken `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` 서빙, 상주 VRAM `0 B` 스트리밍 제공.
  - 불변 참조 카운트 `VisionWeights`로 동시 이미지 인코딩·절전(`sleep()`) 경쟁을 원천 차단하고 FITQ companion SHA-256 검증 추가.
  - `--vision-max-tokens` 엄격 상한 및 `/v1/models/swap` 포함 Qwen 4·Gemma 4·Mistral 5 3개 백엔드 공통 `mmproj` 사전 호환성 검사 통합.
- **비전 RAM·VRAM·디스크 절감 및 무손실 FITQ 비전 스트리퍼**:
  - 기본 지연 로딩(`VX_VISION_LAZY=1` → 텍스트 전용 서빙 시 RAM/VRAM `0 B`) 및 통합 `--no-vision` / `VX_MMPROJ=off` 제어.
  - 경량 `--vision-quant int8`(`-52%` RAM) / `q4`(`-72%` RAM) / `fp16`(`exact`/`lossless` 강제) 지원.
  - 트랜잭션 롤백·무결성 검증 지원 [`scripts/fitq_strip_vision.py`](scripts/fitq_strip_vision.py)로 `~1.56~1.70 GB` 무손실 디스크 절감.
- **REAP 및 무손실 프루닝 Mistral 5 MoE 지원**:
  - REAP 및 데드뉴런 프루닝 NemoChonk 모델을 위해 가변 전문가 수(`E in [1..512]`, 독립 `mtp_E`)와 레이어별 128-정렬 가변 `exp_ff`(`1792..7168`) 지원.

### `v0.7.1` — 프로덕션 완성도 강화 (Gemma 4 SigLIP 비전·Q4 FWHT, Mistral 5 범용 양자화, 임베딩, `n=1..16`, 런타임 LoRA 핫로드 & HTTP 하드닝)

- **Gemma 4 SigLIP 비전**: 27레이어 Gemma 4 SigLIP 비전 인코더(CPU+CUDA), 양방향 SWA 다중 이미지 어텐션, SSRF 방어 원격 `http(s)://` 이미지 패치.
- **Q4/K8V4 FWHT & 엔진 완성도**: 256-pt FWHT(`Q4`/`K8V4`), 다중 슬롯 DFlash + 스냅샷/복원, `KvTier::Ram`, `embed()`, `sleep()`/`wake()`.
- **Mistral 5·Qwen 4 완성도**: Mistral 5 범용 GGML 양자화 및 통합 4-상태 `KvRamPolicy` 지원.
- **OpenAI / HTTP 엔드포인트**: `POST /v1/embeddings`, `GET /slots`, `GET /props`, Prometheus 히스토그램, HTTP Keep-Alive.
- **서빙 기능 확장**: `n=1..16` 다중 후보, 런타임 LoRA 핫로드/언로드(`POST /v1/lora`), 폴백 토크나이저/템플릿 추가.

### `v0.7.0` — 네이티브 Ampere `Gemma 4 26B-A4B` MoE + `DFlash B=16`, 포터블 Linux 릴리스 & 고속 `mmap`/RQ-Cache 기동

- **네이티브 `gemma4` 엔진**: `general.architecture == "gemma4"` 전용 `sm_80`/`sm_86` CUDA 엔진(`25` SWA `hd=256, win=1024` + `5` Global `hd=512, K==V, 25% p-RoPE`).
- **MoE · 오프로드**: `128E/8A` MoE + 병렬 GeGLU FFN, 30종+ GGML 양자화, 7종 KV, 3-Tier 오프로드, PCIe `TP+EP`.
- **드래프터 · 서빙**: 네이티브 `z-lab/gemma-4-26B-A4B-it-DFlash`(`B=16`), SentencePiece-BPE, `<|channel>thought`, `<|tool_call>` 지원.
- **포터블 패키징**: Ubuntu 22.04 Linux 타르볼(`glibc <= 2.35`, 정적 `libstdc++`, `ldd`/`readelf` 게이트), 공식 [`Dockerfile`](Dockerfile), [`scripts/package_windows_release.ps1`](scripts/package_windows_release.ps1).
- **소비자 OOB · 고속 기동**: 8–12 GB 소비자 GPU OOB 기본값(`slots=1`, `ctx=8K/16K`), `VX_RQ_CACHE=1`, 제로카피 `VX_MMAP_OFFLOAD=auto`.

### `v0.6.1` — 실사용 교차 감사 안정화 (P0 4건 + P1 23건)

- **커널 · 엔진 수정**: `qwen4exp` `hc_mix` `R>16` 인자 반전, `mistral5` FITQ 1.0 LRU 슬랩 동기화, `mistral5` `mtp_draft_batch_impl` 경계 클램프 수정.
- **서버 수명 주기**: `vx serve` 종료 UAF 수정, `ApiLease` 논블로킹 `/v1/models/swap`, `--swap-dir` 경계 검증.
- **가드 · 툴 스트리밍**: FITQ/Mistral 5 무손실 `[THINK]`/`Json` 가드, 지연 `[TOOL_CALLS]` GBNF, XML 툴콜 스트리밍 및 `shared_prefix` 재사용.
- **플랫폼 안정화**: `O(W)` 페널티, Windows WDDM VRAM 이중 차감 해소, 5개 바이너리 UTF-8 매니페스트, `--mmproj` VRAM 예산, CUDA 13.3+ `fitq.h` 헤더 보강.

### `v0.6.0` — 네이티브 Ampere `Mistral 5` (`NemoChonk-Nano-95B`) + FITQ 1.0 + PCIe `TP+EP`

- **아키텍처 (`sm_80`/`sm_86`)**: `general.architecture == "mistral5"` (`40`블록: `32 GDP + 8 Sparse MQA+DSA`, `4 Dense ReLU² + 28 Latent Shortcut MoE [512E/10A] + 8 Mixer-only`).
- **가중치 포맷**: 로드 타임 리패킹 없는 **네이티브 FITQ 1.0 (`.fitq`)** + GGUF **FITQ-128 (`58..63`)** + 표준 GGUF(`Q8_0`/`BF16`/`F16`/`F32`).
- **연산 · 오프로드**: Layer-First 슈퍼청크 프리필, `128×128` IMMA, 워프셔플 FWHT-256/512/1024, GPU+CPU AVX2 하이브리드 오프로드.
- **PCIe 프리필 AllReduce**: Zero-Sync Mapped-Host FP16 AllReduce(`2× RTX 3090` PCIe `4K` **`4,247.5 tok/s`**, `3.46×`).
- **PCIe 디코드 AllReduce**: Coalesced `LL128-F16` 호스트링 AllReduce(무손실 MTP 피크 **`222.8 tok/s`**, 10종 평균 **`162.5 tok/s`**).
- **투기 · 토크나이저**: `Q4` 드래프트 LM 쇼트리스트, CUDA Graphs, Suffix 2.0, **Tekken v15** rank-BPE + `[THINK]` / `[TOOL_CALLS]` / `strict:true` 서빙.

### `v0.5.0` — Suffix 2.0, 비대칭 KV + TurboQuant QJL, HiCache L2/L3 & 무중단 Hot-Swap

- **Suffix Decoding 2.0** (`SharedSuffixPool` 256K 링): `--no-drafter` 코드 편집 **`+43.5%` (`T=0.0`) / `+41.2%` (`T=0.7`)**, 드래프터 VRAM `0 MB`.
- **비대칭 KV & TurboQuant**: `--kv k16v8`(`-23%`), `--kv k8v4`(`-57%`), `Q4` 1-bit QJL 잔차 보정(3.4K 문서 탐색 **F16과 100% 일치**).
- **Radix `HiCache` L2 RAM + L3 NVMe (`--prefix-cache-dir`)**: 서버 재시작 후에도 3.4K TTFT **`5.4×`** 가속(비트 일치).
- **오버랩 · VRAM 정책**: `VX_ASYNC_OVERLAP`, `S3-FIFO`/`LRFU` L1 VRAM, HOBBIT 혼합정밀(`--opt-in hobbit`).
- **LoRA · 무중단 교체**: 런타임 GGUF LoRA(`--lora`, `/v1/lora`) 및 무중단 Hot-Swap(`POST /v1/models/swap`, `vx ctl swap`).

### `v0.4.2` / `v0.4.1` / `v0.4.0` — Grammar 점프, Anthropic API, 품질 근본 수정 & OOB 프리필

- **`v0.4.2`**: 무손실 Grammar/Tool Jump-Forward(`+22~24%` Guided JSON), 네이티브 Anthropic Messages API(`POST /v1/messages`, `/count_tokens`), `Top-N-Sigma` 및 `XTC` 샘플러.
- **`v0.4.1`**: 한국어 대화 전용 영문 혼입 억제(`--ko-en-penalty on`, 기본 `off`, `AI`/`GPU`/`VRAM`/`cm` 보존 및 영문·코딩·JSON·툴콜 자동 해제; [품질 가이드](docs/QUALITY_GUIDE.ko.md)).
- **`v0.4.0`**:
  - 안전 OOB 샘플링(외국어 혼입 `292자 → 0자`) 및 엄격 무손실 `--mode default`.
  - 통합 `sm_80+` `pf_hi` OOB 프리필(RTX 3090 `2.64×` `7,715 tok/s`, RTX 3060 `+87%` `2,843 tok/s`), Grouped-MoE FITQ & S3 라우트 퓨전(`T=0.7` 산문 `+39~49%`).
  - OOB 경량 `DMTP`(`-426 MB`), 동적 `slot_lend`, `5.5×` 고속 9-TU 병렬 빌드.

</details>

---

## 실기 하드웨어 벤치마크

모든 디코드 수치는 표준 **`sparkDash` (EN) + `sparkDash-KO`** 세트([`benchmarks/prompts/qwen4_35b/`](benchmarks/prompts/README.md)) 기준입니다:

- **디코드**: **워밍업 제외 Best-of-3 (`--reps 4`)**, `invariance_mismatches = 0`으로 측정했습니다.
- **순수 프리필**: `vx-prefill` (`f16 KV`)로 TTFT와 분리 측정했습니다.

### 1. NVIDIA A100-SXM4-80GB (`1×` & `2× NVLink 3.0`, `sm_80`, All-HBM)

#### Qwen4-35B-A3B (`VX-Qwen4-35B-A3B-KO-FITQ`, `4.2bpw` / `5.1bpw`, `B=16` DFlash2 & DMTP)

| 워크로드 (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) | 비고 |
| :--- | ---: | ---: | :--- |
| **EN 구조화 (`T=0.0`, `--no-relax`)** | **799.8** / 765.4 tok/s | **697.1** / 653.6 tok/s | 엄격 무손실 (`E[τ]=9.85`) |
| **KO 구조화 (`T=0.0`)** | 770.7 / **796.0 tok/s** | 667.1 / 650.3 tok/s | `5.1bpw` 엄격 무손실 `795.1 tok/s` |
| **EN / KO 코드 (`T=0.0`)** | **736.9–788.2** / **764.9–755.0 tok/s** | **710.2–641.2** / 641.1–609.7 tok/s | `E[τ]=9.1–10.7` |
| **EN 코드 (`T=0.7` 무손실 샘플링)** | **673.9–698.3 tok/s** | **590.9–558.5 tok/s** | 자체 증류 `DMTP B=16` (`+16–27%`) |
| **EN / KO 산문 (`T=0.0`)** | **375.3–364.2** / **333.7–337.2 tok/s** | 312.2–309.6 / 282.4–265.7 tok/s | `E[τ]=2.7–3.5` |
| **EN / KO 산문 (`T=0.7` 무손실 샘플링)** | **370.8–304.3** / **260.8–254.5 tok/s** | 305.6–286.4 / 210.5–223.6 tok/s | `DMTP` DFlash2 대비 `+35%` (`E[τ]=4.02`) |
| **EN / KO 자유 JSON (`T=0.0`)** | **520.0–434.0** / **576.0–553.7 tok/s** | 451.9–377.7 / 478.0–429.5 tok/s | 비제약 JSON 생성 |
| **EN / KO Grammar JSON (`T=0.0`)** | **379.2–328.9** / **356.1–347.0 tok/s** | 347.7–294.8 / 335.3–320.1 tok/s | JSON Schema GBNF 무손실 |
| **다중 요청 `C8` 구조화 (8명 동시)** | **1,314 / 1,275 tok/s** *(steady 1,194/1,156)* | **946.9 / 913.2 tok/s** | Batched `DFlash2`, 유저당 `149 tok/s` |
| **순수 프리필 `4K` (`pf_hi`)** | **18,237 / 17,667 tok/s** *(0.23 s)* | **13,247 / 12,776 tok/s** *(0.31 s)* | `vx-prefill`, `f16 KV`, `0 fail` |
| **순수 프리필 `16K` (풀가속 / 표준)** | **18,952** *(16,470)* / **18,512** *(15,833)* | **14,028** *(11,894)* / **13,897** *(11,534)* | `0.86 s` (`2×`) / `1.17 s` (`1×`) |
| **순수 프리필 `32K` (풀가속 / 표준)** | **18,809** *(15,893)* / **18,429** *(14,981)* | **14,176** *(11,424)* / **13,999** *(11,155)* | `1.74 s` (`2×`) / `2.31 s` (`1×`) |

#### Qwen3.8-Flash-Next 125.7B (`VX-P6-Uncensored-FITQ`, `4.2bpw` KL `0.0074` & `5.1bpw` KL `0.0029`, `100%` 무손실)

| 워크로드 (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) | 비고 |
| :--- | ---: | ---: | :--- |
| **EN / KO 구조화 (`T=0.0`)** | 522.1–530.1 / **552.5–547.0 tok/s** | 429.1–352.7 / **453.7–378.2 tok/s** | `E[τ]=12.8–13.5` (`R=12`, `B=16`) |
| **EN / KO 코드 (`T=0.0`)** | 504.2–**522.1** / 474.9–**521.5 tok/s** | 417.7–362.8 / 383.6–373.3 tok/s | `T=0.7` EN 코드 `475.6 / 458.8 tok/s` |
| **EN / KO 산문 (`T=0.0`)** | **297.5**–266.5 / **232.0**–223.5 tok/s | 233.4–207.7 / 186.0–140.5 tok/s | `T=0.7` `213.9 / 220.8` (`DMTP` KO +18.5%) |
| **EN 자유 / KO Grammar JSON** | **449.4–437.2** / **368.4–330.0 tok/s** | 357.0–295.8 / 272.9–245.3 tok/s | `DMTP` 자유 JSON `+33%` |
| **다중 요청 `C8` 구조화 (8명 동시)** | **819.6 / 782.8 tok/s** *(steady 740.5/705.4)* | **531.0 tok/s** *(4.2bpw)* | Batched `DFlash2`, 유저당 `92.6 tok/s` |
| **순수 프리필 `4K` (`pf_hi`)** | **10,421 / 10,015 tok/s** *(0.39 s)* | **7,106** / 3,280* tok/s | *5.1bpw 단일 80GB는 RAM 오프로드 |
| **순수 프리필 `16K` / `32K` (풀가속)** | **11,888 / 11,811 tok/s** *(4.2bpw)* | **8,261 / 8,361 tok/s** *(4.2bpw)* | `5.1bpw` `2×`: `11,510 / 11,432 tok/s` |

### 2. 소비자 플래그십 — `1×` & `2× NVIDIA RTX 3090 24GB` (`sm_86`, PCIe 4.0 x16, Linux)

#### Qwen4-35B-A3B (`v0.4.0`, `1× RTX 3090`, OOB 엄격 무손실 기본값, 외국어 혼입 `0건`)

`4.2bpw`는 **100.0% All-VRAM**(`misses = 0`), `5.1bpw`는 라우티드 전문가 **93.6–93.8% (`slots=8`, OOB 경량 DMTP `q4=2`) / 99.6% (프리필)**가 VRAM에 상주합니다.

| 워크로드 (`sparkDash EN / KO`, OOB 무손실) | `4.2bpw` (`100%` VRAM) | `5.1bpw` (`93.6–99.6%` VRAM) | 비고 |
| :--- | ---: | ---: | :--- |
| **EN 구조화 (`T=0.0`, OOB 무손실)** | **636.6 tok/s** *(TTFT 52 ms)* | **544.0 tok/s** *(TTFT 62 ms)* | `relax=0` 기본 (`DMTP` 5.1bpw `483.0`) |
| **KO 구조화 (`T=0.0`, OOB 무손실)** | **639.3 tok/s** *(TTFT 67 ms)* | **541.6 tok/s** *(TTFT 81 ms)* | 엄격 무손실 (`invariance = 0`) |
| **EN / KO 코드 (`T=0.0`, OOB 무손실)** | 493.6 / **605.0 tok/s** | 487.3 / **514.1 tok/s** | KO 코드 `v0.3.2` 대비 **`+6.0% / +4.2%`** |
| **EN / KO 산문 (`T=0.0`, OOB 무손실)** | 222.9 / **230.8 tok/s** | 243.7 / 214.2 tok/s | KO 산문 `4.2bpw` **`+5.6%`** |
| **EN 자유 JSON (`T=0.0`)** | **393.2 tok/s** *(TTFT 80 ms)* | **333.4 tok/s** *(TTFT 96 ms)* | `v0.3.2` 대비 **`+12.5% / +10.9%`** |
| **EN / KO Grammar JSON (`T=0.0`)** | **370.2 / 356.5 tok/s** | **308.1 / 326.8 tok/s** | 비트동일 GBNF (**EN `+9.6% / +11.8%`**) |
| **EN / KO 코드 (`T=0.7` 무손실 `DMTP`)** | **462.3 / 526.3 tok/s** | **347.8 / 437.1 tok/s** | **`+9.1% / +11.9%`** (`4.2`), **`+24.1%`** KO (`5.1`) |
| **EN / KO 산문 (`T=0.7` 무손실)** | **263.1 / 202.4** *(D2)* · **239.0 / 221.1** *(DMTP)* | **227.5 / 190.6 tok/s** *(DMTP)* | `v0.3.2` 대비 **`+39.5% ~ +48.8%`** |
| **다중 요청 `C2 / C4 / C8` 구조화** | **907.2 / 895.5 / 832.6 tok/s** | **716.4 / 741.6** *(C2/C4)* | `4.2bpw` `C2` steady **`863.0`** (`+6.8%`) |
| **순수 프리필 `4K` OOB (`Q8→FP16` / `MODE=2`)** | **7,715** *(9,163)* tok/s *(0.53 s)* | **6,904** *(8,005)* tok/s *(0.59 s)* | `v0.3.2` OOB 대비 **`2.64× / 2.54×`** |
| **순수 프리필 `16K` / `32K` OOB** | **6,992 / 6,819 tok/s** *(8,160 / 7,909)* | **6,377 / 6,248 tok/s** *(7,302)* | `vx-prefill`, `f16 KV`, `0 fail` |

#### Mistral 5 — `NemoChonk-Nano-95B-A7B-Preview` (`FITQ-4.0bpw` `.fitq`, `43.5 GB`, 엄격 무손실, `v0.6.0`)

| 워크로드 (`sparkDash EN / KO`, Best-of-3) | `2× RTX 3090` PCIe `TP+EP` *(VRAM 91%)* | `1× RTX 3090` *(VRAM 40% + AVX2)* | 비고 |
| :--- | ---: | ---: | :--- |
| **순수 프리필 `4K` / `16K` / `32K`** | **4,247.5 / 4,111.9 / 3,649.3 tok/s** | **3,143.0 / 3,092.9 / 2,979.7 tok/s** | `vx-prefill --chunk 2048` (`2×` `3.46×`) |
| **MTP 무손실 `T=0.0` (10종 평균)** | **162.5 tok/s** *(EN 180.7 / KO 144.2)* | **111.3 tok/s** *(EN 127.9)* | 기본 `host-ll128-f16` (`2×` `+28.5%`) |
| **EN / KO 구조화 (`T=0.0`, `--no-relax`)** | **222.8 / 211.0 tok/s** | **176.4 / 133.0 tok/s** | `E[τ] = 5.08` (EN) / `4.38` (KO) |
| **EN / KO 코드 (`T=0.0`, `--no-relax`)** | **188.0 / 184.7 tok/s** | **135.9 / 124.1 tok/s** | `E[τ] = 3.85` (EN) / `3.74` (KO) |
| **EN 자유 / EN·KO Grammar JSON (`T=0.0`)** | **206.9** / **159.7 · 117.7 tok/s** | **137.3** / **116.2 · 73.2 tok/s** | 엄격 JSON Schema GBNF 무손실 |
| **MTP 무손실 `T=0.7` (10종 평균)** | **140.7 tok/s** *(EN 151.1 / KO 130.3)* | **101.3 tok/s** *(EN 107.6 / KO 95.0)* | 피크 EN 구조화 `199.9` (`2×`) / `153.5` (`1×`) |
| **AR 단독 (`T=0.0`, 투기 OFF)** | **94.7 tok/s** *(EN 95.6 / KO 93.9)* | **69.2 tok/s** *(EN 69.9 / KO 68.5)* | 실모델 `gpu-kcheck` `8/8 PASS` (`bit_diffs=0`) |

### 3. 소비자 오프로드 — `RTX 3060 12GB` (`sm_86`, Windows WDDM, PCIe 3.0 x16 + 64 GB RAM)

별도 튜닝 플래그 없는 `v0.4.0` 순정 OOB 엄격 무손실(`f16 KV`, 외국어 혼입 `0건`) 결과입니다:

- WDDM 비페이징 가드와 Rung 2 `DFlash2 Q4=2`가 자동 동작합니다.
- **8-wide AVX2 회전 CPU 전문가 레인**(`11.9×` 가속)이 자동 활성화됩니다.

#### Qwen4-35B-A3B `FITQ-4.2bpw` (`32.03 GB` 모델을 `12 GB` VRAM에서 구동)

| 워크로드 (`sparkDash EN / KO`, OOB 무손실) | `DFlash2` OOB (`T=0.0`) | OOB 경량 `DMTP` | `v0.3.2` 무손실 대비 |
| :--- | ---: | ---: | :--- |
| **EN / KO 구조화 (`1→200`)** | **255.0 / 256.3 tok/s** *(TTFT 155 ms)* | **231.6 tok/s** *(EN 구조화)* | **`+3.8% / +6.3%`** (`DMTP` `-426 MB`) |
| **EN / KO 코드 (`binary_search`)** | **157.8 / 218.7 tok/s** | — | **`+20.1% / +32.7%`** |
| **EN / KO 산문 (`hash map`)** | **99.8 / 83.5 tok/s** | — | **`+19.0% / +8.7%`** |
| **EN 자유 / EN·KO Grammar JSON** | **159.4** / **151.6 · 167.0 tok/s** | — | 자유 **`+26.1%`** / Grammar **`+15.6% · +44.3%`** |
| **EN / KO 산문 (`T=0.7` 무손실)** | **90.0 tok/s** *(EN)* | **90.8 / 78.8 tok/s** | EN **`+34.0% / +35.0%`**, KO **`+14.1%`** |
| **순수 프리필 `4K` / `16K` OOB** | **`4K` `2,843.1 tok/s`** *(1.44 s)* | **`16K` `2,658.4 tok/s`** *(6.16 s)* | **`+87.0% / +80.9%`** (`H2D 13.0 GB/s`) |

- **단일 사용자 한국어 대화 체감 속도 안내 (`RTX 3060 12GB`, `FITQ-4.2bpw`)**:
  - 최고 `255+ tok/s`(구조화) · `158–219 tok/s`(코드)는 높은 투기 수락률(`E[τ]=7.5–9.8`) 구간 기준입니다.
  - 자유로운 **단일 사용자 한국어 산문 대화(`T=0.7`)**는 무손실 **`70–84 tok/s`**(`E[τ]≈2.0–2.3`)로 동작합니다(동일 12 GB 카드 llama.cpp 오프로드 대비 `2–3배`).
  - Open WebUI 등 채팅 UI 연결 시 `--lang-guard auto`로 한자 혼입을 원천 차단할 수 있습니다.
  - 긴 추론 체인은 `--max-think-tokens <N>`(또는 요청별 `reasoning_budget_tokens`)으로 깔끔하게 제어할 수 있습니다.
- **12 GB 다중 요청 `C8` (`FITQ-2.2bpw`, 8명 동시)**: **`1,032.3 tok/s` steady** (`129.0 tok/s/유저`, `1,126.7 tok/s` overlap-dec) — 단일 RTX 3060 12 GB에서 `1,000+ tok/s` 돌파!
- **추가 검증 티어 (`@embedded MTP`, `EXIT=0`)**:
  - `FITQ-2.2bpw` (`73.5%` VRAM): EN/KO 구조화 **`188.1 / 187.1`**, 코드 **`159.1 / 167.3`**, 산문 **`100.8 / 106.1 tok/s`** (`TTFT 170 ms`, `152.3 us/row`).
  - `FITQ-5.1bpw`: EN/KO 구조화 **`138.4 / 137.1`**, 코드 **`98.0 / 102.3`**, 산문 **`85.5 / 74.4 tok/s`** (`235.9 us/row`).

---

## GPU 구성별 최적 조합 가이드 (`TP+EP` + `DFlash2` / `DMTP`)

**양자화 티어 × 병렬 모드 × 투기 드래프터** 조합에 따라 실사용 속도가 **`2×~3×`** 달라집니다. 특히 **NVLink가 없는 2장 이상 PCIe 멀티 GPU**에서는 아래 원칙이 핵심입니다.

### 1. 멀티 GPU 핵심 원칙

- **`PP` 대신 All-VRAM `TP+EP` + `DFlash2`/`DMTP` 우선**:
  - `DFlash2`/`DMTP`는 타깃의 5개 중간 레이어 탭(`Qwen4-35B`: `L20/24/28/32/36`, `Flash-Next`: `L5/15/25/35/45`)을 한 랭크에서 수집해야 하므로 `PP`에서는 1-레이어 Native MTP로 폴백됩니다.
  - **`TP+EP`**(NVLink 없는 **Pure-PCIe Auto-TP** 포함)는 모든 레이어를 전 카드가 함께 실행해 **`B=16` `DFlash2`/`DMTP`**를 활성화합니다(`PP` + MTP 대비 **`+47~80%`**, 코드·구조화 최대 **`2×+`**).
- **`--stages auto`의 Pure-PCIe `TP+EP` 자동 선택**:
  - `VX_DFLASH2_MODEL=<폴더>`와 함께 `--stages auto`를 지정하세요.
  - `K ∈ {2, 4}`, `min_link >= 6.0 GB/s`, `min_spd >= 0.70 × max_spd`, 랭크별 전문가 `100%` 상주를 충족하면 `0.70×` 지연 우대로 `TP+EP`를 우선 선택합니다.
  - 폴백 없이 `TP+EP`를 강제하려면 `--stages 0,1 --parallel tp_ep`를 명시하세요.
- **`2× 12 GB` / `2× 16 GB` 사이징 팁**:
  - 큰 양자화로 `PP`/오프로드에 빠지기보다 FITQ 티어를 한 단계 낮춰 **All-VRAM `TP-2` + `DFlash2 B=16`**을 켜는 편이 훨씬 빠릅니다.
  - 단독 `DFlash2`는 미사용 `@embedded` MTP 로드를 생략해 **`~0.8 GB`** VRAM을 아끼며, 빠듯할 때 `VX_DFLASH2_Q4=2`를 추가하면 드래프터를 4비트로 압축합니다.

### 2. 내 GPU 구성별 추천 시작 조합표

| GPU 구성 | 추천 모델 (`vx pull`) | 병렬 모드 | 추천 드래프터 | 실전 운영 팁 |
| :--- | :--- | :--- | :--- | :--- |
| **1× 8 GB** (`RTX 3060 Ti / 3070`) | `qwen4-2.2bpw` *(또는 Gemma 4 `Q4_K_M`)* | 단일 `VR` 오프로드 | `@embedded` *(또는 `gemma4-26b-dflash`)* | OOB `1×8192` + `KvTier::Ram` 구제(`>=1024`); `VX_MMAP_OFFLOAD=1`로 RAM 1× 유지 |
| **1× 10–12 GB** (`RTX 3060 / 3080`) | `qwen4-4.2bpw` *(또는 Gemma 4 `Q4_K_M`)* | 단일 `VR` 오프로드 | `qwen4-dflash2-b16` *(코드)* / `@embedded` *(산문)* | OOB `1×16384`; `HOST_EMB` 자동 적용, `VX_RQ_CACHE=1` 고속 재기동, AVX2 CPU 레인 OOB |
| **1× 24 GB** (`RTX 3090/A5000`) | `qwen4-4.2bpw` / `3.4bpw` / Gemma 4 `Q4_K_M` | 단일 All-VRAM | `qwen4-dflash2-b16` / `dmtp-b16` / `gemma4-26b-dflash` | 단일 GPU Zero-Copy; 긴 ctx·`mmproj` 병행 시 `3.4bpw` 권장 |
| **2× 12 GB PCIe** (`2× RTX 3060 / 3080 Ti`) | **`qwen4-3.4bpw`** / **Gemma 4 `Q4_K_M`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`gemma4-26b-dflash`** | Windows WDDM 여유 부족 시 `VX_DFLASH2_Q4=2` 권장 |
| **2× 16–24 GB PCIe** (`3090/A4000/A5000`) | **`qwen4-5.1bpw`** / **Mistral 5 `FITQ-4.0`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`dmtp-b16`** / `MTP` | 고정밀 All-VRAM `TP-2` + `B=16` 드래프터 조합 |
| **4× 16–24 GB / 2× 40–48 GB** | `flash-3.4bpw` / `4.2bpw` *(125.7B)* | **Auto-TP (`TP-4`/`2`)** | `flash-dflash2` / `flash-dmtp-b16` | 여분 카드(`N+1`)가 있으면 `VX_DFLASH2_DEVICE=<보조GPU>`로 비동기 드래프팅 |
| **1× 64–80 GB** (`CMP 170HX / A100-80G`) | `flash-3.4bpw` *(64G)* / `4.2bpw` *(80G)* | 단일 All-HBM | `flash-dflash2` / `flash-dmtp-b16` | 또는 `1× A100`에서 `qwen4-4.2bpw` (`697.1 tok/s`) |
| **2× 80 GB NVLink** (`2× A100-SXM4`) | `qwen4` / `flash` (`4.2` 또는 `5.1bpw`) | **NVLink `TP-2`** | `dflash2` *(T=0/C8)* / `dmtp-b16` *(T=0.7)* | 단일 `799.8` (Qwen4) / `552.5 tok/s` (Flash-Next), `C8` `1,314 tok/s` |

> `vx serve` 기동 로그에서 `(TP-EP-2)` / `(TP-EP-4)` 표시(`falling back to single card` 경고 없음)와 `dflash2: LIVE engine loaded`를 확인하세요.

```bash
# 1× RTX 3070 8 GB 원라이너 (OOB 1×8192 + 1× RAM mmap + Open WebUI lang-guard)
VX_MMAP_OFFLOAD=1 \
  ./build-ampere/vx serve ./models/qwen4-2.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw-00001-of-00002.gguf \
  --lang-guard auto --max-think-tokens 2048 --host 127.0.0.1 --port 8080

# 2× RTX 3060 12 GB PCIe — All-VRAM TP-2 + DFlash2 B=16 (Gemma 4 26B-A4B + gemma4-26b-dflash도 동일 방식)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 VX_DFLASH2_Q4=2 \
  ./build-ampere/vx serve ./models/qwen4-3.4bpw/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw-00001-of-00002.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

### 3. 드래프터 선택 한눈에 보기

- **`DFlash2 B=16`** (`qwen4-dflash2-b16` / `flash-dflash2`) — **기본 추천**:
  - `T=0.0`, 코딩, 구조화 출력, Grammar JSON, 다중 요청(`C8`) 최강.
  - 미사용 `@embedded` MTP 생략(`~0.8 GB` 절약).
- **`DMTP B=16`** (`qwen4-dmtp-b16` / `flash-dmtp-b16`) — **`T=0.7` 무손실 샘플링 최강**:
  - 창작 산문·자유 JSON 최강(`T=0.7`에서 `+16~35%`).
  - `@embedded` 또는 `mtp.vxd`의 `T1` 예측을 조건으로 사용.
- **Native MTP 단독** *(`VX_DFLASH2_MODEL` 미설정; 자동 탐색 또는 `--drafter @embedded` / `mtp.vxd`)*:
  - 추가 VRAM 부담 최소; `PP` 환경이나 8–12 GB 단일 카드 산문용.

---

## 주요 타깃 하드웨어

- **GA100 (`sm_80`)**:
  - **NVIDIA A100 40/80 GB**(PCIe 4.0 / SXM4 NVLink 3.0 `600 GB/s`, 108 SMs, 164 KB SMEM/SM).
  - **풀언락 CMP 170HX 64/80 GB**(70 SM SW 언락 / 108~128 SM VFI 풀언락, `~1,493–1,900 GB/s` HBM2e).
- **소비자 / 워크스테이션 Ampere (`sm_86`)**:
  - **RTX 3050~3090 Ti / RTX A2000~A6000 / A40**(`100 KB` SMEM/SM, 풀레이트 `m16n8k32` INT8 TC).
  - 기본 `CX_CUDA_ARCH="80-real;86-real"`로 `sm_80`과 동시 빌드.
- **플랫폼**:
  - **Linux `x86_64`**(`AVX2`/`AVX-VNNI`/`AVX-512`, CUDA 12.9 / 13.x, GCC 13+ 또는 Clang 17+).
  - **Windows `x86_64`**(MSVC 2022 + Ninja + CUDA 12.9 / 13.x, WDDM 안전 VRAM 가드).
- **모델**:
  - **`qwen4exp`**: `Qwen3.8-Flash-Next 48L/512E`, `Qwen4-35B-A3B 40L/256E` (38종 포맷).
  - **`mistral5`**: `NemoChonk-Nano-95B-A7B-Preview` (네이티브 `.fitq` + GGUF FITQ-128 + `Q8_0`/`BF16`/`F16`/`F32` + `mistral5_mtp`).
  - **`gemma4`**: `Gemma 4 26B-A4B-it` MoE (30종+ 표준 GGUF + `z-lab/gemma-4-26B-A4B-it-DFlash` `B=16`).

---

## 상세 문서 안내

| 문서 | 내용 |
| :--- | :--- |
| **[docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)** | 외국어 혼입 방지, `--lang-guard`, `--ko-en-penalty` 및 권장 샘플링 설정 |
| **[profiles/ampere/README.md](profiles/ampere/README.md)** | 카드별 VRAM 예산, Pure-PCIe Auto-TP 판정 조건(`--parallel tp_ep`, `VX_DFLASH2_Q4`), 실측표 |
| **[docs/MODELS.md](docs/MODELS.md)** | Qwen3.8-Flash-Next, Qwen4-35B, Mistral 5 및 DFlash2/DMTP 전체 카탈로그 |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`, 엄격/완화 규칙 및 `--opt-in` 옵션 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 전체 CLI 플래그 및 공개 `VX_*` 환경변수 레퍼런스 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | 내부 엔진 아키텍처 및 Ampere 팩 가이드 |

---

## 라이선스

MIT — [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
