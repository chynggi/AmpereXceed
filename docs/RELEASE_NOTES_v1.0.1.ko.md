# CUDAXceed v1.0.1 릴리즈 노트 — 올인원 7-아키텍처 Linux CUDA 타볼, 커뮤니티 GGUF 커널 및 에이전트 서빙 하드닝

<p align="center">
  <a href="RELEASE_NOTES_v1.0.1.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.1**은 `CUDAXceed`와 **10개 특화 파생 저장소 전체**(`VoltaXceed`, `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` 및 5개 경량 `*-Dense` 포크)에 동시 반영되는 첫 생태계 통합 패치 릴리즈입니다. `v1.0.0`을 기반으로 멀티콜 `vx` + fatbin 압축을 통한 단일 올인원 7-아키텍처 포터블 Linux CUDA 12.9 타볼(`499.99 MiB << 2 GiB`), 벡터화 커뮤니티 GGUF 고속 GEMV 커널(전 6개 아키텍처 `0 B` 스필), 프로덕션 코딩 에이전트 및 HTTP 서버 하드닝, Windows UTF-8 / WDDM TDR / 호스트 RAM 안전성 보강, 그리고 기여자 4명의 병합된 커뮤니티 PR 7건을 제공합니다.

---

## 1. 주요 변경 사항

### 1.1 단일 올인원 7-아키텍처 포터블 Linux CUDA 타볼 (`499.99 MiB << 2 GiB`) 및 릴리즈 DX

- **멀티콜 `vx` 바이너리 + 상대 심볼릭 링크 (`VX_MULTICALL=ON` Unix 기본, `src/cli/multicall.h`, `vx_main.cpp`, `vx_{serve,spec,tier,pf}_main.cpp`, `CMakeLists.txt`)**: `vx-serve`, `vx-spec`, `vx-tier`, `vx-prefill`을 `argv[0]` 베이스네임으로 디스패치하는 단일 `bin/vx` 바이너리(7개 SM 통합 `545.55 MiB`)로 통합하고 4개 형제 명령을 2바이트 상대 심볼릭 링크(`-> vx`)로 설치해 5× CUDA fatbin 중복을 제거했습니다. Windows는 독립 `.exe` 타깃(`VX_MULTICALL=OFF`)을 유지하면서도 MSVC `/W4 /WX` 아래 멀티콜 디스패치 코드(`VX_MULTICALL_EMBED=1`)를 컴파일 검증하며, 경량 `CX_MODEL_SCOPE=dense` 포크는 영향받지 않습니다.
- **CUDA Fatbin 압축 (`VX_CUDA_FATBIN_COMPRESS=ON`)**: `CMakeLists.txt` 및 Dense 포크 CMake 템플릿(`scripts/export_fork.py`)에 CUDA `>= 12.9`용 `--compress-mode=size`(구버전 CUDA용 `-Xfatbin=-compress-all`)를 적용해 단일 7-아키텍처 Linux 타볼을 **`499.99 MiB`**(`524,275,482` B), Windows `sm_86` `vx.exe`를 **`101.03 MiB`**로 축소했습니다.
- **올인원 7-아키텍처 Linux 패키징 및 4-샤드 병렬 CI (`.github/workflows/release.yml`, `scripts/ci_cuda_shard.py`, `scripts/install.sh`)**:
  - 기존 Linux 4-팩 분할을 단일 올인원 7-아키텍처 타볼 **`cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz`**(`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`, `glibc <= 2.35`, 정적 `libstdc++`)로 통합해 `V100 + RTX 3090`, `RTX 3090 + RTX 5090`, `RTX 4090 + RTX 5090` 같은 세대 혼합 이종 멀티-GPU 구성을 별도 설정 없이 즉시 지원합니다.
  - 결정론적 4-샤드 `.cu.o` 병렬 컴파일(`scripts/ci_cuda_shard.py`, 실측 CUDA 재컴파일 `0`회 검증) 결과를 단일 링크·CTest·패키징 잡으로 합류시켜 4-vCPU GitHub Actions 러너가 360분 제한 이내에 여유롭게 완료되도록 구성했습니다.
  - Windows CI는 4-팩 + 호스트 `.zip` 매트릭스(`--compress-mode=size` 적용, 각 `<2 GiB`)와 갱신된 `scripts/package_windows_release.ps1`을 유지합니다.
  - `scripts/install.sh`가 `readlink` + `ln -snf`로 상대 심볼릭 링크를 보존하고 11개 저장소 전체에서 모든 `grep`에 `--` 가드를 적용하도록 보강했습니다.
- **통합 버전, `vx pull`, 번들 자동 탐색 및 CLI 동등성**:
  - `src/core/version.h`(`VX_VERSION_STR = "1.0.1"`, `print_version_banner`)를 추가하고 `CMakeLists.txt`, `scripts/export_fork.py`, 10개 `fork/profiles/*.cmake`를 `1.0.1`로 통일했습니다.
  - `scripts/vx_pull.py`, `scripts/install.ps1`, `Dockerfile`, `src/dense/cli/bundle_hub.cpp`에 자릿수 일치 4/5/6자리 분할 GGUF 정규식과 fail-closed `1..N` 무결성 검증을 통합했습니다. 자동 번들 탐색(`src/serve/bundle_discovery.cpp`), `--config` 병합 전 CLI 별칭 정규화(`src/serve/cli.cpp`), Dense 위임 전 `--kv`/`--kv-mode`(`int4`, `i4`, `kv_fp16`, `kv_int8`, `kv_q4`, `f32`, `k32`) 정규화(`src/cli/vx_main.cpp`, `src/dense/cli/axd_main.cpp`), 그리고 4개 Dense CLI 명령(`run`, `serve`, `chat`, `bench-serve`) 전반에서 GGUF 오픈 전 `is_dflash_safetensors_dir()`를 확인하는 공용 `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()`를 도입했습니다.
  - 4개국어 147종 `karwin7664/*` Hugging Face 카탈로그 및 `scripts/sync_hf_catalog.py`(`a6e40e4`), 단일 오프로드 V100에서의 `Mistral 5` 장문 프리필·디코드 가속(`34196a9`)을 포함했습니다.

### 1.2 서버, 코딩 에이전트 및 WebUI 하드닝

- **멀티 프로토콜 에이전트 API 및 논블로킹 SSE 큐**: MoE(`src/serve/`) 및 Dense(`src/dense/server/`) 서버 전반에서 OpenAI `/v1/chat/completions` · `/v1/responses`, Anthropic `/v1/messages`, Ollama `/api/chat` · `/api/generate`를 강화하고 구조화된 `context_length_exceeded` 오류 코드를 반환합니다. Dense SSE 5개 경로 전체를 요청별 `BoundedStreamQueue`(`src/dense/server/openai_server.{h,cpp}`, HTTP 워커가 복원된 `kSendTimeoutMs = 30000`으로 `::send()` 수행)로 분리해 지연된 클라이언트가 GPU 스케줄러 스레드를 절대 막지 않도록 했으며, `src/serve/{sched.{h,cpp},openai.cpp}`에서 스케줄러 스레드가 `kv_total_pages`/`kv_free_pages`를 뮤텍스 보호 `SchedStats`에 게시해 락-안전 `Api::health()`를 보장합니다.
- **엄격한 Qwen4 Jinja `reasoning_effort` 및 Gemma 4 `continue_final` 수정**: 엄격한 Qwen4 Jinja 템플릿에서 `"none" -> "off"`, `"medium" -> "high"` 매핑과 `enable_thinking` 충돌 해소를 자동화했고(`src/serve/openai.cpp`), Gemma 4 `continue_final == true`(`src/dense/server/openai_server.{h,cpp}`)에서 `Gemma4OutputStreamParser`가 `reasoning_content`로 오분류하지 않고 본문(content) 상태로 시작하도록 수정했습니다.
- **Fail-Closed 인증, 정상 종료, UTF-8 절단 및 배치 스케줄러**: 비루프백 바인딩(`--host 0.0.0.0`) 시 `--api-key <key>` 또는 `VX_API_KEY`(격리 로컬 컨테이너용 명시적 `--allow-unauthenticated` 옵션; `GET`/`HEAD` `/api/version` 유지)를 필수화했습니다. 활성 HTTP Keep-Alive 소켓 환경에서의 정상 `SIGINT`/`SIGTERM` 종료(`rc=0`), 토큰 한계 UTF-8 절단 시 `U+FFFD` 제거(`0 \ufffd`), KV 풀 상한 부근 허위 `503 kv_pool_exhausted`를 방지하는 `src/dense/spec/batch_scheduler.{h,cpp}` 슬롯별 DFlash `step_adv` 클램프를 적용했으며 `tests/serve_protocol_fixture.cpp`를 **`3,262`개 검증**으로 확장했습니다.

### 1.3 커뮤니티 GGUF 커널, 로더, Windows 및 멀티-GPU 안정성

- **벡터화 커뮤니티 GGUF 고속 GEMV 커널 (전 6개 아키텍처 `0 B` 스필)**: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `Q4_0`용 벡터화 고속 GEMV 커널(`src/dense/kern/gpu_ggml_dequant_sm86.cuh`, `src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`)을 추가해 `sm_70/75/80/86/89/120a` 전체에서 `0 B` 스필을 달성하고 **`196/196` Fast-GEMV 스윕** 및 **`30/30` Suite 7a**를 통과했습니다(`src/dense/cli/axd_kcheck.cu`).
- **GGUF 로더, Gemma 3 SWA 및 멀티-GPU `TP`/`PP` 안전성**: Gemma 3 스칼라 `attention.sliding_window_pattern` 주기 처리(`src/dense/model/dense_model.cpp`), 멀티 샤드 GGUF 파일명 해석 및 누락 샤드 진단 강화(`src/gguf/gguf.cpp`), 자동 `PP` 폴백을 포함한 `can_use_gguf_tp()`(`src/dense/engine/tp2_engine.cu`), 그리고 `src/multi/multi_engine.cpp` 전반의 `vx::multi::probe_live_pair_link()` 이종 BAR1 P2P 안전성 검증을 적용했습니다.
- **Windows UTF-8, WDDM TDR 및 호스트 RAM 사전 점검 보호**: `vx::platform::fopen_utf8`(`src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}`의 Windows `_wfopen_s`), VT100 유니코드 콘솔 + `VirtualUnlock` 캐시 해제, Windows 2초 TDR 보호용 WDDM 큐 플러시(`src/dense/engine/hybrid_engine.cu` `M >= 512` 시 8레이어마다 `cudaStreamQuery`), 그리고 `DeepSeek-V4.1`(`src/ds41/ds41_engram.cpp`) · `Hy4.1-flash`(`src/hy4/hy4_engram.cpp`) · Dense 플래너(`enforce_host_ram_preflight`)의 통합 `vx::platform::ram_probe()` 호스트 RAM 사전 점검을 적용했습니다.

### 1.4 차기 `v1.1` 양자화 로드맵

> [!NOTE]
> **차기 `v1.1` 로드맵**: 전용 **`FITQ 2.0`** 양자화 포맷 지원은 예정대로 차기 **`v1.1`** 마이너 릴리즈에서 `CUDAXceed` 및 10개 아키텍처 포크 전체에 반영됩니다. `v1.0.1`은 검증된 `VTQ 1.0`, `TuringQ TQ4`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `MXFP8`, `NL3`/`NL4` 및 30종 이상의 커뮤니티 GGUF 포맷을 제공합니다.

---

## 2. 병합된 커뮤니티 Pull Request

`CUDAXceed v1.0.1` 및 전 10개 파생 포크에 통합된 7건의 PR을 기여해 주신 4분의 커뮤니티 기여자께 감사드립니다:

- **`@bsc00111130-droid`** (**`CUDAXceed#13`**, 머지 `8f21922` / 커밋 `a08f9c2`): `src/kern/registry.{h,cpp}`에서 FITQ/VTQ exact S1 레퍼런스 폴백이 특화 `dense2`/`hc3` 커널을 가리는 문제를 차단하고 `tests/plan_fixture.cpp`에 **`77`개 선택 불변식**을 고정했습니다.
- **`@ALLOC20`** (**`VoltaXceed-Dense#13`**, 머지 `e440905b`, `VoltaXceed-Dense#12` 해결): `sm_70` TP=2 DFlash-2 기동 크래시를 수정하고(rank-0 풀 LM 헤드 + DFlash-2, rank-1 `VisionEncoder` VRAM 밸런싱), `sm_70` 텐서 코어 GQA `k_flash_spec_m8n8k4_d128_sm70`(`168` 레지스터, `0 B` 스필), `k_flash_prefill_m8n8k4_d128_sm70` 페이징 KV 지원, 128비트 P2P AllReduce(`k_tpn_cta_torq_fused_norm_rot128`, `sm_70`/`sm_86`/`sm_120a` 전체 `0 B` 스필), 하이브리드 호스트 프리필을 추가했습니다.
- **`@SINANJJ-tech`** (**`CUDAXceed#12`**, 머지 `d5f5515`): GitHub Release `<2 GiB` 자산 용량 제한에 맞춰 프리빌트 CUDA 아카이브를 4-아키텍처 팩으로 분할하는 기반을 마련했습니다(Windows `.zip` 매트릭스에 유지되며 Linux는 `v1.0.1`에서 `499.99 MiB` 단일 올인원 7-아키텍처 멀티콜 타볼로 한 단계 더 통합).
- **`@USSUERNAME`** (**`CUDAXceed#10`** 머지 `b357f1b` / `65e5faf`, **`CUDAXceed#11`** 머지 `29f0705` / `e2fc31a`, **`CUDAXceed#14`** 머지 `b6b773d`, **`CUDAXceed#15`** 머지 `b55c3cd`): 초기 벡터화 `Q4_K` 고속 GEMV 경로 및 커뮤니티 DFlash GGUF 호환성을 추가하고, MoE(`#11`)·Dense(`#14`) 서버 양쪽의 토큰 한계 절단 시 미완성 UTF-8 바이트로 인한 `U+FFFD` 출력을 제거했으며, 번들 탐색 시 `dflash.target_layers` 별칭 및 음수 레이어 ID 검증(`#15`)을 보강했습니다.

---

## 3. 듀얼 플랫폼 실측 검증 매트릭스

아래 수치는 모두 실물 하드웨어에서 직접 측정한 1차 근거입니다(추정치 없음):

| 검증 항목 | 플랫폼, 하드웨어 및 측정 조건 | 검증 결과 |
| :--- | :--- | :--- |
| **Linux 호스트 전용 빌드 & CTest** | GCC 13.3, `-DVX_CUDA=OFF -DVX_WERROR=ON`, `-static-libstdc++ -static-libgcc` | **157/157 타깃**, 경고/오류 `0`, **31/31 CTest PASS** (`vx-multicall-links`, `vx-mtp-fetch-offline`, `vx-pull-offline`, `3,262` 서빙 프로토콜 체크) |
| **Linux 7-아키텍처 올인원 CUDA 12.9 빌드 & 패키징** | GCC 13.3 + CUDA 12.9 (`70;75;80;86;89;90a;120a`, `-DVX_WERROR=ON`, `--compress-mode=size`, `VX_MULTICALL=ON`) | **242/242 타깃**, 경고/오류 `0`, **31/31 CTest PASS**, `ptxas -v` **`0 B` 스필** (`k_flash_spec_m8n8k4_d128_sm70` & `k_tpn_cta_torq_fused_norm_rot128`), `bin/vx` = **`545.55 MiB`** (`572,047,312` B) + 상대 심볼릭 링크 4개 `-> vx`, `cuobjdump` 7개 SM 전체 확인, `ldd` `0 libstdc++.so`, 타볼 **`499.99 MiB`** (`524,275,482` B `<< 2 GiB`), `install.sh` 심볼릭 링크 설치 PASS |
| **실장비 V100 커널 자가진단** | Tesla V100 (`sm_70`), Linux 7-아키텍처 CUDA 12.9 바이너리 | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV + 네이티브 FITQ 1.0 + Volta `m8n8k4`) |
| **실장비 듀얼 V100 TP=2 (`Qwen3-8B`)** | 2× Tesla V100-SXM2-16GB (`sm_70`), `Qwen3-8B-Q8_0.gguf`, `T=0.0` 무손실 | PCIe `PIX`: **`78.31 tok/s`** · NVLink `NV2`: **`114.24 tok/s`** (비트 동일, 엄격 무손실) |
| **실장비 듀얼 V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB (`sm_70`), NVLink `NV2`, `gemma4-31b-win16g-dflash.gguf`, `T=0.0` 무손실 | **`64.47 tok/s`** (`E[τ]=2.14`, 무손실; `VisionEncoder` rank-1 배치, `free_after=5916.8 MiB`) |
| **실장비 V100 MoE & Dense HTTP/SSE 소크** | Tesla V100 (`sm_70`), `VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` & Dense 서버 | `reasoning_effort="none"` · `"medium"` HTTP `200`, 정상 `SIGINT` 종료 (`rc=0`), Dense HTTP/SSE 소크 **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 빌드 & CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9 (`sm_86`, `--compress-mode=size`, RTX 3060 12 GB WDDM) | **242/242 스텝**, 오류 `0`, MSVC 경고 `0`, 압축 `vx.exe` = **`101.03 MiB`**, **30/30 CTest PASS** (`3,262` 서빙 프로토콜 체크, `axd-host-tests` `0` 실패, `vx-pull-offline` PASS), 독립 실행 + Windows 멀티콜 `argv[0]` 디스패치 PASS |
| **실장비 Windows RTX 3060 기능 검증** | Windows 11, RTX 3060 12 GB (`sm_86` WDDM) | `vx dense kcheck` **`0 failure(s)`** (`30/30` Suite 7a + `196/196` Fast-GEMV), `vx gpu-kcheck --synthetic` **`0 failure(s)`**, 한글 UTF-8 경로 `fopen_utf8` **PASS** (`0 \ufffd`), 비루프백 fail-closed **PASS**, PowerShell AST **`0` 오류** |
| **릴리즈 전 PR 리뷰 게이트** | Codex PR 리뷰 게이트 v2.1 (`gpt-6.3-astra`, 3라운드 상한) + 최종 자가검수 | Round 1 (`9/9` P1 종결) · Round 2 (`4/4` P1 종결) · Round 3 클린 세션 (`1` P0 + `7` P1 + `2` P2 종결 + 2단계 Dense 위임 단순화) → 최종 Linux/Windows `-Werror`/`/WX` + CTest + 라인별 자가검수 **`P0=0 / P1=0`** |

---

## 4. 10-포크 생태계 패치 버전 동기화 맵 (`v1.0.0 → v1.0.1`)

10개 특화 파생 저장소 모두 `scripts/export_fork.py --target all --sync-existing`으로 `CUDAXceed v1.0.1`에서 결정론적으로 동기화되며(`tests/test_export_fork.py` — `ALL 10 TARGETS PASS` 검증 완료), 일괄 **`v1.0.1`** 패치 버전으로 승격됩니다:

| 저장소 | 모델 범위 | 타깃 SM (`CX_ARCH_PACKS`) | 바이너리 / 별칭 | 버전 변경 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70` (`volta;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | 경량 Dense/VLM | `sm_70` (`volta;portable`) | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75` (`turing;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | 경량 Dense/VLM | `sm_75` (`turing;portable`) | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86` (`ampere;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | 경량 Dense/VLM | `sm_86;sm_80` (`ampere;portable`) | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89` (`ada;ampere;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | 경량 Dense/VLM | `sm_89` (`ada;ampere;portable`) | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a` (`blackwell;ampere;portable`) | `vx` (+ 심볼릭 링크/스위트) | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | 경량 Dense/VLM | `sm_120a/121a` (`blackwell;ampere;portable`) | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
