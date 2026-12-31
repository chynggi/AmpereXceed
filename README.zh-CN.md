# AmpereXceed

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **统一主仓库 `CUDAXceed v1.2.1` 发布：** 本架构专用分支构建自 6 大原生架构（`sm_70..sm_121a` + `sm_61`）统一引擎 **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**。**[主仓库 Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [交互式配置中心](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [赞助支持](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Ampere%20(sm_80%20%2F%20sm_86)-76B900.svg" alt="Ampere sm_80 / sm_86" />
  <img src="https://img.shields.io/badge/Scope-MoE%20%2B%20Dense-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

从上游 **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)** 确定性导出的架构特化派生仓库（`CX_ARCH_PACKS=ampere;portable`，`CX_MODEL_SCOPE=all`）。

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` 已正式发布**：原生 **`FITQ 2.0`**（`Container v2`、15 码网格、Plain8、Block-128 A8、8 路 AVX2 CPU 卸载）与 **`XQ v2.2`**（`VXQ v2.1`/`ATXQ v2`/`TXQ v1`）、**40-GPU Silicon Atlas Waves 1–4**、**Hopper `sm_90a`** 12 分支生态及社区 PR（`#16`、`#17`、`#18`、`#19`、`VoltaXceed#76`）现已全量合入 `CUDAXceed` 与全部 12 个架构分支。

---

## 核心架构亮点

- **Ampere `sm_80/86` 原生 `IMMA` + `cp.async` + L2 常驻**：`128×128 IMMA` `FITQ 1.0`、`m16n8k64` INT4 TC 预填充、`LL128-F16` NVLink/Host-Ring 集合通信、100% CUDA Graph 解码与 `0 B` 寄存器溢出。
- **全部 6 大模型家族原生特化**：2× A100-80GB `NemoChonk-Flash-422B`（4K 预填充 `4,124.2 tok/s`、MTP `176.18 / 254.28 tok/s`、`C=16` `1,194.81` / 重叠 `1,282.02 tok/s`）、`Hy4.1-flash`（预填充 `3,980.1 tok/s`、DFly2.1 v2 `137.55 / 217.53 tok/s`）、`DeepSeek-V4.1-Flash`、`Qwen4-35B`、`Gemma 4 26B-A4B` 及 Dense/VLM。
- **Windows 11 WDDM 与 Linux 数据中心双端实证**：从 12GB RTX 3060 Windows WDDM 混合 AVX2 卸载直至 2× A100-SXM4-80GB NV12（`CUPTI dropped=0`）全链路验证。

---

## 仓库规格配置

| 属性 | 规格 |
| :--- | :--- |
| **发布版本** | **`v1.1.0`**（同步自 `CUDAXceed` main，含 `FITQ 2.0`、`XQ v2.2` 与 PR #18/#19） |
| **目标架构** | **Ampere（`sm_80 / sm_86`）** — A100 SXM4/PCIe (40GB/80GB), CMP 170HX, RTX 3090/3080/3060, RTX A6000 |
| **模型范围** | **完整 MoE/混合架构 + 通用 Dense/VLM**（`Hy4.1-flash`、`Qwen4`、`Mistral 5`、`Gemma 4`、`DeepSeek-V4.1`、`Muse-Glimmer`、`Llama 3.3`、`Qwen 3`） |
| **CMake 轴参数** | `CX_ARCH_PACKS=ampere;portable` · `CX_MODEL_SCOPE=all` |
| **输出二进制** | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **CUDA 工具链** | CUDA 12.8 / 12.9 / 13.x |
| **同架构姊妹分支** | **AmpereXceed-Dense** |
| **量化编解码器（`v1.1.0`）** | Official FITQ 1.0 (`128×128 IMMA`, INT4 TC), FITQ-128, VTQ 1.0, 30+ GGUF + **`FITQ 2.0`**、**`XQ v2.2`** |

---

## 快速开始

### 1. 构建与测试

```bash
# CUDA build (sm_80 / sm_86 profile pre-activated via fork/profile.cmake, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (30/30 CTests, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. 运行与服务

```bash
# Verify compiled Architecture x Model matrix & GPU kernel self-checks (0 failures expected)
./build-cuda/vx arch-matrix --live
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# Probe GPUs & inspect VRAM/offload plan
./build-cuda/vx probe
./build-cuda/vx plan /path/to/model-00001.gguf --notice

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless default + DFlash2)
VX_DFLASH2_MODEL=./models/drafter_dflash2 \
  ./build-cuda/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# TTFT-separated pure prefill benchmark (opt-in hi-throughput prefill kernels)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# Optional: explicit kernel opt-in/disable examples
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

---

## 已验证物理基准测试（`v1.0.0`）

下表全部数值原样采自冻结的 `CUDAXceed v1.0.0` 满 TDP **Ampere（`sm_80 / sm_86`）**实机测试，采用 TensorFold `sparkDash`（EN）+ `sparkDash-KO`（KO）、TTFT 分离 `vx-prefill`、剔除预热的 Best-of-3（`--reps 4`）以及严格无损校验（`--no-relax`）。

### Ampere (`sm_86`) — 1x RTX 3060 12GB (170W, Windows 11 WDDM + TR 2970WX)

| 模型 | 量化与内存放置 | 纯预填充（`tok/s`） | 无损 RAW 解码（`T=0.0`，`tok/s`） | 无损推测解码（`T=0.0`，`tok/s` & `E[τ]`） | 多并发服务（`tok/s`） | C1 → 最终 / 收敛验证 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-KO`** | FITQ 2.2 bpw (100% Full-VRAM) | 4K: `3,120.3` / 16K: `3,415.5` / 32K: `3,410.7` | mean `68.66` / max `69.86` (10p) | DFlash2 / Native MTP (Lossless): mean `140.35` / max `203.38`, E[τ] mean 4.52 / max 7.73; MTP mean `137.77` / max `177.95` (E[τ] 5.07/7.50) | — | RAW `63.56→68.66` (1.08×) |
| **`Muse-Glimmer-1.5-30B`** | FITQ 1.0 (Hybrid GPU+Dual-NUMA CPU AVX2 offload) | 4K: `1,043.1` / 16K: `936.4` / 32K: `847.0` | mean `16.31` / max `16.48` (10p) | DFlash2 (Lossless): mean `75.69` / max `125.91`, E[τ] mean 9.97 / max 15.94 | — | RAW `10.47→16.31` (1.56×); Spec `55.12→75.69` (1.37×) |
| **`Gemma-4-31B-IT`** | FITQ GGUF (Hybrid 12GB VRAM + 59/60 i8 CPU AVX2) | 4K: `633.6` / 16K: `486.8` | mean `4.51` / max `4.58` (10p) | DFlash2 (Lossless): mean `18.38` / max `33.88`, E[τ] mean 7.64 / max 14.17 | — | 4K PF `470.0→633.6` (1.35×); C1 crash fixed |
| **`NemoChonk-Nano-95B`** | FITQ 2.0 bpw (Hybrid 12GB VRAM + CPU offload) | — | EN Struct `15.54` / EN Code `10.74` | Native MTP (Lossless): EN Struct `46.55` (E[τ]=2.47) / EN Code `39.07` (E[τ]=4.19) | — | — |

### Ampere (`sm_86`) — 1x RTX 3090 24GB (350W, 843.6 GB/s GDDR6X)

| 模型 | 量化与内存放置 | 纯预填充（`tok/s`） | 无损 RAW 解码（`T=0.0`，`tok/s`） | 无损推测解码（`T=0.0`，`tok/s` & `E[τ]`） | 多并发服务（`tok/s`） | C1 → 最终 / 收敛验证 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-26B-A4B (MoE)`** | UD-Q4_K_M (100% Full-VRAM, f16 KV) | 4K: `2,555.9` / 16K: `2,026.8` / 32K: `1,556.7` | mean `89.83` / max `104.36` (10p) | DFlash2 (Lossless): mean `118.97` / max `221.54`, E[τ] mean 6.91 / max 13.19 | — | 4K PF `293.1→2,555.9` (8.72×); RAW `57.00→89.83` (1.58×); Spec `67.47→118.97` (1.76×) |
| **`Qwen4-35B-A3B-KO`** | FITQ 4.2 bpw (100% Full-VRAM, 10,240 experts) | — | mean `174.69` / max `228.75` (10p) | DFlash2 / DMTP (Lossless): mean `331.72` / max `508.00`, E[τ] mean 5.46 / max 9.44; DMTP mean `356.09` / max `482.89` (E[τ] 6.16/9.44) | C=16 steady `1,803.87` / overlap `1,999.37` | — |
| **`Muse-Glimmer-1.5-30B`** | FITQ 4.5 bpw (100% Full-VRAM, int8 KV) | — | C1 Struct `43.02` (pure `43.40`) | DFlash2 (Lossless): C1 `439.90` (pure `504.99`, E[τ]=15.94) | C=16 agg `1,328.76` / pure `1,800.91` (E[τ]=15.94) | — |
| **`Gemma-4-31B-IT`** | AX FITQ (100% Full-VRAM, int8 KV) | — | C1 Struct `37.52` (pure `37.68`) | DFlash2 (Lossless): C1 `326.76` (pure `350.51`, E[τ]=13.42) | C=8 agg `796.89` / pure `857.25` (E[τ]=12.83) | — |

### Ampere (`sm_80`) — 2x A100-SXM4-80GB NV12 (160 GiB HBM2e, 600 GB/s NVLink, 500W/GPU, EPYC 7763)

| 模型 | 量化与内存放置 | 纯预填充（`tok/s`） | 无损 RAW 解码（`T=0.0`，`tok/s`） | 无损推测解码（`T=0.0`，`tok/s` & `E[τ]`） | 多并发服务（`tok/s`） | C1 → 最终 / 收敛验证 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 (189 GB) + DSpark (~155 GiB HBM2e + RAM, swap=0) | 4K: `2,075.6` / 16K: `2,582.8` / 32K: `2,662.8` | mean `70.75` / max `106.22` (10p) | DSpark (Lossless): mean `128.02` / max `160.84`, E[τ] mean 5.58 / max 6.54 | — | 4K PF `1,030.6→2,075.6` (2.01×); RAW `35.62→70.75` (1.99×); Spec `71.14→128.02` (1.80×); `CUPTI dropped=0` |
| **`NemoChonk-Flash-422B-Pruned (FITQ)`** | FITQ 1.0 + MTP-MXFP4 (100% HBM2e VRAM 142.7 GiB) | 4K: `4,124.2` / 16K: `3,856.9` / 32K: `3,845.5` | mean `81.27` / max `82.98` (10p) | Native MTP (Lossless): mean `176.18` / max `254.28`, E[τ] mean 4.45 / max 7.29 | C=16 MTP steady `1,194.81` / overlap `1,282.02` | 4K PF `1,266.1→4,124.2` (3.26×); RAW `42.19→81.27` (1.93×); `CUPTI dropped=0` |
| **`NemoChonk-Flash-422B-Pruned (VTQ)`** | VTQ-mixed 140.69 GiB (100% HBM2e VRAM 128.15 GiB) | 4K: `3,354.1` / 16K: `3,289.5` / 32K: `3,124.1` | mean `77.59` / max `79.64` (10p) | Native MTP (Lossless): mean `118.33` / max `151.70`, E[τ] mean 3.03 / max 3.83 | C=16 MTP steady `950.86` / overlap `1,103.21` | 4K PF `925.8→3,354.1` (3.62×); Spec `80.67→118.33` (1.47×); `CUPTI dropped=0` |
| **`Hy4.1-flash (220B MoE)`** (1× A100-SXM4-80GB) | VTQ 3.1 bpw (100% HBM2e Experts + 0-VRAM Engram RAM) | 4K: `2,444.0` / 8K: `2,400.7` / 16K: `2,358.4` / 32K: `2,298.0` | mean `75.80` / max `76.44` (10p) | DFly2.1 v2 (Lossless): mean `101.05` / max `157.11`, E[τ] mean 3.56 / max 6.17 | — | 4K PF `110.0→2,444.0` (22.22×); `CUPTI dropped=0` |
| **`Hy4.1-flash (220B MoE)`** (2× A100-SXM4-80GB NV12) | VTQ 3.1 bpw (100% HBM2e Experts + 0-VRAM Engram RAM) | 4K: `3,980.1` / 8K: `3,889.5` / 16K: `3,791.1` / 32K: `3,636.6` | mean `94.59` / max `95.97` (10p) | DFly2.1 v2 (Lossless): mean `137.55` / max `217.53`, E[τ] mean 3.68 / max 6.27 | — | 4K PF `107.6→3,980.1` (36.99×); `CUPTI dropped=0` |

### `Hy4.1-flash`（`220B MoE`）：多平台扩展实测（Volta 与 Ampere）

| 配置与硬件 | 8K 纯预填充（`tok/s`） | 无损 RAW 解码（`T=0.0`，`tok/s`） | 无损 DFly2.1 投机解码（`均值 / 峰值 tok/s`） |
| :--- | ---: | ---: | ---: |
| CUDAXceed v1.0.0 (6x V100 SXM2 16GB sm_70, 2017 Volta) | **`1,656.2`** | **`85.47`** | `130.46` / **`180.91`** (E[τ]=3.51) |
| CUDAXceed v1.0.0 (1x A100 SXM4 80GB sm_80) | **`2,400.7`** | **`75.80`** | `101.05` / **`157.11`** |
| CUDAXceed v1.0.0 (2x A100 SXM4 80GB NV12 sm_80) | **`3,889.5`** | **`94.59`** | `137.55` / **`217.53`** |

### `NemoChonk-Flash-422B-Pruned`（`2× A100-SXM4-80GB NV12`，100% HBM2e）：`FITQ 1.0 C7` 对比 `VTQ-Mixed C4`

| Metric (`sparkDash` Lossless `T=0.0`) | `FITQ 1.0 C7` (`tok/s`) | `VTQ-Mixed C4` (`tok/s`) | Delta |
| :--- | ---: | ---: | ---: |
| 4K Pure Prefill | **`4,124.2`** | `3,354.1` | **`+23.0%`** |
| Lossless RAW T=0.0 (10-prompt mean) | **`81.27`** | `77.59` | **`+4.7%`** |
| Lossless Native MTP T=0.0 (10-prompt mean) | **`176.18`** | `118.33` | **`+48.9%`** |
| Lossless Native MTP T=0.0 (peak) | **`254.28`** | `151.70` | **`+67.6%`** |
| Serve C=16 MTP Structured (steady) | **`1,194.81`** | `950.86` | **`+25.7%`** |
| Serve C=16 MTP Structured (overlap decode) | **`1,282.02`** | `1,103.21` | **`+16.2%`** |

---

## 验证与发布门禁汇总

| 验证门禁 | 已验证结果 |
| :--- | :--- |
| **上游 Linux 6 架构 CUDA 12.9（`-DVX_WERROR=ON`）** | **247/247 目标**，0 错误，0 警告，**30/30 CTest**，`119,938` 个内核（超过 64 KiB 静态 SMEM `0` 个） |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 目标**，0 错误，0 警告，**30/30 CTest** |
| **3-Lane 真实场景端到端 QA（`0 failed`）** | **178/178 通过**：Lane A Mock（`39/39`）、Lane B 真机 V100（`48/48` + `44/44`）、Lane C 真机 Win11 RTX 3060 WDDM（`47/47`） |
| **Codex PR 审查门禁 v2.1（`gpt-6.3-astra`）** | 3 轮有界审查 + 最终 5 项 P1 闭环与自审 → **`P0=0 / P1=0`** |
| **许可证与归属合规** | **MIT 许可证**（[LICENSE](LICENSE)）+ [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + 禁用许可证扫描 **0 命中** |

---

<!-- XCEED_HF_MODELS_START -->
## 预量化 Hugging Face 模型（`karwin7664`）

**AmpereXceed** 兼容 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) 下的 **144** 个预量化检查点（**144** 个已上线 + **0** 个上传中；其中 **63** 个为本架构主力目标，依据 `src/arch/execution_tier.h`）。上传中的仓库在发布前以反引号显示，不提供 404 链接。

| 模型家族 | 检查点数 | 执行层级 | 主力 / 推荐与兼容检查点（`karwin7664`） |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.zh-CN.md#1-nemochonk-flash-422b) | **6** (`6` 已上线) | ⭐ 原生特化 | **标准版**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ)** · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4) · [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ)** · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) · [VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) |
| [**Hy4.1-flash (220B)**](docs/MODELS.zh-CN.md#2-hy41-flash-220b) | **8** (`8` 已上线) | ⭐ 原生特化 | **共享 / Engram**: [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) · [Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared)<br>**标准版**: [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)<br>**Uncensored**: [VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) · [VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.zh-CN.md#3-deepseek-v41-flash-1214) | **8** (`8` 已上线) | ⭐ 原生特化 | **共享 / Engram**: ⭐ **[Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw)** · [VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared)<br>**标准版**: ⭐ **[FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4)** · ⭐ **[FITQ 2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4)** · ⭐ **[FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4)** · ⭐ **[FITQ 3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4)** · ⭐ **[FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4)**<br>**Uncensored**: [VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3) |
| [**NemoChonk-Nano-95B**](docs/MODELS.zh-CN.md#4-nemochonk-nano-95b) | **18** (`18` 已上线) | ⭐ 原生特化 | **标准版**: ⭐ **[FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw)** · ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw)** · ⭐ **[FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw)** · [VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw) · [VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw) · *(另见完整目录 +5 个)*<br>**Uncensored**: ⭐ **[FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw)** · ⭐ **[FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw)** · ⭐ **[FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw)** · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) · [VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw) · *(另见完整目录 +3 个)* |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.zh-CN.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` 已上线) | ⭐ 原生特化 | **标准版**: ⭐ **[FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2)** · ⭐ **[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256)** · ⭐ **[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS)**<br>**Uncensored**: ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw)** · ⭐ **[FITQ 80G-256k](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv)** · ⭐ **[FITQ 2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw)** · ⭐ **[FITQ 3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw)** · ⭐ **[FITQ 5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw)** · *(另见完整目录 +18 个)*<br>**草稿模型**: ⭐ **[DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** · ⭐ **[DMTP-B8](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)** |
| [**Qwen4-35B-A3B**](docs/MODELS.zh-CN.md#6-qwen4-35b-a3b) | **30** (`30` 已上线) | ⭐ 原生特化 | **标准版**: ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-5.0bpw)** · ⭐ **[FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw)** · ⭐ **[FITQ-128 3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw)** · ⭐ **[FITQ-128 5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw)** · *(另见完整目录 +12 个)*<br>**Uncensored**: ⭐ **[FITQ 3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw)** · ⭐ **[FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw)** · ⭐ **[FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw)** · *(另见完整目录 +4 个)*<br>**草稿模型**: ⭐ **[DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)** · ⭐ **[DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3)** · ⭐ **[DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)** |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.zh-CN.md#7-gemma-4-26b-a4b-moe) | **5** (`5` 已上线) | ⭐ 原生特化 | **标准版**: ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)**<br>**Uncensored**: ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw)** · ⭐ **[Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw)** |
| [**通用 Dense 与 VLM**](docs/MODELS.zh-CN.md#8-universal-dense--vlm) | **40** (`40` 已上线) | ⭐ 原生特化 | **标准版**: [Muse-30B (FITQ2 16G-32k)](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) · [Gemma-4-31B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) · [MeroMero-31B (v2 FITQ 4.5bpw-tp2)](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) · [Gemma-4-12B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) · [Llama-3.3-70B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) · [Qwen3-32B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)<br>**Uncensored**: [Muse-30B (FITQ2 16G-32k)](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) · [Gemma-4-31B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) · [Gemma-4-12B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) · [Llama-3.3-70B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) · [Qwen3-32B (AX-FITQ)](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) |

- **完整 160 模型四语目录（本地）**：**[docs/MODELS.zh-CN.md](docs/MODELS.zh-CN.md)** · **[English](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[日本語](docs/MODELS.ja.md)**
- **上游目录与量化工具**：[**CUDAXceed `docs/MODELS.zh-CN.md`**](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.zh-CN.md) · [**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · `vx pull --list`
<!-- XCEED_HF_MODELS_END -->

---

## 许可证

**MIT License** — 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
