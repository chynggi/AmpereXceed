# AmpereXceed (简体中文)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#scope--hardware-targets"><img src="https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg" alt="目标硬件：NVIDIA Ampere sm_80 + sm_86" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg" alt="CUDA 12.9 | 13.x" /></a>
  <a href="#verified-hardware-benchmarks"><img src="https://img.shields.io/badge/Verified-A100%20%2B%20RTX%203090%20%2B%20RTX%203060-0D9488.svg" alt="已验证硬件" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="许可证：MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 生态统一收敛（`AmpereXceed` · `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier`）** — 面向 NVIDIA Ampere（`sm_80` A100/CMP 170HX 与 `sm_86` RTX 30xx） 由 `CUDAXceed v1.0.0` SSOT 同步生成。
> - 从 **CUDAXceed v1.0.0 SSOT** 通过 `fork/profile.cmake`（`ampere;portable` 架构包，`VX_CUDA_ARCH=80-real;86-real`）1:1 同步导出。
> - 完整保留 Ampere FITQ 1.0、AVX-VNNI、Mistral 5 Waves 1–6、Pixtral 视觉与 Gemma 4 SigLIP/Q4 FWHT，并合入 **DeepSeek-V4.1**、**Hyper Waves 1A–2**（zero-spill `audit_ptxas_spills.py`）、**#51 拓扑规划**、**PR #63 sparse skip-cuBLAS**、**PR #58 `logprobs`** 与 `/v1/embeddings`。
> - 内建统一的 **Dense/VLM v1.0.0**（`vx dense`），涵盖 INT4 TC 预填充、82-SM Split-K、`DP=2 DFlash-2`、WDDM 内存保护与轻量三语 WebUI。
> - 已通过 Linux GCC 13.3 `-Werror` **27/27 CTest PASS**（0 警告）；正式打标发布 `v1.0.0` 前将完成低显存/高显存 Vast.ai 实机基准测试。
<!-- XCEED_V1_CONVERGENCE_END -->

**AmpereXceed** 是一款专为 **NVIDIA Ampere (`sm_80` + `sm_86`)** 打造的独立 C++20/CUDA 推理引擎。

面向 **A100 40/80 GB**、**完全解锁版 CMP 170HX 64/80 GB** 以及 **RTX 30 系列 / A40 / A6000**：

- **支持模型**：**`qwen4exp`** MoE（**Qwen3.8-Flash-Next 125.7B**、**Qwen4-35B-A3B**）、**`mistral5`**（**NemoChonk-Nano-95B-A7B-Preview**）以及 **`gemma4`**（**Gemma 4 26B-A4B MoE**）。
- **算子与投机解码**：原生 **FITQ-128** 与 **FITQ 1.0 (`.fitq`)** 及标准 GGUF 算子，并支持 **DFlash / DFlash2 / DMTP / Native MTP** 投机解码。
- **卸载与服务化**：支持 **AVX2 / 零拷贝 `mmap` CPU 卸载**、`--lang-guard`，以及兼容 OpenAI / Anthropic / Ollama 的 HTTP 服务器。

**快速跳转：** [快速开始](#quick-start) · [v0.7.3 更新亮点](#whats-new-in-v073) · [基准测试](#verified-hardware-benchmarks) · [多 GPU 最佳配置](#optimal-setup-guide-multi-gpu-tpep--dflash2--dmtp) · [目标硬件](#scope--hardware-targets) · [文档导航](#documentation-map)

---

<a id="quick-start"></a>

## 快速开始

### 1. 构建

#### Linux（`x86_64`，CUDA 12.9 / 13.x，GCC 13+ 或 Clang 17+）

```bash
# 默认 Release 构建（同时包含 GA100 sm_80 与消费级/工作站 sm_86）
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j

# 可选：仅构建 GA100 的高速云端版本（A100 / CMP 170HX）
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# 可选：仅主机端单元测试（14/14 CTest，无需 GPU）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### Windows（`x86_64`，Visual Studio 2022 Build Tools + Ninja + CUDA 12.9 / 13.x）

```powershell
# 在“x64 Native Tools Command Prompt for VS 2022”中运行（确保 nvcc 已加入 PATH）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCX_CUDA_ARCH="80-real;86-real"
cmake --build build-cuda --parallel 8

# 仅主机端单元测试套件
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

### 2. 拉取精选模型与 `B=16` 草稿模型

```bash
# 列出精选 Hugging Face 预设（FITQ-128 模型 + B=16 DFlash2 与 DMTP 草稿模型）
./build-ampere/vx pull --list

# 拉取 Qwen4-35B-A3B FITQ 4.2bpw + 蒸馏版 B=16 DFlash2（若需最佳 T=0.7 效果可选 qwen4-dmtp-b16）
./build-ampere/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
```

### 3. 验证算子与提示词完整性

```bash
# 合成数据 GPU 算子自检（在 sm_80 与 sm_86 上预期 0 失败）
./build-ampere/vx gpu-kcheck --synthetic

# 提示词校验和验证（72/72 个文件）
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 4. 硬件探测、对话、启动服务或基准测试

```bash
# 探测 GPU 并查看显存/卸载分配计划
./build-ampere/vx probe
./build-ampere/vx plan /path/to/model-00001.gguf --notice

# 交互式对话（严格无损贪心解码）
./build-ampere/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama HTTP 服务器（纯 PCIe / NVLink 自动 TP + 零拷贝 DFlash2）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-ampere/vx serve ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# 纯预填充基准测试（f16 KV，与 TTFT 分离）
./build-ampere/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4
```

```powershell
# Windows 服务启动示例（PowerShell）
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

<a id="whats-new-in-v073"></a>

## `v0.7.3` 更新亮点

- **Mistral 5 Ampere `sm_86` 算子与卸载全面重构（Waves 1–5，PR #52）**：
  - **Flash-422B 与 Nano-95B Ampere 算子**：`K <= 8192` FWHT、`Q_l = 32` MQA 256 线程分块、零寄存器溢出 `concat2`/`rot`、Gram-16L GDP 预填充、Double-FP16 Tensor Core MQA 解码、FITQ 1.0 `cp.async` 流水线化、`plain8` 32× 合并 SMEM 尾声（epilogue）、SIMD `t5` 解码以及 `match_any` DSA Top-K。
  - **卸载与内存效率**：按单位字节热度打包的 VRAM+RAM 布局、`AVX-512VL+VNNI` 256 位 CPU 混合算子、Shortcut-MoE 重叠执行（`VX_M5_OVERLAP_SC`）、32K 单遍超分块预填充（`VX_M5_SUPER_CHUNK`）、`PrefetchVirtualMemory` + Token 嵌入 LRU、Linux 大内存锁页安全机制（`VX_M5_PIN_PCT`），以及 `K32V16` FP32-K 预填充精度保持。
- **Mistral 5 Wave 6 混合卸载与 WDDM 调优（PR #53）**：
  - **Intel VEX `AVX-VNNI`（`CpuIsa::AvxVnni`）+ 单一来源 SIMD `.inl` 去重**：与 `AVX-512VL+VNNI` 及 `AVX2` 并列运行时动态分派 `_mm256_dpbusd_avx_epi32`，共享同一份 7 码 16×16 分块解码器与 VNNI 微内核源码。
  - **零额外 DMA 的提示词预热 VRAM LRU + `MissBurstBudget`**：统一的解码/验证 LRU 规划器，内置突发提升节流及常规/超分块预填充共享的 VRAM 预热机制。
  - **零拷贝映射锁页内存 GPU↔CPU 交接 + 一致性归约 + WDDM 调优**：`st.global.wt.u32` 映射路由/`z_a8` 发布、一致性 `ld.global.cv` 主机直连归约（`0 B` 溢出）、WDDM 命令缓冲区刷新（`flush_wddm_stream`），以及 Windows WDDM 卸载下的自动急切（eager）MTP（在 RTX 3060 12GB 运行 95B 模型 8.9% 显存占比下，`code_c1` 热态 **13.54 → 24.14–32.83 tok/s** / 冷态 **4.41 → 10.49–16.71 tok/s**，`structured_c1` 热态 **35.08 → 42.06–48.02 tok/s** / 冷态 **9.65 → 18.28–22.08 tok/s**，`vx-prefill` 4K 达 **1,010.8 tok/s**）。

<details>
<summary><b>历史版本亮点（<code>v0.7.2</code> · <code>v0.7.1</code> · <code>v0.7.0</code> · <code>v0.6.1</code> · <code>v0.6.0</code> · <code>v0.5.0</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code>）</b></summary>

### `v0.7.2` — 原生 Mistral 5 Pixtral 视觉、视觉资源节省与 REAP / 剪枝 MoE 支持

- **原生 Mistral 5 / NemoChonk Pixtral 视觉（CPU + 单层 CUDA 流式执行）**：
  - 完整 30 层 Pixtral ViT（`VisionArch::Mistral5`），包含精确相邻配对 2D 轴向 RoPE、`Mistral3PatchMerger` 与 `vision_language_adapter`。
  - 支持内嵌 FITQ 1.0 与独立 GGUF `mmproj`，支持 Tekken `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` 服务化，常驻显存占用 `0 B`。
  - 不可变引用计数 `VisionWeights` 保障 `encode` 与 `sleep()` 并发安全，并提供 FITQ 伴随文件 SHA-256 校验。
  - 严格的 `--vision-max-tokens` 网格预算控制，并在 Qwen 4、Gemma 4 与 Mistral 5 间统一 `/v1/models/swap` 启动前 `mmproj` 兼容性预检。
- **视觉内存 / 显存 / 磁盘节省与无损 FITQ 视觉剥离工具**：
  - 默认延迟加载 FITQ（`VX_VISION_LAZY=1` → 纯文本场景 `0 B` 内存/显存占用）以及统一的 `--no-vision` / `VX_MMPROJ=off` 禁用控制。
  - 紧凑视觉量化选项 `--vision-quant int8`（内存 `-52%`）/ `q4`（内存 `-72%`）/ `fp16`（`--mode exact|lossless`）。
  - 事务型脚本 [`scripts/fitq_strip_vision.py`](scripts/fitq_strip_vision.py)，可无损节省 `~1.56–1.70 GB` 磁盘空间。
- **REAP 与无损剪枝 Mistral 5 MoE 支持**：
  - 泛化支持 `E in [1..512]`（独立 `mtp_E`）以及异构逐层 128 对齐 `exp_ff`（`1792..7168`），兼容 REAP 与死神经元宽度剪枝版 NemoChonk 模型。

### `v0.7.1` — 生产级完备性（Gemma 4 SigLIP 视觉与 Q4 FWHT、Mistral 5 全量量化格式、Embedding、`n=1..16`、运行时 LoRA 热加载与 HTTP 加固）

- **Gemma 4 SigLIP 视觉**：27 层 Gemma 4 SigLIP 视觉编码器（CPU + CUDA）、双向 SWA 多图注意力，以及防 SSRF 的远程 `http(s)://` 图像拉取。
- **Q4/K8V4 FWHT 与引擎完备性**：256 点 FWHT（`Q4`/`K8V4`）、多槽位 DFlash 与快照/恢复、`KvTier::Ram`、`embed()` 以及 `sleep()`/`wake()`。
- **Mistral 5 与 Qwen 4 完备性**：Mistral 5 通用 GGML 量化格式支持与统一四态 `KvRamPolicy`。
- **OpenAI / HTTP 接口**：`POST /v1/embeddings`、`GET /slots`、`GET /props`、Prometheus 直方图指标与 HTTP Keep-Alive。
- **服务特性**：`n=1..16` 多候选输出、运行时 LoRA 热加载/热卸载（`POST /v1/lora`）以及回退分词器/聊天模板。

### `v0.7.0` — 原生 Ampere `Gemma 4 26B-A4B` MoE + `DFlash B=16`、便携版 Linux 发行包与快速 `mmap`/RQ-Cache 加载

- **原生 `gemma4` 引擎**：面向 `general.architecture == "gemma4"` 的 `sm_80`/`sm_86` CUDA 实现（`25` 层 SWA `hd=256, win=1024` + `5` 层 Global `hd=512, K==V, 25% p-RoPE`）。
- **MoE 与卸载**：`128E/8A` MoE + 并行 GeGLU FFN、30+ 种 GGML 量化格式、7 种 KV 模式、三级卸载以及 PCIe `TP+EP`。
- **草稿模型与服务化**：原生支持 `z-lab/gemma-4-26B-A4B-it-DFlash`（`B=16`）草稿模型、SentencePiece-BPE 分词器、`<|channel>thought` 思考链以及 `<|tool_call>` 工具调用。
- **便携打包**：Ubuntu 22.04 Linux 压缩包（`glibc <= 2.35`、静态链接 `libstdc++`、`ldd`/`readelf` 门禁检查）、官方 [`Dockerfile`](Dockerfile) 以及 [`scripts/package_windows_release.ps1`](scripts/package_windows_release.ps1)。
- **消费级开箱即用与快速加载**：8–12 GB 消费级显卡开箱即用默认配置（`slots=1`、`ctx=8K/16K`）、`VX_RQ_CACHE=1` 以及零拷贝 `VX_MMAP_OFFLOAD=auto`。

### `v0.6.1` — 实战交叉审计加固（4 项 P0 + 23 项 P1 修复）

- **算子与引擎修复**：`qwen4exp` `hc_mix` `R>16` 参数颠倒修复、`mistral5` FITQ 1.0 LRU slab 同步修复以及 `mistral5` `mtp_draft_batch_impl` 边界/钳位修复。
- **服务生命周期**：`vx serve` 关闭阶段 UAF 修复、`ApiLease` 非阻塞 `/v1/models/swap` 以及 `--swap-dir` 路径隔离约束。
- **守卫与工具流式输出**：FITQ/Mistral 5 无损 `[THINK]`/`Json` 守卫、延迟 `[TOOL_CALLS]` GBNF 以及 XML 工具调用流式输出与 `shared_prefix` 复用。
- **平台加固**：`O(W)` 惩罚项计算、Windows WDDM 显存去重、UTF-8 CLI 清单（覆盖全部 5 个二进制文件）、`--mmproj` 显存预算控制以及 CUDA 13.3+ `fitq.h` 修复。

### `v0.6.0` — 原生 Ampere `Mistral 5`（`NemoChonk-Nano-95B`）+ FITQ 1.0 + PCIe `TP+EP`

- **架构（`sm_80`/`sm_86`）**：`general.architecture == "mistral5"`（`40` 个模块：`32 GDP + 8 Sparse MQA+DSA`，`4 Dense ReLU² + 28 Latent Shortcut MoE [512E/10A] + 8 Mixer-only`）。
- **权重格式**：原生 **FITQ 1.0 (`.fitq`)**、GGUF **FITQ-128 (`58..63`)** 与标准 GGUF（`Q8_0`/`BF16`/`F16`/`F32`），零加载期重排（swizzling）。
- **计算与卸载**：层优先（Layer-First）超分块预填充、`128×128` IMMA、Warp 寄存器级 FWHT-256/512/1024 以及 GPU+CPU AVX2 混合卸载。
- **PCIe 预填充 AllReduce**：零同步映射主机内存 FP16 AllReduce（`2× RTX 3090` PCIe `4K` 达 **`4,247.5 tok/s`**，`3.46×`）。
- **PCIe 解码 AllReduce**：合并 `LL128-F16` 主机环形 AllReduce（无损 MTP 峰值 **`222.8 tok/s`**，10 条提示词均值 **`162.5 tok/s`**）。
- **投机解码与分词器**：`Q4` 草稿 LM 候选列表、CUDA Graphs、Suffix 2.0，以及 **Tekken v15** rank-BPE + `[THINK]` / `[TOOL_CALLS]` / `strict:true` 服务支持。

### `v0.5.0` — Suffix 2.0、非对称 KV + TurboQuant QJL、HiCache L2/L3 与热切换

- **Suffix Decoding 2.0**（`SharedSuffixPool` 256K 环形缓冲）：`--no-drafter` 代码编辑提速 **`+43.5%`（`T=0.0`）/ `+41.2%`（`T=0.7`）**，草稿模型显存占用 `0 MB`。
- **非对称 KV 与 TurboQuant**：`--kv k16v8`（`-23%`）、`--kv k8v4`（`-57%`）以及 `Q4` 上的 1-bit QJL（3.4K 大海捞针测试 **100% 与 F16 一致**）。
- **Radix `HiCache` L2 内存 + L3 NVMe（`--prefix-cache-dir`）**：3.4K 上下文冷重启 TTFT 提速 **`5.4×`**（逐比特一致）。
- **重叠执行与显存策略**：`VX_ASYNC_OVERLAP`、`S3-FIFO`/`LRFU` L1 显存替换策略以及 HOBBIT 混合精度（`--opt-in hobbit`）。
- **LoRA 与在线热切换**：运行时 GGUF LoRA（`--lora`、`/v1/lora`）及在线热切换（`POST /v1/models/swap`、`vx ctl swap`）。

### `v0.4.2` / `v0.4.1` / `v0.4.0` — 语法快进、Anthropic API、质量修复与开箱即用预填充

- **`v0.4.2`**：无损语法/工具快进（受约束 JSON 提速 `+22–24%`）、原生 Anthropic Messages API（`POST /v1/messages`、`/count_tokens`）、`Top-N-Sigma` 与精确边际 `XTC`。
- **`v0.4.1`**：可选的韩语对话英文软惩罚（`--ko-en-penalty on`，默认 `off`，保留 `AI`/`GPU`/`VRAM`/`cm` 并在英文/代码/JSON/工具调用场景自动解除；详见 [质量指南](docs/QUALITY_GUIDE.md)）。
- **`v0.4.0`**：
  - 安全的开箱即用采样（异语种泄漏 `292 → 0`）与严格无损的 `--mode default`。
  - 统一 `sm_80+` `pf_hi` 开箱即用预填充（RTX 3090 上 `2.64×` 达 `7,715 tok/s`，RTX 3060 上 `+87%` 达 `2,843 tok/s`），叠加 Grouped-MoE FITQ 与 S3 路由融合（`T=0.7` 散文提速 `+39–49%`）。
  - 开箱即用轻量级 `DMTP`（显存 `-426 MB`）、动态 `slot_lend`，以及提速 `5.5×` 的 9-TU CUDA 构建。

</details>

---

<a id="verified-hardware-benchmarks"></a>

## 实测硬件基准测试

所有解码数据均遵循标准化的 **`sparkDash`（英文）+ `sparkDash-KO`（韩文）** 测试套件（[`benchmarks/prompts/qwen4_35b/`](benchmarks/prompts/README.md)）：

- **解码（Decode）**：报告**剔除预热后的 3 次测试最优值（`--reps 4`）**，且 `invariance_mismatches = 0`。
- **纯预填充（Pure Prefill）**：通过 `vx-prefill` 与 TTFT 分离实测（`f16 KV`）。

### 1. NVIDIA A100-SXM4-80GB（`1×` 与 `2× NVLink 3.0`，`sm_80`，全 HBM 显存常驻）

#### Qwen4-35B-A3B（`VX-Qwen4-35B-A3B-KO-FITQ`，`4.2bpw` / `5.1bpw`，`B=16` DFlash2 与 DMTP）

| 测试负载（`sparkDash EN / KO`） | `2× NVLink`（`4.2` / `5.1bpw`） | `1× A100 80GB`（`4.2` / `5.1bpw`） | 备注 |
| :--- | ---: | ---: | :--- |
| **EN Struct（`T=0.0`，`--no-relax`）** | **799.8** / 765.4 tok/s | **697.1** / 653.6 tok/s | 严格无损（`E[τ]=9.85`） |
| **KO Struct（`T=0.0`）** | 770.7 / **796.0 tok/s** | 667.1 / 650.3 tok/s | `5.1bpw` 严格无损 `795.1 tok/s` |
| **EN / KO Code（`T=0.0`）** | **736.9–788.2** / **764.9–755.0 tok/s** | **710.2–641.2** / 641.1–609.7 tok/s | `E[τ]=9.1–10.7` |
| **EN Code（`T=0.7` 无损）** | **673.9–698.3 tok/s** | **590.9–558.5 tok/s** | 蒸馏 `DMTP B=16`（`+16–27%`） |
| **EN / KO Prose（`T=0.0`）** | **375.3–364.2** / **333.7–337.2 tok/s** | 312.2–309.6 / 282.4–265.7 tok/s | `E[τ]=2.7–3.5` |
| **EN / KO Prose（`T=0.7` 无损）** | **370.8–304.3** / **260.8–254.5 tok/s** | 305.6–286.4 / 210.5–223.6 tok/s | `DMTP` 相比 DFlash2 `+35%`（`E[τ]=4.02`） |
| **EN / KO JSON Free（`T=0.0`）** | **520.0–434.0** / **576.0–553.7 tok/s** | 451.9–377.7 / 478.0–429.5 tok/s | 无约束自由 JSON |
| **EN / KO JSON Guided（`T=0.0`）** | **379.2–328.9** / **356.1–347.0 tok/s** | 347.7–294.8 / 335.3–320.1 tok/s | 严格 JSON Schema GBNF |
| **多请求并发 `C8` Struct（8 用户）** | **1,314 / 1,275 tok/s** *(稳态 1,194/1,156)* | **946.9 / 913.2 tok/s** | 批处理 `DFlash2`，`149 tok/s/user` |
| **纯预填充 `4K`（`pf_hi`）** | **18,237 / 17,667 tok/s** *(0.23 s)* | **13,247 / 12,776 tok/s** *(0.31 s)* | `vx-prefill`，`f16 KV`，`0 fail` |
| **纯预填充 `16K`（`pf_hi,pf_far` / 标准）** | **18,952** *(16,470)* / **18,512** *(15,833)* | **14,028** *(11,894)* / **13,897** *(11,534)* | `0.86 s`（`2×`）/ `1.17 s`（`1×`） |
| **纯预填充 `32K`（`pf_hi,pf_far` / 标准）** | **18,809** *(15,893)* / **18,429** *(14,981)* | **14,176** *(11,424)* / **13,999** *(11,155)* | `1.74 s`（`2×`）/ `2.31 s`（`1×`） |

#### Qwen3.8-Flash-Next 125.7B（`VX-P6-Uncensored-FITQ`，`4.2bpw` KL `0.0074` 与 `5.1bpw` KL `0.0029`，`100%` 无损）

| 测试负载（`sparkDash EN / KO`） | `2× NVLink`（`4.2` / `5.1bpw`） | `1× A100 80GB`（`4.2` / `5.1bpw`） | 备注 |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct（`T=0.0`）** | 522.1–530.1 / **552.5–547.0 tok/s** | 429.1–352.7 / **453.7–378.2 tok/s** | `E[τ]=12.8–13.5`（`R=12`，`B=16`） |
| **EN / KO Code（`T=0.0`）** | 504.2–**522.1** / 474.9–**521.5 tok/s** | 417.7–362.8 / 383.6–373.3 tok/s | `T=0.7` EN Code `475.6 / 458.8 tok/s` |
| **EN / KO Prose（`T=0.0`）** | **297.5**–266.5 / **232.0**–223.5 tok/s | 233.4–207.7 / 186.0–140.5 tok/s | `T=0.7` `213.9 / 220.8`（`DMTP` KO +18.5%） |
| **EN Free / KO Guided JSON** | **449.4–437.2** / **368.4–330.0 tok/s** | 357.0–295.8 / 272.9–245.3 tok/s | `DMTP` Free JSON `+33%` |
| **多请求并发 `C8` Struct（8 用户）** | **819.6 / 782.8 tok/s** *(稳态 740.5/705.4)* | **531.0 tok/s** *(4.2bpw)* | 批处理 `DFlash2`，`92.6 tok/s/user` |
| **纯预填充 `4K`（`pf_hi`）** | **10,421 / 10,015 tok/s** *(0.39 s)* | **7,106** / 3,280* tok/s | *单卡 80GB 运行 5.1bpw 需使用内存卸载 |
| **纯预填充 `16K` / `32K`（`pf_hi,pf_far`）** | **11,888 / 11,811 tok/s** *(4.2bpw)* | **8,261 / 8,361 tok/s** *(4.2bpw)* | `5.1bpw` `2×`：`11,510 / 11,432 tok/s` |

### 2. 消费级旗舰 — `1×` 与 `2× NVIDIA RTX 3090 24GB`（`sm_86`，PCIe 4.0 x16，Linux）

#### Qwen4-35B-A3B（`v0.4.0`，`1× RTX 3090`，开箱即用严格无损默认配置，`0` 异语种泄漏）

`4.2bpw` 实现 **100.0% 全显存常驻**（`0` 未命中）；`5.1bpw` 可将 **93.6–93.8%（`slots=8`，开箱即用轻量级 DMTP `q4=2`）/ 99.6%（预填充）** 权重常驻显存。

| 测试负载（`sparkDash EN / KO`，开箱即用无损） | `4.2bpw`（`100%` 显存） | `5.1bpw`（`93.6–99.6%` 显存） | 备注 |
| :--- | ---: | ---: | :--- |
| **EN Struct（`T=0.0`，开箱即用无损）** | **636.6 tok/s** *(TTFT 52 ms)* | **544.0 tok/s** *(TTFT 62 ms)* | 默认 `relax=0`（`DMTP` 5.1bpw `483.0`） |
| **KO Struct（`T=0.0`，开箱即用无损）** | **639.3 tok/s** *(TTFT 67 ms)* | **541.6 tok/s** *(TTFT 81 ms)* | 严格无损（`invariance = 0`） |
| **EN / KO Code（`T=0.0`，开箱即用无损）** | 493.6 / **605.0 tok/s** | 487.3 / **514.1 tok/s** | KO Code 相比 `v0.3.2` **`+6.0% / +4.2%`** |
| **EN / KO Prose（`T=0.0`，开箱即用无损）** | 222.9 / **230.8 tok/s** | 243.7 / 214.2 tok/s | KO Prose `4.2bpw` **`+5.6%`** |
| **EN Free JSON（`T=0.0`）** | **393.2 tok/s** *(TTFT 80 ms)* | **333.4 tok/s** *(TTFT 96 ms)* | 相比 `v0.3.2` **`+12.5% / +10.9%`** |
| **EN / KO Guided JSON（`T=0.0`）** | **370.2 / 356.5 tok/s** | **308.1 / 326.8 tok/s** | 逐比特一致 GBNF（EN **`+9.6% / +11.8%`**） |
| **EN / KO Code（`T=0.7` 无损 `DMTP`）** | **462.3 / 526.3 tok/s** | **347.8 / 437.1 tok/s** | **`+9.1% / +11.9%`**（`4.2`），KO **`+24.1%`**（`5.1`） |
| **EN / KO Prose（`T=0.7` 无损）** | **263.1 / 202.4** *(D2)* · **239.0 / 221.1** *(DMTP)* | **227.5 / 190.6 tok/s** *(DMTP)* | 相比 `v0.3.2` **`+39.5% ~ +48.8%`** |
| **多请求并发 `C2 / C4 / C8` Struct** | **907.2 / 895.5 / 832.6 tok/s** | **716.4 / 741.6** *(C2/C4)* | `4.2bpw` `C2` 稳态 **`863.0`**（`+6.8%`） |
| **纯预填充 `4K` 开箱即用（`Q8→FP16` / `MODE=2`）** | **7,715** *(9,163)* tok/s *(0.53 s)* | **6,904** *(8,005)* tok/s *(0.59 s)* | 相比 `v0.3.2` 开箱即用 **`2.64× / 2.54×`** |
| **纯预填充 `16K` / `32K` 开箱即用** | **6,992 / 6,819 tok/s** *(8,160 / 7,909)* | **6,377 / 6,248 tok/s** *(7,302)* | `vx-prefill`，`f16 KV`，`0 fail` |

#### Mistral 5 — `NemoChonk-Nano-95B-A7B-Preview`（`FITQ-4.0bpw` `.fitq`，`43.5 GB`，严格无损，`v0.6.0`）

| 测试负载（`sparkDash EN / KO`，3 次最优） | `2× RTX 3090` PCIe `TP+EP` *(91% 显存)* | `1× RTX 3090` *(40% 显存 + AVX2)* | 备注 |
| :--- | ---: | ---: | :--- |
| **纯预填充 `4K` / `16K` / `32K`** | **4,247.5 / 4,111.9 / 3,649.3 tok/s** | **3,143.0 / 3,092.9 / 2,979.7 tok/s** | `vx-prefill --chunk 2048`（`2×` 为 `3.46×`） |
| **MTP 无损 `T=0.0`（10 条提示词均值）** | **162.5 tok/s** *(EN 180.7 / KO 144.2)* | **111.3 tok/s** *(EN 127.9)* | 默认 `host-ll128-f16`（`2×` `+28.5%`） |
| **EN / KO Struct（`T=0.0`，`--no-relax`）** | **222.8 / 211.0 tok/s** | **176.4 / 133.0 tok/s** | `E[τ] = 5.08` (EN) / `4.38` (KO) |
| **EN / KO Code（`T=0.0`，`--no-relax`）** | **188.0 / 184.7 tok/s** | **135.9 / 124.1 tok/s** | `E[τ] = 3.85` (EN) / `3.74` (KO) |
| **EN Free / EN·KO Guided JSON（`T=0.0`）** | **206.9** / **159.7 · 117.7 tok/s** | **137.3** / **116.2 · 73.2 tok/s** | 严格 JSON Schema GBNF 无损 |
| **MTP 无损 `T=0.7`（10 条提示词均值）** | **140.7 tok/s** *(EN 151.1 / KO 130.3)* | **101.3 tok/s** *(EN 107.6 / KO 95.0)* | 峰值 EN Struct `199.9`（`2×`）/ `153.5`（`1×`） |
| **纯自回归 AR-only（`T=0.0`，无投机解码）** | **94.7 tok/s** *(EN 95.6 / KO 93.9)* | **69.2 tok/s** *(EN 69.9 / KO 68.5)* | `8/8` 实模型 `gpu-kcheck` `bit_diffs=0` |

### 3. 消费级卸载方案 — `RTX 3060 12GB`（`sm_86`，Windows WDDM，PCIe 3.0 x16 + 64 GB 内存）

零调优参数（`v0.4.0` 开箱即用严格无损、`f16 KV`、`0` 异语种泄漏）：

- 自动 WDDM 防分页保护与 Rung 2 `DFlash2 Q4=2`。
- **8 路宽 AVX2 旋转激活 CPU 专家通道**（`FITQ_T4` 上 `210.9 us/row`，相比标量提速 `11.9×`）。

#### Qwen4-35B-A3B `FITQ-4.2bpw`（`12 GB` 显存运行 `32.03 GB` 模型）

| 测试负载（`sparkDash EN / KO`，开箱即用无损） | `DFlash2` 开箱即用（`T=0.0`） | 开箱即用轻量级 `DMTP` | 相比 `v0.3.2` 无损提升 |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct（`1→200`）** | **255.0 / 256.3 tok/s** *(TTFT 155 ms)* | **231.6 tok/s** *(EN Struct)* | **`+3.8% / +6.3%`**（`DMTP` 省 `426 MB`） |
| **EN / KO Code（`binary_search`）** | **157.8 / 218.7 tok/s** | — | **`+20.1% / +32.7%`** |
| **EN / KO Prose（`hash map`）** | **99.8 / 83.5 tok/s** | — | **`+19.0% / +8.7%`** |
| **EN Free / EN·KO Guided JSON** | **159.4** / **151.6 · 167.0 tok/s** | — | Free **`+26.1%`** / Guided **`+15.6% · +44.3%`** |
| **EN / KO Prose（`T=0.7` 无损）** | **90.0 tok/s** *(EN)* | **90.8 / 78.8 tok/s** | EN **`+34.0% / +35.0%`**，KO **`+14.1%`** |
| **纯预填充 `4K` / `16K` 开箱即用** | **`4K` `2,843.1 tok/s`** *(1.44 s)* | **`16K` `2,658.4 tok/s`** *(6.16 s)* | **`+87.0% / +80.9%`**（`H2D 13.0 GB/s`） |

- **单用户韩语对话速度透明预期（`RTX 3060 12GB`，`FITQ-4.2bpw`）**：
  - 峰值 `255+ tok/s`（`Struct`）与 `158–219 tok/s`（`Code`）体现了高投机接受率（`E[τ]=7.5–9.8`）。
  - 开放式**单用户韩语散文（`T=0.7`）**的实测无损速度为 **`70–84 tok/s`**（`E[τ]≈2.0–2.3`）——在同款 12 GB 显卡上仍比标准 llama.cpp 卸载快 `2–3×`。
  - 在 Open WebUI / 对话界面中搭配 `--lang-guard auto` 可消除异常混入的异语种 CJK 字符。
  - 传入 `--max-think-tokens <N>`（或单次请求的 `reasoning_budget_tokens`）可限制过长的 `<think>` / `<|channel>thought` 思考链。
- **`C8` 多用户并发（`FITQ-2.2bpw`，8 用户）**：单张 12 GB RTX 3060 上稳态高达 **`1,032.3 tok/s`**（`129.0 tok/s/user`，重叠解码 `1,126.7 tok/s`）！
- **其他已验证量化档位（`@embedded MTP`，`EXIT=0`）**：
  - `FITQ-2.2bpw`（`73.5%` 显存）：EN/KO Struct **`188.1 / 187.1`**、Code **`159.1 / 167.3`**、Prose **`100.8 / 106.1 tok/s`**（`TTFT 170 ms`，`152.3 us/row`）。
  - `FITQ-5.1bpw`：EN/KO Struct **`138.4 / 137.1`**、Code **`98.0 / 102.3`**、Prose **`85.5 / 74.4 tok/s`**（`235.9 us/row`）。

---

<a id="optimal-setup-guide-multi-gpu-tpep--dflash2--dmtp"></a>

## 最佳配置指南（多 GPU `TP+EP` + `DFlash2` / `DMTP`）

选择合适的**量化档位 × 并行模式 × 草稿模型**可将实际解码速度提升 **`2×–3×`**，在**无 NVLink 的 2+ GPU PCIe 平台**上效果尤为显著。

### 1. 多 GPU 平台黄金法则

- **优先选择全显存 `TP+EP` + `DFlash2`/`DMTP`，而非 `PP`**：
  - `DFlash2`/`DMTP` 需要在同一计算卡（rank）上获取全部 5 个目标采样层（Qwen4-35B 为 `L20/24/28/32/36`；Flash-Next 为 `L5/15/25/35/45`），因此 `PP` 会回退至单层 Native MTP。
  - **`TP+EP`**（包含**无 NVLink 的纯 PCIe 自动 TP**）会在每张 GPU 上保留所有层，从而解锁 **`B=16` `DFlash2`/`DMTP`**（相比 `PP` + MTP 提速 **`+47–80%`**，代码/结构化任务最高可达 **`2×+`**）。
- **自动纯 PCIe `TP+EP`（`--stages auto`）**：
  - 传入 `--stages auto` 并设置 `VX_DFLASH2_MODEL=<dir>`。
  - 当满足 `K ∈ {2, 4}`、`min_link >= 6.0 GB/s`、`min_spd >= 0.70 × max_spd` 且每个 rank 均可完整容纳 `100%` 路由专家时，规划器会对 `TP+EP` 应用 `0.70×` 延迟偏好系数。
  - 若需强制启用 `TP+EP`（禁止回退单卡），请传入 `--stages 0,1 --parallel tp_ep`。
- **`2× 12 GB` / `2× 16 GB` 显存选型技巧**：
  - 降低一档 FITQ 量化，使各卡在 `TP-2` + `DFlash2` 下实现 `100%` 全显存常驻，通常优于在 `PP`/卸载模式下运行更高精度的量化。
  - 独立 `DFlash2` 会跳过未使用的 `@embedded` MTP 加载（节省 **`~0.8 GB`**）；显存紧张时可附加 `VX_DFLASH2_Q4=2`。

### 2. 推荐起始配置组合

| 硬件配置 | 推荐模型（`vx pull`） | 并行模式 | 推荐草稿模型 | 核心提示 |
| :--- | :--- | :--- | :--- | :--- |
| **1× 8 GB**（`RTX 3060 Ti / 3070`） | `qwen4-2.2bpw` *(或 Gemma 4 `Q4_K_M`)* | 单卡 `VR` 卸载 | `@embedded` *(或 `gemma4-26b-dflash`)* | 开箱即用 `1×8192` + `KvTier::Ram` 救援（`>=1024`）；`VX_MMAP_OFFLOAD=1` 保持 1× 内存占用 |
| **1× 10–12 GB**（`RTX 3060 / 3080`） | `qwen4-4.2bpw` *(或 Gemma 4 `Q4_K_M`)* | 单卡 `VR` 卸载 | `qwen4-dflash2-b16` *(代码)* / `@embedded` *(散文)* | 开箱即用 `1×16384`；自动 `HOST_EMB`、`VX_RQ_CACHE=1` 快速重启、开箱即用 AVX2 CPU 通道 |
| **1× 24 GB**（`RTX 3090/A5000`） | `qwen4-4.2bpw` / `3.4bpw` / Gemma 4 `Q4_K_M` | 单卡全显存 | `qwen4-dflash2-b16` / `dmtp-b16` / `gemma4-26b-dflash` | 同卡零拷贝；长上下文或启用 `mmproj` 建议使用 `3.4bpw` |
| **2× 12 GB PCIe**（`2× RTX 3060 / 3080 Ti`） | **`qwen4-3.4bpw`** / **Gemma 4 `Q4_K_M`** | **纯 PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`gemma4-26b-dflash`** | Windows WDDM 显存紧张时附加 `VX_DFLASH2_Q4=2` |
| **2× 16–24 GB PCIe**（`3090/A4000/A5000`） | **`qwen4-5.1bpw`** / **Mistral 5 `FITQ-4.0`** | **纯 PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`dmtp-b16`** / `MTP` | 高精度全显存 `TP-2` + `B=16` 草稿模型 |
| **4× 16–24 GB / 2× 40–48 GB** | `flash-3.4bpw` / `4.2bpw` *(125.7B)* | **自动 TP（`TP-4`/`2`）** | `flash-dflash2` / `flash-dmtp-b16` | 在 `N+1` 多卡平台上可设置 `VX_DFLASH2_DEVICE=<aux>` 进行专用异步起草 |
| **1× 64–80 GB**（`CMP 170HX / A100-80G`） | `flash-3.4bpw` *(64G)* / `4.2bpw` *(80G)* | 单卡全 HBM | `flash-dflash2` / `flash-dmtp-b16` | 亦可在单卡 `1× A100` 上运行 `qwen4-4.2bpw`（`697.1 tok/s`） |
| **2× 80 GB NVLink**（`2× A100-SXM4`） | `qwen4` / `flash`（`4.2` 或 `5.1bpw`） | **NVLink `TP-2`** | `dflash2` *(T=0/C8)* / `dmtp-b16` *(T=0.7)* | 最高 `799.8`（Qwen4）/ `552.5 tok/s`（Flash-Next）；`C8` 达 `1,314 tok/s` |

> 请在 `vx serve` 启动日志中确认出现 `(TP-EP-2)` / `(TP-EP-4)`（且未出现 `falling back to single card`）以及 `dflash2: LIVE engine loaded`。

```bash
# 1× RTX 3070 8 GB（开箱即用 1×8192 + 快速 1× 内存 mmap + Open WebUI 语言守卫）
VX_MMAP_OFFLOAD=1 \
  ./build-ampere/vx serve ./models/qwen4-2.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw-00001-of-00002.gguf \
  --lang-guard auto --max-think-tokens 2048 --host 127.0.0.1 --port 8080

# 2× RTX 3060 12 GB PCIe — 全显存 TP-2 + DFlash2 B=16（或替换为 Gemma 4 26B-A4B + gemma4-26b-dflash）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 VX_DFLASH2_Q4=2 \
  ./build-ampere/vx serve ./models/qwen4-3.4bpw/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw-00001-of-00002.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

### 3. 如何选择草稿模型（Drafter）？

- **`DFlash2 B=16`**（`qwen4-dflash2-b16` / `flash-dflash2`）— **默认推荐**：
  - 在 `T=0.0`、代码生成、结构化输出、语法约束 JSON 及 `C8` 批处理场景下速度最快。
  - 自动跳过未使用的 `@embedded` MTP（节省 `~0.8 GB` 显存）。
- **`DMTP B=16`**（`qwen4-dmtp-b16` / `flash-dmtp-b16`）— **`T=0.7` 采样场景最佳**：
  - 在创意散文与自由 JSON 任务中领先（`T=0.7` 下较 DFlash2 快 `+16–35%`）。
  - 需要 `@embedded` 或 `mtp.vxd` 为 `T1` 提供条件信息。
- **仅使用 Native MTP** *(不设置 `VX_DFLASH2_MODEL`；自动发现或传入 `--drafter @embedded` / `mtp.vxd`)*：
  - 额外显存开销极低；适合 `PP` 或显存受限的 8–12 GB 散文对话负载。

---

<a id="scope--hardware-targets"></a>

## 支持范围与目标硬件

- **GA100（`sm_80`）**：
  - **NVIDIA A100 40/80 GB**（PCIe 4.0 与 SXM4 NVLink 3.0 `600 GB/s`，108 个 SM，每 SM 164 KB SMEM）。
  - **完全解锁版 CMP 170HX 64/80 GB**（70 SM 软件解锁或 108–128 SM VFI 完全解锁，`~1,493–1,900 GB/s` HBM2e）。
- **消费级 / 工作站 Ampere（`sm_86`）**：
  - **RTX 3050–3090 Ti / RTX A2000–A6000 / A40**（每 SM `100 KB` SMEM，全速 `m16n8k32` INT8 Tensor Core）。
  - 默认与 `sm_80` 同步编译（`CX_CUDA_ARCH="80-real;86-real"`）。
- **支持平台**：
  - **Linux `x86_64`**（`AVX2`/`AVX-VNNI`/`AVX-512`，CUDA 12.9 / 13.x，GCC 13+ 或 Clang 17+）。
  - **Windows `x86_64`**（MSVC 2022 + Ninja + CUDA 12.9 / 13.x，内置 WDDM 安全显存保护）。
- **支持模型**：
  - **`qwen4exp`**：`Qwen3.8-Flash-Next 48L/512E` 与 `Qwen4-35B-A3B 40L/256E`（38 种量化格式）。
  - **`mistral5`**：`NemoChonk-Nano-95B-A7B-Preview`（原生 `.fitq` + GGUF FITQ-128 + `Q8_0`/`BF16`/`F16`/`F32` + `mistral5_mtp`）。
  - **`gemma4`**：`Gemma 4 26B-A4B-it` MoE（30+ 种标准 GGUF 格式 + `z-lab/gemma-4-26B-A4B-it-DFlash` `B=16`）。

---

<a id="documentation-map"></a>

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | 异语种泄漏防治、`--lang-guard`、`--ko-en-penalty` 与推荐采样配方 |
| **[profiles/ampere/README.md](profiles/ampere/README.md)** | 各型号显卡显存预算、纯 PCIe 自动 TP 规则（`--parallel tp_ep`、`VX_DFLASH2_Q4`）及各卡基准数据 |
| **[docs/MODELS.md](docs/MODELS.md)** | 完整的 Qwen3.8-Flash-Next、Qwen4-35B、Mistral 5 及 DFlash2/DMTP 模型目录 |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`、strict 与 relax 差异及 `--opt-in` 控制项 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 完整 CLI 参数与公开 `VX_*` 环境变量参考手册 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | 引擎内部架构解析与 Ampere 专属分支指南 |

---

## 许可证

MIT — 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
