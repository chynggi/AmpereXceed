# CUDAXceed v1.0.1 发布说明 — 单一全架构 7-SM Linux CUDA 发行包、社区 GGUF 加速内核与编程智能体服务加固

<p align="center">
  <a href="RELEASE_NOTES_v1.0.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.1** 是面向 `CUDAXceed` 与全部 **10 个特化派生仓库**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed` 以及 5 个精简 `*-Dense` 分支）的首个生态协同补丁版本。在 `v1.0.0` 基础上，本版本借助多入口 `vx` 二进制与 fatbin 压缩交付单一全架构 7-SM 便携式 Linux CUDA 12.9 发行包（`499.99 MiB << 2 GiB`），同时带来向量化社区 GGUF 高速 GEMV 内核（全 6 代架构 `0 B` 溢出）、生产级编程智能体与 HTTP 服务加固、Windows UTF-8 / WDDM TDR / 主机内存安全保护，以及来自 4 位社区贡献者的 7 个已合入 Pull Request。

---

## 1. 发布亮点

### 1.1 单一全架构 7-SM 便携式 Linux CUDA 发行包（`499.99 MiB << 2 GiB`）与发行体验

- **多入口 `vx` 二进制 + 相对符号链接（Unix 默认 `VX_MULTICALL=ON`，`src/cli/multicall.h`、`vx_main.cpp`、`vx_{serve,spec,tier,pf}_main.cpp`、`CMakeLists.txt`）**：将 `vx-serve`、`vx-spec`、`vx-tier`、`vx-prefill` 整合进按 `argv[0]` 基名分发的单一 `bin/vx`（7-SM 合计 `545.55 MiB`），并将 4 个姊妹命令安装为 2 字节相对符号链接 `-> vx`，消除 5× CUDA fatbin 重复体积。Windows 保留独立 `.exe` 目标（`VX_MULTICALL=OFF`），同时在 MSVC `/W4 /WX` 下编译校验多入口分发代码（`VX_MULTICALL_EMBED=1`）；精简 `CX_MODEL_SCOPE=dense` 分支不受影响。
- **CUDA Fatbin 压缩（`VX_CUDA_FATBIN_COMPRESS=ON`）**：在 `CMakeLists.txt` 与 Dense 分支 CMake 模板（`scripts/export_fork.py`）中为 CUDA `>= 12.9` 启用 `--compress-mode=size`（旧版 CUDA 使用 `-Xfatbin=-compress-all`），将 7-SM Linux 单包压缩至 **`499.99 MiB`**（`524,275,482` B），Windows `sm_86` `vx.exe` 缩减至 **`101.03 MiB`**。
- **Linux 全架构单包与 4 分片并行 CI（`.github/workflows/release.yml`、`scripts/ci_cuda_shard.py`、`scripts/install.sh`）**：
  - 将原先 Linux 四分包整合为单一全架构 7-SM 发行包 **`cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz`**（`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`，`glibc <= 2.35`，静态链接 `libstdc++`），开箱支持跨代异构多 GPU 组合（如 `V100 + RTX 3090`、`RTX 3090 + RTX 5090`、`RTX 4090 + RTX 5090`）。
  - 新增确定性 4 分片 `.cu.o` 并行编译（`scripts/ci_cuda_shard.py`，实测 `0` 次 CUDA 重编译）汇聚至单一链接/CTest/打包作业，确保 4-vCPU GitHub Actions 运行器从容控制在 360 分钟上限之内。
  - Windows CI 保留四分包 + 纯主机 `.zip` 矩阵（同样受益于 `--compress-mode=size`，每包 `<2 GiB`）及更新后的 `scripts/package_windows_release.ps1`。
  - 升级 `scripts/install.sh`，通过 `readlink` + `ln -snf` 完整保留相对符号链接，并在全部 11 个仓库中为所有 `grep` 调用加上 `--` 保护。
- **统一版本、`vx pull`、自动发现与 CLI 一致性**：
  - 引入 `src/core/version.h`（`VX_VERSION_STR = "1.0.1"`，`print_version_banner`），并将 `CMakeLists.txt`、`scripts/export_fork.py` 与全部 10 个 `fork/profiles/*.cmake` 统一升级至 `1.0.1`。
  - 升级 `scripts/vx_pull.py`、`scripts/install.ps1`、`Dockerfile` 与 `src/dense/cli/bundle_hub.cpp`，统一 4/5/6 位分片 GGUF 位数匹配正则与 fail-closed `1..N` 完整性校验；增强自动发现（`src/serve/bundle_discovery.cpp`），在 `--config` 合并前规范化 CLI 别名（`src/serve/cli.cpp`），在 Dense 委派前归一化 `--kv` / `--kv-mode`（`int4`、`i4`、`kv_fp16`、`kv_int8`、`kv_q4`、`f32`、`k32`，覆盖 `src/cli/vx_main.cpp` 与 `src/dense/cli/axd_main.cpp`），并在全部 4 个 Dense CLI 命令（`run`、`serve`、`chat`、`bench-serve`）中统一复用 `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()`，先于 GGUF 打开前检测 `is_dflash_safetensors_dir()`。
  - 纳入四语 147 检查点 `karwin7664/*` Hugging Face 目录与 `scripts/sync_hf_catalog.py`（`a6e40e4`），以及单卡卸载 V100 上 `Mistral 5` 长上下文预填充与解码提速（`34196a9`）。

### 1.2 服务器、编程智能体与 WebUI 加固

- **多协议智能体 API 与非阻塞 SSE 队列**：加固 MoE（`src/serve/`）与 Dense（`src/dense/server/`）的 OpenAI `/v1/chat/completions`、`/v1/responses`、Anthropic `/v1/messages` 及 Ollama `/api/chat`、`/api/generate` 协议处理并返回结构化 `context_length_exceeded` 错误码。将全部 5 条 Dense SSE 路径解耦至每请求有界队列 `BoundedStreamQueue`（`src/dense/server/openai_server.{h,cpp}`，由 HTTP 工作线程以恢复后的 `kSendTimeoutMs = 30000` 执行 `::send()`），防止慢客户端阻塞 GPU 调度线程；同时在 `src/serve/{sched.{h,cpp},openai.cpp}` 中由调度线程向互斥保护的 `SchedStats` 发布 `kv_total_pages`/`kv_free_pages`，实现无锁竞态的 `Api::health()`。
- **严格 Qwen4 Jinja `reasoning_effort` 与 Gemma 4 `continue_final` 修复**：在严格 Qwen4 Jinja 模板中自动执行 `"none" -> "off"`、`"medium" -> "high"` 归一化并消除与 `enable_thinking` 的冲突（`src/serve/openai.cpp`）；修复 Gemma 4 `continue_final == true`（`src/dense/server/openai_server.{h,cpp}`），使 `Gemma4OutputStreamParser` 直接以正文状态启动而非误归入 `reasoning_content`。
- **Fail-Closed 鉴权、优雅退出、UTF-8 截断与批调度器**：绑定非回环地址（`--host 0.0.0.0`）时默认强制要求 `--api-key <key>` 或 `VX_API_KEY`（隔离本地容器可显式传入 `--allow-unauthenticated`；保留 `GET`/`HEAD` `/api/version` 探测）。确保存在活跃 HTTP Keep-Alive 连接时 `SIGINT`/`SIGTERM` 仍干净退出（`rc=0`）；消除 token 上限截断产生的尾部 `U+FFFD`（`0 \ufffd`）；在 `src/dense/spec/batch_scheduler.{h,cpp}` 中对每槽位 DFlash `step_adv` 做上界夹紧以消除接近 KV 池上限时的误报 `503 kv_pool_exhausted`；`tests/serve_protocol_fixture.cpp` 扩展至 **`3,262` 项校验**。

### 1.3 社区 GGUF 内核、加载器、Windows 与多 GPU 稳定性

- **社区 GGUF 向量化高速 GEMV 内核（全 6 代架构 `0 B` 溢出）**：为 `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`、`IQ4_NL`、`Q4_0` 实现向量化高速 GEMV 内核（`src/dense/kern/gpu_ggml_dequant_sm86.cuh`、`src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`），在 `sm_70/75/80/86/89/120a` 全部 6 代架构达到 `0 B` 溢出，并通过 **`196/196` Fast-GEMV 扫描**与 **`30/30` Suite 7a**（`src/dense/cli/axd_kcheck.cu`）。
- **GGUF 加载器、Gemma 3 SWA 与多 GPU `TP`/`PP` 安全**：支持 Gemma 3 标量 `attention.sliding_window_pattern` 周期（`src/dense/model/dense_model.cpp`），完善多分片 GGUF 解析与缺失提示（`src/gguf/gguf.cpp`），新增带自动 `PP` 回退的 `can_use_gguf_tp()`（`src/dense/engine/tp2_engine.cu`），并在 `src/multi/multi_engine.cpp` 全面接入 `vx::multi::probe_live_pair_link()` 异构 BAR1 P2P 安全检查。
- **Windows UTF-8、WDDM TDR 与主机内存预检保护**：新增 `vx::platform::fopen_utf8`（`src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}` 在 Windows 使用 `_wfopen_s`）、VT100 Unicode 控制台与 `VirtualUnlock` 缓存释放、防止触发 Windows 2 秒 TDR 的 WDDM 队列刷新（`src/dense/engine/hybrid_engine.cu` 在 `M >= 512` 时每 8 层调用 `cudaStreamQuery`），以及覆盖 `DeepSeek-V4.1`（`src/ds41/ds41_engram.cpp`）、`Hy4.1-flash`（`src/hy4/hy4_engram.cpp`）和 Dense 规划器（`enforce_host_ram_preflight`）的统一 `vx::platform::ram_probe()` 主机内存预检。

### 1.4 后续 `v1.1` 量化路线图

> [!NOTE]
> **后续 `v1.1` 路线图**：专用 **`FITQ 2.0`** 量化格式支持仍按计划排期在即将发布的 **`v1.1`** 次版本中落地，覆盖 `CUDAXceed` 与全部 10 个架构分支。`v1.0.1` 当前提供经完整验证的 `VTQ 1.0`、`TuringQ TQ4`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、`MXFP8`、`NL3`/`NL4` 以及 30+ 种社区 GGUF 格式。

---

## 2. 已合入的社区 Pull Request

衷心感谢以下 4 位社区贡献者，其 7 个已合入 PR 均已集成至 `CUDAXceed v1.0.1` 并同步至全部 10 个架构分支：

- **`@bsc00111130-droid`**（**`CUDAXceed#13`**，合入 `8f21922` / 提交 `a08f9c2`）：修复 `src/kern/registry.{h,cpp}` 中 FITQ/VTQ exact S1 参考回退遮蔽专用 `dense2`/`hc3` 内核的问题，并在 `tests/plan_fixture.cpp` 固化 **`77` 项内核选择不变量**。
- **`@ALLOC20`**（**`VoltaXceed-Dense#13`**，合入 `e440905b`，解决 `VoltaXceed-Dense#12`）：修复 `sm_70` TP=2 DFlash-2 启动崩溃（rank-0 承担完整 LM 头 + DFlash-2、rank-1 放置 `VisionEncoder` 实现显存均衡），新增 `sm_70` Tensor-Core GQA `k_flash_spec_m8n8k4_d128_sm70`（`168` 寄存器、`0 B` 溢出），为 `k_flash_prefill_m8n8k4_d128_sm70` 新增分页 KV 支持，升级 128-bit P2P AllReduce（`k_tpn_cta_torq_fused_norm_rot128`，在 `sm_70`/`sm_86`/`sm_120a` 均 `0 B` 溢出），并新增混合主机预填充。
- **`@SINANJJ-tech`**（**`CUDAXceed#12`**，合入 `d5f5515`）：率先提出在 GitHub `<2 GiB` 资产上限内将预构建 CUDA 发行包按 4 个架构包拆分（Windows `.zip` 矩阵延续该方案，Linux 端在 `v1.0.1` 进一步整合为单一 `499.99 MiB` 全架构 7-SM 多入口压缩包）。
- **`@USSUERNAME`**（**`CUDAXceed#10`** 合入 `b357f1b` / `65e5faf`、**`CUDAXceed#11`** 合入 `29f0705` / `e2fc31a`、**`CUDAXceed#14`** 合入 `b6b773d` 与 **`CUDAXceed#15`** 合入 `b55c3cd`）：贡献初代向量化 `Q4_K` 高速 GEMV 与社区 DFlash GGUF 兼容支持，消除 MoE（`#11`）与 Dense（`#14`）服务在生成上限截断不完整 UTF-8 字节导致的 `U+FFFD` 输出，并在包发现阶段新增 `dflash.target_layers` 别名与负数层 ID 校验（`#15`）。

---

## 3. 双平台实测验证矩阵

以下全部结果为在物理硬件上直接采集的一手实测数据（零估算）：

| 验证目标 | 平台、硬件与测试条件 | 已验证结果 |
| :--- | :--- | :--- |
| **Linux 纯主机构建与 CTest** | GCC 13.3，`-DVX_CUDA=OFF -DVX_WERROR=ON`，`-static-libstdc++ -static-libgcc` | **157/157 目标**，`0` 警告/错误，**31/31 CTest PASS**（`vx-multicall-links`、`vx-mtp-fetch-offline`、`vx-pull-offline`、`3,262` 项服务协议校验） |
| **Linux 7-SM 全架构单一 CUDA 12.9 构建与打包** | GCC 13.3 + CUDA 12.9（`70;75;80;86;89;90a;120a`，`-DVX_WERROR=ON`，`--compress-mode=size`，`VX_MULTICALL=ON`） | **242/242 目标**，`0` 警告/错误，**31/31 CTest PASS**，`ptxas -v` **`0 B` 溢出**（`k_flash_spec_m8n8k4_d128_sm70` & `k_tpn_cta_torq_fused_norm_rot128`），`bin/vx` = **`545.55 MiB`**（`572,047,312` B）+ 4 个相对符号链接 `-> vx`，`cuobjdump` 确认全部 7 个 SM，`ldd` `0 libstdc++.so`，发行包 **`499.99 MiB`**（`524,275,482` B `<< 2 GiB`），`install.sh` 符号链接安装 PASS |
| **真机 V100 内核自检** | Tesla V100（`sm_70`），Linux 7-SM CUDA 12.9 二进制 | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV + 原生 FITQ 1.0 + Volta `m8n8k4`） |
| **真机双 V100 TP=2（`Qwen3-8B`）** | 2× Tesla V100-SXM2-16GB（`sm_70`），`Qwen3-8B-Q8_0.gguf`，`T=0.0` 无损 | PCIe `PIX`：**`78.31 tok/s`** · NVLink `NV2`：**`114.24 tok/s`**（比特完全一致，严格无损） |
| **真机双 V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB（`sm_70`），NVLink `NV2`，`gemma4-31b-win16g-dflash.gguf`，`T=0.0` 无损 | **`64.47 tok/s`**（`E[τ]=2.14`，无损；`VisionEncoder` 位于 rank-1，`free_after=5916.8 MiB`） |
| **真机 V100 MoE 与 Dense HTTP/SSE 压测** | Tesla V100（`sm_70`），`VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` 与 Dense 服务 | `reasoning_effort="none"` 与 `"medium"` HTTP `200`，`SIGINT` 干净退出（`rc=0`），Dense HTTP/SSE 压测 **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 构建与 CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`，`--compress-mode=size`，RTX 3060 12 GB WDDM） | **242/242 步骤**，`0` 错误，`0` MSVC 警告，压缩后 `vx.exe` = **`101.03 MiB`**，**30/30 CTest PASS**（`3,262` 项服务协议校验、`axd-host-tests` `0` 失败、`vx-pull-offline` PASS），独立运行 + Windows 多入口 `argv[0]` 分发 PASS |
| **真机 Windows RTX 3060 功能验证** | Windows 11，RTX 3060 12 GB（`sm_86` WDDM） | `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV），`vx gpu-kcheck --synthetic` **`0 failure(s)`**，韩文 UTF-8 路径 `fopen_utf8` **PASS**（`0 \ufffd`），非回环 fail-closed **PASS**，PowerShell AST **`0` 错误** |
| **发布前 PR 审查门禁** | Codex PR 审查门禁 v2.1（`gpt-6.3-astra`，上限 3 轮）+ 最终自审 | Round 1（`9/9` P1 闭环）· Round 2（`4/4` P1 闭环）· Round 3 全新会话（`1` P0 + `7` P1 + `2` P2 闭环 + 两阶段 Dense 委派简化）→ 最终 Linux/Windows `-Werror`/`/WX` + CTest + 逐行自审 **`P0=0 / P1=0`** |

---

## 4. 10 分支生态补丁版本同步映射（`v1.0.0 → v1.0.1`）

全部 10 个特化派生仓库均通过 `scripts/export_fork.py --target all --sync-existing` 从 `CUDAXceed v1.0.1` 确定性同步（经 `tests/test_export_fork.py` 验证 `ALL 10 TARGETS PASS`），并统一升级至补丁版本 **`v1.0.1`**：

| 仓库名 | 模型范围 | 目标 SM（`CX_ARCH_PACKS`） | 二进制 / 别名 | 版本变更 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ 符号链接/套件） | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | 精简 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ 符号链接/套件） | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | 精简 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ 符号链接/套件） | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | 精简 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ 符号链接/套件） | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | 精简 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ 符号链接/套件） | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | 精简 Dense/VLM | `sm_120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
