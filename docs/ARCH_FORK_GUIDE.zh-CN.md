# CUDAXceed 多架构内核包与中心辐射分支指南

<p align="center">
  <a href="ARCH_FORK_GUIDE.md">English</a> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.0** 将全部 NVIDIA GPU 代际（`sm_61` Pascal 便携兼容 + **6 代原生特化架构**：`Volta sm_70`、`Turing sm_75`、`Ampere sm_80/86`、`Ada sm_89`、**`Hopper sm_90a`**、`Blackwell sm_100a/103a/120a/121a`）以及全部 LLM/VLM 模型家族（MoE/混合架构 + 通用 Dense/VLM）统一整合至单一上游真相源（SSOT）代码库。

全部 **12 个**面向特定架构优化的衍生分支均保持零冲突与轻量化：
- **6 个完整 MoE + Dense 分支**：`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、**`HopperXceed`**、`BlackwellXceed`
- **6 个轻量独立 Dense/VLM 分支**：`VoltaXceed-Dense`（`vxd`）、`TuringXceed-Dense`（`txd`）、`AmpereXceed-Dense`（`axd`）、`AdaXceed-Dense`（`adx`）、**`HopperXceed-Dense`（`hxd`）**、`BlackwellXceed-Dense`（`bxd`）

---

## 1. 双轴构建拓扑（`CX_ARCH_PACKS` × `CX_MODEL_SCOPE`）

[`cmake/arch_pack.cmake`](../cmake/arch_pack.cmake) 无需修改 `CMakeLists.txt` 或核心 `vx::` 命名空间，即可通过两个正交轴参数化所有构建配置：

1. **硬件架构轴（`CX_ARCH_PACKS`）**：
   - **`all`** *（上游默认）*：自动编译当前 `VX_CUDA_ARCH` / `nvcc` 版本支持的全部已安装内核包（`volta`、`turing`、`ampere`、`ada`、`hopper`、`blackwell`、`portable`）：
     - **CUDA 12.8 / 12.9**：同时编译包含 Volta `sm_70`、Turing `sm_75`、Hopper `sm_90a` 与 Blackwell `sm_100a/103a/120a/121a` 在内的 `sm_61..sm_121a`。
     - **CUDA 13.0+**：当 `nvcc --list-gpu-code` 不含 `sm_70` 时，CMake 自动跳过 `src/arch/volta/*.cu`，干净编译 `sm_75..sm_121a`。
   - **显式列表**（如 `"volta;portable"`、`"turing;portable"`、`"ampere;portable"`、`"ada;ampere;portable"`、`"hopper;ampere;portable"`、`"blackwell;ampere;portable"`）：仅编译指定内核包及必备 `portable` 回退包。

2. **模型范围轴（`CX_MODEL_SCOPE`）**：
   - **`all`** *（上游与 `*Xceed` 默认）*：同时构建 MoE/混合架构（`qwen4exp`、`mistral5`、`gemma4`、`ds41`、`hy4`）与通用 Dense/VLM（`src/dense/`）。
   - **`dense`** *（`*Xceed-Dense` 轻量分支默认）*：
     - 从构建图中彻底排除所有 MoE 编译单元及 MoE 主机/CUDA 静态库。
     - 生成精简的 `vx` 可执行文件及分支兼容别名（通过 `CX_COMPAT_BIN_ALIAS` 输出 `vxd`、`txd`、`axd`、`adx`、`hxd` 或 `bxd`）。
   - **`moe`**：仅构建 MoE/混合架构家族，不包含通用 Dense（`src/dense/`）。

---

## 2. 目录结构与运行时多包动态派发

多个架构包链接进**同一个二进制文件**，并在运行时按检测到的单卡 `compute_capability` 独立派发（彻底消除全局静态 CUDA 缓存，由 `vx-no-global-cuda-static` 在 CI 中强制检验）：

```text
CUDAXceed (上游核心枢纽 · 标准二进制：vx)
 ├── cmake/arch_pack.cmake             — 多包与 CX_MODEL_SCOPE 解析器 + fork/profile.cmake 加载器
 ├── scripts/export_fork.py            — 确定性 12 目标 SSOT 导出器（6 MoE + 6 轻量 Dense）
 ├── fork/
 │    ├── profile.cmake                — （可选，仅提交于衍生 MoE 分支；上游主干不存在）
 │    └── profiles/                    — 全部 12 套参考配置（-DCX_FORK_PROFILE=<name>）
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
 │    ├── execution_tier.h             — 标准“架构 x 模型”支持矩阵（vx arch-matrix）
 │    ├── arch_hooks.h                 — 多包注册表与运行时 SM 派发契约
 │    ├── arch_registry_dispatch.cpp   — 按优先级聚合已启用架构包 -> portable 回退
 │    ├── volta/                       — sm_70 HMMA.884、VTQ 1.0 (64..69)、FITQ 2.0、非对称 TP+EP（按 TU 编译 70-real）
 │    ├── turing/                      — sm_75 TuringQ TQ4 IMMA.8832（位切片 W4A8/W4A4）、IMMA.8816、HMMA.1688（64 KiB SMEM）
 │    ├── ampere/                      — sm_80/86 m16n8k16 与 m16n8k32 IMMA、cp.async、FITQ 2.0 / FITQ-128 / FITQ 1.0
 │    ├── ada/                         — sm_89 Ada-Dual-8：AdaPair-S8 IMMA、全速 FP8 E4M3/128、自适应 L2
 │    ├── hopper/                      — sm_90a WGMMA (FP8/INT8/FP16)、TMA、228 KiB FA3/MLA、W4A8-FP8、PDL、50 MiB L2
 │    ├── blackwell/                   — sm_100a/103a tcgen05/TMEM (227 KiB) 与 sm_120a/121a mxf4nvf4、MXFP8 0x7F 2x、TMA Reduce-Add
 │    └── portable/                    — 通用 CUDA 回退包，确保 sm_61..sm_121a 开箱即用
 ├── src/dense/                        — 通用 Dense/VLM 引擎（统一全部 6 个 *-Dense 引擎，FITQ 2.0 + FITQ 1.0 + VTQ）
 ├── src/ds41/                         — 跨 OS / 跨 SM DeepSeek-V4.1 CED MoE + Engram + DSpark 引擎
 └── src/hy4/                          — 跨 SM Hy4.1-flash 混合 Gated-MLA (DSA+SWA) + LatentMoE + Engram + DFly2.1
```

---

## 3. 确定性 12 分支 SSOT 导出（`scripts/export_fork.py`）

`scripts/export_fork.py` 从 `CUDAXceed` 确定性导出全部 12 个特化仓库，同时完整保留各分支的 `.git/`、4 语种 `README*.md`、`CHANGELOG.md`、`docs/` 与 `assets/`：

```bash
# 将全部 12 个分支（6 MoE + 6 轻量 Dense）同步至现有分发目录
python scripts/export_fork.py --target all --dest-root /path/to/fanout --sync-existing

# 导出单个分支（例如 HopperXceed 或轻量 HopperXceed-Dense）
python scripts/export_fork.py --target hopperxceed --dest /path/to/fanout/HopperXceed --sync-existing
python scripts/export_fork.py --target hopperxceed-dense --dest /path/to/fanout/HopperXceed-Dense --sync-existing
```

- **完整 MoE + Dense 分支**（`voltaxceed`、`turingxceed`、`amperexceed`、`adaxceed`、`hopperxceed`、`blackwellxceed`）：1:1 同步受管源码/构建/测试/脚本/配置目录，激活 `fork/profile.cmake`，同步 `LICENSE` + `THIRD_PARTY_NOTICES.md`，并按分支标识符渲染 `.github/workflows/ci.yml`。
- **轻量独立 Dense/VLM 分支**（`voltaxceed-dense`、`turingxceed-dense`、`amperexceed-dense`、`adaxceed-dense`、`hopperxceed-dense`、`blackwellxceed-dense`）：导出 `src/dense/*` -> `src/*` 与精确共享核心闭包（零 MoE 冗余代码）、独立 `CMakeLists.txt` v1.1.0（`vxd`/`txd`/`axd`/`adx`/`hxd`/`bxd` + `vx` 别名）、`LICENSE` + `THIRD_PARTY_NOTICES.md`、`ptxas` 零溢出审计门禁与统一 GitHub Actions CI。

---

## 4. 零冲突分支 ↔ 上游合回流程

1. **在特化分支中开发**（例如 `VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`HopperXceed`、`BlackwellXceed` 或 `*-Dense`）：
   - 架构专属内核变更放在 `src/arch/<pack>/` 内（Dense/VLM 功能放在 `src/dense/` 内）。
   - 将 SM 专属内联 PTX 置于 `#if __CUDA_ARCH__ == ...`（或特性宏）保护之下，确保多架构胖二进制在所有 SM 目标上都能干净汇编。

2. **合回 `CUDAXceed` 前的必过验证门禁**：
   - **纯主机构建与完整单元测试（含覆盖全部 12 个目标的 `vx-export-fork-selftest`、`vx-hopper-policy-fixture`、`vx-silicon-atlas-policy-fixture`、`vx-blackwell-wave4-policy-fixture` 与 `vx-plan-fixture` PASS 27）**：

     ```bash
     cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DVX_CUDA=OFF -DVX_WERROR=ON
     cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
     ```

   - **多架构 CUDA 构建（`-DVX_WERROR=ON`，Linux 7 架构 `70;75;80;86;89;90a;120a` + Windows MSVC `/W4 /WX`）**：热路径内核零寄存器溢出（`audit_ptxas_spills.py` + 构建期 `vx-kernel-stack-ratchet`）、静态共享内存 `<= 64 KiB`（`sm_80/90a/100a/103a` 按需动态 SMEM）、`vx gpu-kcheck --synthetic`（`0 failures`）以及 `vx dense kcheck`（`0 failures`）。
   - **满血 TDP 物理硬件基准测试**：
     - 运行标准化 `sparkDash`（EN）+ `sparkDash-KO`（`vx-prefill` 4K/16K/32K + Best-of-3 解码/投机解码 `T=0.0` 与 `T=0.7`）。
     - 同时报告吞吐量、`E[τ]`、无损校验（`--no-relax`）及物理屋顶线余量（`<2%` 收敛，`CUPTI dropped=0`）。

3. **升级支持矩阵状态**：
   - 验证通过后更新 [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) 及 4 语种 README（`README.md`、`README.ko.md`、`README.zh-CN.md`、`README.ja.md`）。
   - 将对应 `(ModelFamily, Architecture)` 单元格从 `PortableCompat`（`✅`）晋升为 `NativeSpecialized`（`⭐`），随后干净合入 `CUDAXceed`。

---

## 5. 各代架构工程要点

- **Volta（`sm_70` — Tesla V100 16/32 GB、Titan V）**：
  - 离线编译 `sm_70` SASS 需要 CUDA 12.8–12.9。
  - 在无 `cp.async` 和 `ldmatrix` 条件下，采用第 1 代 `mma.sync.aligned.m8n8k4` FP16 Tensor Core（`HMMA.884`）与 `VTQ 1.0`（`64..69`）Quadpair 布局。
- **Turing（`sm_75` — Quadro RTX 6000/8000、Titan RTX、RTX 2080 Ti、Tesla T4）**：
  - 严格遵守 Turing 单 SM 最大 `64 KiB` 共享内存上限（零个超过 `64 KiB` 静态 SMEM 的内核），不依赖 `cp.async`。
  - 充分利用 Turing 独有的亚字节 Tensor Core ISA：基于 `mma.sync.aligned.m8n8k32.row.col.s32.s4.{s4,u4}.s32`（`IMMA.8832`）的 **TuringQ（`TQ4`）** 位切片 `W4A8`/`W4A4`，以及 `IMMA.8816`（`INT8`）和 `HMMA.1688`（`FP16`），溢出 `0 B`。
- **Ampere（`sm_80` GA100 A100 / CMP 170HX 与 `sm_86` RTX 30 系列 / A40 / A6000）**：
  - 按实时检测的 SM 数量（`70` / `82` / `108` / `120–128` SM）动态规划持久/Split-K 波次。
  - 利用 `mma.m16n8k16` FP16/BF16、`mma.m16n8k32` INT8（无符号 FITQ 环使用 `u8×s8`）、`m16n8k64` INT4 TC 预填充，以及 `STAGES=2|3` `cp.async.cg.16B`（`sm_86` `<= 100 KB`，`sm_80` 最高 `164 KB` SMEM）。
- **Ada Lovelace（`sm_89` — RTX 4060–4090、L40S、RTX 6000 Ada）**：
  - 零显卡型号硬编码：动态探测 SM 数、L2 缓存（`24–96 MB`）、最大持久化 L2 配额、WDDM/TCC 驱动模式及实时 `FP8 f32/f16` MMA 周期比（`>= 1.35` -> `F16Block128` 2× 全速 GeForce 路径；`< 1.35` -> `F32Direct` 数据中心路径）。
  - 结合 `AdaPair-S8` Direct-IMMA（`VTQ` 解码/小批次）与 3 级 `cp.async` `FP8 E4M3/128` QMMA（`NVFP4` / `MXFP8` / 长序列 `VTQ` 预填充）及 `PRMT + cvt.rn.f16x2.e4m3x2` 硬件 E2M1 反量化。
- **Hopper（`sm_90a` — H100 SXM5/PCIe/NVL、H200 SXM/NVL、GH200）**：
  - 原生 `src/arch/hopper/` 内核包提供 `wgmma.mma_async`（FP8/INT8/FP16）、TMA 2D 异步批量传输（通过动态驱动入口加载，零 `libcuda.so` 链接依赖）、228 KiB 动态 SMEM FlashAttention-3 / MLA（`STL=0`）、原生 `W4A8-FP8`（`NVFP4`/`MXFP4` -> E4M3 WGMMA）、Programmatic Dependent Launch（`griddepcontrol`）、1D TMA Reduce-Add Split-K 与 50 MiB L2 驻留规划器（`VX_HOPPER_*`）。
  - 在满 TDP H100 80GB SXM5 上完成至 Cycle 5 验证（`CUPTI dropped=0`，`0 B` 溢出），覆盖 FITQ 2.0 Dense、NVFP4-SP、Qwen4-35B + 无损 DFlash2 与全显存 NemoChonk-Nano-95B MXFP4。
- **Blackwell（`sm_100a` B200 & `sm_103a` B300 Ultra 对比 `sm_120a` RTX 50 系列 / PRO 6000 & `sm_121a` DGX Spark ARM64 UMA）**：
  - **架构分化（数据中心 vs 消费级/工作站）**：
    - **数据中心 `sm_100a`（B200）与 `sm_103a`（B300 Ultra）**：采用第 5 代 `tcgen05`/TMEM 内核（`src/arch/blackwell/bw_datacenter_policy.h`、`bw_tcgen05_sm100.{cuh,h,cu}`）、单 SM `227 KiB` 可选 SMEM、双 warpgroup `LDTM`、UTCCP 缩放因子布局、Cluster Launch Control（`VX_BW_CLC`）、`2× MUFU.EX2` 以及 `sm_103a` `K=96` FP4 MMA（`VX_BW_ULTRA_K96`，CUDA 12.9+ / PTX ISA 8.8+；并完整兼容 CUDA 12.8 PTX ISA 8.7 `.scale_vec::4X`/`.2X` 宏保护）。
    - **消费级 / 工作站 `sm_120a`（RTX 50 / PRO 6000）与 `sm_121a`（DGX Spark ARM64 UMA）**：遵循 `99 KiB` SMEM 上限，采用 `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4` / `kind::mxf8f6f4`，配合 `<30 us` 动态 `acc_f32_halved` 探测、单位缩放 UE8M0（`0x7F7F7F7F`）`MXFP8` `2.00×` 吞吐恢复（`BXD_MXFP8_NATIVE`）、FP6 `0.50×` 边界门控以及硬件 1D TMA Reduce-Add Split-K（`VX_BW_TMA_REDUCE_ADD`）。
- **FITQ 2.0 量化（`v1.1.0` 正式上线）**：
  - 专用 **`FITQ 2.0`**（`Container v2`、15-code 网格量化、Block-128 A8 激活、Dense + MoE + CPU AVX2 混合卸载，配套量化器 [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)）现已在 `CUDAXceed` 与全部 12 个分支正式交付，并在 `sm_70..sm_120a` 上验证 `0 B` 溢出。
