# AmpereXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#対象範囲と対応ハードウェア"><img src="https://img.shields.io/badge/Target-NVIDIA%20Ampere%20sm__80%20%2B%20sm__86-76B900.svg" alt="対象: NVIDIA Ampere sm_80 + sm_86" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-12.9%20%7C%2013.x-blue.svg" alt="CUDA 12.9 | 13.x" /></a>
  <a href="#実機検証済みベンチマーク"><img src="https://img.shields.io/badge/Verified-A100%20%2B%20RTX%203090%20%2B%20RTX%203060-0D9488.svg" alt="実機検証済みハードウェア" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="ライセンス: MIT" /></a>
</p>

**AmpereXceed** は、**NVIDIA Ampere（`sm_80` + `sm_86`）** に特化したスタンドアロン C++20/CUDA 推論エンジンです。

**A100 40/80 GB**、**フルアンロック版 CMP 170HX 64/80 GB**、および **RTX 30 シリーズ / A40 / A6000** を対象としています。

- **対応モデル**: **`qwen4exp`** MoE（**Qwen3.8-Flash-Next 125.7B**、**Qwen4-35B-A3B**）、**`mistral5`**（**NemoChonk-Nano-95B-A7B-Preview**）、および **`gemma4`**（**Gemma 4 26B-A4B MoE**）。
- **カーネル＆投機的デコーディング**: ネイティブ **FITQ-128** & **FITQ 1.0（`.fitq`）** + 標準 GGUF カーネルに加え、**DFlash / DFlash2 / DMTP / Native MTP** 投機的デコーディングに対応。
- **オフロード＆サービング**: **AVX2 / ゼロコピー `mmap` CPU オフロード**、`--lang-guard`、および OpenAI / Anthropic / Ollama 互換 HTTP サーバーを搭載。

**クイックリンク:** [クイックスタート](#クイックスタート) · [新機能](#v073-の新機能) · [ベンチマーク](#実機検証済みベンチマーク) · [最適マルチ GPU 構成](#最適セットアップガイドマルチ-gpu-tpep--dflash2--dmtp) · [対応ハードウェア](#対象範囲と対応ハードウェア) · [ドキュメント](#ドキュメント一覧)

---

## クイックスタート

### 1. ビルド

#### Linux（`x86_64`、CUDA 12.9 / 13.x、GCC 13+ または Clang 17+）

```bash
# デフォルトのリリースビルド（GA100 sm_80 + コンシューマー／ワークステーション向け sm_86）
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j

# オプション: GA100 専用の高速クラウドビルド（A100 / CMP 170HX）
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# オプション: ホスト専用ユニットテスト（CTest 14/14、GPU 不要）
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### Windows（`x86_64`、Visual Studio 2022 Build Tools + Ninja + CUDA 12.9 / 13.x）

```powershell
# "x64 Native Tools Command Prompt for VS 2022" から実行（nvcc が PATH に通っていること）
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCX_CUDA_ARCH="80-real;86-real"
cmake --build build-cuda --parallel 8

# ホスト専用ユニットテストスイート
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

### 2. キュレーション済みモデルと `B=16` ドラフターの取得

```bash
# キュレーション済み Hugging Face プリセット一覧を表示（FITQ-128 モデル + B=16 DFlash2 & DMTP ドラフター）
./build-ampere/vx pull --list

# Qwen4-35B-A3B FITQ 4.2bpw + 蒸留版 B=16 DFlash2 を取得（T=0.7 最適化には qwen4-dmtp-b16 を選択）
./build-ampere/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-ampere/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16
```

### 3. カーネルとプロンプト整合性の検証

```bash
# 合成 GPU カーネルセルフチェック（sm_80 & sm_86 でエラー 0 件が期待値）
./build-ampere/vx gpu-kcheck --synthetic

# プロンプトのチェックサム検証（72/72 ファイル）
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 4. 確認・チャット・サービング・ベンチマーク

```bash
# GPU の検出および VRAM／オフロード計画の確認
./build-ampere/vx probe
./build-ampere/vx plan /path/to/model-00001.gguf --notice

# 対話チャット（厳密ロスレス・グリーディ）
./build-ampere/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama 互換 HTTP サーバー（Pure-PCIe / NVLink Auto-TP + ゼロコピー DFlash2）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-ampere/vx serve ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# ピュアプリフィルベンチマーク（f16 KV、TTFT 分離計測）
./build-ampere/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4
```

```powershell
# Windows サービング実行例（PowerShell）
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## `v0.7.3` の新機能

- **Mistral 5 Ampere `sm_86` カーネル＆オフロード全面刷新（Waves 1–5、PR #52）**:
  - **Flash-422B & Nano-95B 向け Ampere カーネル**: `K <= 8192` FWHT、`Q_l = 32` MQA 256 スレッドタイリング、ゼロスピル `concat2`/`rot`、Gram-16L GDP プリフィル、Double-FP16 TC MQA デコード、FITQ 1.0 `cp.async` パイプライン化、`plain8` 32× コアレス SMEM エピローグ、SIMD `t5` デコード、および `match_any` DSA Top-K を実装。
  - **オフロード＆メモリ効率**: バイトあたり使用頻度（Popularity-per-byte）ベースの VRAM+RAM パッキング、`AVX-512VL+VNNI` 256 ビット CPU ハイブリッドカーネル、Shortcut-MoE オーバーラップ（`VX_M5_OVERLAP_SC`）、32K シングルスウィープ・スーパーチャンクプリフィル（`VX_M5_SUPER_CHUNK`）、`PrefetchVirtualMemory` + トークン埋め込み LRU、Linux 大容量 RAM ピン留め安全機構（`VX_M5_PIN_PCT`）、および `K32V16` FP32-K プリフィル精度保持。
- **Mistral 5 Wave 6 ハイブリッドオフロード＆WDDM チューニング（PR #53）**:
  - **Intel VEX `AVX-VNNI`（`CpuIsa::AvxVnni`）+ 単一ソース SIMD `.inl` 重複排除**: `AVX-512VL+VNNI` および `AVX2` と並列で実行時ディスパッチされる `_mm256_dpbusd_avx_epi32` を追加し、単一の 7-code 16×16 タイルデコーダおよび VNNI マイクロカーネルソースを共有。
  - **追加 DMA なしのプロンプトシード VRAM LRU + `MissBurstBudget`**: バースト昇格スロットリングを備えた統合デコード／検証 LRU プランナーと、通常／スーパーチャンクプリフィル共通の VRAM シード機能。
  - **ゼロコピー・マップドピン留め GPU↔CPU ハンドオフ + コヒーレント Reduce + WDDM チューニング**: `st.global.wt.u32` によるマップドルーター／`z_a8` 公開、コヒーレント `ld.global.cv` 直接ホストリダクション（スピル `0 B`）、WDDM コマンドバッファフラッシュ（`flush_wddm_stream`）、および Windows WDDM オフロード時の自動イーガー MTP（RTX 3060 12GB 95B・VRAM 8.9% 構成にて `code_c1` ウォーム **13.54 → 24.14–32.83 tok/s** / コールド **4.41 → 10.49–16.71 tok/s**、`structured_c1` ウォーム **35.08 → 42.06–48.02 tok/s** / コールド **9.65 → 18.28–22.08 tok/s**、`vx-prefill` 4K **1,010.8 tok/s**）。

<details>
<summary><b>過去のリリースハイライト（<code>v0.7.2</code> · <code>v0.7.1</code> · <code>v0.7.0</code> · <code>v0.6.1</code> · <code>v0.6.0</code> · <code>v0.5.0</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code>）</b></summary>

### `v0.7.2` — ネイティブ Mistral 5 Pixtral Vision、Vision 省メモリ化 & REAP / プルーニング済み MoE 対応

- **ネイティブ Mistral 5 / NemoChonk Pixtral Vision（CPU + 1 層 CUDA ストリーミング）**:
  - 厳密な隣接ペア 2D 軸方向 RoPE、`Mistral3PatchMerger`、`vision_language_adapter` を備えたフル 30 層 Pixtral ViT（`VisionArch::Mistral5`）。
  - 埋め込み FITQ 1.0 およびスタンドアロン GGUF `mmproj` に対応し、Tekken `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` サービングおよび常駐 VRAM `0 B` を実現。
  - `encode` と `sleep()` の安全な並行実行に向けた不変参照カウント `VisionWeights` に加え、FITQ コンパニオン SHA-256 検証を実装。
  - 厳格な `--vision-max-tokens` グリッド上限と、Qwen 4・Gemma 4・Mistral 5 横断の統合 `/v1/models/swap` 事前 `mmproj` 互換性チェック。
- **Vision のメモリ／VRAM／ディスク削減＆ロスレス FITQ Vision ストリッパー**:
  - デフォルトの遅延 FITQ ロード（`VX_VISION_LAZY=1` → テキスト専用時に RAM/VRAM `0 B`）と、統合無効化オプション `--no-vision` / `VX_MMPROJ=off`。
  - コンパクトな `--vision-quant int8`（RAM `-52%`） / `q4`（RAM `-72%`） / `fp16`（`--mode exact|lossless`）。
  - `~1.56–1.70 GB` のロスレスなディスク容量削減を実現するトランザクション対応 [`scripts/fitq_strip_vision.py`](scripts/fitq_strip_vision.py)。
- **REAP およびロスレス・プルーニング済み Mistral 5 MoE 対応**:
  - REAP およびデッドニューロン幅プルーニング済み NemoChonk モデル向けに、`E in [1..512]`（独立した `mtp_E`）と層ごとに異なる 128 アライン `exp_ff`（`1792..7168`）を一般化。

### `v0.7.1` — プロダクション完成度向上（Gemma 4 SigLIP Vision & Q4 FWHT、Mistral 5 汎用量子化、Embeddings、`n=1..16`、実行時 LoRA ホットロード & HTTP 堅牢化）

- **Gemma 4 SigLIP Vision**: 27 層 Gemma 4 SigLIP Vision エンコーダ（CPU + CUDA）、双方向 SWA マルチ画像アテンション、および SSRF 対策済みのリモート `http(s)://` 画像取得。
- **Q4/K8V4 FWHT & エンジン機能拡充**: 256 点 FWHT（`Q4`/`K8V4`）、マルチスロット DFlash + スナップショット／リストア、`KvTier::Ram`、`embed()`、および `sleep()`/`wake()`。
- **Mistral 5 & Qwen 4 の機能拡充**: Mistral 5 の汎用 GGML 量子化サポートおよび統合 4 状態 `KvRamPolicy`。
- **OpenAI / HTTP エンドポイント**: `POST /v1/embeddings`、`GET /slots`、`GET /props`、Prometheus ヒストグラム、および HTTP Keep-Alive。
- **サービング機能**: `n=1..16` マルチチョイス生成、実行時 LoRA ホットロード／アンロード（`POST /v1/lora`）、およびフォールバックトークナイザ／テンプレート。

### `v0.7.0` — ネイティブ Ampere `Gemma 4 26B-A4B` MoE + `DFlash B=16`、ポータブル Linux リリース & 高速 `mmap`/RQ-Cache ロード

- **ネイティブ `gemma4` エンジン**: `general.architecture == "gemma4"` 向け `sm_80`/`sm_86` CUDA 実装（`25` SWA `hd=256, win=1024` + `5` Global `hd=512, K==V, 25% p-RoPE`）。
- **MoE & オフロード**: `128E/8A` MoE + 並列 GeGLU FFN、30 種類以上の GGML 量子化形式、7 種類の KV モード、3 層オフロード、および PCIe `TP+EP`。
- **ドラフター＆サービング**: ネイティブ `z-lab/gemma-4-26B-A4B-it-DFlash`（`B=16`）ドラフター、SentencePiece-BPE トークナイザ、`<|channel>thought` 推論、および `<|tool_call>` ツール呼び出し。
- **ポータブルパッケージング**: Ubuntu 22.04 Linux tarball（`glibc <= 2.35`、静的 `libstdc++`、`ldd`/`readelf` ゲート検証済み）、公式 [`Dockerfile`](Dockerfile)、および [`scripts/package_windows_release.ps1`](scripts/package_windows_release.ps1)。
- **コンシューマー向け OOB 設定＆高速ロード**: 8–12 GB コンシューマー GPU 向け OOB デフォルト（`slots=1`、`ctx=8K/16K`）、`VX_RQ_CACHE=1`、およびゼロコピー `VX_MMAP_OFFLOAD=auto`。

### `v0.6.1` — 実運用クロス監査による堅牢化（P0 修正 4 件 + P1 修正 23 件）

- **カーネル＆エンジン修正**: `qwen4exp` `hc_mix` `R>16` の引数取り違え修正、`mistral5` FITQ 1.0 LRU スラブ同期、および `mistral5` `mtp_draft_batch_impl` の境界チェック／クランプ。
- **サービングライフサイクル**: `vx serve` シャットダウン時の UAF 修正、`ApiLease` によるノンブロッキング `/v1/models/swap`、および `--swap-dir` パス封じ込め。
- **ガード＆ツールストリーミング**: FITQ/Mistral 5 向けロスレス `[THINK]`/`Json` ガード、遅延 `[TOOL_CALLS]` GBNF、および XML ツール呼び出しストリーミング＆`shared_prefix` 再利用。
- **プラットフォーム堅牢化**: `O(W)` ペナルティ計算、Windows WDDM VRAM 重複計上排除、UTF-8 CLI マニフェスト（全 5 バイナリ）、`--mmproj` VRAM 予算管理、および CUDA 13.3+ `fitq.h` 修正。

### `v0.6.0` — ネイティブ Ampere `Mistral 5`（`NemoChonk-Nano-95B`）+ FITQ 1.0 + PCIe `TP+EP`

- **アーキテクチャ（`sm_80`/`sm_86`）**: `general.architecture == "mistral5"`（`40` ブロック: `32 GDP + 8 Sparse MQA+DSA`、`4 Dense ReLU² + 28 Latent Shortcut MoE [512E/10A] + 8 Mixer-only`）。
- **重みフォーマット**: ネイティブ **FITQ 1.0（`.fitq`）**、GGUF **FITQ-128（`58..63`）**、および標準 GGUF（`Q8_0`/`BF16`/`F16`/`F32`）をロード時スウィズルなしで読み込み。
- **演算＆オフロード**: Layer-First スーパーチャンクプリフィル、`128×128` IMMA、ワープ・レジスタ FWHT-256/512/1024、および GPU+CPU AVX2 ハイブリッドオフロード。
- **PCIe プリフィル AllReduce**: ゼロ同期マップドホスト FP16 AllReduce（`2× RTX 3090` PCIe `4K` で **`4,247.5 tok/s`**、`3.46×`）。
- **PCIe デコード AllReduce**: コアレス `LL128-F16` ホストリング AllReduce（ロスレス MTP ピーク **`222.8 tok/s`**、10 プロンプト平均 **`162.5 tok/s`**）。
- **投機的デコーディング＆トークナイザ**: `Q4` ドラフト LM ショートリスト、CUDA Graphs、Suffix 2.0、および **Tekken v15** rank-BPE + `[THINK]` / `[TOOL_CALLS]` / `strict:true` サービング。

### `v0.5.0` — Suffix 2.0、非対称 KV + TurboQuant QJL、HiCache L2/L3 & ホットスワップ

- **Suffix Decoding 2.0**（`SharedSuffixPool` 256K リング）: `--no-drafter` でのコード編集が **`+43.5%`（`T=0.0`） / `+41.2%`（`T=0.7`）**、ドラフター VRAM `0 MB`。
- **非対称 KV & TurboQuant**: `--kv k16v8`（`-23%`）、`--kv k8v4`（`-57%`）、および `Q4` 上の 1 ビット QJL（3.4K Needle-in-a-Haystack で **F16 と 100% 一致**）。
- **Radix `HiCache` L2 RAM + L3 NVMe（`--prefix-cache-dir`）**: 3.4K コンテキストのコールド再起動時 TTFT を **`5.4×`** 高速化（ビット単位で完全一致）。
- **オーバーラップ＆VRAM ポリシー**: `VX_ASYNC_OVERLAP`、`S3-FIFO`/`LRFU` L1 VRAM、および HOBBIT 混合精度（`--opt-in hobbit`）。
- **LoRA & ライブホットスワップ**: 実行時 GGUF LoRA（`--lora`、`/v1/lora`）およびライブホットスワップ（`POST /v1/models/swap`、`vx ctl swap`）。

### `v0.4.2` / `v0.4.1` / `v0.4.0` — Grammar Jump、Anthropic API、品質改善 & OOB プリフィル

- **`v0.4.2`**: ロスレス Grammar/Tool Jump-Forward（Guided JSON で `+22–24%`）、ネイティブ Anthropic Messages API（`POST /v1/messages`、`/count_tokens`）、`Top-N-Sigma`、および厳密周辺確率 `XTC`。
- **`v0.4.1`**: オプトイン方式の韓国語会話向けソフト英語ペナルティ（`--ko-en-penalty on`、デフォルト `off`、`AI`/`GPU`/`VRAM`/`cm` を保持し、英語／コード／JSON／ツールでは自動解除。[品質ガイド](docs/QUALITY_GUIDE.md)参照）。
- **`v0.4.0`**:
  - 安全な OOB サンプリング（他言語混入 `292 → 0`）および厳密ロスレス `--mode default`。
  - 統合 `sm_80+` `pf_hi` OOB プリフィル（RTX 3090 で `2.64×` の `7,715 tok/s`、RTX 3060 で `+87%` の `2,843 tok/s`）に加え、Grouped-MoE FITQ & S3 Route Fusion（`T=0.7` Prose で `+39–49%`）。
  - OOB 軽量 `DMTP`（`-426 MB`）、動的 `slot_lend`、および `5.5×` 高速化した 9-TU CUDA ビルド。

</details>

---

## 実機検証済みベンチマーク

すべてのデコード計測値は、標準化された **`sparkDash`（EN）+ `sparkDash-KO`** スイート（[`benchmarks/prompts/qwen4_35b/`](benchmarks/prompts/README.md)）に準拠しています。

- **デコード**: ウォームアップを除く **Best-of-3（`--reps 4`）** で報告し、`invariance_mismatches = 0` を確認済みです。
- **ピュアプリフィル**: `vx-prefill`（`f16 KV`）により TTFT を分離して計測しています。

### 1. NVIDIA A100-SXM4-80GB（`1×` & `2× NVLink 3.0`、`sm_80`、All-HBM）

#### Qwen4-35B-A3B（`VX-Qwen4-35B-A3B-KO-FITQ`、`4.2bpw` / `5.1bpw`、`B=16` DFlash2 & DMTP）

| ワークロード（`sparkDash EN / KO`） | `2× NVLink`（`4.2` / `5.1bpw`） | `1× A100 80GB`（`4.2` / `5.1bpw`） | 備考 |
| :--- | ---: | ---: | :--- |
| **EN Struct（`T=0.0`、`--no-relax`）** | **799.8** / 765.4 tok/s | **697.1** / 653.6 tok/s | 厳密ロスレス（`E[τ]=9.85`） |
| **KO Struct（`T=0.0`）** | 770.7 / **796.0 tok/s** | 667.1 / 650.3 tok/s | `5.1bpw` 厳密モード `795.1 tok/s` |
| **EN / KO Code（`T=0.0`）** | **736.9–788.2** / **764.9–755.0 tok/s** | **710.2–641.2** / 641.1–609.7 tok/s | `E[τ]=9.1–10.7` |
| **EN Code（`T=0.7` ロスレス）** | **673.9–698.3 tok/s** | **590.9–558.5 tok/s** | 蒸留版 `DMTP B=16`（`+16–27%`） |
| **EN / KO Prose（`T=0.0`）** | **375.3–364.2** / **333.7–337.2 tok/s** | 312.2–309.6 / 282.4–265.7 tok/s | `E[τ]=2.7–3.5` |
| **EN / KO Prose（`T=0.7` ロスレス）** | **370.8–304.3** / **260.8–254.5 tok/s** | 305.6–286.4 / 210.5–223.6 tok/s | `DMTP` が DFlash2 比 `+35%`（`E[τ]=4.02`） |
| **EN / KO JSON Free（`T=0.0`）** | **520.0–434.0** / **576.0–553.7 tok/s** | 451.9–377.7 / 478.0–429.5 tok/s | 制約なし JSON |
| **EN / KO JSON Guided（`T=0.0`）** | **379.2–328.9** / **356.1–347.0 tok/s** | 347.7–294.8 / 335.3–320.1 tok/s | 厳密 JSON Schema GBNF |
| **マルチリクエスト `C8` Struct（8 ユーザー）** | **1,314 / 1,275 tok/s** *(定常 1,194/1,156)* | **946.9 / 913.2 tok/s** | バッチ `DFlash2`、`149 tok/s/user` |
| **ピュアプリフィル `4K`（`pf_hi`）** | **18,237 / 17,667 tok/s** *(0.23 s)* | **13,247 / 12,776 tok/s** *(0.31 s)* | `vx-prefill`、`f16 KV`、`0 fail` |
| **ピュアプリフィル `16K`（`pf_hi,pf_far` / 標準）** | **18,952** *(16,470)* / **18,512** *(15,833)* | **14,028** *(11,894)* / **13,897** *(11,534)* | `0.86 s`（`2×`） / `1.17 s`（`1×`） |
| **ピュアプリフィル `32K`（`pf_hi,pf_far` / 標準）** | **18,809** *(15,893)* / **18,429** *(14,981)* | **14,176** *(11,424)* / **13,999** *(11,155)* | `1.74 s`（`2×`） / `2.31 s`（`1×`） |

#### Qwen3.8-Flash-Next 125.7B（`VX-P6-Uncensored-FITQ`、`4.2bpw` KL `0.0074` & `5.1bpw` KL `0.0029`、`100%` ロスレス）

| ワークロード（`sparkDash EN / KO`） | `2× NVLink`（`4.2` / `5.1bpw`） | `1× A100 80GB`（`4.2` / `5.1bpw`） | 備考 |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct（`T=0.0`）** | 522.1–530.1 / **552.5–547.0 tok/s** | 429.1–352.7 / **453.7–378.2 tok/s** | `E[τ]=12.8–13.5`（`R=12`、`B=16`） |
| **EN / KO Code（`T=0.0`）** | 504.2–**522.1** / 474.9–**521.5 tok/s** | 417.7–362.8 / 383.6–373.3 tok/s | `T=0.7` EN Code `475.6 / 458.8 tok/s` |
| **EN / KO Prose（`T=0.0`）** | **297.5**–266.5 / **232.0**–223.5 tok/s | 233.4–207.7 / 186.0–140.5 tok/s | `T=0.7` `213.9 / 220.8`（`DMTP` KO +18.5%） |
| **EN Free / KO Guided JSON** | **449.4–437.2** / **368.4–330.0 tok/s** | 357.0–295.8 / 272.9–245.3 tok/s | `DMTP` Free JSON `+33%` |
| **マルチリクエスト `C8` Struct（8 ユーザー）** | **819.6 / 782.8 tok/s** *(定常 740.5/705.4)* | **531.0 tok/s** *(4.2bpw)* | バッチ `DFlash2`、`92.6 tok/s/user` |
| **ピュアプリフィル `4K`（`pf_hi`）** | **10,421 / 10,015 tok/s** *(0.39 s)* | **7,106** / 3,280* tok/s | *`1×` 80GB 上の 5.1bpw は RAM オフロードを使用 |
| **ピュアプリフィル `16K` / `32K`（`pf_hi,pf_far`）** | **11,888 / 11,811 tok/s** *(4.2bpw)* | **8,261 / 8,361 tok/s** *(4.2bpw)* | `5.1bpw` `2×`: `11,510 / 11,432 tok/s` |

### 2. コンシューマー向けフラッグシップ — `1×` & `2× NVIDIA RTX 3090 24GB`（`sm_86`、PCIe 4.0 x16、Linux）

#### Qwen4-35B-A3B（`v0.4.0`、`1× RTX 3090`、OOB 厳密ロスレスデフォルト、他言語混入 `0` 件）

`4.2bpw` は **100.0% All-VRAM**（ミス `0`）で動作し、`5.1bpw` は VRAM 上に **93.6–93.8%（`slots=8`、OOB 軽量 DMTP `q4=2`） / 99.6%（プリフィル）** を保持します。

| ワークロード（`sparkDash EN / KO`、OOB ロスレス） | `4.2bpw`（`100%` VRAM） | `5.1bpw`（`93.6–99.6%` VRAM） | 備考 |
| :--- | ---: | ---: | :--- |
| **EN Struct（`T=0.0`、OOB ロスレス）** | **636.6 tok/s** *(TTFT 52 ms)* | **544.0 tok/s** *(TTFT 62 ms)* | `relax=0` デフォルト（`DMTP` 5.1bpw `483.0`） |
| **KO Struct（`T=0.0`、OOB ロスレス）** | **639.3 tok/s** *(TTFT 67 ms)* | **541.6 tok/s** *(TTFT 81 ms)* | 厳密ロスレス（`invariance = 0`） |
| **EN / KO Code（`T=0.0`、OOB ロスレス）** | 493.6 / **605.0 tok/s** | 487.3 / **514.1 tok/s** | KO Code **`+6.0% / +4.2%`**（`v0.3.2` 比） |
| **EN / KO Prose（`T=0.0`、OOB ロスレス）** | 222.9 / **230.8 tok/s** | 243.7 / 214.2 tok/s | KO Prose `4.2bpw` **`+5.6%`** |
| **EN Free JSON（`T=0.0`）** | **393.2 tok/s** *(TTFT 80 ms)* | **333.4 tok/s** *(TTFT 96 ms)* | **`+12.5% / +10.9%`**（`v0.3.2` 比） |
| **EN / KO Guided JSON（`T=0.0`）** | **370.2 / 356.5 tok/s** | **308.1 / 326.8 tok/s** | ビット完全一致 GBNF（EN **`+9.6% / +11.8%`**） |
| **EN / KO Code（`T=0.7` ロスレス `DMTP`）** | **462.3 / 526.3 tok/s** | **347.8 / 437.1 tok/s** | **`+9.1% / +11.9%`**（`4.2`）、KO **`+24.1%`**（`5.1`） |
| **EN / KO Prose（`T=0.7` ロスレス）** | **263.1 / 202.4** *(D2)* · **239.0 / 221.1** *(DMTP)* | **227.5 / 190.6 tok/s** *(DMTP)* | **`+39.5% ~ +48.8%`**（`v0.3.2` 比） |
| **マルチリクエスト `C2 / C4 / C8` Struct** | **907.2 / 895.5 / 832.6 tok/s** | **716.4 / 741.6** *(C2/C4)* | `4.2bpw` `C2` 定常 **`863.0`**（`+6.8%`） |
| **ピュアプリフィル `4K` OOB（`Q8→FP16` / `MODE=2`）** | **7,715** *(9,163)* tok/s *(0.53 s)* | **6,904** *(8,005)* tok/s *(0.59 s)* | **`2.64× / 2.54×`** OOB（`v0.3.2` 比） |
| **ピュアプリフィル `16K` / `32K` OOB** | **6,992 / 6,819 tok/s** *(8,160 / 7,909)* | **6,377 / 6,248 tok/s** *(7,302)* | `vx-prefill`、`f16 KV`、`0 fail` |

#### Mistral 5 — `NemoChonk-Nano-95B-A7B-Preview`（`FITQ-4.0bpw` `.fitq`、`43.5 GB`、厳密ロスレス、`v0.6.0`）

| ワークロード（`sparkDash EN / KO`、Best-of-3） | `2× RTX 3090` PCIe `TP+EP` *(91% VRAM)* | `1× RTX 3090` *(40% VRAM + AVX2)* | 備考 |
| :--- | ---: | ---: | :--- |
| **ピュアプリフィル `4K` / `16K` / `32K`** | **4,247.5 / 4,111.9 / 3,649.3 tok/s** | **3,143.0 / 3,092.9 / 2,979.7 tok/s** | `vx-prefill --chunk 2048`（`2×` で `3.46×`） |
| **MTP ロスレス `T=0.0`（10 プロンプト平均）** | **162.5 tok/s** *(EN 180.7 / KO 144.2)* | **111.3 tok/s** *(EN 127.9)* | `host-ll128-f16` デフォルト（`2×` で `+28.5%`） |
| **EN / KO Struct（`T=0.0`、`--no-relax`）** | **222.8 / 211.0 tok/s** | **176.4 / 133.0 tok/s** | `E[τ] = 5.08`（EN） / `4.38`（KO） |
| **EN / KO Code（`T=0.0`、`--no-relax`）** | **188.0 / 184.7 tok/s** | **135.9 / 124.1 tok/s** | `E[τ] = 3.85`（EN） / `3.74`（KO） |
| **EN Free / EN·KO Guided JSON（`T=0.0`）** | **206.9** / **159.7 · 117.7 tok/s** | **137.3** / **116.2 · 73.2 tok/s** | 厳密 JSON Schema GBNF ロスレス |
| **MTP ロスレス `T=0.7`（10 プロンプト平均）** | **140.7 tok/s** *(EN 151.1 / KO 130.3)* | **101.3 tok/s** *(EN 107.6 / KO 95.0)* | ピーク EN Struct `199.9`（`2×`） / `153.5`（`1×`） |
| **AR のみ（`T=0.0`、投機なし）** | **94.7 tok/s** *(EN 95.6 / KO 93.9)* | **69.2 tok/s** *(EN 69.9 / KO 68.5)* | 実モデル `gpu-kcheck` `8/8` `bit_diffs=0` |

### 3. コンシューマー向けオフロード — `RTX 3060 12GB`（`sm_86`、Windows WDDM、PCIe 3.0 x16 + 64 GB RAM）

チューニングフラグ不要（`v0.4.0` OOB 厳密ロスレス、`f16 KV`、他言語混入 `0` 件）:

- 自動 WDDM ページング防止ガードおよび Rung 2 `DFlash2 Q4=2`。
- **8 並列 AVX2 回転アクティベーション CPU エキスパートレーン**（`FITQ_T4` で `210.9 us/row`、スカラー比 `11.9×`）。

#### Qwen4-35B-A3B `FITQ-4.2bpw`（`12 GB` VRAM 上の `32.03 GB` モデル）

| ワークロード（`sparkDash EN / KO`、OOB ロスレス） | `DFlash2` OOB（`T=0.0`） | OOB 軽量 `DMTP` | `v0.3.2` ロスレス比の向上 |
| :--- | ---: | ---: | :--- |
| **EN / KO Struct（`1→200`）** | **255.0 / 256.3 tok/s** *(TTFT 155 ms)* | **231.6 tok/s** *(EN Struct)* | **`+3.8% / +6.3%`**（`DMTP` `-426 MB`） |
| **EN / KO Code（`binary_search`）** | **157.8 / 218.7 tok/s** | — | **`+20.1% / +32.7%`** |
| **EN / KO Prose（`hash map`）** | **99.8 / 83.5 tok/s** | — | **`+19.0% / +8.7%`** |
| **EN Free / EN·KO Guided JSON** | **159.4** / **151.6 · 167.0 tok/s** | — | Free **`+26.1%`** / Guided **`+15.6% · +44.3%`** |
| **EN / KO Prose（`T=0.7` ロスレス）** | **90.0 tok/s** *(EN)* | **90.8 / 78.8 tok/s** | EN **`+34.0% / +35.0%`**、KO **`+14.1%`** |
| **ピュアプリフィル `4K` / `16K` OOB** | **`4K` `2,843.1 tok/s`** *(1.44 s)* | **`16K` `2,658.4 tok/s`** *(6.16 s)* | **`+87.0% / +80.9%`**（`H2D 13.0 GB/s`） |

- **シングルユーザー韓国語チャットにおける実測の目安（`RTX 3060 12GB`、`FITQ-4.2bpw`）**:
  - ピーク値の `255+ tok/s`（`Struct`）および `158–219 tok/s`（`Code`）は、高い投機受理率（`E[τ]=7.5–9.8`）を反映した数値です。
  - 自由記述の **シングルユーザー韓国語 Prose（`T=0.7`）** は **ロスレスで `70–84 tok/s`**（`E[τ]≈2.0–2.3`）で動作します — それでも同じ 12 GB カード上の標準 llama.cpp オフロードより `2–3×` 高速です。
  - Open WebUI などのチャット UI では `--lang-guard auto` を併用すると、意図しない CJK 文字の混入を防止できます。
  - 長い `<think>` / `<|channel>thought` 思考チェーンを制限したい場合は、`--max-think-tokens <N>`（またはリクエストごとの `reasoning_budget_tokens`）を指定してください。
- **`C8` マルチユーザー（`FITQ-2.2bpw`、8 ユーザー）**: 単一の 12 GB RTX 3060 で **定常 `1,032.3 tok/s`**（`129.0 tok/s/user`、overlap-dec で `1,126.7 tok/s`）を達成します！
- **その他の検証済みティア（`@embedded MTP`、`EXIT=0`）**:
  - `FITQ-2.2bpw`（`73.5%` VRAM）: EN/KO Struct **`188.1 / 187.1`**、Code **`159.1 / 167.3`**、Prose **`100.8 / 106.1 tok/s`**（`TTFT 170 ms`、`152.3 us/row`）。
  - `FITQ-5.1bpw`: EN/KO Struct **`138.4 / 137.1`**、Code **`98.0 / 102.3`**、Prose **`85.5 / 74.4 tok/s`**（`235.9 us/row`）。

---

## 最適セットアップガイド（マルチ GPU `TP+EP` + `DFlash2` / `DMTP`）

適切な **量子化ティア × 並列モード × ドラフター** を選択することで、実運用のデコード速度は **`2×–3×`** 変わります。特に **NVLink なしの 2 GPU 以上 PCIe 構成** で大きな差が生まれます。

### 1. マルチ GPU 構成の鉄則

- **`PP` よりも All-VRAM `TP+EP` + `DFlash2`/`DMTP` を優先する**:
  - `DFlash2`/`DMTP` は 5 つのターゲットタップ層（Qwen4-35B では `L20/24/28/32/36`、Flash-Next では `L5/15/25/35/45`）すべてを単一ランク上に必要とするため、`PP` では 1 層の Native MTP へフォールバックします。
  - **`TP+EP`**（NVLink なしの **Pure-PCIe Auto-TP** を含む）は全層を各 GPU に保持するため、**`B=16` `DFlash2`/`DMTP`** を有効化できます（`PP` + MTP 比で **`+47–80%`**、コード／構造化出力では最大 **`2×+`**）。
- **自動 Pure-PCIe `TP+EP`（`--stages auto`）**:
  - `VX_DFLASH2_MODEL=<dir>` とともに `--stages auto` を指定します。
  - プランナーは `K ∈ {2, 4}`、`min_link >= 6.0 GB/s`、`min_spd >= 0.70 × max_spd`、かつルーティング先エキスパートが各ランクに `100%` 収まる場合、`TP+EP` に `0.70×` のレイテンシ優遇係数を適用します。
  - シングル GPU へのフォールバックを禁止し `TP+EP` を厳格に強制する場合は、`--stages 0,1 --parallel tp_ep` を指定してください。
- **`2× 12 GB` / `2× 16 GB` 構成でのサイズ調整のコツ**:
  - FITQ ティアを 1 段階下げて全ランクを `TP-2` + `DFlash2` の `100%` VRAM に収める方が、より大きな量子化モデルを `PP`／オフロードで動かすよりも高速です。
  - スタンドアロン `DFlash2` は未使用の `@embedded` MTP のロードをスキップします（**`~0.8 GB`** 節約）。VRAM が逼迫する場合は `VX_DFLASH2_Q4=2` を追加してください。

### 2. おすすめの構成パターン

| ハードウェア構成 | 推奨モデル（`vx pull`） | 並列モード | 推奨ドラフター | ポイント |
| :--- | :--- | :--- | :--- | :--- |
| **1× 8 GB**（`RTX 3060 Ti / 3070`） | `qwen4-2.2bpw` *(または Gemma 4 `Q4_K_M`)* | Single `VR` オフロード | `@embedded` *(または `gemma4-26b-dflash`)* | OOB `1×8192` + `KvTier::Ram` 退避（`>=1024`）、`VX_MMAP_OFFLOAD=1` で RAM 消費を 1× に抑制 |
| **1× 10–12 GB**（`RTX 3060 / 3080`） | `qwen4-4.2bpw` *(または Gemma 4 `Q4_K_M`)* | Single `VR` オフロード | `qwen4-dflash2-b16` *(Code)* / `@embedded` *(Prose)* | OOB `1×16384`、自動 `HOST_EMB`、`VX_RQ_CACHE=1` 高速再起動、AVX2 CPU レーン OOB |
| **1× 24 GB**（`RTX 3090/A5000`） | `qwen4-4.2bpw` / `3.4bpw` / Gemma 4 `Q4_K_M` | Single All-VRAM | `qwen4-dflash2-b16` / `dmtp-b16` / `gemma4-26b-dflash` | 同一 GPU ゼロコピー。長文コンテキスト／`mmproj` 併用時は `3.4bpw` を推奨 |
| **2× 12 GB PCIe**（`2× RTX 3060 / 3080 Ti`） | **`qwen4-3.4bpw`** / **Gemma 4 `Q4_K_M`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`gemma4-26b-dflash`** | Windows WDDM で VRAM が逼迫する場合は `VX_DFLASH2_Q4=2` を追加 |
| **2× 16–24 GB PCIe**（`3090/A4000/A5000`） | **`qwen4-5.1bpw`** / **Mistral 5 `FITQ-4.0`** | **Pure-PCIe `TP-2`** | **`qwen4-dflash2-b16`** / **`dmtp-b16`** / `MTP` | 高精度 All-VRAM `TP-2` + `B=16` ドラフター |
| **4× 16–24 GB / 2× 40–48 GB** | `flash-3.4bpw` / `4.2bpw` *(125.7B)* | **Auto-TP（`TP-4`/`2`）** | `flash-dflash2` / `flash-dmtp-b16` | `N+1` 構成では `VX_DFLASH2_DEVICE=<aux>` を指定して専用の非同期ドラフトを実行可能 |
| **1× 64–80 GB**（`CMP 170HX / A100-80G`） | `flash-3.4bpw` *(64G)* / `4.2bpw` *(80G)* | Single All-HBM | `flash-dflash2` / `flash-dmtp-b16` | `1× A100` 上で `qwen4-4.2bpw`（`697.1 tok/s`）の運用も好適 |
| **2× 80 GB NVLink**（`2× A100-SXM4`） | `qwen4` / `flash`（`4.2` または `5.1bpw`） | **NVLink `TP-2`** | `dflash2` *(T=0/C8)* / `dmtp-b16` *(T=0.7)* | 最大 `799.8`（Qwen4） / `552.5 tok/s`（Flash-Next）、`C8` で `1,314 tok/s` |

> `vx serve` の起動ログに `(TP-EP-2)` / `(TP-EP-4)`（`falling back to single card` が出ないこと）および `dflash2: LIVE engine loaded` が表示されることを確認してください。

```bash
# 1× RTX 3070 8 GB（OOB 1×8192 + 高速 1× RAM mmap + Open WebUI 向け lang-guard）
VX_MMAP_OFFLOAD=1 \
  ./build-ampere/vx serve ./models/qwen4-2.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw-00001-of-00002.gguf \
  --lang-guard auto --max-think-tokens 2048 --host 127.0.0.1 --port 8080

# 2× RTX 3060 12 GB PCIe — All-VRAM TP-2 + DFlash2 B=16（Gemma 4 26B-A4B + gemma4-26b-dflash への差し替えも可）
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 VX_DFLASH2_Q4=2 \
  ./build-ampere/vx serve ./models/qwen4-3.4bpw/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw-00001-of-00002.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

### 3. どのドラフターを選ぶべきか？

- **`DFlash2 B=16`**（`qwen4-dflash2-b16` / `flash-dflash2`） — **デフォルト推奨**:
  - `T=0.0`、コーディング、構造化出力、Grammar JSON、およびバッチ `C8` で最速。
  - 未使用の `@embedded` MTP のロードをスキップ（`~0.8 GB` 節約）。
- **`DMTP B=16`**（`qwen4-dmtp-b16` / `flash-dmtp-b16`） — **`T=0.7` サンプリングに最適**:
  - クリエイティブな散文（Prose）や自由 JSON で優位（`T=0.7` において DFlash2 比 `+16–35%`）。
  - `T1` の条件付けのため `@embedded` または `mtp.vxd` が必要。
- **Native MTP のみ** *(`VX_DFLASH2_MODEL` 未設定、自動検出または `--drafter @embedded` / `mtp.vxd`)*:
  - 追加 VRAM 消費が最小。`PP` 構成や VRAM に余裕のない 8–12 GB 環境の Prose ワークロードにおける堅実なフォールバック。

---

## 対象範囲と対応ハードウェア

- **GA100（`sm_80`）**:
  - **NVIDIA A100 40/80 GB**（PCIe 4.0 & SXM4 NVLink 3.0 `600 GB/s`、108 SMs、164 KB SMEM/SM）。
  - **フルアンロック版 CMP 170HX 64/80 GB**（70 SM SW アンロックまたは 108–128 SM VFI フルアンロック、`~1,493–1,900 GB/s` HBM2e）。
- **コンシューマー／ワークステーション向け Ampere（`sm_86`）**:
  - **RTX 3050–3090 Ti / RTX A2000–A6000 / A40**（`100 KB` SMEM/SM、フルレート `m16n8k32` INT8 TC）。
  - デフォルトで `sm_80` と同時にコンパイル（`CX_CUDA_ARCH="80-real;86-real"`）。
- **対応プラットフォーム**:
  - **Linux `x86_64`**（`AVX2`/`AVX-VNNI`/`AVX-512`、CUDA 12.9 / 13.x、GCC 13+ または Clang 17+）。
  - **Windows `x86_64`**（MSVC 2022 + Ninja + CUDA 12.9 / 13.x、WDDM 安全 VRAM ガード搭載）。
- **対応モデル**:
  - **`qwen4exp`**: `Qwen3.8-Flash-Next 48L/512E` および `Qwen4-35B-A3B 40L/256E`（38 フォーマット）。
  - **`mistral5`**: `NemoChonk-Nano-95B-A7B-Preview`（ネイティブ `.fitq` + GGUF FITQ-128 + `Q8_0`/`BF16`/`F16`/`F32` + `mistral5_mtp`）。
  - **`gemma4`**: `Gemma 4 26B-A4B-it` MoE（30 種類以上の標準 GGUF フォーマット + `z-lab/gemma-4-26B-A4B-it-DFlash` `B=16`）。

---

## ドキュメント一覧

| ドキュメント | 内容 |
| :--- | :--- |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | 他言語トークン混入の防止、`--lang-guard`、`--ko-en-penalty`、および推奨サンプリングレシピ |
| **[profiles/ampere/README.md](profiles/ampere/README.md)** | カード別 VRAM 予算、Pure-PCIe Auto-TP ルール（`--parallel tp_ep`、`VX_DFLASH2_Q4`）、およびカード別ベンチマーク |
| **[docs/MODELS.md](docs/MODELS.md)** | Qwen3.8-Flash-Next、Qwen4-35B、Mistral 5、および DFlash2/DMTP の全カタログ |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`、strict vs relax、および `--opt-in` 制御 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 全 CLI フラグおよび公開 `VX_*` 環境変数リファレンス |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | エンジン内部アーキテクチャおよび Ampere パックガイド |

---

## ライセンス

MIT — 詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
