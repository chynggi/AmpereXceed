# CUDAXceed v1.0.1 リリースノート — オールインワン 7 アーキテクチャ Linux CUDA 配布版、コミュニティ GGUF カーネル & エージェントサービング強化

<p align="center">
  <a href="RELEASE_NOTES_v1.0.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.0.1** は、`CUDAXceed` および全 **10 特化派生リポジトリ**（`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed`、および軽量 `*-Dense` フォーク 5 種）全体で足並みをそろえた初のエコシステムパッチリリースです。`v1.0.0` を基盤として、マルチコール `vx` + fatbin 圧縮による単一オールインワン 7 アーキテクチャ Linux CUDA 12.9 tarball（`499.99 MiB << 2 GiB`）、コミュニティ GGUF 量子化向けベクトル化高速 GEMV カーネル（全 6 アーキテクチャで `0 B` スピル）、本番コーディングエージェントおよび HTTP サーバー堅牢化、Windows UTF-8 / WDDM TDR / ホスト RAM 安全機構、そして 4 名のコントリビュータによるマージ済みコミュニティ PR 7 件を収録しています。

---

## 1. リリースハイライト

### 1.1 単一オールインワン 7 アーキテクチャ Linux CUDA tarball（`499.99 MiB << 2 GiB`）& リリース DX

- **マルチコール `vx` バイナリ + 相対シンボリックリンク（Unix 既定 `VX_MULTICALL=ON`、`src/cli/multicall.h`、`vx_main.cpp`、`vx_{serve,spec,tier,pf}_main.cpp`、`CMakeLists.txt`）**：`vx-serve`、`vx-spec`、`vx-tier`、`vx-prefill` を `argv[0]` のベース名でディスパッチする単一 `bin/vx`（7 SM 収録 `545.55 MiB`）へ統合し、4 つの姉妹コマンドを 2 バイトの相対シンボリックリンク `-> vx` として配置することで 5× CUDA fatbin 重複を排除しました。Windows は独立 `.exe` ターゲット（`VX_MULTICALL=OFF`）を維持しつつ MSVC `/W4 /WX` 下でマルチコールディスパッチ（`VX_MULTICALL_EMBED=1`）をコンパイル検証し、軽量 `CX_MODEL_SCOPE=dense` フォークへの影響はありません。
- **CUDA Fatbin 圧縮（`VX_CUDA_FATBIN_COMPRESS=ON`）**：`CMakeLists.txt` および Dense フォーク用 CMake テンプレート（`scripts/export_fork.py`）で CUDA `>= 12.9` 向けに `--compress-mode=size`（旧 CUDA 向けに `-Xfatbin=-compress-all`）を有効化し、単一 7 アーキテクチャ Linux tarball を **`499.99 MiB`**（`524,275,482` B）、Windows `sm_86` `vx.exe` を **`101.03 MiB`** へ軽量化しました。
- **オールインワン 7 アーキテクチャ Linux パッケージング & 4 シャード並列 CI（`.github/workflows/release.yml`、`scripts/ci_cuda_shard.py`、`scripts/install.sh`）**：
  - Linux 4 パック分割を単一のオールインワン 7 アーキテクチャ tarball **`cudaxceed-<tag>-linux-x86_64-cuda12.9.tar.gz`**（`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_120a`、`glibc <= 2.35`、静的 `libstdc++`）へ一本化し、世代混在の異種マルチ GPU 構成（例：`V100 + RTX 3090`、`RTX 3090 + RTX 5090`、`RTX 4090 + RTX 5090`）をそのまま動作可能にしました。
  - 決定論的 4 シャード `.cu.o` 並列コンパイル（`scripts/ci_cuda_shard.py`、実機検証で CUDA 再ビルド `0` 回）を単一のリンク／CTest／パッケージングジョブへ集約し、4-vCPU GitHub Actions ランナーで 360 分上限内に余裕をもって完了します。
  - Windows CI は 4 パック + ホスト `.zip` マトリクス（`--compress-mode=size` 適用、各 `<2 GiB`）および更新済み `scripts/package_windows_release.ps1` を維持します。
  - `scripts/install.sh` を `readlink` + `ln -snf` による相対シンボリックリンク保持へ更新し、全 11 リポジトリのすべての `grep` 呼び出しに `--` ガードを追加しました。
- **一元バージョン・`vx pull`・バンドル自動検出・CLI 統一**：
  - `src/core/version.h`（`VX_VERSION_STR = "1.0.1"`、`print_version_banner`）を導入し、`CMakeLists.txt`、`scripts/export_fork.py`、全 10 件の `fork/profiles/*.cmake` を `1.0.1` へ更新しました。
  - `scripts/vx_pull.py`、`scripts/install.ps1`、`Dockerfile`、`src/dense/cli/bundle_hub.cpp` で桁幅一致の 4/5/6 桁分割 GGUF 正規表現と fail-closed `1..N` 完全性検証を統一。バンドル自動検出（`src/serve/bundle_discovery.cpp`）、`--config` マージ前の CLI エイリアス正規化（`src/serve/cli.cpp`）、Dense 委譲前の `--kv` / `--kv-mode`（`int4`、`i4`、`kv_fp16`、`kv_int8`、`kv_q4`、`f32`、`k32`）正規化（`src/cli/vx_main.cpp`、`src/dense/cli/axd_main.cpp`）、および全 4 Dense CLI コマンド（`run`、`serve`、`chat`、`bench-serve`）で GGUF オープン前に `is_dflash_safetensors_dir()` を判定する共通 `prepare_cli_drafter()` / `init_dflash_drafter_or_fallback()` を実装しました。
  - 4 言語 147 チェックポイント `karwin7664/*` Hugging Face カタログ & `scripts/sync_hf_catalog.py`（`a6e40e4`）、および単一オフロード V100 での `Mistral 5` 長文プリフィル・デコード高速化（`34196a9`）を収録しました。

### 1.2 サーバー・コーディングエージェント・WebUI の堅牢化

- **マルチプロトコル・エージェント API & ノンブロッキング SSE キュー**：MoE（`src/serve/`）および Dense（`src/dense/server/`）双方で OpenAI `/v1/chat/completions`・`/v1/responses`、Anthropic `/v1/messages`、Ollama `/api/chat`・`/api/generate` を強化し、構造化された `context_length_exceeded` エラーコードを返却します。Dense の全 5 SSE 経路をリクエスト別 `BoundedStreamQueue`（`src/dense/server/openai_server.{h,cpp}`、HTTP ワーカーが復元済み `kSendTimeoutMs = 30000` で `::send()` を実行）へ分離して停滞クライアントによる GPU スケジューラスレッド阻害を解消し、`src/serve/{sched.{h,cpp},openai.cpp}` でスケジューラスレッドからミューテックス保護 `SchedStats` へ `kv_total_pages`/`kv_free_pages` を公開してロック安全な `Api::health()` を実現しました。
- **厳格な Qwen4 Jinja `reasoning_effort` & Gemma 4 `continue_final` 修正**：厳格な Qwen4 Jinja テンプレート向けに `"none" -> "off"`・`"medium" -> "high"` 正規化と `enable_thinking` 競合解消を自動化し（`src/serve/openai.cpp`）、Gemma 4 の `continue_final == true`（`src/dense/server/openai_server.{h,cpp}`）で `Gemma4OutputStreamParser` が `reasoning_content` へ誤分類せず本文状態で開始するよう修正しました。
- **Fail-Closed 認証・正常シャットダウン・UTF-8 切り詰め・バッチスケジューラ**：非ループバックバインド（`--host 0.0.0.0`）は既定で `--api-key <key>` または `VX_API_KEY` を必須化（隔離ローカルコンテナ向け `--allow-unauthenticated` 明示オプション；`GET`/`HEAD` `/api/version` は引き続き開放）。アクティブな HTTP Keep-Alive ソケット維持下での正常 `SIGINT`/`SIGTERM` 終了（`rc=0`）、トークン上限での UTF-8 切断による `U+FFFD` 排除（`0 \ufffd`）、KV プール上限付近での誤った `503 kv_pool_exhausted` を防ぐ `src/dense/spec/batch_scheduler.{h,cpp}` のスロット別 DFlash `step_adv` クランプを実装し、`tests/serve_protocol_fixture.cpp` を **`3,262` 件の検証**へ拡充しました。

### 1.3 コミュニティ GGUF カーネル・ローダー・Windows・マルチ GPU 安定性

- **コミュニティ GGUF ベクトル化高速 GEMV カーネル（全 6 アーキテクチャ `0 B` スピル）**：`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`、`IQ4_NL`、`Q4_0` 向けベクトル化高速 GEMV カーネル（`src/dense/kern/gpu_ggml_dequant_sm86.cuh`、`src/arch/blackwell/gpu_ggml_dequant_sm120.cuh`）を追加し、`sm_70/75/80/86/89/120a` 全 6 アーキテクチャで `0 B` スピルを達成、**`196/196` Fast-GEMV スイープ**および **`30/30` Suite 7a**（`src/dense/cli/axd_kcheck.cu`）に合格しました。
- **GGUF ローダー・Gemma 3 SWA・マルチ GPU `TP`/`PP` 安全性**：Gemma 3 スカラー `attention.sliding_window_pattern` 周期対応（`src/dense/model/dense_model.cpp`）、マルチシャード GGUF 解決・欠損診断強化（`src/gguf/gguf.cpp`）、自動 `PP` フォールバック付き `can_use_gguf_tp()`（`src/dense/engine/tp2_engine.cu`）、および `src/multi/multi_engine.cpp` 全体での `vx::multi::probe_live_pair_link()` 異種 BAR1 P2P 安全検証を適用しました。
- **Windows UTF-8・WDDM TDR・ホスト RAM 事前チェック保護**：`vx::platform::fopen_utf8`（`src/platform/{platform.h,platform_common.cpp,platform_windows.cpp}`、Windows 上は `_wfopen_s`）、VT100 Unicode コンソール + `VirtualUnlock` キャッシュ解放、Windows 2 秒 TDR 対策の WDDM キューフラッシュ（`src/dense/engine/hybrid_engine.cu` にて `M >= 512` 時に 8 層ごと `cudaStreamQuery`）、および `DeepSeek-V4.1`（`src/ds41/ds41_engram.cpp`）・`Hy4.1-flash`（`src/hy4/hy4_engram.cpp`）・Dense プランナー（`enforce_host_ram_preflight`）での統一 `vx::platform::ram_probe()` ホスト RAM 事前チェックを実装しました。

### 1.4 次期 `v1.1` 量子化ロードマップ

> [!NOTE]
> **次期 `v1.1` ロードマップ**：専用 **`FITQ 2.0`** 量子化フォーマットサポートは予定通り次期 **`v1.1`** マイナーリリースにて `CUDAXceed` および全 10 アーキテクチャフォークへ導入されます。`v1.0.1` では検証済みの `VTQ 1.0`、`TuringQ TQ4`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、`MXFP8`、`NL3`/`NL4` および 30 種類以上のコミュニティ GGUF フォーマットを提供します。

---

## 2. 統合されたコミュニティ Pull Request

`CUDAXceed v1.0.1` および全 10 フォークへ統合された 7 件の PR を提供してくださった 4 名のコミュニティコントリビュータの皆様に感謝いたします：

- **`@bsc00111130-droid`**（**`CUDAXceed#13`**、マージ `8f21922` / コミット `a08f9c2`）：`src/kern/registry.{h,cpp}` にて FITQ/VTQ exact S1 リファレンスフォールバックが特化 `dense2`/`hc3` カーネルを覆い隠す問題を修正し、`tests/plan_fixture.cpp` に **`77` 件のカーネル選択不変条件**を追加しました。
- **`@ALLOC20`**（**`VoltaXceed-Dense#13`**、マージ `e440905b`、`VoltaXceed-Dense#12` を解決）：`sm_70` TP=2 DFlash-2 起動クラッシュを修正し（rank-0 にフル LM ヘッド + DFlash-2、rank-1 に `VisionEncoder` を配置して VRAM 均衡化）、`sm_70` Tensor-Core GQA `k_flash_spec_m8n8k4_d128_sm70`（`168` レジスタ、`0 B` スピル）、`k_flash_prefill_m8n8k4_d128_sm70` のページング KV 対応、128-bit P2P AllReduce（`k_tpn_cta_torq_fused_norm_rot128`、`sm_70`/`sm_86`/`sm_120a` 全域 `0 B` スピル）、およびハイブリッドホストプリフィルを追加しました。
- **`@SINANJJ-tech`**（**`CUDAXceed#12`**、マージ `d5f5515`）：GitHub Release の `<2 GiB` アセット制限に適合する 4 アーキテクチャパック分割を先駆けて実装（Windows `.zip` マトリクスに継承され、Linux 側では `v1.0.1` にて `499.99 MiB` の単一オールインワン 7 アーキテクチャマルチコール tarball へさらに集約）。
- **`@USSUERNAME`**（**`CUDAXceed#10`** マージ `b357f1b` / `65e5faf`、**`CUDAXceed#11`** マージ `29f0705` / `e2fc31a`、**`CUDAXceed#14`** マージ `b6b773d`、**`CUDAXceed#15`** マージ `b55c3cd`）：初期ベクトル化 `Q4_K` 高速 GEMV 経路とコミュニティ DFlash GGUF 互換性、MoE（`#11`）・Dense（`#14`）双方の生成上限境界での不完全 UTF-8 バイト切断による `U+FFFD` 出力の解消、およびバンドル検出時の `dflash.target_layers` エイリアス・負の層 ID 検証（`#15`）に貢献しました。

---

## 3. デュアルプラットフォーム実測検証マトリクス

以下の数値はすべて実機ハードウェアで直接計測した一次検証結果です（推定値なし）：

| 検証項目 | プラットフォーム・ハードウェア・条件 | 検証結果 |
| :--- | :--- | :--- |
| **Linux ホスト単体ビルド & CTest** | GCC 13.3、`-DVX_CUDA=OFF -DVX_WERROR=ON`、`-static-libstdc++ -static-libgcc` | **157/157 ターゲット**、警告/エラー `0`、**31/31 CTest PASS**（`vx-multicall-links`、`vx-mtp-fetch-offline`、`vx-pull-offline`、サービングプロトコル `3,262` 件） |
| **Linux 7 アーキテクチャ統合 CUDA 12.9 ビルド & パッケージング** | GCC 13.3 + CUDA 12.9（`70;75;80;86;89;90a;120a`、`-DVX_WERROR=ON`、`--compress-mode=size`、`VX_MULTICALL=ON`） | **242/242 ターゲット**、警告/エラー `0`、**31/31 CTest PASS**、`ptxas -v` **`0 B` スピル**（`k_flash_spec_m8n8k4_d128_sm70` & `k_tpn_cta_torq_fused_norm_rot128`）、`bin/vx` = **`545.55 MiB`**（`572,047,312` B）+ 相対シンボリックリンク 4 個 `-> vx`、`cuobjdump` 全 7 SM 確認、`ldd` `0 libstdc++.so`、tarball **`499.99 MiB`**（`524,275,482` B `<< 2 GiB`）、`install.sh` シンボリックリンク導入 PASS |
| **実機 V100 カーネル自己診断** | Tesla V100（`sm_70`）、Linux 7 アーキテクチャ CUDA 12.9 バイナリ | `vx gpu-kcheck --synthetic` **`0 failure(s)`** · `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV + ネイティブ FITQ 1.0 + Volta `m8n8k4`） |
| **実機デュアル V100 TP=2（`Qwen3-8B`）** | 2× Tesla V100-SXM2-16GB（`sm_70`）、`Qwen3-8B-Q8_0.gguf`、`T=0.0` ロスレス | PCIe `PIX`：**`78.31 tok/s`** · NVLink `NV2`：**`114.24 tok/s`**（ビット完全一致、厳密ロスレス） |
| **実機デュアル V100 TP=2 + DFlash-2 + Vision-27L** | 2× Tesla V100-SXM2-16GB（`sm_70`）、NVLink `NV2`、`gemma4-31b-win16g-dflash.gguf`、`T=0.0` ロスレス | **`64.47 tok/s`**（`E[τ]=2.14`、ロスレス；`VisionEncoder` rank-1 配置、`free_after=5916.8 MiB`） |
| **実機 V100 MoE & Dense HTTP/SSE ソーク** | Tesla V100（`sm_70`）、`VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw` & Dense サーバー | `reasoning_effort="none"`・`"medium"` HTTP `200`、正常 `SIGINT` 終了（`rc=0`）、Dense HTTP/SSE ソーク **`11/11` PASS** |
| **Windows MSVC + CUDA 12.9 ビルド & CTest** | MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`、`--compress-mode=size`、RTX 3060 12 GB WDDM） | **242/242 ステップ**、エラー `0`、MSVC 警告 `0`、圧縮 `vx.exe` = **`101.03 MiB`**、**30/30 CTest PASS**（サービングプロトコル `3,262` 件、`axd-host-tests` `0` 失敗、`vx-pull-offline` PASS）、単体実行 + Windows マルチコール `argv[0]` ディスパッチ PASS |
| **実機 Windows RTX 3060 機能検証** | Windows 11、RTX 3060 12 GB（`sm_86` WDDM） | `vx dense kcheck` **`0 failure(s)`**（`30/30` Suite 7a + `196/196` Fast-GEMV）、`vx gpu-kcheck --synthetic` **`0 failure(s)`**、韓国語 UTF-8 パス `fopen_utf8` **PASS**（`0 \ufffd`）、非ループバック fail-closed **PASS**、PowerShell AST **`0` エラー** |
| **リリース前 PR レビューゲート** | Codex PR レビューゲート v2.1（`gpt-6.3-astra`、上限 3 ラウンド）+ 最終セルフ監査 | Round 1（`9/9` P1 クローズ）・Round 2（`4/4` P1 クローズ）・Round 3 クリーンセッション（`1` P0 + `7` P1 + `2` P2 クローズ + 2 段階 Dense 委譲簡素化）→ 最終 Linux/Windows `-Werror`/`/WX` + CTest + 行単位セルフ監査 **`P0=0 / P1=0`** |

---

## 4. 10 フォークエコシステム・パッチバージョン更新マップ（`v1.0.0 → v1.0.1`）

全 10 特化派生リポジトリは `scripts/export_fork.py --target all --sync-existing` により `CUDAXceed v1.0.1` から決定論的に同期され（`tests/test_export_fork.py` — `ALL 10 TARGETS PASS` で検証済み）、一斉にパッチバージョン **`v1.0.1`** へ更新されます：

| リポジトリ | スコープ | 対象 SM（`CX_ARCH_PACKS`） | バイナリ / エイリアス | バージョン更新 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ シンボリックリンク/スイート） | `v1.0.0` → **`v1.0.1`** |
| **`VoltaXceed-Dense`** | 軽量 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed`** | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ シンボリックリンク/スイート） | `v1.0.0` → **`v1.0.1`** |
| **`TuringXceed-Dense`** | 軽量 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ シンボリックリンク/スイート） | `v1.0.0` → **`v1.0.1`** |
| **`AmpereXceed-Dense`** | 軽量 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ シンボリックリンク/スイート） | `v1.0.0` → **`v1.0.1`** |
| **`AdaXceed-Dense`** | 軽量 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ シンボリックリンク/スイート） | `v1.0.0` → **`v1.0.1`** |
| **`BlackwellXceed-Dense`** | 軽量 Dense/VLM | `sm_120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v1.0.0` → **`v1.0.1`** |
