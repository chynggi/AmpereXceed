// Phase 1 P0 High-ROI Roofline Upgrades Host Unit Fixture:
//   1. SuperChunk-Auto MoE Prefill Roofline Planner (`src/plan/super_chunk_policy.h`, `src/prefill/pp_chunk_policy.h`)
//   2. CUDA 13.0+ Batched DMA Wrapper host logic (`src/offload/memcpy_batch.h`)
//   3. Zero-calibration router-bias / router-norm VRAM seeding (`src/offload/router_seed.h`)
//   4. EXCHANGE_ROTATION O(1) pointer swap (`src/offload/exchange_rotation.h`)
//   5. DISJOINT_EXPERT_CACHE multi-GPU peer dedup (`src/offload/disjoint_peer_cache.h`)
//   6. EPYC multi-CCD L3-group expert slice interleaving bijection & summation parity (`src/offload/cpu_lane.h`)
//   7. Radix prefix cache `lora_version` & `lora_state_hash` key isolation (`src/serve/lora_cache_key.h`, `src/serve/sched.h`)
#include "offload/cpu_lane.h"
#include "offload/disjoint_peer_cache.h"
#include "offload/exchange_rotation.h"
#include "offload/memcpy_batch.h"
#include "offload/router_seed.h"
#include "plan/super_chunk_policy.h"
#include "prefill/pp_chunk_policy.h"
#include "serve/lora_cache_key.h"
#include "serve/sched.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check(bool cond, const char* msg, std::source_location loc = std::source_location::current()) {
  ++g_checks;
  if (!cond) {
    std::cerr << "FAIL check #" << g_checks << " (" << loc.file_name() << ":" << loc.line() << "): " << msg
              << std::endl;
    throw std::runtime_error(std::string("check failed: ") + msg);
  }
}

void test_super_chunk_auto() {
  using namespace vx::plan;

  // 1. Hardware M_ridge scales monotonically with TC-to-HBM arithmetic intensity.
  const double tf_v100 = estimate_hw_tc_tflops(7, 0, 80);
  const double tf_3090 = estimate_hw_tc_tflops(8, 6, 82);
  const double tf_5090 = estimate_hw_tc_tflops(12, 0, 170);
  const int mr_v100 = compute_hw_m_ridge(tf_v100, 900.0, 4.5);
  const int mr_3090 = compute_hw_m_ridge(tf_3090, 936.0, 4.5);
  const int mr_5090 = compute_hw_m_ridge(tf_5090, 1792.0, 4.5);
  check(mr_v100 >= 16 && mr_v100 <= 256, "V100 M_ridge in physical bounds");
  check(mr_3090 >= 16 && mr_3090 <= 256, "RTX 3090 M_ridge in physical bounds");
  check(mr_5090 >= 32 && mr_5090 <= 256, "RTX 5090 M_ridge in physical bounds");

  // 2. High-expert-count MoE (E=512, K=10) with ample free VRAM expands chunk above legacy 1024 cap.
  SuperChunkPlanInput in_moe{};
  in_moe.cc_major = 8;
  in_moe.cc_minor = 0;
  in_moe.sm_count = 108;
  in_moe.vram_total_bytes = 80ULL << 30;
  in_moe.vram_free_bytes = 24ULL << 30;
  in_moe.hbm_gbs = 1935.0;
  in_moe.weight_bpw = 4.5;
  in_moe.n_experts = 512;
  in_moe.top_k = 10;
  in_moe.per_token_ws_bytes = 128ULL * 1024ULL;  // 128 KiB/tok
  in_moe.min_chunk = 1024;
  in_moe.max_chunk = 8192;
  in_moe.align = 256;
  const SuperChunkPlanResult p_a100 = plan_moe_super_chunk(in_moe);
  check(p_a100.chunk >= 2048 && p_a100.chunk <= 8192, "A100 512E MoE SuperChunk expands above 1024");
  check((p_a100.chunk % 256) == 0, "SuperChunk aligned to 256");
  check(!p_a100.was_explicit, "Auto plan is not explicit override");

  // 3. Explicit user override is strictly respected regardless of hardware roofline.
  SuperChunkPlanInput in_ovr = in_moe;
  in_ovr.explicit_chunk = 768;
  in_ovr.explicit_override = true;
  const SuperChunkPlanResult p_ovr = plan_moe_super_chunk(in_ovr);
  check(p_ovr.chunk == 768 && p_ovr.was_explicit, "Explicit --prefill-chunk override honored verbatim");

  // 4. Tight VRAM headroom clamps SuperChunk safely below VRAM OOM boundary.
  SuperChunkPlanInput in_tight = in_moe;
  in_tight.vram_free_bytes = 768ULL << 20;      // 768 MiB free
  in_tight.vram_reserve_bytes = 512ULL << 20;   // 512 MiB reserve -> 256 MiB usable * 0.25 = 64 MiB -> 512 toks
  in_tight.per_token_ws_bytes = 128ULL * 1024ULL;
  in_tight.min_chunk = 256;
  in_tight.max_chunk = 8192;
  const SuperChunkPlanResult p_tight = plan_moe_super_chunk(in_tight);
  check(p_tight.chunk >= 256 && p_tight.chunk <= 768, "Tight free VRAM clamps SuperChunk safely");

  // 5. PP V-regime wrapper upgrades chunk above legacy 1024 on ample VRAM while preserving override.
  const int pp_auto = vx::gpu::select_pp_v_regime_super_chunk(
      /*tokens=*/16384, /*min_chunk=*/4096, /*min_sub=*/4096,
      /*cc_major=*/8, /*cc_minor=*/0, /*sm_count=*/108,
      /*vram_total_bytes=*/80ULL << 30, /*n_experts=*/512, /*top_k=*/10,
      /*weight_bpw=*/4.5, /*explicit_chunk=*/0);
  check(pp_auto >= 2048, "PP SuperChunk-Auto scales chunk >= 2048 on 2x A100 80GB");
  const int pp_exp = vx::gpu::select_pp_v_regime_super_chunk(
      16384, 4096, 4096, 8, 0, 108, 80ULL << 30, 512, 10, 4.5, /*explicit_chunk=*/512);
  check(pp_exp == 512, "PP SuperChunk-Auto honors explicit override");
}

void test_memcpy_batch_host() {
  using namespace vx::offload;

  std::vector<uint8_t> src(4096, 0xA5);
  std::vector<uint8_t> dst(4096, 0x00);

  // 1. Contiguous spans coalesce into 1 transfer; discontiguous spans stay separate; zero-byte spans are dropped.
  std::vector<CopySpan> spans;
  spans.push_back({dst.data() + 0, src.data() + 0, 512});
  spans.push_back({dst.data() + 512, src.data() + 512, 0});     // zero-byte ignored
  spans.push_back({dst.data() + 512, src.data() + 512, 1024});  // contiguous -> merges to [0..1536)
  spans.push_back({dst.data() + 2048, src.data() + 1536, 256}); // dst gap -> new span
  spans.push_back({dst.data() + 2304, src.data() + 1792, 256}); // contiguous with span 2 -> merges to 512B

  std::vector<CopySpan> merged;
  const size_t n_merged = coalesce_contiguous_spans(spans.data(), spans.size(), merged);
  check(n_merged == 2 && merged.size() == 2, "Contiguous spans coalesce into exactly 2 merged spans");
  check(merged[0].dst == dst.data() && merged[0].src == src.data() && merged[0].bytes == 1536,
        "First coalesced span has exact base and 1536 bytes");
  check(merged[1].dst == dst.data() + 2048 && merged[1].src == src.data() + 1536 && merged[1].bytes == 512,
        "Second coalesced span has exact base and 512 bytes");

  // 2. MemcpyBatch coalescing API preserves total_bytes().
  MemcpyBatch batch;
  batch.add(dst.data(), src.data(), 256);
  batch.add(dst.data() + 256, src.data() + 256, 768);
  batch.add(dst.data() + 2048, src.data() + 1024, 512);
  check(batch.size() == 3, "MemcpyBatch tracks raw span count");
  check(batch.total_bytes() == 1536, "MemcpyBatch sums total bytes");
  batch.coalesce();
  check(batch.size() == 2, "MemcpyBatch::coalesce reduces 3 spans to 2");
  check(batch.total_bytes() == 1536, "MemcpyBatch::coalesce preserves total bytes");

  // 3. Windows cudaHostRegister device-alias resolution policy decision.
  const void* host_p = src.data();
  const void* dev_alias = src.data() + 64;
  // On Linux / devices supporting host ptrs directly (can_use_host_ptr=true): keep host_p.
  const void* p_direct = resolve_registered_host_alias_decision(
      /*can_use_host_ptr_for_reg=*/true, /*is_host_registered=*/true, host_p, dev_alias);
  check(p_direct == host_p,
        "Direct host pointer kept when device supports host ptrs for registered memory");
  // On Windows WDDM where can_use_host_ptr=false and pointer is registered with valid devicePointer: switch to alias!
  const void* p_win = resolve_registered_host_alias_decision(
      /*can_use_host_ptr_for_reg=*/false, /*is_host_registered=*/true, host_p, dev_alias);
  check(p_win == dev_alias,
        "Device alias selected when can_use_host_ptr == 0 and pointer is registered host");
  // Unregistered pageable pointer keeps original host pointer cleanly.
  const void* p_pageable = resolve_registered_host_alias_decision(
      /*can_use_host_ptr_for_reg=*/false, /*is_host_registered=*/false, host_p, dev_alias);
  check(p_pageable == host_p,
        "Unregistered host pointer is not replaced with alias");
}

void test_router_seed() {
  using namespace vx::offload;

  // 1. Explicit router bias takes precedence and ranks strictly by bias.
  const int E = 8, D = 4;
  std::vector<float> rw(static_cast<size_t>(E * D), 1.0f);  // uniform weights
  std::vector<float> rb = {-1.0f, 2.5f, 0.0f, 4.0f, -0.5f, 3.0f, 1.0f, 2.5f};
  std::vector<double> sc(static_cast<size_t>(E), 0.0);
  check(score_layer_experts_from_router_f32(rw.data(), rb.data(), nullptr, E, D, sc.data()),
        "Router bias scoring succeeds on non-constant biases");
  const auto rank_b = rank_experts_by_score(sc.data(), E);
  check(rank_b[0] == 3 && rank_b[1] == 5 && rank_b[2] == 1 && rank_b[3] == 7,
        "Router bias ranking puts highest bias first with deterministic tie break (1 before 7)");
  check(rank_b.back() == 0, "Lowest router bias ranks last");

  // 2. When bias is absent (or constant), falls back to router weight row L2 norm weighted by input scale.
  std::vector<float> rw2(static_cast<size_t>(E * D), 0.0f);
  for (int e = 0; e < E; ++e) {
    // Make expert (E - 1 - e) have largest row norm along dim 2.
    rw2[static_cast<size_t>(e * D + 2)] = static_cast<float>(E - e);
  }
  std::vector<float> rscale = {1.0f, 1.0f, 2.0f, 1.0f};
  std::vector<double> sc2(static_cast<size_t>(E), 0.0);
  check(score_layer_experts_from_router_f32(rw2.data(), nullptr, rscale.data(), E, D, sc2.data()),
        "Router weight norm fallback succeeds without bias");
  const auto rank_w = rank_experts_by_score(sc2.data(), E);
  check(rank_w[0] == 0 && rank_w[1] == 1 && rank_w.back() == E - 1,
        "Router weight norm ranks descending by L2 norm");

  // 3. build_zero_cal_prior preserves ranking and keeps per-layer mean near n_used / n_experts.
  std::vector<double> two_layers;
  two_layers.insert(two_layers.end(), sc.begin(), sc.end());
  two_layers.insert(two_layers.end(), sc2.begin(), sc2.end());
  const auto prior = build_zero_cal_prior(two_layers, /*n_layers=*/2, E, /*n_used=*/2);
  check(prior.size() == static_cast<size_t>(2 * E), "Prior size matches n_layers * n_experts");
  check(prior[3] > prior[5] && prior[5] > prior[0], "Layer 0 prior strictly preserves router bias order");
  check(prior[E + 0] > prior[E + 1] && prior[E + 1] > prior[E + E - 1], "Layer 1 prior strictly preserves norm order");
  for (double p : prior) check(p > 0.0 && p <= 1.0, "Prior entries stay within (0, 1]");
}

void test_exchange_rotation() {
  using namespace vx::offload;

  // Allocate backing arrays representing 3 RAM slots and 2 pinned exchange staging buffers.
  std::array<std::vector<uint8_t>, 3> ram_mem = {
      std::vector<uint8_t>(64, 0x10),
      std::vector<uint8_t>(64, 0x20),
      std::vector<uint8_t>(64, 0x30),
  };
  std::array<std::vector<uint8_t>, 2> stg_mem = {
      std::vector<uint8_t>(64, 0xA0),
      std::vector<uint8_t>(64, 0xB0),
  };

  ExchangeRotationTable tbl;
  tbl.init_classes(1);
  tbl.set_class_slots(0, {
      SlotBuf{ram_mem[0].data(), 0x1000},
      SlotBuf{ram_mem[1].data(), 0x2000},
      SlotBuf{ram_mem[2].data(), 0x3000},
  });
  tbl.set_class_staging(0, {
      SlotBuf{stg_mem[0].data(), 0xA000},
      SlotBuf{stg_mem[1].data(), 0xB000},
  });

  check(tbl.free_staging_count(0) == 2, "2 staging buffers initially free");
  const SlotBuf orig_slot1 = tbl.slot_buf(0, 1);

  // Acquire staging buffer, simulate D2H landing into it, then O(1) commit_rotate into slot 1.
  SlotBuf st0{};
  const int idx0 = tbl.acquire_staging(0, st0);
  check(idx0 >= 0 && st0.valid(), "acquire_staging returns valid pinned buffer");
  check(tbl.free_staging_count(0) == 1, "1 staging buffer remains free after acquire");
  std::memset(st0.host, 0x77, 64);  // simulated D2H payload

  check(tbl.commit_rotate(0, 1, idx0, 4096), "commit_rotate succeeds in O(1)");
  check(tbl.free_staging_count(0) == 2, "Old slot buffer returned to free staging pool");
  const SlotBuf new_slot1 = tbl.slot_buf(0, 1);
  check(new_slot1.host == st0.host && new_slot1.dev == st0.dev,
        "RAM slot 1 now points directly to completed staging buffer (zero memcpy)");
  check(new_slot1.host[0] == 0x77, "RAM slot 1 holds completed payload without host copy");
  check(tbl.rotations() == 1 && tbl.bytes_saved() == 4096, "Rotation counters updated");

  // Re-acquiring staging should now return the OLD slot 1 buffer!
  SlotBuf st_reused{};
  const int idx_reused = tbl.acquire_staging(0, st_reused);
  check(idx_reused == idx0 && st_reused == orig_slot1,
        "Swapped-out old RAM slot buffer is immediately reusable as next staging buffer");

  // Rollback leaves slot 2 untouched and returns staging buffer to pool.
  const SlotBuf orig_slot2 = tbl.slot_buf(0, 2);
  check(tbl.rollback_staging(0, idx_reused), "rollback_staging succeeds");
  check(!tbl.rollback_staging(0, idx_reused), "double rollback safely rejected");
  check(tbl.slot_buf(0, 2) == orig_slot2, "Rollback does not mutate RAM slot pointer");
  check(tbl.rollbacks() == 1 && tbl.free_staging_count(0) == 2, "Rollback restored free staging count");
}

void test_disjoint_peer_cache() {
  using namespace vx::offload;

  DisjointPeerCache cache(/*n_ranks=*/4, /*n_layers=*/8, /*n_experts=*/64);
  check(cache.active(), "Multi-rank DisjointPeerCache is active");
  check(!cache.peer_holds(0, 2, 17), "Empty cache reports no peer holds");

  // Rank 0 holds (2, 17): rank 0 itself must NOT see peer_holds(0, ...), while ranks 1/2/3 DO!
  cache.set_resident(0, 2, 17, true);
  check(!cache.peer_holds(0, 2, 17), "Self residency never counts as a peer hold");
  check(cache.peer_holds(1, 2, 17), "Rank 1 sees rank 0 holding (2, 17)");
  check(cache.peer_holds(3, 2, 17), "Rank 3 sees rank 0 holding (2, 17)");
  check(cache.peer_count(1, 2, 17) == 1, "Peer count for rank 1 is 1");

  // Rank 2 also holds (2, 17), then rank 0 evicts it: rank 0 now sees peer_holds(0, 2, 17) == true!
  cache.set_resident(2, 2, 17, true);
  check(cache.peer_count(1, 2, 17) == 2, "Peer count for rank 1 is 2");
  cache.set_resident(0, 2, 17, false);
  check(cache.peer_holds(0, 2, 17), "After self eviction, rank 0 sees rank 2 holding (2, 17)");
  check(!cache.peer_holds(2, 2, 17), "Rank 2 is now sole holder");

  // clear_rank removes all bits for rank 2.
  cache.clear_rank(2);
  check(!cache.peer_holds(0, 2, 17) && cache.resident_mask(2, 17) == 0ULL, "clear_rank clears residency mask");

  cache.note_dedup_skip();
  cache.note_dedup_skip();
  check(cache.dedup_skips() == 2, "dedup_skips counter tracks skipped duplicate promotions");
}

void test_l3_slice_interleaving() {
  using namespace vx::offload;

  // 1. Exhaustive mathematical bijection check across all chunk counts 1..64 and L3 group counts 1..16.
  for (uint32_t nch = 1; nch <= 64; ++nch) {
    for (uint32_t g = 1; g <= 16; ++g) {
      std::vector<uint8_t> seen(nch, 0);
      for (uint32_t i = 0; i < nch; ++i) {
        const uint32_t mapped = interleave_l3_slice_index(i, nch, g);
        check(mapped < nch, "Mapped L3 slice index in [0, n_chunks)");
        check(seen[mapped] == 0, "Mapped L3 slice index is unique (bijection)");
        seen[mapped] = 1;
      }
      for (uint32_t c = 0; c < nch; ++c) {
        check(seen[c] == 1, "Every chunk index covered exactly once");
      }
    }
  }

  // 2. Verify consecutive workers stride across distinct L3 bands on an 8-CCD / 32-chunk EPYC layout.
  // For n_chunks=32, g=8 -> bands of size 4: worker 0->0, 1->4, 2->8, 3->12, 4->16, 5->20, 6->24, 7->28.
  for (uint32_t w = 0; w < 8; ++w) {
    check(interleave_l3_slice_index(w, 32, 8) == w * 4u, "8-CCD 32-chunk striding hits distinct bands");
  }

  // 3. Bit-exact summation parity: computing chunks in interleaved order and summing partials[0..nch-1]
  // produces bit-identical FP32 output to linear chunk execution.
  constexpr uint32_t kNch = 19;  // prime chunk count
  constexpr int kH = 128;
  std::vector<std::vector<double>> part_lin(kNch, std::vector<double>(kH));
  std::vector<std::vector<double>> part_ilv(kNch, std::vector<double>(kH));
  auto chunk_val = [](uint32_t c, int h) -> double {
    return std::sin(static_cast<double>(c * 131u + static_cast<uint32_t>(h) * 17u + 1u)) * 1e-2 +
           static_cast<double>((c & 3u) ? -0.125 : 0.375);
  };
  for (uint32_t raw = 0; raw < kNch; ++raw) {
    for (int h = 0; h < kH; ++h) part_lin[raw][static_cast<size_t>(h)] = chunk_val(raw, h);
    const uint32_t c = interleave_l3_slice_index(raw, kNch, 8);
    for (int h = 0; h < kH; ++h) part_ilv[c][static_cast<size_t>(h)] = chunk_val(c, h);
  }
  for (int h = 0; h < kH; ++h) {
    double a = part_lin[0][static_cast<size_t>(h)];
    double b = part_ilv[0][static_cast<size_t>(h)];
    for (uint32_t c = 1; c < kNch; ++c) {
      a += part_lin[c][static_cast<size_t>(h)];
      b += part_ilv[c][static_cast<size_t>(h)];
    }
    const float fa = static_cast<float>(a);
    const float fb = static_cast<float>(b);
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &fa, sizeof(ba));
    std::memcpy(&bb, &fb, sizeof(bb));
    check(ba == bb, "Interleaved chunk dispatch with canonical summation is bit-exact");
  }
}

// Lightweight mock backend supporting Radix prefixes + runtime LoRA hot-load / rescale / unload.
struct LoraRadixMockBackend final : vx::serve::Backend {
  vx::serve::BackendInfo bi;
  mutable std::mutex mu;
  std::vector<bool> slot_used;
  std::vector<int> slot_pos;
  std::map<vx::serve::PrefixId, int> prefixes;
  vx::serve::PrefixId next_pid = 1;
  std::vector<vx::serve::LoraAdapterState> adapters;
  vx::serve::BackendStats st;

  LoraRadixMockBackend() {
    bi.name = "lora-radix-mock";
    bi.n_vocab = 64;
    bi.eos = {2};
    bi.max_slots = 4;
    bi.max_context = 1024;
    bi.max_rows = 4;
    bi.radix_cache = true;
    bi.snapshots = false;
    bi.page_tokens = 16;
    slot_used.assign(4, false);
    slot_pos.assign(4, 0);
  }

  const vx::serve::BackendInfo& info() const override { return bi; }

  int open() override {
    std::lock_guard lk(mu);
    for (int i = 0; i < bi.max_slots; ++i) {
      if (!slot_used[static_cast<size_t>(i)]) {
        slot_used[static_cast<size_t>(i)] = true;
        slot_pos[static_cast<size_t>(i)] = 0;
        return i;
      }
    }
    return -1;
  }

  void close(int slot) override {
    std::lock_guard lk(mu);
    if (slot >= 0 && slot < bi.max_slots) {
      slot_used[static_cast<size_t>(slot)] = false;
      slot_pos[static_cast<size_t>(slot)] = 0;
    }
  }

  int position(int slot) const override {
    std::lock_guard lk(mu);
    return (slot >= 0 && slot < bi.max_slots) ? slot_pos[static_cast<size_t>(slot)] : 0;
  }

  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    std::lock_guard lk(mu);
    for (auto& it : items) {
      slot_pos[static_cast<size_t>(it.slot)] += static_cast<int>(it.tokens.size());
      st.prefill_tokens += it.tokens.size();
      if (it.want_logits) {
        it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
        it.logits[2] = 20.f;  // immediately emit EOS on first token
      }
    }
  }

  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    std::lock_guard lk(mu);
    ++st.windows;
    for (auto& it : items) {
      ++st.decode_rows;
      slot_pos[static_cast<size_t>(it.slot)] += 1;
      it.out = {2};
    }
  }

  vx::serve::PrefixId save_prefix(int slot) override {
    std::lock_guard lk(mu);
    if (slot < 0 || slot >= bi.max_slots) return -1;
    const vx::serve::PrefixId pid = next_pid++;
    prefixes[pid] = slot_pos[static_cast<size_t>(slot)];
    return pid;
  }

  bool restore_prefix(vx::serve::PrefixId id, int slot) override {
    std::lock_guard lk(mu);
    auto it = prefixes.find(id);
    if (it == prefixes.end() || slot < 0 || slot >= bi.max_slots) return false;
    slot_pos[static_cast<size_t>(slot)] = it->second;
    ++st.restores;
    return true;
  }

  void drop_prefix(vx::serve::PrefixId id) override {
    std::lock_guard lk(mu);
    prefixes.erase(id);
  }

  int prefix_position(vx::serve::PrefixId id) const override {
    std::lock_guard lk(mu);
    auto it = prefixes.find(id);
    return it == prefixes.end() ? -1 : it->second;
  }

  uint64_t prefix_compat_hash() const override { return 0x123456789ABCDEF0ULL; }

  std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
    std::lock_guard lk(mu);
    return adapters;
  }

  std::string lora_json() const override { return "{\"adapters\":[]}"; }

  bool load_lora_adapter(const std::string& path, float scale, std::string& err) override {
    std::lock_guard lk(mu);
    if (path.empty()) {
      err = "empty path";
      return false;
    }
    vx::serve::LoraAdapterState a;
    a.name = path;
    a.path = path;
    a.scale = scale;
    a.alpha = 16.0f;
    a.n_pairs = 4;
    adapters.push_back(std::move(a));
    return true;
  }

  bool unload_lora_adapter(const std::string& name_or_idx, std::string& err) override {
    std::lock_guard lk(mu);
    try {
      size_t pos = 0;
      const int idx = std::stoi(name_or_idx, &pos);
      if (pos == name_or_idx.size() && idx >= 0 && static_cast<size_t>(idx) < adapters.size()) {
        adapters.erase(adapters.begin() + idx);
        return true;
      }
    } catch (...) {
    }
    for (auto it = adapters.begin(); it != adapters.end(); ++it) {
      if (it->name == name_or_idx) {
        adapters.erase(it);
        return true;
      }
    }
    err = "not_found";
    return false;
  }

  bool set_lora_scale(const std::string& name_or_idx, float scale) override {
    std::lock_guard lk(mu);
    try {
      const size_t idx = static_cast<size_t>(std::stoi(name_or_idx));
      if (idx < adapters.size()) {
        adapters[idx].scale = scale;
        return true;
      }
    } catch (...) {
    }
    for (auto& a : adapters) {
      if (a.name == name_or_idx) {
        a.scale = scale;
        return true;
      }
    }
    return false;
  }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(mu);
    return st;
  }
};

struct WaitSink final : vx::serve::Sink {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  vx::serve::Finish finish = vx::serve::Finish::None;
  vx::serve::Usage usage{};

  bool on_tokens(const int32_t*, size_t) override { return true; }
  void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string&) override {
    std::lock_guard lk(mu);
    finish = f;
    usage = u;
    done = true;
    cv.notify_all();
  }
  bool cancelled() const override { return false; }

  vx::serve::Usage wait() {
    std::unique_lock lk(mu);
    cv.wait(lk, [&] { return done; });
    return usage;
  }
};

void test_lora_radix_isolation() {
  using namespace vx::serve;

  // 1. Unit test LoraCacheEpoch & compute_lora_state_hash.
  std::vector<LoraAdapterState> empty_ads;
  check(compute_lora_state_hash(empty_ads) == 0ULL, "Empty LoRA adapter list hashes to 0");

  std::vector<LoraAdapterState> ads_a = {{"ad_a", "/tmp/a.gguf", 1.0f, 16.f, 4}};
  std::vector<LoraAdapterState> ads_a_half = {{"ad_a", "/tmp/a.gguf", 0.5f, 16.f, 4}};
  std::vector<LoraAdapterState> ads_b = {{"ad_b", "/tmp/b.gguf", 1.0f, 16.f, 4}};
  std::vector<LoraAdapterState> ads_neg0 = {{"ad_a", "/tmp/a.gguf", -0.0f, 16.f, 4}};
  std::vector<LoraAdapterState> ads_pos0 = {{"ad_a", "/tmp/a.gguf", +0.0f, 16.f, 4}};
  const uint64_t ha = compute_lora_state_hash(ads_a);
  const uint64_t ha2 = compute_lora_state_hash(ads_a_half);
  const uint64_t hb = compute_lora_state_hash(ads_b);
  check(ha != 0ULL && ha != ha2 && ha != hb && ha2 != hb,
        "Distinct LoRA adapter names and scales produce distinct hashes");
  check(compute_lora_state_hash(ads_neg0) == compute_lora_state_hash(ads_pos0),
        "Canonical float bits treat -0.0f and +0.0f identically");

  LoraCacheEpoch epoch;
  check(!epoch.sync_from(empty_ads) && epoch.version == 0, "No-op sync leaves version 0");
  check(epoch.sync_from(ads_a) && epoch.version == 1 && epoch.state_hash == ha, "Load A bumps version to 1");
  check(!epoch.sync_from(ads_a) && epoch.version == 1, "Idempotent sync preserves version 1");
  check(epoch.sync_from(ads_b) && epoch.version == 2 && epoch.state_hash == hb, "Swap to B bumps version to 2");
  check(epoch.sync_from(ads_a) && epoch.version == 3 && epoch.state_hash == ha,
        "Reloading A bumps version to 3 so stale version-1 entries never collide");
  check(!epoch.matches(1, ha) && epoch.matches(3, ha), "Epoch match requires both version and hash");

  // 2. Live Scheduler end-to-end Radix prefix isolation across LoRA load / scale / unload.
  LoraRadixMockBackend backend;
  SchedConfig sc;
  sc.radix_cache = true;
  sc.max_radix_nodes = 16;
  sc.min_reuse_tokens = 16;
  sc.park_slots = 0;  // isolate Radix cache behavior directly
  sc.max_snapshots = 0;
  sc.async_overlap = false;

  Scheduler sched(backend, sc);
  const std::vector<int32_t> prompt(32, 7);  // 2 full 16-token pages

  auto run_prompt = [&](const std::vector<int32_t>& p) -> Usage {
    auto sink = std::make_shared<WaitSink>();
    GenRequest req;
    req.prompt = p;
    req.max_tokens = 2;
    req.reuse = true;
    req.sink = sink;
    sched.submit(std::move(req));
    return sink->wait();
  };
  auto run_once = [&]() -> Usage { return run_prompt(prompt); };

  const uint64_t v0 = sched.lora_cache_version();
  const uint64_t h0 = sched.prefix_compat_hash();
  const Usage u1 = run_once();
  check(u1.reused == 0, "First request prefills cold prompt");
  const Usage u2 = run_once();
  check(u2.reused == 32 && (u2.reuse_kind == "turn" || u2.reuse_kind == "radix") &&
            sched.stats().radix_hits >= 1,
        "Second identical request hits Radix prefix cache");
  std::vector<int32_t> ext_prompt = prompt;
  ext_prompt.insert(ext_prompt.end(), 8, 9);
  const Usage u2_ext = run_prompt(ext_prompt);
  check(u2_ext.reused == 32 && u2_ext.reuse_kind == "radix",
        "Extended prompt reuses 32-token Radix prefix");

  // Hot-load LoRA adapter A: must bump lora_cache_version, change prefix_compat_hash, and prevent stale reuse!
  std::string err;
  check(sched.load_lora_adapter("adapter_a.gguf", 1.0f, err) == LoraScaleStatus::Ok,
        "Scheduler hot-loads LoRA adapter A");
  const uint64_t v1 = sched.lora_cache_version();
  const uint64_t h1 = sched.prefix_compat_hash();
  check(v1 > v0 && h1 != h0, "Loading LoRA bumps lora_cache_version and changes prefix_compat_hash");

  const Usage u3 = run_once();
  check(u3.reused == 0, "Prompt after LoRA load MUST NOT reuse base-model Radix KV prefix");
  const Usage u4 = run_once();
  check(u4.reused == 32 && (u4.reuse_kind == "turn" || u4.reuse_kind == "radix"),
        "Second request under same LoRA A hits Radix cache");

  // Rescale LoRA adapter A from 1.0 -> 0.5: must isolate!
  check(sched.set_lora_scale_status("adapter_a.gguf", 0.5f) == LoraScaleStatus::Ok,
        "Scheduler rescales LoRA adapter A");
  const uint64_t v2 = sched.lora_cache_version();
  const uint64_t h2 = sched.prefix_compat_hash();
  check(v2 > v1 && h2 != h1 && h2 != h0, "Rescaling LoRA bumps version and changes prefix_compat_hash");

  const Usage u5 = run_once();
  check(u5.reused == 0, "Prompt after LoRA rescale MUST NOT reuse scale=1.0 Radix KV prefix");

  // Unload LoRA adapter A: version keeps advancing, base hash returns, stale scale=0.5 prefix is never served!
  check(sched.unload_lora_adapter("adapter_a.gguf", err) == LoraScaleStatus::Ok,
        "Scheduler unloads LoRA adapter A");
  const uint64_t v3 = sched.lora_cache_version();
  const uint64_t h3 = sched.prefix_compat_hash();
  check(v3 > v2 && h3 == h0, "Unloading LoRA bumps version and restores base L3 prefix_compat_hash");

  const Usage u6 = run_once();
  check(u6.reused == 0, "Prompt after LoRA unload MUST NOT reuse scale=0.5 Radix KV prefix");

  sched.stop();
}

}  // namespace

int main() {
  try {
    test_super_chunk_auto();
    test_memcpy_batch_host();
    test_router_seed();
    test_exchange_rotation();
    test_disjoint_peer_cache();
    test_l3_slice_interleaving();
    test_lora_radix_isolation();
    std::cout << "phase1_roofline_fixture PASS (" << g_checks << " checks)" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "phase1_roofline_fixture ERROR: " << e.what() << std::endl;
    return 1;
  }
}
