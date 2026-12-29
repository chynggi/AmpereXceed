#pragma once
// DISJOINT_EXPERT_CACHE: lock-free multi-GPU peer VRAM residency deduplication (MIT pattern inspired by Strata).
//
// Tracks which GPU ranks currently hold each `(global_layer, expert)` in VRAM using a compact 64-bit atomic bitmask
// per expert. Before issuing a background G2 promotion on rank `self_rank`, the moving VRAM market queries
// `peer_holds(self_rank, layer, expert)` so duplicate copies are not promoted across peer GPUs that already cache the
// same expert (maximizing aggregate unique VRAM expert capacity across multi-GPU cards).
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace vx::offload {

inline bool disjoint_expert_cache_env_on() noexcept {
  const char* v = std::getenv("VX_DISJOINT_EXPERT_CACHE");
  return !(v && *v && std::strcmp(v, "0") == 0);
}

class DisjointPeerCache {
 public:
  static constexpr int kMaxRanks = 64;

  DisjointPeerCache() = default;
  DisjointPeerCache(int n_ranks, int n_layers, int n_experts) { init(n_ranks, n_layers, n_experts); }

  void init(int n_ranks, int n_layers, int n_experts) {
    n_ranks_ = (n_ranks > 0 && n_ranks <= kMaxRanks) ? n_ranks : 0;
    n_layers_ = n_layers > 0 ? n_layers : 0;
    n_experts_ = n_experts > 0 ? n_experts : 0;
    const size_t total = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
    n_items_ = total;
    if (total > 0 && n_ranks_ > 0) {
      masks_ = std::make_unique<std::atomic<uint64_t>[]>(total);
      for (size_t i = 0; i < total; ++i) masks_[i].store(0ULL, std::memory_order_relaxed);
    } else {
      masks_.reset();
    }
    dedup_skips_.store(0ULL, std::memory_order_relaxed);
  }

  bool active() const noexcept { return masks_ != nullptr && n_ranks_ > 1; }
  int n_ranks() const noexcept { return n_ranks_; }
  int n_layers() const noexcept { return n_layers_; }
  int n_experts() const noexcept { return n_experts_; }

  void set_resident(int rank, int layer, int expert, bool resident) noexcept {
    if (!masks_ || rank < 0 || rank >= n_ranks_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) {
      return;
    }
    const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(expert);
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(rank);
    if (resident) {
      masks_[idx].fetch_or(bit, std::memory_order_release);
    } else {
      masks_[idx].fetch_and(~bit, std::memory_order_release);
    }
  }

  // Returns true iff at least one peer rank != `self_rank` currently holds `(layer, expert)` in VRAM.
  bool peer_holds(int self_rank, int layer, int expert) const noexcept {
    if (!masks_ || n_ranks_ <= 1 || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) {
      return false;
    }
    const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(expert);
    const uint64_t m = masks_[idx].load(std::memory_order_acquire);
    const uint64_t self_bit = (self_rank >= 0 && self_rank < kMaxRanks) ? (uint64_t{1} << static_cast<unsigned>(self_rank)) : 0ULL;
    return (m & ~self_bit) != 0ULL;
  }

  uint64_t resident_mask(int layer, int expert) const noexcept {
    if (!masks_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) return 0ULL;
    const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(expert);
    return masks_[idx].load(std::memory_order_acquire);
  }

  int peer_count(int self_rank, int layer, int expert) const noexcept {
    const uint64_t self_bit = (self_rank >= 0 && self_rank < kMaxRanks) ? (uint64_t{1} << static_cast<unsigned>(self_rank)) : 0ULL;
    uint64_t m = resident_mask(layer, expert) & ~self_bit;
    int cnt = 0;
    while (m) {
      m &= (m - 1ULL);
      ++cnt;
    }
    return cnt;
  }

  void clear_rank(int rank) noexcept {
    if (!masks_ || rank < 0 || rank >= n_ranks_) return;
    const uint64_t keep = ~(uint64_t{1} << static_cast<unsigned>(rank));
    for (size_t i = 0; i < n_items_; ++i) {
      masks_[i].fetch_and(keep, std::memory_order_release);
    }
  }

  void note_dedup_skip() noexcept { dedup_skips_.fetch_add(1ULL, std::memory_order_relaxed); }
  uint64_t dedup_skips() const noexcept { return dedup_skips_.load(std::memory_order_relaxed); }

 private:
  int n_ranks_ = 0;
  int n_layers_ = 0;
  int n_experts_ = 0;
  size_t n_items_ = 0;
  std::unique_ptr<std::atomic<uint64_t>[]> masks_;
  std::atomic<uint64_t> dedup_skips_{0};
};

}  // namespace vx::offload
