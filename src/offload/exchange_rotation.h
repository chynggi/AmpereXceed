#pragma once
// EXCHANGE_ROTATION: O(1) pinned-staging-buffer <-> RAM-slot pointer rotation (MIT pattern inspired by Strata).
//
// Eliminates host memcpy during exclusive VRAM -> RAM writebacks (`excl_writeback`): D2H DMA lands directly into a
// pinned exchange staging buffer owned by the same tier lifetime; upon DMA completion, ownership of that pinned buffer
// is swapped in O(1) with the target RAM slot's backing buffer pointer, returning the old RAM slot buffer to the
// reusable staging pool with zero host memory copies. On failure or cancellation, `rollback_staging()` returns the
// staging buffer untouched without mutating the RAM slot table.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace vx::offload {

inline bool exchange_rotation_env_on() noexcept {
  const char* v = std::getenv("VX_EXCHANGE_ROTATION");
  return !(v && *v && std::strcmp(v, "0") == 0);
}

struct SlotBuf {
  uint8_t* host = nullptr;
  uint64_t dev = 0;

  bool valid() const noexcept { return host != nullptr; }
  bool operator==(const SlotBuf& o) const noexcept { return host == o.host && dev == o.dev; }
};

class ExchangeRotationTable {
 public:
  void clear() {
    slots_.clear();
    staging_.clear();
    free_staging_.clear();
    in_use_.clear();
    rotations_ = 0;
    rollbacks_ = 0;
    bytes_saved_ = 0;
  }

  void init_classes(size_t n_classes) {
    clear();
    slots_.resize(n_classes);
    staging_.resize(n_classes);
    free_staging_.resize(n_classes);
    in_use_.resize(n_classes);
  }

  void set_class_slots(int cls, std::vector<SlotBuf> bufs) {
    if (cls < 0 || static_cast<size_t>(cls) >= slots_.size()) return;
    slots_[static_cast<size_t>(cls)] = std::move(bufs);
  }

  void set_class_staging(int cls, std::vector<SlotBuf> bufs) {
    if (cls < 0 || static_cast<size_t>(cls) >= staging_.size()) return;
    const size_t c = static_cast<size_t>(cls);
    staging_[c] = std::move(bufs);
    free_staging_[c].clear();
    free_staging_[c].reserve(staging_[c].size());
    in_use_[c].assign(staging_[c].size(), 0u);
    for (int i = static_cast<int>(staging_[c].size()) - 1; i >= 0; --i) {
      free_staging_[c].push_back(i);
    }
  }

  bool empty() const noexcept { return slots_.empty(); }

  SlotBuf slot_buf(int cls, int slot) const noexcept {
    if (cls < 0 || slot < 0 || static_cast<size_t>(cls) >= slots_.size()) return {};
    const auto& v = slots_[static_cast<size_t>(cls)];
    if (static_cast<size_t>(slot) >= v.size()) return {};
    return v[static_cast<size_t>(slot)];
  }

  size_t free_staging_count(int cls) const noexcept {
    if (cls < 0 || static_cast<size_t>(cls) >= free_staging_.size()) return 0;
    return free_staging_[static_cast<size_t>(cls)].size();
  }

  // Acquire a free pinned exchange staging buffer for `cls`. Returns -1 if none available.
  int acquire_staging(int cls, SlotBuf& out_buf) {
    out_buf = {};
    if (cls < 0 || static_cast<size_t>(cls) >= free_staging_.size()) return -1;
    auto& fl = free_staging_[static_cast<size_t>(cls)];
    if (fl.empty()) return -1;
    const int idx = fl.back();
    fl.pop_back();
    in_use_[static_cast<size_t>(cls)][static_cast<size_t>(idx)] = 1u;
    out_buf = staging_[static_cast<size_t>(cls)][static_cast<size_t>(idx)];
    return idx;
  }

  // O(1) pointer rotation on successful DMA completion: swaps the completed staging buffer directly into
  // `slots_[cls][slot]` and returns the previous slot buffer back to the free staging pool (zero memcpy).
  bool commit_rotate(int cls, int slot, int staging_idx, uint64_t bytes = 0) {
    if (cls < 0 || slot < 0 || staging_idx < 0) return false;
    const size_t c = static_cast<size_t>(cls);
    if (c >= slots_.size() || static_cast<size_t>(slot) >= slots_[c].size()) return false;
    if (static_cast<size_t>(staging_idx) >= staging_[c].size() || !in_use_[c][static_cast<size_t>(staging_idx)]) {
      return false;
    }
    std::swap(slots_[c][static_cast<size_t>(slot)], staging_[c][static_cast<size_t>(staging_idx)]);
    in_use_[c][static_cast<size_t>(staging_idx)] = 0u;
    free_staging_[c].push_back(staging_idx);
    ++rotations_;
    bytes_saved_ += bytes;
    return true;
  }

  // Failed/cancelled writeback: return the staging buffer without touching `slots_[cls][slot]`.
  bool rollback_staging(int cls, int staging_idx) {
    if (cls < 0 || staging_idx < 0) return false;
    const size_t c = static_cast<size_t>(cls);
    if (c >= staging_.size() || static_cast<size_t>(staging_idx) >= staging_[c].size()) return false;
    if (!in_use_[c][static_cast<size_t>(staging_idx)]) return false;
    in_use_[c][static_cast<size_t>(staging_idx)] = 0u;
    free_staging_[c].push_back(staging_idx);
    ++rollbacks_;
    return true;
  }

  uint64_t rotations() const noexcept { return rotations_; }
  uint64_t rollbacks() const noexcept { return rollbacks_; }
  uint64_t bytes_saved() const noexcept { return bytes_saved_; }

 private:
  std::vector<std::vector<SlotBuf>> slots_;
  std::vector<std::vector<SlotBuf>> staging_;
  std::vector<std::vector<int>> free_staging_;
  std::vector<std::vector<uint8_t>> in_use_;
  uint64_t rotations_ = 0;
  uint64_t rollbacks_ = 0;
  uint64_t bytes_saved_ = 0;
};

}  // namespace vx::offload
