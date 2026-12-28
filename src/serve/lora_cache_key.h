#pragma once
// Clean-room Radix prefix cache LoRA version & adapter-state key isolation.
//
// Computes a deterministic 64-bit fingerprint over the active LoRA adapter configuration (ordered adapter names,
// paths, and canonical IEEE-754 scale bits) and tracks a monotonic `lora_version` epoch. Prefix cache entries
// (RadixNode L1/L2/L3 and Scheduler::Cached parked/snapshot entries) store `(lora_version, lora_state_hash)` and
// require an exact match on lookup so hot-swapping or rescaling LoRA adapters can never serve stale KV/GDN prefixes.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "serve/backend.h"

namespace vx::serve {

inline uint64_t compute_lora_state_hash(const std::vector<LoraAdapterState>& adapters) noexcept {
  if (adapters.empty()) return 0ULL;
  uint64_t h = 14695981039346656037ULL;
  auto mix_bytes = [&](const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
  };
  auto mix_u64 = [&](uint64_t v) noexcept { mix_bytes(&v, sizeof(v)); };

  mix_u64(0x56584C4F52414B31ULL);  // "VXLORAK1"
  mix_u64(static_cast<uint64_t>(adapters.size()));
  for (const auto& a : adapters) {
    mix_u64(static_cast<uint64_t>(a.name.size()));
    if (!a.name.empty()) mix_bytes(a.name.data(), a.name.size());
    mix_u64(static_cast<uint64_t>(a.path.size()));
    if (!a.path.empty()) mix_bytes(a.path.data(), a.path.size());
    // Canonicalize -0.0f to +0.0f and NaN to a single quiet-NaN bit pattern.
    float sc = a.scale;
    uint32_t bits = 0;
    if (std::isnan(sc)) {
      bits = 0x7FC00000u;
    } else {
      if (sc == 0.0f) sc = 0.0f;
      std::memcpy(&bits, &sc, sizeof(bits));
    }
    mix_u64(static_cast<uint64_t>(bits));
  }
  return h ? h : 1ULL;
}

struct LoraCacheEpoch {
  uint64_t version = 0;
  uint64_t state_hash = 0;

  // Updates `state_hash` from `adapters`. If the adapter set or any scale changed, increments `version` and returns true.
  bool sync_from(const std::vector<LoraAdapterState>& adapters) noexcept {
    const uint64_t h = compute_lora_state_hash(adapters);
    if (h == state_hash) return false;
    state_hash = h;
    ++version;
    return true;
  }

  bool matches(uint64_t entry_version, uint64_t entry_state_hash) const noexcept {
    return entry_version == version && entry_state_hash == state_hash;
  }
};

}  // namespace vx::serve
