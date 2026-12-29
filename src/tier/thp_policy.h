#pragma once
// Linux Transparent Huge Page (THP) advice policy for multi-GB pinned host expert pools.
// Pure C++20 header with zero CUDA runtime dependency (unit-testable on Linux and Windows).
//
// Policy (A1):
//   - NEVER issue MADV_NOHUGEPAGE on pinned S3 / host expert pools (forcing 4 KB pages on
//     multi-GB pinned DMA pools balloons TLB pressure and degrades PCIe/AVX2 throughput).
//   - Respect explicit VX_THP=0 (skip MADV_HUGEPAGE) and VX_THP=1 (issue MADV_HUGEPAGE).
//   - Under auto mode:
//       * When /sys/kernel/mm/transparent_hugepage/enabled is [always] or [never], skip
//         MADV_HUGEPAGE (without calling MADV_NOHUGEPAGE, so [always] retains kernel THP).
//       * When defrag is non-synchronous ([never], [defer], [defer+madvise]), return true
//         and issue MADV_HUGEPAGE.
//       * When defrag is synchronous ([madvise] or [always]), parse /proc/buddyinfo order >= 9
//         (>= 2 MiB contiguous blocks): return true when free_huge_bytes >= bytes, else simply
//         skip MADV_HUGEPAGE (never MADV_NOHUGEPAGE) to avoid direct-compaction stalls.

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace vx::tier {

inline uint64_t parse_buddyinfo_huge_bytes(std::string_view buddyinfo_text,
                                           bool* parsed_any = nullptr) noexcept {
  uint64_t free_huge_bytes = 0;
  bool any = false;
  size_t pos = 0;
  while (pos < buddyinfo_text.size()) {
    size_t eol = buddyinfo_text.find('\n', pos);
    if (eol == std::string_view::npos) eol = buddyinfo_text.size();
    const std::string_view line = buddyinfo_text.substr(pos, eol - pos);
    pos = (eol < buddyinfo_text.size()) ? (eol + 1) : eol;

    const size_t zpos = line.find("zone");
    if (zpos == std::string_view::npos) continue;
    std::istringstream ss(std::string(line.substr(zpos + 4)));
    std::string zone_name;
    if (!(ss >> zone_name)) continue;
    uint64_t count = 0;
    for (int order = 0; ss >> count; ++order) {
      any = true;
      if (order >= 9 && order < 52) {
        const uint64_t blk_bytes = 4096ull << order;
        if (count > (~uint64_t{0} - free_huge_bytes) / blk_bytes) {
          free_huge_bytes = ~uint64_t{0};
        } else {
          free_huge_bytes += count * blk_bytes;
        }
      }
    }
  }
  if (parsed_any) *parsed_any = any;
  return free_huge_bytes;
}

inline bool should_use_madv_hugepage_from_sysfs(uint64_t bytes,
                                                std::string_view env_vx_thp,
                                                std::string_view thp_enabled_line,
                                                std::string_view thp_defrag_line,
                                                std::string_view buddyinfo_text) noexcept {
  if (!env_vx_thp.empty()) {
    if (env_vx_thp.front() == '0') return false;
    if (env_vx_thp.front() == '1') return true;
    if (env_vx_thp != "auto") return true;
  }
  if (thp_enabled_line.find("[always]") != std::string_view::npos ||
      thp_enabled_line.find("[never]") != std::string_view::npos) {
    return false;
  }
  const bool sync_defrag = (thp_defrag_line.find("[madvise]") != std::string_view::npos ||
                            thp_defrag_line.find("[always]") != std::string_view::npos);
  if (!sync_defrag) return true;

  bool parsed_any = false;
  const uint64_t free_huge_bytes = parse_buddyinfo_huge_bytes(buddyinfo_text, &parsed_any);
  if (parsed_any && free_huge_bytes < bytes) return false;
  return true;
}

#if defined(__linux__)
inline bool should_use_madv_hugepage_linux(uint64_t bytes) noexcept {
  const char* env_raw = std::getenv("VX_THP");
  const std::string_view env = (env_raw && *env_raw) ? std::string_view(env_raw) : std::string_view{};
  if (!env.empty()) {
    if (env.front() == '0') return false;
    if (env.front() == '1') return true;
    if (env != "auto") return true;
  }
  std::string thp_enabled;
  {
    std::ifstream thp("/sys/kernel/mm/transparent_hugepage/enabled");
    (void)std::getline(thp, thp_enabled);
  }
  std::string thp_defrag;
  {
    std::ifstream df("/sys/kernel/mm/transparent_hugepage/defrag");
    (void)std::getline(df, thp_defrag);
  }
  std::string buddy_text;
  const bool sync_defrag = (thp_defrag.find("[madvise]") != std::string::npos ||
                            thp_defrag.find("[always]") != std::string::npos);
  if (sync_defrag) {
    std::ifstream bi("/proc/buddyinfo");
    if (bi) {
      std::ostringstream oss;
      oss << bi.rdbuf();
      buddy_text = oss.str();
    }
  }
  return should_use_madv_hugepage_from_sysfs(bytes, env, thp_enabled, thp_defrag, buddy_text);
}
#endif

}  // namespace vx::tier
