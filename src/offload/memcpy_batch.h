#pragma once
// src/offload/memcpy_batch.h
// CUDA 13.0+ `cudaMemcpyBatchAsync` Batched DMA Wrapper with clean CUDA 12.x fallback,
// contiguous span coalescing, and Windows `cudaHostRegister` device-alias resolution.
//
// Provenance: Batched DMA wrapper and `PreferOverlapWithCompute` / Windows registered-host
// alias resolution pattern inspired by Basalt (`memcpy_batch.hpp`, MIT) and Strata
// (`BATCHED_DMA.md`, MIT); see THIRD_PARTY_NOTICES.md.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace vx::offload {

enum class BatchDirection : uint8_t {
  HostToDevice = 0,
  DeviceToHost = 1,
  DeviceToDevice = 2,
};

struct CopySpan {
  void* dst = nullptr;
  const void* src = nullptr;
  size_t bytes = 0;
};

// Pure-host helper: returns true unless `VX_MEMCPY_BATCH=0` explicitly disables batch submission.
inline bool memcpy_batch_enabled() {
  static const bool enabled = []() {
    const char* s = std::getenv("VX_MEMCPY_BATCH");
    if (!s || !*s) return true;
    return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0 && std::strcmp(s, "false") != 0;
  }();
  return enabled;
}

// Pure-host helper: merges adjacent spans whose destination AND source ranges are strictly contiguous.
// Preserves exact copy order while collapsing multi-slab/multi-expert contiguous runs into fewer DMA ops.
inline size_t coalesce_contiguous_spans(const CopySpan* in, size_t count, std::vector<CopySpan>& out) {
  out.clear();
  if (!in || count == 0) return 0;
  out.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    if (in[i].bytes == 0 || !in[i].dst || !in[i].src) continue;
    if (!out.empty()) {
      CopySpan& prev = out.back();
      const auto prev_dst_end = reinterpret_cast<uintptr_t>(prev.dst) + prev.bytes;
      const auto prev_src_end = reinterpret_cast<uintptr_t>(prev.src) + prev.bytes;
      if (prev_dst_end == reinterpret_cast<uintptr_t>(in[i].dst) &&
          prev_src_end == reinterpret_cast<uintptr_t>(in[i].src)) {
        prev.bytes += in[i].bytes;
        continue;
      }
    }
    out.push_back(in[i]);
  }
  return out.size();
}

// Pure-host testable decision rule for Windows `cudaHostRegister` device-alias resolution
// when `cudaDevAttrCanUseHostPointerForRegisteredMem == 0`.
inline const void* resolve_registered_host_alias_decision(bool can_use_host_ptr_for_reg,
                                                          bool is_host_registered,
                                                          const void* host_ptr,
                                                          const void* device_alias_ptr) noexcept {
  if (!can_use_host_ptr_for_reg && is_host_registered && device_alias_ptr != nullptr) {
    return device_alias_ptr;
  }
  return host_ptr;
}

class MemcpyBatch {
 public:
  void reserve(size_t n) { spans_.reserve(n); }
  void clear() noexcept {
    spans_.clear();
    total_bytes_ = 0;
  }

  void add(void* dst, const void* src, size_t bytes) {
    if (bytes == 0 || !dst || !src) return;
    spans_.push_back(CopySpan{dst, src, bytes});
    total_bytes_ += bytes;
  }

  bool empty() const noexcept { return spans_.empty(); }
  size_t size() const noexcept { return spans_.size(); }
  uint64_t total_bytes() const noexcept { return total_bytes_; }
  const std::vector<CopySpan>& spans() const noexcept { return spans_; }

  size_t coalesce() {
    std::vector<CopySpan> merged;
    const size_t n = coalesce_contiguous_spans(spans_.data(), spans_.size(), merged);
    spans_.swap(merged);
    return n;
  }

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA)
  static bool device_can_use_host_ptr_for_reg(int device) {
    static std::atomic<int> s_attr[64] = {};  // 0=unprobed, 1=yes, -1=no
    if (device < 0) {
      if (cudaGetDevice(&device) != cudaSuccess || device < 0) return true;
    }
    if (device < 64) {
      const int cached = s_attr[device].load(std::memory_order_relaxed);
      if (cached != 0) return cached > 0;
    }
    int can_use = 1;
    if (cudaDeviceGetAttribute(&can_use, cudaDevAttrCanUseHostPointerForRegisteredMem, device) != cudaSuccess) {
      (void)cudaGetLastError();
      can_use = 1;
    }
    if (device < 64) {
      s_attr[device].store(can_use ? 1 : -1, std::memory_order_relaxed);
    }
    return can_use != 0;
  }

  static const void* resolve_host_ptr_for_dma(const void* ptr, int device, bool can_use_host_ptr) {
    if (can_use_host_ptr || ptr == nullptr) return ptr;
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return ptr;
    }
    (void)device;
    return resolve_registered_host_alias_decision(
        /*can_use_host_ptr_for_reg=*/false,
        attr.type == cudaMemoryTypeHost,
        ptr,
        attr.devicePointer);
  }

  static cudaMemcpyKind cuda_kind(BatchDirection dir) noexcept {
    switch (dir) {
      case BatchDirection::HostToDevice: return cudaMemcpyHostToDevice;
      case BatchDirection::DeviceToHost: return cudaMemcpyDeviceToHost;
      case BatchDirection::DeviceToDevice: return cudaMemcpyDeviceToDevice;
    }
    return cudaMemcpyHostToDevice;
  }

  static cudaError_t submit_spans(const CopySpan* raw_spans, size_t raw_count,
                                  BatchDirection dir, cudaStream_t stream, int device = -1) {
    if (!raw_spans || raw_count == 0) return cudaSuccess;

    std::vector<CopySpan> coalesced;
    const size_t n = coalesce_contiguous_spans(raw_spans, raw_count, coalesced);
    if (n == 0) return cudaSuccess;

    if (device < 0) {
      if (cudaGetDevice(&device) != cudaSuccess) device = 0;
    }
    const bool can_use_host_ptr = device_can_use_host_ptr_for_reg(device);
    const cudaMemcpyKind kind = cuda_kind(dir);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    if (n > 1 && memcpy_batch_enabled()) {
      std::vector<void*> dsts(n);
      std::vector<void*> srcs(n);
      std::vector<size_t> sizes(n);
      for (size_t i = 0; i < n; ++i) {
        const void* s_ptr = (dir == BatchDirection::HostToDevice)
                                ? resolve_host_ptr_for_dma(coalesced[i].src, device, can_use_host_ptr)
                                : coalesced[i].src;
        void* d_ptr = (dir == BatchDirection::DeviceToHost)
                          ? const_cast<void*>(resolve_host_ptr_for_dma(coalesced[i].dst, device, can_use_host_ptr))
                          : coalesced[i].dst;
        dsts[i] = d_ptr;
        srcs[i] = const_cast<void*>(s_ptr);
        sizes[i] = coalesced[i].bytes;
      }

      cudaMemcpyAttributes attr{};
      attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
      attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
      if (dir == BatchDirection::HostToDevice) {
        attr.srcLocHint.type = cudaMemLocationTypeHost;
        attr.srcLocHint.id = 0;
        attr.dstLocHint.type = cudaMemLocationTypeDevice;
        attr.dstLocHint.id = device;
      } else if (dir == BatchDirection::DeviceToHost) {
        attr.srcLocHint.type = cudaMemLocationTypeDevice;
        attr.srcLocHint.id = device;
        attr.dstLocHint.type = cudaMemLocationTypeHost;
        attr.dstLocHint.id = 0;
      } else {
        attr.srcLocHint.type = cudaMemLocationTypeDevice;
        attr.srcLocHint.id = device;
        attr.dstLocHint.type = cudaMemLocationTypeDevice;
        attr.dstLocHint.id = device;
      }

      size_t attr_idx = 0;
      size_t fail_idx = 0;
      const cudaError_t berr = cudaMemcpyBatchAsync(
          dsts.data(), srcs.data(), sizes.data(), n, &attr, &attr_idx, 1, &fail_idx, stream);
      if (berr == cudaSuccess) return cudaSuccess;
      if (berr != cudaErrorNotSupported && berr != cudaErrorInvalidValue) {
        return berr;
      }
      (void)cudaGetLastError();
    }
#endif

    // Clean CUDA 12.x (and single-span / fallback) loop over coalesced spans
    for (size_t i = 0; i < n; ++i) {
      const void* s_ptr = (dir == BatchDirection::HostToDevice)
                              ? resolve_host_ptr_for_dma(coalesced[i].src, device, can_use_host_ptr)
                              : coalesced[i].src;
      void* d_ptr = (dir == BatchDirection::DeviceToHost)
                        ? const_cast<void*>(resolve_host_ptr_for_dma(coalesced[i].dst, device, can_use_host_ptr))
                        : coalesced[i].dst;
      const cudaError_t err = cudaMemcpyAsync(d_ptr, s_ptr, coalesced[i].bytes, kind, stream);
      if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
  }

  cudaError_t submit(BatchDirection dir, cudaStream_t stream, int device = -1) const {
    return submit_spans(spans_.data(), spans_.size(), dir, stream, device);
  }
#endif

 private:
  std::vector<CopySpan> spans_;
  uint64_t total_bytes_ = 0;
};

}  // namespace vx::offload
