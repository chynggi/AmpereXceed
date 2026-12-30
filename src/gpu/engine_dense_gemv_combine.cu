// Separate No-RDC CUDA translation unit for dense GEMV v2 (EpCombine + FITQ EpCombine).
#include "gpu/engine_tu_tables.cuh"
#include "kern/dense_gemv.cuh"
#include "kern/dense_gemv_impl.cuh"
#if defined(CX_ARCH_PACK_HOPPER)
#include "gpu/hopper_q8_gemv_sm90.cuh"
#endif

namespace vx::gpu {
void dense_gemv_combine_init_device_tables() { copy_deq_device_tables_tu(); }
}  // namespace vx::gpu

namespace vx::kern::dense {

void launch_gemv2_ep(int type, const GemvArgs& a, int T, const EpCombine& ep, cudaStream_t st) {
#if defined(CX_ARCH_PACK_HOPPER)
  if (hopper_q8::try_launch_hopper_q8_gemv(type, a, T, ep, st)) return;
#endif
  launch_gemv2_ep_impl<EpCombine>(type, a, T, ep, st);
}

void launch_gemv2_t16_ep(int type, const GemvArgs& a, const EpCombine& ep, cudaStream_t st) {
  launch_gemv2_t16_ep_impl<EpCombine>(type, a, ep, st);
}

}  // namespace vx::kern::dense
