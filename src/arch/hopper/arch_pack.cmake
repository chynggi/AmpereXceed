# SPDX-License-Identifier: MIT
# HopperXceed (sm_90a: H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200)
# Native Hopper sm_90a architecture optimization pack:
#   - WGMMA (`wgmma.mma_async.sync.aligned` FP16/FP8/INT8, 128B swizzle, 228 KiB SMEM/SM)
#   - Zero-libcuda dynamic TMA (`cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled")` + `cp.async.bulk.tensor.2d`)
#   - Native Programmatic Dependent Launch (`griddepcontrol` + `CX_PDL_RESTRICT`)
#   - FITQ 2.0 WGMMA INT8 Prefill + HBM3 (3.35 TB/s) PDL Decode
#   - Warp-Specialized FP8 E4M3 WGMMA GEMM, FlashAttention-3 / MLA, and Grouped MoE + 50 MiB L2 Persistence
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")

if(TARGET vxcuda AND CX_HOPPER_CUDA_ARCHS)
  add_library(vxcuda_hopper STATIC
    "${CMAKE_CURRENT_LIST_DIR}/hopper_kernels.cu"
  )
  set_target_properties(vxcuda_hopper PROPERTIES
    CUDA_ARCHITECTURES "${CX_HOPPER_CUDA_ARCHS}"
  )
  target_compile_definitions(vxcuda_hopper PRIVATE VX_HAVE_CUDA=1)
  target_include_directories(vxcuda_hopper BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/src/arch")
  target_include_directories(vxcuda_hopper PUBLIC "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(vxcuda_hopper PUBLIC vxhost CUDA::cudart_static)
  target_link_libraries(vxcuda PUBLIC vxcuda_hopper)
endif()
