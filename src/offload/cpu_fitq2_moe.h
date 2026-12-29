#pragma once
// CPU AVX2 + Scalar parity kernels for FITQ 2.0 MoE & Dense inference (`Qwen4Exp` + `DeepSeek-V4.1-Flash`).
//
// Features:
//   - All 15 unified FITQ 2.0 trellis codes (`fq0p5`..`fq6`, 0.50–6.00 bpw) + `plain8` + `exact` (F32/F16/BF16)
//   - Input-major `[K/16, N/16, W]` tile decode + zero-saturation AVX2 int32 dot products (bit-consistent with GPU dp4a)
//   - Block-128 dynamic INT8 activation quantization (`A8`, ties-to-even, 1e-8 floor, [-127, 127])
//   - Exact integer factored-centre epilogue + unconditional FP32 `s_row` + `rot_in`/`rot_out` Sylvester FWHT Hadamard
//   - Mixed-code (`1..3`+ distinct `Fitq2Code`s per layer) routed-expert MoE execution (fused `gate_up` & split `w1`/`w3`,
//     standard SwiGLU & clamped SwiGLU `limit > 0`) for RAM-offloaded cold experts
//   - Host table lookups (`exact` BF16/F16/F32, `int8row`, `packedrow` `fq0p5..fq6`) for Qwen4 PLE & DS41 Engram
//
// Zero CUDA dependencies; compiles cleanly on Linux (GCC 13+) and Windows (MSVC 2022+).
// Per-function AVX2/FMA/F16C target attributes with runtime CPUID selection (no global -mavx512f).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fitq/fitq2_codec.h"
#include "fitq/fitq2_file.h"
#include "offload/cpu_kernels.h"

namespace vx::fitq2::cpu {

// Host-resident view of a FITQ 2.0 matrix (`packed`, `plain8`, or `exact`).
struct CpuMatView {
  StorageKind kind = StorageKind::Unknown;
  Fitq2Code code = Fitq2Code::None;
  ExactDtype exact_dtype = ExactDtype::Unknown;
  int N = 0;  // output rows
  int K = 0;  // input cols
  float unit = 0.0f;
  int rot_in = 1;
  int rot_out = 1;
  int a8_block_size = 128;  // 0 = whole-token K

  const uint32_t* streams = nullptr;  // packed [K/16, N/16, W]
  const uint8_t* u8 = nullptr;        // plain8 [N, K] or exact raw bytes [N, K]
  const float* s_row = nullptr;       // packed/plain8 [N] FP32
  const uint32_t* sig_in = nullptr;   // optional sign_in bitset [ceil(K/32)]
  const uint32_t* sig_out = nullptr;  // optional out_signs bitset [ceil(N/32)]

  bool valid() const {
    if (N <= 0 || K <= 0) return false;
    if (kind == StorageKind::Packed) return code != Fitq2Code::None && streams != nullptr && s_row != nullptr;
    if (kind == StorageKind::Plain8) return u8 != nullptr && s_row != nullptr;
    if (kind == StorageKind::Exact) return u8 != nullptr && exact_dtype != ExactDtype::Unknown;
    return false;
  }

  static CpuMatView from_record(const Fitq2Model& model, const TensorRecord& rec);
};

// Host-resident view of an embedding / PLE / Engram lookup table (`exact`, `int8row`, or `packedrow`).
struct CpuTableView {
  StorageKind kind = StorageKind::Unknown;
  Fitq2Code code = Fitq2Code::None;
  ExactDtype exact_dtype = ExactDtype::Unknown;
  int64_t rows = 0;
  int dim = 0;
  float unit = 0.0f;

  const uint32_t* streams = nullptr;     // packedrow [rows, row_words(dim)]
  const uint8_t* u8 = nullptr;           // int8row [rows, dim] or exact raw bytes [rows, dim]
  const uint16_t* scales_f16 = nullptr;  // int8row/packedrow [rows] IEEE FP16

  bool valid() const {
    if (rows <= 0 || dim <= 0) return false;
    if (kind == StorageKind::PackedRow) return code != Fitq2Code::None && streams != nullptr && scales_f16 != nullptr;
    if (kind == StorageKind::Int8Row) return u8 != nullptr && scales_f16 != nullptr;
    if (kind == StorageKind::Exact) return u8 != nullptr && exact_dtype != ExactDtype::Unknown;
    return false;
  }

  static CpuTableView from_record(const Fitq2Model& model, const TensorRecord& rec);
};

// Host-resident view of one routed MoE expert (supports mixed codes across experts in the same layer).
struct CpuExpertView {
  bool fused_gate_up = true;
  CpuMatView gate_up;  // [2*I, H] when fused_gate_up == true
  CpuMatView gate;     // [I, H]   when fused_gate_up == false
  CpuMatView up;       // [I, H]   when fused_gate_up == false
  CpuMatView down;     // [H, I]

  int hidden_dim() const { return down.N; }
  int inter_dim() const { return down.K; }
  bool valid() const {
    if (!down.valid()) return false;
    return fused_gate_up ? gate_up.valid() : (gate.valid() && up.valid());
  }
};

// Reusable Block-128 dynamic INT8 activation buffer (pre-rotated for a given `(rot_in, sig_in)`).
struct CpuActQuant {
  int M = 0;
  int K = 0;
  int block_size = 128;
  int n_blocks = 0;
  std::vector<int8_t> a;       // [M, K]
  std::vector<float> scale;    // [M, n_blocks]
  std::vector<int32_t> sum_a;  // [M, n_blocks]
};

// In-place normalized Sylvester FWHT over consecutive blocks of `block_size` (power of 2, 1..4096).
void fwht_inplace_f32(float* x, int n, int block_size);

// Forward input rotation: `out[m] = H_{rot_in}(x[m] * diag(sig_in))` in FP32.
void rot_input_f32(const float* x, int M, int K, const uint32_t* sig_in, int rot_in, float* out);

// Inverse output rotation in-place: `y[m] = diag(sig_out) * H_{rot_out}(y[m])` in FP32.
void inv_rot_output_f32(float* y, int M, int N, const uint32_t* sig_out, int rot_out);

// Forward input rotation + normative Block-128 dynamic INT8 quantization (ties-to-even, 1e-8 floor, [-127, 127]).
void rot_and_quantize_a8(const float* x, int M, int K,
                         const uint32_t* sig_in, int rot_in,
                         int manifest_a8_block_size,
                         CpuActQuant& out,
                         vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());

// Fast specialized full 256-value tile decoder (`words[0..W-1]` -> `q_out[0..255]`, unsigned [0..240]).
void decode_tile_256_u8(const uint32_t* words, Fitq2Code code, uint8_t q_out[256]);

// Matrix multiply with pre-rotated & A8-quantized activations (`packed`, `plain8`, or `exact`).
// Applies `rot_out` inverse rotation if `mat.rot_out > 1`.
void linear_a8_f32(const CpuMatView& mat, const CpuActQuant& act, float* y_out,
                   bool add_to_y = false,
                   vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());

// Matrix multiply with exact FP32 activations (rotates input if `mat.rot_in > 1`, unrotates output if `mat.rot_out > 1`).
// Normative default for `rot_in == 1` matrices (FORMAT.md §4).
void linear_exact_f32(const CpuMatView& mat, const float* x, int M, float* y_out,
                      bool add_to_y = false,
                      vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());

// Unified dense linear projection (`use_a8 == true` uses Block-128 A8 when `mat.rot_in > 1` or `force_a8 == true`).
void linear_f32(const CpuMatView& mat, const float* x, int M, float* y_out,
                bool use_a8 = true, bool add_to_y = false, bool force_a8 = false,
                vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());

// Mixed-code routed-expert MoE execution on CPU (supports 1..3+ distinct Fitq2Codes in the same layer).
//   - `topk_ids`: [M * top_k] expert IDs in [0, n_experts)
//   - `topk_weights`: [M * top_k] routing weights
//   - `swiglu_limit`: 0.0f for standard SwiGLU (`silu(g) * u`, Qwen4Exp); > 0.0f for clamped SwiGLU
//     (`g = min(g, limit); u = clamp(u, -limit, +limit); silu(g) * u`, DeepSeek-V4.1-Flash limit=10.0f)
//   - `run_mask`: optional [n_experts] byte mask; when non-null, skips experts where `run_mask[e] == 0`
//     (used in hybrid VRAM+CPU offload so CPU evaluates only RAM-resident cold experts).
void moe_routed_experts_f32(const CpuExpertView* experts, int n_experts,
                            const float* x, int M,
                            const int32_t* topk_ids, const float* topk_weights, int top_k,
                            float* y_out,
                            bool add_to_y = true,
                            float swiglu_limit = 0.0f,
                            const uint8_t* run_mask = nullptr,
                            vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());

// Host table single-row and batched lookups (`exact` F32/F16/BF16, `int8row`, `packedrow` fq0p5..fq6).
void table_lookup_row_f32(const CpuTableView& tbl, int64_t row_idx, float* out_f32,
                          vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());
void table_lookup_row_f16(const CpuTableView& tbl, int64_t row_idx, uint16_t* out_f16,
                          vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());
void table_lookup_rows_f32(const CpuTableView& tbl, const int64_t* row_ids, int count, float* out_f32,
                           vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());
void table_lookup_sharded_row_f32(const CpuTableView* shards, int n_shards, int64_t rows_per_shard,
                                  int64_t global_row, float* out_f32,
                                  vx::offload::cpu::Isa isa = vx::offload::cpu::select_isa());

// IEEE-754 float32 -> float16 round-to-nearest-even helper (host-safe).
uint16_t f32_to_f16_bits(float f);

}  // namespace vx::fitq2::cpu
