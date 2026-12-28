#pragma once
// Native FITQ 2.0 GPU + CPU AVX2 Hybrid Engine for DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`).
//
// Supports:
//   - Full 40-layer CED backbone (4-stream Sinkhorn mHC + MLA wq_a/wq_b/wkv/grouped wo_a/wo_b/attn_sink
//     + Engram L1 & L14 host tables in `packedrow` fq0p5..fq6 / `int8row` / `exact` + CED MoE 384 mixed-code 1..3
//     routed experts with clamped SwiGLU limit=10.0 + sqrtsoftplus router + shared expert)
//   - Hybrid VRAM + CPU AVX2 routed-expert offload for 16-48 GB cards
//   - Auto-detection & inventory of Vision (`vision.*`/`aligner.*`) and DSpark (`mtp.*`) FITQ 2.0 records
//
// Host-only header (zero CUDA runtime includes).

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ds41/vxds_format.h"

namespace vx::serve {
class Backend;
}

namespace vx::ds41 {

struct Ds41Fitq2Config {
  int device = 0;
  int max_requests = 4;
  int max_context = 8192;
  double expert_vram_gb = -1.0;  // < 0: auto-size from free VRAM minus margin
  double vram_margin_gb = 0.5;
  bool exact_mode = false;
};

class Ds41Fitq2Engine {
 public:
  Ds41Fitq2Engine(const ResolvedDs41Paths& rp, const Ds41Fitq2Config& cfg);
  ~Ds41Fitq2Engine();
  Ds41Fitq2Engine(const Ds41Fitq2Engine&) = delete;
  Ds41Fitq2Engine& operator=(const Ds41Fitq2Engine&) = delete;

  int open_slot();
  void close_slot(int slot);
  int position(int slot) const;

  void forward_tokens(int slot, const std::vector<int32_t>& tokens,
                      bool want_last_logits, std::vector<float>* logits_out,
                      int32_t* argmax_out = nullptr);

  int n_vocab() const;
  int n_embd() const;
  int max_slots() const;
  int max_context() const;
  bool has_engram() const;
  bool has_vision() const;
  bool has_dspark() const;
  double expert_residency() const;
  double load_seconds() const;
  std::string load_report() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::unique_ptr<serve::Backend> make_ds41_fitq2_backend(
    const ResolvedDs41Paths& rp,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes);

int run_ds41_fitq2_prefill(const ResolvedDs41Paths& rp,
                           const std::map<std::string, std::string>& opt);

}  // namespace vx::ds41
