#pragma once
// Native FITQ 2.0 GPU + CPU AVX2 Hybrid Engine for Qwen4Exp (`qwen4_exp` / `qwen4_moe`, e.g., Qwen4-35B-A3B).
//
// Supports:
//   - All 40 layers (4-stream HC + Gated DeltaNet + QSA Indexed/Full Attention + 256 mixed-code 1..3 routed experts
//     + shared expert + sharded PLE host tables `exact`/`int8row`/`packedrow` + optional Vision `fq6` & MTP `fq6`)
//   - Hybrid VRAM + CPU AVX2 routed-expert offload for 12-16 GB cards
//   - Direct integration with `vx inspect`, `vx plan`, `vx run`, `vx chat`, `vx serve`, and `vx-prefill`
//
// Host-only header (zero CUDA runtime includes) so both host and CUDA TUs include it cleanly.

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vx::gguf {
class ModelFiles;
}
namespace vx::model {
struct ModelBinding;
}
namespace vx::serve {
class Backend;
}

namespace vx::qwen4_fitq2 {

struct Config {
  int device = 0;
  int max_requests = 4;
  int max_context = 8192;
  double expert_vram_gb = -1.0;  // < 0: auto-size from free VRAM minus margin
  double vram_margin_gb = 0.5;
  bool exact_mode = false;       // true: use exact FP32 activations instead of Block-128 A8
};

class Qwen4Fitq2Engine {
 public:
  Qwen4Fitq2Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Config& cfg);
  ~Qwen4Fitq2Engine();
  Qwen4Fitq2Engine(const Qwen4Fitq2Engine&) = delete;
  Qwen4Fitq2Engine& operator=(const Qwen4Fitq2Engine&) = delete;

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
  bool has_mtp() const;
  bool has_vision() const;
  double expert_residency() const;
  double load_seconds() const;
  std::string load_report() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::unique_ptr<serve::Backend> make_gpu_backend(const gguf::ModelFiles& mf,
                                                 const model::ModelBinding& mb,
                                                 const std::map<std::string, std::string>& opt,
                                                 std::string& notes);

int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt);

int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt);

int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt);

}  // namespace vx::qwen4_fitq2
