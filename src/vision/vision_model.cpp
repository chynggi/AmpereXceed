#include "vision/vision_model.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

#include "core/error.h"
#include "core/ggml_types.h"
#include "platform/platform.h"
#include "quant/dequant.h"

namespace vx::vision {

namespace {

std::atomic<CudaVisionForwardFn> g_cuda_vision_fn{nullptr};

// IEEE-754 float32 -> float16 (round-to-nearest-even) for compact host weight storage.
inline uint16_t f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);  // qNaN
    return static_cast<uint16_t>(sign | 0x7C00u);                 // Inf
  }
  const int new_exp = static_cast<int>(exp) - 127 + 15;
  if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - new_exp);
    if ((mant & 0x1000u) != 0 && ((mant & 0x2FFFu) != 0 || (mant & 0x2000u) != 0)) mant += 0x2000u;
    return static_cast<uint16_t>(sign | (mant >> 13));
  }
  const uint32_t round_bit = 0x1000u;
  if ((mant & round_bit) != 0 && ((mant & 0x0FFFu) != 0 || (mant & 0x2000u) != 0)) {
    mant += 0x2000u;
    if (mant & 0x800000u) {
      mant = 0;
      if (new_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp + 1) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13));
}

std::vector<float> load_tensor_f32(const gguf::ModelFiles& mf, std::string_view name, uint64_t expected_elems) {
  const auto* ti = mf.tensor(name);
  if (!ti) fail("vision: missing required tensor '{}'", name);
  if (expected_elems > 0 && ti->n_elems != expected_elems) {
    fail("vision: tensor '{}' has {} elements, expected {}", name, ti->n_elems, expected_elems);
  }
  const uint8_t* raw = mf.tensor_data(*ti);
  std::vector<float> out(static_cast<size_t>(ti->n_elems));
  if (ti->type == static_cast<uint32_t>(GgmlType::F32)) {
    std::memcpy(out.data(), raw, out.size() * sizeof(float));
  } else if (quant::dequant_supported(ti->type)) {
    quant::dequant_row(ti->type, raw, out.data(), static_cast<int64_t>(ti->n_elems));
  } else {
    fail("vision: unsupported GGUF dtype {} on tensor '{}'", ti->type, name);
  }
  return out;
}

std::vector<uint16_t> load_tensor_f16(const gguf::ModelFiles& mf, std::string_view name, uint64_t expected_elems) {
  const auto* ti = mf.tensor(name);
  if (!ti) fail("vision: missing required tensor '{}'", name);
  if (expected_elems > 0 && ti->n_elems != expected_elems) {
    fail("vision: tensor '{}' has {} elements, expected {}", name, ti->n_elems, expected_elems);
  }
  const uint8_t* raw = mf.tensor_data(*ti);
  std::vector<uint16_t> out(static_cast<size_t>(ti->n_elems));
  if (ti->type == static_cast<uint32_t>(GgmlType::F16)) {
    std::memcpy(out.data(), raw, out.size() * sizeof(uint16_t));
    return out;
  }
  std::vector<float> tmp = load_tensor_f32(mf, name, expected_elems);
  for (size_t i = 0; i < tmp.size(); ++i) out[i] = f32_to_f16(tmp[i]);
  return out;
}

int kv_int(const gguf::ModelFiles& mf, std::string_view key, int def_val) {
  const auto* v = mf.kv(key);
  if (!v) return def_val;
  if (v->is_int()) return static_cast<int>(v->as_int());
  return static_cast<int>(v->as_float());
}

float kv_float(const gguf::ModelFiles& mf, std::string_view key, float def_val) {
  const auto* v = mf.kv(key);
  if (!v) return def_val;
  return static_cast<float>(v->as_float());
}

bool kv_bool(const gguf::ModelFiles& mf, std::string_view key, bool def_val) {
  const auto* v = mf.kv(key);
  if (!v) return def_val;
  return v->as_int() != 0;
}

inline float gelu_pytorch_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float gelu_erf(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

void parallel_for_rows(int n_rows, const std::function<void(int, int)>& fn) {
  if (n_rows <= 0) return;
  const unsigned hw = std::thread::hardware_concurrency();
  const int nt = std::clamp(static_cast<int>(hw > 0 ? hw : 4u), 1, std::min(16, n_rows));
  if (nt <= 1 || n_rows < 8) {
    fn(0, n_rows);
    return;
  }
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(nt - 1));
  const int step = (n_rows + nt - 1) / nt;
  for (int t = 1; t < nt; ++t) {
    const int r0 = t * step;
    const int r1 = std::min(n_rows, r0 + step);
    if (r0 < r1) ths.emplace_back([&, r0, r1] { fn(r0, r1); });
  }
  fn(0, std::min(n_rows, step));
  for (auto& th : ths) th.join();
}

void cpu_linear_f16w(const float* x, const uint16_t* w_f16, const float* bias,
                     int N, int K, int M, float* y) {
  // Pre-unpack W_f16 to FP32 once per layer matmul so all N rows stream smoothly through L2/AVX.
  std::vector<float> wf(static_cast<size_t>(M) * static_cast<size_t>(K));
  for (size_t i = 0; i < wf.size(); ++i) wf[i] = quant::f16_to_f32(w_f16[i]);
  parallel_for_rows(N, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(K);
      float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(M);
      for (int m = 0; m < M; ++m) {
        const float* wm = wf.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        int k = 0;
        for (; k + 3 < K; k += 4) {
          acc0 += xr[k + 0] * wm[k + 0];
          acc1 += xr[k + 1] * wm[k + 1];
          acc2 += xr[k + 2] * wm[k + 2];
          acc3 += xr[k + 3] * wm[k + 3];
        }
        float sum = (acc0 + acc1) + (acc2 + acc3);
        for (; k < K; ++k) sum += xr[k] * wm[k];
        yr[m] = sum + (bias ? bias[m] : 0.f);
      }
    }
  });
}

void cpu_layernorm(const float* x, const float* w, const float* b,
                   int N, int H, float eps, float* y) {
  parallel_for_rows(N, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);
      float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(H);
      double mean = 0.0;
      for (int i = 0; i < H; ++i) mean += static_cast<double>(xr[i]);
      mean /= static_cast<double>(H);
      double var = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(xr[i]) - mean;
        var += d * d;
      }
      var /= static_cast<double>(H);
      const float inv = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
      const float mf = static_cast<float>(mean);
      for (int i = 0; i < H; ++i) {
        yr[i] = (xr[i] - mf) * inv * w[i] + b[i];
      }
    }
  });
}

int64_t resolve_max_pixels(int64_t override_val, int64_t default_val, int64_t min_pixels, bool explicit_default) {
  const int64_t lo = std::clamp<int64_t>(min_pixels, 256, 65536);
  int64_t mp = override_val > 0 ? override_val : default_val;
  if (override_val <= 0 && !explicit_default) {
    if (const auto env = platform::env_utf8("VX_VISION_MAX_PIXELS"); env && !env->empty()) {
      const long long v = std::atoll(env->c_str());
      if (v >= 65536 && v <= 16777216) mp = static_cast<int64_t>(v);
    }
  }
  return std::clamp<int64_t>(mp, lo, 16777216);
}

}  // namespace

void register_cuda_vision_forward(CudaVisionForwardFn fn) {
  g_cuda_vision_fn.store(fn, std::memory_order_release);
}

CudaVisionForwardFn get_cuda_vision_forward() {
  return g_cuda_vision_fn.load(std::memory_order_acquire);
}

MropeSchedule compute_mrope_schedule(int32_t seq_len,
                                     const std::vector<VisionSpan>& spans,
                                     int32_t start_kv_pos,
                                     int32_t start_rope_pos) {
  MropeSchedule out;
  if (seq_len < 0) fail("vision: negative seq_len {}", seq_len);
  out.pos3d.resize(static_cast<size_t>(seq_len) * 3u);
  out.has_vision = !spans.empty();

  // Sort span indices by token_offset and validate bounds & non-overlap.
  std::vector<size_t> order(spans.size());
  for (size_t i = 0; i < spans.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return spans[a].token_offset < spans[b].token_offset;
  });

  int32_t cur_tok = 0;
  int32_t cur_pos = start_rope_pos;

  for (size_t idx : order) {
    const auto& sp = spans[idx];
    if (sp.token_offset < cur_tok || sp.n_tokens < 0 || sp.token_offset + sp.n_tokens > seq_len) {
      fail("vision: invalid or overlapping vision span offset={} n_tokens={} seq_len={}",
           sp.token_offset, sp.n_tokens, seq_len);
    }
    // Text prefix before this visual span
    while (cur_tok < sp.token_offset) {
      out.pos3d[static_cast<size_t>(cur_tok) * 3u + 0] = cur_pos;
      out.pos3d[static_cast<size_t>(cur_tok) * 3u + 1] = cur_pos;
      out.pos3d[static_cast<size_t>(cur_tok) * 3u + 2] = cur_pos;
      ++cur_tok;
      ++cur_pos;
    }
    const int32_t ms = std::max(1, sp.merge_size);
    const int32_t lt = std::max(1, sp.grid_t);
    const int32_t lh = sp.grid_h / ms;
    const int32_t lw = sp.grid_w / ms;
    if (lh <= 0 || lw <= 0 || lt * lh * lw != sp.n_tokens) {
      fail("vision: span grid {}x{}x{} / merge {} does not match n_tokens {}",
           sp.grid_t, sp.grid_h, sp.grid_w, ms, sp.n_tokens);
    }
    int32_t max_coord = cur_pos;
    for (int32_t t = 0; t < lt; ++t) {
      for (int32_t h = 0; h < lh; ++h) {
        for (int32_t w = 0; w < lw; ++w) {
          const int32_t pt = cur_pos + t;
          const int32_t ph = cur_pos + h;
          const int32_t pw = cur_pos + w;
          out.pos3d[static_cast<size_t>(cur_tok) * 3u + 0] = pt;
          out.pos3d[static_cast<size_t>(cur_tok) * 3u + 1] = ph;
          out.pos3d[static_cast<size_t>(cur_tok) * 3u + 2] = pw;
          max_coord = std::max({max_coord, pt, ph, pw});
          ++cur_tok;
        }
      }
    }
    cur_pos = max_coord + 1;
  }

  // Remaining text tokens after the last visual span
  while (cur_tok < seq_len) {
    out.pos3d[static_cast<size_t>(cur_tok) * 3u + 0] = cur_pos;
    out.pos3d[static_cast<size_t>(cur_tok) * 3u + 1] = cur_pos;
    out.pos3d[static_cast<size_t>(cur_tok) * 3u + 2] = cur_pos;
    ++cur_tok;
    ++cur_pos;
  }

  out.next_rope_pos = cur_pos;
  out.mrope_delta = cur_pos - (start_kv_pos + seq_len);
  return out;
}

std::string build_vision_cache_key(const std::vector<VisionSpan>& spans) {
  if (spans.empty()) return {};
  std::string key;
  for (const auto& sp : spans) {
    key += std::format("{}:{}:{}:{}:{}:{};",
                       sp.token_offset, sp.n_tokens, sp.grid_t, sp.grid_h, sp.grid_w,
                       sp.digest_hex.empty() ? "nodigest" : sp.digest_hex);
  }
  return key;
}

bool has_vision_tensors(const gguf::ModelFiles& mf) {
  return mf.tensor("v.patch_embd.weight") != nullptr &&
         mf.tensor("mm.0.weight") != nullptr &&
         mf.tensor("mm.2.weight") != nullptr;
}

VisionConfig parse_vision_config(const gguf::ModelFiles& mf) {
  if (!has_vision_tensors(mf)) {
    fail("vision: GGUF does not contain vision encoder tensors (v.patch_embd.weight / mm.0.weight / mm.2.weight)");
  }
  VisionConfig cfg;
  if (const auto* pt = mf.kv("clip.projector_type")) cfg.projector_type = pt->as_string();
  cfg.n_layer = kv_int(mf, "clip.vision.block_count", 27);
  cfg.hidden_size = kv_int(mf, "clip.vision.embedding_length", 1152);
  cfg.n_head = kv_int(mf, "clip.vision.attention.head_count", 16);
  cfg.intermediate_size = kv_int(mf, "clip.vision.feed_forward_length", 4304);
  cfg.projection_dim = kv_int(mf, "clip.vision.projection_dim", 2048);
  cfg.patch_size = kv_int(mf, "clip.vision.patch_size", 16);
  cfg.spatial_merge_size = kv_int(mf, "clip.vision.spatial_merge_size", 2);
  cfg.default_image_size = kv_int(mf, "clip.vision.image_size", 768);
  cfg.ln_eps = kv_float(mf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
  cfg.use_gelu = kv_bool(mf, "clip.use_gelu", true);

  if (const auto* mean_v = mf.kv("clip.vision.image_mean"); mean_v && mean_v->floats.size() >= 3) {
    for (int c = 0; c < 3; ++c) cfg.image_mean[c] = static_cast<float>(mean_v->floats[static_cast<size_t>(c)]);
  }
  if (const auto* std_v = mf.kv("clip.vision.image_std"); std_v && std_v->floats.size() >= 3) {
    for (int c = 0; c < 3; ++c) cfg.image_std[c] = static_cast<float>(std_v->floats[static_cast<size_t>(c)]);
  }
  if (const auto* ds_v = mf.kv("clip.vision.is_deepstack_layers"); ds_v && !ds_v->ints.empty()) {
    cfg.deepstack_layers.resize(ds_v->ints.size());
    for (size_t i = 0; i < ds_v->ints.size(); ++i) cfg.deepstack_layers[i] = (ds_v->ints[i] != 0);
  }

  if (cfg.n_layer <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.projection_dim <= 0 ||
      cfg.n_head <= 0 || (cfg.hidden_size % cfg.n_head) != 0 || cfg.patch_size <= 0 || cfg.spatial_merge_size <= 0) {
    fail("vision: invalid ViT config (layers={}, hidden={}, intermediate={}, proj={}, heads={}, patch={}, merge={})",
         cfg.n_layer, cfg.hidden_size, cfg.intermediate_size, cfg.projection_dim, cfg.n_head, cfg.patch_size,
         cfg.spatial_merge_size);
  }
  cfg.d_head = cfg.hidden_size / cfg.n_head;
  if ((cfg.d_head % 4) != 0) {
    fail("vision: d_head {} must be divisible by 4 for 2D Vision RoPE", cfg.d_head);
  }

  const auto* pos_ti = mf.tensor("v.position_embd.weight");
  if (!pos_ti || pos_ti->shape.size() < 2) fail("vision: missing v.position_embd.weight");
  if (pos_ti->shape[1] == 0 || pos_ti->shape[1] > (1ull << 24)) {
    fail("vision: invalid v.position_embd.weight count {}", pos_ti->shape[1]);
  }
  cfg.num_position_embeddings = static_cast<int>(pos_ti->shape[1]);
  const int grid_side = static_cast<int>(std::llround(std::sqrt(static_cast<double>(cfg.num_position_embeddings))));
  if (grid_side <= 0 || grid_side * grid_side != cfg.num_position_embeddings) {
    fail("vision: v.position_embd.weight count {} is not a positive perfect square", cfg.num_position_embeddings);
  }

  cfg.has_temporal_patch = (mf.tensor("v.patch_embd.weight.1") != nullptr);
  cfg.has_post_ln = (mf.tensor("v.post_ln.weight") != nullptr);

  const auto all = mf.tensors();
  cfg.n_tensors = static_cast<int>(all.size());
  uint64_t total_b = 0;
  for (const auto* ti : all) {
    if (ti->name.starts_with("v.") || ti->name.starts_with("mm.")) total_b += ti->nbytes;
  }
  cfg.total_weight_bytes = total_b;
  return cfg;
}

std::string discover_mmproj_path(const std::string& model_path, const std::string& explicit_mmproj) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!explicit_mmproj.empty()) {
    const fs::path p = platform::utf8_path(explicit_mmproj);
    if (!fs::is_regular_file(p, ec)) fail("vision: --mmproj file not found: '{}'", explicit_mmproj);
    return platform::path_to_utf8(p);
  }
  if (const auto env = platform::env_utf8("VX_MMPROJ"); env && !env->empty()) {
    if (*env == "0" || *env == "off" || *env == "none") return {};
    const fs::path p = platform::utf8_path(*env);
    if (!fs::is_regular_file(p, ec)) fail("vision: VX_MMPROJ file not found: '{}'", *env);
    return platform::path_to_utf8(p);
  }
  if (model_path.empty()) return {};
  const fs::path mp = platform::utf8_path(model_path);
  const fs::path dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
  if (dir.empty() || !fs::is_directory(dir, ec)) return {};

  for (const char* preferred : {"mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-F32.gguf",
                                "mmproj-f16.gguf", "mmproj-bf16.gguf", "mmproj-f32.gguf"}) {
    const fs::path cand = dir / preferred;
    if (fs::is_regular_file(cand, ec)) return platform::path_to_utf8(cand);
  }
  std::vector<fs::path> found;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    std::string fn = platform::path_to_utf8(entry.path().filename());
    std::string lo = fn;
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lo.starts_with("mmproj") && lo.ends_with(".gguf")) found.push_back(entry.path());
  }
  if (found.empty()) return {};
  std::sort(found.begin(), found.end());
  return platform::path_to_utf8(found.front());
}

std::string format_vision_summary(const VisionConfig& cfg, const std::string& source_path) {
  return std::format(
      "vision: {} ({}L ViT, H={}, heads={}, d_head={}, ff={}, patch={}, merge={}x{}, out={}, {:.1f} MB{})",
      cfg.projector_type.empty() ? "qwen3vl_merger" : cfg.projector_type,
      cfg.n_layer, cfg.hidden_size, cfg.n_head, cfg.d_head, cfg.intermediate_size,
      cfg.patch_size, cfg.spatial_merge_size, cfg.spatial_merge_size, cfg.projection_dim,
      static_cast<double>(cfg.total_weight_bytes) / 1e6,
      source_path.empty() ? "" : std::format(", {}", source_path));
}

std::shared_ptr<VisionEncoder> VisionEncoder::load_file(const std::string& mmproj_path, int expected_llm_hidden) {
  const auto mf = gguf::ModelFiles::open(platform::utf8_path(mmproj_path));
  return load(mf, mmproj_path, expected_llm_hidden);
}

std::shared_ptr<VisionEncoder> VisionEncoder::load(const gguf::ModelFiles& mf,
                                                   const std::string& source_path,
                                                   int expected_llm_hidden) {
  auto enc = std::make_shared<VisionEncoder>();
  enc->cfg_ = parse_vision_config(mf);
  enc->source_path_ = source_path;
  if (const auto env = platform::env_utf8("VX_VISION_CACHE_ENTRIES"); env && !env->empty()) {
    char* end = nullptr;
    const long long v = std::strtoll(env->c_str(), &end, 10);
    if (end != env->c_str() && *end == '\0') {
      enc->cache_cap_ = static_cast<size_t>(std::clamp<long long>(v, 0, 256));
    }
  }
  const auto& c = enc->cfg_;

  if (expected_llm_hidden > 0 && c.projection_dim != expected_llm_hidden) {
    fail("vision: mmproj projection_dim={} does not match text model hidden_size={}",
         c.projection_dim, expected_llm_hidden);
  }
  for (bool ds : c.deepstack_layers) {
    if (ds) {
      std::fprintf(stderr, "vx: note: mmproj advertises deepstack layers; using primary merged visual embeddings\n");
      break;
    }
  }

  const uint64_t H = static_cast<uint64_t>(c.hidden_size);
  const uint64_t FF = static_cast<uint64_t>(c.intermediate_size);
  const uint64_t P = static_cast<uint64_t>(c.patch_size);
  const uint64_t pdim = 3ull * P * P;
  const uint64_t mdim = H * static_cast<uint64_t>(c.spatial_merge_size * c.spatial_merge_size);
  const uint64_t odim = static_cast<uint64_t>(c.projection_dim);

  // Patch Conv3D weights: for still images (temporal_patch_size=2 with identical frames),
  // W_still = W0 + W1 pre-summed in FP32 and stored in FP16 for fast GEMM.
  std::vector<float> pw0 = load_tensor_f32(mf, "v.patch_embd.weight", H * pdim);
  if (c.has_temporal_patch) {
    std::vector<float> pw1 = load_tensor_f32(mf, "v.patch_embd.weight.1", H * pdim);
    for (size_t i = 0; i < pw0.size(); ++i) pw0[i] += pw1[i];
  }
  enc->patch_w_.resize(pw0.size());
  for (size_t i = 0; i < pw0.size(); ++i) enc->patch_w_[i] = f32_to_f16(pw0[i]);
  enc->patch_b_ = mf.tensor("v.patch_embd.bias")
                      ? load_tensor_f32(mf, "v.patch_embd.bias", H)
                      : std::vector<float>(H, 0.f);
  enc->pos_embd_ = load_tensor_f32(mf, "v.position_embd.weight",
                                   static_cast<uint64_t>(c.num_position_embeddings) * H);

  enc->layers_.resize(static_cast<size_t>(c.n_layer));
  for (int l = 0; l < c.n_layer; ++l) {
    auto& lw = enc->layers_[static_cast<size_t>(l)];
    const std::string pfx = std::format("v.blk.{}.", l);
    lw.ln1_w = load_tensor_f32(mf, pfx + "ln1.weight", H);
    lw.ln1_b = load_tensor_f32(mf, pfx + "ln1.bias", H);
    lw.qkv_w = load_tensor_f16(mf, pfx + "attn_qkv.weight", 3ull * H * H);
    lw.qkv_b = load_tensor_f32(mf, pfx + "attn_qkv.bias", 3ull * H);
    lw.out_w = load_tensor_f16(mf, pfx + "attn_out.weight", H * H);
    lw.out_b = load_tensor_f32(mf, pfx + "attn_out.bias", H);
    lw.ln2_w = load_tensor_f32(mf, pfx + "ln2.weight", H);
    lw.ln2_b = load_tensor_f32(mf, pfx + "ln2.bias", H);
    lw.up_w = load_tensor_f16(mf, pfx + "ffn_up.weight", FF * H);
    lw.up_b = load_tensor_f32(mf, pfx + "ffn_up.bias", FF);
    lw.dn_w = load_tensor_f16(mf, pfx + "ffn_down.weight", H * FF);
    lw.dn_b = load_tensor_f32(mf, pfx + "ffn_down.bias", H);
  }

  if (c.has_post_ln) {
    enc->post_ln_w_ = load_tensor_f32(mf, "v.post_ln.weight", H);
    enc->post_ln_b_ = load_tensor_f32(mf, "v.post_ln.bias", H);
  }
  enc->mm0_w_ = load_tensor_f16(mf, "mm.0.weight", mdim * mdim);
  enc->mm0_b_ = load_tensor_f32(mf, "mm.0.bias", mdim);
  enc->mm2_w_ = load_tensor_f16(mf, "mm.2.weight", odim * mdim);
  enc->mm2_b_ = load_tensor_f32(mf, "mm.2.bias", odim);

  return enc;
}

std::vector<float> VisionEncoder::interpolate_pos_embed(int gh, int gw) const {
  const int H = cfg_.hidden_size;
  const int m = cfg_.spatial_merge_size;
  const int S = static_cast<int>(std::llround(std::sqrt(static_cast<double>(cfg_.num_position_embeddings))));
  const int n_patches = gh * gw;
  std::vector<float> out(static_cast<size_t>(n_patches) * static_cast<size_t>(H));

  int p = 0;
  for (int by = 0; by < gh / m; ++by) {
    for (int bx = 0; bx < gw / m; ++bx) {
      for (int dy = 0; dy < m; ++dy) {
        for (int dx = 0; dx < m; ++dx) {
          const int row = by * m + dy;
          const int col = bx * m + dx;
          // Exact align_corners=true bilinear interpolation matching HuggingFace fast_pos_embed_interpolate
          const double fy = (gh > 1) ? static_cast<double>(row) * static_cast<double>(S - 1) / static_cast<double>(gh - 1) : 0.0;
          const double fx = (gw > 1) ? static_cast<double>(col) * static_cast<double>(S - 1) / static_cast<double>(gw - 1) : 0.0;
          const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, S - 1);
          const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, S - 1);
          const int y1 = std::min(y0 + 1, S - 1);
          const int x1 = std::min(x0 + 1, S - 1);
          const float wy1 = static_cast<float>(fy - static_cast<double>(y0));
          const float wx1 = static_cast<float>(fx - static_cast<double>(x0));
          const float wy0 = 1.0f - wy1;
          const float wx0 = 1.0f - wx1;
          const float w00 = wy0 * wx0;
          const float w01 = wy0 * wx1;
          const float w10 = wy1 * wx0;
          const float w11 = wy1 * wx1;

          const float* p00 = pos_embd_.data() + static_cast<size_t>(y0 * S + x0) * static_cast<size_t>(H);
          const float* p01 = pos_embd_.data() + static_cast<size_t>(y0 * S + x1) * static_cast<size_t>(H);
          const float* p10 = pos_embd_.data() + static_cast<size_t>(y1 * S + x0) * static_cast<size_t>(H);
          const float* p11 = pos_embd_.data() + static_cast<size_t>(y1 * S + x1) * static_cast<size_t>(H);
          float* dst = out.data() + static_cast<size_t>(p) * static_cast<size_t>(H);
          for (int i = 0; i < H; ++i) {
            dst[i] = w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
          }
          ++p;
        }
      }
    }
  }
  return out;
}

void VisionEncoder::build_vision_rope_2d(int gh, int gw,
                                         std::vector<float>& cos_out,
                                         std::vector<float>& sin_out) const {
  const int m = cfg_.spatial_merge_size;
  const int half = cfg_.d_head / 2;   // 36
  const int quarter = half / 2;       // 18
  const int n_patches = gh * gw;
  std::vector<double> inv_freq(static_cast<size_t>(quarter));
  for (int k = 0; k < quarter; ++k) {
    inv_freq[static_cast<size_t>(k)] = 1.0 / std::pow(10000.0, static_cast<double>(2 * k) / static_cast<double>(half));
  }

  cos_out.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(half));
  sin_out.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(half));

  int p = 0;
  for (int by = 0; by < gh / m; ++by) {
    for (int bx = 0; bx < gw / m; ++bx) {
      for (int dy = 0; dy < m; ++dy) {
        for (int dx = 0; dx < m; ++dx) {
          const double row = static_cast<double>(by * m + dy);
          const double col = static_cast<double>(bx * m + dx);
          float* c = cos_out.data() + static_cast<size_t>(p) * static_cast<size_t>(half);
          float* s = sin_out.data() + static_cast<size_t>(p) * static_cast<size_t>(half);
          for (int k = 0; k < quarter; ++k) {
            const double ah = row * inv_freq[static_cast<size_t>(k)];
            const double aw = col * inv_freq[static_cast<size_t>(k)];
            c[k] = static_cast<float>(std::cos(ah));
            s[k] = static_cast<float>(std::sin(ah));
            c[quarter + k] = static_cast<float>(std::cos(aw));
            s[quarter + k] = static_cast<float>(std::sin(aw));
          }
          ++p;
        }
      }
    }
  }
}

void VisionEncoder::forward_cpu(const float* patches,
                                const float* pos_emb,
                                const float* rope_cos,
                                const float* rope_sin,
                                int n_patches,
                                int n_merged,
                                float* out_embeds) const {
  const int H = cfg_.hidden_size;
  const int NH = cfg_.n_head;
  const int DH = cfg_.d_head;
  const int half = DH / 2;
  const int FF = cfg_.intermediate_size;
  const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
  const int mdim = H * cfg_.spatial_merge_size * cfg_.spatial_merge_size;
  const int odim = cfg_.projection_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(DH));

  std::vector<float> x(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> norm(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> qkv(static_cast<size_t>(n_patches) * static_cast<size_t>(3 * H));
  std::vector<float> attn_out(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> proj(static_cast<size_t>(n_patches) * static_cast<size_t>(H));
  std::vector<float> ffn_h(static_cast<size_t>(n_patches) * static_cast<size_t>(FF));

  // Patch embed + learned 2D position embedding
  cpu_linear_f16w(patches, patch_w_.data(), patch_b_.data(), n_patches, pdim, H, x.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += pos_emb[i];

  // 27 ViT layers
  for (int l = 0; l < cfg_.n_layer; ++l) {
    const auto& lw = layers_[static_cast<size_t>(l)];

    // LN1 + QKV
    cpu_layernorm(x.data(), lw.ln1_w.data(), lw.ln1_b.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_f16w(norm.data(), lw.qkv_w.data(), lw.qkv_b.data(), n_patches, H, 3 * H, qkv.data());

    // Apply 2D Vision RoPE in-place to Q and K (contiguous [Q(H) | K(H) | V(H)] per patch)
    parallel_for_rows(n_patches, [&](int r0, int r1) {
      for (int p = r0; p < r1; ++p) {
        float* qp = qkv.data() + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
        float* kp = qp + H;
        const float* cp = rope_cos + static_cast<size_t>(p) * static_cast<size_t>(half);
        const float* sp = rope_sin + static_cast<size_t>(p) * static_cast<size_t>(half);
        for (int h = 0; h < NH; ++h) {
          float* qh = qp + h * DH;
          float* kh = kp + h * DH;
          for (int i = 0; i < half; ++i) {
            const float c = cp[i], s = sp[i];
            const float q1 = qh[i], q2 = qh[i + half];
            qh[i] = q1 * c - q2 * s;
            qh[i + half] = q2 * c + q1 * s;
            const float k1 = kh[i], k2 = kh[i + half];
            kh[i] = k1 * c - k2 * s;
            kh[i + half] = k2 * c + k1 * s;
          }
        }
      }
    });

    // Full bidirectional multi-head self-attention (online softmax per query)
    parallel_for_rows(n_patches, [&](int r0, int r1) {
      std::vector<float> scores(static_cast<size_t>(n_patches));
      for (int qi = r0; qi < r1; ++qi) {
        const float* qrow = qkv.data() + static_cast<size_t>(qi) * static_cast<size_t>(3 * H);
        float* orow = attn_out.data() + static_cast<size_t>(qi) * static_cast<size_t>(H);
        for (int h = 0; h < NH; ++h) {
          const float* qh = qrow + h * DH;
          float max_s = -std::numeric_limits<float>::infinity();
          for (int kj = 0; kj < n_patches; ++kj) {
            const float* kh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + H + h * DH;
            float dot = 0.f;
            for (int d = 0; d < DH; ++d) dot += qh[d] * kh[d];
            dot *= scale;
            scores[static_cast<size_t>(kj)] = dot;
            if (dot > max_s) max_s = dot;
          }
          double sum_e = 0.0;
          for (int kj = 0; kj < n_patches; ++kj) {
            const float e = std::exp(scores[static_cast<size_t>(kj)] - max_s);
            scores[static_cast<size_t>(kj)] = e;
            sum_e += static_cast<double>(e);
          }
          const float inv_e = static_cast<float>(1.0 / sum_e);
          float* oh = orow + h * DH;
          std::memset(oh, 0, static_cast<size_t>(DH) * sizeof(float));
          for (int kj = 0; kj < n_patches; ++kj) {
            const float p = scores[static_cast<size_t>(kj)] * inv_e;
            const float* vh = qkv.data() + static_cast<size_t>(kj) * static_cast<size_t>(3 * H) + 2 * H + h * DH;
            for (int d = 0; d < DH; ++d) oh[d] += p * vh[d];
          }
        }
      }
    });

    // O projection + residual 1
    cpu_linear_f16w(attn_out.data(), lw.out_w.data(), lw.out_b.data(), n_patches, H, H, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

    // LN2 + FFN (gelu_pytorch_tanh) + residual 2
    cpu_layernorm(x.data(), lw.ln2_w.data(), lw.ln2_b.data(), n_patches, H, cfg_.ln_eps, norm.data());
    cpu_linear_f16w(norm.data(), lw.up_w.data(), lw.up_b.data(), n_patches, H, FF, ffn_h.data());
    if (cfg_.use_gelu) {
      for (float& v : ffn_h) v = gelu_pytorch_tanh(v);
    } else {
      for (float& v : ffn_h) v = gelu_erf(v);
    }
    cpu_linear_f16w(ffn_h.data(), lw.dn_w.data(), lw.dn_b.data(), n_patches, FF, H, proj.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
  }

  // Post LayerNorm (applied per patch before 2x2 spatial merge)
  if (cfg_.has_post_ln) {
    cpu_layernorm(x.data(), post_ln_w_.data(), post_ln_b_.data(), n_patches, H, cfg_.ln_eps, norm.data());
    x.swap(norm);
  }

  // Spatial 2x2 patch merger: x is already in spatial-merge order so reshaping [n_patches, H] -> [n_merged, mdim]
  // directly concatenates each 2x2 block. mm.0 -> GELU -> mm.2 -> out_embeds [n_merged, projection_dim].
  std::vector<float> mm_h(static_cast<size_t>(n_merged) * static_cast<size_t>(mdim));
  cpu_linear_f16w(x.data(), mm0_w_.data(), mm0_b_.data(), n_merged, mdim, mdim, mm_h.data());
  for (float& v : mm_h) v = gelu_erf(v);
  cpu_linear_f16w(mm_h.data(), mm2_w_.data(), mm2_b_.data(), n_merged, mdim, odim, out_embeds);
}

VisionCacheStats VisionEncoder::cache_stats() const {
  std::lock_guard lk(cache_mu_);
  return VisionCacheStats{cache_hits_, cache_misses_, cache_lru_.size(), cache_cap_};
}

void VisionEncoder::clear_cache() const {
  std::lock_guard lk(cache_mu_);
  cache_map_.clear();
  cache_lru_.clear();
}

bool VisionEncoder::cache_lookup(const std::string& key, VisionSpan& out) const {
  if (cache_cap_ == 0) return false;
  std::lock_guard lk(cache_mu_);
  const auto it = cache_map_.find(key);
  if (it == cache_map_.end()) {
    ++cache_misses_;
    return false;
  }
  cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
  out = it->second->span;
  out.token_offset = 0;
  ++cache_hits_;
  return true;
}

void VisionEncoder::cache_store(const std::string& key, const VisionSpan& span) const {
  if (cache_cap_ == 0) return;
  std::lock_guard lk(cache_mu_);
  const auto it = cache_map_.find(key);
  if (it != cache_map_.end()) {
    it->second->span = span;
    it->second->span.token_offset = 0;
    cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
    return;
  }
  while (cache_lru_.size() >= cache_cap_) {
    cache_map_.erase(cache_lru_.back().key);
    cache_lru_.pop_back();
  }
  VisionSpan stored = span;
  stored.token_offset = 0;
  cache_lru_.push_front(CacheEntry{key, std::move(stored)});
  cache_map_.emplace(cache_lru_.front().key, cache_lru_.begin());
}

VisionSpan VisionEncoder::encode_image_impl(const RgbImage& img,
                                            const std::string& digest_hex,
                                            int64_t max_px,
                                            int cuda_device,
                                            bool* ran_cuda_out) const {
  const int factor = cfg_.patch_size * cfg_.spatial_merge_size;
  const auto [rh, rw] = smart_resize(img.height, img.width, factor, cfg_.min_pixels, max_px);
  const RgbImage resized = resize_bicubic_rgb(img, rw, rh);
  const PatchBatch pb = extract_spatial_merge_patches(
      resized, cfg_.patch_size, cfg_.spatial_merge_size, cfg_.image_mean, cfg_.image_std);

  const int n_patches = pb.grid_h * pb.grid_w;
  const int merge_unit = cfg_.spatial_merge_size * cfg_.spatial_merge_size;
  const int n_merged = n_patches / merge_unit;

  const std::vector<float> pos_emb = interpolate_pos_embed(pb.grid_h, pb.grid_w);
  std::vector<float> rope_cos, rope_sin;
  build_vision_rope_2d(pb.grid_h, pb.grid_w, rope_cos, rope_sin);

  auto embeds = std::make_shared<std::vector<float>>(
      static_cast<size_t>(n_merged) * static_cast<size_t>(cfg_.projection_dim));

  bool ran_cuda = false;
  if (cuda_device >= 0) {
    if (auto fn = get_cuda_vision_forward()) {
      VisionCudaRequest req;
      req.device = cuda_device;
      req.n_patches = n_patches;
      req.n_merged = n_merged;
      req.n_layer = cfg_.n_layer;
      req.hidden = cfg_.hidden_size;
      req.n_head = cfg_.n_head;
      req.d_head = cfg_.d_head;
      req.inter = cfg_.intermediate_size;
      req.merge_dim = cfg_.hidden_size * merge_unit;
      req.out_dim = cfg_.projection_dim;
      req.patch_dim = 3 * cfg_.patch_size * cfg_.patch_size;
      req.ln_eps = cfg_.ln_eps;
      req.use_gelu_tanh = cfg_.use_gelu;
      req.patches = pb.patches.data();
      req.pos_emb = pos_emb.data();
      req.rope_cos = rope_cos.data();
      req.rope_sin = rope_sin.data();
      req.patch_w = patch_w_.data();
      req.patch_b = patch_b_.data();
      req.layers = layers_.data();
      req.post_ln_w = cfg_.has_post_ln ? post_ln_w_.data() : nullptr;
      req.post_ln_b = cfg_.has_post_ln ? post_ln_b_.data() : nullptr;
      req.mm0_w = mm0_w_.data();
      req.mm0_b = mm0_b_.data();
      req.mm2_w = mm2_w_.data();
      req.mm2_b = mm2_b_.data();
      req.out_embeds = embeds->data();

      std::string cuda_err;
      ran_cuda = fn(req, &cuda_err);
      if (!ran_cuda && !cuda_err.empty()) {
        std::fprintf(stderr, "vx: vision CUDA fallback to CPU (%s)\n", cuda_err.c_str());
      }
    }
  }

  if (!ran_cuda) {
    forward_cpu(pb.patches.data(), pos_emb.data(), rope_cos.data(), rope_sin.data(),
                n_patches, n_merged, embeds->data());
  }
  if (ran_cuda_out) *ran_cuda_out = ran_cuda;

  VisionSpan span;
  span.token_offset = 0;
  span.n_tokens = n_merged;
  span.grid_t = 1;
  span.grid_h = pb.grid_h;
  span.grid_w = pb.grid_w;
  span.merge_size = cfg_.spatial_merge_size;
  span.hidden_dim = cfg_.projection_dim;
  span.embeds = std::move(embeds);
  span.digest_hex = digest_hex.empty() ? sha256_hex_bytes(img.rgb.data(), img.rgb.size()) : digest_hex;
  return span;
}

void VisionEncoder::set_default_max_pixels(int64_t px) {
  const int64_t factor = static_cast<int64_t>(std::max(1, cfg_.patch_size)) *
                         static_cast<int64_t>(std::max(1, cfg_.spatial_merge_size));
  const int64_t min_allowed = std::max<int64_t>(256, 4 * factor * factor);
  const int64_t clamped = std::clamp<int64_t>(px, min_allowed, 16777216);
  cfg_.default_max_pixels = clamped;
  if (clamped < cfg_.min_pixels) cfg_.min_pixels = clamped;
  max_pixels_explicit_ = true;
  clear_cache();
}

VisionSpan VisionEncoder::encode_image(const RgbImage& img,
                                       const std::string& digest_hex,
                                       int64_t max_pixels_override,
                                       int cuda_device) const {
  if (img.width <= 0 || img.height <= 0 ||
      img.rgb.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
    fail("vision: invalid RgbImage {}x{} ({} bytes)", img.width, img.height, img.rgb.size());
  }
  const int64_t max_px = resolve_max_pixels(max_pixels_override, cfg_.default_max_pixels, cfg_.min_pixels, max_pixels_explicit_);
  const std::string hex = digest_hex.empty() ? sha256_hex_bytes(img.rgb.data(), img.rgb.size()) : digest_hex;
  const char req_tag = (cuda_device >= 0 && get_cuda_vision_forward() != nullptr) ? 'g' : 'c';
  const char* pfx = digest_hex.empty() ? "r" : "ri";
  const std::string key = std::format("{}:{}:{}x{}:{}:{}", pfx, req_tag, img.width, img.height, hex, max_px);
  VisionSpan cached;
  if (cache_lookup(key, cached)) return cached;
  bool ran_cuda = false;
  VisionSpan span = encode_image_impl(img, hex, max_px, cuda_device, &ran_cuda);
  const char actual_tag = ran_cuda ? 'g' : 'c';
  const std::string actual_key = std::format("{}:{}:{}x{}:{}:{}", pfx, actual_tag, img.width, img.height, hex, max_px);
  cache_store(actual_key, span);
  if (actual_tag != req_tag) cache_store(key, span);
  return span;
}

VisionSpan VisionEncoder::encode_bytes(const uint8_t* data,
                                       size_t len,
                                       int64_t max_pixels_override,
                                       int cuda_device) const {
  const int64_t max_px = resolve_max_pixels(max_pixels_override, cfg_.default_max_pixels, cfg_.min_pixels, max_pixels_explicit_);
  const std::string hex = sha256_hex_bytes(data, len);
  const char req_tag = (cuda_device >= 0 && get_cuda_vision_forward() != nullptr) ? 'g' : 'c';
  const std::string key = std::format("b:{}:{}:{}", req_tag, hex, max_px);
  VisionSpan cached;
  if (cache_lookup(key, cached)) return cached;
  const RgbImage img = decode_image_bytes(data, len);
  bool ran_cuda = false;
  VisionSpan span = encode_image_impl(img, hex, max_px, cuda_device, &ran_cuda);
  const char actual_tag = ran_cuda ? 'g' : 'c';
  const std::string actual_key = std::format("b:{}:{}:{}", actual_tag, hex, max_px);
  cache_store(actual_key, span);
  if (actual_tag != req_tag) cache_store(key, span);
  return span;
}

}  // namespace vx::vision
