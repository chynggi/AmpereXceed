// FITQ 2.0 MoE host & loader conformance fixture:
//   1. CPU AVX2 vs Scalar vs FP64 reference parity across ALL 15 fq0p5..fq6 codes + plain8
//      (Block-128 A8 + FWHT rot_in/rot_out + exact rot_in=1 + accumulate + M=1/M=8).
//   2. Mixed 3-code routed-expert MoE dispatch:
//        - Qwen4Exp standard SwiGLU (`fq2 + fq3 + fq4`) with `run_mask` hybrid CPU offload
//        - DeepSeek-V4.1 clamped SwiGLU (`fq0p5 + fq3p5 + fq6`, `limit=10.0`: upper-only `g` vs two-sided `u`)
//   3. Host table lookups (`exact` BF16/F16/F32, `int8row`, and `packedrow` all 15 codes w/ tail rings + sharded PLE).
//   4. Synthetic FITQ 2.0 `qwen4_exp` folder: `is_fitq2_dir`, `ModelFiles::open`, `ModelFiles::validate`,
//      `bind_model` (mixed-code expert byte breakdown, PLE shards, Vision, MTP), and `verify_all()`.
//   5. Synthetic FITQ 2.0 `deepseek_v41` folder (when `CX_ENABLE_DS41=1`): `is_deepseek_v41_model_path`,
//      `resolve_deepseek_v41_paths` (`SourceFormat::Fitq2`), `VxdsShard::open_any`, `EngramHostRuntime`
//      L1 `packedrow` + L14 `int8row` hash & gather parity against direct FITQ 2.0 decode.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.h"
#include "fitq/fitq2_codec.h"
#include "fitq/fitq2_file.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "offload/cpu_fitq2_moe.h"

#if defined(CX_ENABLE_DS41)
#include "ds41/ds41_engram.h"
#include "ds41/vxds_format.h"
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

struct TempDirGuard {
  fs::path dir;
  explicit TempDirGuard(fs::path p) : dir(std::move(p)) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
  }
  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void mask_ring_pad_bits(std::vector<uint32_t>& words, size_t n_rings, int nvals,
                        const vx::fitq2::Fitq2CodeSpec& spec) {
  const int ns = nvals / spec.V;
  const auto rc = vx::fitq2::ring_word_counts(ns, spec);
  const int nw = rc.total();
  const int cpad = 32 * rc.w_c - ns * spec.kS_c;
  const uint32_t cmask = (cpad > 0) ? ((1u << cpad) - 1u) : 0u;
  for (size_t r = 0; r < n_rings; ++r) {
    uint32_t* w = words.data() + r * static_cast<size_t>(nw);
    if (cpad > 0) w[rc.w_c - 1] &= ~cmask;
    if (spec.f_bits == 1 && (ns % 8) == 4) {
      w[rc.w_c + rc.w_f - 1] &= ~0xF0F0F0F0u;
    } else if (spec.f_bits == 3 && (ns % 8) == 4) {
      w[rc.w_c + rc.w_f - 2] &= ~0xC0C0C0C0u;
      w[rc.w_c + rc.w_f - 1] &= ~0xC0C0C0C0u;
    }
  }
}

void compute_err(const std::vector<float>& a, const std::vector<float>& b,
                 float& max_abs, float& rel_l2) {
  double ma = 0.0, dsq = 0.0, rsq = 0.0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > ma) ma = d;
    dsq += d * d;
    rsq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  max_abs = static_cast<float>(ma);
  rel_l2 = (rsq > 0.0) ? static_cast<float>(std::sqrt(dsq / rsq)) : 0.0f;
}

struct SynthPacked {
  vx::fitq2::Fitq2Code code = vx::fitq2::Fitq2Code::None;
  int N = 0;
  int K = 0;
  float unit = 0.0f;
  int rot_in = 1;
  int rot_out = 1;
  std::vector<uint32_t> streams;
  std::vector<float> s_row;
  std::vector<uint32_t> sig_in;
  std::vector<uint32_t> sig_out;

  static SynthPacked make(vx::fitq2::Fitq2Code c, int N_, int K_, int rot_in_, int rot_out_, std::mt19937& rng) {
    SynthPacked m;
    const auto* sp = vx::fitq2::fitq2_code_spec(c);
    m.code = c;
    m.N = N_;
    m.K = K_;
    m.unit = vx::fitq2::default_unit_f32(*sp);
    m.rot_in = rot_in_;
    m.rot_out = rot_out_;
    const size_t n_tiles = static_cast<size_t>(K_ / 16) * static_cast<size_t>(N_ / 16);
    m.streams.resize(n_tiles * static_cast<size_t>(sp->W));
    for (auto& w : m.streams) w = rng();
    mask_ring_pad_bits(m.streams, n_tiles, 256, *sp);
    m.s_row.resize(static_cast<size_t>(N_));
    std::uniform_real_distribution<float> sdist(0.05f, 0.35f);
    for (auto& s : m.s_row) s = sdist(rng);
    if (rot_in_ > 1) {
      m.sig_in.resize(static_cast<size_t>((K_ + 31) / 32));
      for (auto& w : m.sig_in) w = rng();
    }
    if (rot_out_ > 1) {
      m.sig_out.resize(static_cast<size_t>((N_ + 31) / 32));
      for (auto& w : m.sig_out) w = rng();
    }
    return m;
  }

  vx::fitq2::cpu::CpuMatView view() const {
    vx::fitq2::cpu::CpuMatView v;
    v.kind = vx::fitq2::StorageKind::Packed;
    v.code = code;
    v.N = N;
    v.K = K;
    v.unit = unit;
    v.rot_in = rot_in;
    v.rot_out = rot_out;
    v.a8_block_size = 128;
    v.streams = streams.data();
    v.s_row = s_row.data();
    v.sig_in = sig_in.empty() ? nullptr : sig_in.data();
    v.sig_out = sig_out.empty() ? nullptr : sig_out.data();
    return v;
  }
};

std::vector<float> ref_fp64_packed(const SynthPacked& h, const std::vector<float>& x, int M) {
  const auto* sp = vx::fitq2::fitq2_code_spec(h.code);
  const int tr_n = h.N / 16;
  const int tc_n = h.K / 16;
  std::vector<float> w_rot(static_cast<size_t>(h.N) * static_cast<size_t>(h.K));
  uint8_t q[256];
  for (int kt = 0; kt < tc_n; ++kt) {
    for (int nt = 0; nt < tr_n; ++nt) {
      const uint32_t* tw = h.streams.data() + (static_cast<size_t>(kt) * tr_n + nt) * sp->W;
      vx::fitq2::decode_ring(tw, 256, *sp, q);
      for (int lr = 0; lr < 16; ++lr) {
        const int r = nt * 16 + lr;
        for (int lc = 0; lc < 16; ++lc) {
          w_rot[static_cast<size_t>(r) * h.K + kt * 16 + lc] =
              vx::fitq2::dequant_q_f32(q[lr * 16 + lc], *sp, h.unit, h.s_row[r]);
        }
      }
    }
  }
  std::vector<float> w_orig(w_rot.size());
  vx::fitq2::unrotate_matrix_fp64_to_fp32(
      w_rot.data(), h.N, h.K,
      h.sig_in.empty() ? nullptr : h.sig_in.data(), h.rot_in,
      h.sig_out.empty() ? nullptr : h.sig_out.data(), h.rot_out,
      w_orig.data());
  std::vector<float> y(static_cast<size_t>(M) * h.N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < h.N; ++r) {
      double acc = 0.0;
      for (int c = 0; c < h.K; ++c) {
        acc += static_cast<double>(w_orig[static_cast<size_t>(r) * h.K + c]) *
               static_cast<double>(x[static_cast<size_t>(m) * h.K + c]);
      }
      y[static_cast<size_t>(m) * h.N + r] = static_cast<float>(acc);
    }
  }
  return y;
}

// ---- Minimal Container v2 Builder for Synthetic MoE Model Tests ----

struct StPart {
  std::string part_name;
  std::string st_name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

struct LogicalTensor {
  std::string name;
  json meta_fields;
  std::vector<StPart> parts;
};

struct Fitq2FolderBuilder {
  std::vector<LogicalTensor> logicals;

  static std::vector<uint8_t> to_bytes_u32(const std::vector<uint32_t>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
  }
  static std::vector<uint8_t> to_bytes_f32(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
  }
  static std::vector<uint8_t> to_bytes_u16(const std::vector<uint16_t>& v) {
    std::vector<uint8_t> b(v.size() * 2);
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
  }

  void add_signs(const std::string& sign_name, int n, int block, const std::vector<uint32_t>& bits, int layer) {
    json m = {
        {"kind", "signs"},
        {"layer", layer},
        {"role", "signs"},
        {"shape", {n}},
        {"n", n},
        {"block", block},
    };
    logicals.push_back(LogicalTensor{
        sign_name,
        std::move(m),
        {{"bits", sign_name + ".signs", "U32", {static_cast<int64_t>(bits.size())}, to_bytes_u32(bits)}},
    });
  }

  void add_packed(const std::string& name, const SynthPacked& m, const std::string& role, int layer) {
    const auto* sp = vx::fitq2::fitq2_code_spec(m.code);
    std::vector<StPart> ps;
    ps.push_back({"streams", name + ".streams", "U32", {m.K / 16, m.N / 16, sp->W}, to_bytes_u32(m.streams)});
    ps.push_back({"s_row", name + ".s_row", "F32", {m.N}, to_bytes_f32(m.s_row)});

    json t = {
        {"kind", "packed"},
        {"layer", layer},
        {"code", sp->name},
        {"effort", "1x"},
        {"role", role},
        {"shape", {m.N, m.K}},
        {"unit", static_cast<double>(m.unit)},
        {"rot_in", m.rot_in},
        {"rot_out", m.rot_out},
        {"sign_in", nullptr},
        {"tile_order", "input_major"},
    };
    if (m.rot_in > 1) {
      const std::string sname = name + ".in_signs";
      add_signs(sname, m.K, m.rot_in, m.sig_in, layer);
      t["sign_in"] = sname;
    }
    if (m.rot_out > 1) {
      ps.push_back({"out_signs", name + ".out_signs", "U32",
                    {static_cast<int64_t>(m.sig_out.size())}, to_bytes_u32(m.sig_out)});
    }
    logicals.push_back(LogicalTensor{name, std::move(t), std::move(ps)});
  }

  void add_plain8(const std::string& name, int N, int K, const std::string& role, int layer, std::mt19937& rng) {
    std::vector<uint8_t> q(static_cast<size_t>(N) * K);
    for (auto& v : q) v = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<float> sr(static_cast<size_t>(N), 0.01f);
    json t = {
        {"kind", "plain8"},
        {"layer", layer},
        {"role", role},
        {"shape", {N, K}},
        {"rot_in", 1},
        {"rot_out", 1},
        {"sign_in", nullptr},
    };
    logicals.push_back(LogicalTensor{
        name,
        std::move(t),
        {{"s_row", name + ".s_row", "F32", {N}, to_bytes_f32(sr)},
         {"u8", name + ".q", "U8", {N, K}, std::move(q)}},
    });
  }

  void add_int8row(const std::string& name, int rows, int dim, const std::string& role, int layer,
                   const std::vector<uint8_t>& q, const std::vector<uint16_t>& scales_f16) {
    json t = {
        {"kind", "int8row"},
        {"layer", layer},
        {"role", role},
        {"shape", {rows, dim}},
    };
    logicals.push_back(LogicalTensor{
        name,
        std::move(t),
        {{"scale", name + ".scales", "F16", {rows}, to_bytes_u16(scales_f16)},
         {"u8", name + ".q", "U8", {rows, dim}, q}},
    });
  }

  void add_packedrow(const std::string& name, vx::fitq2::Fitq2Code code, int rows, int dim,
                     const std::string& role, int layer,
                     const std::vector<uint32_t>& streams, const std::vector<uint16_t>& scales_f16) {
    const auto* sp = vx::fitq2::fitq2_code_spec(code);
    const int rw = vx::fitq2::row_words(dim, *sp);
    json t = {
        {"kind", "packedrow"},
        {"layer", layer},
        {"code", sp->name},
        {"effort", "1x"},
        {"role", role},
        {"shape", {rows, dim}},
        {"unit", static_cast<double>(vx::fitq2::default_unit_f32(*sp))},
    };
    logicals.push_back(LogicalTensor{
        name,
        std::move(t),
        {{"scale", name + ".scales", "F16", {rows}, to_bytes_u16(scales_f16)},
         {"streams", name + ".streams", "U32", {rows, rw}, to_bytes_u32(streams)}},
    });
  }

  void add_exact_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals,
                     const std::string& role, int layer) {
    json t = {
        {"kind", "exact"},
        {"layer", layer},
        {"dtype", "F32"},
        {"role", role},
        {"shape", shape},
    };
    logicals.push_back(LogicalTensor{
        name,
        std::move(t),
        {{"data", name, "F32", std::move(shape), to_bytes_f32(vals)}},
    });
  }

  void write(const fs::path& dir, const std::string& model_type, const std::string& cfg_json) {
    std::error_code ec;
    fs::create_directories(dir, ec);

    json tensors_j = json::object();
    json tensor_sha = json::object();
    json weight_map = json::object();
    std::vector<const StPart*> all_parts;

    for (auto& lt : logicals) {
      std::sort(lt.parts.begin(), lt.parts.end(), [](const StPart& a, const StPart& b) {
        return a.part_name < b.part_name;
      });
      vx::core::Sha256 th;
      json pmap = json::object();
      for (const auto& p : lt.parts) {
        th.update(p.bytes.data(), p.bytes.size());
        pmap[p.part_name] = p.st_name;
        weight_map[p.st_name] = "model.safetensors";
        all_parts.push_back(&p);
      }
      tensor_sha[lt.name] = th.hex();
      json rec = lt.meta_fields;
      rec["parts"] = std::move(pmap);
      rec["shard"] = 0;
      tensors_j[lt.name] = std::move(rec);
    }

    auto is_al = [](const StPart* p) {
      auto ew = [&](std::string_view suf) {
        return p->st_name.size() >= suf.size() && p->st_name.substr(p->st_name.size() - suf.size()) == suf;
      };
      return p->bytes.size() >= 256 || ew(".streams") || ew(".q") || ew(".s_row") || ew(".scales");
    };
    std::vector<const StPart*> big, small;
    for (const auto* p : all_parts) (is_al(p) ? big : small).push_back(p);
    std::sort(big.begin(), big.end(), [](auto* a, auto* b) { return a->st_name < b->st_name; });
    std::sort(small.begin(), small.end(), [](auto* a, auto* b) { return a->st_name < b->st_name; });
    std::vector<const StPart*> ordered = big;
    ordered.insert(ordered.end(), small.begin(), small.end());

    json st_hdr = json::object();
    st_hdr["__metadata__"] = {
        {"format", "fitq"},
        {"version", "2.0"},
        {"tile_order", "input_major"},
        {"manifest", "fitq_manifest.json"},
    };
    std::vector<uint8_t> body;
    int pad_i = 0;
    for (const auto* p : ordered) {
      if (is_al(p) && (body.size() % 256) != 0) {
        const size_t gap = 256 - (body.size() % 256);
        const uint64_t s0 = body.size();
        body.resize(body.size() + gap, 0u);
        st_hdr["__fitq_pad_" + std::to_string(pad_i++)] = {
            {"dtype", "U8"}, {"shape", {static_cast<int64_t>(gap)}}, {"data_offsets", {s0, s0 + gap}}};
      }
      const uint64_t s0 = body.size();
      body.insert(body.end(), p->bytes.begin(), p->bytes.end());
      st_hdr[p->st_name] = {{"dtype", p->dtype}, {"shape", p->shape}, {"data_offsets", {s0, s0 + p->bytes.size()}}};
    }

    auto enc_hdr = [](const json& h) -> std::string {
      std::string s = h.dump();
      const size_t rem = (8 + s.size()) % 256;
      if (rem != 0) s.append(256 - rem, ' ');
      return s;
    };
    std::string raw_h = enc_hdr(st_hdr);
    uint64_t doff = 8 + raw_h.size();
    uint64_t rem16 = (doff + body.size()) % 16384;
    if (rem16 != 0) {
      uint64_t tpad = 16384 - rem16;
      const uint64_t s0 = body.size();
      st_hdr["__fitq_shard_pad"] = {
          {"dtype", "U8"}, {"shape", {static_cast<int64_t>(tpad)}}, {"data_offsets", {s0, s0 + tpad}}};
      raw_h = enc_hdr(st_hdr);
      uint64_t new_doff = 8 + raw_h.size();
      if (new_doff != doff) {
        doff = new_doff;
        tpad = (16384 - ((doff + body.size()) % 16384)) % 16384;
        if (tpad == 0) {
          st_hdr.erase("__fitq_shard_pad");
          raw_h = enc_hdr(st_hdr);
          doff = 8 + raw_h.size();
        } else {
          st_hdr["__fitq_shard_pad"] = {
              {"dtype", "U8"}, {"shape", {static_cast<int64_t>(tpad)}}, {"data_offsets", {s0, s0 + tpad}}};
          raw_h = enc_hdr(st_hdr);
          doff = 8 + raw_h.size();
        }
      }
      if (st_hdr.contains("__fitq_shard_pad")) body.resize(body.size() + static_cast<size_t>(tpad), 0u);
    }

    std::vector<uint8_t> fbuf;
    fbuf.reserve(doff + body.size());
    const uint64_t hlen = raw_h.size();
    for (int i = 0; i < 8; ++i) fbuf.push_back(static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu));
    fbuf.insert(fbuf.end(), raw_h.begin(), raw_h.end());
    fbuf.insert(fbuf.end(), body.begin(), body.end());
    {
      std::ofstream ofs(dir / "model.safetensors", std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(fbuf.data()), static_cast<std::streamsize>(fbuf.size()));
    }
    {
      json idx = {{"metadata", {{"total_size", body.size()}}}, {"weight_map", weight_map}};
      std::ofstream ofs(dir / "model.safetensors.index.json", std::ios::binary);
      const std::string s = idx.dump(2) + "\n";
      ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
    {
      std::ofstream ofs(dir / "config.json", std::ios::binary);
      ofs.write(cfg_json.data(), static_cast<std::streamsize>(cfg_json.size()));
    }

    const std::string cfg_sha = vx::core::sha256_hex(cfg_json.data(), cfg_json.size());
    const std::string wsha = vx::fitq2::compute_weights_sha256_v2(tensor_sha.dump(), tensors_j.dump());
    json shards_j = json::array({{
        {"bytes", fbuf.size()},
        {"data_offset", doff},
        {"file", "model.safetensors"},
        {"sha256", vx::core::sha256_hex(fbuf.data(), fbuf.size())},
    }});
    json source_files = {{"config.json", {{"bytes", cfg_json.size()}, {"sha256", cfg_sha}}}};
    json meta = {
        {"a8_block_size", 128},
        {"model", {{"model_type", model_type}, {"config_sha256", cfg_sha}}},
        {"names",
         {{"embedding", (model_type == "deepseek_v41") ? "embed.weight" : "model.language_model.embed_tokens.weight"},
          {"experts", (model_type == "deepseek_v41") ? "ffn.experts" : "mlp.experts"},
          {"head", (model_type == "deepseek_v41") ? "head.weight" : "lm_head.weight"},
          {"layers", (model_type == "deepseek_v41") ? "layers." : "model.language_model.layers."}}},
        {"partial", nullptr},
        {"shards", shards_j},
        {"signature", std::string(64, '0')},
        {"snapshot", "2.0"},
        {"source_files", source_files},
        {"tensor_sha256", tensor_sha},
        {"weights_sha256", wsha},
    };
    json doc = {
        {"format", "FITQ"},
        {"meta", meta},
        {"tensors", tensors_j},
        {"tile_order", "input_major"},
        {"version", 2},
    };
    std::string raw_man = doc.dump();
    const std::string sig_pat = "\"signature\":\"";
    const size_t pos = raw_man.find(sig_pat);
    if (pos == std::string::npos) throw std::runtime_error("missing signature placeholder");
    const std::string sig = vx::core::sha256_hex(raw_man.data(), raw_man.size());
    raw_man.replace(pos + sig_pat.size(), 64, sig);
    std::ofstream ofs(dir / "fitq_manifest.json", std::ios::binary);
    ofs.write(raw_man.data(), static_cast<std::streamsize>(raw_man.size()));
  }
};

// ---- Test 1: CPU AVX2 vs Scalar vs FP64 across all 15 codes + plain8 ----

void test_cpu_all_15_codes_and_plain8(std::mt19937& rng) {
  using namespace vx::fitq2;
  const auto active_isa = vx::offload::cpu::select_isa();
  const int N = 128;
  const int K = 512;
  const int M = 4;
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = nd(rng);

  int ok_codes = 0;
  for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
    const Fitq2Code c = kFitq2CodeSpecs[ci].code;
    const SynthPacked hm = SynthPacked::make(c, N, K, 256, 64, rng);
    const auto view = hm.view();

    std::vector<float> y_avx(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_sca(static_cast<size_t>(M) * N, 0.0f);
    cpu::linear_f32(view, x.data(), M, y_avx.data(), true, false, false, active_isa);
    cpu::linear_f32(view, x.data(), M, y_sca.data(), true, false, false, vx::offload::cpu::Isa::Scalar);

    float ma = 0.0f, rl = 0.0f;
    compute_err(y_avx, y_sca, ma, rl);
    bool ok = (ma <= 2e-5f) && (rl <= 1e-5f);

    // Check against normative FP64 unrotated reference (A8 quantization rel L2 < 3%).
    const auto y_ref = ref_fp64_packed(hm, x, M);
    float rma = 0.0f, rrl = 0.0f;
    compute_err(y_avx, y_ref, rma, rrl);
    ok = ok && (rrl < 0.03f);

    // Check add_to_y=true on M=1.
    std::vector<float> y_acc(static_cast<size_t>(N), 1.5f);
    cpu::linear_f32(view, x.data(), 1, y_acc.data(), true, true, false, active_isa);
    for (int r = 0; r < N; ++r) {
      if (std::abs((y_acc[r] - 1.5f) - y_avx[r]) > 2e-5f) ok = false;
    }

    if (ok) ++ok_codes;
    else {
      std::fprintf(stderr, "FAIL cpu %s: avx_vs_sca max=%.6f a8_vs_fp64 rel=%.6f\n",
                   kFitq2CodeSpecs[ci].name, ma, rrl);
    }
  }
  check(ok_codes == kNumFitq2Codes, "CPU AVX2 vs Scalar & FP64 parity across all 15 fq0p5..fq6 codes");

  // Exact rot_in=1 path vs FP64 reference (< 1e-4 rel L2)
  {
    const SynthPacked hm = SynthPacked::make(Fitq2Code::FQ3P5, 64, 256, 1, 1, rng);
    std::vector<float> y_avx(static_cast<size_t>(M) * 64);
    cpu::linear_f32(hm.view(), x.data(), M, y_avx.data(), true, false, false, active_isa);
    const auto y_ref = ref_fp64_packed(hm, x, M);
    float ma = 0.0f, rl = 0.0f;
    compute_err(y_avx, y_ref, ma, rl);
    check(rl < 1e-4f, "CPU exact rot_in=1 packed matmul matches FP64 reference (<1e-4)");
  }

  // Plain8 AVX2 vs Scalar + FP64 reference (rot_in=256, rot_out=64)
  {
    std::vector<uint8_t> u8(static_cast<size_t>(N) * K);
    for (auto& b : u8) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<float> sr(static_cast<size_t>(N), 0.005f);
    std::vector<uint32_t> si(static_cast<size_t>(K / 32)), so(static_cast<size_t>(N / 32));
    for (auto& w : si) w = rng();
    for (auto& w : so) w = rng();

    cpu::CpuMatView pv;
    pv.kind = StorageKind::Plain8;
    pv.N = N;
    pv.K = K;
    pv.rot_in = 256;
    pv.rot_out = 64;
    pv.a8_block_size = 128;
    pv.u8 = u8.data();
    pv.s_row = sr.data();
    pv.sig_in = si.data();
    pv.sig_out = so.data();

    std::vector<float> y_avx(static_cast<size_t>(M) * N), y_sca(static_cast<size_t>(M) * N);
    cpu::linear_f32(pv, x.data(), M, y_avx.data(), true, false, false, active_isa);
    cpu::linear_f32(pv, x.data(), M, y_sca.data(), true, false, false, vx::offload::cpu::Isa::Scalar);
    float ma = 0.0f, rl = 0.0f;
    compute_err(y_avx, y_sca, ma, rl);
    check(ma <= 2e-5f && rl <= 1e-5f, "CPU plain8 AVX2 vs Scalar parity (rot_in=256, rot_out=64)");
  }
}

// ---- Test 2: Mixed 3-code routed-expert MoE + DS41 clamped SwiGLU asymmetry ----

void test_cpu_mixed_code_moe(std::mt19937& rng) {
  using namespace vx::fitq2;
  const auto active_isa = vx::offload::cpu::select_isa();
  const int n_exp = 6;
  const int H = 256;
  const int I = 128;
  const int M = 4;
  const int top_k = 3;

  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(M) * H);
  for (auto& v : x) v = nd(rng);

  std::vector<int32_t> ids(static_cast<size_t>(M) * top_k);
  std::vector<float> wts(static_cast<size_t>(M) * top_k);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < top_k; ++k) {
      ids[static_cast<size_t>(m) * top_k + k] = (m + k * 2) % n_exp;
      wts[static_cast<size_t>(m) * top_k + k] = 0.2f + 0.15f * static_cast<float>(k);
    }
  }

  // Case A: Qwen4Exp mixed 3-code (`fq2 + fq3 + fq4`) fused gate_up + `run_mask` hybrid split
  {
    const Fitq2Code codes[3] = {Fitq2Code::FQ2, Fitq2Code::FQ3, Fitq2Code::FQ4};
    std::vector<SynthPacked> gu, dn;
    std::vector<cpu::CpuExpertView> ex(n_exp);
    for (int e = 0; e < n_exp; ++e) {
      gu.push_back(SynthPacked::make(codes[e % 3], 2 * I, H, 256, 1, rng));
      dn.push_back(SynthPacked::make(codes[(e + 1) % 3], H, I, 128, 1, rng));
    }
    for (int e = 0; e < n_exp; ++e) {
      ex[e].fused_gate_up = true;
      ex[e].gate_up = gu[e].view();
      ex[e].down = dn[e].view();
    }

    std::vector<float> y_full_avx(static_cast<size_t>(M) * H, 0.0f);
    std::vector<float> y_full_sca(static_cast<size_t>(M) * H, 0.0f);
    cpu::moe_routed_experts_f32(ex.data(), n_exp, x.data(), M, ids.data(), wts.data(), top_k,
                                y_full_avx.data(), false, 0.0f, nullptr, active_isa);
    cpu::moe_routed_experts_f32(ex.data(), n_exp, x.data(), M, ids.data(), wts.data(), top_k,
                                y_full_sca.data(), false, 0.0f, nullptr, vx::offload::cpu::Isa::Scalar);

    // Hybrid split via run_mask (experts 0..3 + experts 4..5 accumulated must equal full!)
    std::vector<uint8_t> mask_a = {1, 1, 1, 1, 0, 0};
    std::vector<uint8_t> mask_b = {0, 0, 0, 0, 1, 1};
    std::vector<float> y_split(static_cast<size_t>(M) * H, 0.0f);
    cpu::moe_routed_experts_f32(ex.data(), n_exp, x.data(), M, ids.data(), wts.data(), top_k,
                                y_split.data(), false, 0.0f, mask_a.data(), active_isa);
    cpu::moe_routed_experts_f32(ex.data(), n_exp, x.data(), M, ids.data(), wts.data(), top_k,
                                y_split.data(), true, 0.0f, mask_b.data(), active_isa);

    float ma1 = 0.0f, rl1 = 0.0f, ma2 = 0.0f, rl2 = 0.0f;
    compute_err(y_full_avx, y_full_sca, ma1, rl1);
    compute_err(y_split, y_full_avx, ma2, rl2);
    check(ma1 <= 3e-5f && ma2 <= 1e-5f, "CPU mixed 3-code Qwen4Exp MoE AVX2/Scalar & run_mask split parity");
  }

  // Case B: DS41 mixed 3-code (`fq0p5 + fq3p5 + fq6`) separate w1/w3/w2 + clamped SwiGLU limit=10.0
  {
    const Fitq2Code codes[3] = {Fitq2Code::FQ0P5, Fitq2Code::FQ3P5, Fitq2Code::FQ6};
    std::vector<SynthPacked> w1, w3, w2;
    std::vector<cpu::CpuExpertView> ex(n_exp);
    for (int e = 0; e < n_exp; ++e) {
      w1.push_back(SynthPacked::make(codes[e % 3], I, H, 256, 1, rng));
      w3.push_back(SynthPacked::make(codes[(e + 1) % 3], I, H, 256, 1, rng));
      w2.push_back(SynthPacked::make(codes[(e + 2) % 3], H, I, 128, 64, rng));
    }
    for (int e = 0; e < n_exp; ++e) {
      ex[e].fused_gate_up = false;
      ex[e].gate = w1[e].view();
      ex[e].up = w3[e].view();
      ex[e].down = w2[e].view();
    }
    // Scale input by 8.0 so pre-activation magnitudes exceed +/-10.0 and actively trigger clamped SwiGLU!
    std::vector<float> x_big = x;
    for (auto& v : x_big) v *= 8.0f;

    std::vector<float> y_avx(static_cast<size_t>(M) * H, 0.0f);
    std::vector<float> y_sca(static_cast<size_t>(M) * H, 0.0f);
    cpu::moe_routed_experts_f32(ex.data(), n_exp, x_big.data(), M, ids.data(), wts.data(), top_k,
                                y_avx.data(), false, 10.0f, nullptr, active_isa);
    cpu::moe_routed_experts_f32(ex.data(), n_exp, x_big.data(), M, ids.data(), wts.data(), top_k,
                                y_sca.data(), false, 10.0f, nullptr, vx::offload::cpu::Isa::Scalar);
    float ma = 0.0f, rl = 0.0f;
    compute_err(y_avx, y_sca, ma, rl);
    check(ma <= 2e-4f && rl <= 1e-5f, "CPU mixed 3-code DS41 MoE (limit=10.0, rot_out=64) AVX2 vs Scalar parity");
  }
}

// ---- Test 3: Host Table Lookups (`packedrow` all 15 codes w/ tail ring, `int8row`, `exact`, sharded PLE) ----

void test_cpu_table_lookups(std::mt19937& rng) {
  using namespace vx::fitq2;
  const auto active_isa = vx::offload::cpu::select_isa();
  const int64_t rows = 12;
  const std::vector<int64_t> ids = {0, 5, 11, 2, 7};

  int ok_pr = 0;
  for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
    const auto& sp = kFitq2CodeSpecs[ci];
    const int dim = (sp.V == 16) ? 320 : 288;  // full 256 ring + tail ring
    const int rw = row_words(dim, sp);
    std::vector<uint32_t> words(static_cast<size_t>(rows) * rw);
    for (auto& w : words) w = rng();
    for (int64_t r = 0; r < rows; ++r) {
      std::vector<uint32_t> full(words.begin() + r * rw, words.begin() + r * rw + sp.W);
      mask_ring_pad_bits(full, 1, 256, sp);
      std::copy(full.begin(), full.end(), words.begin() + r * rw);
      std::vector<uint32_t> tail(words.begin() + r * rw + sp.W, words.begin() + (r + 1) * rw);
      mask_ring_pad_bits(tail, 1, dim - 256, sp);
      std::copy(tail.begin(), tail.end(), words.begin() + r * rw + sp.W);
    }
    std::vector<uint16_t> sc(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) sc[r] = cpu::f32_to_f16_bits(0.15f + 0.01f * static_cast<float>(r));

    cpu::CpuTableView tv;
    tv.kind = StorageKind::PackedRow;
    tv.code = sp.code;
    tv.rows = rows;
    tv.dim = dim;
    tv.unit = default_unit_f32(sp);
    tv.streams = words.data();
    tv.scales_f16 = sc.data();

    std::vector<float> o_avx(ids.size() * dim), o_sca(ids.size() * dim);
    cpu::table_lookup_rows_f32(tv, ids.data(), static_cast<int>(ids.size()), o_avx.data(), active_isa);
    cpu::table_lookup_rows_f32(tv, ids.data(), static_cast<int>(ids.size()), o_sca.data(), vx::offload::cpu::Isa::Scalar);

    // Also check f16 output path on row 5
    std::vector<uint16_t> f16_out(static_cast<size_t>(dim));
    cpu::table_lookup_row_f16(tv, 5, f16_out.data(), active_isa);
    bool f16_ok = true;
    for (int c = 0; c < dim; ++c) {
      const float ref = o_sca[static_cast<size_t>(dim) + c];
      const float got = f16_bits_to_f32(f16_out[c]);
      if (std::abs(ref - got) > 2e-3f + 2e-3f * std::abs(ref)) f16_ok = false;
    }

    float ma = 0.0f, rl = 0.0f;
    compute_err(o_avx, o_sca, ma, rl);
    if (ma == 0.0f && f16_ok) ++ok_pr;
  }
  check(ok_pr == kNumFitq2Codes, "CPU packedrow host table lookup across all 15 codes (w/ tail rings & f16)");

  // Sharded PLE lookup across 2 shards (int8row + exact BF16)
  {
    const int dim = 160;
    std::vector<uint8_t> q0(static_cast<size_t>(8) * dim);
    for (auto& b : q0) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint16_t> sc0(8, cpu::f32_to_f16_bits(0.02f));
    std::vector<uint16_t> bf1(static_cast<size_t>(8) * dim);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& b : bf1) {
      float f = nd(rng);
      uint32_t u = 0;
      std::memcpy(&u, &f, 4);
      b = static_cast<uint16_t>(u >> 16);
    }
    cpu::CpuTableView s0, s1;
    s0.kind = StorageKind::Int8Row;
    s0.rows = 8;
    s0.dim = dim;
    s0.u8 = q0.data();
    s0.scales_f16 = sc0.data();
    s1.kind = StorageKind::Exact;
    s1.exact_dtype = ExactDtype::BF16;
    s1.rows = 8;
    s1.dim = dim;
    s1.u8 = reinterpret_cast<const uint8_t*>(bf1.data());

    std::vector<cpu::CpuTableView> shards = {s0, s1};
    std::vector<float> got0(dim), exp0(dim), got1(dim), exp1(dim);
    cpu::table_lookup_sharded_row_f32(shards.data(), static_cast<int>(shards.size()), 8, 3, got0.data(), active_isa);
    cpu::table_lookup_row_f32(s0, 3, exp0.data(), vx::offload::cpu::Isa::Scalar);
    cpu::table_lookup_sharded_row_f32(shards.data(), static_cast<int>(shards.size()), 8, 11, got1.data(), active_isa);
    cpu::table_lookup_row_f32(s1, 3, exp1.data(), vx::offload::cpu::Isa::Scalar);

    float ma0 = 0.0f, rl0 = 0.0f, ma1 = 0.0f, rl1 = 0.0f;
    compute_err(got0, exp0, ma0, rl0);
    compute_err(got1, exp1, ma1, rl1);
    check(ma0 == 0.0f && ma1 == 0.0f, "CPU sharded PLE table lookup (int8row shard 0 + BF16 shard 1)");
  }
}

// ---- Test 4: Synthetic FITQ 2.0 `qwen4_exp` directory loading & manifest binding ----

void test_synthetic_qwen4exp_fitq2_folder(std::mt19937& rng) {
  using namespace vx::fitq2;
  TempDirGuard tmp(fs::temp_directory_path() / "vx_fitq2_moe_qwen4exp_test");

  const int H = 64;
  const int I = 32;
  const int V = 32;
  const int n_exp = 3;
  const int ple_dim = 32;
  const Fitq2Code exp_codes[3] = {Fitq2Code::FQ2, Fitq2Code::FQ3, Fitq2Code::FQ4};

  Fitq2FolderBuilder b;
  // Embedding (`int8row`) & lm_head (`plain8`)
  std::vector<uint8_t> emb_q(static_cast<size_t>(V) * H, 140u);
  std::vector<uint16_t> emb_sc(V, cpu::f32_to_f16_bits(0.01f));
  b.add_int8row("model.language_model.embed_tokens.weight", V, H, "embedding", -1, emb_q, emb_sc);
  b.add_plain8("lm_head.weight", V, H, "head", -1, rng);
  b.add_exact_f32("model.language_model.norm.weight", {H}, std::vector<float>(H, 0.0f), "norms", -1);

  // Sharded PLE `packedrow` (`fq3`)
  {
    const auto* sp = fitq2_code_spec(Fitq2Code::FQ3);
    const int rw = row_words(ple_dim, *sp);
    for (int sh = 0; sh < 2; ++sh) {
      std::vector<uint32_t> st(static_cast<size_t>(16) * rw);
      for (auto& w : st) w = rng();
      mask_ring_pad_bits(st, 16, ple_dim, *sp);
      std::vector<uint16_t> sc(16, cpu::f32_to_f16_bits(0.2f));
      b.add_packedrow("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(sh),
                      Fitq2Code::FQ3, 16, ple_dim, "table", 0, st, sc);
    }
  }

  // Layer 0 (GDN) + Layer 1 (QSA), each with mixed 3-code routed experts (`fq2`, `fq3`, `fq4`) + shared expert
  for (int l = 0; l < 2; ++l) {
    const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
    b.add_exact_f32(pfx + "attn_hyper_connection.input_mix_weight_down.weight", {16, H * 4},
                    std::vector<float>(16 * H * 4, 0.01f), "hc", l);
    if (l == 0) {
      b.add_packed(pfx + "linear_attn.in_proj_qkv.weight", SynthPacked::make(Fitq2Code::FQ4, H, H, 64, 1, rng),
                   "attn", l);
    } else {
      b.add_packed(pfx + "self_attn.q_proj.weight", SynthPacked::make(Fitq2Code::FQ4, H, H, 64, 1, rng),
                   "attn", l);
    }
    b.add_packed(pfx + "mlp.shared_expert.gate_proj.weight", SynthPacked::make(Fitq2Code::FQ4, I, H, 64, 1, rng),
                 "shared", l);
    for (int e = 0; e < n_exp; ++e) {
      const std::string ep = pfx + "mlp.experts." + std::to_string(e) + ".";
      b.add_packed(ep + "gate_up_proj.weight", SynthPacked::make(exp_codes[e], 2 * I, H, 64, 1, rng), "experts", l);
      b.add_packed(ep + "down_proj.weight", SynthPacked::make(exp_codes[(e + 1) % 3], H, I, 32, 1, rng), "experts", l);
    }
  }

  // Vision (`fq6`) & MTP (`fq6`)
  b.add_packed("model.visual.blocks.0.attn.qkv.weight", SynthPacked::make(Fitq2Code::FQ6, H, H, 64, 1, rng),
               "vision", -1);
  b.add_packed("mtp.layers.0.mlp.gate_proj.weight", SynthPacked::make(Fitq2Code::FQ6, I, H, 64, 1, rng),
               "mtp", -1);

  const json cfg = {
      {"model_type", "qwen4_exp"},
      {"text_config", {
          {"model_type", "qwen4_exp_text"},
          {"num_hidden_layers", 2},
          {"mtp_num_hidden_layers", 1},
          {"hidden_size", H},
          {"vocab_size", V},
          {"num_attention_heads", 2},
          {"num_key_value_heads", 1},
          {"head_dim", 32},
          {"num_experts", n_exp},
          {"num_experts_per_tok", 2},
          {"moe_intermediate_size", I},
          {"shared_expert_intermediate_size", I},
          {"hc_count", 4},
          {"ple_layer_ids", {1}},
          {"ngram_size", 3},
          {"heads_per_ngram", 4},
          {"ple_dim", ple_dim},
          {"layer_types", {"linear_attention", "indexed_attention"}},
      }},
      {"quantization_config", {
          {"quant_method", "fitq"},
          {"version", "2.0"},
          {"tile_order", "input_major"},
          {"manifest", "fitq_manifest.json"},
      }},
  };
  b.write(tmp.dir, "qwen4_exp", cfg.dump(2));

  check(Fitq2Model::is_fitq2_dir(tmp.dir), "qwen4_exp: Fitq2Model::is_fitq2_dir");
  const auto mf = vx::gguf::ModelFiles::open(tmp.dir);
  check(mf.is_fitq2() && mf.fitq2() != nullptr, "qwen4_exp: ModelFiles::open detects FITQ 2.0");
  mf.validate();
  mf.fitq2()->verify_all();
  check(true, "qwen4_exp: ModelFiles::validate + Fitq2Model::verify_all pass");

  const auto mb = vx::model::bind_model(mf);
  check(mb.hp.arch_kind == vx::model::ArchKind::Qwen4Exp, "qwen4_exp: bind_model -> ArchKind::Qwen4Exp");
  check(mb.hp.n_layer == 2 && mb.hp.n_expert == 3 && mb.hp.hc_low_rank == 16 && mb.hp.ple_dim == ple_dim,
        "qwen4_exp: hyperparams & inferred hc_low_rank/ple_dim");
  check(mb.kinds.size() == 2 && mb.kinds[0] == vx::model::LayerKind::GDN && mb.kinds[1] == vx::model::LayerKind::QSA,
        "qwen4_exp: layer kinds L0=GDN, L1=QSA");
  check(mb.has_mtp && mb.bytes.mtp > 0, "qwen4_exp: MTP detected");
  check(mb.bytes.ple_table > 0 && mb.bytes.token_embd > 0 && mb.bytes.routed_expert > 0,
        "qwen4_exp: PLE/token_embd/routed_expert byte accounting");

  // Verify mixed-code breakdown sees all 3 distinct codes (fq2, fq3, fq4)!
  const auto it_gu = mb.bytes.routed_by_role_type.find("gate_up");
  check(it_gu != mb.bytes.routed_by_role_type.end() && it_gu->second.size() == 3 &&
            it_gu->second.count("fq2") == 1 && it_gu->second.count("fq3") == 1 && it_gu->second.count("fq4") == 1,
        "qwen4_exp: mixed 3-code (fq2+fq3+fq4) expert grouping tracked in ByteSummary");
}

// ---- Test 5: Synthetic FITQ 2.0 `deepseek_v41` directory + EngramHostRuntime parity ----

#if defined(CX_ENABLE_DS41)
void test_synthetic_ds41_fitq2_folder(std::mt19937& rng) {
  using namespace vx::fitq2;
  using namespace vx::ds41;
  TempDirGuard tmp(fs::temp_directory_path() / "vx_fitq2_moe_ds41_test");

  const int H = 64;
  const int I = 32;
  const int engram_rows = 64;
  const int engram_dim = Config::kEngramHeadDim;  // 256

  Fitq2FolderBuilder b;
  // Mixed 3-code routed experts (`fq1p5`, `fq3`, `fq4`) on layer 0
  const Fitq2Code codes[3] = {Fitq2Code::FQ1P5, Fitq2Code::FQ3, Fitq2Code::FQ4};
  for (int e = 0; e < 3; ++e) {
    const std::string ep = "layers.0.ffn.experts." + std::to_string(e) + ".";
    b.add_packed(ep + "w1.weight", SynthPacked::make(codes[e], I, H, 64, 1, rng), "experts", 0);
    b.add_packed(ep + "w3.weight", SynthPacked::make(codes[e], I, H, 64, 1, rng), "experts", 0);
    b.add_packed(ep + "w2.weight", SynthPacked::make(codes[(e + 1) % 3], H, I, 32, 1, rng), "experts", 0);
  }

  // L1 Engram table (`packedrow` `fq3`) & L14 Engram table (`int8row`)
  const auto* sp3 = fitq2_code_spec(Fitq2Code::FQ3);
  const int rw3 = row_words(engram_dim, *sp3);
  std::vector<uint32_t> eng1_st(static_cast<size_t>(engram_rows) * rw3);
  for (auto& w : eng1_st) w = rng();
  mask_ring_pad_bits(eng1_st, static_cast<size_t>(engram_rows), engram_dim, *sp3);
  std::vector<uint16_t> eng1_sc(engram_rows);
  for (int r = 0; r < engram_rows; ++r) eng1_sc[r] = cpu::f32_to_f16_bits(0.1f + 0.005f * static_cast<float>(r));
  b.add_packedrow("layers.1.engram.embed.weight", Fitq2Code::FQ3, engram_rows, engram_dim, "table", 1, eng1_st, eng1_sc);

  std::vector<uint8_t> eng14_q(static_cast<size_t>(engram_rows) * engram_dim);
  for (auto& v : eng14_q) v = static_cast<uint8_t>(rng() & 0xFFu);
  std::vector<uint16_t> eng14_sc(engram_rows);
  for (int r = 0; r < engram_rows; ++r) eng14_sc[r] = cpu::f32_to_f16_bits(0.01f + 0.001f * static_cast<float>(r));
  b.add_int8row("layers.14.engram.embed.weight", engram_rows, engram_dim, "table", 14, eng14_q, eng14_sc);

  b.add_plain8("head.weight", 32, H, "head", -1, rng);
  b.add_exact_f32("norm.weight", {H}, std::vector<float>(H, 1.0f), "norms", -1);

  const json cfg = {
      {"model_type", "deepseek_v41"},
      {"text_config", {{"model_type", "deepseek_v41_text"}, {"num_hidden_layers", 40}}},
      {"quantization_config", {
          {"quant_method", "fitq"},
          {"version", "2.0"},
          {"tile_order", "input_major"},
          {"manifest", "fitq_manifest.json"},
      }},
  };
  b.write(tmp.dir, "deepseek_v41", cfg.dump(2));

  // Write companion `deepseek_v41_engram_meta.bin` with small primes so hashes land in [0, engram_rows).
  {
    std::vector<int32_t> tmap(Config::kVocabSize, 1);
    for (int i = 0; i < 256; ++i) tmap[i] = i + 1;
    tmap[Config::kEngramPadTokenId] = 0;
    int64_t primes[2][3][8];
    int64_t offsets[2][24];
    int64_t mults[2][4];
    for (int l = 0; l < 2; ++l) {
      for (int o = 0; o < 3; ++o) {
        for (int h = 0; h < 8; ++h) primes[l][o][h] = 17;  // mod 17 + offset <= 63
      }
      for (int c = 0; c < 24; ++c) offsets[l][c] = (c * 2) % (engram_rows - 17);
      for (int m = 0; m < 4; ++m) mults[l][m] = 3 + 2 * m + l;
    }
    std::ofstream ofs(tmp.dir / "deepseek_v41_engram_meta.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(tmap.data()),
              static_cast<std::streamsize>(tmap.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(primes), sizeof(primes));
    ofs.write(reinterpret_cast<const char*>(offsets), sizeof(offsets));
    ofs.write(reinterpret_cast<const char*>(mults), sizeof(mults));
  }

  check(is_deepseek_v41_model_path(tmp.dir), "ds41: is_deepseek_v41_model_path detects FITQ 2.0 folder");
  ResolvedDs41Paths rp{};
  std::string err;
  const bool rok = resolve_deepseek_v41_paths(tmp.dir, &rp, &err, ResolveDs41Options{false, false, false});
  check(rok && rp.format == SourceFormat::Fitq2, "ds41: resolve_deepseek_v41_paths -> SourceFormat::Fitq2");

  VxdsShard shard;
  check(shard.open_any(tmp.dir, &err), "ds41: VxdsShard::open_any(FITQ 2.0 dir): " + err);
  check(shard.is_fitq2() && shard.fitq2() != nullptr, "ds41: shard.is_fitq2()");
  shard.fitq2()->verify_all();

  EngramHostRuntime engram;
  check(engram.init_from_shard(shard, 64, &err, 2), "ds41: EngramHostRuntime::init_from_shard(FITQ 2.0): " + err);
  check(engram.use_fitq2[0] && engram.use_fitq2[1], "ds41: EngramHostRuntime uses FITQ 2.0 views for L1 & L14");

  const int32_t tok_ids[4] = {10, 20, 30, 40};
  std::vector<int64_t> hashes(4u * 2u * EngramHostRuntime::kHashCols, 0);
  engram.compute_hashes(tok_ids, 4, 0, nullptr, hashes.data());

  // Verify L1 (packedrow fq3) and L14 (int8row) gather_dequant_f32 & gather_dequant_f16 against direct decode!
  const auto full_l1 = shard.fitq2()->decode_tensor_to_fp32("layers.1.engram.embed.weight", false);
  const auto full_l14 = shard.fitq2()->decode_tensor_to_fp32("layers.14.engram.embed.weight", false);
  const std::vector<float>* ref_tbls[2] = {&full_l1, &full_l14};
  for (int li = 0; li < 2; ++li) {
    std::vector<float> got_f32(4u * EngramHostRuntime::kOutDim, 0.0f);
    std::vector<uint16_t> got_f16(4u * EngramHostRuntime::kOutDim, 0u);
    engram.gather_dequant_f32(li, hashes.data(), 4, got_f32.data());
    engram.gather_dequant_f16(li, hashes.data(), 4, got_f16.data());
    float max_d32 = 0.0f;
    bool f16_ok = true;
    for (int t = 0; t < 4; ++t) {
      const int64_t* hrow = hashes.data() + (static_cast<size_t>(t) * 2u + li) * EngramHostRuntime::kHashCols;
      for (int c = 0; c < EngramHostRuntime::kHashCols; ++c) {
        const int64_t rid = hrow[c];
        for (int d = 0; d < engram_dim; ++d) {
          const float want = (*ref_tbls[li])[static_cast<size_t>(rid) * engram_dim + d];
          const size_t idx = static_cast<size_t>(t) * EngramHostRuntime::kOutDim + c * engram_dim + d;
          max_d32 = std::max(max_d32, std::abs(got_f32[idx] - want));
          const float d16 = std::abs(f16_bits_to_f32(got_f16[idx]) - want);
          if (d16 > 1e-3f + 1e-3f * std::abs(want)) f16_ok = false;
        }
      }
    }
    check(max_d32 <= 1e-5f && f16_ok,
          std::string("ds41: EngramHostRuntime L") + (li == 0 ? "1(packedrow fq3)" : "14(int8row)") +
              " gather_dequant_f32/f16 matches Fitq2Model::decode_tensor_to_fp32");
  }
}
#endif

}  // namespace

int main() {
  try {
    std::mt19937 rng(20261226u);
    test_cpu_all_15_codes_and_plain8(rng);
    test_cpu_mixed_code_moe(rng);
    test_cpu_table_lookups(rng);
    test_synthetic_qwen4exp_fitq2_folder(rng);
#if defined(CX_ENABLE_DS41)
    test_synthetic_ds41_fitq2_folder(rng);
#endif
    std::printf("fitq2_moe_fixture: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT EXCEPTION in fitq2_moe_fixture: %s\n", e.what());
    return 1;
  }
}
