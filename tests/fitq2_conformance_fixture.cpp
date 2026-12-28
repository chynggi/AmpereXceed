// Conformance & unit test fixture for Morrowmake FITQ 2.0 (v2.0.1) core codec,
// Container v2 safetensors reader, alignment/schema/integrity refusals,
// signed-i8 factored-centre epilogue, Block-128 A8 quantization, and official vectors_v2 suite.

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.h"
#include "fitq/fitq2_codec.h"
#include "fitq/fitq2_file.h"
#include "platform/platform.h"

// Use vendored stb_image's RFC 1951 raw DEFLATE decoder (stbi_zlib_decode_noheader_buffer)
// so we can natively read NumPy .npz archives in VX_FITQ2_VECTORS_DIR on Linux & Windows
// with zero external zlib link dependency.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4244 4267 4456 4505 4701 4702)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb/stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace fs = std::filesystem;

namespace {

using json = nlohmann::json;

int g_fails = 0;

void check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fails;
  }
}

void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_fails;
  }
}

uint16_t rd_u16_le(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint32_t rd_u32_le(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void append_u64_le(std::vector<uint8_t>& out, uint64_t v) {
  const size_t pos = out.size();
  out.resize(pos + 8);
  std::memcpy(out.data() + pos, &v, 8);
}

std::vector<uint8_t> det_bytes(std::string_view tag, size_t nbytes) {
  std::vector<uint8_t> out;
  out.reserve(nbytes + 32);
  size_t ctr = 0;
  while (out.size() < nbytes) {
    const std::string key = std::format("{}:{}", tag, ctr++);
    const std::string hex = vx::core::sha256_hex(key.data(), key.size());
    for (size_t i = 0; i < 64 && out.size() < nbytes; i += 2) {
      auto hexv = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        return static_cast<uint8_t>(c - 'a' + 10);
      };
      out.push_back(static_cast<uint8_t>((hexv(hex[i]) << 4) | hexv(hex[i + 1])));
    }
  }
  return out;
}

std::vector<uint32_t> deterministic_golden_words(const vx::fitq2::Fitq2CodeSpec& sp, int ring_vals) {
  const int ns = ring_vals / sp.V;
  const auto rc = vx::fitq2::ring_word_counts(ns, sp);
  const int total = rc.total();
  std::vector<uint32_t> words(static_cast<size_t>(total), 0u);
  for (int i = 0; i < total; ++i) {
    const std::string key = std::format("fitq20-golden:{}:{}:{}", sp.name, ring_vals, i);
    const std::string hex = vx::core::sha256_hex(key.data(), key.size());
    uint8_t b[4] = {};
    for (int k = 0; k < 4; ++k) {
      auto hv = [](char c) -> uint8_t {
        return (c >= '0' && c <= '9') ? static_cast<uint8_t>(c - '0')
                                      : static_cast<uint8_t>(c - 'a' + 10);
      };
      b[k] = static_cast<uint8_t>((hv(hex[2 * k]) << 4) | hv(hex[2 * k + 1]));
    }
    words[static_cast<size_t>(i)] = rd_u32_le(b);
  }
  const int cpad = 32 * rc.w_c - ns * sp.kS_c;
  if (cpad > 0) {
    words[static_cast<size_t>(rc.w_c - 1)] &= ~((1u << cpad) - 1u);
  }
  if (sp.f_bits == 1 && (ns % 8) == 4) {
    words[static_cast<size_t>(rc.w_c + rc.w_f - 1)] &= 0x0F0F0F0Fu;
  } else if (sp.f_bits == 3 && (ns % 8) == 4) {
    words[static_cast<size_t>(rc.w_c + rc.w_f - 2)] &= 0x3F3F3F3Fu;
    words[static_cast<size_t>(rc.w_c + rc.w_f - 1)] &= 0x3F3F3F3Fu;
  }
  return words;
}

// ---- 1. Codec golden vectors (15 full tiles + 4 short rings), pad refusals, legacy refusal ----

void test_codec_15_codes_and_refusals() {
  using namespace vx::fitq2;

  // Legacy FITQ 1.0 codes MUST be strictly refused by fitq2_code_from_name.
  for (const char* leg : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
    check(is_legacy_fitq1_code_name(leg), std::format("legacy detected: {}", leg));
    check(fitq2_code_from_name(leg) == Fitq2Code::None, std::format("legacy refused: {}", leg));
    check(fitq2_code_spec_by_name(leg) == nullptr, std::format("legacy spec null: {}", leg));
  }
  for (const char* unk : {"", "fq0", "fq7", "plain8", "nvfp4", "mxfp8"}) {
    check(!is_legacy_fitq1_code_name(unk), std::format("non-legacy: {}", unk));
    check(fitq2_code_from_name(unk) == Fitq2Code::None, std::format("unknown refused: {}", unk));
  }

  // Table consistency & device-safe value lookup parity across all 15 codes.
  for (int i = 0; i < kNumFitq2Codes; ++i) {
    const auto& s = kFitq2CodeSpecs[i];
    const auto sv = fitq2_code_spec_value(s.code);
    check(fitq2_code_from_name(s.name) == s.code, std::format("name->code {}", s.name));
    check(fitq2_code_spec(s.code) == &s, std::format("code->spec {}", s.name));
    check(sv.V == s.V && sv.L == s.L && sv.kS_c == s.kS_c && sv.f_bits == s.f_bits &&
              sv.sc == s.sc && sv.delta == s.delta && sv.W == s.W && sv.c256 == s.c256 &&
              sv.default_unit_hex == s.default_unit_hex && sv.family == s.family,
          std::format("by-value spec matches table for {}", s.name));
    check(s.kS == s.kS_c + s.V * s.f_bits, std::format("kS invariant {}", s.name));
    check(ring_word_counts(256 / s.V, s).total() == s.W, std::format("W invariant {}", s.name));

    // All-zero invariant: all-zero bitstream decodes to 256 zero code values.
    std::array<uint32_t, 48> zeros{};
    std::array<uint8_t, 256> qz{};
    decode_ring(zeros.data(), 256, s, qz.data());
    bool all_zero = true;
    for (uint8_t v : qz) {
      if (v != 0u) all_zero = false;
    }
    check(all_zero, std::format("all-zero invariant {}", s.name));
  }

  // 19 golden vectors cross-checked bit-exact against upstream reader2/fitq_codec.py (0 ULP).
  struct GoldenVec {
    const char* name;
    Fitq2Code code;
    int ring_vals;
    uint32_t exp_sum;
    uint32_t exp_chk;
    uint32_t exp_w8[8];
  };
  static constexpr GoldenVec kVectors[] = {
      {"fq0p5",  Fitq2Code::FQ0P5,  256,   367u, 0x0000B492u, {0xBD540657u, 0xBE1F04C2u, 0xBE1F04C2u, 0xBD540657u, 0xBE1F04C2u, 0xBD540657u, 0xBD540657u, 0xBE1F04C2u}},
      {"fq0p75", Fitq2Code::FQ0P75, 256,   250u, 0x00007F72u, {0x00000000u, 0x00000000u, 0x00000000u, 0xBE34A48Fu, 0x00000000u, 0xBE34A48Fu, 0x00000000u, 0x00000000u}},
      {"fq1",    Fitq2Code::FQ1,    256,  1785u, 0x000384B6u, {0xBD31082Cu, 0xBDCE8989u, 0xBE22477Eu, 0xBD31082Cu, 0x3D9386CFu, 0x3D31082Cu, 0x3E5D4A36u, 0xBE22477Eu}},
      {"fq1p25", Fitq2Code::FQ1P25, 256,  3835u, 0x00076E55u, {0xBE12F373u, 0x3DA7F1A9u, 0xBE66EC48u, 0xBD27F1A9u, 0xBE12F373u, 0xBCA7F1A9u, 0xBE51EE13u, 0x00000000u}},
      {"fq1p5",  Fitq2Code::FQ1P5,  256,  3756u, 0x0007273Bu, {0xBDD3A865u, 0xBCA95384u, 0xBE9EBE4Cu, 0x00000000u, 0x3E142913u, 0xBCA95384u, 0x3DD3A865u, 0x3E142913u}},
      {"fq1p75", Fitq2Code::FQ1P75, 256,  3580u, 0x00073949u, {0x00000000u, 0xBDB56BC4u, 0xBCB56BC4u, 0x3E0810D3u, 0xBD8810D3u, 0xBDE2C6B6u, 0xBD356BC4u, 0xBE936790u}},
      {"fq2",    Fitq2Code::FQ2,    256,  5848u, 0x000BABE7u, {0xBE044232u, 0x3D9EB5D5u, 0x3DE53F89u, 0xBE4ACBE6u, 0x3CD39D1Cu, 0x3D76E1F6u, 0x3E917C04u, 0xBE4ACBE6u}},
      {"fq2p5",  Fitq2Code::FQ2P5,  256,  5750u, 0x000B425Bu, {0xBE77968Bu, 0x3E1BE387u, 0xBCDC140Au, 0xBD376607u, 0xBEBBFBC8u, 0x3DA50F07u, 0xBCDC140Au, 0xBE1BE387u}},
      {"fq3",    Fitq2Code::FQ3,    256,  4721u, 0x0009318Fu, {0x3E3CDFBDu, 0xBDA7E352u, 0x00000000u, 0xBE27E352u, 0x3E27E352u, 0x3E8868B3u, 0x3DD1DC27u, 0x3E51DC27u}},
      {"fq3p5",  Fitq2Code::FQ3P5,  256,  5350u, 0x000AAC69u, {0x00000000u, 0x3D23D9FEu, 0xBE38553Eu, 0xBE23D9FEu, 0xBE85211Eu, 0xBD23D9FEu, 0xBE85211Eu, 0x3E23D9FEu}},
      {"fq4",    Fitq2Code::FQ4,    256,  7294u, 0x000E7908u, {0x3E9415C1u, 0x3D9850E3u, 0xBE9415C1u, 0xBEB5EED7u, 0x3D6CEF9Bu, 0xBD293D6Eu, 0x3E0FDA9Eu, 0xBE538CCBu}},
      {"fq4p5",  Fitq2Code::FQ4P5,  256,  7443u, 0x000EA406u, {0x3E6AB47Fu, 0xBD7365D9u, 0x3DBF3DBDu, 0xBDE20325u, 0xBD7365D9u, 0xBD7365D9u, 0x3CD0A071u, 0xBD2DDB09u}},
      {"fq5",    Fitq2Code::FQ5,    256, 29743u, 0x00398480u, {0x3DED178Du, 0xBE1BBCA5u, 0xBEAF7E9Cu, 0xBE7D5CEFu, 0x3C39F45Au, 0x3E047E1Au, 0xBDED178Du, 0xBE37A14Du}},
      {"fq5p5",  Fitq2Code::FQ5P5,  256, 25288u, 0x0031CC90u, {0x3E40A37Au, 0xBC023C0Au, 0xBB2DA563u, 0xBE0FCCF6u, 0xBD92838Bu, 0x3E201477u, 0xBCC35A0Fu, 0x3DE9563Du}},
      {"fq6",    Fitq2Code::FQ6,    256, 29928u, 0x003A3862u, {0xBD9FF04Eu, 0x3E65E96Fu, 0xBE06F2C1u, 0xBE897283u, 0xBE86F2C1u, 0xBE01F33Fu, 0xBDEFE875u, 0x3DD1EB67u}},
      {"fq0p5",  Fitq2Code::FQ0P5,   64,    98u, 0x00000B49u, {0x3D540657u, 0x3D540657u, 0x3E1F04C2u, 0x3D540657u, 0x3D540657u, 0xBE1F04C2u, 0x3D540657u, 0xBD540657u}},
      {"fq0p75", Fitq2Code::FQ0P75, 192,   197u, 0x00004631u, {0x3E34A48Fu, 0x00000000u, 0x00000000u, 0x3E34A48Fu, 0x00000000u, 0x00000000u, 0xBE34A48Fu, 0x3E34A48Fu}},
      {"fq1",    Fitq2Code::FQ1,    160,  1132u, 0x000169AFu, {0x3D9386CFu, 0xBE22477Eu, 0xBDCE8989u, 0xBE3FC8DAu, 0x3DCE8989u, 0xBE22477Eu, 0x3E3FC8DAu, 0xBE22477Eu}},
      {"fq5p5",  Fitq2Code::FQ5P5,  128, 12327u, 0x000C70C1u, {0x3C97F0B7u, 0x3D9D5DE2u, 0xBE6C0CD2u, 0xBB2DA563u, 0xBDC8C73Au, 0x3D9D5DE2u, 0xBDDE7BE6u, 0xBE912841u}},
  };

  for (const auto& gv : kVectors) {
    const auto* sp = fitq2_code_spec(gv.code);
    const auto words = deterministic_golden_words(*sp, gv.ring_vals);
    check(check_ring_pad_bits(words.data(), 1, gv.ring_vals, *sp),
          std::format("pad ok {}/{}", gv.name, gv.ring_vals));
    std::array<uint8_t, 256> q{};
    decode_ring(words.data(), gv.ring_vals, *sp, q.data());

    uint32_t sum = 0, chk = 0;
    bool range_ok = true;
    for (int i = 0; i < gv.ring_vals; ++i) {
      if (q[static_cast<size_t>(i)] > sp->q_max) range_ok = false;
      sum += q[static_cast<size_t>(i)];
      chk += static_cast<uint32_t>(i + 1) * q[static_cast<size_t>(i)];
    }
    check(range_ok, std::format("q range {}/{}", gv.name, gv.ring_vals));
    check(sum == gv.exp_sum, std::format("sum {}/{}: got {} want {}", gv.name, gv.ring_vals, sum, gv.exp_sum));
    check(chk == gv.exp_chk, std::format("chk {}/{}: got {:08X} want {:08X}", gv.name, gv.ring_vals, chk, gv.exp_chk));

    const float u = default_unit_f32(*sp);
    const float sr = 0.1375f;
    for (int i = 0; i < 8; ++i) {
      const float wf = dequant_q_f32(q[static_cast<size_t>(i)], *sp, u, sr);
      check(f32_to_u32_bits(wf) == gv.exp_w8[i],
            std::format("w[{}] bit-exact {}/{}", i, gv.name, gv.ring_vals));
    }

    // Signed-i8 factored-centre dot equivalence + dropped-centre control across all 19 vectors
    int64_t dot_u = 0, dot_s = 0, sum_a = 0;
    const bool x128 = needs_xor_128(*sp);
    for (int i = 0; i < gv.ring_vals; ++i) {
      int8_t av = static_cast<int8_t>((i * 7 - 31) % 61);
      if (av == 0) av = 1;
      sum_a += av;
      dot_u += static_cast<int64_t>(q[static_cast<size_t>(i)]) * av;
      dot_s += static_cast<int64_t>(q_to_s8(q[static_cast<size_t>(i)], x128)) * av;
    }
    const double exact_u = static_cast<double>(dot_u) - static_cast<double>(sp->centre) * static_cast<double>(sum_a);
    const double exact_s = static_cast<double>(dot_s) - effective_centre_s8_f64(*sp) * static_cast<double>(sum_a);
    check(std::fabs(exact_u - exact_s) < 1e-9, std::format("signed-i8 eq {}/{}", gv.name, gv.ring_vals));
    if (sum_a != 0) {
      check(std::fabs(static_cast<double>(dot_u) - exact_u) > 1e-6,
            std::format("dropped-centre control {}/{}", gv.name, gv.ring_vals));
    }
  }

  // Pad-bit & V=16 width refusals (FORMAT.md §3 + check_spec_20.py)
  {
    std::array<uint32_t, 4> b{};
    check(!check_ring_pad_bits(b.data(), 1, 32, Fitq2Code::FQ0P5), "V=16 fq0p5 nvals=32 refused");
    check(!check_ring_pad_bits(b.data(), 1, 96, Fitq2Code::FQ0P5), "V=16 fq0p5 nvals=96 refused");
    check(!check_ring_pad_bits(b.data(), 1, 32, Fitq2Code::FQ0P75), "V=16 fq0p75 nvals=32 refused");
    check(!check_ring_pad_bits(b.data(), 1, 96, Fitq2Code::FQ0P75), "V=16 fq0p75 nvals=96 refused");
  }
  {
    std::array<uint32_t, 8> b{};
    b[7] = 1u;  // fq2p5 nvals=96: ns=24, B=240, wc=8, cpad=16
    check(!check_ring_pad_bits(b.data(), 1, 96, Fitq2Code::FQ2P5), "fq2p5/96 coarse pad bit refused");
  }
  {
    std::array<uint32_t, 8> b{};
    b[5] = 1u;  // fq1p75 nvals=96: ns=24, B=168, wc=6, cpad=24
    check(!check_ring_pad_bits(b.data(), 1, 96, Fitq2Code::FQ1P75), "fq1p75/96 coarse pad bit refused");
  }
  {
    std::array<uint32_t, 24> b{};
    check(!check_ring_pad_bits(b.data(), 1, 112, Fitq2Code::FQ5), "fq5 nvals=112 non-32 refused");
  }
  // Half-group fine tail pad checks (ns % 8 == 4 -> ns = 12 for fq3 f_bits=1 and fq5 f_bits=3)
  {
    const auto* sp3 = fitq2_code_spec(Fitq2Code::FQ3);
    const auto rc3 = ring_word_counts(12, *sp3);  // wc=3, wf=2
    std::vector<uint32_t> b(static_cast<size_t>(rc3.total()), 0u);
    check(check_ring_pad_bits_steps(b.data(), 1, 12, *sp3), "fq3 ns=12 clean half-group fine tail ok");
    b[static_cast<size_t>(rc3.w_c + rc3.w_f - 1)] = 0x10000000u;  // in 0xF0F0F0F0
    check(!check_ring_pad_bits_steps(b.data(), 1, 12, *sp3), "fq3 ns=12 bad 0xF0F0F0F0 fine tail refused");
  }
  {
    const auto* sp5 = fitq2_code_spec(Fitq2Code::FQ5);
    const auto rc5 = ring_word_counts(12, *sp5);  // wc=3, wf=5
    std::vector<uint32_t> b(static_cast<size_t>(rc5.total()), 0u);
    check(check_ring_pad_bits_steps(b.data(), 1, 12, *sp5), "fq5 ns=12 clean half-group fine tail ok");
    b[static_cast<size_t>(rc5.w_c + rc5.w_f - 2)] = 0x40000000u;  // in 0xC0C0C0C0
    check(!check_ring_pad_bits_steps(b.data(), 1, 12, *sp5), "fq5 ns=12 bad 0xC0C0C0C0 fine tail (w-2) refused");
    b[static_cast<size_t>(rc5.w_c + rc5.w_f - 2)] = 0u;
    b[static_cast<size_t>(rc5.w_c + rc5.w_f - 1)] = 0x00000080u;  // in 0xC0C0C0C0
    check(!check_ring_pad_bits_steps(b.data(), 1, 12, *sp5), "fq5 ns=12 bad 0xC0C0C0C0 fine tail (w-1) refused");
  }
}

// ---- 2. Normative float-free v2 weights_sha256 test vector (FORMAT.md §1.2) ----

void test_normative_weights_sha256_v2() {
  const std::string tsha =
      R"({"L0.in.q":"1111111111111111111111111111111111111111111111111111111111111111",)"
      R"("model.layers.0.self_attn.q_proj.weight":"2222222222222222222222222222222222222222222222222222222222222222"})";
  const std::string tensors_single =
      R"({"L0.in.q":{"block":16,"kind":"signs","layer":0,"n":16,"parts":{"bits":"L0.in.q.signs"},"role":"signs","shape":[16],"shard":0},)"
      R"("model.layers.0.self_attn.q_proj.weight":{"code":"fq0p5","effort":"1x","kind":"packed","layer":0,)"
      R"("parts":{"s_row":"model.layers.0.self_attn.q_proj.weight.s_row","streams":"model.layers.0.self_attn.q_proj.weight.streams"},)"
      R"("role":"attn","rot_in":16,"rot_out":1,"shape":[16,16],"shard":0,"sign_in":"L0.in.q","tile_order":"input_major","unit":0.7529288530349731}})";
  const std::string tensors_sharded =
      R"({"L0.in.q":{"block":16,"kind":"signs","layer":0,"n":16,"parts":{"bits":"L0.in.q.signs"},"role":"signs","shape":[16],"shard":0},)"
      R"("model.layers.0.self_attn.q_proj.weight":{"code":"fq0p5","effort":"1x","kind":"packed","layer":0,)"
      R"("parts":{"s_row":"model.layers.0.self_attn.q_proj.weight.s_row","streams":"model.layers.0.self_attn.q_proj.weight.streams"},)"
      R"("role":"attn","rot_in":16,"rot_out":1,"shape":[16,16],"shard":1,"sign_in":"L0.in.q","tile_order":"input_major","unit":0.7529288530349731}})";

  const std::string expected_pre =
      R"({"tensor_sha256":{"L0.in.q":"1111111111111111111111111111111111111111111111111111111111111111",)"
      R"("model.layers.0.self_attn.q_proj.weight":"2222222222222222222222222222222222222222222222222222222222222222"},)"
      R"("tensors":{"L0.in.q":{"block":16,"kind":"signs","layer":0,"n":16,"role":"signs","shape":[16]},)"
      R"("model.layers.0.self_attn.q_proj.weight":{"code":"fq0p5","effort":"1x","kind":"packed","layer":0,"role":"attn",)"
      R"("rot_in":16,"rot_out":1,"shape":[16,16],"sign_in":"L0.in.q","tile_order":"input_major","unit":"3f40bff2"}}})";
  const std::string expected_sha = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57";

  const std::string got_pre = vx::fitq2::canonical_weights_preimage_v2(tsha, tensors_single);
  const std::string got_single = vx::fitq2::compute_weights_sha256_v2(tsha, tensors_single);
  const std::string got_sharded = vx::fitq2::compute_weights_sha256_v2(tsha, tensors_sharded);
  check(got_pre == expected_pre, "normative v2 weights_sha256 preimage exact");
  check(got_single == expected_sha, "normative v2 weights_sha256 single exact");
  check(got_sharded == expected_sha, "normative v2 weights_sha256 sharded layout-invariant exact");
}

// ---- 3. Block-128 A8 ties-to-even + 1e-8 floor + rotated factored-centre dot equivalence ----

void test_a8_block128_and_unrotate_equivalence() {
  using namespace vx::fitq2;
  std::fesetround(FE_TONEAREST);

  // Exact ties-to-even + 1e-8 floor test (matching check_spec_20.py)
  std::array<float, 256> x{};
  x[0] = 127.0f;
  x[1] = 0.5f;   // ties to even -> 0
  x[2] = 1.5f;   // ties to even -> 2
  x[3] = 2.5f;   // ties to even -> 2
  x[4] = -0.5f;  // ties to even -> 0
  x[5] = -1.5f;  // ties to even -> -2
  x[6] = -2.5f;  // ties to even -> -2
  x[7] = -127.0f;
  for (int i = 8; i < 128; ++i) {
    x[static_cast<size_t>(i)] = static_cast<float>(std::sin(static_cast<double>(i) * 1.3) * 37.25);
  }
  // Block 1 (x[128..255]) is all zero -> exercises 1e-8f floor.

  std::array<int8_t, 256> a{};
  std::array<float, 2> sc{};
  std::array<int32_t, 2> bsum{};
  quantize_a8_block128(x.data(), 256, a.data(), sc.data(), bsum.data());

  check(a[0] == 127 && a[1] == 0 && a[2] == 2 && a[3] == 2 &&
            a[4] == 0 && a[5] == -2 && a[6] == -2 && a[7] == -127,
        "A8 block-128 exact round-to-nearest-even ties");
  check(f32_to_u32_bits(sc[0]) == f32_to_u32_bits(1.0f), "A8 block 0 scale == 1.0f exact");
  check(f32_to_u32_bits(sc[1]) == f32_to_u32_bits(1e-8f / 127.0f), "A8 block 1 1e-8 floor scale exact");
  bool blk1_zero = true;
  for (int i = 128; i < 256; ++i) {
    if (a[static_cast<size_t>(i)] != 0) blk1_zero = false;
  }
  check(blk1_zero && bsum[1] == 0, "A8 block 1 all-zero codes & sum");
  check(effective_a8_block_size(512, 128) == 128, "effective_a8_block_size(512, 128) == 128");
  check(effective_a8_block_size(96, 128) == 32, "effective_a8_block_size(96, 128) == 32");
  check(effective_a8_block_size(512, 0) == 512, "effective_a8_block_size(512, null) == 512");

  // Unrotation + factored-centre signed-i8 vs FP32 unrotated dot equivalence across ALL 15 codes!
  const int N = 16, K = 32, rot_in = 32, rot_out = 16;
  const uint32_t sig_in[1] = {0xA55A1234u};
  const uint32_t sig_out[1] = {0x00009632u};
  std::vector<float> xv(static_cast<size_t>(K));
  for (int c = 0; c < K; ++c) xv[static_cast<size_t>(c)] = std::cos(static_cast<float>(c) * 0.27f);

  // Rotate x -> x_rot, then quantize with exact scale so x_deq == x_rot_q * sc matches both paths cleanly
  std::vector<float> x_rot(static_cast<size_t>(K));
  rotate_activations_fp64_to_fp32(xv.data(), 1, K, sig_in, rot_in, x_rot.data());
  std::vector<int8_t> x_q(static_cast<size_t>(K));
  float x_sc = 0.0f;
  int32_t x_sum = 0;
  quantize_a8_blocks(x_rot.data(), K, K, x_q.data(), &x_sc, &x_sum);
  // Build the exact quantized rotated input in original basis: x_q_orig = diag(s_in) * H_{rot_in} * (x_q * x_sc)
  std::vector<float> x_rot_deq(static_cast<size_t>(K));
  for (int c = 0; c < K; ++c) x_rot_deq[static_cast<size_t>(c)] = static_cast<float>(x_q[static_cast<size_t>(c)]) * x_sc;
  std::vector<float> x_orig_deq(static_cast<size_t>(K));
  unrotate_activations_fp64_to_fp32(x_rot_deq.data(), 1, K, sig_in, rot_in, x_orig_deq.data());

  for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
    const auto& sp = kFitq2CodeSpecs[ci];
    const auto w0 = deterministic_golden_words(sp, 256);
    std::vector<uint8_t> q_mat(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::array<uint8_t, 256> qt0{}, qt1{};
    decode_ring(w0.data(), 256, sp, qt0.data());
    auto w1 = w0;
    w1[0] ^= 0x5A5AA5A5u;
    decode_ring(w1.data(), 256, sp, qt1.data());
    for (int r = 0; r < 16; ++r) {
      std::memcpy(q_mat.data() + r * K + 0, qt0.data() + r * 16, 16);
      std::memcpy(q_mat.data() + r * K + 16, qt1.data() + r * 16, 16);
    }
    const float unit = default_unit_f32(sp);
    std::vector<float> s_row(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) s_row[static_cast<size_t>(r)] = 0.05f + 0.01f * static_cast<float>(r);

    std::vector<float> w_rot(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
      for (int c = 0; c < K; ++c) {
        w_rot[static_cast<size_t>(r * K + c)] = dequant_q_f32(q_mat[static_cast<size_t>(r * K + c)], sp, unit, s_row[static_cast<size_t>(r)]);
      }
    }
    std::vector<float> w_orig(static_cast<size_t>(N) * static_cast<size_t>(K));
    unrotate_matrix_fp64_to_fp32(w_rot.data(), N, K, sig_in, rot_in, sig_out, rot_out, w_orig.data());

    // Path A: Signed-i8 factored-centre epilogue + output unrotation
    std::vector<float> y_rot_s8(static_cast<size_t>(N));
    const bool x128 = needs_xor_128(sp);
    const double eff_c = effective_centre_s8_f64(sp);
    for (int r = 0; r < N; ++r) {
      int32_t acc = 0;
      for (int c = 0; c < K; ++c) {
        acc += static_cast<int32_t>(q_to_s8(q_mat[static_cast<size_t>(r * K + c)], x128)) *
               static_cast<int32_t>(x_q[static_cast<size_t>(c)]);
      }
      y_rot_s8[static_cast<size_t>(r)] = factored_centre_epilogue_f64_to_f32(
          &acc, &x_sc, &x_sum, 1, s_row[static_cast<size_t>(r)], unit, eff_c);
    }
    std::vector<float> y_s8(static_cast<size_t>(N));
    unrotate_activations_fp64_to_fp32(y_rot_s8.data(), 1, N, sig_out, rot_out, y_s8.data());

    // Path B: Direct FP32 unrotated W_orig * x_orig_deq
    double max_err = 0.0;
    for (int r = 0; r < N; ++r) {
      double y_ref = 0.0;
      for (int c = 0; c < K; ++c) {
        y_ref += static_cast<double>(w_orig[static_cast<size_t>(r * K + c)]) *
                 static_cast<double>(x_orig_deq[static_cast<size_t>(c)]);
      }
      max_err = std::max(max_err, std::fabs(static_cast<double>(y_s8[static_cast<size_t>(r)]) - y_ref));
    }
    check(max_err < 1e-5, std::format("signed-i8 factored-centre vs FP32 unrotated {}", sp.name));
  }
}

// ---- 4. Synthetic Container v2 writer/reader roundtrip (single + multi-shard) + fault injection ----

struct SyntheticPart {
  std::string part_name;
  std::string st_name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

struct SyntheticTensor {
  std::string name;
  int shard = 0;
  json meta_fields;  // kind, layer, role, shape, extra fields (without parts/shard)
  std::vector<SyntheticPart> parts;
};

void write_file_bytes(const fs::path& p, const void* data, size_t n) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot open for write: " + vx::platform::path_to_utf8(p));
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
}

void write_file_str(const fs::path& p, std::string_view s) {
  write_file_bytes(p, s.data(), s.size());
}

struct SyntheticV2Options {
  bool multi_shard = false;
  bool bad_sig = false;
  bool bad_pad_nonzero = false;
  bool add_unknown_req_feat = false;
  bool set_partial = false;
  bool set_trim = false;
  bool add_forbidden_sizes = false;
  bool bad_a8_block = false;
  bool null_a8_block = false;
  bool use_legacy_t4 = false;
  bool use_retired_kind = false;
  bool bad_subnormal_srow = false;
  bool bad_source_filename = false;
  bool tamper_source_file = false;
  bool add_ambiguous_fitq1 = false;
};

void write_synthetic_v2_folder(const fs::path& dir, const SyntheticV2Options& opt) {
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  using namespace vx::fitq2;
  const auto* sp0p5 = fitq2_code_spec(Fitq2Code::FQ0P5);
  const auto* sp5 = fitq2_code_spec(Fitq2Code::FQ5);

  // Build deterministic logical tensors covering ALL 6 storage kinds!
  std::vector<SyntheticTensor> tensors;

  // 1. signs: L0.in.x (n=16, block=16)
  {
    uint32_t sbits = 0x0000A55Au;
    std::vector<uint8_t> sb(4);
    std::memcpy(sb.data(), &sbits, 4);
    tensors.push_back({
        "L0.in.x",
        0,
        {{"kind", "signs"}, {"layer", 0}, {"role", "signs"}, {"shape", {16}}, {"n", 16}, {"block", 16}},
        {{"bits", "L0.in.x.signs", "U32", {1}, std::move(sb)}},
    });
  }

  // 2. packed: non-square 32x16 (input-major [K/16, N/16, W] = [1, 2, 4])
  {
    const auto wt0 = deterministic_golden_words(*sp0p5, 256);
    auto wt1 = wt0;
    wt1[0] ^= 0xA5A55A5Au;
    std::vector<uint8_t> st_bytes(static_cast<size_t>(2 * sp0p5->W) * 4u);
    std::memcpy(st_bytes.data(), wt0.data(), static_cast<size_t>(sp0p5->W) * 4u);
    std::memcpy(st_bytes.data() + static_cast<size_t>(sp0p5->W) * 4u, wt1.data(), static_cast<size_t>(sp0p5->W) * 4u);
    std::vector<uint8_t> srow_bytes(32u * 4u);
    for (int i = 0; i < 32; ++i) {
      float v = 0.05f + 0.005f * static_cast<float>(i);
      uint32_t bits = f32_to_u32_bits(v);
      if (opt.bad_subnormal_srow && i == 3) bits = 0x00000001u;  // subnormal!
      std::memcpy(srow_bytes.data() + static_cast<size_t>(i) * 4u, &bits, 4);
    }
    uint32_t osbits = 0x5A5AA5A5u;
    std::vector<uint8_t> os_bytes(4);
    std::memcpy(os_bytes.data(), &osbits, 4);
    const std::string code_str = opt.use_legacy_t4 ? "t4" : "fq0p5";
    tensors.push_back({
        "model.layers.0.self_attn.k_proj.weight",
        opt.multi_shard ? 1 : 0,
        {{"kind", "packed"},
         {"layer", 0},
         {"role", "attn"},
         {"shape", {32, 16}},
         {"code", code_str},
         {"effort", "1x"},
         {"unit", static_cast<double>(default_unit_f32(*sp0p5))},
         {"rot_in", 16},
         {"rot_out", 16},
         {"sign_in", "L0.in.x"},
         {"tile_order", "input_major"}},
        {
            {"out_signs", "model.layers.0.self_attn.k_proj.weight.out_signs", "U32", {1}, std::move(os_bytes)},
            {"s_row", "model.layers.0.self_attn.k_proj.weight.s_row", "F32", {32}, std::move(srow_bytes)},
            {"streams", "model.layers.0.self_attn.k_proj.weight.streams", "U32", {1, 2, sp0p5->W}, std::move(st_bytes)},
        },
    });
  }

  // 3. plain8: 16x16
  {
    std::vector<uint8_t> q8 = det_bytes("syn-plain8", 256);
    std::vector<uint8_t> srow_bytes(16u * 4u);
    for (int i = 0; i < 16; ++i) {
      float v = 0.02f + 0.01f * static_cast<float>(i);
      std::memcpy(srow_bytes.data() + static_cast<size_t>(i) * 4u, &v, 4);
    }
    tensors.push_back({
        "model.layers.0.self_attn.q_proj.weight",
        opt.multi_shard ? 1 : 0,
        {{"kind", opt.use_retired_kind ? "plain6" : "plain8"},
         {"layer", 0},
         {"role", "attn"},
         {"shape", {16, 16}},
         {"rot_in", 16},
         {"rot_out", 1},
         {"sign_in", "L0.in.x"}},
        {
            {"s_row", "model.layers.0.self_attn.q_proj.weight.s_row", "F32", {16}, std::move(srow_bytes)},
            {"u8", "model.layers.0.self_attn.q_proj.weight.q", "U8", {16, 16}, std::move(q8)},
        },
    });
  }

  // 4. int8row: 4x32
  {
    std::vector<uint8_t> q8 = det_bytes("syn-int8row", 4 * 32);
    std::vector<uint8_t> sc(4u * 2u);
    const uint16_t h1 = 0x3C00u;  // 1.0 in fp16
    for (int i = 0; i < 4; ++i) std::memcpy(sc.data() + static_cast<size_t>(i) * 2u, &h1, 2);
    tensors.push_back({
        "model.embed_tokens.int8.weight",
        opt.multi_shard ? 1 : 0,
        {{"kind", "int8row"}, {"layer", 0}, {"role", "table"}, {"shape", {4, 32}}},
        {
            {"scale", "model.embed_tokens.int8.weight.scales", "F16", {4}, std::move(sc)},
            {"u8", "model.embed_tokens.int8.weight.q", "U8", {4, 32}, std::move(q8)},
        },
    });
  }

  // 5. packedrow: 2x96 with fq5 (short tail ring, 96 values)
  {
    const auto w96 = deterministic_golden_words(*sp5, 96);
    const int rw = row_words(96, *sp5);
    std::vector<uint8_t> st_bytes(static_cast<size_t>(2 * rw) * 4u);
    std::memcpy(st_bytes.data(), w96.data(), static_cast<size_t>(rw) * 4u);
    std::memcpy(st_bytes.data() + static_cast<size_t>(rw) * 4u, w96.data(), static_cast<size_t>(rw) * 4u);
    std::vector<uint8_t> sc(2u * 2u);
    const uint16_t h05 = 0x3800u;  // 0.5 in fp16
    std::memcpy(sc.data(), &h05, 2);
    std::memcpy(sc.data() + 2, &h05, 2);
    tensors.push_back({
        "model.embed_tokens.fq5.weight",
        0,
        {{"kind", "packedrow"},
         {"layer", 0},
         {"role", "table"},
         {"shape", {2, 96}},
         {"code", "fq5"},
         {"effort", "1x"},
         {"unit", static_cast<double>(default_unit_f32(*sp5))}},
        {
            {"scale", "model.embed_tokens.fq5.weight.scales", "F16", {2}, std::move(sc)},
            {"streams", "model.embed_tokens.fq5.weight.streams", "U32", {2, rw}, std::move(st_bytes)},
        },
    });
  }

  // 6. exact: BF16 norm + BOOL flag
  {
    std::vector<uint8_t> bf(16u * 2u);
    const uint16_t one_bf16 = 0x3F80u;
    for (int i = 0; i < 16; ++i) std::memcpy(bf.data() + static_cast<size_t>(i) * 2u, &one_bf16, 2);
    tensors.push_back({
        "model.layers.0.input_layernorm.weight",
        0,
        {{"kind", "exact"}, {"layer", 0}, {"role", "norm"}, {"shape", {16}}, {"dtype", "BF16"}},
        {{"data", "model.layers.0.input_layernorm.weight", "BF16", {16}, std::move(bf)}},
    });
    std::vector<uint8_t> bflag = {0, 1, 1, 0, 1, 0, 0, 1};
    tensors.push_back({
        "model.layers.0.mask_flag",
        0,
        {{"kind", "exact"}, {"layer", 0}, {"role", "norm"}, {"shape", {8}}, {"dtype", "BOOL"}},
        {{"data", "model.layers.0.mask_flag", "BOOL", {8}, std::move(bflag)}},
    });
  }

  const int num_shards = opt.multi_shard ? 2 : 1;
  auto shard_fname = [&](int si) -> std::string {
    if (!opt.multi_shard) return "model.safetensors";
    return std::format("model-{:05d}-of-{:05d}.safetensors", si + 1, num_shards);
  };

  json weight_map = json::object();
  json tensor_sha256 = json::object();
  json tensors_j = json::object();
  json shards_j = json::array();

  std::vector<std::vector<const SyntheticPart*>> per_shard_parts(static_cast<size_t>(num_shards));
  for (auto& t : tensors) {
    std::sort(t.parts.begin(), t.parts.end(), [](const SyntheticPart& a, const SyntheticPart& b) {
      return a.part_name < b.part_name;
    });
    vx::core::Sha256 th;
    json pmap = json::object();
    const std::string sfn = shard_fname(t.shard);
    for (const auto& p : t.parts) {
      th.update(p.bytes.data(), p.bytes.size());
      pmap[p.part_name] = p.st_name;
      weight_map[p.st_name] = sfn;
      per_shard_parts[static_cast<size_t>(t.shard)].push_back(&p);
    }
    tensor_sha256[t.name] = th.hex();
    json rec = t.meta_fields;
    rec["parts"] = pmap;
    rec["shard"] = t.shard;
    tensors_j[t.name] = std::move(rec);
  }

  // Write each shard with strict 256B + 16 KiB zero-copy alignment.
  uint64_t total_payload = 0;
  for (int si = 0; si < num_shards; ++si) {
    auto& plist = per_shard_parts[static_cast<size_t>(si)];
    auto is_aligned_p = [](const SyntheticPart* p) {
      auto ew = [&](std::string_view suf) {
        return p->st_name.size() >= suf.size() &&
               p->st_name.substr(p->st_name.size() - suf.size()) == suf;
      };
      return p->bytes.size() >= 256 || ew(".streams") || ew(".q") || ew(".s_row") || ew(".scales");
    };
    std::vector<const SyntheticPart*> big, small;
    for (const auto* p : plist) (is_aligned_p(p) ? big : small).push_back(p);
    std::sort(big.begin(), big.end(), [](auto* a, auto* b) { return a->st_name < b->st_name; });
    std::sort(small.begin(), small.end(), [](auto* a, auto* b) { return a->st_name < b->st_name; });
    std::vector<const SyntheticPart*> ordered = big;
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
      if (is_aligned_p(p) && (body.size() % 256) != 0) {
        const size_t gap = 256 - (body.size() % 256);
        const uint64_t s0 = body.size();
        body.resize(body.size() + gap, 0u);
        st_hdr[std::format("__fitq_pad_{}", pad_i++)] = {
            {"dtype", "U8"}, {"shape", {static_cast<int64_t>(gap)}}, {"data_offsets", {s0, s0 + gap}}};
      }
      const uint64_t s0 = body.size();
      body.insert(body.end(), p->bytes.begin(), p->bytes.end());
      st_hdr[p->st_name] = {
          {"dtype", p->dtype}, {"shape", p->shape}, {"data_offsets", {s0, s0 + p->bytes.size()}}};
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
      if (st_hdr.contains("__fitq_shard_pad")) {
        body.resize(body.size() + static_cast<size_t>(tpad), 0u);
        if (opt.bad_pad_nonzero && si == 0) {
          body.back() = 0x01u;
        }
      }
    }

    std::vector<uint8_t> file_buf;
    file_buf.reserve(doff + body.size());
    append_u64_le(file_buf, raw_h.size());
    file_buf.insert(file_buf.end(), raw_h.begin(), raw_h.end());
    file_buf.insert(file_buf.end(), body.begin(), body.end());
    total_payload += body.size();

    const std::string sfn = shard_fname(si);
    write_file_bytes(dir / sfn, file_buf.data(), file_buf.size());
    shards_j.push_back({
        {"bytes", file_buf.size()},
        {"data_offset", doff},
        {"file", sfn},
        {"sha256", vx::core::sha256_hex(file_buf.data(), file_buf.size())},
    });
  }

  // Write model.safetensors.index.json
  json idx_doc = {{"metadata", {{"total_size", total_payload}}}, {"weight_map", weight_map}};
  write_file_str(dir / "model.safetensors.index.json", idx_doc.dump(2) + "\n");

  // Write companion config.json in meta.source_files
  const std::string cfg_str =
      R"({"model_type":"fitq2_syn","quantization_config":{"quant_method":"fitq","version":"2.0","tile_order":"input_major","manifest":"fitq_manifest.json"}})";
  write_file_str(dir / "config.json", cfg_str);
  json source_files = json::object();
  source_files["config.json"] = {
      {"bytes", cfg_str.size()},
      {"sha256", vx::core::sha256_hex(cfg_str.data(), cfg_str.size())},
  };
  if (opt.bad_source_filename) {
    source_files["../escape.json"] = {{"bytes", 0}, {"sha256", std::string(64, 'a')}};
  }
  if (opt.tamper_source_file) {
    write_file_str(dir / "config.json", cfg_str + " ");
  }

  const std::string wsha = vx::fitq2::compute_weights_sha256_v2(tensor_sha256.dump(), tensors_j.dump());
  json meta = {
      {"model", {{"model_type", "fitq2_syn"}, {"config_sha256", vx::core::sha256_hex(cfg_str.data(), cfg_str.size())}}},
      {"names",
       {{"embedding", "model.embed_tokens.weight"},
        {"experts", "mlp.experts"},
        {"head", "lm_head.weight"},
        {"layers", "model.layers."}}},
      {"partial", nullptr},
      {"shards", shards_j},
      {"signature", std::string(64, '0')},
      {"snapshot", "2.0"},
      {"source_files", source_files},
      {"tensor_sha256", tensor_sha256},
      {"weights_sha256", wsha},
  };
  if (opt.null_a8_block) {
    meta["a8_block_size"] = nullptr;
  } else if (opt.bad_a8_block) {
    meta["a8_block_size"] = 24;
  } else {
    meta["a8_block_size"] = 128;
  }
  if (opt.add_unknown_req_feat) {
    meta["required_features"] = json::array({"future_v3_codec"});
  }
  if (opt.set_partial) {
    meta["partial"] = {{"layers", json::array({0})}};
  }
  if (opt.set_trim) {
    meta["trim"] = {{"layers", 1}, {"of", 4}};
  }
  if (opt.add_forbidden_sizes) {
    meta["sizes"] = json::object();
  }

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
  std::string sig = vx::core::sha256_hex(raw_man.data(), raw_man.size());
  if (opt.bad_sig) sig[0] = (sig[0] == '0') ? '1' : '0';
  raw_man.replace(pos + sig_pat.size(), 64, sig);
  write_file_str(dir / "fitq_manifest.json", raw_man);

  if (opt.add_ambiguous_fitq1) {
    write_file_str(dir / "legacy.fitq", "FITQ");
  }
}

void test_synthetic_container_v2_and_faults() {
  using namespace vx::fitq2;
  const fs::path base = fs::temp_directory_path() / "vx_fitq2_conformance_tmp";
  std::error_code ec;
  fs::remove_all(base, ec);
  fs::create_directories(base, ec);

  // 1. Single-shard & multi-shard roundtrip + layout-invariant weights_sha256
  const fs::path d_single = base / "single";
  const fs::path d_sharded = base / "sharded";
  write_synthetic_v2_folder(d_single, SyntheticV2Options{.multi_shard = false});
  write_synthetic_v2_folder(d_sharded, SyntheticV2Options{.multi_shard = true});

  check(is_fitq2_dir(d_single), "is_fitq2_dir(single)");
  check(is_fitq2_dir(d_sharded), "is_fitq2_dir(sharded)");
  check(!is_fitq2_dir(base), "!is_fitq2_dir(non-fitq2 dir)");

  const auto m_single = Fitq2Model::open(d_single);
  const auto m_sharded = Fitq2Model::open(d_sharded);
  m_single.verify_all();
  m_sharded.verify_all();

  check(m_single.shards().size() == 1 && m_sharded.shards().size() == 2, "single=1 shard, sharded=2 shards");
  check(m_single.weights_sha256() == m_sharded.weights_sha256(),
        "layout-invariant weights_sha256 single == sharded");
  check(m_single.a8_block_size().has_value() && *m_single.a8_block_size() == 128, "a8_block_size == 128");
  check(!m_single.is_partial() && !m_single.is_trimmed(), "complete model flags");

  for (const auto& rec : m_single.records()) {
    m_single.verify_tensor_sha256(rec.name);
    m_sharded.verify_tensor_sha256(rec.name);
    const auto v1 = m_single.decode_tensor_to_fp32(rec.name, true);
    const auto v2 = m_sharded.decode_tensor_to_fp32(rec.name, true);
    check(v1.size() == v2.size(), std::format("decoded size single==sharded {}", rec.name));
    bool bits_eq = true;
    for (size_t i = 0; i < v1.size(); ++i) {
      if (f32_to_u32_bits(v1[i]) != f32_to_u32_bits(v2[i])) bits_eq = false;
    }
    check(bits_eq, std::format("decoded bits single==sharded {}", rec.name));
  }

  // 2. Planted 1-bit weight corruption in shard payload -> MUST fail verify_tensor_sha256 & verify_all!
  {
    const fs::path d_corrupt = base / "corrupt_1bit";
    write_synthetic_v2_folder(d_corrupt, SyntheticV2Options{.multi_shard = false});
    uint64_t flip_off = 0;
    {
      const auto m_pre = Fitq2Model::open(d_corrupt);
      const auto& krec = m_pre.require("model.layers.0.self_attn.k_proj.weight");
      flip_off = krec.streams.file_offset + 3ULL;
    }
    // Flip 1 bit directly inside model.safetensors (preserving valid header/alignment)
    {
      std::fstream f(d_corrupt / "model.safetensors", std::ios::binary | std::ios::in | std::ios::out);
      check(static_cast<bool>(f), "open corrupt_1bit model.safetensors for bit flip");
      f.seekg(static_cast<std::streamoff>(flip_off));
      char b = 0;
      f.read(&b, 1);
      b ^= 0x01;
      f.seekp(static_cast<std::streamoff>(flip_off));
      f.write(&b, 1);
      check(static_cast<bool>(f), "write flipped bit to corrupt_1bit model.safetensors");
    }
    const auto m_bad = Fitq2Model::open(d_corrupt);
    bool threw_lazy = false;
    try { m_bad.verify_tensor_sha256("model.layers.0.self_attn.k_proj.weight"); } catch (const std::exception&) { threw_lazy = true; }
    check(threw_lazy, "planted 1-bit payload corruption refused by verify_tensor_sha256");
    bool threw_all = false;
    try { m_bad.verify_all(); } catch (const std::exception&) { threw_all = true; }
    check(threw_all, "planted 1-bit payload corruption refused by verify_all");
    bool threw_open_h = false;
    try {
      OpenOptions oo;
      oo.verify_tensor_hashes = true;
      (void)Fitq2Model::open(d_corrupt, oo);
    } catch (const std::exception&) {
      threw_open_h = true;
    }
    check(threw_open_h, "planted 1-bit payload corruption refused by open(verify_tensor_hashes=true)");
  }

  // 3. Fail-closed refusal matrix
  auto expect_open_throw = [&](const char* label, const fs::path& p, const OpenOptions& oo = {}) {
    bool threw = false;
    try { (void)Fitq2Model::open(p, oo); } catch (const std::exception&) { threw = true; }
    check(threw, label);
  };

  {
    const fs::path p = base / "bad_sig";
    write_synthetic_v2_folder(p, SyntheticV2Options{.bad_sig = true});
    expect_open_throw("bad meta.signature refused", p);
  }
  {
    const fs::path p = base / "bad_pad";
    write_synthetic_v2_folder(p, SyntheticV2Options{.bad_pad_nonzero = true});
    expect_open_throw("non-zero __fitq_shard_pad refused", p);
  }
  {
    const fs::path p = base / "unknown_feat";
    write_synthetic_v2_folder(p, SyntheticV2Options{.add_unknown_req_feat = true});
    expect_open_throw("unknown meta.required_features refused", p);
  }
  {
    const fs::path p = base / "partial_ckpt";
    write_synthetic_v2_folder(p, SyntheticV2Options{.set_partial = true});
    expect_open_throw("meta.partial refused by default", p);
    OpenOptions oo;
    oo.allow_partial = true;
    const auto mp = Fitq2Model::open(p, oo);
    check(mp.is_partial() && mp.partial_layers() == std::vector<int>{0}, "meta.partial opens with allow_partial=true");
  }
  {
    const fs::path p = base / "trim_ckpt";
    write_synthetic_v2_folder(p, SyntheticV2Options{.set_trim = true});
    expect_open_throw("meta.trim refused by default", p);
    OpenOptions oo;
    oo.allow_trim = true;
    const auto mt = Fitq2Model::open(p, oo);
    check(mt.is_trimmed(), "meta.trim opens with allow_trim=true");
  }
  {
    const fs::path p = base / "forbidden_sizes";
    write_synthetic_v2_folder(p, SyntheticV2Options{.add_forbidden_sizes = true});
    expect_open_throw("forbidden meta.sizes refused", p);
  }
  {
    const fs::path p = base / "bad_a8";
    write_synthetic_v2_folder(p, SyntheticV2Options{.bad_a8_block = true});
    expect_open_throw("malformed meta.a8_block_size=24 refused", p);
  }
  {
    const fs::path p = base / "null_a8";
    write_synthetic_v2_folder(p, SyntheticV2Options{.null_a8_block = true});
    const auto mn = Fitq2Model::open(p);
    check(!mn.a8_block_size().has_value() && mn.effective_a8_block_size(512) == 512,
          "meta.a8_block_size=null accepted as whole-token A8");
  }
  {
    const fs::path p = base / "legacy_t4";
    write_synthetic_v2_folder(p, SyntheticV2Options{.use_legacy_t4 = true});
    expect_open_throw("legacy FITQ 1.0 code 't4' refused in v2", p);
  }
  {
    const fs::path p = base / "retired_plain6";
    write_synthetic_v2_folder(p, SyntheticV2Options{.use_retired_kind = true});
    expect_open_throw("retired kind 'plain6' refused in v2", p);
  }
  {
    const fs::path p = base / "subnormal_srow";
    write_synthetic_v2_folder(p, SyntheticV2Options{.bad_subnormal_srow = true});
    const auto ms = Fitq2Model::open(p);
    bool threw_val = false;
    try { ms.verify_all(); } catch (const std::exception&) { threw_val = true; }
    check(threw_val, "subnormal FP32 s_row refused by verify_all");
  }
  {
    const fs::path p = base / "bad_sf_path";
    write_synthetic_v2_folder(p, SyntheticV2Options{.bad_source_filename = true});
    expect_open_throw("unsafe meta.source_files '../escape.json' refused", p);
  }
  {
    const fs::path p = base / "tampered_sf";
    write_synthetic_v2_folder(p, SyntheticV2Options{.tamper_source_file = true});
    expect_open_throw("tampered meta.source_files config.json refused", p);
  }
  {
    const fs::path p = base / "ambiguous_fitq";
    write_synthetic_v2_folder(p, SyntheticV2Options{.add_ambiguous_fitq1 = true});
    expect_open_throw("ambiguous folder (fitq_manifest.json + legacy .fitq) refused", p);
  }

  fs::remove_all(base, ec);
}

// ---- 5. Minimal ZIP + NumPy .npy reader for VX_FITQ2_VECTORS_DIR/e2e_256x512/e2e_reference.npz ----

std::vector<uint8_t> base64_decode(std::string_view s) {
  static constexpr auto make_lut = []() {
    std::array<int8_t, 256> lut{};
    lut.fill(-1);
    for (int i = 0; i < 26; ++i) lut[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
    for (int i = 0; i < 26; ++i) lut[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) lut[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
    lut[static_cast<size_t>('+')] = 62;
    lut[static_cast<size_t>('/')] = 63;
    return lut;
  };
  static constexpr auto kLut = make_lut();
  std::vector<uint8_t> out;
  out.reserve((s.size() * 3) / 4);
  uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : s) {
    if (c == '=') break;
    const int8_t d = kLut[c];
    if (d == -1) continue;
    val = (val << 6) | static_cast<uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
      valb -= 8;
    }
  }
  return out;
}

struct NpyArray {
  std::string descr;
  std::vector<size_t> shape;
  std::vector<uint8_t> data;
};

NpyArray parse_npy(const std::vector<uint8_t>& buf) {
  if (buf.size() < 10 || std::memcmp(buf.data(), "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("invalid .npy magic");
  }
  const uint8_t major = buf[6];
  size_t hdr_len = 0;
  size_t hdr_off = 0;
  if (major == 1) {
    hdr_len = rd_u16_le(buf.data() + 8);
    hdr_off = 10;
  } else if (major == 2 || major == 3) {
    if (buf.size() < 12) throw std::runtime_error("truncated .npy v2 header");
    hdr_len = rd_u32_le(buf.data() + 8);
    hdr_off = 12;
  } else {
    throw std::runtime_error("unsupported .npy version");
  }
  if (hdr_off + hdr_len > buf.size()) throw std::runtime_error("truncated .npy payload");
  const std::string hdr(reinterpret_cast<const char*>(buf.data() + hdr_off), hdr_len);

  NpyArray arr;
  // Parse 'descr': '<f4'
  const size_t dp = hdr.find("'descr'");
  if (dp != std::string::npos) {
    const size_t q1 = hdr.find('\'', hdr.find(':', dp));
    const size_t q2 = (q1 != std::string::npos) ? hdr.find('\'', q1 + 1) : std::string::npos;
    if (q1 != std::string::npos && q2 != std::string::npos) {
      arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    }
  }
  // Parse 'shape': (4, 512)
  const size_t sp = hdr.find("'shape'");
  if (sp != std::string::npos) {
    const size_t p1 = hdr.find('(', sp);
    const size_t p2 = (p1 != std::string::npos) ? hdr.find(')', p1 + 1) : std::string::npos;
    if (p1 != std::string::npos && p2 != std::string::npos) {
      const std::string inside = hdr.substr(p1 + 1, p2 - p1 - 1);
      size_t idx = 0;
      while (idx < inside.size()) {
        while (idx < inside.size() && (inside[idx] == ' ' || inside[idx] == ',')) ++idx;
        if (idx >= inside.size()) break;
        size_t val = 0;
        while (idx < inside.size() && inside[idx] >= '0' && inside[idx] <= '9') {
          val = val * 10 + static_cast<size_t>(inside[idx++] - '0');
        }
        arr.shape.push_back(val);
      }
    }
  }
  arr.data.assign(buf.begin() + static_cast<std::ptrdiff_t>(hdr_off + hdr_len), buf.end());
  return arr;
}

std::map<std::string, NpyArray> load_npz(const fs::path& path) {
  vx::platform::MappedFile mf(path);
  const uint8_t* p = mf.data();
  const size_t n = static_cast<size_t>(mf.size());
  // Locate ZIP End of Central Directory record (0x06054b50)
  size_t eocd = std::string::npos;
  const size_t min_off = (n > 65557) ? (n - 65557) : 0;
  for (size_t i = n >= 22 ? (n - 22) : 0; ; --i) {
    if (i + 22 <= n && rd_u32_le(p + i) == 0x06054B50u) {
      eocd = i;
      break;
    }
    if (i == min_off) break;
  }
  if (eocd == std::string::npos) throw std::runtime_error("ZIP EOCD not found in .npz");
  const uint16_t n_entries = rd_u16_le(p + eocd + 10);
  const uint32_t cd_off = rd_u32_le(p + eocd + 16);

  std::map<std::string, NpyArray> out;
  size_t pos = cd_off;
  for (uint16_t ei = 0; ei < n_entries; ++ei) {
    if (pos + 46 > n || rd_u32_le(p + pos) != 0x02014B50u) {
      throw std::runtime_error("invalid ZIP central directory header");
    }
    const uint16_t method = rd_u16_le(p + pos + 10);
    const uint32_t comp_sz = rd_u32_le(p + pos + 20);
    const uint32_t uncomp_sz = rd_u32_le(p + pos + 24);
    const uint16_t fn_len = rd_u16_le(p + pos + 28);
    const uint16_t ex_len = rd_u16_le(p + pos + 30);
    const uint16_t cm_len = rd_u16_le(p + pos + 32);
    const uint32_t lfh_off = rd_u32_le(p + pos + 42);
    const std::string fname(reinterpret_cast<const char*>(p + pos + 46), fn_len);
    pos += 46u + fn_len + ex_len + cm_len;

    if (lfh_off + 30u > n || rd_u32_le(p + lfh_off) != 0x04034B50u) {
      throw std::runtime_error("invalid ZIP local file header");
    }
    const uint16_t l_fn = rd_u16_le(p + lfh_off + 26);
    const uint16_t l_ex = rd_u16_le(p + lfh_off + 28);
    const size_t data_off = static_cast<size_t>(lfh_off) + 30u + l_fn + l_ex;
    if (data_off + comp_sz > n) throw std::runtime_error("truncated ZIP entry data");

    std::vector<uint8_t> raw(uncomp_sz);
    if (method == 0) {
      if (comp_sz != uncomp_sz) throw std::runtime_error("ZIP stored size mismatch");
      std::memcpy(raw.data(), p + data_off, uncomp_sz);
    } else if (method == 8) {
      const int got = stbi_zlib_decode_noheader_buffer(
          reinterpret_cast<char*>(raw.data()), static_cast<int>(uncomp_sz),
          reinterpret_cast<const char*>(p + data_off), static_cast<int>(comp_sz));
      if (got != static_cast<int>(uncomp_sz)) {
        throw std::runtime_error("DEFLATE decompression failed for " + fname);
      }
    } else {
      throw std::runtime_error("unsupported ZIP compression method in .npz");
    }

    std::string key = fname;
    if (key.size() > 4 && key.substr(key.size() - 4) == ".npy") {
      key.resize(key.size() - 4);
    }
    out.emplace(std::move(key), parse_npy(raw));
  }
  return out;
}

// FORMAT.md §7.4 rowwise accuracy check (max|a - ref| <= 2^-22 * max|ref row|).
bool rowwise_ok(const float* a, const float* ref, int64_t rows, int64_t cols, double* margin_out = nullptr) {
  double max_margin = 0.0;
  constexpr double kTol = 1.0 / static_cast<double>(1 << 22);  // 2^-22
  for (int64_t r = 0; r < rows; ++r) {
    double max_d = 0.0;
    double max_r = 0.0;
    for (int64_t c = 0; c < cols; ++c) {
      const double av = static_cast<double>(a[r * cols + c]);
      const double rv = static_cast<double>(ref[r * cols + c]);
      if (!std::isfinite(av) || !std::isfinite(rv)) {
        if (margin_out) *margin_out = std::numeric_limits<double>::infinity();
        return false;
      }
      max_d = std::max(max_d, std::fabs(av - rv));
      max_r = std::max(max_r, std::fabs(rv));
    }
    if (max_r == 0.0) {
      if (max_d > 0.0) {
        if (margin_out) *margin_out = std::numeric_limits<double>::infinity();
        return false;
      }
    } else {
      max_margin = std::max(max_margin, max_d / (kTol * max_r));
    }
  }
  if (margin_out) *margin_out = max_margin;
  return max_margin <= 1.0;
}

// ---- 6. Extended official vectors_v2 suite (runs when VX_FITQ2_VECTORS_DIR is set) ----

void test_official_vectors_v2(const fs::path& vdir) {
  using namespace vx::fitq2;
  std::fesetround(FE_TONEAREST);

  const fs::path exp_path = vdir / "EXPECTED.json";
  check(fs::is_regular_file(exp_path), "vectors_v2/EXPECTED.json exists");
  if (!fs::is_regular_file(exp_path)) return;

  json expected_doc;
  {
    std::ifstream in(exp_path, std::ios::binary);
    expected_doc = json::parse(in);
  }
  const std::string want_wsha = "7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862";

  for (const char* entry_key : {"single", "sharded"}) {
    const fs::path cdir = vdir / entry_key;
    check(is_fitq2_dir(cdir), std::format("vectors_v2/{} is_fitq2_dir", entry_key));
    const auto m = Fitq2Model::open(cdir);
    m.verify_all();

    const json& ent = expected_doc.at("files").at(entry_key);
    check(m.num_tensors() == 33, std::format("vectors_v2/{}: 33 tensors", entry_key));
    check(m.weights_sha256() == want_wsha, std::format("vectors_v2/{}: weights_sha256 exact", entry_key));
    check(m.weights_sha256() == ent.at("weights_sha256").get<std::string>(),
          std::format("vectors_v2/{}: weights_sha256 matches EXPECTED.json", entry_key));
    check(m.manifest_bytes() == ent.at("bytes").get<uint64_t>(),
          std::format("vectors_v2/{}: manifest bytes", entry_key));
    check(vx::core::sha256_file(m.manifest_path()) == ent.at("file_sha256").get<std::string>(),
          std::format("vectors_v2/{}: manifest file_sha256", entry_key));

    const json& tens = ent.at("tensors");
    int checked = 0;
    for (auto it = tens.begin(); it != tens.end(); ++it) {
      const std::string& tname = it.key();
      const json& te = it.value();
      const TensorRecord& rec = m.require(tname);
      const std::string kind = te.at("kind").get<std::string>();
      check(kind == storage_kind_name(rec.kind), std::format("{}/{} kind", entry_key, tname));

      if (rec.kind == StorageKind::Packed || rec.kind == StorageKind::Plain8) {
        std::vector<float> rot_f32, orig_f32;
        m.decode_tensor_to_fp32(rec, rot_f32, false);
        m.decode_tensor_to_fp32(rec, orig_f32, true);
        const std::string rot_sha = vx::core::sha256_hex(rot_f32.data(), rot_f32.size() * sizeof(float));
        const std::string orig_sha = vx::core::sha256_hex(orig_f32.data(), orig_f32.size() * sizeof(float));
        check(rot_sha == te.at("rotated_f32_sha256").get<std::string>(),
              std::format("{}/{} rotated_f32_sha256", entry_key, tname));
        if (orig_sha != te.at("orig_f32_sha256").get<std::string>()) {
          const auto raw_ref = base64_decode(te.at("orig_f32_b64").get<std::string>());
          double mg = 0.0;
          const bool ok = (raw_ref.size() == orig_f32.size() * sizeof(float)) &&
                          rowwise_ok(orig_f32.data(), reinterpret_cast<const float*>(raw_ref.data()),
                                     rec.shape[0], rec.shape[1], &mg);
          check(ok, std::format("{}/{} orig_f32 rowwise margin={:.3g}", entry_key, tname, mg));
        }
      } else if (rec.kind == StorageKind::Int8Row || rec.kind == StorageKind::PackedRow) {
        std::vector<float> vals;
        m.decode_tensor_to_fp32(rec, vals, false);
        const std::string vsha = vx::core::sha256_hex(vals.data(), vals.size() * sizeof(float));
        check(vsha == te.at("values_f32_sha256").get<std::string>(),
              std::format("{}/{} values_f32_sha256", entry_key, tname));
      } else if (rec.kind == StorageKind::Exact) {
        const std::string rsha = vx::core::sha256_hex(m.data_ptr(rec), static_cast<size_t>(rec.data.nbytes));
        check(rsha == te.at("raw_sha256").get<std::string>(),
              std::format("{}/{} exact raw_sha256", entry_key, tname));
      } else if (rec.kind == StorageKind::Signs) {
        const uint8_t* bytes = m.signs_bits_bytes(rec);
        std::vector<uint8_t> neg(static_cast<size_t>(rec.n));
        for (int64_t i = 0; i < rec.n; ++i) {
          neg[static_cast<size_t>(i)] = static_cast<uint8_t>((bytes[i >> 3] >> (i & 7)) & 1u);
        }
        const std::string nsha = vx::core::sha256_hex(neg.data(), neg.size());
        check(nsha == te.at("neg_sha256").get<std::string>(),
              std::format("{}/{} signs neg_sha256", entry_key, tname));
      }
      ++checked;
    }
    std::printf("OK   vectors_v2/%s: %d/%zu tensors verified (weights_sha256=%s)\n",
                entry_key, checked, m.num_tensors(), m.weights_sha256().c_str());
  }

  // e2e_256x512 verification across all 15/15 codes!
  const fs::path e2e_dir = vdir / "e2e_256x512";
  const fs::path e2e_exp_path = e2e_dir / "e2e_expected.json";
  check(fs::is_regular_file(e2e_exp_path), "vectors_v2/e2e_256x512/e2e_expected.json exists");
  if (!fs::is_regular_file(e2e_exp_path)) return;

  json e2e_exp;
  {
    std::ifstream in(e2e_exp_path, std::ios::binary);
    e2e_exp = json::parse(in);
  }
  const auto m_e2e = Fitq2Model::open(e2e_dir);
  m_e2e.verify_all();
  check(m_e2e.weights_sha256() == e2e_exp.at("weights_sha256").get<std::string>(),
        "e2e_256x512 weights_sha256 exact");

  const fs::path npz_path = e2e_dir / e2e_exp.at("reference_npz").get<std::string>();
  check(vx::core::sha256_file(npz_path) == e2e_exp.at("reference_npz_sha256").get<std::string>(),
        "e2e_256x512 reference_npz_sha256 exact");
  const auto npz = load_npz(npz_path);

  const int64_t N = e2e_exp.at("shape")[0].get<int64_t>();
  const int64_t K = e2e_exp.at("shape")[1].get<int64_t>();
  const int64_t M = e2e_exp.at("batch").get<int64_t>();
  const int rot_in = e2e_exp.at("rot_in").get<int>();
  const int rot_out = e2e_exp.at("rot_out").get<int>();
  const int a8_b = e2e_exp.at("a8_block_size").get<int>();
  const int nb = static_cast<int>(K / a8_b);

  const auto& X_arr = npz.at("X");
  check(X_arr.data.size() == static_cast<size_t>(M * K) * sizeof(float), "e2e X byte size");
  const auto* X_ptr = reinterpret_cast<const float*>(X_arr.data.data());

  const TensorRecord& sig_in_rec = m_e2e.require(e2e_exp.at("sign_in").get<std::string>());
  std::vector<uint32_t> sig_in_words(static_cast<size_t>(sig_in_rec.bits.nbytes / 4ULL));
  const uint8_t* sig_in_bytes = m_e2e.signs_bits_bytes(sig_in_rec);
  for (size_t i = 0; i < sig_in_words.size(); ++i) sig_in_words[i] = rd_u32_le(sig_in_bytes + 4 * i);

  std::vector<float> X_rot(static_cast<size_t>(M * K));
  rotate_activations_fp64_to_fp32(X_ptr, M, K, sig_in_words.data(), rot_in, X_rot.data());
  {
    double mg = 0.0;
    const auto* ref_xr = reinterpret_cast<const float*>(npz.at("X_rot").data.data());
    check(rowwise_ok(X_rot.data(), ref_xr, M, K, &mg), std::format("e2e X_rot rowwise margin={:.3g}", mg));
  }

  std::vector<int8_t> X_q(static_cast<size_t>(M * K));
  std::vector<float> X_scale(static_cast<size_t>(M * nb));
  std::vector<int32_t> X_bsum(static_cast<size_t>(M * nb));
  for (int64_t r = 0; r < M; ++r) {
    quantize_a8_blocks(X_rot.data() + r * K, static_cast<int>(K), a8_b,
                       X_q.data() + r * K, X_scale.data() + r * nb, X_bsum.data() + r * nb);
  }
  check(std::memcmp(X_q.data(), npz.at("X_q").data.data(), X_q.size()) == 0, "e2e X_q bit-exact");
  check(std::memcmp(X_scale.data(), npz.at("X_scale").data.data(), X_scale.size() * sizeof(float)) == 0,
        "e2e X_scale bit-exact");
  check(std::memcmp(X_bsum.data(), npz.at("X_block_sum").data.data(), X_bsum.size() * sizeof(int32_t)) == 0,
        "e2e X_block_sum bit-exact");

  std::vector<double> weighted_sum_a(static_cast<size_t>(M));
  for (int64_t r = 0; r < M; ++r) {
    weighted_sum_a[static_cast<size_t>(r)] =
        compute_weighted_sum_a_f64(X_scale.data() + r * nb, X_bsum.data() + r * nb, nb);
  }

  int codes_ok = 0;
  for (int ci = 0; ci < kNumFitq2Codes; ++ci) {
    const auto& sp = kFitq2CodeSpecs[ci];
    const std::string cname = sp.name;
    const json& cm = e2e_exp.at("codes").at(cname);
    const std::string tname = cm.at("tensor").get<std::string>();
    const TensorRecord& rec = m_e2e.require(tname);
    check(rec.shape == std::vector<int64_t>({N, K}) && rec.rot_in == rot_in && rec.rot_out == rot_out,
          std::format("e2e {} metadata shape/rot", cname));
    check(needs_xor_128(sp) == cm.at("signed_i8_xor").get<bool>(), std::format("e2e {} signed_i8_xor", cname));

    std::vector<uint8_t> q_u8;
    m_e2e.decode_packed_q_u8(rec, q_u8);
    std::vector<float> w_orig;
    m_e2e.decode_tensor_to_fp32(rec, w_orig, true);
    const float* s_row = m_e2e.s_row_ptr(rec);

    std::vector<uint32_t> sig_out_words(static_cast<size_t>(rec.out_signs.nbytes / 4ULL));
    const uint8_t* sig_out_bytes = m_e2e.out_signs_bytes(rec);
    for (size_t i = 0; i < sig_out_words.size(); ++i) sig_out_words[i] = rd_u32_le(sig_out_bytes + 4 * i);

    std::vector<int32_t> dot_u8(static_cast<size_t>(M * N * nb), 0);
    std::vector<int32_t> dot_s8(static_cast<size_t>(M * N * nb), 0);
    const bool x128 = needs_xor_128(sp);
    for (int64_t mi = 0; mi < M; ++mi) {
      for (int64_t ni = 0; ni < N; ++ni) {
        for (int bi = 0; bi < nb; ++bi) {
          int32_t au = 0;
          int32_t as = 0;
          const int8_t* xp = X_q.data() + mi * K + bi * a8_b;
          const uint8_t* qp = q_u8.data() + ni * K + bi * a8_b;
          for (int kk = 0; kk < a8_b; ++kk) {
            au += static_cast<int32_t>(xp[kk]) * static_cast<int32_t>(qp[kk]);
            if (x128) as += static_cast<int32_t>(xp[kk]) * static_cast<int32_t>(q_to_s8(qp[kk], true));
          }
          const size_t idx = static_cast<size_t>((mi * N + ni) * nb + bi);
          dot_u8[idx] = au;
          if (x128) dot_s8[idx] = as;
        }
      }
    }

    const auto& ref_dot_u8 = npz.at("dot_u8__" + cname).data;
    check(dot_u8.size() * sizeof(int32_t) == ref_dot_u8.size() &&
              std::memcmp(dot_u8.data(), ref_dot_u8.data(), ref_dot_u8.size()) == 0,
          std::format("e2e {} dot_u8 exact", cname));
    check(vx::core::sha256_hex(dot_u8.data(), dot_u8.size() * sizeof(int32_t)) ==
              cm.at("dot_u8_sha256").get<std::string>(),
          std::format("e2e {} dot_u8_sha256 exact", cname));

    if (x128) {
      const auto& ref_dot_s8 = npz.at("dot_s8__" + cname).data;
      check(dot_s8.size() * sizeof(int32_t) == ref_dot_s8.size() &&
                std::memcmp(dot_s8.data(), ref_dot_s8.data(), ref_dot_s8.size()) == 0,
            std::format("e2e {} dot_s8 exact", cname));
    }

    // Factored-centre epilogue (both unsigned and signed-i8 must match identically!)
    std::vector<float> y_rot_a8(static_cast<size_t>(M * N));
    for (int64_t mi = 0; mi < M; ++mi) {
      const float* xsc = X_scale.data() + mi * nb;
      const double wsa = weighted_sum_a[static_cast<size_t>(mi)];
      for (int64_t ni = 0; ni < N; ++ni) {
        const int32_t* acc_u = dot_u8.data() + (mi * N + ni) * nb;
        const float yu = factored_centre_epilogue_precomputed_f64_to_f32(
            acc_u, xsc, wsa, nb, s_row[ni], rec.unit, static_cast<double>(sp.c256) / 256.0);
        y_rot_a8[static_cast<size_t>(mi * N + ni)] = yu;
        if (x128) {
          const int32_t* acc_s = dot_s8.data() + (mi * N + ni) * nb;
          const float ys = factored_centre_epilogue_precomputed_f64_to_f32(
              acc_s, xsc, wsa, nb, s_row[ni], rec.unit, effective_centre_s8_f64(sp));
          check(std::fabs(static_cast<double>(yu) - static_cast<double>(ys)) <= 1e-6,
                std::format("e2e {} signed-i8 vs u8 epilogue parity", cname));
        }
      }
    }

    std::vector<float> y_a8(static_cast<size_t>(M * N));
    unrotate_activations_fp64_to_fp32(y_rot_a8.data(), M, N, sig_out_words.data(), rot_out, y_a8.data());

    std::vector<float> y_fp32(static_cast<size_t>(M * N));
    for (int64_t mi = 0; mi < M; ++mi) {
      for (int64_t ni = 0; ni < N; ++ni) {
        double acc = 0.0;
        for (int64_t kk = 0; kk < K; ++kk) {
          acc += static_cast<double>(X_ptr[mi * K + kk]) * static_cast<double>(w_orig[static_cast<size_t>(ni * K + kk)]);
        }
        y_fp32[static_cast<size_t>(mi * N + ni)] = static_cast<float>(acc);
      }
    }

    double mg_rot = 0.0, mg_a8 = 0.0, mg_fp32 = 0.0;
    check(rowwise_ok(y_rot_a8.data(), reinterpret_cast<const float*>(npz.at("y_rot_a8__" + cname).data.data()),
                     M, N, &mg_rot),
          std::format("e2e {} y_rot_a8 margin={:.3g}", cname, mg_rot));
    check(rowwise_ok(y_a8.data(), reinterpret_cast<const float*>(npz.at("y_a8__" + cname).data.data()),
                     M, N, &mg_a8),
          std::format("e2e {} y_a8 margin={:.3g}", cname, mg_a8));
    check(rowwise_ok(y_fp32.data(), reinterpret_cast<const float*>(npz.at("y_fp32__" + cname).data.data()),
                     M, N, &mg_fp32),
          std::format("e2e {} y_fp32 margin={:.3g}", cname, mg_fp32));

    // A8 vs FP32 relative L2 error check (< 0.05, matching reader2/fitq_golden.py)
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < y_a8.size(); ++i) {
      const double d = static_cast<double>(y_a8[i]) - static_cast<double>(y_fp32[i]);
      diff2 += d * d;
      ref2 += static_cast<double>(y_fp32[i]) * static_cast<double>(y_fp32[i]);
    }
    const double rel_l2 = std::sqrt(diff2) / std::max(1e-12, std::sqrt(ref2));
    check(std::isfinite(rel_l2) && rel_l2 < 0.05,
          std::format("e2e {} A8 vs FP32 rel_l2={:.4g} < 0.05", cname, rel_l2));
    ++codes_ok;
  }

  std::printf("OK   vectors_v2/e2e_256x512: %d/%d codes verified (%lldx%lld, rot=%d/%d, A8=%d)\n",
              codes_ok, kNumFitq2Codes, static_cast<long long>(N), static_cast<long long>(K),
              rot_in, rot_out, a8_b);
}

}  // namespace

int main() {
  try {
    test_codec_15_codes_and_refusals();
    test_normative_weights_sha256_v2();
    test_a8_block128_and_unrotate_equivalence();
    test_synthetic_container_v2_and_faults();

    if (const auto vdir_opt = vx::platform::env_utf8("VX_FITQ2_VECTORS_DIR");
        vdir_opt && !vdir_opt->empty()) {
      test_official_vectors_v2(vx::platform::utf8_path(*vdir_opt));
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
    return 1;
  }

  if (g_fails != 0) {
    std::fprintf(stderr, "vx-fitq2-conformance-fixture: %d failure(s)\n", g_fails);
    return 1;
  }
  std::printf("vx-fitq2-conformance-fixture: ALL PASS\n");
  return 0;
}
