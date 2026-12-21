#include "vision/image.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

#include "core/error.h"
#include "platform/platform.h"

// Compile stb_image cleanly under -Wall -Wextra -Werror / MSVC /W4 /WX.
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

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_FAILURE_USERMSG
#include "stb/stb_image.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace vx::vision {

namespace {

constexpr int kMaxImageDim = 16384;
constexpr int64_t kMaxImagePixels = 100'000'000LL;

// Minimal self-contained FIPS 180-4 SHA-256 so vxhost stays independent of vxserve.
struct Sha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf[64]{};
  size_t filled = 0;
  uint64_t bits = 0;

  static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void block(const uint8_t* p) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
             (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const uint8_t* p, size_t n) {
    bits += static_cast<uint64_t>(n) * 8ull;
    while (n > 0) {
      const size_t take = std::min(n, 64 - filled);
      std::memcpy(buf + filled, p, take);
      filled += take;
      p += take;
      n -= take;
      if (filled == 64) { block(buf); filled = 0; }
    }
  }

  std::string finish_hex() {
    buf[filled++] = 0x80;
    if (filled > 56) {
      std::memset(buf + filled, 0, 64 - filled);
      block(buf);
      filled = 0;
    }
    std::memset(buf + filled, 0, 56 - filled);
    for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
    block(buf);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - 4 * j)) & 0xFu];
      }
    }
    return out;
  }
};

// Keys bicubic kernel with a = -0.75 (matches Pillow Image.BICUBIC / PyTorch bicubic).
inline double bicubic_weight(double x) {
  x = std::abs(x);
  constexpr double a = -0.75;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
  return 0.0;
}

}  // namespace

std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
  Sha256 st;
  if (data && len > 0) st.update(data, len);
  return st.finish_hex();
}

std::vector<uint8_t> base64_decode(std::string_view input, size_t max_bytes) {
  static constexpr std::array<int8_t, 256> kDec = [] {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
    for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(26 + c - 'a');
    for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(52 + c - '0');
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('/')] = 63;
    t[static_cast<size_t>('-')] = 62;  // URL-safe base64 tolerance
    t[static_cast<size_t>('_')] = 63;
    return t;
  }();

  std::vector<uint8_t> out;
  out.reserve(std::min(max_bytes, (input.size() / 4) * 3 + 4));

  uint32_t acc = 0;
  int bits = 0;
  int pad = 0;
  for (char ch : input) {
    const unsigned char u = static_cast<unsigned char>(ch);
    if (std::isspace(u)) continue;
    if (u == '=') {
      ++pad;
      if (pad > 2) fail("vision: invalid base64 padding");
      continue;
    }
    if (pad > 0) fail("vision: unexpected base64 character after '=' padding");
    const int8_t v = kDec[u];
    if (v < 0) fail("vision: invalid base64 character");
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (out.size() >= max_bytes) fail("vision: decoded image exceeds {} byte limit", max_bytes);
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  if (bits == 6) fail("vision: truncated base64 input");
  if (out.empty()) fail("vision: empty image payload");
  return out;
}

std::vector<uint8_t> decode_data_uri_or_base64(std::string_view s, size_t max_bytes) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  if (s.empty()) fail("vision: empty image_url");

  auto starts_ci = [](std::string_view str, std::string_view pfx) -> bool {
    if (str.size() < pfx.size()) return false;
    for (size_t i = 0; i < pfx.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(str[i])) !=
          std::tolower(static_cast<unsigned char>(pfx[i])))
        return false;
    }
    return true;
  };

  if (starts_ci(s, "http://") || starts_ci(s, "https://")) {
    fail("vision: remote http(s):// image URLs are disabled for SSRF safety; pass a base64 data:image/...;base64,... URI");
  }
  if (starts_ci(s, "file://")) {
    fail("vision: file:// image URLs are not allowed over HTTP; pass a base64 data:image/...;base64,... URI");
  }
  if (starts_ci(s, "data:")) {
    const size_t comma = s.find(',');
    if (comma == std::string_view::npos) fail("vision: malformed data: URI (missing ',')");
    const std::string_view meta = s.substr(5, comma - 5);
    bool is_b64 = false;
    size_t pos = 0;
    while (pos <= meta.size()) {
      const size_t semi = meta.find(';', pos);
      const std::string_view part =
          (semi == std::string_view::npos) ? meta.substr(pos) : meta.substr(pos, semi - pos);
      if (starts_ci(part, "base64") && part.size() == 6) is_b64 = true;
      if (semi == std::string_view::npos) break;
      pos = semi + 1;
    }
    if (!is_b64) fail("vision: data: URI must be base64-encoded (data:image/<fmt>;base64,...)");
    return base64_decode(s.substr(comma + 1), max_bytes);
  }
  return base64_decode(s, max_bytes);
}

RgbImage decode_image_bytes(const uint8_t* data, size_t len) {
  if (!data || len == 0) fail("vision: empty image buffer");
  if (len > static_cast<size_t>(std::numeric_limits<int>::max()))
    fail("vision: image buffer too large ({} bytes)", len);

  int w = 0, h = 0, comp = 0;
  if (!stbi_info_from_memory(data, static_cast<int>(len), &w, &h, &comp)) {
    const char* reason = stbi_failure_reason();
    fail("vision: unsupported or corrupt image ({})", reason ? reason : "unknown format");
  }
  if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
      static_cast<int64_t>(w) * static_cast<int64_t>(h) > kMaxImagePixels) {
    fail("vision: image dimensions {}x{} exceed safety limits", w, h);
  }

  unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 3);
  if (!pixels) {
    const char* reason = stbi_failure_reason();
    fail("vision: failed to decode image ({})", reason ? reason : "decode error");
  }
  RgbImage img;
  img.width = w;
  img.height = h;
  const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
  img.rgb.assign(pixels, pixels + nbytes);
  stbi_image_free(pixels);
  return img;
}

std::pair<std::vector<uint8_t>, RgbImage> load_image_file(const std::string& path, size_t max_bytes) {
  std::ifstream f(platform::utf8_path(path), std::ios::binary | std::ios::ate);
  if (!f) fail("vision: cannot open image file '{}'", path);
  const std::streamoff sz = f.tellg();
  if (sz <= 0) fail("vision: empty or unreadable image file '{}'", path);
  if (static_cast<uint64_t>(sz) > static_cast<uint64_t>(max_bytes))
    fail("vision: image file '{}' ({} bytes) exceeds {} byte limit", path, static_cast<uint64_t>(sz), max_bytes);
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(raw.data()), sz))
    fail("vision: failed reading image file '{}'", path);
  RgbImage img = decode_image_bytes(raw.data(), raw.size());
  return {std::move(raw), std::move(img)};
}

std::pair<int, int> smart_resize(int height, int width, int factor,
                                 int64_t min_pixels, int64_t max_pixels) {
  if (height <= 0 || width <= 0 || factor <= 0)
    fail("vision: invalid smart_resize input {}x{} (factor={})", width, height, factor);
  if (min_pixels <= 0) min_pixels = static_cast<int64_t>(factor) * factor;
  if (max_pixels < min_pixels) max_pixels = min_pixels;
  const double ratio = static_cast<double>(std::max(height, width)) /
                       static_cast<double>(std::min(height, width));
  if (ratio > 200.0) fail("vision: image aspect ratio {:.1f} exceeds 200:1 limit", ratio);

  auto round_factor = [&](double v) -> int64_t {
    return std::max<int64_t>(1, static_cast<int64_t>(std::llround(v / static_cast<double>(factor)))) * factor;
  };
  int64_t h_bar = round_factor(static_cast<double>(height));
  int64_t w_bar = round_factor(static_cast<double>(width));

  if (h_bar * w_bar > max_pixels) {
    const double beta = std::max(1.0, std::sqrt(static_cast<double>(height) * static_cast<double>(width) /
                                                static_cast<double>(max_pixels)));
    h_bar = std::max<int64_t>(1, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / factor))) * factor;
    w_bar = std::max<int64_t>(1, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / factor))) * factor;
    // If rounding the shorter edge up to `factor` still exceeds `max_pixels` (e.g. 16x3200 with max_pixels=65536),
    // clamp the longer edge so h_bar * w_bar <= max_pixels holds unconditionally.
    if (h_bar * w_bar > max_pixels) {
      if (w_bar >= h_bar) {
        w_bar = std::max<int64_t>(1, (max_pixels / h_bar) / factor) * factor;
      } else {
        h_bar = std::max<int64_t>(1, (max_pixels / w_bar) / factor) * factor;
      }
    }
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * static_cast<double>(width)));
    h_bar = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / factor))) * factor;
    w_bar = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / factor))) * factor;
  }
  return {static_cast<int>(h_bar), static_cast<int>(w_bar)};
}

RgbImage resize_bicubic_rgb(const RgbImage& src, int out_w, int out_h) {
  if (src.width <= 0 || src.height <= 0 || out_w <= 0 || out_h <= 0)
    fail("vision: invalid resize dimensions {}x{} -> {}x{}", src.width, src.height, out_w, out_h);
  if (src.width == out_w && src.height == out_h) return src;

  const int sw = src.width, sh = src.height;
  // Pass 1: horizontal resample [sh, sw, 3] -> [sh, out_w, 3] (FP32 intermediate)
  std::vector<float> tmp(static_cast<size_t>(sh) * static_cast<size_t>(out_w) * 3u, 0.f);
  {
    const double scale = static_cast<double>(sw) / static_cast<double>(out_w);
    const double filter_scale = std::max(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double inv_fs = 1.0 / filter_scale;

    std::vector<int> kstart(static_cast<size_t>(out_w));
    std::vector<int> klen(static_cast<size_t>(out_w));
    std::vector<float> weights;
    std::vector<size_t> woff(static_cast<size_t>(out_w));
    for (int ox = 0; ox < out_w; ++ox) {
      const double center = (static_cast<double>(ox) + 0.5) * scale - 0.5;
      const int x0 = std::max(0, static_cast<int>(std::floor(center - support)));
      const int x1 = std::min(sw - 1, static_cast<int>(std::ceil(center + support)));
      kstart[static_cast<size_t>(ox)] = x0;
      klen[static_cast<size_t>(ox)] = x1 - x0 + 1;
      woff[static_cast<size_t>(ox)] = weights.size();
      double sum = 0.0;
      for (int ix = x0; ix <= x1; ++ix) {
        const double w = bicubic_weight((static_cast<double>(ix) - center) * inv_fs);
        weights.push_back(static_cast<float>(w));
        sum += w;
      }
      if (sum != 0.0) {
        const float inv = static_cast<float>(1.0 / sum);
        for (int k = 0; k < klen[static_cast<size_t>(ox)]; ++k)
          weights[woff[static_cast<size_t>(ox)] + static_cast<size_t>(k)] *= inv;
      }
    }

    for (int y = 0; y < sh; ++y) {
      const uint8_t* srow = src.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(sw) * 3u;
      float* drow = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3u;
      for (int ox = 0; ox < out_w; ++ox) {
        const int x0 = kstart[static_cast<size_t>(ox)];
        const int len = klen[static_cast<size_t>(ox)];
        const float* wp = weights.data() + woff[static_cast<size_t>(ox)];
        float r = 0.f, g = 0.f, b = 0.f;
        for (int k = 0; k < len; ++k) {
          const float w = wp[k];
          const uint8_t* p = srow + static_cast<size_t>(x0 + k) * 3u;
          r += w * static_cast<float>(p[0]);
          g += w * static_cast<float>(p[1]);
          b += w * static_cast<float>(p[2]);
        }
        drow[static_cast<size_t>(ox) * 3u + 0] = r;
        drow[static_cast<size_t>(ox) * 3u + 1] = g;
        drow[static_cast<size_t>(ox) * 3u + 2] = b;
      }
    }
  }

  // Pass 2: vertical resample [sh, out_w, 3] -> [out_h, out_w, 3] (uint8 clamped)
  RgbImage dst;
  dst.width = out_w;
  dst.height = out_h;
  dst.rgb.resize(static_cast<size_t>(out_h) * static_cast<size_t>(out_w) * 3u);
  {
    const double scale = static_cast<double>(sh) / static_cast<double>(out_h);
    const double filter_scale = std::max(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double inv_fs = 1.0 / filter_scale;

    std::vector<float> row_acc(static_cast<size_t>(out_w) * 3u);
    std::vector<float> wy;
    for (int oy = 0; oy < out_h; ++oy) {
      const double center = (static_cast<double>(oy) + 0.5) * scale - 0.5;
      const int y0 = std::max(0, static_cast<int>(std::floor(center - support)));
      const int y1 = std::min(sh - 1, static_cast<int>(std::ceil(center + support)));
      const int len = y1 - y0 + 1;
      wy.resize(static_cast<size_t>(len));
      double sum = 0.0;
      for (int k = 0; k < len; ++k) {
        const double w = bicubic_weight((static_cast<double>(y0 + k) - center) * inv_fs);
        wy[static_cast<size_t>(k)] = static_cast<float>(w);
        sum += w;
      }
      if (sum != 0.0) {
        const float inv = static_cast<float>(1.0 / sum);
        for (int k = 0; k < len; ++k) wy[static_cast<size_t>(k)] *= inv;
      }
      std::fill(row_acc.begin(), row_acc.end(), 0.f);
      const size_t stride = static_cast<size_t>(out_w) * 3u;
      for (int k = 0; k < len; ++k) {
        const float w = wy[static_cast<size_t>(k)];
        const float* srow = tmp.data() + static_cast<size_t>(y0 + k) * stride;
        for (size_t i = 0; i < stride; ++i) row_acc[i] += w * srow[i];
      }
      uint8_t* drow = dst.rgb.data() + static_cast<size_t>(oy) * stride;
      for (size_t i = 0; i < stride; ++i) {
        const int v = static_cast<int>(std::lround(std::clamp(row_acc[i], 0.f, 255.f)));
        drow[i] = static_cast<uint8_t>(std::clamp(v, 0, 255));
      }
    }
  }
  return dst;
}

PatchBatch extract_spatial_merge_patches(const RgbImage& resized,
                                         int patch_size,
                                         int merge_size,
                                         const float mean[3],
                                         const float stdv[3]) {
  const int factor = patch_size * merge_size;
  if (resized.width <= 0 || resized.height <= 0 ||
      (resized.width % factor) != 0 || (resized.height % factor) != 0) {
    fail("vision: resized image {}x{} must be divisible by patch*merge={}",
         resized.width, resized.height, factor);
  }
  const int gh = resized.height / patch_size;
  const int gw = resized.width / patch_size;
  const int n_patches = gh * gw;
  const int pdim = 3 * patch_size * patch_size;

  PatchBatch out;
  out.grid_h = gh;
  out.grid_w = gw;
  out.patch_size = patch_size;
  out.merge_size = merge_size;
  out.patches.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(pdim));

  const float inv255 = 1.0f / 255.0f;
  const float inv_std[3] = {1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2]};

  int p = 0;
  for (int by = 0; by < gh / merge_size; ++by) {
    for (int bx = 0; bx < gw / merge_size; ++bx) {
      for (int dy = 0; dy < merge_size; ++dy) {
        for (int dx = 0; dx < merge_size; ++dx) {
          const int py = by * merge_size + dy;
          const int px = bx * merge_size + dx;
          float* dst = out.patches.data() + static_cast<size_t>(p) * static_cast<size_t>(pdim);
          for (int c = 0; c < 3; ++c) {
            float* cdst = dst + static_cast<size_t>(c) * static_cast<size_t>(patch_size * patch_size);
            for (int ky = 0; ky < patch_size; ++ky) {
              const int y = py * patch_size + ky;
              const uint8_t* srow = resized.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(resized.width) * 3u;
              for (int kx = 0; kx < patch_size; ++kx) {
                const int x = px * patch_size + kx;
                const float v = static_cast<float>(srow[static_cast<size_t>(x) * 3u + static_cast<size_t>(c)]) * inv255;
                cdst[static_cast<size_t>(ky * patch_size + kx)] = (v - mean[c]) * inv_std[c];
              }
            }
          }
          ++p;
        }
      }
    }
  }
  return out;
}

}  // namespace vx::vision
