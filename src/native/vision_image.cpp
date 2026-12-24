// Host side of the image input: decoding, resizing and cutting into patches. The geometry follows the reference
// preprocessor of Muse Glimmer 1.5 (stretch to a grid of 28-pixel cells, Pillow-compatible Lanczos).
#include "housho/native/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS (1 << 14)
#include "../../third_party/stb/stb_image.h"

namespace housho::native {
namespace {

// Largest grid of cells (cell = patch * merge = 28 pixels) that keeps the shape and gives at most max_tokens cells.
void grid_size(int w, int h, int cell, int max_tokens, int * out_w, int * out_h) {
    double nph = (double) h / cell, npw = (double) w / cell;
    const double ratio = nph > 0.0 ? npw / nph : 1.0;
    if (nph * npw > (double) max_tokens) {
        nph = std::sqrt((double) max_tokens / ratio);
        npw = nph * ratio;
    }
    const int hs[2] = {(int) std::floor(nph), (int) std::ceil(nph)};
    const int ws[2] = {(int) std::floor(npw), (int) std::ceil(npw)};
    const double target_ar = (double) h / (double) w;
    int best_h = -1, best_w = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int ph = hs[a], pw = ws[b];
            if (ph < 1 || pw < 1 || ph * pw > max_tokens) continue;
            const double d = std::fabs((double) ph / (double) pw - target_ar);
            if (best_h < 0 || d < best_d || (d == best_d && ph * pw > best_h * best_w)) best_h = ph, best_w = pw, best_d = d;
        }
    if (best_h < 0) {
        best_h = std::max(1, (int) std::lround(nph));
        best_w = std::max(1, (int) std::lround(npw));
    }
    *out_w = best_w * cell;
    *out_h = best_h * cell;
}

// Pillow's separable Lanczos resampling in fixed point (22 fractional bits), the way the reference does it.
constexpr int kPrec = 22;

struct Filter {
    int ksize = 0;
    std::vector<int> bounds;        // per output pixel: first input pixel, count
    std::vector<int32_t> weights;   // per output pixel: ksize weights
};

double lanczos(double x) {
    if (x <= -3.0 || x >= 3.0) return 0.0;
    auto sinc = [](double v) { return v == 0.0 ? 1.0 : std::sin(M_PI * v) / (M_PI * v); };
    return sinc(x) * sinc(x / 3.0);
}

Filter make_filter(int in_size, int out_size) {
    Filter f;
    const double scale = (double) in_size / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 3.0 * filterscale;
    f.ksize = (int) std::ceil(support) * 2 + 1;
    std::vector<double> w((size_t) out_size * f.ksize, 0.0);
    f.bounds.resize((size_t) out_size * 2);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = (int) (center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int) (center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double sum = 0.0;
        for (int x = 0; x < xmax; ++x) {
            const double v = lanczos((x + xmin - center + 0.5) * ss);
            w[(size_t) xx * f.ksize + x] = v;
            sum += v;
        }
        if (sum != 0.0)
            for (int x = 0; x < xmax; ++x) w[(size_t) xx * f.ksize + x] /= sum;
        f.bounds[xx * 2] = xmin;
        f.bounds[xx * 2 + 1] = xmax;
    }
    f.weights.resize(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        const double r = w[i] * (double) (1 << kPrec) + (w[i] < 0 ? -0.5 : 0.5);
        f.weights[i] = (int32_t) r;
    }
    return f;
}

uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t) v; }

std::vector<uint8_t> resize_rgb(const uint8_t * src, int sw, int sh, int tw, int th) {
    std::vector<uint8_t> cur(src, src + (size_t) sw * sh * 3);
    int cw = sw, ch = sh;
    if (tw != sw) {
        const Filter f = make_filter(sw, tw);
        std::vector<uint8_t> out((size_t) tw * ch * 3);
        for (int y = 0; y < ch; ++y) {
            const uint8_t * row = cur.data() + (size_t) y * cw * 3;
            uint8_t * dst = out.data() + (size_t) y * tw * 3;
            for (int x = 0; x < tw; ++x) {
                const int xmin = f.bounds[x * 2], cnt = f.bounds[x * 2 + 1];
                const int32_t * k = &f.weights[(size_t) x * f.ksize];
                int32_t s0 = 1 << (kPrec - 1), s1 = s0, s2 = s0;
                const uint8_t * p = row + (size_t) xmin * 3;
                for (int i = 0; i < cnt; ++i, p += 3) s0 += p[0] * k[i], s1 += p[1] * k[i], s2 += p[2] * k[i];
                dst[x * 3] = clip8(s0 >> kPrec), dst[x * 3 + 1] = clip8(s1 >> kPrec), dst[x * 3 + 2] = clip8(s2 >> kPrec);
            }
        }
        cur.swap(out);
        cw = tw;
    }
    if (th != ch) {
        const Filter f = make_filter(ch, th);
        const size_t row_elems = (size_t) cw * 3;
        std::vector<uint8_t> out(row_elems * th);
        std::vector<int32_t> acc(row_elems);
        for (int y = 0; y < th; ++y) {
            const int ymin = f.bounds[y * 2], cnt = f.bounds[y * 2 + 1];
            const int32_t * k = &f.weights[(size_t) y * f.ksize];
            std::fill(acc.begin(), acc.end(), 1 << (kPrec - 1));
            for (int i = 0; i < cnt; ++i) {
                const uint8_t * row = cur.data() + (size_t)(ymin + i) * row_elems;
                const int32_t w = k[i];
                for (size_t j = 0; j < row_elems; ++j) acc[j] += row[j] * w;
            }
            uint8_t * dst = out.data() + (size_t) y * row_elems;
            for (size_t j = 0; j < row_elems; ++j) dst[j] = clip8(acc[j] >> kPrec);
        }
        cur.swap(out);
    }
    return cur;
}

uint64_t fnv(const uint8_t * p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

}  // namespace

bool prepare_vision_image(const uint8_t * bytes, size_t n, int max_tokens, VisionImage * out, std::string * err) {
    int w = 0, h = 0, c = 0;
    if (n == 0 || n > (size_t) 1 << 30) {
        if (err) *err = "empty or oversized image";
        return false;
    }
    stbi_uc * px = stbi_load_from_memory(bytes, (int) n, &w, &h, &c, 3);
    if (!px) {
        if (err) *err = std::string("cannot decode the image: ") + stbi_failure_reason();
        return false;
    }
    const int cell = kVisionPatch * kVisionMerge;
    max_tokens = std::max(1, std::min(max_tokens, 4096));
    int tw = 0, th = 0;
    grid_size(w, h, cell, max_tokens, &tw, &th);
    std::vector<uint8_t> rgb = resize_rgb(px, w, h, tw, th);
    stbi_image_free(px);

    VisionImage & im = *out;
    im.src_width = w, im.src_height = h;
    im.width = tw, im.height = th;
    im.grid_w = tw / kVisionPatch, im.grid_h = th / kVisionPatch;
    im.hash = fnv(rgb.data(), rgb.size(), 1469598103934665603ull ^ ((uint64_t) tw << 20) ^ (uint64_t) th);
    // the patch of the convolution: channel, row, column (the kernel is stored [column, row, channel])
    const int P = kVisionPatch;
    im.patches.assign((size_t) im.grid_w * im.grid_h * kVisionPatchElems, 0.0f);
    for (int gy = 0; gy < im.grid_h; ++gy)
        for (int gx = 0; gx < im.grid_w; ++gx) {
            float * dst = &im.patches[((size_t) gy * im.grid_w + gx) * kVisionPatchElems];
            for (int ch = 0; ch < 3; ++ch)
                for (int ky = 0; ky < P; ++ky) {
                    const uint8_t * row = rgb.data() + ((size_t)(gy * P + ky) * tw + gx * P) * 3 + ch;
                    for (int kx = 0; kx < P; ++kx) *dst++ = ((float) row[kx * 3] - 127.5f) / 127.5f;
                }
        }
    return true;
}

bool decode_data_url(const std::string & url, std::vector<uint8_t> * bytes) {
    if (url.compare(0, 5, "data:") != 0) return false;
    const size_t comma = url.find(',');
    if (comma == std::string::npos || url.find(";base64") == std::string::npos || url.find(";base64") > comma) return false;
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        std::memset(T, -1, sizeof T);
        const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[(uint8_t) a[i]] = (int8_t) i;
        T[(uint8_t) '-'] = 62, T[(uint8_t) '_'] = 63;
        init = true;
    }
    bytes->clear();
    bytes->reserve((url.size() - comma) * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = comma + 1; i < url.size(); ++i) {
        const int8_t v = T[(uint8_t) url[i]];
        if (v < 0) continue;   // padding, line breaks
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes->push_back((uint8_t)((acc >> bits) & 0xff));
        }
    }
    return !bytes->empty();
}

}  // namespace housho::native
