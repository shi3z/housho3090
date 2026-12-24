// native_vision_check <mmproj.gguf> <image> [max_tokens] [reference.bin]
// Encodes an image with the native vision encoder; with a reference file of float32 embeddings (from the
// llama.cpp projector) it prints the agreement row by row.
#include "housho/native/cuda/vision.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

using namespace housho::native;

int main(int argc, char ** argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: %s mmproj.gguf image [max_tokens] [reference.bin]\n", argv[0]), 2;
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const int max_tokens = argc > 3 ? atoi(argv[3]) : 1024;
    VisionImage im;
    std::string err;
    if (!prepare_vision_image(bytes.data(), bytes.size(), max_tokens, &im, &err)) return std::fprintf(stderr, "prepare: %s\n", err.c_str()), 1;
    std::printf("image %dx%d -> %dx%d, grid %dx%d, %d tokens\n", im.src_width, im.src_height, im.width, im.height, im.grid_w, im.grid_h, im.n_tokens());
    cuda::MuseVision v(argv[1]);
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        void * d = v.encode(im, &err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!d) return std::fprintf(stderr, "encode: %s\n", err.c_str()), 1;
        std::printf("encode %d: %.1f ms\n", rep, ms);
        if (rep < 2) {
            cuda::MuseVision::free_embeddings(d);
            continue;
        }
        const int n = im.n_tokens(), W = v.n_embd_out();
        std::vector<__half> h((size_t) n * W);
        cudaMemcpy(h.data(), d, h.size() * 2, cudaMemcpyDeviceToHost);
        cuda::MuseVision::free_embeddings(d);
        if (argc > 4) {
            std::ifstream r(argv[4], std::ios::binary);
            std::vector<float> ref((size_t) n * W);
            r.read((char *) ref.data(), ref.size() * 4);
            double worst = 1, mean = 0, maxabs = 0;
            for (int i = 0; i < n; ++i) {
                double dot = 0, a2 = 0, b2 = 0;
                for (int j = 0; j < W; ++j) {
                    const double a = __half2float(h[(size_t) i * W + j]), b = ref[(size_t) i * W + j];
                    dot += a * b, a2 += a * a, b2 += b * b;
                    maxabs = std::max(maxabs, std::fabs(a - b));
                }
                const double c = dot / std::sqrt(a2 * b2 + 1e-30);
                worst = std::min(worst, c), mean += c / n;
                if (getenv("VIS_GRID")) { std::printf("%c", c > 0.999 ? '.' : c > 0.99 ? 'o' : c > 0.9 ? 'x' : '#'); if ((i + 1) % (im.grid_w / 2) == 0) std::printf("\n"); }
            }
            std::printf("cosine to the reference: mean %.5f, worst row %.5f, max |diff| %.3f\n", mean, worst, maxabs);
        }
    }
    return 0;
}
