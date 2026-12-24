// Runs token ids (one per line, as native_tokenize writes them) through the Muse GPU engine as one prompt and prints
// the greedy next token and the largest logits; --dump file writes the logits of the last token as float32.
//   native_muse_check model.gguf tokens.txt [--dump logits.bin] [--gen N]
#include "housho/native/cuda/muse.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    std::string dump;
    int gen = 0;
    for (int a = 3; a < argc; ++a) {
        if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--gen") && a + 1 < argc) gen = atoi(argv[++a]);
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int v;
        while (f >> v) toks.push_back(v);
    }
    Gguf g(argv[1]);
    MuseOptions o;
    o.max_tokens = 512, o.n_slots = 2, o.max_positions = (int) toks.size() + gen + 64;
    MuseGpu m(g, o);
    printf("loaded: %.1f s, weights %.2f GiB, kv pages %d\n", m.load_seconds, m.weight_bytes() / 1073741824.0, m.kv().pages_total());
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    std::vector<int32_t> am;
    size_t done = 0;
    while (done < toks.size()) {
        const size_t n = std::min<size_t>(512, toks.size() - done);
        std::vector<int32_t> chunk(toks.begin() + done, toks.begin() + done + n);
        std::vector<int> slots(n, 0);
        std::vector<char> want(n, 0);
        want[n - 1] = done + n == toks.size();
        m.decode(chunk, slots, want, &am, want[n - 1] ? &logits : nullptr);
        done += n;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("prompt: %zu tokens in %.2f s (%.1f tok/s)\n", toks.size(), dt, toks.size() / dt);
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    printf("argmax %d\n", am[0]);
    for (int i = 0; i < 8; ++i) printf("  %6d  %.5f\n", idx[i], logits[idx[i]]);
    if (!dump.empty()) {
        std::ofstream f(dump, std::ios::binary);
        f.write((const char *) logits.data(), logits.size() * 4);
    }
    if (gen > 0) {
        int32_t next = am[0];
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < gen; ++i) {
            printf("%d ", next);
            fflush(stdout);
            m.decode({next}, {0}, {}, &am);
            next = am[0];
        }
        const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("\ngenerated %d tokens in %.2f s (%.1f tok/s)\n", gen, dg, gen / dg);
    }
    return 0;
}
