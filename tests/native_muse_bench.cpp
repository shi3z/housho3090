// Speed of the Muse GPU engine: prompt evaluation at several lengths and decoding at several batch sizes and contexts.
//   native_muse_bench model.gguf tokens.txt     (tokens.txt: at least 3,200 token ids, one per line)
#include "housho/native/cuda/muse.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

using namespace housho::native;
using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void prefill(MuseGpu & m, int slot, const std::vector<int32_t> & toks, int n) {
    for (int done = 0; done < n;) {
        const int c = std::min(512, n - done);
        std::vector<int32_t> chunk(toks.begin() + done, toks.begin() + done + c);
        std::vector<char> want(c, 0);
        want[c - 1] = done + c == n;
        std::vector<int32_t> am;
        m.decode(chunk, std::vector<int>(c, slot), want, &am);
        done += c;
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int v;
        while (f >> v) toks.push_back(v);
    }
    if (toks.size() < 3200) return 3;
    Gguf g(argv[1]);
    MuseOptions o;
    o.max_tokens = 512, o.n_slots = 17, o.max_positions = 3300, o.max_outputs = 16;
    MuseGpu m(g, o);
    size_t fr, tot;
    cudaMemGetInfo(&fr, &tot);
    printf("# Muse Glimmer 1.5 (IQ4_XS), %s\n# weights %.2f GiB, kv pool %d pages (%d positions), GPU free after load %.2f GiB\n", argv[1], m.weight_bytes() / 1073741824.0, m.kv().pages_total(),
           m.kv().pages_total() * 64, fr / 1073741824.0);
    printf("\nprompt evaluation (one sequence, chunks of 512, output of the last token only)\n");
    printf("%8s %10s %10s\n", "tokens", "seconds", "tok/s");
    for (int n : {128, 512, 2048, 3000}) {
        m.release(0);
        prefill(m, 0, toks, std::min(n, 16));   // warm up
        m.release(0);
        const double t0 = now();
        prefill(m, 0, toks, n);
        const double dt = now() - t0;
        printf("%8d %10.3f %10.1f\n", n, dt, n / dt);
    }
    if (getenv("MUSE_PROF")) {
        for (int B : {1, 4, 8}) {
            for (int s = 0; s < 17; ++s) m.release(s);
            prefill(m, 0, toks, 512);
            for (int s = 1; s < B; ++s) m.fork(0, s);
            std::vector<int32_t> cur(B, toks[512]), am;
            std::vector<int> slots(B);
            for (int s = 0; s < B; ++s) slots[s] = s;
            m.decode(cur, slots, {}, &am);
            m.reset_profile();
            for (int i = 0; i < 8; ++i) m.decode(cur, slots, {}, &am);
            printf("\nprofile of 8 decode steps, %d sequences, context 512\n", B);
            m.print_profile();
        }
        m.reset_profile();
        for (int s = 0; s < 17; ++s) m.release(s);
        prefill(m, 0, toks, 512);
        printf("\nprofile of a 512-token prompt\n");
        m.reset_profile();
        m.release(0);
        prefill(m, 0, toks, 512);
        m.print_profile();
        return 0;
    }
    printf("\ndecoding (greedy, one token per sequence per step; sequences forked from one prompt)\n");
    printf("%9s %8s %10s %12s %10s\n", "sequences", "context", "ms/step", "tok/s total", "tok/s each");
    for (int ctx : {512, 3000}) {
        for (int B : {1, 2, 4, 8, 16}) {
            for (int s = 0; s < 17; ++s) m.release(s);
            prefill(m, 0, toks, ctx);
            for (int s = 1; s < B; ++s) m.fork(0, s);
            std::vector<int32_t> cur(B, toks[ctx]), am;
            std::vector<int> slots(B);
            for (int s = 0; s < B; ++s) slots[s] = s;
            for (int i = 0; i < 3; ++i) m.decode(cur, slots, {}, &am), cur = am;   // warm up
            const int steps = 24;
            const double t0 = now();
            for (int i = 0; i < steps; ++i) {
                m.decode(cur, slots, {}, &am);
                cur = am;
            }
            const double dt = (now() - t0) / steps;
            printf("%9d %8d %10.2f %12.1f %10.1f\n", B, ctx, dt * 1000, B / dt, 1 / dt);
        }
    }
    return 0;
}
