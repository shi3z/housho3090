// Steady-state decode steps of the Muse GPU engine, for Nsight Systems / Nsight Compute.
//   native_muse_profile model.gguf tokens.txt [--batch B] [--context L] [--steps N] [--warmup W]
// Only the N measured steps are inside cudaProfilerStart/Stop, so
//   nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop ...
//   ncu --profile-from-start off ...
// capture just them. Prints ms/step and a hash of every token generated (a regression check: it must not change
// when a kernel is only made faster).
#include "housho/native/cuda/muse.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

using namespace housho::native;
using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    int B = 1, ctx = 512, steps = 30, warmup = 5;
    for (int a = 3; a + 1 < argc; a += 2) {
        if (!strcmp(argv[a], "--batch")) B = atoi(argv[a + 1]);
        else if (!strcmp(argv[a], "--context")) ctx = atoi(argv[a + 1]);
        else if (!strcmp(argv[a], "--steps")) steps = atoi(argv[a + 1]);
        else if (!strcmp(argv[a], "--warmup")) warmup = atoi(argv[a + 1]);
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int v;
        while (f >> v) toks.push_back(v);
    }
    if ((int) toks.size() < ctx + 1 || B < 1 || B > 16) return 3;
    Gguf g(argv[1]);
    MuseOptions o;
    o.max_tokens = 512, o.n_slots = 17, o.max_positions = ctx + steps + warmup + 64, o.max_outputs = 16;
    MuseGpu m(g, o);
    for (int done = 0; done < ctx;) {
        const int c = std::min(512, ctx - done);
        std::vector<int32_t> chunk(toks.begin() + done, toks.begin() + done + c), am;
        std::vector<char> want(c, 0);
        want[c - 1] = done + c == ctx;
        m.decode(chunk, std::vector<int>(c, 0), want, &am);
        done += c;
    }
    for (int s = 1; s < B; ++s) m.fork(0, s);
    std::vector<int32_t> cur(B, toks[ctx]), am;
    std::vector<int> slots(B);
    for (int s = 0; s < B; ++s) slots[s] = s;
    uint64_t h = 1469598103934665603ull;
    auto step = [&] {
        m.decode(cur, slots, {}, &am);
        cur = am;
        for (int32_t t : am) h = (h ^ (uint32_t) t) * 1099511628211ull;
    };
    for (int i = 0; i < warmup; ++i) step();
    cudaProfilerStart();
    const double t0 = now();
    for (int i = 0; i < steps; ++i) step();
    const double dt = (now() - t0) / steps;
    cudaProfilerStop();
    printf("RESULT batch %d context %d: %.3f ms/step, %.1f tok/s total, token hash %016llx\n", B, ctx, dt * 1000, B / dt, (unsigned long long) h);
    return 0;
}
