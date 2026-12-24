// Vision encoder of Muse Glimmer 1.5 (the projector file mmproj-Muse-Glimmer-1.5-30B-INT4.gguf), written for HOUSHO.
//
//   pixels -> 14x14 patch embedding + learned positions (bilinear to the grid) -> windows of 32x32 patches
//   -> 50 x [LN, QKV, 2-D RoPE, attention (windows; global on every 4th layer and the last), proj, LN, GELU MLP]
//   -> LN -> 2x2 pixel shuffle -> MLP 6144 -> 4096 -> 4096 -> 6656 (the width of the language model)
//
// The weights stay quantized on the GPU (Q4_1, Q8_0, BF16). Each matrix is decoded to float16 in a scratch buffer
// just before its product; the products run on tensor cores (float16 in, float32 out); the residual stream is float32.
#include "housho/native/cuda/vision.h"
#include "housho/native/gguf.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using namespace nvcuda;

namespace housho::native::cuda {
namespace {

#define VCHECK(x)                                                                                                    \
    do {                                                                                                             \
        cudaError_t e_ = (x);                                                                                        \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("vision: ") + cudaGetErrorString(e_) + " at " + #x); \
    } while (0)

constexpr int D = 1536, H = 16, HD = 96, FF = 8960, NL = 50, PADK = 608;

// ---------------------------------------------------------------------------------------------------------------
// weight decoding to float16, rows x cols with the row length cols (a multiple of 32 for the quantized types)
// ---------------------------------------------------------------------------------------------------------------
__global__ void k_deq_q41(const uint8_t * __restrict__ W, int rows, int cols, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * cols;
    if (i >= total) return;
    const size_t blk = i / 32;
    const int j = (int) (i % 32);
    const uint8_t * b = W + blk * 20;
    const float d = __half2float(*(const __half *) b), m = __half2float(*(const __half *) (b + 2));
    const uint8_t q = b[4 + (j & 15)];
    const int v = j < 16 ? (q & 15) : (q >> 4);
    out[i] = __float2half(d * (float) v + m);
}
__global__ void k_deq_q80(const uint8_t * __restrict__ W, int rows, int cols, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) rows * cols;
    if (i >= total) return;
    const size_t blk = i / 32;
    const int j = (int) (i % 32);
    const uint8_t * b = W + blk * 34;
    out[i] = __float2half(__half2float(*(const __half *) b) * (float) ((const int8_t *) (b + 2))[j]);
}
__global__ void k_deq_bf16(const uint16_t * __restrict__ W, size_t n, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2half(__uint_as_float((uint32_t) W[i] << 16));
}
// float32 [rows][cols] -> float16 [rows][ldo], the rest of a row zero
__global__ void k_f32_to_h_pad(const float * __restrict__ W, int rows, int cols, int ldo, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) rows * ldo) return;
    const int r = (int) (i / ldo), c = (int) (i % ldo);
    out[i] = c < cols ? __float2half(W[(size_t) r * cols + c]) : __float2half(0.f);
}

// ---------------------------------------------------------------------------------------------------------------
// products on tensor cores: out[M][N] = A[M][K] * W[N][K]^T (+ bias), K a multiple of 32
// ---------------------------------------------------------------------------------------------------------------
enum { EPI_HALF = 0, EPI_GELU = 1, EPI_RESID = 2 };

__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

constexpr int BM = 64, BN = 64, BK = 32, LDS = BK + 8;

template <int EPI>
__global__ void __launch_bounds__(128) k_gemm(const __half * __restrict__ A, int lda, const __half * __restrict__ W, int ldw, int M, int N, int K,
                                              const float * __restrict__ bias, __half * __restrict__ outh, float * __restrict__ resid, int ldo) {
    __shared__ __align__(32) __half sA[BM][LDS];
    __shared__ __align__(32) __half sW[BN][LDS];
    __shared__ __align__(32) float sC[BM][BN + 4];
    const int tid = threadIdx.x, warp = tid / 32;
    const int wm = warp / 2, wn = warp % 2;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        // 64 rows x 32 halves = 256 vectors of 8 halves per tile, two per thread
        for (int v = tid; v < BM * BK / 8; v += 128) {
            const int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
            uint4 a = make_uint4(0, 0, 0, 0), w = make_uint4(0, 0, 0, 0);
            if (m0 + r < M) a = *(const uint4 *) (A + (size_t) (m0 + r) * lda + k0 + c);
            if (n0 + r < N) w = *(const uint4 *) (W + (size_t) (n0 + r) * ldw + k0 + c);
            *(uint4 *) &sA[r][c] = a;
            *(uint4 *) &sW[r][c] = w;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &sA[wm * 32 + i * 16][kk], LDS);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &sW[wn * 32 + j * 16][kk], LDS);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(&sC[wm * 32 + i * 16][wn * 32 + j * 16], acc[i][j], BN + 4, wmma::mem_row_major);
    __syncthreads();
    for (int e = tid; e < BM * BN; e += 128) {
        const int r = e / BN, c = e % BN;
        const int gm = m0 + r, gn = n0 + c;
        if (gm >= M || gn >= N) continue;
        float v = sC[r][c] + (bias ? bias[gn] : 0.f);
        if (EPI == EPI_GELU) v = gelu_erf(v);
        if (EPI == EPI_RESID) resid[(size_t) gm * ldo + gn] += v;
        else outh[(size_t) gm * ldo + gn] = __float2half(v);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// normalization, positions, attention
// ---------------------------------------------------------------------------------------------------------------
// LayerNorm of float32 rows (weight and bias); output float16, or float32 in place when outf != nullptr
__global__ void k_layernorm(float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b, float eps, __half * __restrict__ outh, int n_out_f32) {
    const int row = blockIdx.x;
    float * r = x + (size_t) row * D;
    __shared__ float red[2][32];
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += r[i];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) red[0][threadIdx.x / 32] = s;
    __syncthreads();
    float mean = 0.f;
    for (int i = 0; i < blockDim.x / 32; ++i) mean += red[0][i];
    mean /= D;
    float v = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = r[i] - mean;
        v += d * d;
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((threadIdx.x & 31) == 0) red[1][threadIdx.x / 32] = v;
    __syncthreads();
    float var = 0.f;
    for (int i = 0; i < blockDim.x / 32; ++i) var += red[1][i];
    const float inv = rsqrtf(var / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float y = (r[i] - mean) * inv * w[i] + b[i];
        if (n_out_f32) r[i] = y;
        else outh[(size_t) row * D + i] = __float2half(y);
    }
}

__global__ void k_h2f(const __half * __restrict__ a, float * __restrict__ b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __half2float(a[i]);
}

// patches (float, original order) -> float16 rows in window order, K padded to PADK
__global__ void k_patch_rows(const float * __restrict__ patches, const int * __restrict__ sp_perm, int n, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * PADK) return;
    const int r = (int) (i / PADK), c = (int) (i % PADK);
    out[i] = c < 588 ? __float2half(patches[(size_t) sp_perm[r] * 588 + c]) : __float2half(0.f);
}

// R[i] += learned position of the token sp_perm[i], the table (32x32) resized bilinearly. The resize has the two
// axes of the table swapped, as in the reference: row t of the resized table is (a = t % ny, b = t / ny), a runs
// along the table's fast axis and is stretched to ny, b to nx.
__global__ void k_add_pos(float * __restrict__ R, const float * __restrict__ table, const int * __restrict__ sp_perm, int n, int nx, int ny) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * D) return;
    const int r = (int) (i / D), c = (int) (i % D);
    const int t = sp_perm[r];
    const int a = t % ny, b = t / ny;
    auto axis = [](int i0, int dst, int src, int * p0, int * p1, float * f) {
        const float sf = (float) dst / (float) src;
        const float x = ((float) i0 + 0.5f) / sf - 0.5f;
        int x0 = (int) floorf(x), x1 = x0 + 1;
        x0 = max(0, min(x0, src - 1));
        x1 = max(0, min(x1, src - 1));
        *p0 = x0, *p1 = x1;
        *f = fminf(1.f, fmaxf(0.f, x - (float) x0));
    };
    int a0, a1, b0, b1;
    float da, db;
    axis(a, ny, 32, &a0, &a1, &da);
    axis(b, nx, 32, &b0, &b1, &db);
    auto T = [&](int aa, int bb) { return table[(size_t) (aa + 32 * bb) * D + c]; };
    const float v = T(a0, b0) * (1 - da) * (1 - db) + T(a1, b0) * da * (1 - db) + T(a0, b1) * (1 - da) * db + T(a1, b1) * da * db;
    R[i] += v;
}

// 2-D RoPE in place on Q and K [n][D]: dims 0..47 of each head turn with the column, 48..95 with the row;
// adjacent pairs, frequency base^(-2j/48)
__global__ void k_rope2d(__half * __restrict__ q, __half * __restrict__ k, const int * __restrict__ pos_w, const int * __restrict__ pos_h, int n, float base) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t per_tok = (size_t) H * 48;
    if (i >= (size_t) n * per_tok) return;
    const int t = (int) (i / per_tok);
    const int h = (int) ((i % per_tok) / 48);
    const int pr = (int) (i % 48);            // pair in the head: 0..23 column, 24..47 row
    const int half_ = pr / 24, j = pr % 24;
    const float pos = (float) (half_ == 0 ? pos_w[t] : pos_h[t]);
    const float theta = pos * powf(base, -2.0f * (float) j / 48.0f);
    float s, c;
    sincosf(theta, &s, &c);
    const size_t o = (size_t) t * D + h * HD + half_ * 48 + 2 * j;
    for (int w = 0; w < 2; ++w) {
        __half * p = (w == 0 ? q : k) + o;
        const float x0 = __half2float(p[0]), x1 = __half2float(p[1]);
        p[0] = __float2half(x0 * c - x1 * s);
        p[1] = __float2half(x0 * s + x1 * c);
    }
}

// Attention of one head over the keys [ks, ke) of every query (a window, or all). A warp takes one query; the keys
// go through shared memory 32 at a time, one key per lane for the scores, then the values by broadcast.
constexpr int AQ = 8;          // queries (warps) per block
constexpr int KSTRIDE = 98;    // halves per row in shared memory (odd number of words: no bank conflicts)
__global__ void __launch_bounds__(AQ * 32) k_attn(const __half * __restrict__ Q, const __half * __restrict__ K, const __half * __restrict__ V, __half * __restrict__ O,
                                                  const int * __restrict__ ks, const int * __restrict__ ke, int n, int global, float scale) {
    __shared__ __half sK[32][KSTRIDE], sV[32][KSTRIDE];
    __shared__ float sQ[AQ][HD];
    const int h = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int q0 = blockIdx.x * AQ;
    const int qi = q0 + warp;
    const bool qvalid = qi < n;
    int my_ks = 0, my_ke = 0;
    if (qvalid) {
        my_ks = global ? 0 : ks[qi];
        my_ke = global ? n : ke[qi];
        for (int d = lane; d < HD; d += 32) sQ[warp][d] = __half2float(Q[(size_t) qi * D + h * HD + d]) * scale;
    }
    // range of the block
    int b_ks = 1 << 30, b_ke = 0;
    for (int w = 0; w < AQ; ++w) {
        const int q = q0 + w;
        if (q >= n) break;
        b_ks = min(b_ks, global ? 0 : ks[q]);
        b_ke = max(b_ke, global ? n : ke[q]);
    }
    float m = -INFINITY, l = 0.f, acc[3] = {0.f, 0.f, 0.f};
    for (int kt = b_ks; kt < b_ke; kt += 32) {
        __syncthreads();
        for (int e = threadIdx.x; e < 32 * (HD / 2); e += blockDim.x) {
            const int r = e / (HD / 2), c = e % (HD / 2);
            const int kk = kt + r;
            __half2 kv = __floats2half2_rn(0.f, 0.f), vv = kv;
            if (kk < b_ke) {
                kv = *(const __half2 *) (K + (size_t) kk * D + h * HD + 2 * c);
                vv = *(const __half2 *) (V + (size_t) kk * D + h * HD + 2 * c);
            }
            *(__half2 *) &sK[r][2 * c] = kv;
            *(__half2 *) &sV[r][2 * c] = vv;
        }
        __syncthreads();
        if (!qvalid) continue;
        const int key = kt + lane;
        float s = -INFINITY;
        if (key >= my_ks && key < my_ke) {
            float a = 0.f;
#pragma unroll
            for (int d = 0; d < HD; d += 2) {
                const float2 kf = __half22float2(*(const __half2 *) &sK[lane][d]);
                a += sQ[warp][d] * kf.x + sQ[warp][d + 1] * kf.y;
            }
            s = a;
        }
        float mx = s;
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        const float m_new = fmaxf(m, mx);
        if (m_new == -INFINITY) continue;     // no key of this query in the chunk
        const float corr = __expf(m - m_new);
        const float p = s == -INFINITY ? 0.f : __expf(s - m_new);
        float ps = p;
        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
        l = l * corr + ps;
        acc[0] *= corr, acc[1] *= corr, acc[2] *= corr;
        m = m_new;
        for (int j = 0; j < 32; ++j) {
            const float pj = __shfl_sync(0xffffffff, p, j);
            if (pj == 0.f) continue;
            acc[0] += pj * __half2float(sV[j][lane]);
            acc[1] += pj * __half2float(sV[j][lane + 32]);
            acc[2] += pj * __half2float(sV[j][lane + 64]);
        }
    }
    if (qvalid) {
        const float inv = l > 0.f ? 1.f / l : 0.f;
        for (int i = 0; i < 3; ++i) O[(size_t) qi * D + h * HD + lane + 32 * i] = __float2half(acc[i] * inv);
    }
}

// 2x2 pixel shuffle after the last norm: out[o][c*4+s] = X[inv_perm[ds_perm[o*4+s]]][c]
__global__ void k_shuffle(const __half * __restrict__ X, const int * __restrict__ inv_perm, const int * __restrict__ ds_perm, int n_out, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n_out * D * 4) return;
    const int o = (int) (i / (D * 4)), f = (int) (i % (D * 4));
    const int c = f / 4, s = f % 4;
    out[i] = X[(size_t) inv_perm[ds_perm[o * 4 + s]] * D + c];
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
struct MuseVision::Impl {
    struct W {
        void * d = nullptr;
        GType type = GType::F32;
        int rows = 0, cols = 0;
    };
    std::map<std::string, W> w;
    std::vector<void *> allocs;
    float eps = 1e-5f, rope_base = 10000.f;
    // workspace, grown when an image needs more
    size_t cap_tokens = 0;
    float * R = nullptr;
    __half *xn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr, *hid = nullptr, *scratch = nullptr, *rows_in = nullptr, *tmp1 = nullptr;
    float * patches = nullptr;
    int *sp_perm = nullptr, *inv_perm = nullptr, *pos_w = nullptr, *pos_h = nullptr, *ds_perm = nullptr, *ks = nullptr, *ke = nullptr;
    __half * wpad = nullptr;   // decoded weight

    void * alloc(size_t n) {
        void * p = nullptr;
        VCHECK(cudaMalloc(&p, n));
        allocs.push_back(p);
        return p;
    }
    const W & get(const std::string & n) const {
        auto it = w.find(n);
        if (it == w.end()) throw std::runtime_error("vision: tensor missing: " + n);
        return it->second;
    }
    void release_workspace() {
        for (void ** p : {(void **) &R, (void **) &xn, (void **) &q, (void **) &k, (void **) &v, (void **) &ao, (void **) &hid, (void **) &rows_in, (void **) &tmp1,
                          (void **) &patches, (void **) &sp_perm, (void **) &inv_perm, (void **) &pos_w, (void **) &pos_h, (void **) &ds_perm, (void **) &ks, (void **) &ke})
            if (*p) cudaFree(*p), *p = nullptr;
        cap_tokens = 0;
    }
    void ensure(size_t n) {
        if (n <= cap_tokens) return;
        release_workspace();
        const size_t cap = std::max<size_t>(n, 1024);
        auto A = [&](void ** p, size_t bytes) { VCHECK(cudaMalloc(p, bytes)); };
        A((void **) &R, cap * D * 4);
        for (__half ** p : {&xn, &q, &k, &v, &ao}) A((void **) p, cap * D * 2);
        A((void **) &hid, cap * FF * 2);
        A((void **) &rows_in, cap * PADK * 2);
        A((void **) &tmp1, cap / 4 * 6144 * 2 + 4096);
        A((void **) &patches, cap * 588 * 4);
        for (int ** p : {&sp_perm, &inv_perm, &pos_w, &pos_h, &ds_perm, &ks, &ke}) A((void **) p, cap * 4);
        cap_tokens = cap;
    }
    // decode a weight matrix into the scratch buffer (float16 [rows][ldw])
    const __half * decode(const W & m, int ldw_pad = 0) {
        const size_t n = (size_t) m.rows * m.cols;
        const int th = 256;
        if (m.type == GType::Q4_1) k_deq_q41<<<(unsigned) ((n + th - 1) / th), th>>>((const uint8_t *) m.d, m.rows, m.cols, wpad);
        else if (m.type == GType::Q8_0) k_deq_q80<<<(unsigned) ((n + th - 1) / th), th>>>((const uint8_t *) m.d, m.rows, m.cols, wpad);
        else if (m.type == GType::BF16) k_deq_bf16<<<(unsigned) ((n + th - 1) / th), th>>>((const uint16_t *) m.d, n, wpad);
        else if (m.type == GType::F32) {
            const int ld = ldw_pad ? ldw_pad : m.cols;
            k_f32_to_h_pad<<<(unsigned) (((size_t) m.rows * ld + th - 1) / th), th>>>((const float *) m.d, m.rows, m.cols, ld, wpad);
        } else throw std::runtime_error("vision: unexpected weight type");
        return wpad;
    }
    template <int EPI>
    void gemm(const __half * A, int lda, const __half * Wt, int ldw, int M, int N, int K, const float * bias, __half * outh, float * resid, int ldo) {
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        k_gemm<EPI><<<grid, 128>>>(A, lda, Wt, ldw, M, N, K, bias, outh, resid, ldo);
    }
    const float * f32(const std::string & n) const { return (const float *) get(n).d; }
};

MuseVision::MuseVision(const std::string & path) : p_(new Impl) {
    Impl & I = *p_;
    try {
        Gguf g(path);
        if (g.str("general.architecture") != "clip" || g.u64("clip.vision.block_count", 0) != NL || g.u64("clip.vision.embedding_length", 0) != D)
            throw std::runtime_error("vision: not the projector of Muse Glimmer 1.5 (clip, 50 blocks, width 1536): " + path);
        I.eps = (float) g.f64("clip.vision.attention.layer_norm_epsilon", 1e-5);
        n_out_embd_ = (int) g.u64("clip.vision.projection_dim");
        size_t max_elems = 0;
        for (const GTensor & t : g.tensors()) {
            Impl::W w;
            w.type = t.type;
            w.cols = (int) t.dim(0);
            w.rows = (int) (t.elements() / std::max<uint64_t>(1, t.dim(0)));
            if (t.name == "v.patch_embd.weight.1") continue;   // second temporal kernel: not used for a still image
            w.d = I.alloc(t.nbytes);
            VCHECK(cudaMemcpy(w.d, t.data, t.nbytes, cudaMemcpyHostToDevice));
            I.w[t.name] = w;
            if (t.dims.size() == 2) max_elems = std::max<size_t>(max_elems, (size_t) w.rows * w.cols);
        }
        max_elems = std::max<size_t>(max_elems, (size_t) 1536 * PADK);
        I.wpad = (__half *) I.alloc(max_elems * 2);
        Impl::W & pw = I.w["v.patch_embd.weight"];
        pw.cols = 588, pw.rows = D;
    } catch (...) {
        for (void * a : I.allocs) cudaFree(a);
        delete p_;
        throw;
    }
}

MuseVision::~MuseVision() {
    p_->release_workspace();
    for (void * a : p_->allocs) cudaFree(a);
    delete p_;
}

void MuseVision::free_embeddings(void * d) {
    if (d) cudaFree(d);
}

void * MuseVision::encode(const VisionImage & im, std::string * err) {
    Impl & I = *p_;
    const int nx = im.grid_w, ny = im.grid_h, n = nx * ny;
    try {
        if (n <= 0 || n > kMaxPatches || nx % 2 || ny % 2) throw std::runtime_error("vision: bad patch grid");
        const int n_out = n / 4;
        I.ensure((size_t) n);

        // ---- host tables: windows of 32x32 patches, positions, shuffle
        const int win = 32;
        std::vector<int> sp, spw, sph, inv(n), ksv, kev;
        sp.reserve(n);
        for (int wy = 0; wy < (ny + win - 1) / win; ++wy)
            for (int wx = 0; wx < (nx + win - 1) / win; ++wx) {
                const int start = (int) sp.size();
                for (int hh = 0; hh < win; ++hh)
                    for (int ww = 0; ww < win; ++ww) {
                        const int gy = wy * win + hh, gx = wx * win + ww;
                        if (gy < ny && gx < nx) sp.push_back(gy * nx + gx);
                    }
                const int end = (int) sp.size();
                for (int i = start; i < end; ++i) ksv.push_back(start), kev.push_back(end);
            }
        spw.resize(n), sph.resize(n);
        for (int i = 0; i < n; ++i) {
            spw[i] = sp[i] % nx + 1;
            sph[i] = sp[i] / nx + 1;
            inv[sp[i]] = i;
        }
        std::vector<int> ds;
        ds.reserve(n);
        for (int oy = 0; oy < ny / 2; ++oy)
            for (int ox = 0; ox < nx / 2; ++ox)
                for (int ry = 0; ry < 2; ++ry)
                    for (int rx = 0; rx < 2; ++rx) ds.push_back((oy * 2 + ry) * nx + (ox * 2 + rx));
        auto up = [&](int * d, const std::vector<int> & h) { VCHECK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); };
        up(I.sp_perm, sp), up(I.inv_perm, inv), up(I.pos_w, spw), up(I.pos_h, sph), up(I.ds_perm, ds), up(I.ks, ksv), up(I.ke, kev);
        VCHECK(cudaMemcpy(I.patches, im.patches.data(), (size_t) n * 588 * 4, cudaMemcpyHostToDevice));

        const int th = 256;
        // ---- patch embedding (as a product), positions, window order
        k_patch_rows<<<(unsigned) (((size_t) n * PADK + th - 1) / th), th>>>(I.patches, I.sp_perm, n, I.rows_in);
        const __half * pw = I.decode(I.get("v.patch_embd.weight"), PADK);
        // the product writes the residual stream through a float16 buffer: use xn as the staging area
        I.gemm<EPI_HALF>(I.rows_in, PADK, pw, PADK, n, D, PADK, nullptr, I.xn, nullptr, D);
        // R = float32 copy of xn, then the positions
        k_h2f<<<(unsigned) (((size_t) n * D + th - 1) / th), th>>>(I.xn, I.R, (size_t) n * D);
        const char * dump_dir = getenv("VIS_DUMP");
        auto dump = [&](const char * name, const float * dev, size_t count) {
            if (!dump_dir) return;
            cudaDeviceSynchronize();
            std::vector<float> h(count);
            cudaMemcpy(h.data(), dev, count * 4, cudaMemcpyDeviceToHost);
            std::string fn = std::string(dump_dir) + "/" + name + ".bin";
            if (FILE * f = fopen(fn.c_str(), "wb")) fwrite(h.data(), 4, count, f), fclose(f);
        };
        k_add_pos<<<(unsigned) (((size_t) n * D + th - 1) / th), th>>>(I.R, I.f32("v.position_embd.weight"), I.sp_perm, n, nx, ny);
        dump("after_sp_perm", I.R, (size_t) n * D);
        k_layernorm<<<n, 256>>>(I.R, I.f32("v.pre_ln.weight"), I.f32("v.pre_ln.bias"), I.eps, nullptr, 1);
        dump("pre_ln", I.R, (size_t) n * D);

        // ---- 50 blocks
        const float scale = 1.0f / std::sqrt((float) HD);
        char nm[96];
        for (int il = 0; il < NL; ++il) {
            auto N = [&](const char * s) {
                snprintf(nm, sizeof nm, "v.blk.%d.%s", il, s);
                return std::string(nm);
            };
            k_layernorm<<<n, 256>>>(I.R, I.f32(N("ln1.weight")), I.f32(N("ln1.bias")), I.eps, I.xn, 0);
            I.gemm<EPI_HALF>(I.xn, D, I.decode(I.get(N("attn_q.weight"))), D, n, D, D, I.f32(N("attn_q.bias")), I.q, nullptr, D);
            I.gemm<EPI_HALF>(I.xn, D, I.decode(I.get(N("attn_k.weight"))), D, n, D, D, I.f32(N("attn_k.bias")), I.k, nullptr, D);
            I.gemm<EPI_HALF>(I.xn, D, I.decode(I.get(N("attn_v.weight"))), D, n, D, D, I.f32(N("attn_v.bias")), I.v, nullptr, D);
            k_rope2d<<<(unsigned) (((size_t) n * H * 48 + th - 1) / th), th>>>(I.q, I.k, I.pos_w, I.pos_h, n, I.rope_base);
            const bool global = (il == NL - 1) || ((il + 1) % 4 == 0);
            k_attn<<<dim3((n + AQ - 1) / AQ, H), AQ * 32>>>(I.q, I.k, I.v, I.ao, I.ks, I.ke, n, global ? 1 : 0, scale);
            I.gemm<EPI_RESID>(I.ao, D, I.decode(I.get(N("attn_out.weight"))), D, n, D, D, I.f32(N("attn_out.bias")), nullptr, I.R, D);
            k_layernorm<<<n, 256>>>(I.R, I.f32(N("ln2.weight")), I.f32(N("ln2.bias")), I.eps, I.xn, 0);
            I.gemm<EPI_GELU>(I.xn, D, I.decode(I.get(N("ffn_up.weight"))), D, n, FF, D, I.f32(N("ffn_up.bias")), I.hid, nullptr, FF);
            I.gemm<EPI_RESID>(I.hid, FF, I.decode(I.get(N("ffn_down.weight"))), FF, n, D, FF, I.f32(N("ffn_down.bias")), nullptr, I.R, D);
            if (dump_dir) {
                snprintf(nm, sizeof nm, "layer_out-%d", il);
                dump(nm, I.R, (size_t) n * D);
            }
        }
        k_layernorm<<<n, 256>>>(I.R, I.f32("v.post_ln.weight"), I.f32("v.post_ln.bias"), I.eps, I.xn, 0);

        // ---- pixel shuffle and the adapter
        k_shuffle<<<(unsigned) (((size_t) n_out * D * 4 + th - 1) / th), th>>>(I.xn, I.inv_perm, I.ds_perm, n_out, I.tmp1);
        __half * out = nullptr;
        VCHECK(cudaMalloc((void **) &out, (size_t) n_out * n_out_embd_ * 2));
        // hid and q hold the activations between the adapter layers
        I.gemm<EPI_GELU>(I.tmp1, 6144, I.decode(I.get("mm.0.weight")), 6144, n_out, 4096, 6144, nullptr, I.hid, nullptr, 4096);
        I.gemm<EPI_GELU>(I.hid, 4096, I.decode(I.get("mm.1.weight")), 4096, n_out, 4096, 4096, nullptr, I.q, nullptr, 4096);
        I.gemm<EPI_HALF>(I.q, 4096, I.decode(I.get("mm.2.weight")), 4096, n_out, n_out_embd_, 4096, nullptr, out, nullptr, n_out_embd_);
        VCHECK(cudaGetLastError());
        VCHECK(cudaDeviceSynchronize());
        return out;
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        cudaGetLastError();
        return nullptr;
    }
}

}  // namespace housho::native::cuda
