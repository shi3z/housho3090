#include "housho/native/cuda/muse.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#include "../quant_tables.inc"

__constant__ int8_t c_iq4nl[16];

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// ---------------------------------------------------------------- quantized matrix products
// y[t][r] = sum_c W[r][c] x[t][c]. A warp computes one output row for TB tokens; at each block of 256 weights
// lane L decodes the 8 consecutive weights 8L..8L+7 (one scale group of 32 is shared by 4 lanes).

enum Fmt { F_Q4K = 0, F_Q5K = 1, F_IQ4XS = 2, F_IQ3S = 3, F_Q6K = 4 };

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, int & s, int & m) {
    if (j < 4) s = q[j] & 63, m = q[j + 4] & 63;
    else s = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
}

template <int FMT> struct FmtInfo;
template <> struct FmtInfo<F_Q4K> { static constexpr int bytes = 144; };
template <> struct FmtInfo<F_Q5K> { static constexpr int bytes = 176; };
template <> struct FmtInfo<F_IQ4XS> { static constexpr int bytes = 136; };
template <> struct FmtInfo<F_IQ3S> { static constexpr int bytes = 110; };
template <> struct FmtInfo<F_Q6K> { static constexpr int bytes = 210; };

// Byte j of w as a float without an integer-to-float conversion (those run at a quarter of the rate): the byte goes
// into the mantissa of 2^23 and 2^23 is subtracted.
__device__ __forceinline__ float u2f(uint32_t w, int j) { return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | j)) - 8388608.0f; }
// 4 bytes that may be only 2-byte aligned
__device__ __forceinline__ uint32_t ld32(const uint8_t * p) { return (uint32_t) *(const uint16_t *) p | ((uint32_t) *(const uint16_t *) (p + 2) << 16); }

template <int FMT> __device__ __forceinline__ void dequant8(const uint8_t * blk, int lane, const uint32_t * grid, float * w);

template <> __device__ __forceinline__ void dequant8<F_Q4K>(const uint8_t * blk, int lane, const uint32_t *, float * w) {
    const float d = h2f(*(const uint16_t *) blk), dmin = h2f(*(const uint16_t *) (blk + 2));
    const int sb = lane >> 2, l0 = (lane & 3) * 8;
    int s, m;
    scale_min_k4(sb, blk + 4, s, m);
    const float d1 = d * (float) s, m1 = dmin * (float) m;
    const uint2 q = *(const uint2 *) (blk + 16 + 32 * (sb >> 1) + l0);
    const int sh = (sb & 1) * 4;
    const uint32_t w0 = (q.x >> sh) & 0x0f0f0f0fu, w1 = (q.y >> sh) & 0x0f0f0f0fu;
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = fmaf(d1, u2f(w0, i), -m1), w[i + 4] = fmaf(d1, u2f(w1, i), -m1);
}
template <> __device__ __forceinline__ void dequant8<F_Q5K>(const uint8_t * blk, int lane, const uint32_t *, float * w) {
    const float d = h2f(*(const uint16_t *) blk), dmin = h2f(*(const uint16_t *) (blk + 2));
    const int sb = lane >> 2, l0 = (lane & 3) * 8;
    int s, m;
    scale_min_k4(sb, blk + 4, s, m);
    const float d1 = d * (float) s, m1 = dmin * (float) m;
    const uint2 q = *(const uint2 *) (blk + 48 + 32 * (sb >> 1) + l0);
    const uint2 h = *(const uint2 *) (blk + 16 + l0);
    const int sh = (sb & 1) * 4;
    const uint32_t w0 = ((q.x >> sh) & 0x0f0f0f0fu) | (((h.x >> sb) & 0x01010101u) << 4), w1 = ((q.y >> sh) & 0x0f0f0f0fu) | (((h.y >> sb) & 0x01010101u) << 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = fmaf(d1, u2f(w0, i), -m1), w[i + 4] = fmaf(d1, u2f(w1, i), -m1);
}
template <> __device__ __forceinline__ void dequant8<F_Q6K>(const uint8_t * blk, int lane, const uint32_t *, float * w) {
    const float d = h2f(*(const uint16_t *) (blk + 208));
    const int v = lane * 8, n = v >> 7, qd = (v & 127) >> 5, l0 = v & 31;
    const uint8_t * ql = blk + 64 * n + 32 * (qd & 1) + l0;
    const uint8_t * qh = blk + 128 + 32 * n + l0;
    const int8_t sc = ((const int8_t *) (blk + 192))[8 * n + (l0 >> 4) + 2 * qd];
    const float ds = d * (float) sc;
    const int sl = 4 * (qd >> 1), sq = 2 * qd;
    const uint32_t w0 = ((ld32(ql) >> sl) & 0x0f0f0f0fu) | (((ld32(qh) >> sq) & 0x03030303u) << 4);
    const uint32_t w1 = ((ld32(ql + 4) >> sl) & 0x0f0f0f0fu) | (((ld32(qh + 4) >> sq) & 0x03030303u) << 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = ds * (u2f(w0, i) - 32.f), w[i + 4] = ds * (u2f(w1, i) - 32.f);
}
template <> __device__ __forceinline__ void dequant8<F_IQ4XS>(const uint8_t * blk, int lane, const uint32_t *, float * w) {
    const float d = h2f(*(const uint16_t *) blk);
    const uint16_t sh = *(const uint16_t *) (blk + 2);
    const int ib = lane >> 2, r = lane & 3;
    const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * (float) (ls - 32);
    const uint8_t * q = blk + 8 + 16 * ib + 8 * (r & 1);
    const int s4 = r >= 2 ? 4 : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = dl * (float) c_iq4nl[(q[i] >> s4) & 0xf];
}
template <> __device__ __forceinline__ void dequant8<F_IQ3S>(const uint8_t * blk, int lane, const uint32_t * grid, float * w) {
    const float d = h2f(*(const uint16_t *) blk);
    const int ib = lane >> 2, l = lane & 3;
    const uint8_t * qs = blk + 2 + 8 * ib;
    const uint8_t qh = blk[66 + ib];
    const uint8_t sg = blk[74 + 4 * ib + l];
    const int nib = ib & 1 ? blk[106 + ib / 2] >> 4 : blk[106 + ib / 2] & 0xf;
    const float db = d * (float) (1 + 2 * nib);
    const uint32_t g1 = grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], g2 = grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w[j] = __int_as_float(__float_as_int(db * u2f(g1, j)) ^ (((sg >> j) & 1) << 31));
        w[j + 4] = __int_as_float(__float_as_int(db * u2f(g2, j)) ^ (((sg >> (j + 4)) & 1) << 31));
    }
}

// Activations quantized to int8 per 32 values (scale = max|x| / 127), as in llama.cpp: q, scale d, sum of the codes s.
struct QAct {
    const int8_t * q;
    const float * d;
    const int * s;
    const float2 * ds;   // (d, code sum as float) of each group of 32, for the Tensor Core kernel
};

__global__ void k_quant(const float * __restrict__ x, int cols, int8_t * q, float * d, int * s, float2 * ds) {
    const int t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = blockIdx.x * 8 + warp;
    if (sb * 32 >= cols) return;
    const float v = x[(size_t) t * cols + sb * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float dd = am / 127.f, inv = am > 0.f ? 127.f / am : 0.f;
    const int qi = __float2int_rn(v * inv);
    int sum = qi;
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    q[(size_t) t * cols + sb * 32 + lane] = (int8_t) qi;
    if (lane == 0) d[(size_t) t * (cols / 32) + sb] = dd, s[(size_t) t * (cols / 32) + sb] = sum, ds[(size_t) t * (cols / 32) + sb] = make_float2(dd, (float) sum);
}

// One block of 256 weights for the lane's 8 columns and TB tokens: integer dot products with dp4a, one float
// multiplication per group of 8. xq: the lane's 8 codes of each token; xd, xs: scale and code sum of its group of 32.
template <int FMT, int TB>
__device__ __forceinline__ void blk_dot(const uint8_t * blk, int lane, const uint32_t * grid, const int2 (&xq)[TB], const float (&xd)[TB], const int (&xs)[TB], float (&acc)[TB]) {
    if constexpr (FMT == F_Q4K || FMT == F_Q5K) {
        const float d = h2f(*(const uint16_t *) blk), dmin = h2f(*(const uint16_t *) (blk + 2));
        const int sb = lane >> 2, l0 = (lane & 3) * 8;
        int sc, mn;
        scale_min_k4(sb, blk + 4, sc, mn);
        const float d1 = d * (float) sc, m1 = (lane & 3) == 0 ? dmin * (float) mn : 0.f;   // the minimum is counted once per group of 32
        const int sh = (sb & 1) * 4;
        uint32_t w0, w1;
        if constexpr (FMT == F_Q4K) {
            const uint2 q = *(const uint2 *) (blk + 16 + 32 * (sb >> 1) + l0);
            w0 = (q.x >> sh) & 0x0f0f0f0fu, w1 = (q.y >> sh) & 0x0f0f0f0fu;
        } else {
            const uint2 q = *(const uint2 *) (blk + 48 + 32 * (sb >> 1) + l0);
            const uint2 h = *(const uint2 *) (blk + 16 + l0);
            w0 = ((q.x >> sh) & 0x0f0f0f0fu) | (((h.x >> sb) & 0x01010101u) << 4), w1 = ((q.y >> sh) & 0x0f0f0f0fu) | (((h.y >> sb) & 0x01010101u) << 4);
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int si = __dp4a((int) w0, xq[t].x, __dp4a((int) w1, xq[t].y, 0));
            acc[t] = fmaf(xd[t], fmaf(d1, (float) si, -m1 * (float) xs[t]), acc[t]);
        }
    } else if constexpr (FMT == F_Q6K) {
        const float d = h2f(*(const uint16_t *) (blk + 208));
        const int v = lane * 8, n = v >> 7, qd = (v & 127) >> 5, l0 = v & 31;
        const uint8_t * ql = blk + 64 * n + 32 * (qd & 1) + l0;
        const uint8_t * qh = blk + 128 + 32 * n + l0;
        const float ds = d * (float) ((const int8_t *) (blk + 192))[8 * n + (l0 >> 4) + 2 * qd];
        const int sl = 4 * (qd >> 1), sq = 2 * qd;
        const uint32_t w0 = ((ld32(ql) >> sl) & 0x0f0f0f0fu) | (((ld32(qh) >> sq) & 0x03030303u) << 4);
        const uint32_t w1 = ((ld32(ql + 4) >> sl) & 0x0f0f0f0fu) | (((ld32(qh + 4) >> sq) & 0x03030303u) << 4);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int si = __dp4a((int) w0, xq[t].x, __dp4a((int) w1, xq[t].y, 0));
            const int sx = __dp4a(0x01010101, xq[t].x, __dp4a(0x01010101, xq[t].y, 0));
            acc[t] = fmaf(xd[t] * ds, (float) (si - 32 * sx), acc[t]);
        }
    } else {   // IQ3_S: grid values 1..15 with signs
        const float d = h2f(*(const uint16_t *) blk);
        const int ib = lane >> 2, l = lane & 3;
        const uint8_t * qs = blk + 2 + 8 * ib;
        const uint8_t qh = blk[66 + ib];
        const uint8_t sg = blk[74 + 4 * ib + l];
        const int nib = ib & 1 ? blk[106 + ib / 2] >> 4 : blk[106 + ib / 2] & 0xf;
        const float db = d * (float) (1 + 2 * nib);
        const uint32_t g1 = grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], g2 = grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
        const uint32_t m1 = (((uint32_t) (sg & 0xf) * 0x00204081u) & 0x01010101u) * 0xffu, m2 = (((uint32_t) (sg >> 4) * 0x00204081u) & 0x01010101u) * 0xffu;
        const uint32_t w0 = __vsub4(g1 ^ m1, m1), w1 = __vsub4(g2 ^ m2, m2);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int si = __dp4a((int) w0, xq[t].x, __dp4a((int) w1, xq[t].y, 0));
            acc[t] = fmaf(xd[t] * db, (float) si, acc[t]);
        }
    }
}

// A block of 8 warps computes R rows for TB tokens, the warps split the blocks of 256 columns among them and their
// partial sums are added in shared memory: even a matrix of 256 rows keeps the whole GPU busy.
template <int FMT, int TB, int R>
__global__ void __launch_bounds__(256) k_qmv(const uint8_t * __restrict__ W, size_t row_bytes, QAct xa, int T, int cols, int rows, float * __restrict__ y, const uint32_t * __restrict__ grid_g) {
    __shared__ uint32_t grid[FMT == F_IQ3S ? 512 : 1];
    __shared__ float red[8][R * TB];
    if (FMT == F_IQ3S)
        for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = grid_g[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * R;
    float acc[R][TB];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[r][t] = 0.f;
    const int nb = cols >> 8, ng = cols >> 5;
#pragma unroll 2
    for (int b = warp; b < nb; b += 8) {
        int2 xq[TB];
        float xd[TB];
        int xs[TB];
        const int c = (b << 8) + lane * 8, g = (b << 3) + (lane >> 2);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (t < T) xq[t] = *(const int2 *) (xa.q + (size_t) t * cols + c), xd[t] = xa.d[(size_t) t * ng + g], xs[t] = xa.s[(size_t) t * ng + g];
            else xq[t] = make_int2(0, 0), xd[t] = 0.f, xs[t] = 0;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            blk_dot<FMT, TB>(W + (size_t) (row0 + r) * row_bytes + (size_t) b * FmtInfo<FMT>::bytes, lane, grid, xq, xd, xs, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) red[warp][r * TB + t] = v;
        }
    __syncthreads();
    if (threadIdx.x < R * TB) {
        const int r = threadIdx.x / TB, t = threadIdx.x % TB;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += red[w][threadIdx.x];
        if (row0 + r < rows && t < T) y[(size_t) t * rows + row0 + r] = v;
    }
}

// Large matrices: a warp computes R whole rows (no shared memory, no synchronization).
template <int FMT, int TB, int R>
__global__ void __launch_bounds__(256) k_qmvw(const uint8_t * __restrict__ W, size_t row_bytes, QAct xa, int T, int cols, int rows, float * __restrict__ y, const uint32_t * __restrict__ grid_g) {
    __shared__ uint32_t grid[FMT == F_IQ3S ? 512 : 1];
    if (FMT == F_IQ3S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = grid_g[i];
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    if (row0 >= rows) return;
    float acc[R][TB];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[r][t] = 0.f;
    const int nb = cols >> 8, ng = cols >> 5;
#pragma unroll 2
    for (int b = 0; b < nb; ++b) {
        int2 xq[TB];
        float xd[TB];
        int xs[TB];
        const int c = (b << 8) + lane * 8, g = (b << 3) + (lane >> 2);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (t < T) xq[t] = *(const int2 *) (xa.q + (size_t) t * cols + c), xd[t] = xa.d[(size_t) t * ng + g], xs[t] = xa.s[(size_t) t * ng + g];
            else xq[t] = make_int2(0, 0), xd[t] = 0.f, xs[t] = 0;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            blk_dot<FMT, TB>(W + (size_t) (row0 + r) * row_bytes + (size_t) b * FmtInfo<FMT>::bytes, lane, grid, xq, xd, xs, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows && t < T) y[(size_t) t * rows + row0 + r] = v;
        }
}

// Q4_K and Q5_K on the int8 Tensor Cores (as llama.cpp's mmq): a warp multiplies 16 rows with up to 16 tokens. The
// 4-bit weights go into the A registers as they are (unsigned codes, as bytes), the activations are the int8 codes,
// the product of one group of 32 columns is an exact int32 and the scales are applied per group on the result:
//   y += d8 * (d1 * sum(code * x8) - m1 * sum(x8)).
// The 8 warps of a block split the 256-column blocks; the order of the columns inside a group is permuted (thread t
// takes the 8 consecutive columns 8t..8t+7) identically for weights and activations, which does not change the sum.
// int32 (|c| < 2^22) to float without the slow conversion instruction
__device__ __forceinline__ float i2f(int c) { return __int_as_float(0x4B400000 + c) - 12582912.0f; }

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int FMT, int NT>
__global__ void __launch_bounds__(256) k_mmq(const uint8_t * __restrict__ W, size_t row_bytes, QAct xa, int T, int cols, int rows, float * __restrict__ y) {
    constexpr int BB = FMT == F_Q4K ? 144 : 176, QO = FMT == F_Q4K ? 16 : 48;
    __shared__ float red[8][16][NT * 8 + 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int R0 = blockIdx.x * 16;
    const uint8_t * w0p = W + (size_t) (R0 + g) * row_bytes;
    const uint8_t * w1p = W + (size_t) (R0 + g + 8) * row_bytes;
    const int ng = cols >> 5;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.f;
    for (int b = warp; b < (cols >> 8); b += 8) {
        const uint8_t * p0 = w0p + (size_t) b * BB;
        const uint8_t * p1 = w1p + (size_t) b * BB;
        const uint32_t h0 = *(const uint32_t *) p0, h1 = *(const uint32_t *) p1;
        uint32_t sc0[3], sc1[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) sc0[i] = *(const uint32_t *) (p0 + 4 + 4 * i), sc1[i] = *(const uint32_t *) (p1 + 4 + 4 * i);
        const float d0 = h2f(h0 & 0xffff), dm0 = h2f(h0 >> 16), d1 = h2f(h1 & 0xffff), dm1 = h2f(h1 >> 16);
        uint2 q0[4], q1[4], hb0, hb1;
#pragma unroll
        for (int j = 0; j < 4; ++j) q0[j] = *(const uint2 *) (p0 + QO + 32 * j + 8 * t), q1[j] = *(const uint2 *) (p1 + QO + 32 * j + 8 * t);
        if constexpr (FMT == F_Q5K) hb0 = *(const uint2 *) (p0 + 16 + 8 * t), hb1 = *(const uint2 *) (p1 + 16 + 8 * t);
        const uint32_t swl0 = sc0[0] & 0x3f3f3f3fu, mwl0 = sc0[1] & 0x3f3f3f3fu, swh0 = (sc0[2] & 0x0f0f0f0fu) | ((sc0[0] >> 2) & 0x30303030u), mwh0 = ((sc0[2] >> 4) & 0x0f0f0f0fu) | ((sc0[1] >> 2) & 0x30303030u);
        const uint32_t swl1 = sc1[0] & 0x3f3f3f3fu, mwl1 = sc1[1] & 0x3f3f3f3fu, swh1 = (sc1[2] & 0x0f0f0f0fu) | ((sc1[0] >> 2) & 0x30303030u), mwh1 = ((sc1[2] >> 4) & 0x0f0f0f0fu) | ((sc1[1] >> 2) & 0x30303030u);
#pragma unroll
        for (int sbk = 0; sbk < 8; ++sbk) {
            const int j = sbk >> 1, sh = (sbk & 1) * 4;
            uint32_t a0 = (q0[j].x >> sh) & 0x0f0f0f0fu, a2 = (q0[j].y >> sh) & 0x0f0f0f0fu;
            uint32_t a1 = (q1[j].x >> sh) & 0x0f0f0f0fu, a3 = (q1[j].y >> sh) & 0x0f0f0f0fu;
            if constexpr (FMT == F_Q5K) {
                a0 |= ((hb0.x >> sbk) & 0x01010101u) << 4, a2 |= ((hb0.y >> sbk) & 0x01010101u) << 4;
                a1 |= ((hb1.x >> sbk) & 0x01010101u) << 4, a3 |= ((hb1.y >> sbk) & 0x01010101u) << 4;
            }
            // scale and minimum of this group for the rows g and g + 8 (packed: the four of sbk 0..3 or 4..7 in one word)
            const int bs = sbk & 3;
            const uint32_t sw0 = sbk < 4 ? swl0 : swh0, mw0 = sbk < 4 ? mwl0 : mwh0, sw1 = sbk < 4 ? swl1 : swh1, mw1 = sbk < 4 ? mwl1 : mwh1;
            const float fd0 = d0 * u2f(sw0, bs), fm0 = dm0 * u2f(mw0, bs), fd1 = d1 * u2f(sw1, bs), fm1 = dm1 * u2f(mw1, bs);
            const int gi = (b << 3) + sbk;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint2 bq = *(const uint2 *) (xa.q + (size_t) (n * 8 + g) * cols + (size_t) (b << 8) + sbk * 32 + 8 * t);
                int c[4] = {0, 0, 0, 0};
                mma_s8(c, a0, a1, a2, a3, bq.x, bq.y);
                const float2 xa0 = xa.ds[(size_t) (n * 8 + 2 * t) * ng + gi], xa1 = xa.ds[(size_t) (n * 8 + 2 * t + 1) * ng + gi];
                acc[n][0] = fmaf(xa0.x, fmaf(fd0, (float) c[0], -fm0 * xa0.y), acc[n][0]);   // row g, token 2t
                acc[n][1] = fmaf(xa1.x, fmaf(fd0, (float) c[1], -fm0 * xa1.y), acc[n][1]);   // row g, token 2t + 1
                acc[n][2] = fmaf(xa0.x, fmaf(fd1, (float) c[2], -fm1 * xa0.y), acc[n][2]);   // row g + 8, token 2t
                acc[n][3] = fmaf(xa1.x, fmaf(fd1, (float) c[3], -fm1 * xa1.y), acc[n][3]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        red[warp][g][n * 8 + 2 * t] = acc[n][0], red[warp][g][n * 8 + 2 * t + 1] = acc[n][1];
        red[warp][g + 8][n * 8 + 2 * t] = acc[n][2], red[warp][g + 8][n * 8 + 2 * t + 1] = acc[n][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * NT * 8; i += 256) {
        const int r = i / (NT * 8), tk = i % (NT * 8);
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += red[w][r][tk];
        if (tk < T) y[(size_t) tk * rows + R0 + r] = v;
    }
}

// The same on many tokens (prompt evaluation): a warp multiplies 16 rows with 64 tokens over all columns, a block of 8
// warps takes 128 rows; blocks with the same rows run side by side, so the weights come from the L2 cache after the
// first of them.
#ifndef MMQP_NT
#define MMQP_NT 8
#endif
template <int FMT>
__global__ void __launch_bounds__(256, 2) k_mmqp(const uint8_t * __restrict__ W, size_t row_bytes, QAct xa, int T, int cols, int rows, float * __restrict__ y) {
    constexpr int BB = FMT == F_Q4K ? 144 : 176, QO = FMT == F_Q4K ? 16 : 48, NT = MMQP_NT;
    __shared__ __align__(16) int8_t sq[NT * 8 * 272];   // activation codes of 64 tokens x 256 columns (rows padded: no bank conflicts)
    __shared__ float2 sds[NT * 8 * 8];                 // their (scale, code sum) per group of 32
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int R0 = min((blockIdx.y * 8 + warp) * 16, rows - 16);   // warps past the end repeat the last rows (results identical)
    const int tok0 = blockIdx.x * (NT * 8);
    const uint8_t * w0p = W + (size_t) (R0 + g) * row_bytes;
    const uint8_t * w1p = W + (size_t) (R0 + g + 8) * row_bytes;
    const int ng = cols >> 5;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.f;
    for (int b = 0; b < (cols >> 8); ++b) {
        __syncthreads();
#pragma unroll
        for (int i = threadIdx.x; i < NT * 8 * 16; i += 256) {
            const int r = i >> 4, c16 = i & 15;
            *(uint4 *) (sq + r * 272 + c16 * 16) = *(const uint4 *) (xa.q + (size_t) (tok0 + r) * cols + (size_t) (b << 8) + c16 * 16);
        }
#pragma unroll
        for (int i = threadIdx.x; i < NT * 8 * 8; i += 256) sds[i] = xa.ds[(size_t) (tok0 + (i >> 3)) * ng + (b << 3) + (i & 7)];
        __syncthreads();
        const uint8_t * p0 = w0p + (size_t) b * BB;
        const uint8_t * p1 = w1p + (size_t) b * BB;
        const uint32_t h0 = *(const uint32_t *) p0, h1 = *(const uint32_t *) p1;
        uint32_t sc0[3], sc1[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) sc0[i] = *(const uint32_t *) (p0 + 4 + 4 * i), sc1[i] = *(const uint32_t *) (p1 + 4 + 4 * i);
        const float d0 = h2f(h0 & 0xffff), dm0 = h2f(h0 >> 16), d1 = h2f(h1 & 0xffff), dm1 = h2f(h1 >> 16);
        uint2 q0[4], q1[4], hb0, hb1;
#pragma unroll
        for (int j = 0; j < 4; ++j) q0[j] = *(const uint2 *) (p0 + QO + 32 * j + 8 * t), q1[j] = *(const uint2 *) (p1 + QO + 32 * j + 8 * t);
        if constexpr (FMT == F_Q5K) hb0 = *(const uint2 *) (p0 + 16 + 8 * t), hb1 = *(const uint2 *) (p1 + 16 + 8 * t);
        const uint32_t swl0 = sc0[0] & 0x3f3f3f3fu, mwl0 = sc0[1] & 0x3f3f3f3fu, swh0 = (sc0[2] & 0x0f0f0f0fu) | ((sc0[0] >> 2) & 0x30303030u), mwh0 = ((sc0[2] >> 4) & 0x0f0f0f0fu) | ((sc0[1] >> 2) & 0x30303030u);
        const uint32_t swl1 = sc1[0] & 0x3f3f3f3fu, mwl1 = sc1[1] & 0x3f3f3f3fu, swh1 = (sc1[2] & 0x0f0f0f0fu) | ((sc1[0] >> 2) & 0x30303030u), mwh1 = ((sc1[2] >> 4) & 0x0f0f0f0fu) | ((sc1[1] >> 2) & 0x30303030u);
#pragma unroll
        for (int sbk = 0; sbk < 8; ++sbk) {
            const int j = sbk >> 1, sh = (sbk & 1) * 4;
            uint32_t a0 = (q0[j].x >> sh) & 0x0f0f0f0fu, a2 = (q0[j].y >> sh) & 0x0f0f0f0fu;
            uint32_t a1 = (q1[j].x >> sh) & 0x0f0f0f0fu, a3 = (q1[j].y >> sh) & 0x0f0f0f0fu;
            if constexpr (FMT == F_Q5K) {
                a0 |= ((hb0.x >> sbk) & 0x01010101u) << 4, a2 |= ((hb0.y >> sbk) & 0x01010101u) << 4;
                a1 |= ((hb1.x >> sbk) & 0x01010101u) << 4, a3 |= ((hb1.y >> sbk) & 0x01010101u) << 4;
            }
            const int bs = sbk & 3;
            const uint32_t sw0 = sbk < 4 ? swl0 : swh0, mw0 = sbk < 4 ? mwl0 : mwh0, sw1 = sbk < 4 ? swl1 : swh1, mw1 = sbk < 4 ? mwl1 : mwh1;
            const float fd0 = d0 * u2f(sw0, bs), fm0 = dm0 * u2f(mw0, bs), fd1 = d1 * u2f(sw1, bs), fm1 = dm1 * u2f(mw1, bs);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint2 bq = *(const uint2 *) (sq + (n * 8 + g) * 272 + sbk * 32 + 8 * t);
                int c[4] = {0, 0, 0, 0};
                mma_s8(c, a0, a1, a2, a3, bq.x, bq.y);
                const float2 xa0 = sds[(n * 8 + 2 * t) * 8 + sbk], xa1 = sds[(n * 8 + 2 * t + 1) * 8 + sbk];
                acc[n][0] = fmaf(xa0.x, fmaf(fd0, i2f(c[0]), -fm0 * xa0.y), acc[n][0]);
                acc[n][1] = fmaf(xa1.x, fmaf(fd0, i2f(c[1]), -fm0 * xa1.y), acc[n][1]);
                acc[n][2] = fmaf(xa0.x, fmaf(fd1, i2f(c[2]), -fm1 * xa0.y), acc[n][2]);
                acc[n][3] = fmaf(xa1.x, fmaf(fd1, i2f(c[3]), -fm1 * xa1.y), acc[n][3]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int ta = tok0 + n * 8 + 2 * t, tb2 = ta + 1;
        if (ta < T) y[(size_t) ta * rows + R0 + g] = acc[n][0], y[(size_t) ta * rows + R0 + g + 8] = acc[n][2];
        if (tb2 < T) y[(size_t) tb2 * rows + R0 + g] = acc[n][1], y[(size_t) tb2 * rows + R0 + g + 8] = acc[n][3];
    }
}

// IQ3_S on the int8 Tensor Cores for many tokens: the 3-bit grid values with their signs are int8 weights, one scale per
// group of 32 columns and no minimum (the structure of k_mmqp with a different weight decoder).
__global__ void __launch_bounds__(256, 2) k_mmqp_iq3(const uint8_t * __restrict__ W, size_t row_bytes, QAct xa, int T, int cols, int rows, float * __restrict__ y, const uint32_t * __restrict__ grid_g) {
    constexpr int NT = MMQP_NT;
    __shared__ __align__(16) int8_t sq[NT * 8 * 272];
    __shared__ float2 sds[NT * 8 * 8];
    __shared__ uint32_t grid[512];
    for (int i = threadIdx.x; i < 512; i += 256) grid[i] = grid_g[i];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int R0 = min((blockIdx.y * 8 + warp) * 16, rows - 16);
    const int tok0 = blockIdx.x * (NT * 8);
    const uint8_t * w0p = W + (size_t) (R0 + g) * row_bytes;
    const uint8_t * w1p = W + (size_t) (R0 + g + 8) * row_bytes;
    const int ng = cols >> 5;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.f;
    auto weights = [&](const uint8_t * blk, int sbk, uint32_t & w0, uint32_t & w1, float & ds) {
        const uint8_t * qs = blk + 2 + 8 * sbk;
        const uint8_t qh = blk[66 + sbk];
        const uint8_t sg = blk[74 + 4 * sbk + t];
        const int nib = sbk & 1 ? blk[106 + (sbk >> 1)] >> 4 : blk[106 + (sbk >> 1)] & 0xf;
        const uint32_t g1 = grid[qs[2 * t] | ((qh << (8 - 2 * t)) & 256)], g2 = grid[qs[2 * t + 1] | ((qh << (7 - 2 * t)) & 256)];
        const uint32_t m1 = (((uint32_t) (sg & 0xf) * 0x00204081u) & 0x01010101u) * 0xffu, m2 = (((uint32_t) (sg >> 4) * 0x00204081u) & 0x01010101u) * 0xffu;
        w0 = __vsub4(g1 ^ m1, m1), w1 = __vsub4(g2 ^ m2, m2);
        ds = h2f(*(const uint16_t *) blk) * (float) (1 + 2 * nib);
    };
    for (int b = 0; b < (cols >> 8); ++b) {
        __syncthreads();
        for (int i = threadIdx.x; i < NT * 8 * 16; i += 256) {
            const int r = i >> 4, c16 = i & 15;
            *(uint4 *) (sq + r * 272 + c16 * 16) = *(const uint4 *) (xa.q + (size_t) (tok0 + r) * cols + (size_t) (b << 8) + c16 * 16);
        }
        for (int i = threadIdx.x; i < NT * 8 * 8; i += 256) sds[i] = xa.ds[(size_t) (tok0 + (i >> 3)) * ng + (b << 3) + (i & 7)];
        __syncthreads();
        const uint8_t * p0 = w0p + (size_t) b * 110;
        const uint8_t * p1 = w1p + (size_t) b * 110;
#pragma unroll
        for (int sbk = 0; sbk < 8; ++sbk) {
            uint32_t a0, a2, a1, a3;
            float fd0, fd1;
            weights(p0, sbk, a0, a2, fd0);
            weights(p1, sbk, a1, a3, fd1);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint2 bq = *(const uint2 *) (sq + (n * 8 + g) * 272 + sbk * 32 + 8 * t);
                int c[4] = {0, 0, 0, 0};
                mma_s8(c, a0, a1, a2, a3, bq.x, bq.y);
                const float2 xa0 = sds[(n * 8 + 2 * t) * 8 + sbk], xa1 = sds[(n * 8 + 2 * t + 1) * 8 + sbk];
                acc[n][0] = fmaf(xa0.x * fd0, (float) c[0], acc[n][0]);
                acc[n][1] = fmaf(xa1.x * fd0, (float) c[1], acc[n][1]);
                acc[n][2] = fmaf(xa0.x * fd1, (float) c[2], acc[n][2]);
                acc[n][3] = fmaf(xa1.x * fd1, (float) c[3], acc[n][3]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int ta = tok0 + n * 8 + 2 * t, tb2 = ta + 1;
        if (ta < T) y[(size_t) ta * rows + R0 + g] = acc[n][0], y[(size_t) ta * rows + R0 + g + 8] = acc[n][2];
        if (tb2 < T) y[(size_t) tb2 * rows + R0 + g] = acc[n][1], y[(size_t) tb2 * rows + R0 + g + 8] = acc[n][3];
    }
}

// Many tokens: the weights of a tile of 64 rows are decoded to float16 in shared memory once per block of 256 columns
// and multiplied with 64 tokens on the Tensor Cores (float32 accumulation). The activations are rounded to float16.
constexpr int kLdk = 264;   // row stride (halves) of the tiles in shared memory: 256 + 8, no bank conflicts
template <int BN> constexpr size_t gemm_smem() { return (size_t) (64 + BN) * kLdk * 2 + 2048; }

template <int FMT, int BN>
__global__ void __launch_bounds__(256) k_gemm(const uint8_t * __restrict__ W, size_t row_bytes, const float * __restrict__ x, int T, int cols, int rows, float * __restrict__ y, const uint32_t * __restrict__ grid_g) {
    using namespace nvcuda;
    constexpr int NT = BN / 16 * 4, NJ = (NT + 7) / 8;   // output tiles of 16 x 16 and tiles per warp
    extern __shared__ __align__(16) unsigned char smem[];
    __half * Ws = (__half *) smem;
    __half * Xs = Ws + 64 * kLdk;
    uint32_t * grid = (uint32_t *) (Xs + BN * kLdk);
    if (FMT == F_IQ3S)
        for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = grid_g[i];
    const int row0 = blockIdx.x * 64, tok0 = blockIdx.y * BN;
    const int warp = threadIdx.x >> 5;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) wmma::fill_fragment(c[j], 0.f);
    const int nb = cols >> 8;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        for (int it = threadIdx.x; it < 64 * 32; it += 256) {
            const int r = it >> 5, ln = it & 31;
            float w[8];
            dequant8<FMT>(W + (size_t) (row0 + r) * row_bytes + (size_t) b * FmtInfo<FMT>::bytes, ln, grid, w);
            __half2 h[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(w[2 * i], w[2 * i + 1]);
            *(uint4 *) (Ws + r * kLdk + ln * 8) = *(uint4 *) h;
        }
        for (int it = threadIdx.x; it < BN * 64; it += 256) {
            const int tk = it >> 6, c4 = it & 63;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok0 + tk < T) v = *(const float4 *) (x + (size_t) (tok0 + tk) * cols + (size_t) b * 256 + c4 * 4);
            __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            u.x = *(uint32_t *) &h0, u.y = *(uint32_t *) &h1;
            *(uint2 *) (Xs + tk * kLdk + c4 * 4) = u;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int tile = warp + 8 * j;
            if (NT % 8 && tile >= NT) break;
            const int tr = tile >> 2, rc = tile & 3;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
                wmma::load_matrix_sync(a, Xs + (tr * 16) * kLdk + ks * 16, kLdk);
                wmma::load_matrix_sync(bf, Ws + (rc * 16) * kLdk + ks * 16, kLdk);
                wmma::mma_sync(c[j], a, bf, c[j]);
            }
        }
    }
    __syncthreads();
    float * Cs = (float *) smem;   // [BN tokens][68]
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int tile = warp + 8 * j;
        if (NT % 8 && tile >= NT) break;
        wmma::store_matrix_sync(Cs + ((tile >> 2) * 16) * 68 + (tile & 3) * 16, c[j], 68, wmma::mem_row_major);
    }
    __syncthreads();
    for (int it = threadIdx.x; it < BN * 64; it += 256) {
        const int tk = it >> 6, rr = it & 63;
        if (tok0 + tk < T) y[(size_t) (tok0 + tk) * rows + row0 + rr] = Cs[tk * 68 + rr];
    }
}

uint32_t * g_grid = nullptr;   // IQ3_S codebook on the device

template <int FMT, int TB, int R> void launch_mv(const uint8_t * W, size_t rb, QAct xa, int T, int cols, int rows, float * y) {
    k_qmv<FMT, TB, R><<<dim3((rows + R - 1) / R), 256>>>(W, rb, xa, T, cols, rows, y, g_grid);
}

template <int FMT, int TB, int R> void launch_mvw(const uint8_t * W, size_t rb, QAct xa, int T, int cols, int rows, float * y) {
    k_qmvw<FMT, TB, R><<<dim3((rows + 8 * R - 1) / (8 * R)), 256>>>(W, rb, xa, T, cols, rows, y, g_grid);
}

template <int FMT, int BN> void launch_gm(const uint8_t * W, size_t rb, const float * x, int T, int cols, int rows, float * y) {
    static bool set = false;
    if (!set) {
        ck(cudaFuncSetAttribute(k_gemm<FMT, BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_smem<BN>()), "smem attribute");
        set = true;
    }
    k_gemm<FMT, BN><<<dim3(rows / 64, (T + BN - 1) / BN), 256, gemm_smem<BN>()>>>(W, rb, x, T, cols, rows, y, g_grid);
}

// up to 16 tokens: int8 activations (xa); more: float activations (x), weights decoded to float16 for the Tensor Cores
template <int FMT> void launch_qm(const uint8_t * W, size_t rb, const float * x, QAct xa, int T, int cols, int rows, float * y) {
    if constexpr (FMT == F_Q4K || FMT == F_Q5K) {
        if (T > 16 && rows % 16 == 0) { k_mmqp<FMT><<<dim3((T + MMQP_NT * 8 - 1) / (MMQP_NT * 8), (rows + 127) / 128), 256>>>(W, rb, xa, T, cols, rows, y); return; }
        if (T >= 3 && T <= 8 && rows % 16 == 0 && rows >= 1024) { k_mmq<FMT, 1><<<rows / 16, 256>>>(W, rb, xa, T, cols, rows, y); return; }
        if (T > 8 && T <= 16 && rows % 16 == 0 && rows >= 1024) { k_mmq<FMT, 2><<<rows / 16, 256>>>(W, rb, xa, T, cols, rows, y); return; }
    }
    if constexpr (FMT == F_IQ3S) {
        if (T > 16 && rows % 16 == 0) { k_mmqp_iq3<<<dim3((T + MMQP_NT * 8 - 1) / (MMQP_NT * 8), (rows + 127) / 128), 256>>>(W, rb, xa, T, cols, rows, y, g_grid); return; }
    }
    const bool big = rows >= 4096;   // whole rows per warp; the small matrices (k, v: 256 rows) split the columns over a block
    if (T > 16) { if (rows % 64) throw std::runtime_error("muse: rows of a matrix must be a multiple of 64"); launch_gm<FMT, 64>(W, rb, x, T, cols, rows, y); }
    else if (T == 1) { if (big) launch_mvw<FMT, 1, 1>(W, rb, xa, T, cols, rows, y); else launch_mv<FMT, 1, 1>(W, rb, xa, T, cols, rows, y); }
    else if (T == 2) { if (big) launch_mvw<FMT, 2, 1>(W, rb, xa, T, cols, rows, y); else launch_mv<FMT, 2, 1>(W, rb, xa, T, cols, rows, y); }
    else if (T <= 4) { if (big) launch_mvw<FMT, 4, 1>(W, rb, xa, T, cols, rows, y); else launch_mv<FMT, 4, 1>(W, rb, xa, T, cols, rows, y); }
    else if ((FMT == F_IQ3S || FMT == F_Q6K) && rows >= 4096 && !getenv("HOUSHO_IQ3_GEMM")) {
        // 5..16 tokens, IQ3_S (the FFN matrices of many layers in UD-IQ4_XS) and Q6_K (the output matrix, 58 instead of 101 us): the Tensor Core kernel has rows / 64 blocks (104 for
        // 6656 rows, fewer than an RTX 4090 has SMs) and 4 of its 8 warps idle in the multiply, so it reached 18 % of the
        // memory bandwidth (Nsight Compute). A warp per row with dp4a on the int8 activations, as for 1 to 4 tokens, streams
        // the weights at full speed.
        if (T <= 8) launch_mvw<FMT, 8, 1>(W, rb, xa, T, cols, rows, y);
        else launch_mvw<FMT, 16, 1>(W, rb, xa, T, cols, rows, y);
    }
    else if (rows >= 1024 && rows % 64 == 0) launch_gm<FMT, 16>(W, rb, x, T, cols, rows, y);   // 5..16 tokens: Tensor Cores
    else if (T <= 8) launch_mv<FMT, 8, 1>(W, rb, xa, T, cols, rows, y);                         // k, v (256 rows)
    else launch_mv<FMT, 16, 1>(W, rb, xa, T, cols, rows, y);
}

// ---------------------------------------------------------------- small kernels
// rows of the next step that are not tokens but image embeddings (float16 [n_embd] in device memory): they replace
// the embedding of the token
__global__ void k_ext_embd(const void * const * __restrict__ ext, int D, float * __restrict__ out) {
    const __half * src = (const __half *) ext[blockIdx.x];
    if (!src) return;
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[(size_t) blockIdx.x * D + i] = __half2float(src[i]);
}

// token embedding row (IQ4_XS) decoded to float32
__global__ void k_embed(const uint8_t * __restrict__ W, size_t row_bytes, const int * __restrict__ tok, int D, float * out) {
    const int t = blockIdx.x;
    const uint8_t * rp = W + (size_t) tok[t] * row_bytes;
    for (int e = threadIdx.x; e < D; e += blockDim.x) {
        const uint8_t * blk = rp + (size_t) (e >> 8) * 136;
        const int v = e & 255, ib = v >> 5, l = v & 31;
        const float d = h2f(*(const uint16_t *) blk);
        const uint16_t sh = *(const uint16_t *) (blk + 2);
        const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t q = blk[8 + 16 * ib + (l & 15)];
        out[(size_t) t * D + e] = d * (float) (ls - 32) * (float) c_iq4nl[l < 16 ? (q & 0xf) : (q >> 4)];
    }
}

// x[row][0..dim) * rsqrt(mean(x^2) + eps) * w[0..dim) (w may be null); in place allowed
__global__ void k_rmsnorm(const float * x, const float * w, int dim, float eps, float * out) {
    const size_t base = (size_t) blockIdx.x * dim;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[base + i];
        s += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[base + i] = x[base + i] * r * (w ? w[i] : 1.f);
}

// res += rmsnorm(x) * w
__global__ void k_rmsnorm_add(const float * x, const float * w, int dim, float eps, float * res) {
    const size_t base = (size_t) blockIdx.x * dim;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[base + i];
        s += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) res[base + i] += x[base + i] * r * w[i];
}

// Row-in-registers RMS norms for a hidden size of 256 * PER (RTX 4090 tuning). The element-to-thread mapping and the order
// of the sums are those of k_rmsnorm / k_rmsnorm_add, so the results are bit for bit the same; what changes is that all
// PER loads of a thread are issued before the first use (the old loop was latency-bound at 6 to 11 us per call for 26 KB)
// and that the row is read once.
template <int PER>
__device__ __forceinline__ float block_sumsq_256(const float (&v)[PER]) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) s += v[j] * v[j];
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();   // red is reused by the next call in the same kernel
    return r;
}

template <int PER>
__global__ void __launch_bounds__(256) k_rmsnorm_r(const float * x, const float * w, float eps, float * out) {
    constexpr int dim = 256 * PER;
    const size_t base = (size_t) blockIdx.x * dim;
    float v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = x[base + threadIdx.x + 256 * j];
    const float r = rsqrtf(block_sumsq_256<PER>(v) / (float) dim + eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + 256 * j;
        out[base + i] = v[j] * r * (w ? w[i] : 1.f);
    }
}

// res += rmsnorm(x) * w1; then out = rmsnorm(res) * w2 (the post-norm residual add followed by the next pre-norm, one pass)
template <int PER>
__global__ void __launch_bounds__(256) k_add_norm_r(const float * x, const float * w1, float eps1, float * res, const float * w2, float eps2, float * out) {
    constexpr int dim = 256 * PER;
    const size_t base = (size_t) blockIdx.x * dim;
    float v[PER], u[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = x[base + threadIdx.x + 256 * j], u[j] = res[base + threadIdx.x + 256 * j];
    const float r1 = rsqrtf(block_sumsq_256<PER>(v) / (float) dim + eps1);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + 256 * j;
        u[j] += v[j] * r1 * w1[i];
        res[base + i] = u[j];
    }
    const float r2 = rsqrtf(block_sumsq_256<PER>(u) / (float) dim + eps2);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + 256 * j;
        out[base + i] = u[j] * r2 * w2[i];
    }
}

// res += rmsnorm(x) * w
template <int PER>
__global__ void __launch_bounds__(256) k_rmsnorm_add_r(const float * x, const float * w, float eps, float * res) {
    constexpr int dim = 256 * PER;
    const size_t base = (size_t) blockIdx.x * dim;
    float v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = x[base + threadIdx.x + 256 * j];
    const float r = rsqrtf(block_sumsq_256<PER>(v) / (float) dim + eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + 256 * j;
        res[base + i] += v[j] * r * w[i];
    }
}

// The per-head norms of the queries and the keys in one launch: blocks [0, nq) are query heads, the rest key heads.
__global__ void k_rmsnorm_qk(float * q, const float * wq, int nq, float * k, const float * wk, int dim, float eps) {
    const bool isq = blockIdx.x < nq;
    float * x = isq ? q + (size_t) blockIdx.x * dim : k + (size_t) (blockIdx.x - nq) * dim;
    const float * w = isq ? wq : wk;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[i];
        s += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / (float) dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) x[i] = x[i] * r * w[i];
}

// RoPE of the "normal" kind (adjacent pairs) on [T][heads][128]; inv_freq[p] = base^(-2p/128)
__constant__ float c_inv_freq[64];
__global__ void k_rope(float * x, int heads, int hd, const int * __restrict__ pos) {
    const int t = blockIdx.x;
    const int half = hd / 2;
    const float fp = (float) pos[t];
    for (int i = threadIdx.x; i < heads * half; i += blockDim.x) {
        const int h = i / half, p = i % half;
        float sn, cs;
        sincosf(fp * c_inv_freq[p], &sn, &cs);
        float * v = x + ((size_t) t * heads + h) * hd + 2 * p;
        const float a = v[0], b = v[1];
        v[0] = a * cs - b * sn;
        v[1] = a * sn + b * cs;
    }
}

// K and V of the tokens into their pages (float16)
__global__ void k_kv_store(const float * k, const float * v, const int * slots, const int * pos, KvPoolDev pool, int layer, int kvw) {
    const int t = blockIdx.x;
    const int p = pos[t];
    const int page = pool.table[(size_t) slots[t] * pool.max_pages_per_seq + p / pool.page_len];
    const size_t row = ((size_t) page * pool.n_attn + layer) * pool.page_len + p % pool.page_len;
    __half * kd = (__half *) pool.k + row * kvw;
    __half * vd = (__half *) pool.v + row * kvw;
    for (int i = threadIdx.x; i < kvw; i += blockDim.x) {
        kd[i] = __float2half(k[(size_t) t * kvw + i]);
        vd[i] = __float2half(v[(size_t) t * kvw + i]);
    }
}

// Attention of one (token, head, part): the visible positions are split in `parts` ranges, 4 warps share a range,
// online softmax per warp; the partial results (max, sum, weighted values) go to a buffer and k_attn_merge combines
// them. Few tokens would otherwise leave most of the GPU idle.
__global__ void k_attn_part(const float * __restrict__ q, KvPoolDev pool, const int * slots, const int * pos, int layer, int n_head, int n_head_kv, int window, float scale, int parts, float * part) {
    constexpr int HD = 128;
    const int t = blockIdx.y, h = blockIdx.x, sp = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (n_head / n_head_kv);
    const int kvw = n_head_kv * HD;
    const int p_end = pos[t];
    const int lo = window > 0 ? max(0, p_end - window + 1) : 0;
    const int n = p_end - lo + 1;
    const int per = (n + parts - 1) / parts;
    const int p0 = lo + sp * per, p1 = min(p_end + 1, p0 + per);
    const int slot = slots[t];
    const float4 qv = *(const float4 *) (q + ((size_t) t * n_head + h) * HD + lane * 4);
    float m = -INFINITY, l = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int p = p0 + warp; p < p1; p += 4) {
        const int page = pool.table[(size_t) slot * pool.max_pages_per_seq + p / pool.page_len];
        const size_t row = ((size_t) page * pool.n_attn + layer) * pool.page_len + p % pool.page_len;
        const uint2 kr = *(const uint2 *) ((const __half *) pool.k + row * kvw + kvh * HD + lane * 4);
        const uint2 vr = *(const uint2 *) ((const __half *) pool.v + row * kvw + kvh * HD + lane * 4);
        const float2 k01 = __half22float2(*(const __half2 *) &kr.x), k23 = __half22float2(*(const __half2 *) &kr.y);
        float s = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= scale;
        const float mn = fmaxf(m, s);
        const float al = __expf(m - mn), wv = __expf(s - mn);
        const float2 v01 = __half22float2(*(const __half2 *) &vr.x), v23 = __half22float2(*(const __half2 *) &vr.y);
        a0 = a0 * al + wv * v01.x, a1 = a1 * al + wv * v01.y, a2 = a2 * al + wv * v23.x, a3 = a3 * al + wv * v23.y;
        l = l * al + wv;
        m = mn;
    }
    __shared__ float sm[4], sl[4], sa[4][HD];
    if (lane == 0) sm[warp] = m, sl[warp] = l;
    sa[warp][lane * 4] = a0, sa[warp][lane * 4 + 1] = a1, sa[warp][lane * 4 + 2] = a2, sa[warp][lane * 4 + 3] = a3;
    __syncthreads();
    float * dst = part + (((size_t) t * n_head + h) * parts + sp) * (HD + 2);
    if (threadIdx.x < HD) {
        float M = -INFINITY;
        for (int w = 0; w < 4; ++w) M = fmaxf(M, sm[w]);
        float L = 0.f, A = 0.f;
        for (int w = 0; w < 4; ++w) {
            const float e = sm[w] == -INFINITY ? 0.f : __expf(sm[w] - M);
            L += e * sl[w];
            A += e * sa[w][threadIdx.x];
        }
        dst[2 + threadIdx.x] = A;
        if (threadIdx.x == 0) dst[0] = M, dst[1] = L;
    }
}

// Attention for G query heads of one key/value head at once (RTX 4090 tuning). The old kernel gave every query head its own
// block, so the 16 heads that share a key/value head each read the same K and V again, and with 16 sequences and
// parts == 1 only 4 warps per block walked up to 3,000 positions one after the other. Here a block of 16 warps splits the
// positions, each K/V row is loaded once for the G heads (their dot products and softmax updates are independent, so they
// also hide each other's shuffle latency), and the next row is loaded while the current one is processed.
template <int G>
__global__ void __launch_bounds__(512) k_attn_part_g(const float * __restrict__ q, KvPoolDev pool, const int * slots, const int * pos, int layer, int n_head, int n_head_kv, int window, float scale, int parts, float * part) {
    constexpr int HD = 128, NW = 16;
    const int t = blockIdx.y, sp = blockIdx.z;
    const int h0 = blockIdx.x * G;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h0 / (n_head / n_head_kv);
    const int kvw = n_head_kv * HD;
    const int p_end = pos[t];
    const int lo = window > 0 ? max(0, p_end - window + 1) : 0;
    const int n = p_end - lo + 1;
    const int per = (n + parts - 1) / parts;
    const int p0 = lo + sp * per, p1 = min(p_end + 1, p0 + per);
    const int slot = slots[t];
    float4 qv[G];
    float m[G], l[G], a[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        qv[g] = *(const float4 *) (q + ((size_t) t * n_head + h0 + g) * HD + lane * 4);
        m[g] = -INFINITY, l[g] = 0.f, a[g][0] = a[g][1] = a[g][2] = a[g][3] = 0.f;
    }
    auto row_of = [&](int p) {
        const int page = pool.table[(size_t) slot * pool.max_pages_per_seq + p / pool.page_len];
        return ((size_t) page * pool.n_attn + layer) * pool.page_len + p % pool.page_len;
    };
    uint2 kr = make_uint2(0, 0), vr = make_uint2(0, 0);
    int p = p0 + warp;
    if (p < p1) {
        const size_t row = row_of(p);
        kr = *(const uint2 *) ((const __half *) pool.k + row * kvw + kvh * HD + lane * 4);
        vr = *(const uint2 *) ((const __half *) pool.v + row * kvw + kvh * HD + lane * 4);
    }
    for (; p < p1; p += NW) {
        const uint2 kc = kr, vc = vr;
        if (p + NW < p1) {   // the next row is in flight while this one is processed
            const size_t row = row_of(p + NW);
            kr = *(const uint2 *) ((const __half *) pool.k + row * kvw + kvh * HD + lane * 4);
            vr = *(const uint2 *) ((const __half *) pool.v + row * kvw + kvh * HD + lane * 4);
        }
        const float2 k01 = __half22float2(*(const __half2 *) &kc.x), k23 = __half22float2(*(const __half2 *) &kc.y);
        const float2 v01 = __half22float2(*(const __half2 *) &vc.x), v23 = __half22float2(*(const __half2 *) &vc.y);
        float s[G];
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] = qv[g].x * k01.x + qv[g].y * k01.y + qv[g].z * k23.x + qv[g].w * k23.y;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] += __shfl_xor_sync(0xffffffffu, s[g], o);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sc = s[g] * scale;
            const float mn = fmaxf(m[g], sc);
            const float al = __expf(m[g] - mn), wv = __expf(sc - mn);
            a[g][0] = a[g][0] * al + wv * v01.x, a[g][1] = a[g][1] * al + wv * v01.y, a[g][2] = a[g][2] * al + wv * v23.x, a[g][3] = a[g][3] * al + wv * v23.y;
            l[g] = l[g] * al + wv;
            m[g] = mn;
        }
    }
    __shared__ float sm[NW][G], sl[NW][G], sa[NW][G][HD];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) sm[warp][g] = m[g], sl[warp][g] = l[g];
        sa[warp][g][lane * 4] = a[g][0], sa[warp][g][lane * 4 + 1] = a[g][1], sa[warp][g][lane * 4 + 2] = a[g][2], sa[warp][g][lane * 4 + 3] = a[g][3];
    }
    __syncthreads();
    if (threadIdx.x < G * HD) {
        const int g = threadIdx.x / HD, d = threadIdx.x % HD;
        float M = -INFINITY;
        for (int w = 0; w < NW; ++w) M = fmaxf(M, sm[w][g]);
        float L = 0.f, A = 0.f;
        for (int w = 0; w < NW; ++w) {
            const float e = sm[w][g] == -INFINITY ? 0.f : __expf(sm[w][g] - M);
            L += e * sl[w][g];
            A += e * sa[w][g][d];
        }
        float * dst = part + (((size_t) t * n_head + h0 + g) * parts + sp) * (HD + 2);
        dst[2 + d] = A;
        if (d == 0) dst[0] = M, dst[1] = L;
    }
}

__global__ void k_attn_merge(const float * part, int parts, int n_head, float * out) {
    constexpr int HD = 128;
    const int t = blockIdx.y, h = blockIdx.x;
    const float * src = part + ((size_t) t * n_head + h) * parts * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < parts; ++s) M = fmaxf(M, src[(size_t) s * (HD + 2)]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < parts; ++s) {
        const float * e = src + (size_t) s * (HD + 2);
        if (e[0] == -INFINITY) continue;
        const float w = __expf(e[0] - M);
        L += w * e[1];
        A += w * e[2 + threadIdx.x];
    }
    out[((size_t) t * n_head + h) * HD + threadIdx.x] = A / L;
}

__global__ void k_sigmoid_mul(float * x, const float * g, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) x[i] *= 1.f / (1.f + __expf(-g[i]));
}
__global__ void k_silu_mul(float * g, const float * u, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float a = g[i];
        g[i] = a / (1.f + __expf(-a)) * u[i];
    }
}
__global__ void k_take_rows(const float * src, const int * rows, int dim, float * dst) {
    const float * s = src + (size_t) rows[blockIdx.x] * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[(size_t) blockIdx.x * dim + i] = s[i];
}
// logits = cap * tanh(logits * scale / cap)
__global__ void k_softcap(float * x, size_t n, float scale, float cap) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) x[i] = cap * tanhf(x[i] * scale * (1.f / cap));
}
__global__ void k_argmax(const float * logits, int n, int * out) {
    const float * x = logits + (size_t) blockIdx.x * n;
    float best = -INFINITY;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > best) best = x[i], bi = i;
    __shared__ float sb[1024];
    __shared__ int si[1024];
    sb[threadIdx.x] = best, si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = sb[threadIdx.x + s];
            const int oi = si[threadIdx.x + s];
            if (ov > sb[threadIdx.x] || (ov == sb[threadIdx.x] && oi < si[threadIdx.x])) sb[threadIdx.x] = ov, si[threadIdx.x] = oi;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

void qmm(const void * W, GType type, int rows, int cols, const float * x, QAct xa, int T, float * y) {
    switch (type) {
    case GType::Q4_K: launch_qm<F_Q4K>((const uint8_t *) W, (size_t) cols / 256 * 144, x, xa, T, cols, rows, y); break;
    case GType::Q5_K: launch_qm<F_Q5K>((const uint8_t *) W, (size_t) cols / 256 * 176, x, xa, T, cols, rows, y); break;
    case GType::Q6_K: launch_qm<F_Q6K>((const uint8_t *) W, (size_t) cols / 256 * 210, x, xa, T, cols, rows, y); break;
    case GType::IQ3_S: launch_qm<F_IQ3S>((const uint8_t *) W, (size_t) cols / 256 * 110, x, xa, T, cols, rows, y); break;
    default: throw std::runtime_error(std::string("muse: no matrix kernel for ") + gtype_name(type));
    }
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

} // namespace

// ---------------------------------------------------------------- host side

static double muse_rope_base(const Gguf & g) { return g.f64("muse-glimmer.rope.freq_base"); }

MuseConfig muse_config(const Gguf & g) {
    if (g.str("general.architecture") != "muse-glimmer") throw std::runtime_error("muse: the model file is not of the muse-glimmer architecture");
    MuseConfig c;
    c.n_layer = (int) g.u64("muse-glimmer.block_count");
    c.n_embd = (int) g.u64("muse-glimmer.embedding_length");
    c.n_ff = (int) g.u64("muse-glimmer.feed_forward_length");
    c.n_head = (int) g.u64("muse-glimmer.attention.head_count");
    c.n_head_kv = (int) g.u64("muse-glimmer.attention.head_count_kv");
    c.head_dim = (int) g.u64("muse-glimmer.attention.key_length");
    if (c.head_dim != 128 || (int) g.u64("muse-glimmer.attention.value_length") != 128) throw std::runtime_error("muse: only heads of 128 are implemented");
    c.window = (int) g.u64("muse-glimmer.attention.sliding_window");
    c.rope_base = (float) g.f64("muse-glimmer.rope.freq_base");
    c.eps = (float) g.f64("muse-glimmer.attention.layer_norm_rms_epsilon");
    c.logit_scale = (float) g.f64("muse-glimmer.logit_scale", 1.0);
    c.softcap = (float) g.f64("muse-glimmer.final_logit_softcapping", 0.0);
    c.n_vocab = (int) g.get("token_embd.weight").dim(1);
    const auto pat = g.u64s("muse-glimmer.attention.sliding_window_pattern");
    if ((int) pat.size() != c.n_layer) throw std::runtime_error("muse: sliding_window_pattern does not match the layer count");
    for (uint64_t v : pat) c.swa.push_back(v ? 1 : 0);
    return c;
}

void * MuseGpu::dev_alloc(size_t n) {
    void * p = nullptr;
    ck(cudaMalloc(&p, n), "weights");
    allocs_.push_back(p);
    return p;
}

MuseGpu::QW MuseGpu::upload_q(const Gguf & g, const std::string & name) {
    const GTensor & t = g.get(name);
    QW w;
    w.type = t.type, w.cols = (int) t.dim(0), w.rows = (int) t.dim(1);
    if (w.cols % 256) throw std::runtime_error("muse: " + name + " is not a whole number of blocks per row");
    void * d = dev_alloc(t.nbytes);
    for (size_t off = 0; off < t.nbytes; off += (size_t) 256 << 20) ck(cudaMemcpy((char *) d + off, t.data + off, std::min<size_t>((size_t) 256 << 20, t.nbytes - off), cudaMemcpyHostToDevice), "upload");
    weight_bytes_ += t.nbytes;
    w.d = d;
    return w;
}

const float * MuseGpu::upload_f32(const Gguf & g, const std::string & name, size_t n) {
    const GTensor & t = g.get(name);
    if (t.elements() != n) throw std::runtime_error("muse: " + name + " has the wrong size");
    const std::vector<float> v = to_f32(t);
    float * d = (float *) dev_alloc(n * 4);
    ck(cudaMemcpy(d, v.data(), n * 4, cudaMemcpyHostToDevice), "upload");
    weight_bytes_ += n * 4;
    return d;
}

MuseGpu::MuseGpu(const Gguf & g, const MuseOptions & o) : c_(muse_config(g)), o_(o) {
    const double t0 = now();
    {
        ck(cudaMemcpyToSymbol(c_iq4nl, kIq4nlValues, 16), "tables");
        {
            float inv[64];
            for (int p = 0; p < 64; ++p) inv[p] = (float) std::pow((double) muse_rope_base(g), -2.0 * p / 128);
            ck(cudaMemcpyToSymbol(c_inv_freq, inv, sizeof inv), "tables");
        }
        if (!g_grid) {
            ck(cudaMalloc(&g_grid, sizeof kIq3sGrid), "tables");
            ck(cudaMemcpy(g_grid, kIq3sGrid, sizeof kIq3sGrid, cudaMemcpyHostToDevice), "tables");
        }
    }
    const int D = c_.n_embd;
    embd_ = upload_q(g, "token_embd.weight");
    if (embd_.type != GType::IQ4_XS) throw std::runtime_error("muse: the token embedding is expected as IQ4_XS");
    out_ = upload_q(g, "output.weight");
    out_norm_ = upload_f32(g, "output_norm.weight", D);
    layers_.resize(c_.n_layer);
    for (int i = 0; i < c_.n_layer; ++i) {
        Layer & L = layers_[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        L.swa = c_.swa[i];
        L.q = upload_q(g, b + "attn_q.weight");
        L.k = upload_q(g, b + "attn_k.weight");
        L.v = upload_q(g, b + "attn_v.weight");
        L.gate = upload_q(g, b + "attn_gate.weight");
        L.o = upload_q(g, b + "attn_output.weight");
        L.ffn_gate = upload_q(g, b + "ffn_gate.weight");
        L.ffn_up = upload_q(g, b + "ffn_up.weight");
        L.ffn_down = upload_q(g, b + "ffn_down.weight");
        L.attn_norm = upload_f32(g, b + "attn_norm.weight", D);
        L.post_attn_norm = upload_f32(g, b + "post_attention_norm.weight", D);
        L.q_norm = upload_f32(g, b + "attn_q_norm.weight", c_.head_dim);
        L.k_norm = upload_f32(g, b + "attn_k_norm.weight", c_.head_dim);
        L.ffn_norm = upload_f32(g, b + "ffn_norm.weight", D);
        L.post_ffn_norm = upload_f32(g, b + "post_ffw_norm.weight", D);
        if (L.q.rows != c_.q_width() || L.k.rows != c_.kv_width() || L.ffn_up.rows != c_.n_ff) throw std::runtime_error("muse: unexpected tensor shape in layer " + std::to_string(i));
    }
    const int T = o_.max_tokens, V = c_.n_vocab;
    auto fa = [&](size_t n) { return (float *) dev_alloc(n * 4); };
    d_res_ = fa((size_t) T * D), d_xn_ = fa((size_t) T * D), d_tmp_ = fa((size_t) T * D);
    d_q_ = fa((size_t) T * c_.q_width()), d_attn_ = fa((size_t) T * c_.q_width()), d_gate_ = fa((size_t) T * c_.q_width());
    d_k_ = fa((size_t) T * c_.kv_width()), d_v_ = fa((size_t) T * c_.kv_width());
    d_ffg_ = fa((size_t) T * c_.n_ff), d_ffu_ = fa((size_t) T * c_.n_ff);
    const size_t qrows = (size_t) T + 64;   // the Tensor Core kernel reads whole tiles of 64 tokens
    d_q8_ = (int8_t *) dev_alloc(qrows * c_.n_ff), d_q8d_ = fa(qrows * c_.n_ff / 32), d_q8s_ = (int *) dev_alloc(qrows * c_.n_ff / 32 * 4), d_q8ds_ = (decltype(d_q8ds_)) dev_alloc(qrows * c_.n_ff / 32 * 8);
    ck(cudaMemset(d_q8_, 0, qrows * c_.n_ff), "init"), ck(cudaMemset(d_q8ds_, 0, qrows * c_.n_ff / 32 * 8), "init");
    d_part_ = fa(std::max((size_t) T * c_.n_head, (size_t) 16 * 32 * 16) * (c_.head_dim + 2));
    d_out_rows_ = fa((size_t) o_.max_outputs * D), d_logits_ = fa((size_t) o_.max_outputs * V);
    d_ext_ = (const void **) dev_alloc((size_t) T * sizeof(void *));
    d_tokens_ = (int *) dev_alloc((size_t) T * 4), d_slots_ = (int *) dev_alloc((size_t) T * 4), d_pos_ = (int *) dev_alloc((size_t) T * 4);
    d_want_ = (int *) dev_alloc((size_t) o_.max_outputs * 4), d_argmax_ = (int *) dev_alloc((size_t) o_.max_outputs * 4);
    // the positional pool takes what is left of the GPU memory, less a margin
    const size_t page_bytes = (size_t) c_.n_layer * 64 * 2 * c_.kv_width() * 2;
    int pages = o_.kv_pages;
    if (pages <= 0) {
        size_t freeb = 0, total = 0;
        ck(cudaMemGetInfo(&freeb, &total), "memory");
        const size_t margin = (size_t) 768 << 20;
        pages = freeb > margin ? (int) ((freeb - margin) / page_bytes) : 0;
        pages = std::min(pages, o_.n_slots * ((o_.max_positions + 63) / 64) + o_.n_slots);
    }
    if (pages < 2) throw std::runtime_error("muse: no GPU memory left for the positional pool");
    kv_ = new KvManager(c_.n_layer, c_.kv_width(), 0, pages, o_.n_slots, o_.max_positions);
    pos_.assign(o_.n_slots, 0);
    ck(cudaDeviceSynchronize(), "load");
    load_seconds = now() - t0;
}

MuseGpu::~MuseGpu() {
    delete kv_;
    for (void * p : allocs_) cudaFree(p);
}

void MuseGpu::fork(int src, int dst) {
    kv_->fork(src, dst);
    pos_[dst] = pos_[src];
}

void MuseGpu::release(int slot) {
    kv_->release(slot);
    pos_[slot] = 0;
}

void MuseGpu::decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax, std::vector<float> * logits) {
    const int T = (int) tokens.size(), D = c_.n_embd, V = c_.n_vocab;
    if (T == 0) return;
    if (T > o_.max_tokens || slots.size() != tokens.size() || (!want.empty() && want.size() != tokens.size())) throw std::runtime_error("decode: bad batch");
    std::vector<int> run_slot, run_len, pos(T), out_rows;
    {
        std::vector<char> seen(o_.n_slots, 0);
        for (int i = 0; i < T; ++i) {
            if (slots[i] < 0 || slots[i] >= o_.n_slots) throw std::runtime_error("decode: bad slot");
            if (i == 0 || slots[i] != slots[i - 1]) {
                if (seen[slots[i]]) throw std::runtime_error("decode: the tokens of a slot must be consecutive");
                seen[slots[i]] = 1;
                run_slot.push_back(slots[i]), run_len.push_back(0);
            }
            pos[i] = pos_[slots[i]] + run_len.back()++;
            if (pos[i] >= o_.max_positions) throw std::runtime_error("decode: sequence longer than max_positions");
            if (want.empty() || want[i]) out_rows.push_back(i);
        }
    }
    const int n_out = (int) out_rows.size();
    if (n_out > o_.max_outputs) throw std::runtime_error("decode: more outputs than max_outputs");
    if (!kv_->step_fits(run_slot, run_len)) throw std::runtime_error("kv pool: the step does not fit");
    kv_->begin_step(run_slot);
    for (int s : run_slot) kv_->use(s);
    for (int i = 0; i < T; ++i) kv_->append(slots[i]);
    for (size_t r = 0; r < run_slot.size(); ++r) pos_[run_slot[r]] += run_len[r];
    ck(cudaMemcpyAsync(d_tokens_, tokens.data(), (size_t) T * 4, cudaMemcpyHostToDevice, 0), "upload");
    ck(cudaMemcpyAsync(d_slots_, slots.data(), (size_t) T * 4, cudaMemcpyHostToDevice, 0), "upload");
    ck(cudaMemcpyAsync(d_pos_, pos.data(), (size_t) T * 4, cudaMemcpyHostToDevice, 0), "upload");

    const KvPoolDev pool = kv_->dev();
    const bool prof = getenv("MUSE_PROF") != nullptr;
    double tp = 0;
    auto tick = [&](const char * name) {
        if (!prof) return;
        cudaDeviceSynchronize();
        const double t = now();
        if (tp > 0) prof_[name] += t - tp;
        tp = now();
    };
    if (prof) cudaDeviceSynchronize(), tp = now();
    // int8 copy of an activation matrix for the few-token kernels (the many-token kernels read the float values)
    auto quant = [&](const float * x, int cols, int n) {
        k_quant<<<dim3((cols / 32 + 7) / 8, n), 256>>>(x, cols, d_q8_, d_q8d_, d_q8s_, (float2 *) d_q8ds_);
        return QAct{d_q8_, d_q8d_, d_q8s_, (const float2 *) d_q8ds_};
    };
    const int max_pos = *std::max_element(pos.begin(), pos.end());
    const int qw = c_.q_width(), kvw = c_.kv_width();
    k_embed<<<T, 256>>>((const uint8_t *) embd_.d, (size_t) (D / 256) * 136, d_tokens_, D, d_res_);
    if (!ext_rows_.empty()) {
        if ((int) ext_rows_.size() != T) throw std::runtime_error("decode: external rows do not match the tokens");
        ck(cudaMemcpyAsync(d_ext_, ext_rows_.data(), (size_t) T * sizeof(void *), cudaMemcpyHostToDevice, 0), "upload ext");
        k_ext_embd<<<T, 256>>>(d_ext_, D, d_res_);
        ext_rows_.clear();
    }
    // Hidden size 6656 = 256 * 26: norms with the row in registers and the post-norm add fused with the next norm (bit for
    // bit the same results as the generic kernels, which stay for other sizes and with HOUSHO_NORM_OLD set).
    constexpr int NP = 26;
    static const bool norm_old = getenv("HOUSHO_NORM_OLD") != nullptr;
    const bool fast_norm = !norm_old && D == 256 * NP;
    auto norm_to = [&](const float * x, const float * w, float * out) {
        if (fast_norm) k_rmsnorm_r<NP><<<T, 256>>>(x, w, c_.eps, out);
        else k_rmsnorm<<<T, 256>>>(x, w, D, c_.eps, out);
    };
    norm_to(d_res_, nullptr, d_res_);   // the embedding is normalized without a weight
    for (int il = 0; il < c_.n_layer; ++il) {
        const Layer & L = layers_[il];
        if (il == 0 || !fast_norm) norm_to(d_res_, L.attn_norm, d_xn_);   // later layers: done by the previous layer's fused add + norm
        tick("norm");
        const QAct xa = quant(d_xn_, D, T);
        qmm(L.q.d, L.q.type, L.q.rows, L.q.cols, d_xn_, xa, T, d_q_);
        tick("qmm q");
        qmm(L.k.d, L.k.type, L.k.rows, L.k.cols, d_xn_, xa, T, d_k_);
        tick("qmm k");
        qmm(L.v.d, L.v.type, L.v.rows, L.v.cols, d_xn_, xa, T, d_v_);
        tick("qmm v");
        qmm(L.gate.d, L.gate.type, L.gate.rows, L.gate.cols, d_xn_, xa, T, d_gate_);
        tick("qmm attn_gate");
        if (norm_old) {
            k_rmsnorm<<<T * c_.n_head, 128>>>(d_q_, L.q_norm, c_.head_dim, c_.eps, d_q_);
            k_rmsnorm<<<T * c_.n_head_kv, 128>>>(d_k_, L.k_norm, c_.head_dim, c_.eps, d_k_);
        } else {
            k_rmsnorm_qk<<<T * (c_.n_head + c_.n_head_kv), 128>>>(d_q_, L.q_norm, T * c_.n_head, d_k_, L.k_norm, c_.head_dim, c_.eps);
        }
        if (L.swa) {
            k_rope<<<T, 256>>>(d_q_, c_.n_head, c_.head_dim, d_pos_);
            k_rope<<<T, 256>>>(d_k_, c_.n_head_kv, c_.head_dim, d_pos_);
        }
        tick("qknorm+rope");
        k_kv_store<<<T, 256>>>(d_k_, d_v_, d_slots_, d_pos_, pool, il, kvw);
        tick("kv store");
        {
            const int win = L.swa ? c_.window : 0;
            const int visible = win > 0 ? std::min(win, max_pos + 1) : max_pos + 1;
            int parts = std::max(1, std::min({16, (int) (256 / ((size_t) T * c_.n_head)), visible / 64}));
            parts = std::max(parts, 1);
            constexpr int AG = 4;   // query heads per block; they share one key/value head
            static const bool attn_old = getenv("HOUSHO_ATTN_OLD") != nullptr;
            if (!attn_old && c_.n_head % AG == 0 && (c_.n_head / c_.n_head_kv) % AG == 0)
                k_attn_part_g<AG><<<dim3(c_.n_head / AG, T, parts), 512>>>(d_q_, pool, d_slots_, d_pos_, il, c_.n_head, c_.n_head_kv, win, 1.0f / sqrtf((float) c_.head_dim), parts, d_part_);
            else
                k_attn_part<<<dim3(c_.n_head, T, parts), 128>>>(d_q_, pool, d_slots_, d_pos_, il, c_.n_head, c_.n_head_kv, win, 1.0f / sqrtf((float) c_.head_dim), parts, d_part_);
            k_attn_merge<<<dim3(c_.n_head, T), 128>>>(d_part_, parts, c_.n_head, d_attn_);
        }
        tick("attention");
        k_sigmoid_mul<<<(unsigned) (((size_t) T * qw + 255) / 256), 256>>>(d_attn_, d_gate_, (size_t) T * qw);
        tick("gate mul");
        qmm(L.o.d, L.o.type, L.o.rows, L.o.cols, d_attn_, quant(d_attn_, qw, T), T, d_tmp_);
        tick("qmm o");
        if (fast_norm) {
            k_add_norm_r<NP><<<T, 256>>>(d_tmp_, L.post_attn_norm, c_.post_eps, d_res_, L.ffn_norm, c_.eps, d_xn_);
        } else {
            k_rmsnorm_add<<<T, 256>>>(d_tmp_, L.post_attn_norm, D, c_.post_eps, d_res_);
            k_rmsnorm<<<T, 256>>>(d_res_, L.ffn_norm, D, c_.eps, d_xn_);
        }
        tick("post-attn norm+ffn norm");
        const QAct xb = quant(d_xn_, D, T);
        qmm(L.ffn_gate.d, L.ffn_gate.type, L.ffn_gate.rows, L.ffn_gate.cols, d_xn_, xb, T, d_ffg_);
        tick("qmm ffn_gate");
        qmm(L.ffn_up.d, L.ffn_up.type, L.ffn_up.rows, L.ffn_up.cols, d_xn_, xb, T, d_ffu_);
        tick("qmm ffn_up");
        k_silu_mul<<<(unsigned) (((size_t) T * c_.n_ff + 255) / 256), 256>>>(d_ffg_, d_ffu_, (size_t) T * c_.n_ff);
        tick("silu");
        qmm(L.ffn_down.d, L.ffn_down.type, L.ffn_down.rows, L.ffn_down.cols, d_ffg_, quant(d_ffg_, c_.n_ff, T), T, d_tmp_);
        tick("qmm ffn_down");
        if (fast_norm && il + 1 < c_.n_layer) k_add_norm_r<NP><<<T, 256>>>(d_tmp_, L.post_ffn_norm, c_.post_eps, d_res_, layers_[il + 1].attn_norm, c_.eps, d_xn_);
        else if (fast_norm) k_rmsnorm_add_r<NP><<<T, 256>>>(d_tmp_, L.post_ffn_norm, c_.post_eps, d_res_);
        else k_rmsnorm_add<<<T, 256>>>(d_tmp_, L.post_ffn_norm, D, c_.post_eps, d_res_);
    }
    if (n_out > 0) {
        ck(cudaMemcpyAsync(d_want_, out_rows.data(), (size_t) n_out * 4, cudaMemcpyHostToDevice, 0), "upload");
        k_take_rows<<<n_out, 256>>>(d_res_, d_want_, D, d_out_rows_);
        k_rmsnorm<<<n_out, 256>>>(d_out_rows_, out_norm_, D, c_.eps, d_out_rows_);
        tick("head norm");
        qmm(out_.d, out_.type, out_.rows, out_.cols, d_out_rows_, quant(d_out_rows_, D, n_out), n_out, d_logits_);
        tick("qmm output");
        k_softcap<<<(unsigned) (((size_t) n_out * V + 255) / 256), 256>>>(d_logits_, (size_t) n_out * V, c_.logit_scale, c_.softcap);
        k_argmax<<<n_out, 1024>>>(d_logits_, V, d_argmax_);
        tick("softcap+argmax");
    }
    last_n_out_ = n_out;
    cand_ready_ = false;
    ck(cudaGetLastError(), "step");
    if (argmax) {
        argmax->resize(n_out);
        if (n_out) ck(cudaMemcpy(argmax->data(), d_argmax_, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "argmax");
        else ck(cudaStreamSynchronize(0), "synchronize");
    } else {
        ck(cudaStreamSynchronize(0), "synchronize");
    }
    if (logits) {
        logits->resize((size_t) n_out * V);
        if (n_out) ck(cudaMemcpy(logits->data(), d_logits_, (size_t) n_out * V * 4, cudaMemcpyDeviceToHost), "logits");
    }
}

void MuseGpu::print_profile() const {
    double tot = 0;
    for (auto & kv : prof_) tot += kv.second;
    for (auto & kv : prof_) printf("  %-26s %8.2f ms  %5.1f %%\n", kv.first.c_str(), kv.second * 1000, 100 * kv.second / tot);
}

void MuseGpu::read_logits(int row, float * dst) {
    if (row < 0 || row >= last_n_out_) throw std::out_of_range("read_logits");
    ck(cudaMemcpy(dst, d_logits_ + (size_t) row * c_.n_vocab, (size_t) c_.n_vocab * 4, cudaMemcpyDeviceToHost), "logits");
}

const int32_t * MuseGpu::candidates(int row, int k) {
    if (row < 0 || row >= last_n_out_ || k > kCandK) return nullptr;
    cand_host_.assign((size_t) 1 + 2 * kCandCap, 0);
    std::vector<float> l(c_.n_vocab);
    read_logits(row, l.data());
    std::vector<int> idx(c_.n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + kCandK, idx.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    cand_host_[0] = kCandK;
    for (int i = 0; i < kCandK; ++i) {
        cand_host_[1 + i] = idx[i];
        std::memcpy(&cand_host_[1 + kCandCap + i], &l[idx[i]], 4);
    }
    return cand_host_.data();
}

} // namespace housho::native::cuda
