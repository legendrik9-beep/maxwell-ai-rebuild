// Maxwell-LLM CUDA kernels, sm_50.  Stage B1: gemv_q4_f32 / gemv_q8_f32.
#include "kernels.cuh"
#include <cstdio>

namespace mxw_cuda {

#define GEMV_THREADS 256
#define GEMV_WARPS   (GEMV_THREADS / 32)
#define XS_STRIDE    36   // floats per 32-weight block: float4 LDS conflict-free across 8 lanes

size_t gemv_smem_bytes(int K) { return (size_t)(K / 32) * XS_STRIDE * sizeof(float); }

// Stage x into padded shared memory (coalesced float4 global loads).
__device__ __forceinline__ void stage_x(float* xs, const float* __restrict__ x, int K) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < (K >> 2); i += GEMV_THREADS)
        *reinterpret_cast<float4*>(&xs[(i >> 3) * XS_STRIDE + ((i & 7) << 2)]) = __ldg(&x4[i]);
}

// 8 nibbles of one word times 8 x-values (magic-number dequant, q-8 folded into constant).
__device__ __forceinline__ float dot8_q4(uint32_t w, const float4& xa, const float4& xb) {
    const float M = 8388616.0f;  // 2^23 + 8
    float a = 0.f;
    a = fmaf(__uint_as_float((w >>  0 & 0xFu) | 0x4B000000u) - M, xa.x, a);
    a = fmaf(__uint_as_float((w >>  4 & 0xFu) | 0x4B000000u) - M, xa.y, a);
    a = fmaf(__uint_as_float((w >>  8 & 0xFu) | 0x4B000000u) - M, xa.z, a);
    a = fmaf(__uint_as_float((w >> 12 & 0xFu) | 0x4B000000u) - M, xa.w, a);
    a = fmaf(__uint_as_float((w >> 16 & 0xFu) | 0x4B000000u) - M, xb.x, a);
    a = fmaf(__uint_as_float((w >> 20 & 0xFu) | 0x4B000000u) - M, xb.y, a);
    a = fmaf(__uint_as_float((w >> 24 & 0xFu) | 0x4B000000u) - M, xb.z, a);
    a = fmaf(__uint_as_float((w >> 28 & 0xFu) | 0x4B000000u) - M, xb.w, a);
    return a;
}
__device__ __forceinline__ float block_dot_q4(const uint4& q, const float* xb) {
    const float4* x4 = reinterpret_cast<const float4*>(xb);
    float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3], x4_ = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
    return dot8_q4(q.x, x0, x1) + dot8_q4(q.y, x2, x3) + dot8_q4(q.z, x4_, x5) + dot8_q4(q.w, x6, x7);
}

// 4 signed int8 of one word (PRMT byte -> low mantissa byte of 2^23 magic, after XOR 0x80).
__device__ __forceinline__ float dot4_q8(uint32_t w, const float4& x) {
    const float M = 8388736.0f;  // 2^23 + 128
    uint32_t u = w ^ 0x80808080u;
    float a = 0.f;
    a = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)) - M, x.x, a);
    a = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)) - M, x.y, a);
    a = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)) - M, x.z, a);
    a = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)) - M, x.w, a);
    return a;
}
__device__ __forceinline__ float block_dot_q8(const uint4& q0, const uint4& q1, const float* xb) {
    const float4* x4 = reinterpret_cast<const float4*>(xb);
    return dot4_q8(q0.x, x4[0]) + dot4_q8(q0.y, x4[1]) + dot4_q8(q0.z, x4[2]) + dot4_q8(q0.w, x4[3]) +
           dot4_q8(q1.x, x4[4]) + dot4_q8(q1.y, x4[5]) + dot4_q8(q1.z, x4[6]) + dot4_q8(q1.w, x4[7]);
}

// ---------------------------------------------------------------------------
// One warp = R rows. Lane l handles blocks l, l+32, l+64, ... (UNROLL 2, any nb >= 1 incl. odd).
// ---------------------------------------------------------------------------
template <int R>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_gemv_q4(const uint4* __restrict__ qs, const float* __restrict__ scales,
          const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    extern __shared__ float4 smem_f4[];
    float* xs = reinterpret_cast<float*>(smem_f4);
    stage_x(xs, x, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * GEMV_WARPS + warp) * R;
    if (row0 >= M) return;                       // warp-uniform, no further barriers
    const int nb = K >> 5;
    float acc[R];
    const uint4* qr[R]; const float* sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, M - 1);
        qr[r] = qs + (size_t)row * nb;
        sr[r] = scales + (size_t)row * nb;
        acc[r] = 0.f;
    }
    for (int b = lane; b < nb; b += 64) {
        const int b2 = b + 32;
        const bool h2 = b2 < nb;
        uint4 qa[R], qb[R]; float sa[R], sb[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            qa[r] = __ldg(&qr[r][b]); sa[r] = __ldg(&sr[r][b]);
            if (h2) { qb[r] = __ldg(&qr[r][b2]); sb[r] = __ldg(&sr[r][b2]); }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(sa[r], block_dot_q4(qa[r], xs + b * XS_STRIDE), acc[r]);
            if (h2) acc[r] = fmaf(sb[r], block_dot_q4(qb[r], xs + b2 * XS_STRIDE), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], o);
        if (lane == 0 && row0 + r < M) y[row0 + r] = acc[r];
    }
}

template <int R>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_gemv_q8(const uint4* __restrict__ qs, const float* __restrict__ scales,
          const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    extern __shared__ float4 smem_f4[];
    float* xs = reinterpret_cast<float*>(smem_f4);
    stage_x(xs, x, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * GEMV_WARPS + warp) * R;
    if (row0 >= M) return;
    const int nb = K >> 5;
    float acc[R];
    const uint4* qr[R]; const float* sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, M - 1);
        qr[r] = qs + (size_t)row * nb * 2;   // 32 B per block = 2 x uint4
        sr[r] = scales + (size_t)row * nb;
        acc[r] = 0.f;
    }
    for (int b = lane; b < nb; b += 64) {
        const int b2 = b + 32;
        const bool h2 = b2 < nb;
        uint4 qa0[R], qa1[R], qb0[R], qb1[R]; float sa[R], sb[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            qa0[r] = __ldg(&qr[r][2 * b]); qa1[r] = __ldg(&qr[r][2 * b + 1]); sa[r] = __ldg(&sr[r][b]);
            if (h2) { qb0[r] = __ldg(&qr[r][2 * b2]); qb1[r] = __ldg(&qr[r][2 * b2 + 1]); sb[r] = __ldg(&sr[r][b2]); }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(sa[r], block_dot_q8(qa0[r], qa1[r], xs + b * XS_STRIDE), acc[r]);
            if (h2) acc[r] = fmaf(sb[r], block_dot_q8(qb0[r], qb1[r], xs + b2 * XS_STRIDE), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], o);
        if (lane == 0 && row0 + r < M) y[row0 + r] = acc[r];
    }
}

template <typename F>
static cudaError_t launch(F kern, int R, const void* qs, const float* sc, const float* x, float* y,
                          int M, int K, cudaStream_t st) {
    if (K % 128 != 0 || (reinterpret_cast<uintptr_t>(x) & 15u)) return cudaErrorInvalidValue;
    const size_t smem = gemv_smem_bytes(K);
    if (smem > 48 * 1024) return cudaErrorInvalidValue;   // static-limit guard (K <= 6656)
    const int rows_per_block = GEMV_WARPS * R;
    const int grid = (M + rows_per_block - 1) / rows_per_block;
    kern<<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), sc, x, y, M, K);
    return cudaGetLastError();
}

cudaError_t gemv_q4_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st, int R) {
    return R == 1 ? launch(k_gemv_q4<1>, 1, qs, scales, x, y, M, K, st)
                  : launch(k_gemv_q4<2>, 2, qs, scales, x, y, M, K, st);
}
cudaError_t gemv_q8_f32(const int8_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st, int R) {
    return R == 1 ? launch(k_gemv_q8<1>, 1, qs, scales, x, y, M, K, st)
                  : launch(k_gemv_q8<2>, 2, qs, scales, x, y, M, K, st);
}

void gemv_print_attrs(int R) {
    struct E { const char* n; const void* f; } e[2] = {
        {"q4", R == 1 ? (const void*)k_gemv_q4<1> : (const void*)k_gemv_q4<2>},
        {"q8", R == 1 ? (const void*)k_gemv_q8<1> : (const void*)k_gemv_q8<2>}};
    const int Ks[3] = {1024, 2048, 6144};
    for (auto& k : e) {
        cudaFuncAttributes a; cudaFuncGetAttributes(&a, k.f);
        printf("  [attrs] gemv_%s R=%d: regs=%d static_smem=%zu local=%zu\n", k.n, R, a.numRegs,
               (size_t)a.sharedSizeBytes, (size_t)a.localSizeBytes);
        for (int K : Ks) {
            int nblk = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, k.f, GEMV_THREADS, gemv_smem_bytes(K));
            printf("          K=%d dyn_smem=%zu B -> %d blocks/SMM (%d warps)\n", K, gemv_smem_bytes(K), nblk, nblk * GEMV_WARPS);
        }
    }
}

// ===========================================================================================
// Stage B2: fused layer kernels
// ===========================================================================================
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// F1: RMSNorm prolog. Every block recomputes the (tiny, L2-resident) sum of squares and stages
// xn = x * 1/sqrt(mean(x^2)+eps) * w into padded smem. Caller must __syncthreads() afterwards.
__device__ __forceinline__ void stage_x_norm(float* xs, const float* __restrict__ x, const float* __restrict__ w,
                                             int K, float eps, float* red) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float ss = 0.f;
    for (int i = threadIdx.x; i < (K >> 2); i += GEMV_THREADS) {
        const float4 v = __ldg(&x4[i]);
        ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) t += red[i];
    const float inv = 1.0f / sqrtf(t / (float)K + eps);
    for (int i = threadIdx.x; i < (K >> 2); i += GEMV_THREADS) {
        float4 v = __ldg(&x4[i]);
        const float4 g = __ldg(&w4[i]);
        v.x = v.x * inv * g.x; v.y = v.y * inv * g.y; v.z = v.z * inv * g.z; v.w = v.w * inv * g.w;
        *reinterpret_cast<float4*>(&xs[(i >> 3) * XS_STRIDE + ((i & 7) << 2)]) = v;
    }
}

template <int R>
__device__ __forceinline__ void dot_rows_q4(const uint4* const (&qr)[R], const float* const (&sr)[R],
                                            const float* xs, int nb, int lane, float (&acc)[R]) {
    for (int b = lane; b < nb; b += 64) {
        const int b2 = b + 32;
        const bool h2 = b2 < nb;
        uint4 qa[R], qb[R]; float sa[R], sb[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            qa[r] = __ldg(&qr[r][b]); sa[r] = __ldg(&sr[r][b]);
            if (h2) { qb[r] = __ldg(&qr[r][b2]); sb[r] = __ldg(&sr[r][b2]); }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(sa[r], block_dot_q4(qa[r], xs + b * XS_STRIDE), acc[r]);
            if (h2) acc[r] = fmaf(sb[r], block_dot_q4(qb[r], xs + b2 * XS_STRIDE), acc[r]);
        }
    }
}
template <int R>
__device__ __forceinline__ void dot_rows_q8(const uint4* const (&qr)[R], const float* const (&sr)[R],
                                            const float* xs, int nb, int lane, float (&acc)[R]) {
    for (int b = lane; b < nb; b += 64) {
        const int b2 = b + 32;
        const bool h2 = b2 < nb;
        uint4 qa0[R], qa1[R], qb0[R], qb1[R]; float sa[R], sb[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            qa0[r] = __ldg(&qr[r][2 * b]); qa1[r] = __ldg(&qr[r][2 * b + 1]); sa[r] = __ldg(&sr[r][b]);
            if (h2) { qb0[r] = __ldg(&qr[r][2 * b2]); qb1[r] = __ldg(&qr[r][2 * b2 + 1]); sb[r] = __ldg(&sr[r][b2]); }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(sa[r], block_dot_q8(qa0[r], qa1[r], xs + b * XS_STRIDE), acc[r]);
            if (h2) acc[r] = fmaf(sb[r], block_dot_q8(qb0[r], qb1[r], xs + b2 * XS_STRIDE), acc[r]);
        }
    }
}
template <int R>
__device__ __forceinline__ void reduce_rows(float (&acc)[R]) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], o);
    }
}

// ---- Embedding lookup (Q4_S / Q8_S) ----
__global__ void k_embed(int dtype, const void* qs, const float* __restrict__ scales, int token, float* x, int H) {
    const int nb = H >> 5;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float s = __ldg(&scales[(size_t)token * nb + (i >> 5)]);
        float v;
        if (dtype == 2) {
            v = (float)static_cast<const int8_t*>(qs)[(size_t)token * H + i];
        } else {
            const uint32_t w = static_cast<const uint32_t*>(qs)[((size_t)token * nb + (i >> 5)) * 4 + ((i & 31) >> 3)];
            v = (float)((int)((w >> ((i & 7) << 2)) & 0xFu) - 8);
        }
        x[i] = v * s;
    }
}
cudaError_t embed_lookup(int dtype, const void* qs, const float* scales, int token, float* x, int H, cudaStream_t st) {
    if ((dtype != 1 && dtype != 2) || (H & 31)) return cudaErrorInvalidValue;
    k_embed<<<1, 256, 0, st>>>(dtype, qs, scales, token, x, H);
    return cudaGetLastError();
}

// ---- RoPE cos/sin table for one position (double precision, as in the CPU reference contract) ----
__global__ void k_rope_table(int pos, float theta, int D, float* cs) {
    const int j = threadIdx.x;
    const int half = D >> 1;
    if (j >= half) return;
    const double inv = pow((double)theta, -2.0 * (double)j / (double)D);
    const double a = (double)pos * inv;
    cs[j] = (float)cos(a);
    cs[half + j] = (float)sin(a);
}
cudaError_t rope_table(int pos, float theta, int D, float* cs, cudaStream_t st) {
    if (D > 256 || (D & 1)) return cudaErrorInvalidValue;
    k_rope_table<<<1, D / 2, 0, st>>>(pos, theta, D, cs);
    return cudaGetLastError();
}

// ---- F1+F2: RMSNorm + fused QKV ----
struct QkvW { const uint4* qs[3]; const float* sc[3]; };
template <int R>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_qkv_fused(QkvW w, const float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ out,
            int Mq, int Mk, int K, float eps) {
    extern __shared__ float4 smem_f4[];
    float* xs = reinterpret_cast<float*>(smem_f4);
    __shared__ float red[GEMV_WARPS];
    stage_x_norm(xs, x, nw, K, eps, red);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * GEMV_WARPS + warp) * R;
    if (row0 >= Mq + 2 * Mk) return;
    const int m = row0 < Mq ? 0 : (row0 < Mq + Mk ? 1 : 2);
    const int base = m == 0 ? 0 : (m == 1 ? Mq : Mq + Mk);
    const int nb = K >> 5;
    float acc[R];
    const uint4* qr[R]; const float* sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        qr[r] = w.qs[m] + (size_t)(row0 - base + r) * nb;
        sr[r] = w.sc[m] + (size_t)(row0 - base + r) * nb;
        acc[r] = 0.f;
    }
    dot_rows_q4<R>(qr, sr, xs, nb, lane, acc);
    reduce_rows<R>(acc);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) out[row0 + r] = acc[r];
    }
}
cudaError_t qkv_fused_q4(const uint32_t* const qs[3], const float* const sc[3], const float* x, const float* norm_w,
                         float* out, int Mq, int Mk, int K, float eps, cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if ((K & 127) || smem > 48 * 1024 || (Mq & 1) || (Mk & 1)) return cudaErrorInvalidValue;
    QkvW w;
    for (int i = 0; i < 3; ++i) { w.qs[i] = reinterpret_cast<const uint4*>(qs[i]); w.sc[i] = sc[i]; }
    const int rows = Mq + 2 * Mk, rpb = GEMV_WARPS * 2;
    k_qkv_fused<2><<<(rows + rpb - 1) / rpb, GEMV_THREADS, smem, st>>>(w, x, norm_w, out, Mq, Mk, K, eps);
    return cudaGetLastError();
}

// ---- F3: per-head QK RMSNorm + RoPE + KV write.  One warp per head (D == 128, 4 elems/lane). ----
__global__ void __launch_bounds__(128)
k_qknorm_rope_kv(float* qkv, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ cs,
                 float* kc, float* vc, int pos, int max_seq, int nH, int nKV, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int u = blockIdx.x * 4 + warp;
    if (u >= nH + 2 * nKV) return;
    constexpr int D = 128;
    if (u >= nH + nKV) {                       // V head: plain copy into the cache
        const int h = u - nH - nKV;
        const float* v = qkv + (size_t)(nH + nKV + h) * D;
        float* dst = vc + ((size_t)h * max_seq + pos) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = v[lane + 32 * i];
        return;
    }
    const bool isq = u < nH;
    float* p = qkv + (size_t)u * D;           // q heads first, k heads right after
    const float* nwt = isq ? qn : kn;
    float v[4]; float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = p[lane + 32 * i]; ss = fmaf(v[i], v[i], ss); }
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / (float)D + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = v[i] * inv * __ldg(&nwt[lane + 32 * i]);
    float o[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = lane + 32 * i;
        const float c = __ldg(&cs[j]), s = __ldg(&cs[64 + j]);
        o[i]     = v[i] * c - v[i + 2] * s;
        o[i + 2] = v[i + 2] * c + v[i] * s;
    }
    float* dst = isq ? p : (kc + ((size_t)(u - nH) * max_seq + pos) * D);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = o[i];
}
cudaError_t qknorm_rope_kv(float* qkv, const float* q_norm, const float* k_norm, const float* cs, float* kc, float* vc,
                           int pos, int max_seq, int nH, int nKV, float eps, cudaStream_t st) {
    const int units = nH + 2 * nKV;
    k_qknorm_rope_kv<<<(units + 3) / 4, 128, 0, st>>>(qkv, q_norm, k_norm, cs, kc, vc, pos, max_seq, nH, nKV, eps);
    return cudaGetLastError();
}

// ---- GQA decode attention: one block (256 thr) per q head, scores in dynamic smem ----
__global__ void __launch_bounds__(256)
k_attention(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
            float* __restrict__ out, int len, int max_seq, int nH, int nKV) {
    extern __shared__ float sc[];             // [len]
    __shared__ float red[8];
    __shared__ float part[128];
    constexpr int D = 128;
    const int h = blockIdx.x, kvh = h / (nH / nKV);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = rsqrtf((float)D);
    const float4 qv = reinterpret_cast<const float4*>(q + (size_t)h * D)[lane];
    const float* kb = kc + (size_t)kvh * max_seq * D;
    const float* vb = vc + (size_t)kvh * max_seq * D;
    for (int t = warp; t < len; t += 8) {
        const float4 kv = __ldg(&reinterpret_cast<const float4*>(kb + (size_t)t * D)[lane]);
        float d = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        d = warp_sum(d);
        if (lane == 0) sc[t] = d * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int t = threadIdx.x; t < len; t += 256) m = fmaxf(m, sc[t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float s = 0.f;
    for (int t = threadIdx.x; t < len; t += 256) { const float e = expf(sc[t] - m); sc[t] = e; s += e; }
    s = warp_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const int d = threadIdx.x & 127, half = threadIdx.x >> 7;
    float a0 = 0.f, a1 = 0.f;
    int t = half;
    for (; t + 2 < len; t += 4) {
        a0 = fmaf(sc[t], __ldg(&vb[(size_t)t * D + d]), a0);
        a1 = fmaf(sc[t + 2], __ldg(&vb[(size_t)(t + 2) * D + d]), a1);
    }
    for (; t < len; t += 2) a0 = fmaf(sc[t], __ldg(&vb[(size_t)t * D + d]), a0);
    a0 += a1;
    if (half == 1) part[d] = a0;
    __syncthreads();
    if (half == 0) out[(size_t)h * D + d] = (a0 + part[d]) / tot;
}
cudaError_t attention_decode(const float* q, const float* kc, const float* vc, float* out,
                             int len, int max_seq, int nH, int nKV, cudaStream_t st) {
    const size_t smem = (size_t)len * sizeof(float);
    if (len < 1 || smem > 48 * 1024 - 1024 || nH % nKV) return cudaErrorInvalidValue;
    k_attention<<<nH, 256, smem, st>>>(q, kc, vc, out, len, max_seq, nH, nKV);
    return cudaGetLastError();
}

// ---- F5: GEMV (Q4_S) with residual-add epilog ----
template <int R>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_gemv_q4_resid(const uint4* __restrict__ qs, const float* __restrict__ scales, const float* __restrict__ x,
                const float* resid, float* out, int M, int K) {
    extern __shared__ float4 smem_f4[];
    float* xs = reinterpret_cast<float*>(smem_f4);
    stage_x(xs, x, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * GEMV_WARPS + warp) * R;
    if (row0 >= M) return;
    const int nb = K >> 5;
    float acc[R];
    const uint4* qr[R]; const float* sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, M - 1);
        qr[r] = qs + (size_t)row * nb; sr[r] = scales + (size_t)row * nb; acc[r] = 0.f;
    }
    dot_rows_q4<R>(qr, sr, xs, nb, lane, acc);
    reduce_rows<R>(acc);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) if (row0 + r < M) out[row0 + r] = resid[row0 + r] + acc[r];
    }
}
cudaError_t gemv_q4_resid(const uint32_t* qs, const float* scales, const float* x, const float* resid, float* out,
                          int M, int K, cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if ((K & 127) || smem > 48 * 1024 || (reinterpret_cast<uintptr_t>(x) & 15u)) return cudaErrorInvalidValue;
    k_gemv_q4_resid<2><<<(M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2), GEMV_THREADS, smem, st>>>(
        reinterpret_cast<const uint4*>(qs), scales, x, resid, out, M, K);
    return cudaGetLastError();
}

// ---- F4: RMSNorm + gate/up + SwiGLU.  One warp = gate row i AND up row i (R=2 machinery). ----
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_gateup_swiglu(const uint4* __restrict__ gq, const float* __restrict__ gs, const uint4* __restrict__ uq,
                const float* __restrict__ us, const float* __restrict__ x, const float* __restrict__ nw,
                float* __restrict__ out, int M, int K, float eps) {
    extern __shared__ float4 smem_f4[];
    float* xs = reinterpret_cast<float*>(smem_f4);
    __shared__ float red[GEMV_WARPS];
    stage_x_norm(xs, x, nw, K, eps, red);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GEMV_WARPS + warp;
    if (row >= M) return;
    const int nb = K >> 5;
    const uint4* qr[2] = {gq + (size_t)row * nb, uq + (size_t)row * nb};
    const float* sr[2] = {gs + (size_t)row * nb, us + (size_t)row * nb};
    float acc[2] = {0.f, 0.f};
    dot_rows_q4<2>(qr, sr, xs, nb, lane, acc);
    reduce_rows<2>(acc);
    if (lane == 0) out[row] = (acc[0] / (1.0f + expf(-acc[0]))) * acc[1];
}
cudaError_t gateup_swiglu_q4(const uint32_t* gq, const float* gs, const uint32_t* uq, const float* us,
                             const float* x, const float* norm_w, float* out, int M, int K, float eps, cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if ((K & 127) || smem > 48 * 1024) return cudaErrorInvalidValue;
    k_gateup_swiglu<<<(M + GEMV_WARPS - 1) / GEMV_WARPS, GEMV_THREADS, smem, st>>>(
        reinterpret_cast<const uint4*>(gq), gs, reinterpret_cast<const uint4*>(uq), us, x, norm_w, out, M, K, eps);
    return cudaGetLastError();
}

// ---- F6: final RMSNorm + LM head + logit write + per-block argmax ----
template <bool Q8>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_lmhead(const uint4* __restrict__ qs, const float* __restrict__ scales, const float* __restrict__ xn, float* __restrict__ logits, float* __restrict__ blk_val,
         int* __restrict__ blk_idx, int M, int K) {
    constexpr int R = 2;
    extern __shared__ float4 smem_f4[];
    float* xs = reinterpret_cast<float*>(smem_f4);
    __shared__ float cv[GEMV_WARPS * R];
    __shared__ int   ci[GEMV_WARPS * R];
    stage_x(xs, xn, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * GEMV_WARPS + warp) * R;
    const int nb = K >> 5;
    float acc[R];
    const uint4* qr[R]; const float* sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, M - 1);
        qr[r] = qs + (size_t)row * nb * (Q8 ? 2 : 1);
        sr[r] = scales + (size_t)row * nb;
        acc[r] = 0.f;
    }
    if (Q8) dot_rows_q8<R>(qr, sr, xs, nb, lane, acc); else dot_rows_q4<R>(qr, sr, xs, nb, lane, acc);
    reduce_rows<R>(acc);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            const bool ok = row < M;
            if (ok) logits[row] = acc[r];
            cv[warp * R + r] = ok ? acc[r] : -INFINITY;
            ci[warp * R + r] = ok ? row : 0x7fffffff;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best = cv[0]; int bi = ci[0];
        for (int j = 1; j < GEMV_WARPS * R; ++j)
            if (cv[j] > best || (cv[j] == best && ci[j] < bi)) { best = cv[j]; bi = ci[j]; }
        blk_val[blockIdx.x] = best; blk_idx[blockIdx.x] = bi;
    }
}
int lmhead_num_blocks(int M) { return (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2); }
// 1-block final RMSNorm: xn = x * rsqrt(mean(x^2)+eps) * w  (written once, L2-hot, read by all F6 blocks)
__global__ void __launch_bounds__(GEMV_THREADS)
k_final_rms_norm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ xn, int K, float eps) {
    __shared__ float red[GEMV_WARPS];
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float ss = 0.f;
    for (int i = threadIdx.x; i < (K >> 2); i += GEMV_THREADS) {
        const float4 v = x4[i];
        ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) t += red[i];
    const float inv = 1.0f / sqrtf(t / (float)K + eps);
    for (int i = threadIdx.x; i < (K >> 2); i += GEMV_THREADS) {
        float4 v = x4[i]; const float4 g = w4[i];
        v.x = v.x * inv * g.x; v.y = v.y * inv * g.y; v.z = v.z * inv * g.z; v.w = v.w * inv * g.w;
        reinterpret_cast<float4*>(xn)[i] = v;
    }
}
cudaError_t final_rms_norm(const float* x, const float* norm_w, float* xn, int K, float eps, cudaStream_t st) {
    if ((K & 127) || K > 4096) return cudaErrorInvalidValue;
    k_final_rms_norm<<<1, GEMV_THREADS, 0, st>>>(x, norm_w, xn, K, eps);
    return cudaGetLastError();
}
cudaError_t lmhead_fused(int dtype, const void* qs, const float* scales, const float* xn,
                         float* logits, float* blk_val, int* blk_idx, int M, int K, cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if ((K & 127) || smem > 48 * 1024 || (dtype != 1 && dtype != 2)) return cudaErrorInvalidValue;
    const int grid = lmhead_num_blocks(M);
    if (dtype == 2)
        k_lmhead<true><<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), scales, xn, logits, blk_val, blk_idx, M, K);
    else
        k_lmhead<false><<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), scales, xn, logits, blk_val, blk_idx, M, K);
    return cudaGetLastError();
}

__global__ void __launch_bounds__(256)
k_argmax_final(const float* __restrict__ bv, const int* __restrict__ bi, int n, int* out) {
    __shared__ float sv[8]; __shared__ int si[8];
    float best = -INFINITY; int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float v = bv[i]; const int j = bi[i];
        if (v > best || (v == best && j < idx)) { best = v; idx = j; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, best, o); const int j = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v > best || (v == best && j < idx)) { best = v; idx = j; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = best; si[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        best = sv[0]; idx = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > best || (sv[w] == best && si[w] < idx)) { best = sv[w]; idx = si[w]; }
        out[0] = (idx == 0x7fffffff) ? 0 : idx;
    }
}
cudaError_t argmax_final(const float* blk_val, const int* blk_idx, int n, int* out_idx, cudaStream_t st) {
    k_argmax_final<<<1, 256, 0, st>>>(blk_val, blk_idx, n, out_idx);
    return cudaGetLastError();
}

// ---- GPU sampling: temperature + top-k + top-p, single block of 1024 threads ----
// top-k / top-p thresholds are found by bisection on the logit value (no sort, no scratch memory).
__device__ __forceinline__ float block_red(float v, int op, float* sm) {   // op 0 = sum, 1 = max, 2 = min
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = op == 0 ? v + u : (op == 1 ? fmaxf(v, u) : fminf(v, u));
    }
    __syncthreads();
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float r = sm[0];
    for (int i = 1; i < (int)(blockDim.x >> 5); ++i) r = op == 0 ? r + sm[i] : (op == 1 ? fmaxf(r, sm[i]) : fminf(r, sm[i]));
    return r;
}
__device__ __forceinline__ uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__global__ void __launch_bounds__(1024, 1)
k_sample(const float* __restrict__ logits, int V, float inv_t, int top_k, float top_p,
         uint64_t seed, uint64_t counter, int* out) {
    __shared__ float sm[32];
    __shared__ float scan[1024];
    __shared__ int res;
    const int tid = threadIdx.x;
    float mx = -INFINITY, mn = INFINITY;
    for (int i = tid; i < V; i += 1024) { const float l = logits[i]; mx = fmaxf(mx, l); mn = fminf(mn, l); }
    mx = block_red(mx, 1, sm); mn = block_red(mn, 2, sm);
    float thr = mn;
    if (top_k > 0 && top_k < V) {
        float lo = mn, hi = mx;
        for (int it = 0; it < 40; ++it) {
            const float mid = 0.5f * (lo + hi);
            float c = 0.f;
            for (int i = tid; i < V; i += 1024) c += (logits[i] >= mid) ? 1.f : 0.f;
            c = block_red(c, 0, sm);
            if (c >= (float)top_k) lo = mid; else hi = mid;
        }
        thr = lo;
    }
    if (top_p < 1.0f) {
        float z = 0.f;
        for (int i = tid; i < V; i += 1024) { const float l = logits[i]; if (l >= thr) z += expf((l - mx) * inv_t); }
        z = block_red(z, 0, sm);
        const float target = top_p * z;
        float lo = thr, hi = mx + 1.0f;
        for (int it = 0; it < 40; ++it) {
            const float mid = 0.5f * (lo + hi);
            float s = 0.f;
            for (int i = tid; i < V; i += 1024) { const float l = logits[i]; if (l >= mid) s += expf((l - mx) * inv_t); }
            s = block_red(s, 0, sm);
            if (s >= target) lo = mid; else hi = mid;
        }
        thr = lo;
    }
    // inverse-CDF draw over the kept set; each thread owns a contiguous chunk (deterministic order)
    const int chunk = (V + 1023) / 1024;
    const int b = tid * chunk, e = min(V, b + chunk);
    float part = 0.f;
    for (int i = b; i < e; ++i) { const float l = logits[i]; if (l >= thr) part += expf((l - mx) * inv_t); }
    scan[tid] = part;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const float add = tid >= off ? scan[tid - off] : 0.f;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    const float total = scan[1023];
    const float u = (float)(splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) * (1.0f / 16777216.0f) * total;
    if (tid == 0) res = -1;
    __syncthreads();
    const float incl = scan[tid], excl = tid > 0 ? scan[tid - 1] : 0.f;
    if (part > 0.f && u >= excl && u < incl) {
        float cum = excl; int pick = -1;
        for (int i = b; i < e; ++i) {
            const float l = logits[i];
            if (l >= thr) { cum += expf((l - mx) * inv_t); pick = i; if (cum > u) break; }
        }
        res = pick;
    }
    __syncthreads();
    if (res < 0) {      // rounding fallback: lowest index of the max logit
        int cand = 0x7fffffff;
        for (int i = tid; i < V; i += 1024) if (logits[i] == mx) { cand = i; break; }
        for (int o = 16; o > 0; o >>= 1) cand = min(cand, __shfl_xor_sync(0xffffffffu, cand, o));
        __syncthreads();
        if ((tid & 31) == 0) ((int*)sm)[tid >> 5] = cand;
        __syncthreads();
        if (tid == 0) { int c = ((int*)sm)[0]; for (int w = 1; w < 32; ++w) c = min(c, ((int*)sm)[w]); out[0] = (c < V) ? c : 0; }
    } else if (tid == 0) {
        out[0] = res;
    }
}
cudaError_t sample_logits(const float* logits, int V, float temperature, int top_k, float top_p,
                          uint64_t seed, uint64_t counter, int* out, cudaStream_t st) {
    if (temperature <= 0.f || V <= 0) return cudaErrorInvalidValue;
    k_sample<<<1, 1024, 0, st>>>(logits, V, 1.0f / temperature, top_k, top_p, seed, counter, out);
    return cudaGetLastError();
}

void fused_print_attrs() {
    struct E { const char* n; const void* f; } e[] = {
        {"qkv_fused", (const void*)k_qkv_fused<2>}, {"qknorm_rope_kv", (const void*)k_qknorm_rope_kv},
        {"attention", (const void*)k_attention},    {"gemv_q4_resid", (const void*)k_gemv_q4_resid<2>},
        {"gateup_swiglu", (const void*)k_gateup_swiglu}, {"lmhead_q8(F6)", (const void*)k_lmhead<true>},
        {"lmhead_q4(F6)", (const void*)k_lmhead<false>}, {"sample", (const void*)k_sample}};
    for (auto& k : e) {
        cudaFuncAttributes a; cudaFuncGetAttributes(&a, k.f);
        printf("  [attrs] %-16s regs=%d static_smem=%zu local(spill)=%zu B\n", k.n, a.numRegs,
               (size_t)a.sharedSizeBytes, (size_t)a.localSizeBytes);
    }
}


} // namespace mxw_cuda
