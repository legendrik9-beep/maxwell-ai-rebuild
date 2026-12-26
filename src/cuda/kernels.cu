// Maxwell-LLM CUDA kernels, sm_50.  Stage B1: gemv_q4_f32 / gemv_q8_f32.
#include "kernels.cuh"
#include <cuda_fp16.h>
#include <cstdio>

namespace mxw_cuda {

#define GEMV_THREADS 256
#define GEMV_WARPS   (GEMV_THREADS / 32)
#define XS_STRIDE    32   // floats per 32-weight block (XOR-swizzled float4: conflict-free, 30720 B @ K=7680 -> 2 blk/SMM)

static constexpr int kGemvPersistGridSmallK = 12; // Winner vs 24 on every Q4 shape (multiple of 3 SMM x 4 blk = 12)
static constexpr int kGemvPersistGridLargeK = 6;  // Winner vs 12 on down_proj (multiple of 3 SMM x 2 blk = 6)

size_t gemv_smem_bytes(int K) { return (size_t)K * sizeof(float); }

// Scale conversion helper: keep ScaleT raw across __ldg/prefetch, convert only at use site
// so global load latency stays hidden behind block_dot / GEMM FMA loops (no F2F stall on sm_50).
__device__ __forceinline__ float scale_to_f32(float v) { return v; }
__device__ __forceinline__ float scale_to_f32(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// Stage x into XOR-swizzled shared memory (coalesced float4 global loads, 0-conflict float4 STS/LDS).
__device__ __forceinline__ void stage_x(float4* xs4, const float* __restrict__ x, int K) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < (K >> 2); i += GEMV_THREADS) {
        const int b = i >> 3;
        const int j = i & 7;
        xs4[(b << 3) | (j ^ (b & 7))] = __ldg(&x4[i]);
    }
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
__device__ __forceinline__ float block_dot_q4(const uint4& q, const float4* xb4, int sw) {
    float s = dot8_q4(q.x, xb4[0 ^ sw], xb4[1 ^ sw]);
    s += dot8_q4(q.y, xb4[2 ^ sw], xb4[3 ^ sw]);
    s += dot8_q4(q.z, xb4[4 ^ sw], xb4[5 ^ sw]);
    s += dot8_q4(q.w, xb4[6 ^ sw], xb4[7 ^ sw]);
    return s;
}

__device__ __forceinline__ void block_dot2_q4(const uint4& q0, const uint4& q1,
                                              const float4* xb4, int sw,
                                              float& d0, float& d1) {
    {
        const float4 xa = xb4[0 ^ sw], xb = xb4[1 ^ sw];
        d0 += dot8_q4(q0.x, xa, xb);
        d1 += dot8_q4(q1.x, xa, xb);
    }
    {
        const float4 xa = xb4[2 ^ sw], xb = xb4[3 ^ sw];
        d0 += dot8_q4(q0.y, xa, xb);
        d1 += dot8_q4(q1.y, xa, xb);
    }
    {
        const float4 xa = xb4[4 ^ sw], xb = xb4[5 ^ sw];
        d0 += dot8_q4(q0.z, xa, xb);
        d1 += dot8_q4(q1.z, xa, xb);
    }
    {
        const float4 xa = xb4[6 ^ sw], xb = xb4[7 ^ sw];
        d0 += dot8_q4(q0.w, xa, xb);
        d1 += dot8_q4(q1.w, xa, xb);
    }
}

template <typename ScaleT>
__device__ __forceinline__ void dot_pair_q4(const uint4* __restrict__ qr0, const ScaleT* __restrict__ sr0,
                                            int dr, const float4* xs4, int nb, int lane,
                                            float& acc0, float& acc1) {
    const int sw = lane & 7;
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        const uint4  q0 = __ldg(&qr0[b]);
        const ScaleT s0 = __ldg(&sr0[b]);
        const uint4  q1 = __ldg(&qr0[b + dr]);
        const ScaleT s1 = __ldg(&sr0[b + dr]);
        float d0 = 0.f, d1 = 0.f;
        block_dot2_q4(q0, q1, xs4 + (b << 3), sw, d0, d1);
        acc0 = fmaf(scale_to_f32(s0), d0, acc0);
        acc1 = fmaf(scale_to_f32(s1), d1, acc1);
    }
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
__device__ __forceinline__ float block_dot_q8(const uint4& q0, const uint4& q1, const float4* xb4, int sw) {
    return dot4_q8(q0.x, xb4[0 ^ sw]) + dot4_q8(q0.y, xb4[1 ^ sw]) + dot4_q8(q0.z, xb4[2 ^ sw]) + dot4_q8(q0.w, xb4[3 ^ sw]) +
           dot4_q8(q1.x, xb4[4 ^ sw]) + dot4_q8(q1.y, xb4[5 ^ sw]) + dot4_q8(q1.z, xb4[6 ^ sw]) + dot4_q8(q1.w, xb4[7 ^ sw]);
}

// ---------------------------------------------------------------------------
// Persistent grid-stride Q4 GEMV over 16-row (R=2) or 8-row (R=1) tiles.
// stage_x runs once per CTA; #pragma unroll 1 + block_dot2_q4 keeps 0 B spill.
// ---------------------------------------------------------------------------
template <int R, typename ScaleT, int MIN_BLK>
__global__ void __launch_bounds__(GEMV_THREADS, MIN_BLK)
k_gemv_q4(const uint4* __restrict__ qs, const ScaleT* __restrict__ scales,
          const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    extern __shared__ float4 smem_f4[];
    stage_x(smem_f4, x, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int num_tiles = (M + GEMV_WARPS * R - 1) / (GEMV_WARPS * R);

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int row0 = (tile * GEMV_WARPS + warp) * R;
        if (row0 >= M) break;
        if constexpr (R == 2) {
            const int dr = (row0 + 1 < M) ? nb : 0;
            float acc0 = 0.f, acc1 = 0.f;
            dot_pair_q4<ScaleT>(qs + (size_t)row0 * nb, scales + (size_t)row0 * nb,
                                dr, smem_f4, nb, lane, acc0, acc1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane == 0) {
                y[row0] = acc0;
                if (row0 + 1 < M) y[row0 + 1] = acc1;
            }
        } else {
            const int sw = lane & 7;
            const uint4* __restrict__ qr = qs + (size_t)row0 * nb;
            const ScaleT* __restrict__ sr = scales + (size_t)row0 * nb;
            float acc = 0.f;
#pragma unroll 1
            for (int b = lane; b < nb; b += 32) {
                const uint4 q = __ldg(&qr[b]);
                const ScaleT s = __ldg(&sr[b]);
                acc = fmaf(scale_to_f32(s), block_dot_q4(q, smem_f4 + (b << 3), sw), acc);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) y[row0] = acc;
        }
    }
}

template <int R, typename ScaleT>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_gemv_q8(const uint4* __restrict__ qs, const ScaleT* __restrict__ scales,
          const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    extern __shared__ float4 smem_f4[];
    stage_x(smem_f4, x, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sw = lane & 7;
    const int row0 = (blockIdx.x * GEMV_WARPS + warp) * R;
    if (row0 >= M) return;
    const int nb = K >> 5;
    float acc[R];
    const uint4* qr[R]; const ScaleT* sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, M - 1);
        qr[r] = qs + (size_t)row * nb * 2;   // 32 B per block = 2 x uint4
        sr[r] = scales + (size_t)row * nb;
        acc[r] = 0.f;
    }
    for (int b = lane; b < nb; b += 64) {
        uint4 q0[R], q1[R]; ScaleT s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q0[r] = __ldg(&qr[r][2 * b]); q1[r] = __ldg(&qr[r][2 * b + 1]); s[r] = __ldg(&sr[r][b]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = block_dot_q8(q0[r], q1[r], smem_f4 + (b << 3), sw);
            acc[r] = fmaf(scale_to_f32(s[r]), d, acc[r]);
        }
        const int b2 = b + 32;
        if (b2 < nb) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q0[r] = __ldg(&qr[r][2 * b2]); q1[r] = __ldg(&qr[r][2 * b2 + 1]); s[r] = __ldg(&sr[r][b2]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = block_dot_q8(q0[r], q1[r], smem_f4 + (b2 << 3), sw);
                acc[r] = fmaf(scale_to_f32(s[r]), d, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], o);
        if (lane == 0 && row0 + r < M) y[row0 + r] = acc[r];
    }
}

template <typename F, typename ScaleT>
static cudaError_t launch(F kern, int R, const void* qs, const ScaleT* sc, const float* x, float* y,
                          int M, int K, cudaStream_t st) {
    if (!qs || !sc || !x || !y || M <= 0 || K <= 0 || K % 128 != 0 ||
        (reinterpret_cast<uintptr_t>(qs) & 15u) || (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    const size_t smem = gemv_smem_bytes(K);
    if (smem > 48 * 1024) return cudaErrorInvalidValue;   // static-limit guard
    const int rows_per_block = GEMV_WARPS * R;
    const int grid = (M + rows_per_block - 1) / rows_per_block;
    kern<<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), sc, x, y, M, K);
    return cudaGetLastError();
}

template <typename ScaleT>
static cudaError_t launch_gemv_q4(int R, const uint32_t* qs, const ScaleT* sc, const float* x, float* y,
                                  int M, int K, cudaStream_t st) {
    if (!qs || !sc || !x || !y || M <= 0 || K <= 0 || K % 128 != 0 ||
        (reinterpret_cast<uintptr_t>(qs) & 15u) || (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    const size_t smem = gemv_smem_bytes(K);
    if (smem > 48 * 1024) return cudaErrorInvalidValue;   // static-limit guard
    const int rows_per_block = GEMV_WARPS * R;
    const int num_tiles = (M + rows_per_block - 1) / rows_per_block;
    const uint4* qs4 = reinterpret_cast<const uint4*>(qs);
    if (K > 4096) {
        const int grid = (num_tiles < kGemvPersistGridLargeK) ? num_tiles : kGemvPersistGridLargeK;
        if (R == 1) k_gemv_q4<1, ScaleT, 2><<<grid, GEMV_THREADS, smem, st>>>(qs4, sc, x, y, M, K);
        else        k_gemv_q4<2, ScaleT, 2><<<grid, GEMV_THREADS, smem, st>>>(qs4, sc, x, y, M, K);
    } else {
        const int grid = (num_tiles < kGemvPersistGridSmallK) ? num_tiles : kGemvPersistGridSmallK;
        if (R == 1) k_gemv_q4<1, ScaleT, 4><<<grid, GEMV_THREADS, smem, st>>>(qs4, sc, x, y, M, K);
        else        k_gemv_q4<2, ScaleT, 4><<<grid, GEMV_THREADS, smem, st>>>(qs4, sc, x, y, M, K);
    }
    return cudaGetLastError();
}

cudaError_t gemv_q4_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st, int R) {
    return launch_gemv_q4<float>(R, qs, scales, x, y, M, K, st);
}
cudaError_t gemv_q4_f32(const uint32_t* qs, const uint16_t* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st, int R) {
    return launch_gemv_q4<uint16_t>(R, qs, scales, x, y, M, K, st);
}
cudaError_t gemv_q8_f32(const int8_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st, int R) {
    return R == 1 ? launch(k_gemv_q8<1, float>, 1, qs, scales, x, y, M, K, st)
                  : launch(k_gemv_q8<2, float>, 2, qs, scales, x, y, M, K, st);
}
cudaError_t gemv_q8_f32(const int8_t* qs, const uint16_t* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st, int R) {
    return R == 1 ? launch(k_gemv_q8<1, uint16_t>, 1, qs, scales, x, y, M, K, st)
                  : launch(k_gemv_q8<2, uint16_t>, 2, qs, scales, x, y, M, K, st);
}

void gemv_print_attrs(int R) {
    struct E { const char* n; const void* f; } e[6] = {
        {"q4_f32",       R == 1 ? (const void*)k_gemv_q4<1, float, 4>    : (const void*)k_gemv_q4<2, float, 4>},
        {"q4_f16",       R == 1 ? (const void*)k_gemv_q4<1, uint16_t, 4> : (const void*)k_gemv_q4<2, uint16_t, 4>},
        {"q4_f32_kgt4k", R == 1 ? (const void*)k_gemv_q4<1, float, 2>    : (const void*)k_gemv_q4<2, float, 2>},
        {"q4_f16_kgt4k", R == 1 ? (const void*)k_gemv_q4<1, uint16_t, 2> : (const void*)k_gemv_q4<2, uint16_t, 2>},
        {"q8_f32",       R == 1 ? (const void*)k_gemv_q8<1, float>       : (const void*)k_gemv_q8<2, float>},
        {"q8_f16",       R == 1 ? (const void*)k_gemv_q8<1, uint16_t>    : (const void*)k_gemv_q8<2, uint16_t>}};
    const int Ks[4] = {1024, 2048, 6144, 7680};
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
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// F1: RMSNorm prolog. Every block recomputes the (tiny, L2-resident) sum of squares and stages
// xn = x * 1/sqrt(mean(x^2)+eps) * w into XOR-swizzled smem. Caller must __syncthreads() afterwards.
__device__ __forceinline__ void stage_x_norm(float4* xs4, const float* __restrict__ x, const float* __restrict__ w,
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
        const int b = i >> 3;
        const int j = i & 7;
        xs4[(b << 3) | (j ^ (b & 7))] = v;
    }
}

template <int R, typename ScaleT>
__device__ __forceinline__ void dot_rows_q8(const uint4* const (&qr)[R], const ScaleT* const (&sr)[R],
                                            const float4* xs4, int nb, int lane, float (&acc)[R]) {
    const int sw = lane & 7;
    for (int b = lane; b < nb; b += 64) {
        uint4 q0[R], q1[R]; ScaleT s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q0[r] = __ldg(&qr[r][2 * b]); q1[r] = __ldg(&qr[r][2 * b + 1]); s[r] = __ldg(&sr[r][b]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = block_dot_q8(q0[r], q1[r], xs4 + (b << 3), sw);
            acc[r] = fmaf(scale_to_f32(s[r]), d, acc[r]);
        }
        const int b2 = b + 32;
        if (b2 < nb) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q0[r] = __ldg(&qr[r][2 * b2]); q1[r] = __ldg(&qr[r][2 * b2 + 1]); s[r] = __ldg(&sr[r][b2]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = block_dot_q8(q0[r], q1[r], xs4 + (b2 << 3), sw);
                acc[r] = fmaf(scale_to_f32(s[r]), d, acc[r]);
            }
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

// ---- Embedding lookup (Q4_S / Q8_S / Q4_S_F16 / Q8_S_F16 / Q8_SP_F16) ----
template <typename ScaleT>
__global__ void k_embed(bool is_q8, const void* qs, const ScaleT* __restrict__ scales, int token, float* x, int H) {
    const int nb = H >> 5;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float s = scale_to_f32(__ldg(&scales[(size_t)token * nb + (i >> 5)]));
        float v;
        if (is_q8) {
            v = (float)static_cast<const int8_t*>(qs)[(size_t)token * H + i];
        } else {
            const uint32_t w = static_cast<const uint32_t*>(qs)[((size_t)token * nb + (i >> 5)) * 4 + ((i & 31) >> 3)];
            v = (float)((int)((w >> ((i & 7) << 2)) & 0xFu) - 8);
        }
        x[i] = v * s;
    }
}
__global__ void k_embed_q8sp_f16(const uint32_t* __restrict__ hi_qs, const uint32_t* __restrict__ lo_qs,
                                 const uint16_t* __restrict__ scales, int token, float* __restrict__ x, int H) {
    const int nb = H >> 5;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const size_t blk = (size_t)token * nb + (i >> 5);
        const float s = scale_to_f32(__ldg(&scales[blk]));
        const size_t w_idx = blk * 4 + ((i & 31) >> 3);
        const int shift = (i & 7) << 2;
        const uint32_t hi = (__ldg(&hi_qs[w_idx]) >> shift) & 0xFu;
        const uint32_t lo = (__ldg(&lo_qs[w_idx]) >> shift) & 0xFu;
        x[i] = (float)((int)((hi << 4) | lo) - 128) * s;
    }
}
cudaError_t embed_lookup(int dtype, const void* qs, const void* scales, int token, float* x, int H, cudaStream_t st, int V) {
    if (!qs || !scales || !x || (dtype < 1 || dtype > 5) || H <= 0 || (H & 31) ||
        token < 0 || (V > 0 && token >= V))
        return cudaErrorInvalidValue;
    if (dtype == 5) {
        if (V <= 0) return cudaErrorInvalidValue;
        const uint32_t* hi_qs = static_cast<const uint32_t*>(qs);
        const uint32_t* lo_qs = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(qs) + (size_t)V * (size_t)(H >> 1));
        k_embed_q8sp_f16<<<1, 256, 0, st>>>(hi_qs, lo_qs, static_cast<const uint16_t*>(scales), token, x, H);
        return cudaGetLastError();
    }
    const bool is_q8  = (dtype == 2 || dtype == 4);
    const bool is_f16 = (dtype == 3 || dtype == 4);
    if (is_f16) k_embed<uint16_t><<<1, 256, 0, st>>>(is_q8, qs, static_cast<const uint16_t*>(scales), token, x, H);
    else        k_embed<float><<<1, 256, 0, st>>>(is_q8, qs, static_cast<const float*>(scales), token, x, H);
    return cudaGetLastError();
}

// Cody-Waite FP64 range reduction to [-pi/4, pi/4] + degree-14/15 Horner polynomial.
// Avoids libdevice sincos(double) 48 B Payne-Hanek stack frame on sm_50 -> 0 B spill,
// full 50+ bit FP64 accuracy -> bit-identical FP32 cos/sin vs CPU std::cos/std::sin.
__device__ __forceinline__ void rope_sincos_f64(double a, float& out_s, float& out_c) {
    constexpr double kInvPiOver2 = 0.636619772367581343075535053490057448;
    constexpr double kPiOver2Hi  = 1.570796326794896557998981734272092581;   // 0x1.921fb54442d18p+0
    constexpr double kPiOver2Lo  = 6.12323399573676588613032966137500146e-17; // 0x1.1a62633145c07p-54
    const long long k = llrint(a * kInvPiOver2);
    const double kd = (double)k;
    const int q = (int)(k & 3ll);
    double r = fma(-kd, kPiOver2Hi, a);
    r = fma(-kd, kPiOver2Lo, r);
    const double r2 = r * r;
    double c = -1.0 / 87178291200.0;
    c = fma(c, r2,  1.0 / 479001600.0);
    c = fma(c, r2, -1.0 / 3628800.0);
    c = fma(c, r2,  1.0 / 40320.0);
    c = fma(c, r2, -1.0 / 720.0);
    c = fma(c, r2,  1.0 / 24.0);
    c = fma(c, r2, -0.5);
    c = fma(c, r2,  1.0);
    double s = -1.0 / 1307674368000.0;
    s = fma(s, r2,  1.0 / 6227020800.0);
    s = fma(s, r2, -1.0 / 39916800.0);
    s = fma(s, r2,  1.0 / 362880.0);
    s = fma(s, r2, -1.0 / 5040.0);
    s = fma(s, r2,  1.0 / 120.0);
    s = fma(s, r2, -1.0 / 6.0);
    s = fma(s, r2,  1.0);
    s *= r;
    const double sv = (q == 0) ? s : (q == 1 ? c : (q == 2 ? -s : -c));
    const double cv = (q == 0) ? c : (q == 1 ? -s : (q == 2 ? -c : s));
    out_s = (float)sv;
    out_c = (float)cv;
}

// ---- RoPE cos/sin table for one position (host-precomputed FP64 inv_freq, 0 B spill) ----
__global__ void k_rope_table(int pos, const double* __restrict__ inv_freq, int D, int rotary_pairs, float* __restrict__ cs) {
    const int j = threadIdx.x;
    const int half = D >> 1;
    if (j >= half) return;
    if (j < rotary_pairs) {
        const double a = (double)pos * __ldg(&inv_freq[j]);
        float s, c;
        rope_sincos_f64(a, s, c);
        cs[j] = c;
        cs[half + j] = s;
    } else {
        cs[j] = 1.0f;
        cs[half + j] = 0.0f;
    }
}
cudaError_t rope_table(int pos, const double* inv_freq, int D, float* cs, cudaStream_t st, int rotary_pairs) {
    if (!inv_freq || !cs || D <= 0 || D > 256 || (D & 1)) return cudaErrorInvalidValue;
    const int half = D >> 1;
    if (rotary_pairs < 0) rotary_pairs = half;
    if (rotary_pairs > half) return cudaErrorInvalidValue;
    k_rope_table<<<1, half, 0, st>>>(pos, inv_freq, D, rotary_pairs, cs);
    return cudaGetLastError();
}

// ---- F1+F2: RMSNorm (optional when norm_w != nullptr) + fused QKV (+ optional attention gate) ----
template <typename ScaleT, bool DO_NORM, bool HAS_GATE = false>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_qkv_fused(const uint4* __restrict__ q_qs, const ScaleT* __restrict__ q_sc,
            const uint4* __restrict__ k_qs, const ScaleT* __restrict__ k_sc,
            const uint4* __restrict__ v_qs, const ScaleT* __restrict__ v_sc,
            const float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ out,
            int Mq, int Mk, int K, float eps,
            const float* __restrict__ gate_proj = nullptr,
            float* __restrict__ gate_out = nullptr,
            int n_gate = 0) {
    extern __shared__ float4 smem_f4[];
    if constexpr (DO_NORM) {
        __shared__ float red[GEMV_WARPS];
        stage_x_norm(smem_f4, x, nw, K, eps, red);
    } else {
        (void)nw; (void)eps;
        stage_x(smem_f4, x, K);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int total_rows = Mq + 2 * Mk;
    const int nb = K >> 5;
    const int num_tiles = (total_rows + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int row0 = (tile * GEMV_WARPS + warp) * 2;
        if (row0 >= total_rows) break;
        const int m = (row0 < Mq) ? 0 : ((row0 < Mq + Mk) ? 1 : 2);
        const int base = (m == 0) ? 0 : ((m == 1) ? Mq : (Mq + Mk));
        const uint4* __restrict__ m_qs = (m == 0) ? q_qs : ((m == 1) ? k_qs : v_qs);
        const ScaleT* __restrict__ m_sc = (m == 0) ? q_sc : ((m == 1) ? k_sc : v_sc);
        const size_t r_off = (size_t)(row0 - base) * nb;
        float acc0 = 0.f, acc1 = 0.f;
        // Mq and Mk are validated even, so row0 and row0+1 always belong to the same matrix m.
        dot_pair_q4<ScaleT>(m_qs + r_off, m_sc + r_off, nb, smem_f4, nb, lane, acc0, acc1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        if (lane == 0) {
            out[row0]     = acc0;
            out[row0 + 1] = acc1;
        }
    }

    if constexpr (HAS_GATE) {
        const int k4 = K >> 2;
        const int gw = warp * (int)gridDim.x + (int)blockIdx.x;
        const int g_stride = (int)gridDim.x * GEMV_WARPS;
#pragma unroll 1
        for (int h = gw; h < n_gate; h += g_stride) {
            const float4* __restrict__ grow = reinterpret_cast<const float4*>(gate_proj + (size_t)h * K);
            float gacc = 0.f;
#pragma unroll 1
            for (int i = lane; i < k4; i += 32) {
                const float4 gw4 = __ldg(&grow[i]);
                const int b = i >> 3;
                const int j = i & 7;
                const float4 xv4 = smem_f4[(b << 3) | (j ^ (b & 7))];
                gacc = fmaf(gw4.x, xv4.x, fmaf(gw4.y, xv4.y, fmaf(gw4.z, xv4.z, fmaf(gw4.w, xv4.w, gacc))));
            }
            gacc = warp_sum(gacc);
            if (lane == 0) {
                gate_out[h] = 1.0f / (1.0f + expf(-gacc));
            }
        }
    } else {
        (void)gate_proj; (void)gate_out; (void)n_gate;
    }
}
template <typename ScaleT>
static cudaError_t launch_qkv_fused_q4(const uint32_t* const qs[3], const ScaleT* const sc[3], const float* x,
                                       const float* norm_w, float* out, int Mq, int Mk, int K, float eps, cudaStream_t st,
                                       const float* gate_proj, float* gate_out, int n_gate) {
    const size_t smem = gemv_smem_bytes(K);
    if (Mq <= 0 || Mk <= 0 || (K & 127) || smem > 48 * 1024 || (Mq & 1) || (Mk & 1) ||
        (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    const bool has_gate = (gate_proj != nullptr || gate_out != nullptr || n_gate != 0);
    if (has_gate && (!gate_proj || !gate_out || n_gate <= 0 || (reinterpret_cast<uintptr_t>(gate_proj) & 15u)))
        return cudaErrorInvalidValue;
    const uint4* q_qs = reinterpret_cast<const uint4*>(qs[0]);
    const uint4* k_qs = reinterpret_cast<const uint4*>(qs[1]);
    const uint4* v_qs = reinterpret_cast<const uint4*>(qs[2]);
    const int rows = Mq + 2 * Mk, rpb = GEMV_WARPS * 2;
    const int num_tiles = (rows + rpb - 1) / rpb;
    const int max_grid = (K > 4096) ? kGemvPersistGridLargeK : kGemvPersistGridSmallK;
    const int grid = (num_tiles < max_grid) ? num_tiles : max_grid;
    if (norm_w) {
        if (has_gate)
            k_qkv_fused<ScaleT, true, true><<<grid, GEMV_THREADS, smem, st>>>(
                q_qs, sc[0], k_qs, sc[1], v_qs, sc[2], x, norm_w, out, Mq, Mk, K, eps, gate_proj, gate_out, n_gate);
        else
            k_qkv_fused<ScaleT, true, false><<<grid, GEMV_THREADS, smem, st>>>(
                q_qs, sc[0], k_qs, sc[1], v_qs, sc[2], x, norm_w, out, Mq, Mk, K, eps);
    } else {
        if (has_gate)
            k_qkv_fused<ScaleT, false, true><<<grid, GEMV_THREADS, smem, st>>>(
                q_qs, sc[0], k_qs, sc[1], v_qs, sc[2], x, nullptr, out, Mq, Mk, K, eps, gate_proj, gate_out, n_gate);
        else
            k_qkv_fused<ScaleT, false, false><<<grid, GEMV_THREADS, smem, st>>>(
                q_qs, sc[0], k_qs, sc[1], v_qs, sc[2], x, nullptr, out, Mq, Mk, K, eps);
    }
    return cudaGetLastError();
}
cudaError_t qkv_fused_q4(const uint32_t* const qs[3], const float* const sc[3], const float* x, const float* norm_w,
                         float* out, int Mq, int Mk, int K, float eps, cudaStream_t st,
                         const float* gate_proj, float* gate_out, int n_gate) {
    return launch_qkv_fused_q4<float>(qs, sc, x, norm_w, out, Mq, Mk, K, eps, st, gate_proj, gate_out, n_gate);
}
cudaError_t qkv_fused_q4(const uint32_t* const qs[3], const uint16_t* const sc[3], const float* x, const float* norm_w,
                         float* out, int Mq, int Mk, int K, float eps, cudaStream_t st,
                         const float* gate_proj, float* gate_out, int n_gate) {
    return launch_qkv_fused_q4<uint16_t>(qs, sc, x, norm_w, out, Mq, Mk, K, eps, st, gate_proj, gate_out, n_gate);
}

// ---- F3: per-head QK RMSNorm + RoPE + KV write (FP32 or symmetric INT8). One warp per head (D == 128). ----
__device__ __forceinline__ void write_kv_i8(const float vals[4], int8_t* dst_q, float* dst_s, int lane) {
    float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
    amax = warp_max(amax);
    const float sc = amax / 127.0f;
    const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    if (lane == 0) *dst_s = sc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int qv = __float2int_rn(vals[i] * inv);
        qv = max(-127, min(127, qv));
        dst_q[lane + 32 * i] = (int8_t)qv;
    }
}

template <bool INT8>
__global__ void __launch_bounds__(128)
k_qknorm_rope_kv(float* qkv, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ cs,
                 void* kc, float* kc_sc, void* vc, float* vc_sc,
                 int kv_slot, int kv_stride, int nH, int nKV, int rotary_pairs, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int u = blockIdx.x * 4 + warp;
    if (u >= nH + 2 * nKV) return;
    constexpr int D = 128;
    if (u >= nH + nKV) {                       // V head: copy or quantize into the cache
        const int h = u - nH - nKV;
        const float* v = qkv + (size_t)(nH + nKV + h) * D;
        const size_t slot = (size_t)h * kv_stride + kv_slot;
        if constexpr (INT8) {
            float vals[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) vals[i] = v[lane + 32 * i];
            write_kv_i8(vals, static_cast<int8_t*>(vc) + slot * D, vc_sc + slot, lane);
        } else {
            float* dst = static_cast<float*>(vc) + slot * D;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = v[lane + 32 * i];
        }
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
        if (j < rotary_pairs) {
            const float c = __ldg(&cs[j]), s = __ldg(&cs[64 + j]);
            o[i]     = v[i] * c - v[i + 2] * s;
            o[i + 2] = v[i + 2] * c + v[i] * s;
        } else {
            o[i]     = v[i];
            o[i + 2] = v[i + 2];
        }
    }
    if (isq) {
#pragma unroll
        for (int i = 0; i < 4; ++i) p[lane + 32 * i] = o[i];
    } else {
        const size_t slot = (size_t)(u - nH) * kv_stride + kv_slot;
        if constexpr (INT8) {
            write_kv_i8(o, static_cast<int8_t*>(kc) + slot * D, kc_sc + slot, lane);
        } else {
            float* dst = static_cast<float*>(kc) + slot * D;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = o[i];
        }
    }
}
cudaError_t qknorm_rope_kv(float* qkv, const float* q_norm, const float* k_norm, const float* cs, float* kc, float* vc,
                           int pos, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                           int rotary_pairs, int kv_ring_size) {
    if (rotary_pairs < 0) rotary_pairs = 64;
    if (pos < 0 || nH <= 0 || nKV <= 0 || (nH % nKV) != 0 || rotary_pairs > 64 || kv_ring_size < 0)
        return cudaErrorInvalidValue;
    if (kv_ring_size == 0 && (max_seq <= 0 || pos >= max_seq)) return cudaErrorInvalidValue;
    const int kv_stride = (kv_ring_size > 0) ? kv_ring_size : max_seq;
    const int kv_slot   = (kv_ring_size > 0) ? (pos % kv_ring_size) : pos;
    const int units = nH + 2 * nKV;
    k_qknorm_rope_kv<false><<<(units + 3) / 4, 128, 0, st>>>(qkv, q_norm, k_norm, cs, kc, nullptr, vc, nullptr,
                                                             kv_slot, kv_stride, nH, nKV, rotary_pairs, eps);
    return cudaGetLastError();
}
cudaError_t qknorm_rope_kv_i8(float* qkv, const float* q_norm, const float* k_norm, const float* cs,
                              int8_t* kc, float* kc_sc, int8_t* vc, float* vc_sc,
                              int pos, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                              int rotary_pairs, int kv_ring_size) {
    if (rotary_pairs < 0) rotary_pairs = 64;
    if (pos < 0 || nH <= 0 || nKV <= 0 || (nH % nKV) != 0 || rotary_pairs > 64 || kv_ring_size < 0)
        return cudaErrorInvalidValue;
    if (kv_ring_size == 0 && (max_seq <= 0 || pos >= max_seq)) return cudaErrorInvalidValue;
    const int kv_stride = (kv_ring_size > 0) ? kv_ring_size : max_seq;
    const int kv_slot   = (kv_ring_size > 0) ? (pos % kv_ring_size) : pos;
    const int units = nH + 2 * nKV;
    k_qknorm_rope_kv<true><<<(units + 3) / 4, 128, 0, st>>>(qkv, q_norm, k_norm, cs, kc, kc_sc, vc, vc_sc,
                                                            kv_slot, kv_stride, nH, nKV, rotary_pairs, eps);
    return cudaGetLastError();
}

// INT8 -> FP32 ohne I2F/PRMT: XOR 0x80 (Offset-Binaer), 1x SHR, 2 Exponenten. Exakt fuer -128..127.
__device__ __forceinline__ float4 attn_kv_f4(uint32_t w) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t h = u >> 16;
    return make_float4(__uint_as_float((u & 0x00FFu) | 0x4B000000u) - 8388736.0f,   // 2^23 + 128
                       __uint_as_float((u & 0xFF00u) | 0x47000000u) -   32896.0f,   // 2^15 + 128
                       __uint_as_float((h & 0x00FFu) | 0x4B000000u) - 8388736.0f,
                       __uint_as_float((h & 0xFF00u) | 0x47000000u) -   32896.0f);
}
__device__ __forceinline__ float4 attn_kv_f4(float4 v) { return v; }

// Vier Warp-Summen mit 6 + 4 statt 4*5 SHFL. Gleicher Butterfly-Baum (16,8,4,2,1) wie warp_sum.
__device__ __forceinline__ void attn_warp_sum4(float& d0, float& d1, float& d2, float& d3) {
    const int  lane = threadIdx.x & 31;
    const bool b4 = (lane & 16) != 0;
    const bool b3 = (lane & 8) != 0;
    const float a = (b4 ? d1 : d0) + __shfl_xor_sync(0xffffffffu, b4 ? d0 : d1, 16);
    const float e = (b4 ? d3 : d2) + __shfl_xor_sync(0xffffffffu, b4 ? d2 : d3, 16);
    float v = (b3 ? e : a) + __shfl_xor_sync(0xffffffffu, b3 ? a : e, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    d0 = __shfl_sync(0xffffffffu, v, 0);
    d1 = __shfl_sync(0xffffffffu, v, 16);
    d2 = __shfl_sync(0xffffffffu, v, 8);
    d3 = __shfl_sync(0xffffffffu, v, 24);
}

// Warp-uniform Online-Softmax step (d and m are warp-uniform after warp_sum).
// Halves MUFU.EX2 calls and skips 4 rescale FMAs whenever d <= m (IEEE-754 exact).
__device__ __forceinline__ void online_softmax_step(
    float d, float vs, float v0, float v1, float v2, float v3,
    float& m, float& l, float& a0, float& a1, float& a2, float& a3) {
    if (d > m) {
        const float al = (m == -INFINITY) ? 0.f : expf(m - d);
        l = l * al + 1.0f;
        m = d;
        a0 = fmaf(a0, al, vs * v0);
        a1 = fmaf(a1, al, vs * v1);
        a2 = fmaf(a2, al, vs * v2);
        a3 = fmaf(a3, al, vs * v3);
    } else {
        const float e = expf(d - m);
        l += e;
        const float bt = e * vs;
        a0 = fmaf(bt, v0, a0);
        a1 = fmaf(bt, v1, a1);
        a2 = fmaf(bt, v2, a2);
        a3 = fmaf(bt, v3, a3);
    }
}

// Base-2 variant (d and m are pre-scaled by log2(e)); compiles directly to MUFU.EX2 without FMUL.
__device__ __forceinline__ void online_softmax_step_exp2(
    float d, float vs, float v0, float v1, float v2, float v3,
    float& m, float& l, float& a0, float& a1, float& a2, float& a3) {
    if (d > m) {
        const float al = (m == -INFINITY) ? 0.f : exp2f(m - d);
        l = l * al + 1.0f;
        m = d;
        a0 = fmaf(a0, al, vs * v0);
        a1 = fmaf(a1, al, vs * v1);
        a2 = fmaf(a2, al, vs * v2);
        a3 = fmaf(a3, al, vs * v3);
    } else {
        const float e = exp2f(d - m);
        l += e;
        const float bt = e * vs;
        a0 = fmaf(bt, v0, a0);
        a1 = fmaf(bt, v1, a1);
        a2 = fmaf(bt, v2, a2);
        a3 = fmaf(bt, v3, a3);
    }
}

// ---- Generic GQA Split-K Flash-Decoding with Online Softmax (D == 128, FP32 or INT8 KV) ----
// Each block (128 threads = 4 warps) serves 1 KV-head and up to 2 paired Q-heads for one K-split.
// Fallback path for G != 4 (e.g., G=2 Qwen3). Supports sliding window and ring buffer (RING=true).
template <bool INT8, bool RING>
__global__ void __launch_bounds__(128)
k_attention_splitk(const float* __restrict__ q, const void* __restrict__ kc, const float* __restrict__ kc_sc,
                   const void* __restrict__ vc, const float* __restrict__ vc_sc,
                   const float* __restrict__ d_gate,
                   float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m,
                   float* __restrict__ part_l, int k_start, int len, int kv_stride,
                   int kv_ring_size, int ring_mask, int nH, int nKV, int num_splits) {
    constexpr int D = 128;
    if constexpr (!INT8) { (void)kc_sc; (void)vc_sc; }
    if constexpr (!RING) { (void)kv_ring_size; (void)ring_mask; }
    const int G = nH / nKV;
    const int pairs_per_kv = (G + 1) >> 1;
    const int kvh = blockIdx.x / pairs_per_kv;
    const int g0 = (blockIdx.x % pairs_per_kv) * 2;
    const int h0 = kvh * G + g0;
    const bool has_h1 = (g0 + 1) < G;
    const int h1 = has_h1 ? (h0 + 1) : h0;
    const int split = blockIdx.y;

    const int k_len = len - k_start;
    const int chunk = (k_len + num_splits - 1) / num_splits;
    const int t_start = k_start + split * chunk;
    const int t_end = min(len, t_start + chunk);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (t_start >= t_end) {
        if (num_splits > 1 && threadIdx.x == 0) {
            part_m[(size_t)h0 * num_splits + split] = -INFINITY;
            part_l[(size_t)h0 * num_splits + split] = 0.f;
            if (has_h1) {
                part_m[(size_t)h1 * num_splits + split] = -INFINITY;
                part_l[(size_t)h1 * num_splits + split] = 0.f;
            }
        }
        return;
    }

    const float inv_sqrt_d = rsqrtf((float)D);
    const float4 q0 = reinterpret_cast<const float4*>(q + (size_t)h0 * D)[lane];
    const float4 q1 = has_h1 ? reinterpret_cast<const float4*>(q + (size_t)h1 * D)[lane]
                             : make_float4(0.f, 0.f, 0.f, 0.f);

    const size_t kv_base = (size_t)kvh * kv_stride;
    const int8_t*  kb_i8  = INT8 ? (static_cast<const int8_t*>(kc) + kv_base * D) : nullptr;
    const int8_t*  vb_i8  = INT8 ? (static_cast<const int8_t*>(vc) + kv_base * D) : nullptr;
    const float*   ks_ptr = INT8 ? (kc_sc + kv_base) : nullptr;
    const float*   vs_ptr = INT8 ? (vc_sc + kv_base) : nullptr;
    const float*   kb_f32 = INT8 ? nullptr : (static_cast<const float*>(kc) + kv_base * D);
    const float*   vb_f32 = INT8 ? nullptr : (static_cast<const float*>(vc) + kv_base * D);

    float m0 = -INFINITY, l0 = 0.f;
    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f;
    float m1 = -INFINITY, l1 = 0.f;
    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f;

    for (int t = t_start + warp; t < t_end; t += 4) {
        const int slot = RING ? ((ring_mask >= 0) ? (t & ring_mask) : (t % kv_ring_size)) : t;
        float k0, k1, k2, k3, ks;
        uint32_t vw = 0u;
        float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
        float vs = 1.0f;
        if constexpr (INT8) {
            const uint32_t kw = __ldg(&reinterpret_cast<const uint32_t*>(kb_i8 + (size_t)slot * D)[lane]);
            ks = __ldg(&ks_ptr[slot]) * inv_sqrt_d;
            vw = __ldg(&reinterpret_cast<const uint32_t*>(vb_i8 + (size_t)slot * D)[lane]);
            vs = __ldg(&vs_ptr[slot]);
            k0 = (float)((int)(kw << 24) >> 24);
            k1 = (float)((int)(kw << 16) >> 24);
            k2 = (float)((int)(kw <<  8) >> 24);
            k3 = (float)((int)(kw      ) >> 24);
        } else {
            const float4 kv = __ldg(&reinterpret_cast<const float4*>(kb_f32 + (size_t)slot * D)[lane]);
            vv = __ldg(&reinterpret_cast<const float4*>(vb_f32 + (size_t)slot * D)[lane]);
            ks = inv_sqrt_d;
            k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
        }

        float d0 = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)));
        d0 = warp_sum(d0) * ks;
        float d1 = 0.f;
        if (has_h1) {
            d1 = fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)));
            d1 = warp_sum(d1) * ks;
        }

        float v0, v1, v2, v3;
        if constexpr (INT8) {
            v0 = (float)((int)(vw << 24) >> 24);
            v1 = (float)((int)(vw << 16) >> 24);
            v2 = (float)((int)(vw <<  8) >> 24);
            v3 = (float)((int)(vw      ) >> 24);
        } else {
            v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
        }

        online_softmax_step(d0, vs, v0, v1, v2, v3, m0, l0, a0_0, a0_1, a0_2, a0_3);
        if (has_h1) {
            online_softmax_step(d1, vs, v0, v1, v2, v3, m1, l1, a1_0, a1_1, a1_2, a1_3);
        }
    }

    __shared__ float sm_m[2][4];
    __shared__ float sm_l[2][4];
    alignas(16) __shared__ float sm_o[2][4][D];

    if (lane == 0) { sm_m[0][warp] = m0; sm_l[0][warp] = l0; }
    *reinterpret_cast<float4*>(&sm_o[0][warp][lane * 4]) = make_float4(a0_0, a0_1, a0_2, a0_3);
    if (has_h1) {
        if (lane == 0) { sm_m[1][warp] = m1; sm_l[1][warp] = l1; }
        *reinterpret_cast<float4*>(&sm_o[1][warp][lane * 4]) = make_float4(a1_0, a1_1, a1_2, a1_3);
    }
    __syncthreads();

    const int d = threadIdx.x;
    for (int g = 0; g < (has_h1 ? 2 : 1); ++g) {
        const int h = (g == 0) ? h0 : h1;
        float mb = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) if (sm_l[g][w] > 0.f) mb = fmaxf(mb, sm_m[g][w]);
        float lb = 0.f, ob = 0.f;
        if (mb > -INFINITY) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[g][w] > 0.f) {
                    const float sc = expf(sm_m[g][w] - mb);
                    lb += sm_l[g][w] * sc;
                    ob = fmaf(sm_o[g][w][d], sc, ob);
                }
            }
        }
        if (num_splits == 1) {
            float val = (lb > 0.f) ? (ob / lb) : 0.f;
            if (d_gate) val *= __ldg(&d_gate[h]);
            out[(size_t)h * D + d] = val;
        } else {
            part_o[((size_t)h * num_splits + split) * D + d] = ob;
            if (d == 0) {
                part_m[(size_t)h * num_splits + split] = mb;
                part_l[(size_t)h * num_splits + split] = lb;
            }
        }
    }
}

// ---- True GQA-4:1 Split-K Flash-Decoding (D == 128, FP32 or INT8 KV, reused 2 KiB smem) ----
// Each block (128 threads = 4 warps) serves 1 KV-head and ALL 4 Q-heads for one K-split.
// Halves KV-cache DRAM traffic vs 2:1 pairing on LFM3 (nH=16, nKV=4).
template <bool INT8, bool RING>
__global__ void __launch_bounds__(128, 8)
k_attention_splitk_gqa4(const float* __restrict__ q, const void* __restrict__ kc, const float* __restrict__ kc_sc,
                        const void* __restrict__ vc, const float* __restrict__ vc_sc,
                        const float* __restrict__ d_gate,
                        float* __restrict__ out, float* __restrict__ part_o, float* __restrict__ part_m,
                        float* __restrict__ part_l, int k_start, int len, int kv_stride,
                        int kv_ring_size, int ring_mask, int nH, int nKV, int num_splits) {
    constexpr int D = 128;
    (void)nH; (void)nKV;
    if constexpr (!INT8) { (void)kc_sc; (void)vc_sc; }
    if constexpr (!RING) { (void)kv_ring_size; (void)ring_mask; }
    const int kvh = blockIdx.x;
    const int h_base = kvh * 4;
    const int split = blockIdx.y;

    const int k_len = len - k_start;
    const int chunk = (k_len + num_splits - 1) / num_splits;
    const int t_start = k_start + split * chunk;
    const int t_end = min(len, t_start + chunk);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (t_start >= t_end) {
        if (num_splits > 1 && threadIdx.x < 4) {
            const int h = h_base + (int)threadIdx.x;
            part_m[(size_t)h * num_splits + split] = -INFINITY;
            part_l[(size_t)h * num_splits + split] = 0.f;
        }
        return;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const float inv_sqrt_d_log2 = rsqrtf((float)D) * kLog2E;
    const float4 q0 = reinterpret_cast<const float4*>(q + (size_t)(h_base + 0) * D)[lane];
    const float4 q1 = reinterpret_cast<const float4*>(q + (size_t)(h_base + 1) * D)[lane];
    const float4 q2 = reinterpret_cast<const float4*>(q + (size_t)(h_base + 2) * D)[lane];
    const float4 q3 = reinterpret_cast<const float4*>(q + (size_t)(h_base + 3) * D)[lane];

    const size_t kv_base = (size_t)kvh * kv_stride;
    const int8_t* kb_i8  = INT8 ? (static_cast<const int8_t*>(kc) + kv_base * D) : nullptr;
    const int8_t* vb_i8  = INT8 ? (static_cast<const int8_t*>(vc) + kv_base * D) : nullptr;
    const float*  ks_ptr = INT8 ? (kc_sc + kv_base) : nullptr;
    const float*  vs_ptr = INT8 ? (vc_sc + kv_base) : nullptr;
    const float*  kb_f32 = INT8 ? nullptr : (static_cast<const float*>(kc) + kv_base * D);
    const float*  vb_f32 = INT8 ? nullptr : (static_cast<const float*>(vc) + kv_base * D);

    float m0 = -INFINITY, l0 = 0.f, a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f;
    float m1 = -INFINITY, l1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f;
    float m2 = -INFINITY, l2 = 0.f, a2_0 = 0.f, a2_1 = 0.f, a2_2 = 0.f, a2_3 = 0.f;
    float m3 = -INFINITY, l3 = 0.f, a3_0 = 0.f, a3_1 = 0.f, a3_2 = 0.f, a3_3 = 0.f;

    int t = t_start + warp;
    if (t < t_end) {
        if constexpr (INT8) {
            int slot = RING ? ((ring_mask >= 0) ? (t & ring_mask) : (t % kv_ring_size)) : t;
            uint32_t kw = __ldg(&reinterpret_cast<const uint32_t*>(kb_i8 + (size_t)slot * D)[lane]);
            float ks = __ldg(&ks_ptr[slot]) * inv_sqrt_d_log2;

            for (; t < t_end; t += 4) {
                const float4 kf = attn_kv_f4(kw);
                const uint32_t vw = __ldg(&reinterpret_cast<const uint32_t*>(vb_i8 + (size_t)slot * D)[lane]);
                const float vs = __ldg(&vs_ptr[slot]);

                const int tn = t + 4;
                int slot_n = tn;
                uint32_t kw_n = 0u;
                float ks_n = 0.f;
                if (tn < t_end) {
                    if constexpr (RING) slot_n = (ring_mask >= 0) ? (tn & ring_mask) : (tn % kv_ring_size);
                    kw_n = __ldg(&reinterpret_cast<const uint32_t*>(kb_i8 + (size_t)slot_n * D)[lane]);
                    ks_n = __ldg(&ks_ptr[slot_n]) * inv_sqrt_d_log2;
                }

                float d0 = fmaf(q0.x, kf.x, fmaf(q0.y, kf.y, fmaf(q0.z, kf.z, q0.w * kf.w)));
                float d1 = fmaf(q1.x, kf.x, fmaf(q1.y, kf.y, fmaf(q1.z, kf.z, q1.w * kf.w)));
                float d2 = fmaf(q2.x, kf.x, fmaf(q2.y, kf.y, fmaf(q2.z, kf.z, q2.w * kf.w)));
                float d3 = fmaf(q3.x, kf.x, fmaf(q3.y, kf.y, fmaf(q3.z, kf.z, q3.w * kf.w)));
                attn_warp_sum4(d0, d1, d2, d3);

                const float4 vf = attn_kv_f4(vw);
                online_softmax_step_exp2(d0 * ks, vs, vf.x, vf.y, vf.z, vf.w, m0, l0, a0_0, a0_1, a0_2, a0_3);
                online_softmax_step_exp2(d1 * ks, vs, vf.x, vf.y, vf.z, vf.w, m1, l1, a1_0, a1_1, a1_2, a1_3);
                online_softmax_step_exp2(d2 * ks, vs, vf.x, vf.y, vf.z, vf.w, m2, l2, a2_0, a2_1, a2_2, a2_3);
                online_softmax_step_exp2(d3 * ks, vs, vf.x, vf.y, vf.z, vf.w, m3, l3, a3_0, a3_1, a3_2, a3_3);

                slot = slot_n;
                kw = kw_n;
                ks = ks_n;
            }
        } else {
            for (; t < t_end; t += 4) {
                const int slot = RING ? ((ring_mask >= 0) ? (t & ring_mask) : (t % kv_ring_size)) : t;
                const float4 kf = __ldg(&reinterpret_cast<const float4*>(kb_f32 + (size_t)slot * D)[lane]);
                const float4 vf = __ldg(&reinterpret_cast<const float4*>(vb_f32 + (size_t)slot * D)[lane]);

                float d0 = fmaf(q0.x, kf.x, fmaf(q0.y, kf.y, fmaf(q0.z, kf.z, q0.w * kf.w)));
                float d1 = fmaf(q1.x, kf.x, fmaf(q1.y, kf.y, fmaf(q1.z, kf.z, q1.w * kf.w)));
                float d2 = fmaf(q2.x, kf.x, fmaf(q2.y, kf.y, fmaf(q2.z, kf.z, q2.w * kf.w)));
                float d3 = fmaf(q3.x, kf.x, fmaf(q3.y, kf.y, fmaf(q3.z, kf.z, q3.w * kf.w)));
                attn_warp_sum4(d0, d1, d2, d3);

                online_softmax_step_exp2(d0 * inv_sqrt_d_log2, 1.0f, vf.x, vf.y, vf.z, vf.w, m0, l0, a0_0, a0_1, a0_2, a0_3);
                online_softmax_step_exp2(d1 * inv_sqrt_d_log2, 1.0f, vf.x, vf.y, vf.z, vf.w, m1, l1, a1_0, a1_1, a1_2, a1_3);
                online_softmax_step_exp2(d2 * inv_sqrt_d_log2, 1.0f, vf.x, vf.y, vf.z, vf.w, m2, l2, a2_0, a2_1, a2_2, a2_3);
                online_softmax_step_exp2(d3 * inv_sqrt_d_log2, 1.0f, vf.x, vf.y, vf.z, vf.w, m3, l3, a3_0, a3_1, a3_2, a3_3);
            }
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    alignas(16) __shared__ float sm_o[4][D];

    const int d = threadIdx.x;
    auto reduce_head = [&](int g, float mg, float lg, float x0, float x1, float x2, float x3) {
        if (g > 0) __syncthreads();
        if (lane == 0) { sm_m[warp] = mg; sm_l[warp] = lg; }
        *reinterpret_cast<float4*>(&sm_o[warp][lane * 4]) = make_float4(x0, x1, x2, x3);
        __syncthreads();
        const int h = h_base + g;
        float mb = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.f) mb = fmaxf(mb, sm_m[w]);
        float lb = 0.f, ob = 0.f;
        if (mb > -INFINITY) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.f) {
                    const float sc = exp2f(sm_m[w] - mb);
                    lb += sm_l[w] * sc;
                    ob = fmaf(sm_o[w][d], sc, ob);
                }
            }
        }
        if (num_splits == 1) {
            float val = (lb > 0.f) ? (ob / lb) : 0.f;
            if (d_gate) val *= __ldg(&d_gate[h]);
            out[(size_t)h * D + d] = val;
        } else {
            part_o[((size_t)h * num_splits + split) * D + d] = ob;
            if (d == 0) {
                part_m[(size_t)h * num_splits + split] = (mb > -INFINITY) ? (mb * kLn2) : -INFINITY;
                part_l[(size_t)h * num_splits + split] = lb;
            }
        }
    };
    reduce_head(0, m0, l0, a0_0, a0_1, a0_2, a0_3);
    reduce_head(1, m1, l1, a1_0, a1_1, a1_2, a1_3);
    reduce_head(2, m2, l2, a2_0, a2_1, a2_2, a2_3);
    reduce_head(3, m3, l3, a3_0, a3_1, a3_2, a3_3);
}

__global__ void __launch_bounds__(128)
k_attention_combine(const float* __restrict__ part_o, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, const float* __restrict__ d_gate,
                    float* __restrict__ out, int num_splits) {
    constexpr int D = 128;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = (size_t)h * num_splits;
    float mt = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        if (part_l[base + s] > 0.f) mt = fmaxf(mt, part_m[base + s]);
    }
    float lt = 0.f, ot = 0.f;
    if (mt > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = part_l[base + s];
            if (ls > 0.f) {
                const float sc = expf(part_m[base + s] - mt);
                lt += ls * sc;
                ot = fmaf(part_o[(base + s) * D + d], sc, ot);
            }
        }
    }
    float val = (lt > 0.f) ? (ot / lt) : 0.f;
    if (d_gate) val *= __ldg(&d_gate[h]);
    out[(size_t)h * D + d] = val;
}

static inline int attn_choose_splits(int len) {
    int sp = 1;
    if (len > 768) sp = 6;
    else if (len >= 96) sp = 3;
    const int max_useful = max(1, (len + 63) / 64);
    if (sp > max_useful) sp = max_useful;
    if (sp > kAttnMaxSplits) sp = kAttnMaxSplits;
    return sp;
}

template <bool INT8>
static cudaError_t launch_attention(const float* q, const void* kc, const float* kc_sc,
                                    const void* vc, const float* vc_sc, float* out,
                                    float* part_o, float* part_m, float* part_l,
                                    int len, int max_seq, int nH, int nKV, cudaStream_t st,
                                    int sliding_window, int kv_ring_size,
                                    const float* d_gate) {
    if (len < 1 || nKV < 1 || nH < nKV || (nH % nKV) != 0 || sliding_window < 0 || kv_ring_size < 0)
        return cudaErrorInvalidValue;
    if (kv_ring_size == 0) {
        if (max_seq < 1 || len > max_seq) return cudaErrorInvalidValue;
    } else {
        if (sliding_window > 0) {
            if (sliding_window > kv_ring_size) return cudaErrorInvalidValue;
        } else {
            if (len > kv_ring_size) return cudaErrorInvalidValue;
        }
    }
    const int kv_stride = (kv_ring_size > 0) ? kv_ring_size : max_seq;
    const int k_start = (sliding_window > 0 && len > sliding_window) ? (len - sliding_window) : 0;
    const int k_len = len - k_start;
    const int G = nH / nKV;
    const int num_splits = attn_choose_splits(k_len);
    const int ring_mask = (kv_ring_size > 0 && (kv_ring_size & (kv_ring_size - 1)) == 0) ? (kv_ring_size - 1) : -1;
    if (G == 4) {
        const dim3 grid(nKV, num_splits);
        if (kv_ring_size > 0) {
            k_attention_splitk_gqa4<INT8, true><<<grid, 128, 0, st>>>(
                q, kc, kc_sc, vc, vc_sc, d_gate, out, part_o, part_m, part_l,
                k_start, len, kv_stride, kv_ring_size, ring_mask, nH, nKV, num_splits);
        } else {
            k_attention_splitk_gqa4<INT8, false><<<grid, 128, 0, st>>>(
                q, kc, kc_sc, vc, vc_sc, d_gate, out, part_o, part_m, part_l,
                k_start, len, kv_stride, 0, -1, nH, nKV, num_splits);
        }
    } else {
        const int pairs_per_kv = (G + 1) >> 1;
        const dim3 grid(nKV * pairs_per_kv, num_splits);
        if (kv_ring_size > 0) {
            k_attention_splitk<INT8, true><<<grid, 128, 0, st>>>(
                q, kc, kc_sc, vc, vc_sc, d_gate, out, part_o, part_m, part_l,
                k_start, len, kv_stride, kv_ring_size, ring_mask, nH, nKV, num_splits);
        } else {
            k_attention_splitk<INT8, false><<<grid, 128, 0, st>>>(
                q, kc, kc_sc, vc, vc_sc, d_gate, out, part_o, part_m, part_l,
                k_start, len, kv_stride, 0, -1, nH, nKV, num_splits);
        }
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess || num_splits == 1) return e;
    k_attention_combine<<<nH, 128, 0, st>>>(part_o, part_m, part_l, d_gate, out, num_splits);
    return cudaGetLastError();
}

cudaError_t attention_decode(const float* q, const float* kc, const float* vc, float* out,
                             float* part_o, float* part_m, float* part_l,
                             int len, int max_seq, int nH, int nKV, cudaStream_t st,
                             int sliding_window, int kv_ring_size, const float* d_gate) {
    return launch_attention<false>(q, kc, nullptr, vc, nullptr, out, part_o, part_m, part_l,
                                   len, max_seq, nH, nKV, st, sliding_window, kv_ring_size, d_gate);
}
cudaError_t attention_decode_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                const int8_t* vc, const float* vc_sc, float* out,
                                float* part_o, float* part_m, float* part_l,
                                int len, int max_seq, int nH, int nKV, cudaStream_t st,
                                int sliding_window, int kv_ring_size, const float* d_gate) {
    return launch_attention<true>(q, kc, kc_sc, vc, vc_sc, out, part_o, part_m, part_l,
                                  len, max_seq, nH, nKV, st, sliding_window, kv_ring_size, d_gate);
}

// ---- F5: Persistent grid-stride GEMV (Q4_S / Q4_S_F16) with residual-add epilog ----
template <typename ScaleT, int MIN_BLK>
__global__ void __launch_bounds__(GEMV_THREADS, MIN_BLK)
k_gemv_q4_resid(const uint4* __restrict__ qs, const ScaleT* __restrict__ scales, const float* __restrict__ x,
                const float* resid, float* out, int M, int K) {
    extern __shared__ float4 smem_f4[];
    stage_x(smem_f4, x, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int num_tiles = (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int row0 = (tile * GEMV_WARPS + warp) * 2;
        if (row0 >= M) break;
        const int dr = (row0 + 1 < M) ? nb : 0;
        float acc0 = 0.f, acc1 = 0.f;
        dot_pair_q4<ScaleT>(qs + (size_t)row0 * nb, scales + (size_t)row0 * nb,
                            dr, smem_f4, nb, lane, acc0, acc1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        if (lane == 0) {
            out[row0] = resid[row0] + acc0;
            if (row0 + 1 < M) out[row0 + 1] = resid[row0 + 1] + acc1;
        }
    }
}
template <typename ScaleT>
static cudaError_t launch_gemv_q4_resid(const uint32_t* qs, const ScaleT* scales, const float* x, const float* resid,
                                        float* out, int M, int K, cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if (M <= 0 || (K & 127) || smem > 48 * 1024 || (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    const int num_tiles = (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);
    const uint4* qs4 = reinterpret_cast<const uint4*>(qs);
    if (K > 4096) {
        const int grid = (num_tiles < kGemvPersistGridLargeK) ? num_tiles : kGemvPersistGridLargeK;
        k_gemv_q4_resid<ScaleT, 2><<<grid, GEMV_THREADS, smem, st>>>(qs4, scales, x, resid, out, M, K);
    } else {
        const int grid = (num_tiles < kGemvPersistGridSmallK) ? num_tiles : kGemvPersistGridSmallK;
        k_gemv_q4_resid<ScaleT, 4><<<grid, GEMV_THREADS, smem, st>>>(qs4, scales, x, resid, out, M, K);
    }
    return cudaGetLastError();
}
cudaError_t gemv_q4_resid(const uint32_t* qs, const float* scales, const float* x, const float* resid, float* out,
                          int M, int K, cudaStream_t st) {
    return launch_gemv_q4_resid<float>(qs, scales, x, resid, out, M, K, st);
}
cudaError_t gemv_q4_resid(const uint32_t* qs, const uint16_t* scales, const float* x, const float* resid, float* out,
                          int M, int K, cudaStream_t st) {
    return launch_gemv_q4_resid<uint16_t>(qs, scales, x, resid, out, M, K, st);
}

// ---- F4: Optional RMSNorm + sequential 2-stream gate/up + SwiGLU (16 rows/tile, persistent grid-stride). ----
// Each warp computes 2 adjacent gate rows (g0, g1 -> only 2 DRAM streams gq, gs),
// then 2 matching up rows (u0, u1 -> only 2 DRAM streams uq, us), then silu(g) * u.
template <typename ScaleT, bool DO_NORM>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_gateup_swiglu(const uint4* __restrict__ gq, const ScaleT* __restrict__ gs, const uint4* __restrict__ uq,
                const ScaleT* __restrict__ us, const float* __restrict__ x, const float* __restrict__ nw,
                float* __restrict__ out, int M, int K, float eps) {
    extern __shared__ float4 smem_f4[];
    if constexpr (DO_NORM) {
        __shared__ float red[GEMV_WARPS];
        stage_x_norm(smem_f4, x, nw, K, eps, red);
    } else {
        (void)nw; (void)eps;
        stage_x(smem_f4, x, K);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int num_tiles = (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int row0 = (tile * GEMV_WARPS + warp) * 2;
        if (row0 >= M) break;
        const int dr = (row0 + 1 < M) ? nb : 0;
        const size_t r_off = (size_t)row0 * nb;
        float g0 = 0.f, g1 = 0.f;
        dot_pair_q4<ScaleT>(gq + r_off, gs + r_off, dr, smem_f4, nb, lane, g0, g1);
        float u0 = 0.f, u1 = 0.f;
        dot_pair_q4<ScaleT>(uq + r_off, us + r_off, dr, smem_f4, nb, lane, u0, u1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            g0 += __shfl_down_sync(0xffffffffu, g0, o);
            g1 += __shfl_down_sync(0xffffffffu, g1, o);
            u0 += __shfl_down_sync(0xffffffffu, u0, o);
            u1 += __shfl_down_sync(0xffffffffu, u1, o);
        }
        if (lane == 0) {
            out[row0] = (g0 / (1.0f + expf(-g0))) * u0;
            if (row0 + 1 < M) out[row0 + 1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }
}
template <typename ScaleT>
static cudaError_t launch_gateup_swiglu_q4(const uint32_t* gq, const ScaleT* gs, const uint32_t* uq, const ScaleT* us,
                                           const float* x, const float* norm_w, float* out, int M, int K, float eps, cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if (M <= 0 || (K & 127) || smem > 48 * 1024 || (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    const int num_tiles = (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);
    const int max_grid = (K > 4096) ? kGemvPersistGridLargeK : kGemvPersistGridSmallK;
    const int grid = (num_tiles < max_grid) ? num_tiles : max_grid;
    const uint4* gq4 = reinterpret_cast<const uint4*>(gq);
    const uint4* uq4 = reinterpret_cast<const uint4*>(uq);
    if (norm_w)
        k_gateup_swiglu<ScaleT, true><<<grid, GEMV_THREADS, smem, st>>>(gq4, gs, uq4, us, x, norm_w, out, M, K, eps);
    else
        k_gateup_swiglu<ScaleT, false><<<grid, GEMV_THREADS, smem, st>>>(gq4, gs, uq4, us, x, nullptr, out, M, K, eps);
    return cudaGetLastError();
}
cudaError_t gateup_swiglu_q4(const uint32_t* gq, const float* gs, const uint32_t* uq, const float* us,
                             const float* x, const float* norm_w, float* out, int M, int K, float eps, cudaStream_t st) {
    return launch_gateup_swiglu_q4<float>(gq, gs, uq, us, x, norm_w, out, M, K, eps, st);
}
cudaError_t gateup_swiglu_q4(const uint32_t* gq, const uint16_t* gs, const uint32_t* uq, const uint16_t* us,
                             const float* x, const float* norm_w, float* out, int M, int K, float eps, cudaStream_t st) {
    return launch_gateup_swiglu_q4<uint16_t>(gq, gs, uq, us, x, norm_w, out, M, K, eps, st);
}

// ---- F6: final RMSNorm + LM head + logit write + per-block argmax ----
template <bool Q8, typename ScaleT>
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_lmhead(const uint4* __restrict__ qs, const ScaleT* __restrict__ scales, const float* __restrict__ xn, float* __restrict__ logits, float* __restrict__ blk_val,
         int* __restrict__ blk_idx, int M, int K) {
    constexpr int R = 2;
    extern __shared__ float4 smem_f4[];
    __shared__ float cv[GEMV_WARPS * R];
    __shared__ int   ci[GEMV_WARPS * R];
    stage_x(smem_f4, xn, K);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * GEMV_WARPS + warp) * R;
    const int nb = K >> 5;
    float acc[R] = {0.f, 0.f};
    if constexpr (Q8) {
        const uint4* qr[R]; const ScaleT* sr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, M - 1);
            qr[r] = qs + (size_t)row * nb * 2;
            sr[r] = scales + (size_t)row * nb;
        }
        dot_rows_q8<R, ScaleT>(qr, sr, smem_f4, nb, lane, acc);
    } else if (row0 < M) {
        const int dr = (row0 + 1 < M) ? nb : 0;
        dot_pair_q4<ScaleT>(qs + (size_t)row0 * nb, scales + (size_t)row0 * nb,
                            dr, smem_f4, nb, lane, acc[0], acc[1]);
    }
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
int lmhead_scratch_elems(int M) {
    const int nblk = lmhead_num_blocks(M);
    const int need = kLmHeadPlanarCands + kLmHeadStage2Blocks + 1;
    return (nblk > need) ? nblk : need;
}

// Stage x * x_scale into XOR-swizzled smem AND precompute per-32-block bias_scale * sum_x[b] once per CTA.
// Stage 1 uses (x_scale=16.0f, bias_scale=7.5f) -> s_b * (16*dot_q4(hi_b, x_b) + 7.5*sum_x_b).
// Stage 2 uses (x_scale=1.0f,  bias_scale=0.5f) -> s_b * (   dot_q4(lo_b, x_b) + 0.5*sum_x_b).
__device__ __forceinline__ void stage_x_bias(float4* xs4, float* smem_sumx,
                                             const float* __restrict__ x, int K,
                                             float x_scale, float bias_scale) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < (K >> 2); i += GEMV_THREADS) {
        const float4 v = __ldg(&x4[i]);
        const int b = i >> 3;
        const int j = i & 7;
        xs4[(b << 3) | (j ^ (b & 7))] = make_float4(v.x * x_scale, v.y * x_scale, v.z * x_scale, v.w * x_scale);
        float s = (v.x + v.y) + (v.z + v.w);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        if (j == 0) smem_sumx[b] = s * bias_scale;
    }
}

template <int R, typename ScaleT>
__device__ __forceinline__ void dot_rows_q4_bias(const uint4* const (&qr)[R], const ScaleT* const (&sr)[R],
                                                 const float4* xs4, const float* smem_sumx,
                                                 int nb, int lane, float (&acc)[R]) {
    const int sw = lane & 7;
#pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        uint4 q[R]; ScaleT s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            q[r] = __ldg(&qr[r][b]);
            s[r] = __ldg(&sr[r][b]);
        }
        const float bx = smem_sumx[b];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = block_dot_q4(q[r], xs4 + (b << 3), sw) + bx;
            acc[r] = fmaf(scale_to_f32(s[r]), d, acc[r]);
        }
    }
}

__device__ __forceinline__ void warp_top16_insert(float v, int row,
                                                  float (&wv)[kLmHeadPlanarTopM],
                                                  int (&wi)[kLmHeadPlanarTopM], int lane) {
    const float cur_v = (lane < kLmHeadPlanarTopM) ? wv[lane] : -INFINITY;
    const int   cur_i = (lane < kLmHeadPlanarTopM) ? wi[lane] : 0x7fffffff;
    const bool  better = (lane < kLmHeadPlanarTopM) && ((v > cur_v) || (v == cur_v && row < cur_i));
    const unsigned mask = __ballot_sync(0xffffffffu, better);
    if (mask != 0u) {
        const int pos = __ffs((int)mask) - 1;
        const float prev_v = __shfl_up_sync(0xffffffffu, cur_v, 1);
        const int   prev_i = __shfl_up_sync(0xffffffffu, cur_i, 1);
        if (lane == pos) {
            wv[lane] = v;
            wi[lane] = row;
        } else if (lane > pos && lane < kLmHeadPlanarTopM) {
            wv[lane] = prev_v;
            wi[lane] = prev_i;
        }
    }
    __syncwarp();
}

// Stage 1 (Coarse Scan): scans hi_nibbles + fp16_scales across all M rows using wave-friendly strided
// 16-row tiles across 132 blocks (11 x 12 = 0% tail wave on 3 SMMs x 4 blk/SMM), writes coarse logits
// to logits[0..M), and selects exact Top-16 per block (2112 candidates).
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_lmhead_planar_s1(const uint4* __restrict__ hi_qs, const uint16_t* __restrict__ scales,
                   const float* __restrict__ xn, float* __restrict__ logits,
                   float* __restrict__ cand_val, int* __restrict__ cand_idx,
                   int M, int K) {
    extern __shared__ float4 smem_f4[];
    __shared__ float smem_sumx[128];
    __shared__ float w_val[GEMV_WARPS][kLmHeadPlanarTopM];
    __shared__ int   w_idx[GEMV_WARPS][kLmHeadPlanarTopM];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane < kLmHeadPlanarTopM) {
        w_val[warp][lane] = -INFINITY;
        w_idx[warp][lane] = 0x7fffffff;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cand_idx[kLmHeadPlanarCands + kLmHeadStage2Blocks] = 0;
    }
    stage_x_bias(smem_f4, smem_sumx, xn, K, 16.0f, 7.5f);
    __syncthreads();

    const int nb = K >> 5;
    const int num_tiles = (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);
    const int sw = lane & 7;

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += kLmHeadPlanarBlocks) {
        const int row0 = (tile * GEMV_WARPS + warp) * 2;
        if (row0 < M) {
            const int dr = (row0 + 1 < M) ? nb : 0;
            const uint4* __restrict__ qr0 = hi_qs + (size_t)row0 * nb;
            const uint16_t* __restrict__ sr0 = scales + (size_t)row0 * nb;
            float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 1
            for (int b = lane; b < nb; b += 32) {
                const uint4 q0 = __ldg(&qr0[b]);
                const uint16_t s0 = __ldg(&sr0[b]);
                const uint4 q1 = __ldg(&qr0[b + dr]);
                const uint16_t s1 = __ldg(&sr0[b + dr]);
                float d0 = smem_sumx[b], d1 = d0;
                block_dot2_q4(q0, q1, smem_f4 + (b << 3), sw, d0, d1);
                acc0 = fmaf(scale_to_f32(s0), d0, acc0);
                acc1 = fmaf(scale_to_f32(s1), d1, acc1);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
#pragma unroll 1
            for (int r = 0; r < 2; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    const float a = (r == 0) ? acc0 : acc1;
                    if (lane == 0) logits[row] = a;
                    const float v = __shfl_sync(0xffffffffu, a, 0);
                    const float kv = w_val[warp][kLmHeadPlanarTopM - 1];
                    if (v > kv || (v == kv && row < w_idx[warp][kLmHeadPlanarTopM - 1])) {
                        warp_top16_insert(v, row, w_val[warp], w_idx[warp], lane);
                    }
                }
            }
        }
    }
    __syncthreads();

    // 8-way merge of the 8 sorted warp lists into Block Top-16 on Warp 0
    if (warp == 0) {
        int ptr = 0;
        const int out_base = blockIdx.x * kLmHeadPlanarTopM;
        for (int k = 0; k < kLmHeadPlanarTopM; ++k) {
            float best_v = (lane < GEMV_WARPS && ptr < kLmHeadPlanarTopM) ? w_val[lane][ptr] : -INFINITY;
            int   best_i = (lane < GEMV_WARPS && ptr < kLmHeadPlanarTopM) ? w_idx[lane][ptr] : 0x7fffffff;
            int   best_w = lane;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, best_i, o);
                const int   ow = __shfl_xor_sync(0xffffffffu, best_w, o);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                    best_w = ow;
                }
            }
            best_w = __shfl_sync(0xffffffffu, best_w, 0);
            if (lane == 0) {
                cand_val[out_base + k] = best_v;
                cand_idx[out_base + k] = (best_i == 0x7fffffff) ? -1 : best_i;
            }
            if (lane == best_w && best_i != 0x7fffffff) ++ptr;
        }
    }
}

// Stage 2 (Fine Refinement): refines only the K_CAND=2112 candidates by adding exact lo_nibble delta,
// writes exact Q8 logits to logits[row] AND in-place to cand_val[c] (for Stage-2-only k_sample_candidates),
// and reduces exact argmax into out_argmax[0] (or s2_bval/s2_bidx).
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_lmhead_planar_s2(const uint4* __restrict__ lo_qs, const uint16_t* __restrict__ scales,
                   const float* __restrict__ xn,
                   float* __restrict__ cand_val, const int* __restrict__ cand_idx,
                   float* __restrict__ logits,
                   float* __restrict__ s2_bval, int* __restrict__ s2_bidx,
                   int* __restrict__ done_cnt, int* __restrict__ out_argmax,
                   int n_cands, int K) {
    extern __shared__ float4 smem_f4[];
    __shared__ float smem_sumx[128];
    __shared__ float w_best_v[GEMV_WARPS];
    __shared__ int   w_best_i[GEMV_WARPS];
    __shared__ bool  is_last_blk;

    stage_x_bias(smem_f4, smem_sumx, xn, K, 1.0f, 0.5f);
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int sw = lane & 7;
    const int global_warp = blockIdx.x * GEMV_WARPS + warp;
    const int total_warps = gridDim.x * GEMV_WARPS;

    float best_v = -INFINITY;
    int   best_i = 0x7fffffff;

#pragma unroll 1
    for (int c0 = global_warp * 2; c0 < n_cands; c0 += total_warps * 2) {
        const int r0 = cand_idx[c0];
        const int r1 = (c0 + 1 < n_cands) ? cand_idx[c0 + 1] : -1;
        if (r0 < 0 && r1 < 0) continue;
        const int safe_r0 = (r0 >= 0) ? r0 : r1;
        const int safe_r1 = (r1 >= 0) ? r1 : safe_r0;
        const uint4* __restrict__ qr0 = lo_qs + (size_t)safe_r0 * nb;
        const uint4* __restrict__ qr1 = lo_qs + (size_t)safe_r1 * nb;
        const uint16_t* __restrict__ sr0 = scales + (size_t)safe_r0 * nb;
        const uint16_t* __restrict__ sr1 = scales + (size_t)safe_r1 * nb;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            const uint4 q0 = __ldg(&qr0[b]);
            const uint16_t s0 = __ldg(&sr0[b]);
            const uint4 q1 = __ldg(&qr1[b]);
            const uint16_t s1 = __ldg(&sr1[b]);
            float d0 = smem_sumx[b], d1 = d0;
            block_dot2_q4(q0, q1, smem_f4 + (b << 3), sw, d0, d1);
            acc0 = fmaf(scale_to_f32(s0), d0, acc0);
            acc1 = fmaf(scale_to_f32(s1), d1, acc1);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        if (lane == 0) {
            if (r0 >= 0) {
                const float ex0 = cand_val[c0] + acc0;
                cand_val[c0] = ex0;
                logits[r0] = ex0;
                if (ex0 > best_v || (ex0 == best_v && r0 < best_i)) { best_v = ex0; best_i = r0; }
            }
            if (r1 >= 0) {
                const float ex1 = cand_val[c0 + 1] + acc1;
                cand_val[c0 + 1] = ex1;
                logits[r1] = ex1;
                if (ex1 > best_v || (ex1 == best_v && r1 < best_i)) { best_v = ex1; best_i = r1; }
            }
        }
    }

    if (lane == 0) {
        w_best_v[warp] = best_v;
        w_best_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = w_best_v[0];
        int   bi = w_best_i[0];
        for (int w = 1; w < GEMV_WARPS; ++w) {
            const float v = w_best_v[w];
            const int   i = w_best_i[w];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        s2_bval[blockIdx.x] = bv;
        s2_bidx[blockIdx.x] = bi;
        __threadfence();
        is_last_blk = (out_argmax != nullptr) && (done_cnt != nullptr) &&
                      (atomicAdd(done_cnt, 1) == (int)gridDim.x - 1);
    }
    __syncthreads();

    if (is_last_blk && warp == 0) {
        static_assert(kLmHeadStage2Blocks <= 32, "k_lmhead_planar_s2 final reduction requires <= 32 blocks");
        float v = (lane < (int)gridDim.x) ? static_cast<volatile const float*>(s2_bval)[lane] : -INFINITY;
        int   i = (lane < (int)gridDim.x) ? static_cast<volatile const int*>(s2_bidx)[lane]   : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int   oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            out_argmax[0] = (i == 0x7fffffff) ? 0 : i;
            *done_cnt = 0;
        }
    }
}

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
cudaError_t lmhead_fused(int dtype, const void* qs, const void* scales, const float* xn,
                         float* logits, float* blk_val, int* blk_idx, int M, int K, cudaStream_t st,
                         int* out_argmax) {
    const size_t smem = gemv_smem_bytes(K);
    if ((K & 127) || smem > 48 * 1024 || dtype < 1 || dtype > 5 || M <= 0) return cudaErrorInvalidValue;
    if (dtype == 5) {
        if (K > 4096 || (reinterpret_cast<uintptr_t>(qs) & 15u) || (reinterpret_cast<uintptr_t>(xn) & 15u))
            return cudaErrorInvalidValue;
        const int nb = K >> 5;
        const uint4* hi_qs = static_cast<const uint4*>(qs);
        const uint4* lo_qs = hi_qs + (size_t)M * (size_t)nb;
        const uint16_t* sc16 = static_cast<const uint16_t*>(scales);
        float* s2_bval = blk_val + kLmHeadPlanarCands;
        int*   s2_bidx = blk_idx + kLmHeadPlanarCands;
        int*   done_cnt = blk_idx + kLmHeadPlanarCands + kLmHeadStage2Blocks;
        k_lmhead_planar_s1<<<kLmHeadPlanarBlocks, GEMV_THREADS, smem, st>>>(
            hi_qs, sc16, xn, logits, blk_val, blk_idx, M, K);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        k_lmhead_planar_s2<<<kLmHeadStage2Blocks, GEMV_THREADS, smem, st>>>(
            lo_qs, sc16, xn, blk_val, blk_idx, logits, s2_bval, s2_bidx, done_cnt, out_argmax,
            kLmHeadPlanarCands, K);
        return cudaGetLastError();
    }
    const int grid = lmhead_num_blocks(M);
    if (dtype == 1)
        k_lmhead<false, float><<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), static_cast<const float*>(scales), xn, logits, blk_val, blk_idx, M, K);
    else if (dtype == 2)
        k_lmhead<true, float><<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), static_cast<const float*>(scales), xn, logits, blk_val, blk_idx, M, K);
    else if (dtype == 3)
        k_lmhead<false, uint16_t><<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), static_cast<const uint16_t*>(scales), xn, logits, blk_val, blk_idx, M, K);
    else
        k_lmhead<true, uint16_t><<<grid, GEMV_THREADS, smem, st>>>(static_cast<const uint4*>(qs), static_cast<const uint16_t*>(scales), xn, logits, blk_val, blk_idx, M, K);
    if (out_argmax != nullptr) {
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        return argmax_final(blk_val, blk_idx, grid, out_argmax, st);
    }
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

// ---- In-place presence & repetition penalties on deduplicated token IDs ----
__global__ void k_apply_penalties(float* __restrict__ logits, int V,
                                  const uint32_t* __restrict__ unique_tokens, int n_tokens,
                                  float presence_penalty, float repetition_penalty) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tokens) return;
    const uint32_t tok = unique_tokens[i];
    if (tok >= (uint32_t)V) return;
    float l = logits[tok];
    if (repetition_penalty != 1.0f) {
        l = (l > 0.0f) ? (l / repetition_penalty) : (l * repetition_penalty);
    }
    if (presence_penalty != 0.0f) {
        l -= presence_penalty;
    }
    logits[tok] = l;
}

cudaError_t apply_penalties(float* logits, int V, const uint32_t* unique_tokens, int n_tokens,
                            float presence_penalty, float repetition_penalty, cudaStream_t st) {
    if (V <= 0 || !logits || !(repetition_penalty > 0.0f)) return cudaErrorInvalidValue;
    if (n_tokens <= 0 || (presence_penalty == 0.0f && repetition_penalty == 1.0f)) return cudaSuccess;
    if (!unique_tokens) return cudaErrorInvalidValue;
    constexpr int threads = 256;
    const int blocks = (n_tokens + threads - 1) / threads;
    k_apply_penalties<<<blocks, threads, 0, st>>>(logits, V, unique_tokens, n_tokens, presence_penalty, repetition_penalty);
    return cudaGetLastError();
}

// ---- Direct argmax over logits[0..V) (recomputes greedy token after penalties) ----
__global__ void __launch_bounds__(1024, 1)
k_argmax_logits(const float* __restrict__ logits, int V, int* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int   si[32];
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int idx = 0x7fffffff;

    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0);
    if (vec4_ok) {
        const int v4 = V >> 2;
        const float4* l4 = reinterpret_cast<const float4*>(logits);
        for (int i = tid; i < v4; i += 1024) {
            const float4 v = __ldg(&l4[i]);
            const int base = i << 2;
            if (v.x > best || (v.x == best && base     < idx)) { best = v.x; idx = base; }
            if (v.y > best || (v.y == best && base + 1 < idx)) { best = v.y; idx = base + 1; }
            if (v.z > best || (v.z == best && base + 2 < idx)) { best = v.z; idx = base + 2; }
            if (v.w > best || (v.w == best && base + 3 < idx)) { best = v.w; idx = base + 3; }
        }
        const int tail = (v4 << 2) + tid;
        if (tail < V) {
            const float v = logits[tail];
            if (v > best || (v == best && tail < idx)) { best = v; idx = tail; }
        }
    } else {
        for (int i = tid; i < V; i += 1024) {
            const float v = logits[i];
            if (v > best || (v == best && i < idx)) { best = v; idx = i; }
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, best, o);
        const int   j = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v > best || (v == best && j < idx)) { best = v; idx = j; }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = best; si[tid >> 5] = idx; }
    __syncthreads();
    if (tid == 0) {
        best = sv[0]; idx = si[0];
        for (int w = 1; w < 32; ++w) {
            if (sv[w] > best || (sv[w] == best && si[w] < idx)) { best = sv[w]; idx = si[w]; }
        }
        out[0] = (idx < V) ? idx : 0;
    }
}

cudaError_t argmax_logits(const float* logits, int V, int* out_idx, cudaStream_t st) {
    if (V <= 0 || !logits || !out_idx) return cudaErrorInvalidValue;
    k_argmax_logits<<<1, 1024, 0, st>>>(logits, V, out_idx);
    return cudaGetLastError();
}

// ---- GPU sampling: temperature + fast top-k + top-p, single block of 1024 threads ----
// Fast path (0 < top_k <= kSampleMaxCands): 8-way threshold narrowing until <= kSampleMaxCands candidates,
// gather into shared memory, bitonic sort, exact softmax + top-p nucleus + inverse-CDF draw in smem.
// Fallback (top_k == 0, top_k > kSampleMaxCands, or > kSampleMaxCands ties at cutoff): full-vocab bisection.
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
__device__ __forceinline__ bool cand_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}
static constexpr int kSampleBlocks = 24;
static constexpr int kSampleTopK   = 64;
__device__ float d_sample_m[kSampleBlocks];
__device__ float d_sample_z[kSampleBlocks];
__device__ float d_sample_val[kSampleBlocks][kSampleTopK];
__device__ int   d_sample_idx[kSampleBlocks][kSampleTopK];
__device__ int   d_sample_done    = 0;
__device__ int   d_sample_need_fb = 0;

__device__ __forceinline__ void online_softmax_add(float l, float inv_t, float& m, float& z) {
    if (!isfinite(l)) return;
    if (!isfinite(m)) {
        m = l;
        z = 1.0f;
    } else if (l > m) {
        z = fmaf(z, expf((m - l) * inv_t), 1.0f);
        m = l;
    } else {
        z += expf((l - m) * inv_t);
    }
}

__device__ __forceinline__ void online_softmax_merge(float m2, float z2, float inv_t, float& m1, float& z1) {
    if (!isfinite(m2) || z2 == 0.0f) return;
    if (!isfinite(m1) || z1 == 0.0f) {
        m1 = m2;
        z1 = z2;
        return;
    }
    if (m2 > m1) {
        z1 = fmaf(z1, expf((m1 - m2) * inv_t), z2);
        m1 = m2;
    } else {
        z1 = fmaf(z2, expf((m2 - m1) * inv_t), z1);
    }
}

__device__ __forceinline__ void warp_top64_insert(float v, int row,
                                                  float& tv0, int& ti0,
                                                  float& tv1, int& ti1,
                                                  int lane) {
    const unsigned m0 = __ballot_sync(0xffffffffu, cand_better(v, row, tv0, ti0));
    if (m0 != 0u) {
        const int pos = __ffs((int)m0) - 1;
        const float carry_v = __shfl_sync(0xffffffffu, tv0, 31);
        const int   carry_i = __shfl_sync(0xffffffffu, ti0, 31);
        const float prev_v0 = __shfl_up_sync(0xffffffffu, tv0, 1);
        const int   prev_i0 = __shfl_up_sync(0xffffffffu, ti0, 1);
        const float prev_v1 = __shfl_up_sync(0xffffffffu, tv1, 1);
        const int   prev_i1 = __shfl_up_sync(0xffffffffu, ti1, 1);
        if (lane == pos) {
            tv0 = v;
            ti0 = row;
        } else if (lane > pos) {
            tv0 = prev_v0;
            ti0 = prev_i0;
        }
        if (lane == 0) {
            tv1 = carry_v;
            ti1 = carry_i;
        } else {
            tv1 = prev_v1;
            ti1 = prev_i1;
        }
    } else {
        const unsigned m1 = __ballot_sync(0xffffffffu, cand_better(v, row, tv1, ti1));
        if (m1 != 0u) {
            const int pos = __ffs((int)m1) - 1;
            const float prev_v1 = __shfl_up_sync(0xffffffffu, tv1, 1);
            const int   prev_i1 = __shfl_up_sync(0xffffffffu, ti1, 1);
            if (lane == pos) {
                tv1 = v;
                ti1 = row;
            } else if (lane > pos) {
                tv1 = prev_v1;
                ti1 = prev_i1;
            }
        }
    }
}

__device__ __forceinline__ void warp_top64_try_lane_val(float val, int idx,
                                                        float& tv0, int& ti0,
                                                        float& tv1, int& ti1,
                                                        float& kth_v, int& kth_i,
                                                        int lane) {
    const float fv = isfinite(val) ? val : -INFINITY;
    const int   fi = isfinite(val) ? idx : 0x7fffffff;
    unsigned hit = __ballot_sync(0xffffffffu, isfinite(fv) && cand_better(fv, fi, kth_v, kth_i));
    while (hit != 0u) {
        const int src = __ffs((int)hit) - 1;
        hit &= (hit - 1u);
        const float sv = __shfl_sync(0xffffffffu, fv, src);
        const int   si = __shfl_sync(0xffffffffu, fi, src);
        if (cand_better(sv, si, kth_v, kth_i)) {
            warp_top64_insert(sv, si, tv0, ti0, tv1, ti1, lane);
            kth_v = __shfl_sync(0xffffffffu, tv1, 31);
            kth_i = __shfl_sync(0xffffffffu, ti1, 31);
        }
    }
}

// Single-pass 3-SMM GPU sampler (24 blocks x 256 threads, 0 B register spill).
// Each block reads its float4 slice of logits[0..V) once, computes online-softmax (m, Z) + Top-64,
// and the last block reduces globally and samples directly when top_k <= 64 or top_p nucleus fits in Top-64.
__global__ void __launch_bounds__(256, 4)
k_sample(const float* __restrict__ logits, int V, float inv_t, int top_k, float top_p,
         uint64_t seed, uint64_t counter, int* __restrict__ out) {
    __shared__ float w_val[8][kSampleTopK];
    __shared__ int   w_idx[8][kSampleTopK];
    __shared__ float w_m[8];
    __shared__ float w_z[8];
    __shared__ float g_val[kSampleTopK];
    __shared__ int   g_idx[kSampleTopK];
    __shared__ float g_cdf[kSampleTopK];
    __shared__ bool  is_last_blk;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bid  = blockIdx.x;
    const int nthr = kSampleBlocks * 256;
    const int gtid = bid * 256 + tid;

    float m_t = -INFINITY;
    float z_t = 0.0f;
    float tv0 = -INFINITY, tv1 = -INFINITY;
    int   ti0 = 0x7fffffff, ti1 = 0x7fffffff;
    float kth_v = -INFINITY;
    int   kth_i = 0x7fffffff;

    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0);
    if (vec4_ok) {
        const int v4 = V >> 2;
        const float4* l4 = reinterpret_cast<const float4*>(logits);
        const int i_end = ((v4 + 31) & ~31);  // warp-uniform loop bound for __ballot_sync
        for (int i = gtid; i < i_end; i += nthr) {
            float4 v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            int base = 0x7fffffff;
            if (i < v4) {
                v = __ldg(&l4[i]);
                base = i << 2;
                online_softmax_add(v.x, inv_t, m_t, z_t);
                online_softmax_add(v.y, inv_t, m_t, z_t);
                online_softmax_add(v.z, inv_t, m_t, z_t);
                online_softmax_add(v.w, inv_t, m_t, z_t);
            }
            warp_top64_try_lane_val(v.x, base,     tv0, ti0, tv1, ti1, kth_v, kth_i, lane);
            warp_top64_try_lane_val(v.y, base + 1, tv0, ti0, tv1, ti1, kth_v, kth_i, lane);
            warp_top64_try_lane_val(v.z, base + 2, tv0, ti0, tv1, ti1, kth_v, kth_i, lane);
            warp_top64_try_lane_val(v.w, base + 3, tv0, ti0, tv1, ti1, kth_v, kth_i, lane);
        }
        const int tail = (v4 << 2) + gtid;
        const float tl = (tail < V) ? __ldg(&logits[tail]) : -INFINITY;
        if (tail < V) online_softmax_add(tl, inv_t, m_t, z_t);
        warp_top64_try_lane_val(tl, tail, tv0, ti0, tv1, ti1, kth_v, kth_i, lane);
    } else {
        const int i_end = ((V + 31) & ~31);
        for (int i = gtid; i < i_end; i += nthr) {
            const float l = (i < V) ? __ldg(&logits[i]) : -INFINITY;
            if (i < V) online_softmax_add(l, inv_t, m_t, z_t);
            warp_top64_try_lane_val(l, i, tv0, ti0, tv1, ti1, kth_v, kth_i, lane);
        }
    }

    // Warp online-softmax reduction
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m_t, o);
        const float oz = __shfl_xor_sync(0xffffffffu, z_t, o);
        online_softmax_merge(om, oz, inv_t, m_t, z_t);
    }
    if (lane == 0) {
        w_m[warp] = m_t;
        w_z[warp] = z_t;
    }
    w_val[warp][lane]      = tv0;
    w_idx[warp][lane]      = ti0;
    w_val[warp][lane + 32] = tv1;
    w_idx[warp][lane + 32] = ti1;
    __syncthreads();

    // Warp 0: block-level online-softmax reduction + 8-way merge into block Top-64
    if (warp == 0) {
        float bm = (lane < 8) ? w_m[lane] : -INFINITY;
        float bz = (lane < 8) ? w_z[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, o);
            const float oz = __shfl_xor_sync(0xffffffffu, bz, o);
            online_softmax_merge(om, oz, inv_t, bm, bz);
        }
        if (lane == 0) {
            d_sample_m[bid] = bm;
            d_sample_z[bid] = bz;
        }

        int ptr = 0;
        for (int k = 0; k < kSampleTopK; ++k) {
            float bv = (lane < 8 && ptr < kSampleTopK) ? w_val[lane][ptr] : -INFINITY;
            int   bi = (lane < 8 && ptr < kSampleTopK) ? w_idx[lane][ptr] : 0x7fffffff;
            int   bw = lane;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const int   ow = __shfl_xor_sync(0xffffffffu, bw, o);
                if (cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bw = ow; }
            }
            bw = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                d_sample_val[bid][k] = bv;
                d_sample_idx[bid][k] = bi;
            }
            if (lane == bw && bi != 0x7fffffff) ++ptr;
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        is_last_blk = (atomicAdd(&d_sample_done, 1) == kSampleBlocks - 1);
    }
    __syncthreads();
    if (!is_last_blk) return;

    // Last block: global reduction across all kSampleBlocks blocks on warp 0
    if (warp == 0) {
        static_assert(kSampleBlocks <= 32, "kSampleBlocks must fit in one warp");
        float gm = (lane < kSampleBlocks) ? static_cast<volatile const float*>(d_sample_m)[lane] : -INFINITY;
        float gz = (lane < kSampleBlocks) ? static_cast<volatile const float*>(d_sample_z)[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, gm, o);
            const float oz = __shfl_xor_sync(0xffffffffu, gz, o);
            online_softmax_merge(om, oz, inv_t, gm, gz);
        }

        // 24-way merge of block Top-64 lists into global Top-64
        int ptr = 0;
        for (int k = 0; k < kSampleTopK; ++k) {
            float bv = (lane < kSampleBlocks && ptr < kSampleTopK)
                           ? static_cast<volatile const float*>(d_sample_val[lane])[ptr]
                           : -INFINITY;
            int   bi = (lane < kSampleBlocks && ptr < kSampleTopK)
                           ? static_cast<volatile const int*>(d_sample_idx[lane])[ptr]
                           : 0x7fffffff;
            int   bb = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const int   ob = __shfl_xor_sync(0xffffffffu, bb, o);
                if (cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bb = ob; }
            }
            bb = __shfl_sync(0xffffffffu, bb, 0);
            if (lane == 0) {
                g_val[k] = bv;
                g_idx[k] = bi;
            }
            if (lane == bb && bi != 0x7fffffff) ++ptr;
        }

        if (lane == 0) {
            d_sample_done = 0;
            if (!isfinite(gm)) {
                out[0] = 0;
                d_sample_need_fb = 0;
                return;
            }
            int n_valid = 0;
            float acc = 0.0f;
            for (int k = 0; k < kSampleTopK; ++k) {
                if (g_idx[k] < 0 || g_idx[k] >= V || !isfinite(g_val[k])) break;
                acc += expf((g_val[k] - gm) * inv_t);
                g_cdf[k] = acc;
                ++n_valid;
            }
            if (n_valid == 0) {
                out[0] = 0;
                d_sample_need_fb = 0;
                return;
            }
            if (top_p <= 0.0f || top_k == 1 || n_valid == 1) {
                out[0] = g_idx[0];
                d_sample_need_fb = 0;
                return;
            }

            const bool topk_covered = (top_k > 0 && top_k <= kSampleTopK);
            const bool all_covered  = (top_k == 0 && n_valid >= V);
            const bool topp_covered = (top_k == 0 && top_p < 1.0f && acc >= top_p * gz);

            if (topk_covered || all_covered || topp_covered) {
                const int k_eff = topk_covered ? min(top_k, n_valid) : n_valid;
                const float z_ref = topk_covered ? g_cdf[k_eff - 1]
                                                 : (all_covered ? g_cdf[n_valid - 1] : gz);
                int m = k_eff;
                if (top_p < 1.0f && z_ref > 0.0f) {
                    const float target = top_p * z_ref;
                    int l = 0, r = k_eff - 1;
                    while (l < r) {
                        const int mid = (l + r) >> 1;
                        if (g_cdf[mid] >= target) r = mid;
                        else l = mid + 1;
                    }
                    m = l + 1;
                }
                const float z_draw = g_cdf[m - 1];
                const float u01 = (float)(splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) *
                                  (1.0f / 16777216.0f);
                const float u = u01 * z_draw;
                int l = 0, r = m - 1;
                while (l < r) {
                    const int mid = (l + r) >> 1;
                    if (g_cdf[mid] > u) r = mid;
                    else l = mid + 1;
                }
                out[0] = g_idx[l];
                d_sample_need_fb = 0;
            } else {
                d_sample_m[0] = gm;
                d_sample_need_fb = 1;
            }
        }
    }
}

__device__ __forceinline__ float block_red_256(float v, int op, float* sm) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float x = __shfl_xor_sync(0xffffffffu, v, o);
        v = (op == 0) ? (v + x) : (op == 1 ? fmaxf(v, x) : fminf(v, x));
    }
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 8) {
        float x = sm[threadIdx.x];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float y = __shfl_xor_sync(0xffu, x, o);
            x = (op == 0) ? (x + y) : (op == 1 ? fmaxf(x, y) : fminf(x, y));
        }
        sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

// 0-spill fallback sampler for rare cases (top_k > 64, top_k == 0 && top_p == 1, or flat nucleus > 64).
// Early-exits immediately when k_sample already handled the draw.
__global__ void __launch_bounds__(256, 4)
k_sample_fallback(const float* __restrict__ logits, int V, float inv_t, int top_k, float top_p,
                  uint64_t seed, uint64_t counter, int* __restrict__ out) {
    if (d_sample_need_fb == 0) return;

    __shared__ float sm[8];
    __shared__ float scan[256];
    __shared__ int   tie_limit;
    __shared__ int   res;

    const int tid = threadIdx.x;
    const float mx = d_sample_m[0];
    if (!isfinite(mx)) {
        if (tid == 0) { out[0] = 0; d_sample_need_fb = 0; }
        return;
    }

    // Min over finite logits only (ignores -INFINITY / NaN masked logits)
    float mn = INFINITY;
    for (int i = tid; i < V; i += 256) {
        const float l = __ldg(&logits[i]);
        if (isfinite(l)) mn = fminf(mn, l);
    }
    mn = block_red_256(mn, 2, sm);
    if (!isfinite(mn)) mn = mx;

    float thr = mn;
    int tie_max_idx = V;

    if (top_k > 0 && top_k < V) {
        float lo = mn, hi = mx;
        for (int it = 0; it < 40; ++it) {
            const float mid = 0.5f * (lo + hi);
            float c = 0.f;
            for (int i = tid; i < V; i += 256) {
                const float l = __ldg(&logits[i]);
                if (isfinite(l) && l >= mid) c += 1.f;
            }
            c = block_red_256(c, 0, sm);
            if (c >= (float)top_k) lo = mid; else hi = mid;
        }
        thr = lo;

        // Exact lowest-index tie-breaking at thr: keep all finite l > thr plus first (top_k - c_gt) with l == thr
        float c_gt = 0.f;
        for (int i = tid; i < V; i += 256) {
            const float l = __ldg(&logits[i]);
            if (isfinite(l) && l > thr) c_gt += 1.f;
        }
        c_gt = block_red_256(c_gt, 0, sm);
        const int tie_rem = top_k - (int)c_gt;
        if (tie_rem <= 0) {
            tie_max_idx = -1;
        } else {
            const int chunk = (V + 255) / 256;
            const int b = tid * chunk, e = min(V, b + chunk);
            int eq_cnt = 0;
            for (int i = b; i < e; ++i) {
                const float l = __ldg(&logits[i]);
                if (isfinite(l) && l == thr) ++eq_cnt;
            }
            scan[tid] = (float)eq_cnt;
            __syncthreads();
            for (int off = 1; off < 256; off <<= 1) {
                const float add = (tid >= off) ? scan[tid - off] : 0.f;
                __syncthreads();
                scan[tid] += add;
                __syncthreads();
            }
            if (tid == 0) tie_limit = V;
            __syncthreads();
            const int incl = (int)scan[tid];
            const int excl = (tid > 0) ? (int)scan[tid - 1] : 0;
            if (eq_cnt > 0 && excl < tie_rem && incl >= tie_rem) {
                int seen = excl;
                for (int i = b; i < e; ++i) {
                    const float l = __ldg(&logits[i]);
                    if (isfinite(l) && l == thr) {
                        if (++seen == tie_rem) { tie_limit = i; break; }
                    }
                }
            }
            __syncthreads();
            tie_max_idx = tie_limit;
        }
    }

    if (top_p < 1.0f) {
        float z = 0.f;
        for (int i = tid; i < V; i += 256) {
            const float l = __ldg(&logits[i]);
            if (isfinite(l) && (l > thr || (l == thr && i <= tie_max_idx))) {
                z += expf((l - mx) * inv_t);
            }
        }
        z = block_red_256(z, 0, sm);
        const float target = top_p * z;
        float lo = thr, hi = mx;
        for (int it = 0; it < 40; ++it) {
            const float mid = 0.5f * (lo + hi);
            float s = 0.f;
            for (int i = tid; i < V; i += 256) {
                const float l = __ldg(&logits[i]);
                if (isfinite(l) && l >= mid && (l > thr || (l == thr && i <= tie_max_idx))) {
                    s += expf((l - mx) * inv_t);
                }
            }
            s = block_red_256(s, 0, sm);
            if (s >= target) lo = mid; else hi = mid;
        }
        if (lo > thr) {
            thr = lo;
            tie_max_idx = V;
        }
    }

    const int chunk = (V + 255) / 256;
    const int b = tid * chunk, e = min(V, b + chunk);
    float part = 0.f;
    for (int i = b; i < e; ++i) {
        const float l = __ldg(&logits[i]);
        if (isfinite(l) && (l > thr || (l == thr && i <= tie_max_idx))) {
            part += expf((l - mx) * inv_t);
        }
    }
    scan[tid] = part;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const float add = (tid >= off) ? scan[tid - off] : 0.f;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    const float total = scan[255];
    const float u = (float)(splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) *
                    (1.0f / 16777216.0f) * total;
    if (tid == 0) res = -1;
    __syncthreads();
    const float incl = scan[tid], excl = (tid > 0) ? scan[tid - 1] : 0.f;
    if (part > 0.f && u >= excl && u < incl) {
        float cum = excl;
        int pick = -1;
        for (int i = b; i < e; ++i) {
            const float l = __ldg(&logits[i]);
            if (isfinite(l) && (l > thr || (l == thr && i <= tie_max_idx))) {
                cum += expf((l - mx) * inv_t);
                pick = i;
                if (cum > u) break;
            }
        }
        res = pick;
    }
    __syncthreads();
    if (res < 0) {
        int cand = 0x7fffffff;
        for (int i = tid; i < V; i += 256) {
            if (__ldg(&logits[i]) == mx) { cand = i; break; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) cand = min(cand, __shfl_xor_sync(0xffffffffu, cand, o));
        if ((tid & 31) == 0) reinterpret_cast<int*>(sm)[tid >> 5] = cand;
        __syncthreads();
        if (tid == 0) {
            int c = reinterpret_cast<int*>(sm)[0];
            for (int w = 1; w < 8; ++w) c = min(c, reinterpret_cast<int*>(sm)[w]);
            out[0] = (c < V) ? c : 0;
            d_sample_need_fb = 0;
        }
    } else if (tid == 0) {
        out[0] = res;
        d_sample_need_fb = 0;
    }
}

cudaError_t sample_logits(const float* logits, int V, float temperature, int top_k, float top_p,
                          uint64_t seed, uint64_t counter, int* out, cudaStream_t st) {
    if (!logits || !out || V <= 0 || !std::isfinite(temperature) || temperature <= 0.f ||
        !std::isfinite(top_p) || top_p < 0.f || top_p > 1.f || top_k < 0)
        return cudaErrorInvalidValue;
    const float inv_t = 1.0f / temperature;
    k_sample<<<kSampleBlocks, 256, 0, st>>>(logits, V, inv_t, top_k, top_p, seed, counter, out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    k_sample_fallback<<<1, 256, 0, st>>>(logits, V, inv_t, top_k, top_p, seed, counter, out);
    return cudaGetLastError();
}

// Stage-2-only GPU candidate sampler (1 block x 256 threads per slot, gridDim.x = B, 0 B spill).
// Samples directly over exact Stage-2 refined (cand_val, cand_idx) without scanning the 128k logit vector.
__global__ void __launch_bounds__(256, 4)
k_sample_candidates(const float* __restrict__ cand_val, const int* __restrict__ cand_idx,
                    int n_cands, int cand_stride, int V, float inv_t, int top_k, float top_p,
                    uint64_t seed, uint64_t base_counter, int* __restrict__ out) {
    __shared__ float w_val[8][kSampleTopK];
    __shared__ int   w_idx[8][kSampleTopK];
    __shared__ float w_m[8];
    __shared__ float w_z[8];
    __shared__ float g_val[kSampleTopK];
    __shared__ int   g_idx[kSampleTopK];
    __shared__ float g_cdf[kSampleTopK];
    __shared__ float s_gm;
    __shared__ int   s_done;

    const int b_slot = blockIdx.x;
    const float* __restrict__ cv = cand_val + (size_t)b_slot * cand_stride;
    const int*   __restrict__ ci = cand_idx + (size_t)b_slot * cand_stride;
    const uint64_t counter = base_counter + (uint64_t)b_slot;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float m_t = -INFINITY;
    float z_t = 0.0f;
    float tv0 = -INFINITY, tv1 = -INFINITY;
    int   ti0 = 0x7fffffff, ti1 = 0x7fffffff;
    float kth_v = -INFINITY;
    int   kth_i = 0x7fffffff;

    const int c_end = (n_cands + 255) & ~255;
    for (int c = tid; c < c_end; c += 256) {
        float l = -INFINITY;
        int idx = 0x7fffffff;
        if (c < n_cands) {
            const int r = ci[c];
            if (r >= 0 && r < V) {
                const float v = cv[c];
                if (isfinite(v)) {
                    l = v;
                    idx = r;
                    online_softmax_add(l, inv_t, m_t, z_t);
                }
            }
        }
        warp_top64_try_lane_val(l, idx, tv0, ti0, tv1, ti1, kth_v, kth_i, lane);
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m_t, o);
        const float oz = __shfl_xor_sync(0xffffffffu, z_t, o);
        online_softmax_merge(om, oz, inv_t, m_t, z_t);
    }
    if (lane == 0) {
        w_m[warp] = m_t;
        w_z[warp] = z_t;
    }
    w_val[warp][lane]      = tv0;
    w_idx[warp][lane]      = ti0;
    w_val[warp][lane + 32] = tv1;
    w_idx[warp][lane + 32] = ti1;
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? w_m[lane] : -INFINITY;
        float gz = (lane < 8) ? w_z[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, gm, o);
            const float oz = __shfl_xor_sync(0xffffffffu, gz, o);
            online_softmax_merge(om, oz, inv_t, gm, gz);
        }

        int ptr = 0;
        for (int k = 0; k < kSampleTopK; ++k) {
            float bv = (lane < 8 && ptr < kSampleTopK) ? w_val[lane][ptr] : -INFINITY;
            int   bi = (lane < 8 && ptr < kSampleTopK) ? w_idx[lane][ptr] : 0x7fffffff;
            int   bw = lane;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const int   ow = __shfl_xor_sync(0xffffffffu, bw, o);
                if (cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bw = ow; }
            }
            bw = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                g_val[k] = bv;
                g_idx[k] = bi;
            }
            if (lane == bw && bi != 0x7fffffff) ++ptr;
        }

        if (lane == 0) {
            s_gm = gm;
            if (!isfinite(gm)) {
                out[b_slot] = 0;
                s_done = 1;
            } else {
                int n_valid = 0;
                float acc = 0.0f;
                for (int k = 0; k < kSampleTopK; ++k) {
                    if (g_idx[k] < 0 || g_idx[k] >= V || !isfinite(g_val[k])) break;
                    acc += expf((g_val[k] - gm) * inv_t);
                    g_cdf[k] = acc;
                    ++n_valid;
                }
                if (n_valid == 0) {
                    out[b_slot] = 0;
                    s_done = 1;
                } else if (top_p <= 0.0f || top_k == 1 || n_valid == 1) {
                    out[b_slot] = g_idx[0];
                    s_done = 1;
                } else {
                    const bool topk_covered = (top_k > 0 && top_k <= kSampleTopK);
                    const bool all_covered  = (top_k == 0 && n_valid >= n_cands);
                    const bool topp_covered = (top_k == 0 && top_p < 1.0f && acc >= top_p * gz);
                    if (topk_covered || all_covered || topp_covered) {
                        const int k_eff = topk_covered ? min(top_k, n_valid) : n_valid;
                        const float z_ref = topk_covered ? g_cdf[k_eff - 1]
                                                         : (all_covered ? g_cdf[n_valid - 1] : gz);
                        int m = k_eff;
                        if (top_p < 1.0f && z_ref > 0.0f) {
                            const float target = top_p * z_ref;
                            int l = 0, r = k_eff - 1;
                            while (l < r) {
                                const int mid = (l + r) >> 1;
                                if (g_cdf[mid] >= target) r = mid;
                                else l = mid + 1;
                            }
                            m = l + 1;
                        }
                        const float z_draw = g_cdf[m - 1];
                        const float u01 = (float)(splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) *
                                          (1.0f / 16777216.0f);
                        const float u = u01 * z_draw;
                        int l = 0, r = m - 1;
                        while (l < r) {
                            const int mid = (l + r) >> 1;
                            if (g_cdf[mid] > u) r = mid;
                            else l = mid + 1;
                        }
                        out[b_slot] = g_idx[l];
                        s_done = 1;
                    } else {
                        s_done = 0;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (s_done) return;

    // Rare in-block fallback for top_k > 64, top_p == 1.0, or flat nucleus > 64.
    // Reuses w_val (512 floats) as scan[256] + scratch (0 extra smem).
    float* scan = &w_val[0][0];
    float* sm   = &w_m[0];
    const float mx = s_gm;

    float mn = INFINITY;
    for (int c = tid; c < n_cands; c += 256) {
        const int r = ci[c];
        if (r >= 0 && r < V) {
            const float l = cv[c];
            if (isfinite(l)) mn = fminf(mn, l);
        }
    }
    mn = block_red_256(mn, 2, sm);
    if (!isfinite(mn)) mn = mx;

    float thr = mn;
    if (top_k > 0 && top_k < n_cands) {
        float lo = mn, hi = mx;
        for (int it = 0; it < 40; ++it) {
            const float mid = 0.5f * (lo + hi);
            float cnt = 0.f;
            for (int c = tid; c < n_cands; c += 256) {
                const int r = ci[c];
                if (r >= 0 && r < V) {
                    const float l = cv[c];
                    if (isfinite(l) && l >= mid) cnt += 1.f;
                }
            }
            cnt = block_red_256(cnt, 0, sm);
            if (cnt >= (float)top_k) lo = mid; else hi = mid;
        }
        thr = lo;
    }

    if (top_p < 1.0f) {
        float z = 0.f;
        for (int c = tid; c < n_cands; c += 256) {
            const int r = ci[c];
            if (r >= 0 && r < V) {
                const float l = cv[c];
                if (isfinite(l) && l >= thr) z += expf((l - mx) * inv_t);
            }
        }
        z = block_red_256(z, 0, sm);
        const float target = top_p * z;
        float lo = thr, hi = mx;
        for (int it = 0; it < 40; ++it) {
            const float mid = 0.5f * (lo + hi);
            float s = 0.f;
            for (int c = tid; c < n_cands; c += 256) {
                const int r = ci[c];
                if (r >= 0 && r < V) {
                    const float l = cv[c];
                    if (isfinite(l) && l >= mid) s += expf((l - mx) * inv_t);
                }
            }
            s = block_red_256(s, 0, sm);
            if (s >= target) lo = mid; else hi = mid;
        }
        if (lo > thr) thr = lo;
    }

    const int chunk = (n_cands + 255) / 256;
    const int b0 = tid * chunk, e0 = min(n_cands, b0 + chunk);
    float part = 0.f;
    for (int c = b0; c < e0; ++c) {
        const int r = ci[c];
        if (r >= 0 && r < V) {
            const float l = cv[c];
            if (isfinite(l) && l >= thr) part += expf((l - mx) * inv_t);
        }
    }
    scan[tid] = part;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const float add = (tid >= off) ? scan[tid - off] : 0.f;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    const float total = scan[255];
    const float u = (float)(splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) *
                    (1.0f / 16777216.0f) * total;
    if (tid == 0) s_done = -1;
    __syncthreads();
    const float incl = scan[tid], excl = (tid > 0) ? scan[tid - 1] : 0.f;
    if (part > 0.f && u >= excl && u < incl) {
        float cum = excl;
        int pick = -1;
        for (int c = b0; c < e0; ++c) {
            const int r = ci[c];
            if (r >= 0 && r < V) {
                const float l = cv[c];
                if (isfinite(l) && l >= thr) {
                    cum += expf((l - mx) * inv_t);
                    pick = r;
                    if (cum > u) break;
                }
            }
        }
        s_done = pick;
    }
    __syncthreads();
    if (tid == 0) {
        out[b_slot] = (s_done >= 0 && s_done < V) ? s_done : g_idx[0];
    }
}

cudaError_t sample_candidates(const float* cand_val, const int* cand_idx, int n_cands, int cand_stride,
                              int V, int B, float temperature, int top_k, float top_p,
                              uint64_t seed, uint64_t base_counter, int* out, cudaStream_t st) {
    if (!cand_val || !cand_idx || !out || n_cands <= 0 || cand_stride < n_cands ||
        V <= 0 || B <= 0 || B > 4 || !std::isfinite(temperature) || temperature <= 0.f ||
        !std::isfinite(top_p) || top_p < 0.f || top_p > 1.f || top_k < 0)
        return cudaErrorInvalidValue;
    const float inv_t = 1.0f / temperature;
    k_sample_candidates<<<B, 256, 0, st>>>(
        cand_val, cand_idx, n_cands, cand_stride, V, inv_t, top_k, top_p, seed, base_counter, out);
    return cudaGetLastError();
}

void fused_print_attrs() {
    struct E { const char* n; const void* f; } e[] = {
        {"qkv_fused_f32",        (const void*)k_qkv_fused<float, true, false>},
        {"qkv_fused_f16",        (const void*)k_qkv_fused<uint16_t, true, false>},
        {"qkv_nonorm_f16",       (const void*)k_qkv_fused<uint16_t, false, false>},
        {"qkv_gate_f32",         (const void*)k_qkv_fused<float, true, true>},
        {"qkv_gate_f16",         (const void*)k_qkv_fused<uint16_t, true, true>},
        {"qkv_nonorm_gate_f16",  (const void*)k_qkv_fused<uint16_t, false, true>},
        {"qknorm_kv_f32",        (const void*)k_qknorm_rope_kv<false>},
        {"qknorm_kv_i8",         (const void*)k_qknorm_rope_kv<true>},
        {"attn_splitk_f32",      (const void*)k_attention_splitk<false, false>},
        {"attn_splitk_i8",       (const void*)k_attention_splitk<true, false>},
        {"attn_splitk_gqa4_f32", (const void*)k_attention_splitk_gqa4<false, false>},
        {"attn_splitk_gqa4_i8",  (const void*)k_attention_splitk_gqa4<true, false>},
        {"attn_combine",         (const void*)k_attention_combine},
        {"gemv_resid_f32",     (const void*)k_gemv_q4_resid<float, 4>},
        {"gemv_resid_f16",     (const void*)k_gemv_q4_resid<uint16_t, 4>},
        {"gemv_res_kgt4k_f32", (const void*)k_gemv_q4_resid<float, 2>},
        {"gemv_res_kgt4k_f16", (const void*)k_gemv_q4_resid<uint16_t, 2>},
        {"gateup_f32",         (const void*)k_gateup_swiglu<float, true>},
        {"gateup_f16",         (const void*)k_gateup_swiglu<uint16_t, true>},
        {"gateup_nonorm_f16",  (const void*)k_gateup_swiglu<uint16_t, false>},
        {"lmhead_q8_f32",      (const void*)k_lmhead<true, float>},
        {"lmhead_q8_f16",      (const void*)k_lmhead<true, uint16_t>},
        {"lmhead_q4_f32",      (const void*)k_lmhead<false, float>},
        {"lmhead_q4_f16",      (const void*)k_lmhead<false, uint16_t>},
        {"lmhead_p_s1",        (const void*)k_lmhead_planar_s1},
        {"lmhead_p_s2",        (const void*)k_lmhead_planar_s2},
        {"embed_q8sp",         (const void*)k_embed_q8sp_f16},
        {"sample",             (const void*)k_sample},
        {"sample_fallback",    (const void*)k_sample_fallback},
        {"sample_candidates",  (const void*)k_sample_candidates}};
    for (auto& k : e) {
        cudaFuncAttributes a; cudaFuncGetAttributes(&a, k.f);
        printf("  [attrs] %-18s regs=%d static_smem=%zu local(spill)=%zu B\n", k.n, a.numRegs,
               (size_t)a.sharedSizeBytes, (size_t)a.localSizeBytes);
    }
}

int planar_lmhead_max_spill_bytes() {
    const void* fns[] = {
        (const void*)k_lmhead_planar_s1,
        (const void*)k_lmhead_planar_s2,
        (const void*)k_embed_q8sp_f16
    };
    size_t max_spill = 0;
    for (const void* fn : fns) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, fn) == cudaSuccess) {
            if ((size_t)a.localSizeBytes > max_spill) max_spill = (size_t)a.localSizeBytes;
        }
    }
    return (int)max_spill;
}

// ===========================================================================================
// Phase 5C: Chunked Prefill — Custom Tiled Q4_S GEMM + Batched Prefill Helpers (sm_50)
// ===========================================================================================

// Zero-Shift 4-Exponent IEEE-754 Mantissa-Dequant (bit-identical to (nibble - 8) * sc,
// 1 SHR instead of 7 half-rate SHRs on sm_50). Always subtract magic BEFORE multiplying by sc!
template <int AS_STRIDE>
__device__ __forceinline__ void dequant8_q4_to_smem(uint32_t w, float sc,
                                                    float (*As)[AS_STRIDE], int k_off, int row) {
    const uint32_t wh = w >> 16;
    const float d0 = __uint_as_float((w  & 0x000Fu) | 0x4B000000u) - 8388616.0f; // 2^23 + 8
    const float d1 = __uint_as_float((w  & 0x00F0u) | 0x49000000u) -  524296.0f; // 2^19 + 8
    const float d2 = __uint_as_float((w  & 0x0F00u) | 0x47000000u) -   32776.0f; // 2^15 + 8
    const float d3 = __uint_as_float((w  & 0xF000u) | 0x45000000u) -    2056.0f; // 2^11 + 8
    const float d4 = __uint_as_float((wh & 0x000Fu) | 0x4B000000u) - 8388616.0f;
    const float d5 = __uint_as_float((wh & 0x00F0u) | 0x49000000u) -  524296.0f;
    const float d6 = __uint_as_float((wh & 0x0F00u) | 0x47000000u) -   32776.0f;
    const float d7 = __uint_as_float((wh & 0xF000u) | 0x45000000u) -    2056.0f;
    As[k_off + 0][row] = d0 * sc;
    As[k_off + 1][row] = d1 * sc;
    As[k_off + 2][row] = d2 * sc;
    As[k_off + 3][row] = d3 * sc;
    As[k_off + 4][row] = d4 * sc;
    As[k_off + 5][row] = d5 * sc;
    As[k_off + 6][row] = d6 * sc;
    As[k_off + 7][row] = d7 * sc;
}

__device__ __forceinline__ void fma_step_8x4(float (&acc)[4][8],
                                             const float4& a0, const float4& a1,
                                             const float4& b) {
    acc[0][0] = fmaf(a0.x, b.x, acc[0][0]); acc[0][1] = fmaf(a0.y, b.x, acc[0][1]);
    acc[0][2] = fmaf(a0.z, b.x, acc[0][2]); acc[0][3] = fmaf(a0.w, b.x, acc[0][3]);
    acc[0][4] = fmaf(a1.x, b.x, acc[0][4]); acc[0][5] = fmaf(a1.y, b.x, acc[0][5]);
    acc[0][6] = fmaf(a1.z, b.x, acc[0][6]); acc[0][7] = fmaf(a1.w, b.x, acc[0][7]);

    acc[1][0] = fmaf(a0.x, b.y, acc[1][0]); acc[1][1] = fmaf(a0.y, b.y, acc[1][1]);
    acc[1][2] = fmaf(a0.z, b.y, acc[1][2]); acc[1][3] = fmaf(a0.w, b.y, acc[1][3]);
    acc[1][4] = fmaf(a1.x, b.y, acc[1][4]); acc[1][5] = fmaf(a1.y, b.y, acc[1][5]);
    acc[1][6] = fmaf(a1.z, b.y, acc[1][6]); acc[1][7] = fmaf(a1.w, b.y, acc[1][7]);

    acc[2][0] = fmaf(a0.x, b.z, acc[2][0]); acc[2][1] = fmaf(a0.y, b.z, acc[2][1]);
    acc[2][2] = fmaf(a0.z, b.z, acc[2][2]); acc[2][3] = fmaf(a0.w, b.z, acc[2][3]);
    acc[2][4] = fmaf(a1.x, b.z, acc[2][4]); acc[2][5] = fmaf(a1.y, b.z, acc[2][5]);
    acc[2][6] = fmaf(a1.z, b.z, acc[2][6]); acc[2][7] = fmaf(a1.w, b.z, acc[2][7]);

    acc[3][0] = fmaf(a0.x, b.w, acc[3][0]); acc[3][1] = fmaf(a0.y, b.w, acc[3][1]);
    acc[3][2] = fmaf(a0.z, b.w, acc[3][2]); acc[3][3] = fmaf(a0.w, b.w, acc[3][3]);
    acc[3][4] = fmaf(a1.x, b.w, acc[3][4]); acc[3][5] = fmaf(a1.y, b.w, acc[3][5]);
    acc[3][6] = fmaf(a1.z, b.w, acc[3][6]); acc[3][7] = fmaf(a1.w, b.w, acc[3][7]);
}

// C[N, M] = X[N, K] * W[M, K]^T (+ resid[N, M] when RESID=true).
// Large-N kernel (N > 32): BM = 128, BN = 64, BK = 32 (= MXW_Q4_BLOCK_SIZE), 256 threads (8 warps,
// 8x4 warp-tiling -> 64x16 output/warp), coalesced Q4/scale loads + 0-conflict XOR-swizzled As[32][128]
// and Bs[32][64] (24576 B smem -> 2 blk/SMM, 16 warps/SMM).
// Small-N kernel (N <= 32): BM = 64, BN = 32, BK = 32, 128 threads (4 warps, 4 blk/SMM, 12288 B smem).
template <bool RESID, typename ScaleT, bool ALIGNED_MN>
__device__ __forceinline__ void
gemm_q4_128x64_core(float (&As)[32][128], float (&Bs)[32][64],
                    const uint32_t* __restrict__ qs, const ScaleT* __restrict__ scales,
                    const float* __restrict__ x, float* y, const float* resid,
                    int M, int N, int K, int m0, int n0) {
    if constexpr (!RESID) { (void)resid; }

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = warp_id & 1;
    const int warp_n  = warp_id >> 1;
    const int wx      = lane & 7;
    const int wy      = lane >> 3;
    const int m_off0  = warp_m * 64 + wx * 4;
    const int m_off1  = m_off0 + 32;
    const int n_off   = warp_n * 16 + wy * 4;

    const int nb = K >> 5;
    const uint2*  qs2 = reinterpret_cast<const uint2*>(qs);
    const float4* x4  = reinterpret_cast<const float4*>(x);

    float acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;

    const int row_local = tid >> 1;                  // 0..127 (paired even/odd lanes load 16B per row)
    const int half      = tid & 1;                   // 0..1
    const int k_base    = half * 16;
    const int col_st    = row_local ^ (half * 16);   // 0-bank-conflict As[32][128] swizzle
    const int m_glob    = m0 + row_local;
    const bool m_valid  = ALIGNED_MN ? true : (m_glob < M);
    const int k4        = tid & 7;                   // 0..7
    const int n_base    = tid >> 3;                  // 0..31
    const int n_glob0   = n0 + n_base;
    const int n_glob1   = n0 + n_base + 32;
    const bool n0_valid = ALIGNED_MN ? true : (n_glob0 < N);
    const bool n1_valid = ALIGNED_MN ? true : (n_glob1 < N);
    const size_t x_stride4 = (size_t)(K >> 2);
    const size_t w_row_bi  = (size_t)m_glob * nb;
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 32) ^ (k4 << 2);

    const uint2*  qs2_p = qs2 + w_row_bi * 2 + half;
    const ScaleT* sc_p  = scales + w_row_bi;
    const float4* x4_p0 = x4 + (size_t)n_glob0 * x_stride4 + k4;
    const float4* x4_p1 = x4 + (size_t)n_glob1 * x_stride4 + k4;

    // Prologue: prefetch kb = 0 into registers (scale loaded only by half == 0)
    uint2  pf_w;
    ScaleT pf_sc = (ScaleT)0;
    float4 pf_x0;
    float4 pf_x1;
    if constexpr (ALIGNED_MN) {
        pf_w = __ldg(qs2_p);
        if (half == 0) pf_sc = __ldg(sc_p);
        pf_x0 = __ldg(x4_p0);
        pf_x1 = __ldg(x4_p1);
    } else {
        pf_w = m_valid ? __ldg(qs2_p) : make_uint2(0u, 0u);
        if (m_valid && half == 0) pf_sc = __ldg(sc_p);
        pf_x0 = n0_valid ? __ldg(x4_p0) : make_float4(0.f, 0.f, 0.f, 0.f);
        pf_x1 = n1_valid ? __ldg(x4_p1) : make_float4(0.f, 0.f, 0.f, 0.f);
    }

    for (int kb = 0; kb < nb; ++kb) {
        // 1) Broadcast scale from half == 0 to half == 1 outside any m_valid branch, then dequant -> As
        const float sc_even = (half == 0) ? scale_to_f32(pf_sc) : 0.f;
        const float sc = __shfl_sync(0xffffffffu, sc_even, lane & ~1);
        if constexpr (ALIGNED_MN) {
            dequant8_q4_to_smem<128>(pf_w.x, sc, As, k_base,     col_st);
            dequant8_q4_to_smem<128>(pf_w.y, sc, As, k_base + 8, col_st);
        } else {
            if (m_valid) {
                dequant8_q4_to_smem<128>(pf_w.x, sc, As, k_base,     col_st);
                dequant8_q4_to_smem<128>(pf_w.y, sc, As, k_base + 8, col_st);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.f;
            }
        }
        Bs[k4 * 4 + 0][b_col0] = pf_x0.x; Bs[k4 * 4 + 1][b_col0] = pf_x0.y;
        Bs[k4 * 4 + 2][b_col0] = pf_x0.z; Bs[k4 * 4 + 3][b_col0] = pf_x0.w;
        Bs[k4 * 4 + 0][b_col1] = pf_x1.x; Bs[k4 * 4 + 1][b_col1] = pf_x1.y;
        Bs[k4 * 4 + 2][b_col1] = pf_x1.z; Bs[k4 * 4 + 3][b_col1] = pf_x1.w;

        __syncthreads();

        // 2) Issue global prefetch for kb + 1 so memory latency overlaps with 1024 FMAs below
        const int kb_next = kb + 1;
        if (kb_next < nb) {
            qs2_p += 2;
            sc_p  += 1;
            x4_p0 += 8;
            x4_p1 += 8;
            if constexpr (ALIGNED_MN) {
                pf_w = __ldg(qs2_p);
                if (half == 0) pf_sc = __ldg(sc_p);
                pf_x0 = __ldg(x4_p0);
                pf_x1 = __ldg(x4_p1);
            } else {
                if (m_valid) {
                    pf_w = __ldg(qs2_p);
                    if (half == 0) pf_sc = __ldg(sc_p);
                }
                if (n0_valid) pf_x0 = __ldg(x4_p0);
                if (n1_valid) pf_x1 = __ldg(x4_p1);
            }
        }

        // 3) 8x4 outer-product FMA accumulate over BK=32 (split half-loops, constant LDS.128 offsets, 0 conflicts)
#pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_off0]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_off1]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4(acc, a0, a1, b);
        }
#pragma unroll 8
        for (int k = 16; k < 32; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_off0 ^ 16]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_off1 ^ 16]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4(acc, a0, a1, b);
        }

        if (kb_next < nb) __syncthreads();
    }

    // 4) Epilog: coalesced float4 stores for both m_base0 and m_base1
    const int m_base0 = m0 + m_off0;
    const int m_base1 = m0 + m_off1;
    if constexpr (ALIGNED_MN) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + n_off + j;
            const size_t row_off = (size_t)n * M;
            float4 o0 = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            if constexpr (RESID) {
                const float4 r0 = *reinterpret_cast<const float4*>(resid + row_off + m_base0);
                o0.x += r0.x; o0.y += r0.y; o0.z += r0.z; o0.w += r0.w;
            }
            *reinterpret_cast<float4*>(y + row_off + m_base0) = o0;

            float4 o1 = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
            if constexpr (RESID) {
                const float4 r1 = *reinterpret_cast<const float4*>(resid + row_off + m_base1);
                o1.x += r1.x; o1.y += r1.y; o1.z += r1.z; o1.w += r1.w;
            }
            *reinterpret_cast<float4*>(y + row_off + m_base1) = o1;
        }
    } else {
        const bool m0_ok4 = (m_base0 + 3 < M) && ((M & 3) == 0);
        const bool m1_ok4 = (m_base1 + 3 < M) && ((M & 3) == 0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + n_off + j;
            if (n < N) {
                const size_t row_off = (size_t)n * M;
                if (m0_ok4) {
                    float4 o0 = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                    if constexpr (RESID) {
                        const float4 r0 = *reinterpret_cast<const float4*>(resid + row_off + m_base0);
                        o0.x += r0.x; o0.y += r0.y; o0.z += r0.z; o0.w += r0.w;
                    }
                    *reinterpret_cast<float4*>(y + row_off + m_base0) = o0;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (m_base0 + i < M) {
                            float val = acc[j][i];
                            if constexpr (RESID) val += resid[row_off + m_base0 + i];
                            y[row_off + m_base0 + i] = val;
                        }
                    }
                }
                if (m1_ok4) {
                    float4 o1 = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
                    if constexpr (RESID) {
                        const float4 r1 = *reinterpret_cast<const float4*>(resid + row_off + m_base1);
                        o1.x += r1.x; o1.y += r1.y; o1.z += r1.z; o1.w += r1.w;
                    }
                    *reinterpret_cast<float4*>(y + row_off + m_base1) = o1;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (m_base1 + i < M) {
                            float val = acc[j][4 + i];
                            if constexpr (RESID) val += resid[row_off + m_base1 + i];
                            y[row_off + m_base1 + i] = val;
                        }
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void swizzle_cta_n_major(int linear_idx, int grid_m, int grid_n,
                                                    int& out_bx, int& out_by) {
    constexpr int GROUP_M = 2;
    const int num_in_group = GROUP_M * grid_n;
    const int group_id     = linear_idx / num_in_group;
    const int first_m      = group_id * GROUP_M;
    const int rem          = linear_idx - group_id * num_in_group;
    const int cur_gm       = min(GROUP_M, grid_m - first_m);
    out_bx = first_m + (rem % cur_gm);
    out_by = rem / cur_gm;
}

template <bool RESID, typename ScaleT, bool ALIGNED_MN>
__global__ void __launch_bounds__(256, 2)
k_gemm_q4_128x64(const uint32_t* __restrict__ qs, const ScaleT* __restrict__ scales,
                 const float* __restrict__ x, float* y, const float* resid,
                 int M, int N, int K) {
    alignas(16) __shared__ float As[32][128];  // 32 * 128 * 4 = 16384 B (XOR-swizzled: 0-conflict STS & LDS.128)
    alignas(16) __shared__ float Bs[32][64];   // 32 *  64 * 4 =  8192 B (XOR-swizzled: 0-conflict STS & LDS.128)
    int bx, by;
    swizzle_cta_n_major((int)blockIdx.x, (M + 127) >> 7, (N + 63) >> 6, bx, by);
    gemm_q4_128x64_core<RESID, ScaleT, ALIGNED_MN>(
        As, Bs, qs, scales, x, y, resid, M, N, K, bx * 128, by * 64);
}

// Fused 64(gate) + 64(up) SwiGLU-GEMM (N > 32): identical 24576 B smem & 2 blk/SMM as k_gemm_q4_128x64.
// As[:, 0..63] loads gate rows [m0..m0+63], As[:, 64..127] loads up rows [m0..m0+63].
// Each thread computes acc[j][0..3] = gate and acc[j][4..7] = up, writing silu(g) * u in registers.
template <typename ScaleT, bool ALIGNED_MN>
__global__ void __launch_bounds__(256, 2)
k_gemm_q4_gateup_swiglu_128x64(const uint32_t* __restrict__ gate_qs, const ScaleT* __restrict__ gate_sc,
                               const uint32_t* __restrict__ up_qs,   const ScaleT* __restrict__ up_sc,
                               const float* __restrict__ x, float* out,
                               int M, int N, int K) {
    alignas(16) __shared__ float As[32][128];  // 16384 B
    alignas(16) __shared__ float Bs[32][64];   //  8192 B

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int warp_m     = warp_id & 1;
    const int warp_n     = warp_id >> 1;
    const int wx         = lane & 7;
    const int wy         = lane >> 3;
    const int m_gate_off = warp_m * 32 + wx * 4;
    const int m_up_off   = m_gate_off + 64;
    const int n_off      = warp_n * 16 + wy * 4;

    int bx, by;
    swizzle_cta_n_major((int)blockIdx.x, (M + 63) >> 6, (N + 63) >> 6, bx, by);
    const int m0  = bx * 64;
    const int n0  = by * 64;
    const int nb  = K >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;

    const int row_local = tid >> 1;                  // 0..63 = gate, 64..127 = up (warp-uniform!)
    const int half      = tid & 1;                   // 0..1
    const int k_base    = half * 16;
    const int col_st    = row_local ^ (half * 16);   // stays within [0..63] (gate) or [64..127] (up)
    const bool is_up    = (row_local >= 64);
    const int m_glob    = m0 + (row_local & 63);
    const bool m_valid  = ALIGNED_MN ? true : (m_glob < M);
    const int k4        = tid & 7;
    const int n_base    = tid >> 3;
    const int n_glob0   = n0 + n_base;
    const int n_glob1   = n0 + n_base + 32;
    const bool n0_valid = ALIGNED_MN ? true : (n_glob0 < N);
    const bool n1_valid = ALIGNED_MN ? true : (n_glob1 < N);
    const size_t x_stride4 = (size_t)(K >> 2);
    const size_t w_row_bi  = (size_t)m_glob * nb;
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 32) ^ (k4 << 2);

    const uint2*  w_qs2 = reinterpret_cast<const uint2*>(is_up ? up_qs : gate_qs);
    const ScaleT* w_sc  = is_up ? up_sc : gate_sc;
    const uint2*  qs2_p = w_qs2 + w_row_bi * 2 + half;
    const ScaleT* sc_p  = w_sc + w_row_bi;
    const float4* x4_p0 = x4 + (size_t)n_glob0 * x_stride4 + k4;
    const float4* x4_p1 = x4 + (size_t)n_glob1 * x_stride4 + k4;

    uint2  pf_w;
    ScaleT pf_sc = (ScaleT)0;
    float4 pf_x0;
    float4 pf_x1;
    if constexpr (ALIGNED_MN) {
        pf_w = __ldg(qs2_p);
        if (half == 0) pf_sc = __ldg(sc_p);
        pf_x0 = __ldg(x4_p0);
        pf_x1 = __ldg(x4_p1);
    } else {
        pf_w = m_valid ? __ldg(qs2_p) : make_uint2(0u, 0u);
        if (m_valid && half == 0) pf_sc = __ldg(sc_p);
        pf_x0 = n0_valid ? __ldg(x4_p0) : make_float4(0.f, 0.f, 0.f, 0.f);
        pf_x1 = n1_valid ? __ldg(x4_p1) : make_float4(0.f, 0.f, 0.f, 0.f);
    }

    for (int kb = 0; kb < nb; ++kb) {
        const float sc_even = (half == 0) ? scale_to_f32(pf_sc) : 0.f;
        const float sc = __shfl_sync(0xffffffffu, sc_even, lane & ~1);
        if constexpr (ALIGNED_MN) {
            dequant8_q4_to_smem<128>(pf_w.x, sc, As, k_base,     col_st);
            dequant8_q4_to_smem<128>(pf_w.y, sc, As, k_base + 8, col_st);
        } else {
            if (m_valid) {
                dequant8_q4_to_smem<128>(pf_w.x, sc, As, k_base,     col_st);
                dequant8_q4_to_smem<128>(pf_w.y, sc, As, k_base + 8, col_st);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.f;
            }
        }
        Bs[k4 * 4 + 0][b_col0] = pf_x0.x; Bs[k4 * 4 + 1][b_col0] = pf_x0.y;
        Bs[k4 * 4 + 2][b_col0] = pf_x0.z; Bs[k4 * 4 + 3][b_col0] = pf_x0.w;
        Bs[k4 * 4 + 0][b_col1] = pf_x1.x; Bs[k4 * 4 + 1][b_col1] = pf_x1.y;
        Bs[k4 * 4 + 2][b_col1] = pf_x1.z; Bs[k4 * 4 + 3][b_col1] = pf_x1.w;

        __syncthreads();

        const int kb_next = kb + 1;
        if (kb_next < nb) {
            qs2_p += 2;
            sc_p  += 1;
            x4_p0 += 8;
            x4_p1 += 8;
            if constexpr (ALIGNED_MN) {
                pf_w = __ldg(qs2_p);
                if (half == 0) pf_sc = __ldg(sc_p);
                pf_x0 = __ldg(x4_p0);
                pf_x1 = __ldg(x4_p1);
            } else {
                if (m_valid) {
                    pf_w = __ldg(qs2_p);
                    if (half == 0) pf_sc = __ldg(sc_p);
                }
                if (n0_valid) pf_x0 = __ldg(x4_p0);
                if (n1_valid) pf_x1 = __ldg(x4_p1);
            }
        }

#pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_gate_off]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_up_off]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4(acc, a0, a1, b);
        }
#pragma unroll 8
        for (int k = 16; k < 32; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_gate_off ^ 16]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_up_off ^ 16]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4(acc, a0, a1, b);
        }

        if (kb_next < nb) __syncthreads();
    }

    const int m_base = m0 + m_gate_off;
    if constexpr (ALIGNED_MN) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + n_off + j;
            const size_t row_off = (size_t)n * M;
            const float4 o = make_float4(
                (acc[j][0] / (1.0f + expf(-acc[j][0]))) * acc[j][4],
                (acc[j][1] / (1.0f + expf(-acc[j][1]))) * acc[j][5],
                (acc[j][2] / (1.0f + expf(-acc[j][2]))) * acc[j][6],
                (acc[j][3] / (1.0f + expf(-acc[j][3]))) * acc[j][7]);
            *reinterpret_cast<float4*>(out + row_off + m_base) = o;
        }
    } else {
        const bool m_ok4 = (m_base + 3 < M) && ((M & 3) == 0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + n_off + j;
            if (n < N) {
                const size_t row_off = (size_t)n * M;
                if (m_ok4) {
                    const float4 o = make_float4(
                        (acc[j][0] / (1.0f + expf(-acc[j][0]))) * acc[j][4],
                        (acc[j][1] / (1.0f + expf(-acc[j][1]))) * acc[j][5],
                        (acc[j][2] / (1.0f + expf(-acc[j][2]))) * acc[j][6],
                        (acc[j][3] / (1.0f + expf(-acc[j][3]))) * acc[j][7]);
                    *reinterpret_cast<float4*>(out + row_off + m_base) = o;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (m_base + i < M) {
                            const float g = acc[j][i];
                            const float u = acc[j][4 + i];
                            out[row_off + m_base + i] = (g / (1.0f + expf(-g))) * u;
                        }
                    }
                }
            }
        }
    }
}

// Fused Q/K/V GEMM (N > 32): eliminates K/V wave tails via block-uniform scalar pointer selection.
template <typename ScaleT, bool ALIGNED_MN>
__global__ void __launch_bounds__(256, 2)
k_gemm_q4_qkv_128x64(const uint32_t* __restrict__ q_qs, const ScaleT* __restrict__ q_sc,
                     const uint32_t* __restrict__ k_qs, const ScaleT* __restrict__ k_sc,
                     const uint32_t* __restrict__ v_qs, const ScaleT* __restrict__ v_sc,
                     const float* __restrict__ x, float* y_q, float* y_k, float* y_v,
                     int Mq, int Mk, int Mv, int bx_q, int bx_k, int N, int K) {
    alignas(16) __shared__ float As[32][128];
    alignas(16) __shared__ float Bs[32][64];
    int bx, by;
    swizzle_cta_n_major((int)blockIdx.x, bx_q + bx_k + ((Mv + 127) >> 7), (N + 63) >> 6, bx, by);
    const bool is_q = (bx < bx_q);
    const bool is_k = (!is_q) && (bx < bx_q + bx_k);
    const uint32_t* __restrict__ qs     = is_q ? q_qs : (is_k ? k_qs : v_qs);
    const ScaleT*   __restrict__ scales = is_q ? q_sc : (is_k ? k_sc : v_sc);
    float*                       y      = is_q ? y_q  : (is_k ? y_k  : y_v);
    const int                    M_cur  = is_q ? Mq   : (is_k ? Mk   : Mv);
    const int                    m0     = (is_q ? bx : (is_k ? (bx - bx_q) : (bx - bx_q - bx_k))) * 128;
    gemm_q4_128x64_core<false, ScaleT, ALIGNED_MN>(
        As, Bs, qs, scales, x, y, nullptr, M_cur, N, K, m0, by * 64);
}

// Small-N (N <= 32) 0-bank-conflict core: 128 threads (4 warps, 4 blk/SMM), As[32][64] + Bs[32][32] = 12288 B.
template <bool RESID, typename ScaleT>
__device__ __forceinline__ void
gemm_q4_64x32_core(float (&As)[32][64], float (&Bs)[32][32],
                   const uint32_t* __restrict__ qs, const ScaleT* __restrict__ scales,
                   const float* __restrict__ x, float* y, const float* resid,
                   int M, int N, int K, int m0, int n0) {
    if constexpr (!RESID) { (void)resid; }

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = warp_id & 1;
    const int warp_n  = warp_id >> 1;
    const int wx      = lane & 7;
    const int wy      = lane >> 3;
    const int m_off   = warp_m * 32 + wx * 4;
    const int n_off   = warp_n * 16 + wy * 4;

    const int nb = K >> 5;
    const uint2*  qs2 = reinterpret_cast<const uint2*>(qs);
    const float4* x4  = reinterpret_cast<const float4*>(x);

    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;

    const int row_local = tid >> 1;                // 0..63
    const int half      = tid & 1;                 // 0..1
    const int k_base    = half * 16;
    const int col_st    = row_local ^ (half * 16); // 0-bank-conflict As[32][64] swizzle
    const int m_glob    = m0 + row_local;
    const bool m_valid  = (m_glob < M);

    const int k4        = tid & 7;                 // 0..7
    const int n_base    = tid >> 3;                // 0..15
    const int n_glob0   = n0 + n_base;
    const int n_glob1   = n0 + n_base + 16;
    const bool n0_valid = (n_glob0 < N);
    const bool n1_valid = (n_glob1 < N);
    const size_t x_stride4 = (size_t)(K >> 2);
    const size_t w_row_bi  = (size_t)m_glob * nb;
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 16) ^ (k4 << 2);

    for (int kb = 0; kb < nb; ++kb) {
        const size_t bi = w_row_bi + kb;
        const float se = (m_valid && half == 0) ? scale_to_f32(__ldg(&scales[bi])) : 0.f;
        const float sc = __shfl_sync(0xffffffffu, se, lane & ~1);
        if (m_valid) {
            const uint2 w2 = __ldg(&qs2[bi * 2 + half]);
            dequant8_q4_to_smem<64>(w2.x, sc, As, k_base,     col_st);
            dequant8_q4_to_smem<64>(w2.y, sc, As, k_base + 8, col_st);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.f;
        }

        const float4 v0 = n0_valid ? __ldg(&x4[(size_t)n_glob0 * x_stride4 + (kb << 3) + k4])
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v1 = n1_valid ? __ldg(&x4[(size_t)n_glob1 * x_stride4 + (kb << 3) + k4])
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
        Bs[k4 * 4 + 0][b_col0] = v0.x; Bs[k4 * 4 + 1][b_col0] = v0.y;
        Bs[k4 * 4 + 2][b_col0] = v0.z; Bs[k4 * 4 + 3][b_col0] = v0.w;
        Bs[k4 * 4 + 0][b_col1] = v1.x; Bs[k4 * 4 + 1][b_col1] = v1.y;
        Bs[k4 * 4 + 2][b_col1] = v1.z; Bs[k4 * 4 + 3][b_col1] = v1.w;

        __syncthreads();

#pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&As[k][m_off]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.y, b.x, acc[0][1]);
            acc[0][2] = fmaf(a.z, b.x, acc[0][2]); acc[0][3] = fmaf(a.w, b.x, acc[0][3]);
            acc[1][0] = fmaf(a.x, b.y, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
            acc[1][2] = fmaf(a.z, b.y, acc[1][2]); acc[1][3] = fmaf(a.w, b.y, acc[1][3]);
            acc[2][0] = fmaf(a.x, b.z, acc[2][0]); acc[2][1] = fmaf(a.y, b.z, acc[2][1]);
            acc[2][2] = fmaf(a.z, b.z, acc[2][2]); acc[2][3] = fmaf(a.w, b.z, acc[2][3]);
            acc[3][0] = fmaf(a.x, b.w, acc[3][0]); acc[3][1] = fmaf(a.y, b.w, acc[3][1]);
            acc[3][2] = fmaf(a.z, b.w, acc[3][2]); acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
        }
#pragma unroll 8
        for (int k = 16; k < 32; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&As[k][m_off ^ 16]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.y, b.x, acc[0][1]);
            acc[0][2] = fmaf(a.z, b.x, acc[0][2]); acc[0][3] = fmaf(a.w, b.x, acc[0][3]);
            acc[1][0] = fmaf(a.x, b.y, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
            acc[1][2] = fmaf(a.z, b.y, acc[1][2]); acc[1][3] = fmaf(a.w, b.y, acc[1][3]);
            acc[2][0] = fmaf(a.x, b.z, acc[2][0]); acc[2][1] = fmaf(a.y, b.z, acc[2][1]);
            acc[2][2] = fmaf(a.z, b.z, acc[2][2]); acc[2][3] = fmaf(a.w, b.z, acc[2][3]);
            acc[3][0] = fmaf(a.x, b.w, acc[3][0]); acc[3][1] = fmaf(a.y, b.w, acc[3][1]);
            acc[3][2] = fmaf(a.z, b.w, acc[3][2]); acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
        }

        if (kb + 1 < nb) __syncthreads();
    }

    const int m_base = m0 + m_off;
    const bool m_aligned4 = (m_base + 3 < M) && ((M & 3) == 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + n_off + j;
        if (n < N) {
            float* yrow = y + (size_t)n * M + m_base;
            if (m_aligned4) {
                float4 out4 = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                if constexpr (RESID) {
                    const float4 r4 = *reinterpret_cast<const float4*>(resid + (size_t)n * M + m_base);
                    out4.x += r4.x; out4.y += r4.y; out4.z += r4.z; out4.w += r4.w;
                }
                *reinterpret_cast<float4*>(yrow) = out4;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (m_base + i < M) {
                        float val = acc[j][i];
                        if constexpr (RESID) val += resid[(size_t)n * M + m_base + i];
                        yrow[i] = val;
                    }
                }
            }
        }
    }
}

template <int BN, bool RESID, typename ScaleT>
__global__ void __launch_bounds__((64 / 4) * (BN / 4), 4)
k_gemm_q4(const uint32_t* __restrict__ qs, const ScaleT* __restrict__ scales,
          const float* __restrict__ x, float* y, const float* resid,
          int M, int N, int K) {
    static_assert(BN == 32, "k_gemm_q4 requires BN == 32");
    alignas(16) __shared__ float As[32][64];  // 8192 B
    alignas(16) __shared__ float Bs[32][32];  // 4096 B
    gemm_q4_64x32_core<RESID, ScaleT>(As, Bs, qs, scales, x, y, resid, M, N, K,
                                      (int)blockIdx.x * 64, (int)blockIdx.y * 32);
}

// Small-N (N <= 32) fused 32(gate) + 32(up) SwiGLU-GEMM: 128 threads, 4 blk/SMM, 12288 B smem.
template <typename ScaleT>
__global__ void __launch_bounds__(128, 4)
k_gemm_q4_gateup_swiglu_64x32(const uint32_t* __restrict__ gate_qs, const ScaleT* __restrict__ gate_sc,
                              const uint32_t* __restrict__ up_qs,   const ScaleT* __restrict__ up_sc,
                              const float* __restrict__ x, float* out,
                              int M, int N, int K) {
    alignas(16) __shared__ float As[32][64];  // 0..31 = gate, 32..63 = up
    alignas(16) __shared__ float Bs[32][32];

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int wx         = lane & 7;
    const int wy         = lane >> 3;
    const int m_gate_off = wx * 4;
    const int m_up_off   = m_gate_off + 32;
    const int n_off      = warp_id * 8 + wy * 2;

    const int m0 = (int)blockIdx.x * 32;
    const int n0 = (int)blockIdx.y * 32;
    const int nb = K >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;

    const int row_local = tid >> 1;                // 0..31 = gate, 32..63 = up (warp-uniform!)
    const int half      = tid & 1;                 // 0..1
    const int k_base    = half * 16;
    const int col_st    = row_local ^ (half * 16); // stays within [0..31] (gate) or [32..63] (up)
    const bool is_up    = (row_local >= 32);
    const int m_glob    = m0 + (row_local & 31);
    const bool m_valid  = (m_glob < M);

    const uint2*  w_qs2 = reinterpret_cast<const uint2*>(is_up ? up_qs : gate_qs);
    const ScaleT* w_sc  = is_up ? up_sc : gate_sc;

    const int k4        = tid & 7;
    const int n_base    = tid >> 3;
    const int n_glob0   = n0 + n_base;
    const int n_glob1   = n0 + n_base + 16;
    const bool n0_valid = (n_glob0 < N);
    const bool n1_valid = (n_glob1 < N);
    const size_t x_stride4 = (size_t)(K >> 2);
    const size_t w_row_bi  = (size_t)m_glob * nb;
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 16) ^ (k4 << 2);

    for (int kb = 0; kb < nb; ++kb) {
        const size_t bi = w_row_bi + kb;
        const float se = (m_valid && half == 0) ? scale_to_f32(__ldg(&w_sc[bi])) : 0.f;
        const float sc = __shfl_sync(0xffffffffu, se, lane & ~1);
        if (m_valid) {
            const uint2 w2 = __ldg(&w_qs2[bi * 2 + half]);
            dequant8_q4_to_smem<64>(w2.x, sc, As, k_base,     col_st);
            dequant8_q4_to_smem<64>(w2.y, sc, As, k_base + 8, col_st);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.f;
        }

        const float4 v0 = n0_valid ? __ldg(&x4[(size_t)n_glob0 * x_stride4 + (kb << 3) + k4])
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 v1 = n1_valid ? __ldg(&x4[(size_t)n_glob1 * x_stride4 + (kb << 3) + k4])
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
        Bs[k4 * 4 + 0][b_col0] = v0.x; Bs[k4 * 4 + 1][b_col0] = v0.y;
        Bs[k4 * 4 + 2][b_col0] = v0.z; Bs[k4 * 4 + 3][b_col0] = v0.w;
        Bs[k4 * 4 + 0][b_col1] = v1.x; Bs[k4 * 4 + 1][b_col1] = v1.y;
        Bs[k4 * 4 + 2][b_col1] = v1.z; Bs[k4 * 4 + 3][b_col1] = v1.w;

        __syncthreads();

#pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_gate_off]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_up_off]);
            const float2 b  = *reinterpret_cast<const float2*>(&Bs[k][n_off ^ (k & 28)]);
            acc[0][0] = fmaf(a0.x, b.x, acc[0][0]); acc[0][1] = fmaf(a0.y, b.x, acc[0][1]);
            acc[0][2] = fmaf(a0.z, b.x, acc[0][2]); acc[0][3] = fmaf(a0.w, b.x, acc[0][3]);
            acc[0][4] = fmaf(a1.x, b.x, acc[0][4]); acc[0][5] = fmaf(a1.y, b.x, acc[0][5]);
            acc[0][6] = fmaf(a1.z, b.x, acc[0][6]); acc[0][7] = fmaf(a1.w, b.x, acc[0][7]);

            acc[1][0] = fmaf(a0.x, b.y, acc[1][0]); acc[1][1] = fmaf(a0.y, b.y, acc[1][1]);
            acc[1][2] = fmaf(a0.z, b.y, acc[1][2]); acc[1][3] = fmaf(a0.w, b.y, acc[1][3]);
            acc[1][4] = fmaf(a1.x, b.y, acc[1][4]); acc[1][5] = fmaf(a1.y, b.y, acc[1][5]);
            acc[1][6] = fmaf(a1.z, b.y, acc[1][6]); acc[1][7] = fmaf(a1.w, b.y, acc[1][7]);
        }
#pragma unroll 8
        for (int k = 16; k < 32; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_gate_off ^ 16]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_up_off ^ 16]);
            const float2 b  = *reinterpret_cast<const float2*>(&Bs[k][n_off ^ (k & 28)]);
            acc[0][0] = fmaf(a0.x, b.x, acc[0][0]); acc[0][1] = fmaf(a0.y, b.x, acc[0][1]);
            acc[0][2] = fmaf(a0.z, b.x, acc[0][2]); acc[0][3] = fmaf(a0.w, b.x, acc[0][3]);
            acc[0][4] = fmaf(a1.x, b.x, acc[0][4]); acc[0][5] = fmaf(a1.y, b.x, acc[0][5]);
            acc[0][6] = fmaf(a1.z, b.x, acc[0][6]); acc[0][7] = fmaf(a1.w, b.x, acc[0][7]);

            acc[1][0] = fmaf(a0.x, b.y, acc[1][0]); acc[1][1] = fmaf(a0.y, b.y, acc[1][1]);
            acc[1][2] = fmaf(a0.z, b.y, acc[1][2]); acc[1][3] = fmaf(a0.w, b.y, acc[1][3]);
            acc[1][4] = fmaf(a1.x, b.y, acc[1][4]); acc[1][5] = fmaf(a1.y, b.y, acc[1][5]);
            acc[1][6] = fmaf(a1.z, b.y, acc[1][6]); acc[1][7] = fmaf(a1.w, b.y, acc[1][7]);
        }

        if (kb + 1 < nb) __syncthreads();
    }

    const int m_base = m0 + m_gate_off;
    const bool m_ok4 = (m_base + 3 < M) && ((M & 3) == 0);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + n_off + j;
        if (n < N) {
            const size_t row_off = (size_t)n * M;
            if (m_ok4) {
                const float4 o = make_float4(
                    (acc[j][0] / (1.0f + expf(-acc[j][0]))) * acc[j][4],
                    (acc[j][1] / (1.0f + expf(-acc[j][1]))) * acc[j][5],
                    (acc[j][2] / (1.0f + expf(-acc[j][2]))) * acc[j][6],
                    (acc[j][3] / (1.0f + expf(-acc[j][3]))) * acc[j][7]);
                *reinterpret_cast<float4*>(out + row_off + m_base) = o;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (m_base + i < M) {
                        const float g = acc[j][i];
                        const float u = acc[j][4 + i];
                        out[row_off + m_base + i] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        }
    }
}

// Small-N (N <= 32) fused Q/K/V GEMM: 128 threads, 4 blk/SMM, 12288 B smem.
template <typename ScaleT>
__global__ void __launch_bounds__(128, 4)
k_gemm_q4_qkv_64x32(const uint32_t* __restrict__ q_qs, const ScaleT* __restrict__ q_sc,
                    const uint32_t* __restrict__ k_qs, const ScaleT* __restrict__ k_sc,
                    const uint32_t* __restrict__ v_qs, const ScaleT* __restrict__ v_sc,
                    const float* __restrict__ x, float* y_q, float* y_k, float* y_v,
                    int Mq, int Mk, int Mv, int bx_q, int bx_k, int N, int K) {
    alignas(16) __shared__ float As[32][64];
    alignas(16) __shared__ float Bs[32][32];
    const int bx = (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const bool is_q = (bx < bx_q);
    const bool is_k = (!is_q) && (bx < bx_q + bx_k);
    const uint32_t* __restrict__ qs     = is_q ? q_qs : (is_k ? k_qs : v_qs);
    const ScaleT*   __restrict__ scales = is_q ? q_sc : (is_k ? k_sc : v_sc);
    float*                       y      = is_q ? y_q  : (is_k ? y_k  : y_v);
    const int                    M_cur  = is_q ? Mq   : (is_k ? Mk   : Mv);
    const int                    m0     = (is_q ? bx : (is_k ? (bx - bx_q) : (bx - bx_q - bx_k))) * 64;
    gemm_q4_64x32_core<false, ScaleT>(As, Bs, qs, scales, x, y, nullptr, M_cur, N, K, m0, by * 32);
}

template <typename ScaleT>
static cudaError_t launch_gemm_q4_f32(const uint32_t* qs, const ScaleT* scales, const float* x, float* y,
                                      const float* resid, int M, int N, int K, cudaStream_t st) {
    if (!qs || !scales || !x || !y ||
        M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 ||
        (reinterpret_cast<uintptr_t>(qs) & 7u) ||
        (reinterpret_cast<uintptr_t>(scales) & (alignof(ScaleT) - 1u)) ||
        (reinterpret_cast<uintptr_t>(x) & 15u) ||
        (reinterpret_cast<uintptr_t>(y) & 15u) ||
        (resid && (reinterpret_cast<uintptr_t>(resid) & 15u)))
        return cudaErrorInvalidValue;
    if (N <= 32) {
        const dim3 grid((M + 63) / 64, (N + 31) / 32);
        if (resid) k_gemm_q4<32, true, ScaleT><<<grid, 128, 0, st>>>(qs, scales, x, y, resid, M, N, K);
        else       k_gemm_q4<32, false, ScaleT><<<grid, 128, 0, st>>>(qs, scales, x, y, nullptr, M, N, K);
    } else {
        const int grid_1d = ((M + 127) >> 7) * ((N + 63) >> 6);
        const bool aligned = ((M & 127) == 0) && ((N & 63) == 0);
        if (aligned) {
            if (resid) k_gemm_q4_128x64<true, ScaleT, true><<<grid_1d, 256, 0, st>>>(qs, scales, x, y, resid, M, N, K);
            else       k_gemm_q4_128x64<false, ScaleT, true><<<grid_1d, 256, 0, st>>>(qs, scales, x, y, nullptr, M, N, K);
        } else {
            if (resid) k_gemm_q4_128x64<true, ScaleT, false><<<grid_1d, 256, 0, st>>>(qs, scales, x, y, resid, M, N, K);
            else       k_gemm_q4_128x64<false, ScaleT, false><<<grid_1d, 256, 0, st>>>(qs, scales, x, y, nullptr, M, N, K);
        }
    }
    return cudaGetLastError();
}

cudaError_t gemm_q4_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                        const float* resid, int M, int N, int K, cudaStream_t st) {
    return launch_gemm_q4_f32<float>(qs, scales, x, y, resid, M, N, K, st);
}
cudaError_t gemm_q4_f32(const uint32_t* qs, const uint16_t* scales, const float* x, float* y,
                        const float* resid, int M, int N, int K, cudaStream_t st) {
    return launch_gemm_q4_f32<uint16_t>(qs, scales, x, y, resid, M, N, K, st);
}

template <typename ScaleT>
static cudaError_t launch_gemm_q4_gateup_swiglu_f32(const uint32_t* gate_qs, const ScaleT* gate_sc,
                                                    const uint32_t* up_qs, const ScaleT* up_sc,
                                                    const float* x, float* out,
                                                    int M, int N, int K, cudaStream_t st) {
    if (!gate_qs || !gate_sc || !up_qs || !up_sc || !x || !out ||
        M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 ||
        (reinterpret_cast<uintptr_t>(gate_qs) & 7u) ||
        (reinterpret_cast<uintptr_t>(gate_sc) & (alignof(ScaleT) - 1u)) ||
        (reinterpret_cast<uintptr_t>(up_qs) & 7u) ||
        (reinterpret_cast<uintptr_t>(up_sc) & (alignof(ScaleT) - 1u)) ||
        (reinterpret_cast<uintptr_t>(x) & 15u) ||
        (reinterpret_cast<uintptr_t>(out) & 15u))
        return cudaErrorInvalidValue;
    if (N <= 32) {
        const dim3 grid((M + 31) / 32, (N + 31) / 32);
        k_gemm_q4_gateup_swiglu_64x32<ScaleT><<<grid, 128, 0, st>>>(
            gate_qs, gate_sc, up_qs, up_sc, x, out, M, N, K);
    } else {
        const int grid_1d = ((M + 63) >> 6) * ((N + 63) >> 6);
        const bool aligned = ((M & 63) == 0) && ((N & 63) == 0);
        if (aligned) k_gemm_q4_gateup_swiglu_128x64<ScaleT, true><<<grid_1d, 256, 0, st>>>(gate_qs, gate_sc, up_qs, up_sc, x, out, M, N, K);
        else         k_gemm_q4_gateup_swiglu_128x64<ScaleT, false><<<grid_1d, 256, 0, st>>>(gate_qs, gate_sc, up_qs, up_sc, x, out, M, N, K);
    }
    return cudaGetLastError();
}

cudaError_t gemm_q4_gateup_swiglu_f32(const uint32_t* gate_qs, const float* gate_sc,
                                      const uint32_t* up_qs, const float* up_sc,
                                      const float* x, float* out,
                                      int M, int N, int K, cudaStream_t st) {
    return launch_gemm_q4_gateup_swiglu_f32<float>(gate_qs, gate_sc, up_qs, up_sc, x, out, M, N, K, st);
}
cudaError_t gemm_q4_gateup_swiglu_f32(const uint32_t* gate_qs, const uint16_t* gate_sc,
                                      const uint32_t* up_qs, const uint16_t* up_sc,
                                      const float* x, float* out,
                                      int M, int N, int K, cudaStream_t st) {
    return launch_gemm_q4_gateup_swiglu_f32<uint16_t>(gate_qs, gate_sc, up_qs, up_sc, x, out, M, N, K, st);
}

template <typename ScaleT>
static cudaError_t launch_gemm_q4_qkv_f32(const uint32_t* q_qs, const ScaleT* q_sc,
                                          const uint32_t* k_qs, const ScaleT* k_sc,
                                          const uint32_t* v_qs, const ScaleT* v_sc,
                                          const float* x, float* y_q, float* y_k, float* y_v,
                                          int Mq, int Mk, int Mv, int N, int K, cudaStream_t st) {
    if (!q_qs || !q_sc || !k_qs || !k_sc || !v_qs || !v_sc || !x || !y_q || !y_k || !y_v ||
        Mq <= 0 || Mk <= 0 || Mv <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 ||
        (reinterpret_cast<uintptr_t>(q_qs) & 7u) ||
        (reinterpret_cast<uintptr_t>(q_sc) & (alignof(ScaleT) - 1u)) ||
        (reinterpret_cast<uintptr_t>(k_qs) & 7u) ||
        (reinterpret_cast<uintptr_t>(k_sc) & (alignof(ScaleT) - 1u)) ||
        (reinterpret_cast<uintptr_t>(v_qs) & 7u) ||
        (reinterpret_cast<uintptr_t>(v_sc) & (alignof(ScaleT) - 1u)) ||
        (reinterpret_cast<uintptr_t>(x) & 15u) ||
        (reinterpret_cast<uintptr_t>(y_q) & 15u) ||
        (reinterpret_cast<uintptr_t>(y_k) & 15u) ||
        (reinterpret_cast<uintptr_t>(y_v) & 15u))
        return cudaErrorInvalidValue;
    if (N <= 32) {
        const int bx_q = (Mq + 63) / 64;
        const int bx_k = (Mk + 63) / 64;
        const int bx_v = (Mv + 63) / 64;
        const dim3 grid(bx_q + bx_k + bx_v, (N + 31) / 32);
        k_gemm_q4_qkv_64x32<ScaleT><<<grid, 128, 0, st>>>(
            q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, Mv, bx_q, bx_k, N, K);
    } else {
        const int bx_q = (Mq + 127) >> 7;
        const int bx_k = (Mk + 127) >> 7;
        const int bx_v = (Mv + 127) >> 7;
        const int grid_1d = (bx_q + bx_k + bx_v) * ((N + 63) >> 6);
        const bool aligned = ((Mq & 127) == 0) && ((Mk & 127) == 0) && ((Mv & 127) == 0) && ((N & 63) == 0);
        if (aligned) {
            k_gemm_q4_qkv_128x64<ScaleT, true><<<grid_1d, 256, 0, st>>>(
                q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, Mv, bx_q, bx_k, N, K);
        } else {
            k_gemm_q4_qkv_128x64<ScaleT, false><<<grid_1d, 256, 0, st>>>(
                q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, Mv, bx_q, bx_k, N, K);
        }
    }
    return cudaGetLastError();
}

cudaError_t gemm_q4_qkv_f32(const uint32_t* q_qs, const float* q_sc,
                            const uint32_t* k_qs, const float* k_sc,
                            const uint32_t* v_qs, const float* v_sc,
                            const float* x, float* y_q, float* y_k, float* y_v,
                            int Mq, int Mk, int Mv, int N, int K, cudaStream_t st) {
    return launch_gemm_q4_qkv_f32<float>(q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, Mv, N, K, st);
}
cudaError_t gemm_q4_qkv_f32(const uint32_t* q_qs, const uint16_t* q_sc,
                            const uint32_t* k_qs, const uint16_t* k_sc,
                            const uint32_t* v_qs, const uint16_t* v_sc,
                            const float* x, float* y_q, float* y_k, float* y_v,
                            int Mq, int Mk, int Mv, int N, int K, cudaStream_t st) {
    return launch_gemm_q4_qkv_f32<uint16_t>(q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, Mv, N, K, st);
}

void gemm_print_attrs() {
    struct E { const char* n; const void* f; int thr; } e[] = {
        {"gemm_128x64_f32_al",     (const void*)k_gemm_q4_128x64<false, float, true>,          256},
        {"gemm_128x64_f32_un",     (const void*)k_gemm_q4_128x64<false, float, false>,         256},
        {"gemm_128x64_f16_al",     (const void*)k_gemm_q4_128x64<false, uint16_t, true>,       256},
        {"gemm_128x64_f16_un",     (const void*)k_gemm_q4_128x64<false, uint16_t, false>,      256},
        {"gemm_128x64_rs_f32_al",  (const void*)k_gemm_q4_128x64<true, float, true>,           256},
        {"gemm_128x64_rs_f32_un",  (const void*)k_gemm_q4_128x64<true, float, false>,          256},
        {"gemm_128x64_rs_f16_al",  (const void*)k_gemm_q4_128x64<true, uint16_t, true>,        256},
        {"gemm_128x64_rs_f16_un",  (const void*)k_gemm_q4_128x64<true, uint16_t, false>,       256},
        {"gemm_gateup_f32_al",     (const void*)k_gemm_q4_gateup_swiglu_128x64<float, true>,   256},
        {"gemm_gateup_f32_un",     (const void*)k_gemm_q4_gateup_swiglu_128x64<float, false>,  256},
        {"gemm_gateup_f16_al",     (const void*)k_gemm_q4_gateup_swiglu_128x64<uint16_t, true>,256},
        {"gemm_gateup_f16_un",     (const void*)k_gemm_q4_gateup_swiglu_128x64<uint16_t, false>,256},
        {"gemm_qkv_f32_al",        (const void*)k_gemm_q4_qkv_128x64<float, true>,             256},
        {"gemm_qkv_f32_un",        (const void*)k_gemm_q4_qkv_128x64<float, false>,            256},
        {"gemm_qkv_f16_al",        (const void*)k_gemm_q4_qkv_128x64<uint16_t, true>,          256},
        {"gemm_qkv_f16_un",        (const void*)k_gemm_q4_qkv_128x64<uint16_t, false>,         256},
        {"gemm_q4_64x32_f32",      (const void*)k_gemm_q4<32, false, float>,                   128},
        {"gemm_q4_64x32_f16",      (const void*)k_gemm_q4<32, false, uint16_t>,                128},
        {"gemm_gateup_64x32_f32",  (const void*)k_gemm_q4_gateup_swiglu_64x32<float>,          128},
        {"gemm_gateup_64x32_f16",  (const void*)k_gemm_q4_gateup_swiglu_64x32<uint16_t>,       128},
        {"gemm_qkv_64x32_f32",     (const void*)k_gemm_q4_qkv_64x32<float>,                    128},
        {"gemm_qkv_64x32_f16",     (const void*)k_gemm_q4_qkv_64x32<uint16_t>,                 128}};
    for (auto& k : e) {
        cudaFuncAttributes a; cudaFuncGetAttributes(&a, k.f);
        int nblk = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, k.f, k.thr, 0);
        printf("  [attrs] %-22s regs=%3d static_smem=%zu B local(spill)=%zu B -> %d blk/SMM (%d warps)\n",
               k.n, a.numRegs, (size_t)a.sharedSizeBytes, (size_t)a.localSizeBytes, nblk, nblk * (k.thr / 32));
    }
}

int gemm_prefill_max_spill_bytes() {
    const void* fns[] = {
        (const void*)k_gemm_q4_128x64<false, float, true>,
        (const void*)k_gemm_q4_128x64<false, float, false>,
        (const void*)k_gemm_q4_128x64<false, uint16_t, true>,
        (const void*)k_gemm_q4_128x64<false, uint16_t, false>,
        (const void*)k_gemm_q4_128x64<true, float, true>,
        (const void*)k_gemm_q4_128x64<true, float, false>,
        (const void*)k_gemm_q4_128x64<true, uint16_t, true>,
        (const void*)k_gemm_q4_128x64<true, uint16_t, false>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<float, true>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<float, false>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<uint16_t, true>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<uint16_t, false>,
        (const void*)k_gemm_q4_qkv_128x64<float, true>,
        (const void*)k_gemm_q4_qkv_128x64<float, false>,
        (const void*)k_gemm_q4_qkv_128x64<uint16_t, true>,
        (const void*)k_gemm_q4_qkv_128x64<uint16_t, false>,
        (const void*)k_gemm_q4<32, false, float>,
        (const void*)k_gemm_q4<32, false, uint16_t>,
        (const void*)k_gemm_q4<32, true, float>,
        (const void*)k_gemm_q4<32, true, uint16_t>,
        (const void*)k_gemm_q4_gateup_swiglu_64x32<float>,
        (const void*)k_gemm_q4_gateup_swiglu_64x32<uint16_t>,
        (const void*)k_gemm_q4_qkv_64x32<float>,
        (const void*)k_gemm_q4_qkv_64x32<uint16_t>,
    };
    size_t max_spill = 0;
    for (const void* fn : fns) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, fn) == cudaSuccess) {
            if ((size_t)a.localSizeBytes > max_spill) max_spill = (size_t)a.localSizeBytes;
        }
    }
    return (int)max_spill;
}

int gemm_prefill_min_blocks_per_smm() {
    const void* fns[] = {
        (const void*)k_gemm_q4_128x64<false, float, true>,
        (const void*)k_gemm_q4_128x64<false, float, false>,
        (const void*)k_gemm_q4_128x64<false, uint16_t, true>,
        (const void*)k_gemm_q4_128x64<false, uint16_t, false>,
        (const void*)k_gemm_q4_128x64<true, float, true>,
        (const void*)k_gemm_q4_128x64<true, float, false>,
        (const void*)k_gemm_q4_128x64<true, uint16_t, true>,
        (const void*)k_gemm_q4_128x64<true, uint16_t, false>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<float, true>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<float, false>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<uint16_t, true>,
        (const void*)k_gemm_q4_gateup_swiglu_128x64<uint16_t, false>,
        (const void*)k_gemm_q4_qkv_128x64<float, true>,
        (const void*)k_gemm_q4_qkv_128x64<float, false>,
        (const void*)k_gemm_q4_qkv_128x64<uint16_t, true>,
        (const void*)k_gemm_q4_qkv_128x64<uint16_t, false>,
    };
    int min_blk = 1000;
    for (const void* fn : fns) {
        int nblk = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, fn, 256, 0) == cudaSuccess) {
            if (nblk < min_blk) min_blk = nblk;
        }
    }
    return (min_blk == 1000) ? 0 : min_blk;
}

// ---- Batched embedding lookup (Q4_S / Q8_S / Q4_S_F16 / Q8_S_F16 / Q8_SP_F16) ----
template <typename ScaleT>
__global__ void k_embed_batched(bool is_q8, const void* qs, const ScaleT* __restrict__ scales,
                                const uint32_t* __restrict__ tokens, float* __restrict__ x, int H, int V) {
    const int c = blockIdx.x;
    const int token = (int)tokens[c];
    const int nb = H >> 5;
    float* xc = x + (size_t)c * H;
    if (token < 0 || (V > 0 && token >= V)) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) xc[i] = 0.f;
        return;
    }
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float s = scale_to_f32(__ldg(&scales[(size_t)token * nb + (i >> 5)]));
        float v;
        if (is_q8) {
            v = (float)static_cast<const int8_t*>(qs)[(size_t)token * H + i];
        } else {
            const uint32_t w = static_cast<const uint32_t*>(qs)[((size_t)token * nb + (i >> 5)) * 4 + ((i & 31) >> 3)];
            v = (float)((int)((w >> ((i & 7) << 2)) & 0xFu) - 8);
        }
        xc[i] = v * s;
    }
}
__global__ void k_embed_batched_q8sp_f16(const uint32_t* __restrict__ hi_qs, const uint32_t* __restrict__ lo_qs,
                                         const uint16_t* __restrict__ scales, const uint32_t* __restrict__ tokens,
                                         float* __restrict__ x, int H, int V) {
    const int c = blockIdx.x;
    const int token = (int)tokens[c];
    const int nb = H >> 5;
    float* xc = x + (size_t)c * H;
    if (token < 0 || (V > 0 && token >= V)) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) xc[i] = 0.f;
        return;
    }
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const size_t blk = (size_t)token * nb + (i >> 5);
        const float s = scale_to_f32(__ldg(&scales[blk]));
        const size_t w_idx = blk * 4 + ((i & 31) >> 3);
        const int shift = (i & 7) << 2;
        const uint32_t hi = (__ldg(&hi_qs[w_idx]) >> shift) & 0xFu;
        const uint32_t lo = (__ldg(&lo_qs[w_idx]) >> shift) & 0xFu;
        xc[i] = (float)((int)((hi << 4) | lo) - 128) * s;
    }
}
cudaError_t embed_lookup_batched(int dtype, const void* qs, const void* scales,
                                 const uint32_t* tokens, float* x, int C, int H, cudaStream_t st, int V) {
    if (!qs || !scales || !tokens || !x || (dtype < 1 || dtype > 5) || C <= 0 || H <= 0 || (H & 31))
        return cudaErrorInvalidValue;
    if (dtype == 5) {
        if (V <= 0) return cudaErrorInvalidValue;
        const uint32_t* hi_qs = static_cast<const uint32_t*>(qs);
        const uint32_t* lo_qs = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(qs) + (size_t)V * (size_t)(H >> 1));
        k_embed_batched_q8sp_f16<<<C, 256, 0, st>>>(hi_qs, lo_qs, static_cast<const uint16_t*>(scales), tokens, x, H, V);
        return cudaGetLastError();
    }
    const bool is_q8  = (dtype == 2 || dtype == 4);
    const bool is_f16 = (dtype == 3 || dtype == 4);
    if (is_f16) k_embed_batched<uint16_t><<<C, 256, 0, st>>>(is_q8, qs, static_cast<const uint16_t*>(scales), tokens, x, H, V);
    else        k_embed_batched<float><<<C, 256, 0, st>>>(is_q8, qs, static_cast<const float*>(scales), tokens, x, H, V);
    return cudaGetLastError();
}

// ---- By-value verify embedding lookup for B <= 4 (0 H2D memcpy) ----
template <typename ScaleT>
__global__ void k_embed_verify(bool is_q8, const void* qs, const ScaleT* __restrict__ scales,
                               uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                               float* __restrict__ x, int H, int V) {
    const int c = blockIdx.x;
    const uint32_t utok = (c == 0) ? t0 : ((c == 1) ? t1 : ((c == 2) ? t2 : t3));
    const int token = (int)utok;
    const int nb = H >> 5;
    float* xc = x + (size_t)c * H;
    if (token < 0 || (V > 0 && token >= V)) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) xc[i] = 0.f;
        return;
    }
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float s = scale_to_f32(__ldg(&scales[(size_t)token * nb + (i >> 5)]));
        float v;
        if (is_q8) {
            v = (float)static_cast<const int8_t*>(qs)[(size_t)token * H + i];
        } else {
            const uint32_t w = static_cast<const uint32_t*>(qs)[((size_t)token * nb + (i >> 5)) * 4 + ((i & 31) >> 3)];
            v = (float)((int)((w >> ((i & 7) << 2)) & 0xFu) - 8);
        }
        xc[i] = v * s;
    }
}
__global__ void k_embed_verify_q8sp_f16(const uint32_t* __restrict__ hi_qs, const uint32_t* __restrict__ lo_qs,
                                        const uint16_t* __restrict__ scales,
                                        uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                        float* __restrict__ x, int H, int V) {
    const int c = blockIdx.x;
    const uint32_t utok = (c == 0) ? t0 : ((c == 1) ? t1 : ((c == 2) ? t2 : t3));
    const int token = (int)utok;
    const int nb = H >> 5;
    float* xc = x + (size_t)c * H;
    if (token < 0 || (V > 0 && token >= V)) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) xc[i] = 0.f;
        return;
    }
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const size_t blk = (size_t)token * nb + (i >> 5);
        const float s = scale_to_f32(__ldg(&scales[blk]));
        const size_t w_idx = blk * 4 + ((i & 31) >> 3);
        const int shift = (i & 7) << 2;
        const uint32_t hi = (__ldg(&hi_qs[w_idx]) >> shift) & 0xFu;
        const uint32_t lo = (__ldg(&lo_qs[w_idx]) >> shift) & 0xFu;
        xc[i] = (float)((int)((hi << 4) | lo) - 128) * s;
    }
}
cudaError_t embed_lookup_verify(int dtype, const void* qs, const void* scales,
                                uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                float* x, int B, int H, cudaStream_t st, int V) {
    if (!qs || !scales || !x || (dtype < 1 || dtype > 5) || B <= 0 || B > 4 || H <= 0 || (H & 31))
        return cudaErrorInvalidValue;
    if (dtype == 5) {
        if (V <= 0) return cudaErrorInvalidValue;
        const uint32_t* hi_qs = static_cast<const uint32_t*>(qs);
        const uint32_t* lo_qs = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(qs) + (size_t)V * (size_t)(H >> 1));
        k_embed_verify_q8sp_f16<<<B, 256, 0, st>>>(hi_qs, lo_qs, static_cast<const uint16_t*>(scales), t0, t1, t2, t3, x, H, V);
        return cudaGetLastError();
    }
    const bool is_q8  = (dtype == 2 || dtype == 4);
    const bool is_f16 = (dtype == 3 || dtype == 4);
    if (is_f16) k_embed_verify<uint16_t><<<B, 256, 0, st>>>(is_q8, qs, static_cast<const uint16_t*>(scales), t0, t1, t2, t3, x, H, V);
    else        k_embed_verify<float><<<B, 256, 0, st>>>(is_q8, qs, static_cast<const float*>(scales), t0, t1, t2, t3, x, H, V);
    return cudaGetLastError();
}

// ---- Batched RoPE cos/sin table (host-precomputed FP64 inv_freq, 0 B spill) ----
__global__ void k_rope_table_batched(int start_pos, const double* __restrict__ inv_freq, int D, int rotary_pairs,
                                     float* __restrict__ cs) {
    const int c = blockIdx.x;
    const int j = threadIdx.x;
    const int half = D >> 1;
    if (j >= half) return;
    float* csc = cs + (size_t)c * D;
    if (j < rotary_pairs) {
        const double a = (double)(start_pos + c) * __ldg(&inv_freq[j]);
        float s, co;
        rope_sincos_f64(a, s, co);
        csc[j]        = co;
        csc[half + j] = s;
    } else {
        csc[j]        = 1.0f;
        csc[half + j] = 0.0f;
    }
}
cudaError_t rope_table_batched(int start_pos, int C, const double* inv_freq, int D, float* cs, cudaStream_t st,
                               int rotary_pairs) {
    if (!inv_freq || !cs || C <= 0 || D <= 0 || D > 256 || (D & 1)) return cudaErrorInvalidValue;
    const int half = D >> 1;
    if (rotary_pairs < 0) rotary_pairs = half;
    if (rotary_pairs > half) return cudaErrorInvalidValue;
    k_rope_table_batched<<<C, half, 0, st>>>(start_pos, inv_freq, D, rotary_pairs, cs);
    return cudaGetLastError();
}

// ---- Batched RMSNorm ----
__global__ void __launch_bounds__(GEMV_THREADS)
k_rmsnorm_batched(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                  int H, float eps) {
    __shared__ float red[GEMV_WARPS];
    const int c = blockIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)c * H);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + (size_t)c * H);
    float ss = 0.f;
    for (int i = threadIdx.x; i < (H >> 2); i += GEMV_THREADS) {
        const float4 v = x4[i];
        ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) t += red[i];
    const float inv = 1.0f / sqrtf(t / (float)H + eps);
    for (int i = threadIdx.x; i < (H >> 2); i += GEMV_THREADS) {
        float4 v = x4[i];
        const float4 g = __ldg(&w4[i]);
        v.x = v.x * inv * g.x; v.y = v.y * inv * g.y; v.z = v.z * inv * g.z; v.w = v.w * inv * g.w;
        o4[i] = v;
    }
}
cudaError_t rmsnorm_batched(const float* x, const float* norm_w, float* out, int C, int H, float eps, cudaStream_t st) {
    if (C <= 0 || (H & 3)) return cudaErrorInvalidValue;
    k_rmsnorm_batched<<<C, GEMV_THREADS, 0, st>>>(x, norm_w, out, H, eps);
    return cudaGetLastError();
}

// ---- Batched per-head QK-RMSNorm + RoPE (in-place on q) + KV write (FP32 or INT8, Zero-Tail + Ring support) ----
template <bool INT8>
__global__ void __launch_bounds__(128)
k_qknorm_rope_kv_batched(float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                         const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ cs,
                         void* kc, float* kc_sc, void* vc, float* vc_sc,
                         int start_pos, int kv_stride, int kv_ring_size, int ring_mask,
                         int nH, int nKV, int rotary_pairs, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int u = blockIdx.x * 4 + warp;
    if (u >= nH + 2 * nKV) return;
    const int c = blockIdx.y;
    const int pos = start_pos + c;
    const int kv_slot = (kv_ring_size > 0) ? ((ring_mask >= 0) ? (pos & ring_mask) : (pos % kv_ring_size)) : pos;
    constexpr int D = 128;

    if (u >= nH + nKV) {
        const int h = u - nH - nKV;
        const float* vp = v + ((size_t)c * nKV + h) * D;
        const size_t slot = (size_t)h * kv_stride + kv_slot;
        if constexpr (INT8) {
            float vals[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) vals[i] = vp[lane + 32 * i];
            write_kv_i8(vals, static_cast<int8_t*>(vc) + slot * D, vc_sc + slot, lane);
        } else {
            float* dst = static_cast<float*>(vc) + slot * D;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = vp[lane + 32 * i];
        }
        return;
    }

    const bool isq = u < nH;
    const float* src = isq ? (q + ((size_t)c * nH + u) * D) : (k + ((size_t)c * nKV + (u - nH)) * D);
    const float* nwt = isq ? qn : kn;
    const float* csc = cs + (size_t)c * D;
    float vv[4]; float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { vv[i] = src[lane + 32 * i]; ss = fmaf(vv[i], vv[i], ss); }
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / (float)D + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) vv[i] = vv[i] * inv * __ldg(&nwt[lane + 32 * i]);
    float o[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = lane + 32 * i;
        if (j < rotary_pairs) {
            const float co = __ldg(&csc[j]), si = __ldg(&csc[64 + j]);
            o[i]     = vv[i] * co - vv[i + 2] * si;
            o[i + 2] = vv[i + 2] * co + vv[i] * si;
        } else {
            o[i]     = vv[i];
            o[i + 2] = vv[i + 2];
        }
    }
    if (isq) {
        float* qdst = q + ((size_t)c * nH + u) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) qdst[lane + 32 * i] = o[i];
    } else {
        const size_t slot = (size_t)(u - nH) * kv_stride + kv_slot;
        if constexpr (INT8) {
            write_kv_i8(o, static_cast<int8_t*>(kc) + slot * D, kc_sc + slot, lane);
        } else {
            float* dst = static_cast<float*>(kc) + slot * D;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = o[i];
        }
    }
}
cudaError_t qknorm_rope_kv_batched(float* q, const float* k, const float* v,
                                   const float* q_norm, const float* k_norm, const float* cs,
                                   float* kc, float* vc,
                                   int start_pos, int C, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                                   int rotary_pairs, int kv_ring_size) {
    if (rotary_pairs < 0) rotary_pairs = 64;
    if (C <= 0 || start_pos < 0 || nH <= 0 || nKV <= 0 || (nH % nKV) != 0 || rotary_pairs > 64 || kv_ring_size < 0)
        return cudaErrorInvalidValue;
    if (kv_ring_size == 0 && (max_seq <= 0 || start_pos + C > max_seq)) return cudaErrorInvalidValue;
    if (kv_ring_size > 0 && C > kv_ring_size) return cudaErrorInvalidValue;
    const int kv_stride = (kv_ring_size > 0) ? kv_ring_size : max_seq;
    const int ring_mask = (kv_ring_size > 0 && (kv_ring_size & (kv_ring_size - 1)) == 0) ? (kv_ring_size - 1) : -1;
    const dim3 grid((nH + 2 * nKV + 3) / 4, C);
    k_qknorm_rope_kv_batched<false><<<grid, 128, 0, st>>>(q, k, v, q_norm, k_norm, cs, kc, nullptr, vc, nullptr,
                                                          start_pos, kv_stride, kv_ring_size, ring_mask,
                                                          nH, nKV, rotary_pairs, eps);
    return cudaGetLastError();
}
cudaError_t qknorm_rope_kv_batched_i8(float* q, const float* k, const float* v,
                                      const float* q_norm, const float* k_norm, const float* cs,
                                      int8_t* kc, float* kc_sc, int8_t* vc, float* vc_sc,
                                      int start_pos, int C, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                                      int rotary_pairs, int kv_ring_size) {
    if (rotary_pairs < 0) rotary_pairs = 64;
    if (C <= 0 || start_pos < 0 || nH <= 0 || nKV <= 0 || (nH % nKV) != 0 || rotary_pairs > 64 || kv_ring_size < 0)
        return cudaErrorInvalidValue;
    if (kv_ring_size == 0 && (max_seq <= 0 || start_pos + C > max_seq)) return cudaErrorInvalidValue;
    if (kv_ring_size > 0 && C > kv_ring_size) return cudaErrorInvalidValue;
    const int kv_stride = (kv_ring_size > 0) ? kv_ring_size : max_seq;
    const int ring_mask = (kv_ring_size > 0 && (kv_ring_size & (kv_ring_size - 1)) == 0) ? (kv_ring_size - 1) : -1;
    const dim3 grid((nH + 2 * nKV + 3) / 4, C);
    k_qknorm_rope_kv_batched<true><<<grid, 128, 0, st>>>(q, k, v, q_norm, k_norm, cs, kc, kc_sc, vc, vc_sc,
                                                         start_pos, kv_stride, kv_ring_size, ring_mask,
                                                         nH, nKV, rotary_pairs, eps);
    return cudaGetLastError();
}

// ---- Batched Causal GQA4-Tiled Prefill Attention (Online-Softmax, D == 128, 8 queries x 4 Q-heads / CTA) ----
// CTA = 8 Queries (1 Warp je Query) x 4 Q-Heads einer KV-Gruppe, 256 Threads.
// Smem: Ks/Vs je 16 Keys x 128 FP32 (16384 B) + Key-Scales (128 B) = 16512 B.
static constexpr int kAttnTK = 16;   // Keys je Smem-Kachel (16*32 float4 = 2 Items je Thread)

template <bool INT8> struct AttnKvRaw        { using T = uint32_t; };
template <>          struct AttnKvRaw<false> { using T = float4;   };

template <bool INT8, bool SWA_RING>
__global__ void __launch_bounds__(256, 2)
k_attention_prefill(const float* __restrict__ q, const void* __restrict__ kc, const float* __restrict__ kc_sc,
                    const void* __restrict__ vc, const float* __restrict__ vc_sc,
                    float* __restrict__ out, const float* __restrict__ attn_gate,
                    int start_pos, int C, int kv_stride,
                    int sliding_window, int kv_ring_size, int ring_mask, int nH, int nKV) {
    using Raw = typename AttnKvRaw<INT8>::T;          // 1 Item = 4 Dims
    constexpr int D  = 128;
    constexpr int TK = kAttnTK;

    alignas(16) __shared__ float4 Ks[TK * 32];
    alignas(16) __shared__ float4 Vs[TK * 32];
    __shared__ float ks_sm[TK];
    __shared__ float vs_sm[TK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int G      = nH / nKV;
    const int groups = (G + 3) >> 2;
    const int kvh    = blockIdx.y / groups;
    const int g0     = (blockIdx.y % groups) * 4;
    const int h_base = kvh * G + g0;

    const int  c0      = blockIdx.x * 8;
    const int  c       = c0 + warp;
    const bool q_valid = c < C;                       // C % 8 != 0: Warp staged mit, rechnet nicht
    const int  len     = start_pos + c + 1;           // kausal: Keys [.., len)
    const auto win_start = [&](int l) {
        return (SWA_RING && sliding_window > 0 && l > sliding_window) ? (l - sliding_window) : 0;
    };
    const int k_mine = win_start(len);
    const int k_lo   = win_start(start_pos + c0 + 1);        // Vereinigung aller Queries der CTA
    const int k_hi   = start_pos + min(c0 + 8, C);

    float4 qv[4];
    float  m[4], l[4], o[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qv[j] = (q_valid && g0 + j < G)
                    ? __ldg(reinterpret_cast<const float4*>(q + ((size_t)c * nH + h_base + j) * D) + lane)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
        m[j] = -INFINITY; l[j] = 0.f;
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    }

    const size_t kv_base = (size_t)kvh * kv_stride;
    const Raw*   kbase   = reinterpret_cast<const Raw*>(kc) + kv_base * 32;
    const Raw*   vbase   = reinterpret_cast<const Raw*>(vc) + kv_base * 32;
    const float  inv_sqrt_d = rsqrtf((float)D);

    Raw   kr[2] = {}, vr[2] = {};
    float sk[2] = {0.f, 0.f}, sv[2] = {0.f, 0.f};

    // Item = key*32 + lane; Thread bearbeitet Item tid und tid+256.
    const auto load_tile = [&](int t0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int item = tid + i * 256;
            const int t = t0 + (item >> 5);
            if (t < k_hi) {                           // nie hinter den letzten gueltigen Key lesen
                const int slot = (SWA_RING && kv_ring_size > 0)
                                     ? ((ring_mask >= 0) ? (t & ring_mask) : (t % kv_ring_size))
                                     : t;
                kr[i] = __ldg(kbase + (size_t)slot * 32 + lane);
                vr[i] = __ldg(vbase + (size_t)slot * 32 + lane);
                if (lane == 0) {
                    if constexpr (INT8) {
                        sk[i] = __ldg(&kc_sc[kv_base + slot]) * inv_sqrt_d;
                        sv[i] = __ldg(&vc_sc[kv_base + slot]);
                    } else {
                        sk[i] = inv_sqrt_d;
                        sv[i] = 1.0f;
                    }
                }
            }
        }
    };
    const auto stage_tile = [&](int t0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int item = tid + i * 256;
            const int key = item >> 5;
            if (t0 + key < k_hi) {
                Ks[item] = attn_kv_f4(kr[i]);         // ganzzahlige Werte, Scale erst nach dem Dot
                Vs[item] = attn_kv_f4(vr[i]);
                if (lane == 0) { ks_sm[key] = sk[i]; vs_sm[key] = sv[i]; }
            }
        }
    };

    load_tile(k_lo);
    for (int t0 = k_lo; t0 < k_hi; t0 += TK) {
        stage_tile(t0);
        __syncthreads();
        if (t0 + TK < k_hi) load_tile(t0 + TK);       // Prefetch in Register

        if (q_valid) {
            const int e0 = max(k_mine - t0, 0);
            const int e1 = min(len - t0, TK);         // <= k_hi - t0
            for (int key = e0; key < e1; ++key) {
                const float4 kk = Ks[key * 32 + lane];
                float d[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    d[j] = fmaf(qv[j].x, kk.x, fmaf(qv[j].y, kk.y, fmaf(qv[j].z, kk.z, qv[j].w * kk.w)));
                attn_warp_sum4(d[0], d[1], d[2], d[3]);

                const float4 vv = Vs[key * 32 + lane];
                const float ks = ks_sm[key];
                const float vs = vs_sm[key];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    online_softmax_step(d[j] * ks, vs, vv.x, vv.y, vv.z, vv.w,
                                        m[j], l[j], o[j][0], o[j][1], o[j][2], o[j][3]);
            }
        }
        __syncthreads();                              // alle fertig gelesen, Kachel frei
    }

    // Epilog: jeder Warp hat seine Query vollstaendig, kein Merge noetig.
    if (q_valid) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (g0 + j < G) {
                const size_t ch = (size_t)c * nH + h_base + j;
                float s = (l[j] > 0.f) ? (1.0f / l[j]) : 0.f;
                if (attn_gate) s *= 1.0f / (1.0f + expf(-__ldg(&attn_gate[ch])));
                reinterpret_cast<float4*>(out + ch * D)[lane] =
                    make_float4(o[j][0] * s, o[j][1] * s, o[j][2] * s, o[j][3] * s);
            }
        }
    }
}

template <bool INT8>
static cudaError_t launch_attention_prefill(const float* q, const void* kc, const float* kc_sc,
                                            const void* vc, const float* vc_sc, float* out,
                                            int start_pos, int C, int max_seq, int nH, int nKV,
                                            cudaStream_t st, int sliding_window, int kv_ring_size,
                                            const float* attn_gate) {
    if (C <= 0 || start_pos < 0 || nKV < 1 || nH < nKV || (nH % nKV) != 0 ||
        sliding_window < 0 || kv_ring_size < 0)
        return cudaErrorInvalidValue;
    if (kv_ring_size == 0) {
        if (max_seq < 1 || start_pos + C > max_seq) return cudaErrorInvalidValue;
    } else {
        if (sliding_window > 0) {
            if (sliding_window + C - 1 > kv_ring_size) return cudaErrorInvalidValue;
        } else {
            if (start_pos + C > kv_ring_size) return cudaErrorInvalidValue;
        }
    }
    const int kv_stride = (kv_ring_size > 0) ? kv_ring_size : max_seq;
    const int groups = ((nH / nKV) + 3) >> 2;
    const dim3 grid((C + 7) / 8, nKV * groups);
    if (sliding_window > 0 || kv_ring_size > 0) {
        const int ring_mask = (kv_ring_size > 0 && (kv_ring_size & (kv_ring_size - 1)) == 0) ? (kv_ring_size - 1) : -1;
        k_attention_prefill<INT8, true><<<grid, 256, 0, st>>>(
            q, kc, kc_sc, vc, vc_sc, out, attn_gate, start_pos, C, kv_stride,
            sliding_window, kv_ring_size, ring_mask, nH, nKV);
    } else {
        k_attention_prefill<INT8, false><<<grid, 256, 0, st>>>(
            q, kc, kc_sc, vc, vc_sc, out, attn_gate, start_pos, C, kv_stride,
            0, 0, -1, nH, nKV);
    }
    return cudaGetLastError();
}

cudaError_t attention_prefill(const float* q, const float* kc, const float* vc, float* out,
                              int start_pos, int C, int max_seq, int nH, int nKV, cudaStream_t st,
                              int sliding_window, int kv_ring_size, const float* attn_gate) {
    return launch_attention_prefill<false>(q, kc, nullptr, vc, nullptr, out,
                                           start_pos, C, max_seq, nH, nKV, st, sliding_window, kv_ring_size,
                                           attn_gate);
}

cudaError_t attention_prefill_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                 const int8_t* vc, const float* vc_sc, float* out,
                                 int start_pos, int C, int max_seq, int nH, int nKV, cudaStream_t st,
                                 int sliding_window, int kv_ring_size, const float* attn_gate) {
    return launch_attention_prefill<true>(q, kc, kc_sc, vc, vc_sc, out,
                                          start_pos, C, max_seq, nH, nKV, st, sliding_window, kv_ring_size,
                                          attn_gate);
}

// ---- Split-K GQA-4:1 Verify Attention for SpecDec B=2..4 (D == 128, INT8 KV, sm_50, 0-spill) ----
// Each block (128 threads = 4 warps) serves 1 KV-head (4 GQA Q-heads) and 1 K-split for ALL B tokens.
// Warp b (0..B-1) owns batch token b x 4 GQA heads (<= 64 regs/thread, 0 B spill); all 4 warps
// cooperatively load & dequant 4 KV tokens into 4 KiB smem so KV DRAM is read once across B=2..4.
template <bool SWA_RING>
__global__ void __launch_bounds__(128, 8)
k_attention_verify_gqa4_i8(const float* __restrict__ q, const int8_t* __restrict__ kc, const float* __restrict__ kc_sc,
                           const int8_t* __restrict__ vc, const float* __restrict__ vc_sc,
                           const float* __restrict__ attn_gate,
                           float* __restrict__ out, float* __restrict__ part_o,
                           float* __restrict__ part_m, float* __restrict__ part_l,
                           int start_pos, int B, int kv_stride,
                           int sliding_window, int kv_ring_size, int ring_mask,
                           int nH, int nKV, int num_splits) {
    constexpr int D = 128;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    (void)nKV;
    if constexpr (!SWA_RING) { (void)sliding_window; (void)kv_ring_size; (void)ring_mask; }

    const int kvh    = blockIdx.x;
    const int h_base = kvh * 4;
    const int split  = blockIdx.y;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;

    const int k_lo    = (SWA_RING && sliding_window > 0 && start_pos + 1 > sliding_window)
                            ? (start_pos + 1 - sliding_window) : 0;
    const int k_hi    = start_pos + B;
    const int k_len   = k_hi - k_lo;
    const int chunk   = (k_len + num_splits - 1) / num_splits;
    const int t_start = k_lo + split * chunk;
    const int t_end   = min(k_hi, t_start + chunk);

    if (t_start >= t_end) {
        if (num_splits > 1 && warp < B && lane < 4) {
            const size_t bh = (size_t)warp * nH + (h_base + lane);
            part_m[bh * num_splits + split] = -INFINITY;
            part_l[bh * num_splits + split] = 0.f;
        }
        return;
    }

    alignas(16) __shared__ float4 Ks[4][32];
    alignas(16) __shared__ float4 Vs[4][32];
    __shared__ float ks_sm[4];
    __shared__ float vs_sm[4];

    const bool active = (warp < B);
    const float inv_sqrt_d_log2 = rsqrtf((float)D) * kLog2E;

    float4 q0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q3 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active) {
        const size_t q_base = ((size_t)warp * nH + h_base) * D;
        q0 = reinterpret_cast<const float4*>(q + q_base + 0 * D)[lane];
        q1 = reinterpret_cast<const float4*>(q + q_base + 1 * D)[lane];
        q2 = reinterpret_cast<const float4*>(q + q_base + 2 * D)[lane];
        q3 = reinterpret_cast<const float4*>(q + q_base + 3 * D)[lane];
    }

    const size_t kv_base = (size_t)kvh * kv_stride;
    const int8_t* kb = kc + kv_base * D;
    const int8_t* vb = vc + kv_base * D;
    const float*  ks_ptr = kc_sc + kv_base;
    const float*  vs_ptr = vc_sc + kv_base;

    const int my_len = start_pos + warp + 1;
    const int my_k_start = (SWA_RING && sliding_window > 0 && my_len > sliding_window)
                               ? (my_len - sliding_window) : 0;

    float m0 = -INFINITY, l0 = 0.f, a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f;
    float m1 = -INFINITY, l1 = 0.f, a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f;
    float m2 = -INFINITY, l2 = 0.f, a2_0 = 0.f, a2_1 = 0.f, a2_2 = 0.f, a2_3 = 0.f;
    float m3 = -INFINITY, l3 = 0.f, a3_0 = 0.f, a3_1 = 0.f, a3_2 = 0.f, a3_3 = 0.f;

    auto load_one = [&](int t_idx, uint32_t& kw_o, uint32_t& vw_o, float& ks_o, float& vs_o) {
        const int slot = (SWA_RING && kv_ring_size > 0)
                             ? ((ring_mask >= 0) ? (t_idx & ring_mask) : (t_idx % kv_ring_size))
                             : t_idx;
        kw_o = __ldg(&reinterpret_cast<const uint32_t*>(kb + (size_t)slot * D)[lane]);
        vw_o = __ldg(&reinterpret_cast<const uint32_t*>(vb + (size_t)slot * D)[lane]);
        if (lane == 0) {
            ks_o = __ldg(&ks_ptr[slot]) * inv_sqrt_d_log2;
            vs_o = __ldg(&vs_ptr[slot]);
        }
    };

    uint32_t kw = 0u, vw = 0u;
    float ks = 0.f, vs = 0.f;
    if (t_start + warp < t_end) load_one(t_start + warp, kw, vw, ks, vs);

    for (int t0 = t_start; t0 < t_end; t0 += 4) {
        if (t0 + warp < t_end) {
            Ks[warp][lane] = attn_kv_f4(kw);
            Vs[warp][lane] = attn_kv_f4(vw);
            if (lane == 0) { ks_sm[warp] = ks; vs_sm[warp] = vs; }
        }
        __syncthreads();

        const int t_next = t0 + 4 + warp;
        if (t_next < t_end) load_one(t_next, kw, vw, ks, vs);

        if (active) {
            const int k_beg = SWA_RING ? max(0, my_k_start - t0) : 0;
            const int k_lim = min(4, min(t_end, my_len) - t0);
            for (int k = k_beg; k < k_lim; ++k) {
                const float4 kf = Ks[k][lane];
                float d0 = fmaf(q0.x, kf.x, fmaf(q0.y, kf.y, fmaf(q0.z, kf.z, q0.w * kf.w)));
                float d1 = fmaf(q1.x, kf.x, fmaf(q1.y, kf.y, fmaf(q1.z, kf.z, q1.w * kf.w)));
                float d2 = fmaf(q2.x, kf.x, fmaf(q2.y, kf.y, fmaf(q2.z, kf.z, q2.w * kf.w)));
                float d3 = fmaf(q3.x, kf.x, fmaf(q3.y, kf.y, fmaf(q3.z, kf.z, q3.w * kf.w)));
                attn_warp_sum4(d0, d1, d2, d3);

                const float4 vf = Vs[k][lane];
                const float ksc = ks_sm[k];
                const float vsc = vs_sm[k];
                online_softmax_step_exp2(d0 * ksc, vsc, vf.x, vf.y, vf.z, vf.w, m0, l0, a0_0, a0_1, a0_2, a0_3);
                online_softmax_step_exp2(d1 * ksc, vsc, vf.x, vf.y, vf.z, vf.w, m1, l1, a1_0, a1_1, a1_2, a1_3);
                online_softmax_step_exp2(d2 * ksc, vsc, vf.x, vf.y, vf.z, vf.w, m2, l2, a2_0, a2_1, a2_2, a2_3);
                online_softmax_step_exp2(d3 * ksc, vsc, vf.x, vf.y, vf.z, vf.w, m3, l3, a3_0, a3_1, a3_2, a3_3);
            }
        }
        __syncthreads();
    }

    if (active) {
        auto store_head = [&](int g, float mg, float lg, float x0, float x1, float x2, float x3) {
            const size_t bh = (size_t)warp * nH + (h_base + g);
            if (num_splits == 1) {
                float s = (lg > 0.f) ? (1.0f / lg) : 0.f;
                if (attn_gate) s *= 1.0f / (1.0f + expf(-__ldg(&attn_gate[bh])));
                reinterpret_cast<float4*>(out + bh * D)[lane] = make_float4(x0 * s, x1 * s, x2 * s, x3 * s);
            } else {
                reinterpret_cast<float4*>(part_o + (bh * num_splits + split) * D)[lane] = make_float4(x0, x1, x2, x3);
                if (lane == 0) {
                    part_m[bh * num_splits + split] = (mg > -INFINITY) ? (mg * kLn2) : -INFINITY;
                    part_l[bh * num_splits + split] = lg;
                }
            }
        };
        store_head(0, m0, l0, a0_0, a0_1, a0_2, a0_3);
        store_head(1, m1, l1, a1_0, a1_1, a1_2, a1_3);
        store_head(2, m2, l2, a2_0, a2_1, a2_2, a2_3);
        store_head(3, m3, l3, a3_0, a3_1, a3_2, a3_3);
    }
}

__global__ void __launch_bounds__(128)
k_attention_combine_verify(const float* __restrict__ part_o, const float* __restrict__ part_m,
                           const float* __restrict__ part_l, const float* __restrict__ attn_gate,
                           float* __restrict__ out, int nH, int num_splits) {
    constexpr int D = 128;
    const size_t bh = (size_t)blockIdx.y * nH + blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = bh * num_splits;
    float mt = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        if (part_l[base + s] > 0.f) mt = fmaxf(mt, part_m[base + s]);
    }
    float lt = 0.f, ot = 0.f;
    if (mt > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = part_l[base + s];
            if (ls > 0.f) {
                const float sc = expf(part_m[base + s] - mt);
                lt += ls * sc;
                ot = fmaf(part_o[(base + s) * D + d], sc, ot);
            }
        }
    }
    float val = (lt > 0.f) ? (ot / lt) : 0.f;
    if (attn_gate) val *= 1.0f / (1.0f + expf(-__ldg(&attn_gate[bh])));
    out[bh * D + d] = val;
}

cudaError_t attention_verify_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                const int8_t* vc, const float* vc_sc, float* out,
                                float* part_o, float* part_m, float* part_l,
                                int start_pos, int B, int max_seq, int nH, int nKV, cudaStream_t st,
                                int sliding_window, int kv_ring_size, const float* attn_gate) {
    if (B < 1 || B > 4 || start_pos < 0 || nKV < 1 || nH != nKV * 4 ||
        sliding_window < 0 || kv_ring_size < 0)
        return cudaErrorInvalidValue;
    if (kv_ring_size == 0) {
        if (max_seq < 1 || start_pos + B > max_seq) return cudaErrorInvalidValue;
    } else {
        if (sliding_window > 0) {
            if (sliding_window + B - 1 > kv_ring_size) return cudaErrorInvalidValue;
        } else {
            if (start_pos + B > kv_ring_size) return cudaErrorInvalidValue;
        }
    }
    const int kv_stride = (kv_ring_size > 0) ? kv_ring_size : max_seq;
    const int k_lo = (sliding_window > 0 && start_pos + 1 > sliding_window) ? (start_pos + 1 - sliding_window) : 0;
    const int k_len = (start_pos + B) - k_lo;
    const int num_splits = attn_choose_splits(k_len);
    const dim3 grid(nKV, num_splits);
    if (sliding_window > 0 || kv_ring_size > 0) {
        const int ring_mask = (kv_ring_size > 0 && (kv_ring_size & (kv_ring_size - 1)) == 0) ? (kv_ring_size - 1) : -1;
        k_attention_verify_gqa4_i8<true><<<grid, 128, 0, st>>>(
            q, kc, kc_sc, vc, vc_sc, attn_gate, out, part_o, part_m, part_l,
            start_pos, B, kv_stride, sliding_window, kv_ring_size, ring_mask, nH, nKV, num_splits);
    } else {
        k_attention_verify_gqa4_i8<false><<<grid, 128, 0, st>>>(
            q, kc, kc_sc, vc, vc_sc, attn_gate, out, part_o, part_m, part_l,
            start_pos, B, kv_stride, 0, 0, -1, nH, nKV, num_splits);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess || num_splits == 1) return e;
    k_attention_combine_verify<<<dim3(nH, B), 128, 0, st>>>(part_o, part_m, part_l, attn_gate, out, nH, num_splits);
    return cudaGetLastError();
}

// ---- Batched in-place SwiGLU: gate[i] = silu(gate[i]) * up[i] ----
__global__ void k_swiglu_batched(float4* __restrict__ gate, const float4* __restrict__ up, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 g = gate[i];
    const float4 u = up[i];
    g.x = (g.x / (1.0f + expf(-g.x))) * u.x;
    g.y = (g.y / (1.0f + expf(-g.y))) * u.y;
    g.z = (g.z / (1.0f + expf(-g.z))) * u.z;
    g.w = (g.w / (1.0f + expf(-g.w))) * u.w;
    gate[i] = g;
}
cudaError_t swiglu_batched(float* gate, const float* up, int n_elems, cudaStream_t st) {
    if (!gate || !up || n_elems <= 0 || (n_elems & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(gate) & 15u) || (reinterpret_cast<uintptr_t>(up) & 15u))
        return cudaErrorInvalidValue;
    const int n4 = n_elems >> 2;
    k_swiglu_batched<<<(n4 + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<float4*>(gate), reinterpret_cast<const float4*>(up), n4);
    return cudaGetLastError();
}

// ===========================================================================================
// v2.0 Phase 2A: LFM3 Hybrid Kernels (sm_50, 0-spill)
// ===========================================================================================

// ---- 1. Gated Short Convolution (k = 7, rolling state [6, D], 1 thread per channel) ----
__global__ void __launch_bounds__(256)
k_short_conv1d_decode(const float* __restrict__ bcx, const float* __restrict__ conv_w,
                      const float* __restrict__ conv_bias, float* __restrict__ conv_state,
                      float* __restrict__ out, int D) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    const size_t D_sz = (size_t)D;
    const float B = __ldg(&bcx[d]);
    const float C = __ldg(&bcx[D_sz + d]);
    const float X = __ldg(&bcx[2 * D_sz + d]);
    const float u = B * X;

    const float s0 = conv_state[0 * D_sz + d];
    const float s1 = conv_state[1 * D_sz + d];
    const float s2 = conv_state[2 * D_sz + d];
    const float s3 = conv_state[3 * D_sz + d];
    const float s4 = conv_state[4 * D_sz + d];
    const float s5 = conv_state[5 * D_sz + d];

    const float* cw = conv_w + (size_t)d * 7;
    float acc = conv_bias ? __ldg(&conv_bias[d]) : 0.f;
    acc = fmaf(__ldg(&cw[0]), s0, acc);
    acc = fmaf(__ldg(&cw[1]), s1, acc);
    acc = fmaf(__ldg(&cw[2]), s2, acc);
    acc = fmaf(__ldg(&cw[3]), s3, acc);
    acc = fmaf(__ldg(&cw[4]), s4, acc);
    acc = fmaf(__ldg(&cw[5]), s5, acc);
    acc = fmaf(__ldg(&cw[6]), u,  acc);

    out[d] = C * acc;
    conv_state[0 * D_sz + d] = s1;
    conv_state[1 * D_sz + d] = s2;
    conv_state[2 * D_sz + d] = s3;
    conv_state[3 * D_sz + d] = s4;
    conv_state[4 * D_sz + d] = s5;
    conv_state[5 * D_sz + d] = u;
}

__global__ void __launch_bounds__(128)
k_short_conv1d_prefill(const float* __restrict__ bcx, const float* __restrict__ conv_w,
                       const float* __restrict__ conv_bias, float* __restrict__ conv_state,
                       float* __restrict__ out, int T, int D) {
    const size_t D_sz = (size_t)D;
    const int stride = gridDim.x * 128;

    for (int d = blockIdx.x * 128 + threadIdx.x; d < D; d += stride) {
        float s0 = conv_state[0 * D_sz + d];
        float s1 = conv_state[1 * D_sz + d];
        float s2 = conv_state[2 * D_sz + d];
        float s3 = conv_state[3 * D_sz + d];
        float s4 = conv_state[4 * D_sz + d];
        float s5 = conv_state[5 * D_sz + d];

        const float* cw = conv_w + (size_t)d * 7;
        const float w0 = __ldg(&cw[0]);
        const float w1 = __ldg(&cw[1]);
        const float w2 = __ldg(&cw[2]);
        const float w3 = __ldg(&cw[3]);
        const float w4 = __ldg(&cw[4]);
        const float w5 = __ldg(&cw[5]);
        const float w6 = __ldg(&cw[6]);
        const float b_val = conv_bias ? __ldg(&conv_bias[d]) : 0.f;

#pragma unroll 4
        for (int t = 0; t < T; ++t) {
            const float* row = bcx + (size_t)t * 3 * D_sz;
            const float B = __ldg(&row[d]);
            const float C = __ldg(&row[D_sz + d]);
            const float X = __ldg(&row[2 * D_sz + d]);
            const float u = B * X;

            float acc = b_val;
            acc = fmaf(w0, s0, acc);
            acc = fmaf(w1, s1, acc);
            acc = fmaf(w2, s2, acc);
            acc = fmaf(w3, s3, acc);
            acc = fmaf(w4, s4, acc);
            acc = fmaf(w5, s5, acc);
            acc = fmaf(w6, u,  acc);

            out[(size_t)t * D_sz + d] = C * acc;
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = u;
        }

        conv_state[0 * D_sz + d] = s0;
        conv_state[1 * D_sz + d] = s1;
        conv_state[2 * D_sz + d] = s2;
        conv_state[3 * D_sz + d] = s3;
        conv_state[4 * D_sz + d] = s4;
        conv_state[5 * D_sz + d] = s5;
    }
}

cudaError_t short_conv1d_decode(const float* bcx, const float* conv_w, const float* conv_bias,
                                float* conv_state, float* out, int D, cudaStream_t st) {
    if (!bcx || !conv_w || !conv_state || !out || D <= 0) return cudaErrorInvalidValue;
    k_short_conv1d_decode<<<(D + 255) / 256, 256, 0, st>>>(bcx, conv_w, conv_bias, conv_state, out, D);
    return cudaGetLastError();
}

cudaError_t short_conv1d_prefill(const float* bcx, const float* conv_w, const float* conv_bias,
                                 float* conv_state, float* out, int T, int D, cudaStream_t st) {
    if (!bcx || !conv_w || !conv_state || !out || T <= 0 || D <= 0) return cudaErrorInvalidValue;
    const int blocks_needed = (D + 127) / 128;
    const int nblk = (blocks_needed < 12) ? blocks_needed : 12;
    k_short_conv1d_prefill<<<nblk, 128, 0, st>>>(bcx, conv_w, conv_bias, conv_state, out, T, D);
    return cudaGetLastError();
}

// ---- 2. Fused Sandwich-Norm + Residual: x[t, d] += rms_norm(op_out[t, :], norm_w, eps)[d] ----
__global__ void __launch_bounds__(GEMV_THREADS)
k_rmsnorm_add_residual(float* x, const float* op_out, const float* __restrict__ w, int H, float eps) {
    __shared__ float red[GEMV_WARPS];
    const int t = blockIdx.x;
    const float4* op4 = reinterpret_cast<const float4*>(op_out + (size_t)t * H);
    const float4* w4  = reinterpret_cast<const float4*>(w);
    float4* x4        = reinterpret_cast<float4*>(x + (size_t)t * H);
    const int h4 = H >> 2;
    float ss = 0.f;
    for (int i = threadIdx.x; i < h4; i += GEMV_THREADS) {
        const float4 v = op4[i];
        ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) tot += red[i];
    const float inv = 1.0f / sqrtf(tot / (float)H + eps);
    for (int i = threadIdx.x; i < h4; i += GEMV_THREADS) {
        const float4 v = op4[i];
        const float4 g = __ldg(&w4[i]);
        float4 r = x4[i];
        r.x = fmaf(v.x * inv, g.x, r.x);
        r.y = fmaf(v.y * inv, g.y, r.y);
        r.z = fmaf(v.z * inv, g.z, r.z);
        r.w = fmaf(v.w * inv, g.w, r.w);
        x4[i] = r;
    }
}

cudaError_t rmsnorm_add_residual(float* x, const float* op_out, const float* norm_w,
                                 int T, int H, float eps, cudaStream_t st) {
    if (!x || !op_out || !norm_w || T <= 0 || H <= 0 || (H & 3) != 0 ||
        (((uintptr_t)x | (uintptr_t)op_out | (uintptr_t)norm_w) & 15u))
        return cudaErrorInvalidValue;
    k_rmsnorm_add_residual<<<T, GEMV_THREADS, 0, st>>>(x, op_out, norm_w, H, eps);
    return cudaGetLastError();
}

// ---- 2b. Fused Sandwich-Norm + Residual + Next-RMSNorm (1 block, 256 threads, H <= 4096) ----
// Computes x += rmsnorm(op_out, post_norm) and xn = rmsnorm(x, next_norm) keeping x in registers.
__global__ void __launch_bounds__(GEMV_THREADS)
k_sandwich_next_norm(float* __restrict__ x, const float* __restrict__ op_out,
                     const float* __restrict__ post_norm, const float* __restrict__ next_norm,
                     float* __restrict__ xn, int H, float eps) {
    __shared__ float red1[GEMV_WARPS];
    __shared__ float red2[GEMV_WARPS];
    const float4* op4   = reinterpret_cast<const float4*>(op_out);
    const float4* post4 = reinterpret_cast<const float4*>(post_norm);
    const float4* next4 = reinterpret_cast<const float4*>(next_norm);
    float4* x4          = reinterpret_cast<float4*>(x);
    float4* xn4         = reinterpret_cast<float4*>(xn);
    const int h4 = H >> 2;

    float4 val[4] = {};
    float ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * GEMV_THREADS;
        if (i < h4) {
            const float4 v = op4[i];
            val[k] = v;
            ss1 = fmaf(v.x, v.x, ss1); ss1 = fmaf(v.y, v.y, ss1);
            ss1 = fmaf(v.z, v.z, ss1); ss1 = fmaf(v.w, v.w, ss1);
        }
    }
    ss1 = warp_sum(ss1);
    if ((threadIdx.x & 31) == 0) red1[threadIdx.x >> 5] = ss1;
    __syncthreads();
    float tot1 = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) tot1 += red1[i];
    const float inv1 = 1.0f / sqrtf(tot1 / (float)H + eps);

    float ss2 = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * GEMV_THREADS;
        if (i < h4) {
            const float4 v  = val[k];
            const float4 g1 = __ldg(&post4[i]);
            float4 r = x4[i];
            r.x = fmaf(v.x * inv1, g1.x, r.x);
            r.y = fmaf(v.y * inv1, g1.y, r.y);
            r.z = fmaf(v.z * inv1, g1.z, r.z);
            r.w = fmaf(v.w * inv1, g1.w, r.w);
            x4[i]  = r;
            val[k] = r;
            ss2 = fmaf(r.x, r.x, ss2); ss2 = fmaf(r.y, r.y, ss2);
            ss2 = fmaf(r.z, r.z, ss2); ss2 = fmaf(r.w, r.w, ss2);
        }
    }
    ss2 = warp_sum(ss2);
    if ((threadIdx.x & 31) == 0) red2[threadIdx.x >> 5] = ss2;
    __syncthreads();
    float tot2 = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) tot2 += red2[i];
    const float inv2 = 1.0f / sqrtf(tot2 / (float)H + eps);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * GEMV_THREADS;
        if (i < h4) {
            const float4 r  = val[k];
            const float4 g2 = __ldg(&next4[i]);
            xn4[i] = make_float4(r.x * inv2 * g2.x, r.y * inv2 * g2.y,
                                 r.z * inv2 * g2.z, r.w * inv2 * g2.w);
        }
    }
}

cudaError_t sandwich_next_norm(float* x, const float* op_out, const float* post_norm,
                               const float* next_norm, float* xn, int H, float eps, cudaStream_t st) {
    if (!x || !op_out || !post_norm || !next_norm || !xn ||
        H <= 0 || H > 4096 || (H & 3) != 0 ||
        (((uintptr_t)x | (uintptr_t)op_out | (uintptr_t)post_norm | (uintptr_t)next_norm | (uintptr_t)xn) & 15u))
        return cudaErrorInvalidValue;
    k_sandwich_next_norm<<<1, GEMV_THREADS, 0, st>>>(x, op_out, post_norm, next_norm, xn, H, eps);
    return cudaGetLastError();
}

// ---- 5. Per-Head Sigmoid Attention Output Gate: attn_out[t, h, :] *= sigmoid(gate_proj[h, :] . x_normed[t, :]) ----
template <int TB>
__global__ void __launch_bounds__(128)
k_attn_gate_mul(const float* __restrict__ gate_proj, const float* __restrict__ x_normed,
                float* __restrict__ attn_out, int T, int nH, int head_dim, int H) {
    __shared__ float red[TB][4];
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * TB;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4* w4 = reinterpret_cast<const float4*>(gate_proj + (size_t)h * H);
    const int h4 = H >> 2;
    float acc[TB];
#pragma unroll
    for (int b = 0; b < TB; ++b) acc[b] = 0.f;

    for (int i = tid; i < h4; i += 128) {
        const float4 w = __ldg(&w4[i]);
#pragma unroll
        for (int b = 0; b < TB; ++b) {
            const int t = t0 + b;
            if (t < T) {
                const float4 x = __ldg(&reinterpret_cast<const float4*>(x_normed + (size_t)t * H)[i]);
                acc[b] = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, acc[b]))));
            }
        }
    }

#pragma unroll
    for (int b = 0; b < TB; ++b) {
        acc[b] = warp_sum(acc[b]);
        if (lane == 0) red[b][warp] = acc[b];
    }
    __syncthreads();

#pragma unroll
    for (int b = 0; b < TB; ++b) {
        const int t = t0 + b;
        if (t < T) {
            const float dot = red[b][0] + red[b][1] + red[b][2] + red[b][3];
            const float g = 1.0f / (1.0f + expf(-dot));
            float* dst = attn_out + ((size_t)t * nH + h) * head_dim;
            for (int d = tid; d < head_dim; d += 128) {
                dst[d] *= g;
            }
        }
    }
}

cudaError_t attn_gate_mul_decode(const float* gate_proj, const float* x_normed, float* attn_out,
                                 int nH, int head_dim, int H, cudaStream_t st) {
    if (!gate_proj || !x_normed || !attn_out || nH <= 0 || head_dim <= 0 || H <= 0 || (H & 3) != 0 ||
        (((uintptr_t)gate_proj | (uintptr_t)x_normed) & 15u))
        return cudaErrorInvalidValue;
    k_attn_gate_mul<1><<<dim3(nH, 1), 128, 0, st>>>(gate_proj, x_normed, attn_out, 1, nH, head_dim, H);
    return cudaGetLastError();
}

cudaError_t attn_gate_mul_prefill(const float* gate_proj, const float* x_normed, float* attn_out,
                                  int T, int nH, int head_dim, int H, cudaStream_t st) {
    if (!gate_proj || !x_normed || !attn_out || T <= 0 || nH <= 0 || head_dim <= 0 || H <= 0 || (H & 3) != 0 ||
        (((uintptr_t)gate_proj | (uintptr_t)x_normed) & 15u))
        return cudaErrorInvalidValue;
    k_attn_gate_mul<4><<<dim3(nH, (T + 3) / 4), 128, 0, st>>>(gate_proj, x_normed, attn_out, T, nH, head_dim, H);
    return cudaGetLastError();
}

void lfm3_print_attrs() {
    struct E { const char* n; const void* f; } e[] = {
        {"short_conv1d_dec",    (const void*)k_short_conv1d_decode},
        {"short_conv1d_pre",    (const void*)k_short_conv1d_prefill},
        {"rmsnorm_add_resid",   (const void*)k_rmsnorm_add_residual},
        {"sandwich_next_norm",  (const void*)k_sandwich_next_norm},
        {"rope_table",          (const void*)k_rope_table},
        {"rope_table_batched",  (const void*)k_rope_table_batched},
        {"qknorm_kv_f32",       (const void*)k_qknorm_rope_kv<false>},
        {"qknorm_kv_i8",        (const void*)k_qknorm_rope_kv<true>},
        {"qknorm_kv_bat_f32",   (const void*)k_qknorm_rope_kv_batched<false>},
        {"qknorm_kv_bat_i8",    (const void*)k_qknorm_rope_kv_batched<true>},
        {"qkv_nonorm_gate_f16", (const void*)k_qkv_fused<uint16_t, false, true>},
        {"attn_dec_f32_full",   (const void*)k_attention_splitk<false, false>},
        {"attn_dec_f32_ring",   (const void*)k_attention_splitk<false, true>},
        {"attn_dec_i8_full",    (const void*)k_attention_splitk<true, false>},
        {"attn_dec_i8_ring",    (const void*)k_attention_splitk<true, true>},
        {"attn_gqa4_f32_full",  (const void*)k_attention_splitk_gqa4<false, false>},
        {"attn_gqa4_f32_ring",  (const void*)k_attention_splitk_gqa4<false, true>},
        {"attn_gqa4_i8_full",   (const void*)k_attention_splitk_gqa4<true, false>},
        {"attn_gqa4_i8_ring",   (const void*)k_attention_splitk_gqa4<true, true>},
        {"attn_combine",        (const void*)k_attention_combine},
        {"attn_pre_f32_full",   (const void*)k_attention_prefill<false, false>},
        {"attn_pre_f32_swa",    (const void*)k_attention_prefill<false, true>},
        {"attn_pre_i8_full",    (const void*)k_attention_prefill<true, false>},
        {"attn_pre_i8_swa",     (const void*)k_attention_prefill<true, true>},
        {"attn_ver_i8_full",    (const void*)k_attention_verify_gqa4_i8<false>},
        {"attn_ver_i8_swa",     (const void*)k_attention_verify_gqa4_i8<true>},
        {"attn_combine_ver",    (const void*)k_attention_combine_verify},
        {"attn_gate_dec",       (const void*)k_attn_gate_mul<1>},
        {"attn_gate_pre",       (const void*)k_attn_gate_mul<4>},
    };
    for (auto& k : e) {
        cudaFuncAttributes a; cudaFuncGetAttributes(&a, k.f);
        printf("  [attrs] %-20s regs=%2d static_smem=%5zu B local(spill)=%zu B\n",
               k.n, a.numRegs, (size_t)a.sharedSizeBytes, (size_t)a.localSizeBytes);
    }
}

int attn_qkv_max_spill_bytes() {
    const void* fns[] = {
        (const void*)k_qkv_fused<float, false, false>,
        (const void*)k_qkv_fused<float, false, true>,
        (const void*)k_qkv_fused<float, true, false>,
        (const void*)k_qkv_fused<float, true, true>,
        (const void*)k_qkv_fused<uint16_t, false, false>,
        (const void*)k_qkv_fused<uint16_t, false, true>,
        (const void*)k_qkv_fused<uint16_t, true, false>,
        (const void*)k_qkv_fused<uint16_t, true, true>,
        (const void*)k_attention_splitk<false, false>,
        (const void*)k_attention_splitk<false, true>,
        (const void*)k_attention_splitk<true, false>,
        (const void*)k_attention_splitk<true, true>,
        (const void*)k_attention_splitk_gqa4<false, false>,
        (const void*)k_attention_splitk_gqa4<false, true>,
        (const void*)k_attention_splitk_gqa4<true, false>,
        (const void*)k_attention_splitk_gqa4<true, true>,
        (const void*)k_attention_combine,
        (const void*)k_attention_prefill<false, false>,
        (const void*)k_attention_prefill<false, true>,
        (const void*)k_attention_prefill<true, false>,
        (const void*)k_attention_prefill<true, true>,
        (const void*)k_attention_verify_gqa4_i8<false>,
        (const void*)k_attention_verify_gqa4_i8<true>,
        (const void*)k_attention_combine_verify,
    };
    size_t max_spill = 0;
    for (const void* fn : fns) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, fn) == cudaSuccess) {
            if ((size_t)a.localSizeBytes > max_spill) max_spill = (size_t)a.localSizeBytes;
        }
    }
    return (int)max_spill;
}

// ===========================================================================================
// v3.0 Step 0b: Multi-Vector SpecDec Verification Gate (R = 4 rows/warp, B = 2, 3, 4, sm_50, 0-spill)
// ===========================================================================================

// Zero-Shift 4-Exponent 4-nibble dot sharing B float4 X-loads (LDS.128) across R rows.
template <int R, int B>
__device__ __forceinline__ void dot4_q4_lo_r_multi(const uint32_t (&w16)[R], const float4* xp,
                                                   float (&d)[R][B]) {
    float4 xv[B];
#pragma unroll
    for (int v = 0; v < B; ++v) xv[v] = xp[v * 8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t wr = w16[r];
        const float w0 = __uint_as_float((wr & 0x000Fu) | 0x4B000000u) - 8388616.0f; // 2^23 + 8
        const float w1 = __uint_as_float((wr & 0x00F0u) | 0x49000000u) -  524296.0f; // 2^19 + 8
        const float w2 = __uint_as_float((wr & 0x0F00u) | 0x47000000u) -   32776.0f; // 2^15 + 8
        const float w3 = __uint_as_float((wr & 0xF000u) | 0x45000000u) -    2056.0f; // 2^11 + 8
#pragma unroll
        for (int v = 0; v < B; ++v) {
            float a = d[r][v];
            a = fmaf(w0, xv[v].x, a);
            a = fmaf(w1, xv[v].y, a);
            a = fmaf(w2, xv[v].z, a);
            a = fmaf(w3, xv[v].w, a);
            d[r][v] = a;
        }
    }
}

template <int R, int B>
__device__ __forceinline__ void block_dot_q4_r_multi(const uint4 (&q)[R], const float4* xb4,
                                                     int sw, float (&d)[R][B]) {
    uint32_t w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].x;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (0 ^ sw), d);
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].x >> 16;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (1 ^ sw), d);
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].y;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (2 ^ sw), d);
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].y >> 16;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (3 ^ sw), d);
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].z;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (4 ^ sw), d);
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].z >> 16;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (5 ^ sw), d);
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].w;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (6 ^ sw), d);
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = q[r].w >> 16;
    dot4_q4_lo_r_multi<R, B>(w, xb4 + (7 ^ sw), d);
}

// Conflict-free interleaved segment staging: xs4[((lb * B + v) << 3) | (j ^ (lb & 7))]
// Zero padding (exact B * seg_k * 4 B), zero bank conflicts on STS.128 and LDS.128.
template <int B>
__device__ __forceinline__ void stage_x_multi_seg(float4* xs4, const float* __restrict__ x,
                                                  int K, int seg_k0, int seg_k) {
    const int seg_f4 = seg_k >> 2;
#pragma unroll
    for (int v = 0; v < B; ++v) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)v * K + seg_k0);
        for (int i = threadIdx.x; i < seg_f4; i += GEMV_THREADS) {
            const int lb = i >> 3;
            const int j  = i & 7;
            xs4[((lb * B + v) << 3) | (j ^ (lb & 7))] = __ldg(&x4[i]);
        }
    }
}

// Task 1: Multi-vector K-segmented Q4 GEMV (no atomics, 0 B static smem, R rows/warp).
template <int R, int B, typename ScaleT, int MIN_BLK>
__global__ void __launch_bounds__(GEMV_THREADS, MIN_BLK)
k_gemv_q4_multi(const uint4* __restrict__ qs, const ScaleT* __restrict__ scales,
                const float* __restrict__ x, float* __restrict__ y,
                int M, int K, int k_seg) {
    extern __shared__ float4 smem_f4[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sw   = lane & 7;
    const int nb   = K >> 5;
    const int num_tiles = (M + GEMV_WARPS * R - 1) / (GEMV_WARPS * R);

#pragma unroll 1
    for (int seg_k0 = 0; seg_k0 < K; seg_k0 += k_seg) {
        const int seg_k  = (seg_k0 + k_seg <= K) ? k_seg : (K - seg_k0);
        const int seg_b0 = seg_k0 >> 5;
        const int seg_nb = seg_k >> 5;
        stage_x_multi_seg<B>(smem_f4, x, K, seg_k0, seg_k);
        __syncthreads();

#pragma unroll 1
        for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
            const int row0 = (tile * GEMV_WARPS + warp) * R;
            if (row0 >= M) break; // keep all warps participating in inter-segment __syncthreads()
            const uint4*  __restrict__ qr0 = qs + (size_t)row0 * nb + seg_b0;
            const ScaleT* __restrict__ sr0 = scales + (size_t)row0 * nb + seg_b0;
            int dr[R];
            dr[0] = 0;
#pragma unroll
            for (int r = 1; r < R; ++r) dr[r] = (row0 + r < M) ? (r * nb) : 0;

            float acc[R][B];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) acc[r][v] = 0.f;
            }

#pragma unroll 1
            for (int lb = lane; lb < seg_nb; lb += 32) {
                uint4 q[R];
                ScaleT sc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    q[r]  = __ldg(&qr0[lb + dr[r]]);
                    sc[r] = __ldg(&sr0[lb + dr[r]]);
                }
                float d[R][B];
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int v = 0; v < B; ++v) d[r][v] = 0.f;
                }
                block_dot_q4_r_multi<R, B>(q, smem_f4 + ((lb * B) << 3), sw, d);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float s = scale_to_f32(sc[r]);
#pragma unroll
                    for (int v = 0; v < B; ++v) acc[r][v] = fmaf(s, d[r][v], acc[r][v]);
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) {
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                        acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
                }
            }
            if (lane == 0) {
                if (seg_k0 == 0) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (row0 + r < M) {
#pragma unroll
                            for (int v = 0; v < B; ++v) y[(size_t)v * M + row0 + r] = acc[r][v];
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (row0 + r < M) {
#pragma unroll
                            for (int v = 0; v < B; ++v) y[(size_t)v * M + row0 + r] += acc[r][v];
                        }
                    }
                }
            }
        }
        if (seg_k0 + k_seg < K) __syncthreads();
    }
}

static int default_gemv_multi_kseg(int B, int K) {
    // A/B tuned on Quadro K620 (sm_50) with R=4:
    // - K <= 2048: single segment (k_seg = K) avoids a second segment pass and += RMW.
    // - K > 2048 (down_proj K=7680): k_seg=2048 (0.517/0.615ms) beats 1920 (0.522/0.621ms) and 1024 (0.634/0.757ms).
    if (K <= 2048 && (size_t)B * (size_t)K * sizeof(float) <= 32768u) return K;
    const int base = 2048;
    return (K < base) ? K : base;
}

template <int B, typename ScaleT>
static cudaError_t dispatch_gemv_q4_multi(const uint4* qs4, const ScaleT* sc, const float* x, float* y,
                                          int M, int K, int k_seg, cudaStream_t st) {
    const size_t smem = (size_t)B * (size_t)k_seg * sizeof(float);
    if (smem <= 16384u) {
        const int num_tiles = (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);
        const int grid = (num_tiles < kGemvPersistGridSmallK) ? num_tiles : kGemvPersistGridSmallK;
        k_gemv_q4_multi<2, B, ScaleT, 4><<<grid, GEMV_THREADS, smem, st>>>(qs4, sc, x, y, M, K, k_seg);
        return cudaGetLastError();
    }
    const int num_tiles = (M + GEMV_WARPS * 4 - 1) / (GEMV_WARPS * 4);
    const int grid = (num_tiles < kGemvPersistGridLargeK) ? num_tiles : kGemvPersistGridLargeK;
    k_gemv_q4_multi<4, B, ScaleT, 2><<<grid, GEMV_THREADS, smem, st>>>(qs4, sc, x, y, M, K, k_seg);
    return cudaGetLastError();
}

template <typename ScaleT>
static cudaError_t launch_gemv_q4_multi(const uint32_t* qs, const ScaleT* sc, const float* x, float* y,
                                        int M, int K, int B, cudaStream_t st, int k_seg_override) {
    if (M <= 0 || K <= 0 || (K & 31) != 0 || B < 2 || B > 4 || (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    int k_seg = (k_seg_override > 0) ? k_seg_override : default_gemv_multi_kseg(B, K);
    if ((k_seg & 31) != 0 || (size_t)B * (size_t)k_seg * sizeof(float) > 32768u)
        return cudaErrorInvalidValue;
    if (k_seg > K) k_seg = K;
    const uint4* qs4 = reinterpret_cast<const uint4*>(qs);
    if (B == 2) return dispatch_gemv_q4_multi<2, ScaleT>(qs4, sc, x, y, M, K, k_seg, st);
    if (B == 3) return dispatch_gemv_q4_multi<3, ScaleT>(qs4, sc, x, y, M, K, k_seg, st);
    return dispatch_gemv_q4_multi<4, ScaleT>(qs4, sc, x, y, M, K, k_seg, st);
}

cudaError_t gemv_q4_multi_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                              int M, int K, int B, cudaStream_t st, int k_seg_override) {
    return launch_gemv_q4_multi<float>(qs, scales, x, y, M, K, B, st, k_seg_override);
}
cudaError_t gemv_q4_multi_f32(const uint32_t* qs, const uint16_t* scales, const float* x, float* y,
                              int M, int K, int B, cudaStream_t st, int k_seg_override) {
    return launch_gemv_q4_multi<uint16_t>(qs, scales, x, y, M, K, B, st, k_seg_override);
}

// Task 2: Fused 2-stream multi-vector gate/up + SwiGLU (1-segment, R rows/warp, 0 B static smem).
template <int R, int B, typename ScaleT, int MIN_BLK>
__global__ void __launch_bounds__(GEMV_THREADS, MIN_BLK)
k_gateup_swiglu_multi(const uint4* __restrict__ gq, const ScaleT* __restrict__ gs,
                      const uint4* __restrict__ uq, const ScaleT* __restrict__ us,
                      const float* __restrict__ x, float* __restrict__ out,
                      int M, int K) {
    extern __shared__ float4 smem_f4[];
    stage_x_multi_seg<B>(smem_f4, x, K, 0, K);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sw   = lane & 7;
    const int nb   = K >> 5;
    const int num_tiles = (M + GEMV_WARPS * R - 1) / (GEMV_WARPS * R);

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int row0 = (tile * GEMV_WARPS + warp) * R;
        if (row0 >= M) break;
        const size_t r_off = (size_t)row0 * nb;
        int dr[R];
        dr[0] = 0;
#pragma unroll
        for (int r = 1; r < R; ++r) dr[r] = (row0 + r < M) ? (r * nb) : 0;

        float g[R][B];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) g[r][v] = 0.f;
        }
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            uint4 q[R];
            ScaleT sc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q[r]  = __ldg(&gq[r_off + b + dr[r]]);
                sc[r] = __ldg(&gs[r_off + b + dr[r]]);
            }
            float d[R][B];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) d[r][v] = 0.f;
            }
            block_dot_q4_r_multi<R, B>(q, smem_f4 + ((b * B) << 3), sw, d);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = scale_to_f32(sc[r]);
#pragma unroll
                for (int v = 0; v < B; ++v) g[r][v] = fmaf(s, d[r][v], g[r][v]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    g[r][v] += __shfl_down_sync(0xffffffffu, g[r][v], o);
            }
        }

        float u[R][B];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) u[r][v] = 0.f;
        }
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            uint4 q[R];
            ScaleT sc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q[r]  = __ldg(&uq[r_off + b + dr[r]]);
                sc[r] = __ldg(&us[r_off + b + dr[r]]);
            }
            float d[R][B];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) d[r][v] = 0.f;
            }
            block_dot_q4_r_multi<R, B>(q, smem_f4 + ((b * B) << 3), sw, d);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = scale_to_f32(sc[r]);
#pragma unroll
                for (int v = 0; v < B; ++v) u[r][v] = fmaf(s, d[r][v], u[r][v]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    u[r][v] += __shfl_down_sync(0xffffffffu, u[r][v], o);
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r < M) {
#pragma unroll
                    for (int v = 0; v < B; ++v) {
                        const float gv = g[r][v];
                        out[(size_t)v * M + row0 + r] = (gv / (1.0f + expf(-gv))) * u[r][v];
                    }
                }
            }
        }
    }
}

template <int B, typename ScaleT>
static cudaError_t dispatch_gateup_swiglu_multi(const uint4* gq4, const ScaleT* gs,
                                                const uint4* uq4, const ScaleT* us,
                                                const float* x, float* out,
                                                int M, int K, cudaStream_t st) {
    const size_t smem = (size_t)B * (size_t)K * sizeof(float);
    if constexpr (B == 2) {
        if (smem <= 16384u) {
            const int num_tiles = (M + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);
            const int grid = (num_tiles < kGemvPersistGridSmallK) ? num_tiles : kGemvPersistGridSmallK;
            k_gateup_swiglu_multi<2, B, ScaleT, 4><<<grid, GEMV_THREADS, smem, st>>>(gq4, gs, uq4, us, x, out, M, K);
            return cudaGetLastError();
        }
    }
    const int num_tiles = (M + GEMV_WARPS * 4 - 1) / (GEMV_WARPS * 4);
    const int grid = (num_tiles < kGemvPersistGridLargeK) ? num_tiles : kGemvPersistGridLargeK;
    k_gateup_swiglu_multi<4, B, ScaleT, 2><<<grid, GEMV_THREADS, smem, st>>>(gq4, gs, uq4, us, x, out, M, K);
    return cudaGetLastError();
}

template <typename ScaleT>
static cudaError_t launch_gateup_swiglu_q4_multi(const uint32_t* gq, const ScaleT* gs,
                                                 const uint32_t* uq, const ScaleT* us,
                                                 const float* x, float* out,
                                                 int M, int K, int B, cudaStream_t st) {
    if (M <= 0 || K <= 0 || (K & 31) != 0 || B < 2 || B > 4 || (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    if ((size_t)B * (size_t)K * sizeof(float) > 32768u)
        return cudaErrorInvalidValue;
    const uint4* gq4 = reinterpret_cast<const uint4*>(gq);
    const uint4* uq4 = reinterpret_cast<const uint4*>(uq);
    if (B == 2) return dispatch_gateup_swiglu_multi<2, ScaleT>(gq4, gs, uq4, us, x, out, M, K, st);
    if (B == 3) return dispatch_gateup_swiglu_multi<3, ScaleT>(gq4, gs, uq4, us, x, out, M, K, st);
    return dispatch_gateup_swiglu_multi<4, ScaleT>(gq4, gs, uq4, us, x, out, M, K, st);
}

cudaError_t gateup_swiglu_q4_multi(const uint32_t* gq, const float* gs, const uint32_t* uq, const float* us,
                                   const float* x, float* out, int M, int K, int B, cudaStream_t st) {
    return launch_gateup_swiglu_q4_multi<float>(gq, gs, uq, us, x, out, M, K, B, st);
}
cudaError_t gateup_swiglu_q4_multi(const uint32_t* gq, const uint16_t* gs, const uint32_t* uq, const uint16_t* us,
                                   const float* x, float* out, int M, int K, int B, cudaStream_t st) {
    return launch_gateup_swiglu_q4_multi<uint16_t>(gq, gs, uq, us, x, out, M, K, B, st);
}

// Fused multi-vector Q/K/V (+ optional attention gate raw dot product for attention_prefill).
template <int R, int B, typename ScaleT, int MIN_BLK, bool HAS_GATE>
__global__ void __launch_bounds__(GEMV_THREADS, MIN_BLK)
k_qkv_fused_multi(const uint4* __restrict__ q_qs, const ScaleT* __restrict__ q_sc,
                  const uint4* __restrict__ k_qs, const ScaleT* __restrict__ k_sc,
                  const uint4* __restrict__ v_qs, const ScaleT* __restrict__ v_sc,
                  const float* __restrict__ x,
                  float* __restrict__ y_q, float* __restrict__ y_k, float* __restrict__ y_v,
                  int Mq, int Mk, int K,
                  const float* __restrict__ gate_proj, float* __restrict__ gate_out, int n_gate) {
    extern __shared__ float4 smem_f4[];
    stage_x_multi_seg<B>(smem_f4, x, K, 0, K);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sw   = lane & 7;
    const int nb   = K >> 5;
    const int total_rows = Mq + 2 * Mk;
    const int num_tiles  = (total_rows + GEMV_WARPS * R - 1) / (GEMV_WARPS * R);

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int row0 = (tile * GEMV_WARPS + warp) * R;
        if (row0 >= total_rows) break;
        const int m = (row0 < Mq) ? 0 : ((row0 < Mq + Mk) ? 1 : 2);
        const int base = (m == 0) ? 0 : ((m == 1) ? Mq : (Mq + Mk));
        const int local_row0 = row0 - base;
        const uint4*  __restrict__ m_qs = (m == 0) ? q_qs : ((m == 1) ? k_qs : v_qs);
        const ScaleT* __restrict__ m_sc = (m == 0) ? q_sc : ((m == 1) ? k_sc : v_sc);
        const uint4*  __restrict__ qr0  = m_qs + (size_t)local_row0 * nb;
        const ScaleT* __restrict__ sr0  = m_sc + (size_t)local_row0 * nb;

        float acc[R][B];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) acc[r][v] = 0.f;
        }
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            uint4 q[R];
            ScaleT sc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q[r]  = __ldg(&qr0[b + r * nb]);
                sc[r] = __ldg(&sr0[b + r * nb]);
            }
            float d[R][B];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) d[r][v] = 0.f;
            }
            block_dot_q4_r_multi<R, B>(q, smem_f4 + ((b * B) << 3), sw, d);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = scale_to_f32(sc[r]);
#pragma unroll
                for (int v = 0; v < B; ++v) acc[r][v] = fmaf(s, d[r][v], acc[r][v]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
            }
        }
        if (lane == 0) {
            float* __restrict__ dst = (m == 0) ? y_q : ((m == 1) ? y_k : y_v);
            const int stride = (m == 0) ? Mq : Mk;
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) dst[(size_t)v * stride + local_row0 + r] = acc[r][v];
            }
        }
    }

    if constexpr (HAS_GATE) {
        const int k4 = K >> 2;
        const int gw = warp * (int)gridDim.x + (int)blockIdx.x;
        const int g_stride = (int)gridDim.x * GEMV_WARPS;
#pragma unroll 1
        for (int h = gw; h < n_gate; h += g_stride) {
            const float4* __restrict__ grow = reinterpret_cast<const float4*>(gate_proj + (size_t)h * K);
            float gacc[B];
#pragma unroll
            for (int v = 0; v < B; ++v) gacc[v] = 0.f;
#pragma unroll 1
            for (int i = lane; i < k4; i += 32) {
                const float4 gw4 = __ldg(&grow[i]);
                const int lb = i >> 3;
                const int sw_j = (i & 7) ^ (lb & 7);
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4 xv4 = smem_f4[((lb * B + v) << 3) | sw_j];
                    gacc[v] = fmaf(gw4.x, xv4.x, fmaf(gw4.y, xv4.y, fmaf(gw4.z, xv4.z, fmaf(gw4.w, xv4.w, gacc[v]))));
                }
            }
#pragma unroll
            for (int v = 0; v < B; ++v) {
                gacc[v] = warp_sum(gacc[v]);
                if (lane == 0) gate_out[(size_t)v * n_gate + h] = gacc[v];
            }
        }
    } else {
        (void)gate_proj; (void)gate_out; (void)n_gate;
    }
}

template <int B, typename ScaleT>
static cudaError_t dispatch_qkv_fused_multi(const uint4* q_qs, const ScaleT* q_sc,
                                            const uint4* k_qs, const ScaleT* k_sc,
                                            const uint4* v_qs, const ScaleT* v_sc,
                                            const float* x, float* y_q, float* y_k, float* y_v,
                                            int Mq, int Mk, int K, cudaStream_t st,
                                            const float* gate_proj, float* gate_out, int n_gate, bool has_gate) {
    const size_t smem = (size_t)B * (size_t)K * sizeof(float);
    const int total_rows = Mq + 2 * Mk;
    if (smem <= 16384u) {
        const int num_tiles = (total_rows + GEMV_WARPS * 2 - 1) / (GEMV_WARPS * 2);
        const int grid = (num_tiles < kGemvPersistGridSmallK) ? num_tiles : kGemvPersistGridSmallK;
        if (has_gate)
            k_qkv_fused_multi<2, B, ScaleT, 4, true><<<grid, GEMV_THREADS, smem, st>>>(
                q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, K, gate_proj, gate_out, n_gate);
        else
            k_qkv_fused_multi<2, B, ScaleT, 4, false><<<grid, GEMV_THREADS, smem, st>>>(
                q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, K, nullptr, nullptr, 0);
        return cudaGetLastError();
    }
    const int num_tiles = (total_rows + GEMV_WARPS * 4 - 1) / (GEMV_WARPS * 4);
    const int grid = (num_tiles < kGemvPersistGridLargeK) ? num_tiles : kGemvPersistGridLargeK;
    if (has_gate)
        k_qkv_fused_multi<4, B, ScaleT, 2, true><<<grid, GEMV_THREADS, smem, st>>>(
            q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, K, gate_proj, gate_out, n_gate);
    else
        k_qkv_fused_multi<4, B, ScaleT, 2, false><<<grid, GEMV_THREADS, smem, st>>>(
            q_qs, q_sc, k_qs, k_sc, v_qs, v_sc, x, y_q, y_k, y_v, Mq, Mk, K, nullptr, nullptr, 0);
    return cudaGetLastError();
}

template <typename ScaleT>
static cudaError_t launch_qkv_fused_q4_multi(const uint32_t* const qs[3], const ScaleT* const sc[3],
                                             const float* x, float* y_q, float* y_k, float* y_v,
                                             int Mq, int Mk, int K, int B, cudaStream_t st,
                                             const float* gate_proj, float* gate_out, int n_gate) {
    if (!qs || !sc || !x || !y_q || !y_k || !y_v ||
        Mq <= 0 || Mk <= 0 || (Mq & 3) != 0 || (Mk & 3) != 0 ||
        K <= 0 || (K & 31) != 0 || B < 2 || B > 4 ||
        (size_t)B * (size_t)K * sizeof(float) > 32768u ||
        (reinterpret_cast<uintptr_t>(x) & 15u))
        return cudaErrorInvalidValue;
    const bool has_gate = (gate_proj != nullptr || gate_out != nullptr || n_gate != 0);
    if (has_gate && (!gate_proj || !gate_out || n_gate <= 0 || (reinterpret_cast<uintptr_t>(gate_proj) & 15u)))
        return cudaErrorInvalidValue;
    const uint4* q_qs = reinterpret_cast<const uint4*>(qs[0]);
    const uint4* k_qs = reinterpret_cast<const uint4*>(qs[1]);
    const uint4* v_qs = reinterpret_cast<const uint4*>(qs[2]);
    if (B == 2) return dispatch_qkv_fused_multi<2, ScaleT>(q_qs, sc[0], k_qs, sc[1], v_qs, sc[2], x, y_q, y_k, y_v, Mq, Mk, K, st, gate_proj, gate_out, n_gate, has_gate);
    if (B == 3) return dispatch_qkv_fused_multi<3, ScaleT>(q_qs, sc[0], k_qs, sc[1], v_qs, sc[2], x, y_q, y_k, y_v, Mq, Mk, K, st, gate_proj, gate_out, n_gate, has_gate);
    return dispatch_qkv_fused_multi<4, ScaleT>(q_qs, sc[0], k_qs, sc[1], v_qs, sc[2], x, y_q, y_k, y_v, Mq, Mk, K, st, gate_proj, gate_out, n_gate, has_gate);
}

cudaError_t qkv_fused_q4_multi(const uint32_t* const qs[3], const float* const sc[3],
                               const float* x, float* y_q, float* y_k, float* y_v,
                               int Mq, int Mk, int K, int B, cudaStream_t st,
                               const float* gate_proj, float* gate_out, int n_gate) {
    return launch_qkv_fused_q4_multi<float>(qs, sc, x, y_q, y_k, y_v, Mq, Mk, K, B, st, gate_proj, gate_out, n_gate);
}
cudaError_t qkv_fused_q4_multi(const uint32_t* const qs[3], const uint16_t* const sc[3],
                               const float* x, float* y_q, float* y_k, float* y_v,
                               int Mq, int Mk, int K, int B, cudaStream_t st,
                               const float* gate_proj, float* gate_out, int n_gate) {
    return launch_qkv_fused_q4_multi<uint16_t>(qs, sc, x, y_q, y_k, y_v, Mq, Mk, K, B, st, gate_proj, gate_out, n_gate);
}

// Task 3 (v3.3): Multi-vector Planar Q8_SP_F16 Stage-1 coarse scan on exact FP32 staged X.
// Stores xn * 16.0f in exact B * K * 4 B dynamic smem (0 B static smem -> 4 blk/SMM @ B=2, 2 blk/SMM @ B=3/4).
// Eliminates smem_sumx (keeps bx0[B], bx1[B] in registers) and aliases Top-16 merge buffer onto smem_f4.
template <int B>
__device__ __forceinline__ void stage_x_multi_scaled(float4* xs4, const float* __restrict__ x,
                                                     int K, float x_scale) {
    const int n_f4 = K >> 2;
#pragma unroll
    for (int v = 0; v < B; ++v) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)v * K);
        for (int i = threadIdx.x; i < n_f4; i += GEMV_THREADS) {
            const int lb = i >> 3;
            const int j  = i & 7;
            const float4 va = __ldg(&x4[i]);
            xs4[((lb * B + v) << 3) | (j ^ (lb & 7))] =
                make_float4(va.x * x_scale, va.y * x_scale, va.z * x_scale, va.w * x_scale);
        }
    }
}

__device__ __forceinline__ void warp_top16_insert_reg(float v, int row,
                                                      float& tv, int& ti, int lane) {
    const bool better = (lane < kLmHeadPlanarTopM) && ((v > tv) || (v == tv && row < ti));
    const unsigned mask = __ballot_sync(0xffffffffu, better);
    if (mask != 0u) {
        const int pos = __ffs((int)mask) - 1;
        const float prev_v = __shfl_up_sync(0xffffffffu, tv, 1);
        const int   prev_i = __shfl_up_sync(0xffffffffu, ti, 1);
        if (lane == pos) {
            tv = v;
            ti = row;
        } else if (lane > pos && lane < kLmHeadPlanarTopM) {
            tv = prev_v;
            ti = prev_i;
        }
    }
    __syncwarp();
}

__device__ __forceinline__ void merge_block_top16(float tv, int ti,
                                                  float* w_val, int* w_idx,
                                                  float* out_val, int* out_idx,
                                                  int warp, int lane) {
    if (lane < kLmHeadPlanarTopM) {
        w_val[warp * kLmHeadPlanarTopM + lane] = tv;
        w_idx[warp * kLmHeadPlanarTopM + lane] = ti;
    }
    __syncthreads();
    if (warp == 0) {
        int ptr = 0;
        for (int k = 0; k < kLmHeadPlanarTopM; ++k) {
            float best_v = (lane < GEMV_WARPS && ptr < kLmHeadPlanarTopM)
                               ? w_val[lane * kLmHeadPlanarTopM + ptr] : -INFINITY;
            int   best_i = (lane < GEMV_WARPS && ptr < kLmHeadPlanarTopM)
                               ? w_idx[lane * kLmHeadPlanarTopM + ptr] : 0x7fffffff;
            int   best_w = lane;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, best_i, o);
                const int   ow = __shfl_xor_sync(0xffffffffu, best_w, o);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                    best_w = ow;
                }
            }
            best_w = __shfl_sync(0xffffffffu, best_w, 0);
            if (lane == 0) {
                out_val[k] = best_v;
                out_idx[k] = (best_i == 0x7fffffff) ? -1 : best_i;
            }
            if (lane == best_w && best_i != 0x7fffffff) ++ptr;
        }
    }
    __syncthreads();
}

template <int R, int B, int MIN_BLK, bool WRITE_COARSE>
__global__ void __launch_bounds__(GEMV_THREADS, MIN_BLK)
k_lmhead_planar_s1_multi(const uint4* __restrict__ hi_qs, const uint16_t* __restrict__ scales,
                         const float* __restrict__ xn, float* __restrict__ logits,
                         float* __restrict__ cand_val, int* __restrict__ cand_idx,
                         int* __restrict__ done_cnt, int M, int K, int cand_stride,
                         int draft0, int draft1, int draft2) {
    extern __shared__ float4 smem_f4[];

    if (blockIdx.x == 0 && threadIdx.x < 4 && done_cnt != nullptr) {
        if (threadIdx.x < B) done_cnt[threadIdx.x] = 0;
    }

    stage_x_multi_scaled<B>(smem_f4, xn, K, 16.0f);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sw   = lane & 7;
    const int nb   = K >> 5;
    const int num_tiles = (M + GEMV_WARPS * R - 1) / (GEMV_WARPS * R);

    // Precompute 7.5 * sum_x[v, b] for b = lane and b = lane + 32 directly in registers (0 B smem_sumx).
    float bx0[B], bx1[B];
#pragma unroll
    for (int v = 0; v < B; ++v) {
        bx0[v] = 0.f;
        bx1[v] = 0.f;
        if (lane < nb) {
            const float4* p0 = smem_f4 + ((lane * B + v) << 3);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 fv = p0[j ^ sw];
                s += (fv.x + fv.y) + (fv.z + fv.w);
            }
            bx0[v] = s * 0.46875f;
        }
        if (lane + 32 < nb) {
            const float4* p1 = smem_f4 + (((lane + 32) * B + v) << 3);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 fv = p1[j ^ sw];
                s += (fv.x + fv.y) + (fv.z + fv.w);
            }
            bx1[v] = s * 0.46875f;
        }
    }

    float top_v[B];
    int   top_i[B];
#pragma unroll
    for (int v = 0; v < B; ++v) {
        top_v[v] = -INFINITY;
        top_i[v] = 0x7fffffff;
    }

#pragma unroll 1
    for (int tile = blockIdx.x; tile < num_tiles; tile += kLmHeadPlanarBlocks) {
        const int row0 = (tile * GEMV_WARPS + warp) * R;
        if (row0 < M) {
            const uint4*    __restrict__ qr0 = hi_qs + (size_t)row0 * nb;
            const uint16_t* __restrict__ sr0 = scales + (size_t)row0 * nb;
            int dr[R];
            dr[0] = 0;
#pragma unroll
            for (int r = 1; r < R; ++r) dr[r] = (row0 + r < M) ? (r * nb) : 0;

            float acc[R][B];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) acc[r][v] = 0.f;
            }

#pragma unroll 1
            for (int b = lane; b < nb; b += 32) {
                uint4 q[R];
                uint16_t sc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    q[r]  = __ldg(&qr0[b + dr[r]]);
                    sc[r] = __ldg(&sr0[b + dr[r]]);
                }
                float d[R][B];
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float bv = (b < 32) ? bx0[v] : bx1[v];
#pragma unroll
                    for (int r = 0; r < R; ++r) d[r][v] = bv;
                }
                block_dot_q4_r_multi<R, B>(q, smem_f4 + ((b * B) << 3), sw, d);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float s = scale_to_f32(sc[r]);
#pragma unroll
                    for (int v = 0; v < B; ++v) acc[r][v] = fmaf(s, d[r][v], acc[r][v]);
                }
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) {
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1)
                        acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row < M) {
#pragma unroll
                    for (int v = 0; v < B; ++v) {
                        if constexpr (WRITE_COARSE) {
                            if (lane == 0) logits[(size_t)v * M + row] = acc[r][v];
                        }
                        const int dtok = (v == 0) ? draft0 : ((v == 1) ? draft1 : ((v == 2) ? draft2 : -1));
                        if (lane == 0 && row == dtok) {
                            cand_val[(size_t)v * cand_stride + kLmHeadPlanarCands] = acc[r][v];
                        }
                        const float val   = __shfl_sync(0xffffffffu, acc[r][v], 0);
                        const float kth_v = __shfl_sync(0xffffffffu, top_v[v], kLmHeadPlanarTopM - 1);
                        const int   kth_i = __shfl_sync(0xffffffffu, top_i[v], kLmHeadPlanarTopM - 1);
                        if (val > kth_v || (val == kth_v && row < kth_i)) {
                            warp_top16_insert_reg(val, row, top_v[v], top_i[v], lane);
                        }
                    }
                }
            }
        }
    }

    // X in smem_f4 is dead after the tile loop; alias the 1,024 B Top-16 merge buffers onto smem_f4 (0 B static smem).
    __syncthreads();
    float* w_val = reinterpret_cast<float*>(smem_f4);
    int*   w_idx = reinterpret_cast<int*>(w_val + GEMV_WARPS * kLmHeadPlanarTopM);

    // Sequential merge of B tokens over the single reusable 1,024 B Top-16 shared buffer.
    // Unrolled so top_v[v]/top_i[v] stay in registers (never #pragma unroll 1).
#pragma unroll
    for (int v = 0; v < B; ++v) {
        const size_t out_off = (size_t)v * cand_stride + (size_t)blockIdx.x * kLmHeadPlanarTopM;
        merge_block_top16(top_v[v], top_i[v], w_val, w_idx, cand_val + out_off, cand_idx + out_off, warp, lane);
    }
}

static size_t lmhead_s1_multi_dyn_smem(int B, int K) {
    const size_t x_bytes = (size_t)B * (size_t)K * sizeof(float);
    return (x_bytes > 1024u) ? x_bytes : 1024u;
}

cudaError_t lmhead_planar_s1_multi(const void* hi_qs, const uint16_t* scales, const float* xn,
                                   float* logits, float* cand_val, int* cand_idx,
                                   int M, int K, int B, cudaStream_t st, int* done_cnt,
                                   bool write_coarse, int cand_stride,
                                   int draft0, int draft1, int draft2) {
    if (!hi_qs || !scales || !xn || (write_coarse && !logits) || !cand_val || !cand_idx ||
        M <= 0 || K <= 0 || cand_stride < kLmHeadPlanarCands ||
        (reinterpret_cast<uintptr_t>(hi_qs) & 15u) || (reinterpret_cast<uintptr_t>(xn) & 15u))
        return cudaErrorInvalidValue;
    if (B == 1) {
        if ((K & 127) != 0 || K > 4096 || !logits) return cudaErrorInvalidValue;
        const size_t smem = gemv_smem_bytes(K);
        k_lmhead_planar_s1<<<kLmHeadPlanarBlocks, GEMV_THREADS, smem, st>>>(
            static_cast<const uint4*>(hi_qs), scales, xn, logits, cand_val, cand_idx, M, K);
        return cudaGetLastError();
    }
    if (B < 2 || B > 4 || (K & 31) != 0 || K > 2048) return cudaErrorInvalidValue;
    const size_t dyn_smem = lmhead_s1_multi_dyn_smem(B, K);
    if (dyn_smem > 32768u) return cudaErrorInvalidValue;
    const uint4* hq4 = static_cast<const uint4*>(hi_qs);
    if (write_coarse) {
        if (B == 2)
            k_lmhead_planar_s1_multi<2, 2, 4, true><<<kLmHeadPlanarBlocks, GEMV_THREADS, dyn_smem, st>>>(
                hq4, scales, xn, logits, cand_val, cand_idx, done_cnt, M, K, cand_stride, draft0, draft1, draft2);
        else if (B == 3)
            k_lmhead_planar_s1_multi<4, 3, 2, true><<<kLmHeadPlanarBlocks, GEMV_THREADS, dyn_smem, st>>>(
                hq4, scales, xn, logits, cand_val, cand_idx, done_cnt, M, K, cand_stride, draft0, draft1, draft2);
        else
            k_lmhead_planar_s1_multi<4, 4, 2, true><<<kLmHeadPlanarBlocks, GEMV_THREADS, dyn_smem, st>>>(
                hq4, scales, xn, logits, cand_val, cand_idx, done_cnt, M, K, cand_stride, draft0, draft1, draft2);
    } else {
        if (B == 2)
            k_lmhead_planar_s1_multi<2, 2, 4, false><<<kLmHeadPlanarBlocks, GEMV_THREADS, dyn_smem, st>>>(
                hq4, scales, xn, logits, cand_val, cand_idx, done_cnt, M, K, cand_stride, draft0, draft1, draft2);
        else if (B == 3)
            k_lmhead_planar_s1_multi<4, 3, 2, false><<<kLmHeadPlanarBlocks, GEMV_THREADS, dyn_smem, st>>>(
                hq4, scales, xn, logits, cand_val, cand_idx, done_cnt, M, K, cand_stride, draft0, draft1, draft2);
        else
            k_lmhead_planar_s1_multi<4, 4, 2, false><<<kLmHeadPlanarBlocks, GEMV_THREADS, dyn_smem, st>>>(
                hq4, scales, xn, logits, cand_val, cand_idx, done_cnt, M, K, cand_stride, draft0, draft1, draft2);
    }
    return cudaGetLastError();
}

cudaError_t lmhead_planar_s2(const void* qs, const uint16_t* scales, const float* xn,
                             float* cand_val, const int* cand_idx,
                             float* logits, float* s2_bval, int* s2_bidx,
                             int* done_cnt, int* out_argmax,
                             int M, int K, cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if (!qs || !scales || !xn || !cand_val || !cand_idx || !logits || !s2_bval || !s2_bidx ||
        M <= 0 || (K & 127) != 0 || K > 4096 || smem > 48u * 1024u ||
        (reinterpret_cast<uintptr_t>(qs) & 15u) || (reinterpret_cast<uintptr_t>(xn) & 15u)) {
        return cudaErrorInvalidValue;
    }
    const int nb = K >> 5;
    const uint4* hi_qs = static_cast<const uint4*>(qs);
    const uint4* lo_qs = hi_qs + (size_t)M * (size_t)nb;
    k_lmhead_planar_s2<<<kLmHeadStage2Blocks, GEMV_THREADS, smem, st>>>(
        lo_qs, scales, xn, cand_val, cand_idx, logits, s2_bval, s2_bidx, done_cnt, out_argmax,
        kLmHeadPlanarCands, K);
    return cudaGetLastError();
}

// Batched Stage 2 (Fine Refinement) across all B slots in 1 launch (gridDim.y = B).
// Refines 2112 Stage-1 candidates + optional injected draft token (if not already in Top-2112),
// writes exact refined logits in-place to cand_val[b*cand_stride + c] and optionally to logits[b*M + row].
__global__ void __launch_bounds__(GEMV_THREADS, 4)
k_lmhead_planar_s2_multi(const uint4* __restrict__ lo_qs, const uint16_t* __restrict__ scales,
                         const float* __restrict__ xn,
                         float* __restrict__ cand_val, int* __restrict__ cand_idx,
                         float* __restrict__ logits,
                         float* __restrict__ s2_bval, int* __restrict__ s2_bidx,
                         int* __restrict__ done_cnt, int* __restrict__ out_argmax,
                         int M, int K, int cand_stride,
                         int draft0, int draft1, int draft2) {
    extern __shared__ float4 smem_f4[];
    __shared__ float smem_sumx[128];
    __shared__ float w_best_v[GEMV_WARPS];
    __shared__ int   w_best_i[GEMV_WARPS];
    __shared__ int   s_draft_found;
    __shared__ bool  is_last_blk;

    const int b_slot = blockIdx.y;
    const float* __restrict__ xn_b = xn + (size_t)b_slot * K;
    float* __restrict__ cv_b = cand_val + (size_t)b_slot * cand_stride;
    int*   __restrict__ ci_b = cand_idx + (size_t)b_slot * cand_stride;
    float* __restrict__ log_b = logits ? (logits + (size_t)b_slot * M) : nullptr;
    float* __restrict__ bv_b = s2_bval + (size_t)b_slot * kLmHeadStage2Blocks;
    int*   __restrict__ bi_b = s2_bidx + (size_t)b_slot * kLmHeadStage2Blocks;
    int*   __restrict__ dc_b = done_cnt ? (done_cnt + b_slot) : nullptr;
    int*   __restrict__ am_b = out_argmax ? (out_argmax + b_slot) : nullptr;

    stage_x_bias(smem_f4, smem_sumx, xn_b, K, 1.0f, 0.5f);
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int sw = lane & 7;
    const int global_warp = blockIdx.x * GEMV_WARPS + warp;
    const int total_warps = gridDim.x * GEMV_WARPS;

    float best_v = -INFINITY;
    int   best_i = 0x7fffffff;

#pragma unroll 1
    for (int c0 = global_warp * 2; c0 < kLmHeadPlanarCands; c0 += total_warps * 2) {
        const int r0 = ci_b[c0];
        const int r1 = (c0 + 1 < kLmHeadPlanarCands) ? ci_b[c0 + 1] : -1;
        if (r0 < 0 && r1 < 0) continue;
        const int safe_r0 = (r0 >= 0) ? r0 : r1;
        const int safe_r1 = (r1 >= 0) ? r1 : safe_r0;
        const uint4* __restrict__ qr0 = lo_qs + (size_t)safe_r0 * nb;
        const uint4* __restrict__ qr1 = lo_qs + (size_t)safe_r1 * nb;
        const uint16_t* __restrict__ sr0 = scales + (size_t)safe_r0 * nb;
        const uint16_t* __restrict__ sr1 = scales + (size_t)safe_r1 * nb;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            const uint4 q0 = __ldg(&qr0[b]);
            const uint16_t s0 = __ldg(&sr0[b]);
            const uint4 q1 = __ldg(&qr1[b]);
            const uint16_t s1 = __ldg(&sr1[b]);
            float d0 = smem_sumx[b], d1 = d0;
            block_dot2_q4(q0, q1, smem_f4 + (b << 3), sw, d0, d1);
            acc0 = fmaf(scale_to_f32(s0), d0, acc0);
            acc1 = fmaf(scale_to_f32(s1), d1, acc1);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        if (lane == 0) {
            if (r0 >= 0) {
                const float ex0 = cv_b[c0] + acc0;
                cv_b[c0] = ex0;
                if (log_b) log_b[r0] = ex0;
                if (ex0 > best_v || (ex0 == best_v && r0 < best_i)) { best_v = ex0; best_i = r0; }
            }
            if (r1 >= 0) {
                const float ex1 = cv_b[c0 + 1] + acc1;
                cv_b[c0 + 1] = ex1;
                if (log_b) log_b[r1] = ex1;
                if (ex1 > best_v || (ex1 == best_v && r1 < best_i)) { best_v = ex1; best_i = r1; }
            }
        }
    }

    // Draft-token injection on block 0: ensure draft_tok for slot b_slot gets exact Q8 refinement
    // without introducing duplicates into cand_idx[0..kLmHeadPlanarCands].
    if (blockIdx.x == 0 && cand_stride > kLmHeadPlanarCands) {
        const int draft_tok = (b_slot == 0) ? draft0 : ((b_slot == 1) ? draft1 : ((b_slot == 2) ? draft2 : -1));
        if (draft_tok >= 0 && draft_tok < M) {
            if (threadIdx.x == 0) s_draft_found = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < kLmHeadPlanarCands; i += GEMV_THREADS) {
                if (ci_b[i] == draft_tok) s_draft_found = 1;
            }
            __syncthreads();
            if (s_draft_found == 0) {
                if (warp == 0) {
                    const uint4* __restrict__ qrd = lo_qs + (size_t)draft_tok * nb;
                    const uint16_t* __restrict__ srd = scales + (size_t)draft_tok * nb;
                    float accd = 0.f;
#pragma unroll 1
                    for (int b = lane; b < nb; b += 32) {
                        const uint4 qd = __ldg(&qrd[b]);
                        const uint16_t sd = __ldg(&srd[b]);
                        const float dd = smem_sumx[b] + block_dot_q4(qd, smem_f4 + (b << 3), sw);
                        accd = fmaf(scale_to_f32(sd), dd, accd);
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) accd += __shfl_down_sync(0xffffffffu, accd, o);
                    if (lane == 0) {
                        const float exd = cv_b[kLmHeadPlanarCands] + accd;
                        cv_b[kLmHeadPlanarCands] = exd;
                        ci_b[kLmHeadPlanarCands] = draft_tok;
                        if (log_b) log_b[draft_tok] = exd;
                        if (exd > best_v || (exd == best_v && draft_tok < best_i)) { best_v = exd; best_i = draft_tok; }
                    }
                }
            } else if (threadIdx.x == 0) {
                ci_b[kLmHeadPlanarCands] = -1;
            }
        } else if (threadIdx.x == 0) {
            ci_b[kLmHeadPlanarCands] = -1;
        }
    }

    if (lane == 0) {
        w_best_v[warp] = best_v;
        w_best_i[warp] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = w_best_v[0];
        int   bi = w_best_i[0];
        for (int w = 1; w < GEMV_WARPS; ++w) {
            const float v = w_best_v[w];
            const int   i = w_best_i[w];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        bv_b[blockIdx.x] = bv;
        bi_b[blockIdx.x] = bi;
        __threadfence();
        is_last_blk = (am_b != nullptr) && (dc_b != nullptr) &&
                      (atomicAdd(dc_b, 1) == (int)gridDim.x - 1);
    }
    __syncthreads();

    if (is_last_blk && warp == 0) {
        static_assert(kLmHeadStage2Blocks <= 32, "k_lmhead_planar_s2_multi final reduction requires <= 32 blocks");
        float v = (lane < (int)gridDim.x) ? static_cast<volatile const float*>(bv_b)[lane] : -INFINITY;
        int   i = (lane < (int)gridDim.x) ? static_cast<volatile const int*>(bi_b)[lane]   : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int   oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            am_b[0] = (i == 0x7fffffff) ? 0 : i;
            *dc_b = 0;
        }
    }
}

cudaError_t lmhead_planar_s2_multi(const void* qs, const uint16_t* scales, const float* xn,
                                   float* cand_val, int* cand_idx,
                                   float* logits, float* s2_bval, int* s2_bidx,
                                   int* done_cnt, int* out_argmax,
                                   int M, int K, int B, int cand_stride,
                                   int draft0, int draft1, int draft2,
                                   cudaStream_t st) {
    const size_t smem = gemv_smem_bytes(K);
    if (!qs || !scales || !xn || !cand_val || !cand_idx || !s2_bval || !s2_bidx ||
        M <= 0 || B < 2 || B > 4 || cand_stride < kLmHeadPlanarCands ||
        (K & 127) != 0 || K > 4096 || smem > 48u * 1024u ||
        (reinterpret_cast<uintptr_t>(qs) & 15u) || (reinterpret_cast<uintptr_t>(xn) & 15u)) {
        return cudaErrorInvalidValue;
    }
    const int nb = K >> 5;
    const uint4* hi_qs = static_cast<const uint4*>(qs);
    const uint4* lo_qs = hi_qs + (size_t)M * (size_t)nb;
    const dim3 grid(kLmHeadStage2Blocks, B);
    k_lmhead_planar_s2_multi<<<grid, GEMV_THREADS, smem, st>>>(
        lo_qs, scales, xn, cand_val, cand_idx, logits, s2_bval, s2_bidx, done_cnt, out_argmax,
        M, K, cand_stride, draft0, draft1, draft2);
    return cudaGetLastError();
}

// ---- SpecDec ShortConv Verify (k = 7, non-mutating on conv_state, 0 B spill) ----
// Writes [old_state(0..5), u_0..u_{B-1}] to conv_ring and computes B causal outputs into out[B, D].
__global__ void __launch_bounds__(256)
k_shortconv_verify(const float* __restrict__ bcx, const float* __restrict__ conv_w,
                   const float* __restrict__ conv_bias, const float* __restrict__ conv_state,
                   float* __restrict__ conv_ring, float* __restrict__ out, int B, int D) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    const size_t D_sz = (size_t)D;

    float s0 = conv_state[0 * D_sz + d];
    float s1 = conv_state[1 * D_sz + d];
    float s2 = conv_state[2 * D_sz + d];
    float s3 = conv_state[3 * D_sz + d];
    float s4 = conv_state[4 * D_sz + d];
    float s5 = conv_state[5 * D_sz + d];

    conv_ring[0 * D_sz + d] = s0;
    conv_ring[1 * D_sz + d] = s1;
    conv_ring[2 * D_sz + d] = s2;
    conv_ring[3 * D_sz + d] = s3;
    conv_ring[4 * D_sz + d] = s4;
    conv_ring[5 * D_sz + d] = s5;

    const float* cw = conv_w + (size_t)d * 7;
    const float w0 = __ldg(&cw[0]);
    const float w1 = __ldg(&cw[1]);
    const float w2 = __ldg(&cw[2]);
    const float w3 = __ldg(&cw[3]);
    const float w4 = __ldg(&cw[4]);
    const float w5 = __ldg(&cw[5]);
    const float w6 = __ldg(&cw[6]);
    const float b_val = conv_bias ? __ldg(&conv_bias[d]) : 0.f;

    for (int t = 0; t < B; ++t) {
        const float* row = bcx + (size_t)t * 3 * D_sz;
        const float bg = __ldg(&row[d]);
        const float cg = __ldg(&row[D_sz + d]);
        const float xv = __ldg(&row[2 * D_sz + d]);
        const float u  = bg * xv;
        conv_ring[(size_t)(6 + t) * D_sz + d] = u;

        float acc = b_val;
        acc = fmaf(w0, s0, acc);
        acc = fmaf(w1, s1, acc);
        acc = fmaf(w2, s2, acc);
        acc = fmaf(w3, s3, acc);
        acc = fmaf(w4, s4, acc);
        acc = fmaf(w5, s5, acc);
        acc = fmaf(w6, u,  acc);

        out[(size_t)t * D_sz + d] = cg * acc;
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = u;
    }
}

cudaError_t shortconv_verify(const float* bcx, const float* conv_w, const float* conv_bias,
                             const float* conv_state, float* conv_ring, float* out,
                             int B, int D, cudaStream_t st) {
    if (!bcx || !conv_w || !conv_state || !conv_ring || !out || B <= 0 || B > 4 || D <= 0)
        return cudaErrorInvalidValue;
    k_shortconv_verify<<<(D + 255) / 256, 256, 0, st>>>(bcx, conv_w, conv_bias, conv_state, conv_ring, out, B, D);
    return cudaGetLastError();
}

// ---- SpecDec ShortConv Commit (1 launch for all conv layers, float4 vectorized, 0 B spill) ----
__global__ void __launch_bounds__(256)
k_shortconv_commit(const float* __restrict__ conv_ring, float* __restrict__ conv_state,
                   int conv_hist, int ring_rows, int n_commit, int D4) {
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    if (d4 >= D4) return;
    const int layer = blockIdx.y;
    const float4* src = reinterpret_cast<const float4*>(conv_ring) + (size_t)layer * (size_t)ring_rows * (size_t)D4;
    float4*       dst = reinterpret_cast<float4*>(conv_state)      + (size_t)layer * (size_t)conv_hist * (size_t)D4;
    for (int r = 0; r < conv_hist; ++r) {
        dst[(size_t)r * (size_t)D4 + d4] = src[(size_t)(n_commit + r) * (size_t)D4 + d4];
    }
}

cudaError_t shortconv_commit(const float* conv_ring, float* conv_state,
                             int num_conv_layers, int conv_hist, int ring_rows,
                             int n_commit, int D, cudaStream_t st) {
    if (!conv_ring || !conv_state || num_conv_layers <= 0 || conv_hist <= 0 ||
        n_commit <= 0 || n_commit + conv_hist > ring_rows || D <= 0 || (D & 3) != 0 ||
        (((uintptr_t)conv_ring | (uintptr_t)conv_state) & 15u)) {
        return cudaErrorInvalidValue;
    }
    const int D4 = D >> 2;
    k_shortconv_commit<<<dim3((D4 + 255) / 256, num_conv_layers), 256, 0, st>>>(
        conv_ring, conv_state, conv_hist, ring_rows, n_commit, D4);
    return cudaGetLastError();
}

// ---- Batched Sandwich-Norm + Residual + Next-RMSNorm (grid.x = B, 256 threads/block, H <= 4096, 0 B spill) ----
__global__ void __launch_bounds__(GEMV_THREADS)
k_sandwich_next_norm_batched(float* __restrict__ x, const float* __restrict__ op_out,
                             const float* __restrict__ post_norm, const float* __restrict__ next_norm,
                             float* __restrict__ xn, int H, float eps) {
    __shared__ float red1[GEMV_WARPS];
    __shared__ float red2[GEMV_WARPS];
    const int t = blockIdx.x;
    const size_t row_off = (size_t)t * (size_t)H;
    const float4* op4   = reinterpret_cast<const float4*>(op_out + row_off);
    const float4* post4 = reinterpret_cast<const float4*>(post_norm);
    const float4* next4 = reinterpret_cast<const float4*>(next_norm);
    float4* x4          = reinterpret_cast<float4*>(x + row_off);
    float4* xn4         = reinterpret_cast<float4*>(xn + row_off);
    const int h4 = H >> 2;

    float4 val[4] = {};
    float ss1 = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * GEMV_THREADS;
        if (i < h4) {
            const float4 v = op4[i];
            val[k] = v;
            ss1 = fmaf(v.x, v.x, ss1); ss1 = fmaf(v.y, v.y, ss1);
            ss1 = fmaf(v.z, v.z, ss1); ss1 = fmaf(v.w, v.w, ss1);
        }
    }
    ss1 = warp_sum(ss1);
    if ((threadIdx.x & 31) == 0) red1[threadIdx.x >> 5] = ss1;
    __syncthreads();
    float tot1 = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) tot1 += red1[i];
    const float inv1 = 1.0f / sqrtf(tot1 / (float)H + eps);

    float ss2 = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * GEMV_THREADS;
        if (i < h4) {
            const float4 v  = val[k];
            const float4 g1 = __ldg(&post4[i]);
            float4 r = x4[i];
            r.x = fmaf(v.x * inv1, g1.x, r.x);
            r.y = fmaf(v.y * inv1, g1.y, r.y);
            r.z = fmaf(v.z * inv1, g1.z, r.z);
            r.w = fmaf(v.w * inv1, g1.w, r.w);
            x4[i]  = r;
            val[k] = r;
            ss2 = fmaf(r.x, r.x, ss2); ss2 = fmaf(r.y, r.y, ss2);
            ss2 = fmaf(r.z, r.z, ss2); ss2 = fmaf(r.w, r.w, ss2);
        }
    }
    ss2 = warp_sum(ss2);
    if ((threadIdx.x & 31) == 0) red2[threadIdx.x >> 5] = ss2;
    __syncthreads();
    float tot2 = 0.f;
#pragma unroll
    for (int i = 0; i < GEMV_WARPS; ++i) tot2 += red2[i];
    const float inv2 = 1.0f / sqrtf(tot2 / (float)H + eps);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + k * GEMV_THREADS;
        if (i < h4) {
            const float4 r  = val[k];
            const float4 g2 = __ldg(&next4[i]);
            xn4[i] = make_float4(r.x * inv2 * g2.x, r.y * inv2 * g2.y,
                                 r.z * inv2 * g2.z, r.w * inv2 * g2.w);
        }
    }
}

cudaError_t sandwich_next_norm_batched(float* x, const float* op_out, const float* post_norm,
                                       const float* next_norm, float* xn,
                                       int B, int H, float eps, cudaStream_t st) {
    if (!x || !op_out || !post_norm || !next_norm || !xn ||
        B <= 0 || H <= 0 || H > 4096 || (H & 3) != 0 ||
        (((uintptr_t)x | (uintptr_t)op_out | (uintptr_t)post_norm | (uintptr_t)next_norm | (uintptr_t)xn) & 15u)) {
        return cudaErrorInvalidValue;
    }
    k_sandwich_next_norm_batched<<<B, GEMV_THREADS, 0, st>>>(x, op_out, post_norm, next_norm, xn, H, eps);
    return cudaGetLastError();
}

bool specdec_multi_kernel_attrs(int kind, int B, int K, SpecDecKernelAttrs* out, int k_seg_override) {
    if (!out || B < 2 || B > 4 || K <= 0 || (K & 31) != 0) return false;
    const void* fn = nullptr;
    size_t dyn_smem = 0;
    const char* name = nullptr;
    if (kind == 0) {
        int k_seg = (k_seg_override > 0) ? k_seg_override : default_gemv_multi_kseg(B, K);
        if ((k_seg & 31) != 0 || (size_t)B * (size_t)k_seg * sizeof(float) > 32768u) return false;
        if (k_seg > K) k_seg = K;
        dyn_smem = (size_t)B * (size_t)k_seg * sizeof(float);
        name = "gemv_q4_multi_f16";
        if (B == 2) {
            fn = (dyn_smem <= 16384u) ? (const void*)k_gemv_q4_multi<2, 2, uint16_t, 4>
                                      : (const void*)k_gemv_q4_multi<4, 2, uint16_t, 2>;
        } else if (B == 3) {
            fn = (dyn_smem <= 16384u) ? (const void*)k_gemv_q4_multi<2, 3, uint16_t, 4>
                                      : (const void*)k_gemv_q4_multi<4, 3, uint16_t, 2>;
        } else {
            fn = (dyn_smem <= 16384u) ? (const void*)k_gemv_q4_multi<2, 4, uint16_t, 4>
                                      : (const void*)k_gemv_q4_multi<4, 4, uint16_t, 2>;
        }
    } else if (kind == 1) {
        dyn_smem = (size_t)B * (size_t)K * sizeof(float);
        if (dyn_smem > 32768u) return false;
        name = "gateup_swiglu_m_f16";
        if (B == 2) {
            fn = (dyn_smem <= 16384u) ? (const void*)k_gateup_swiglu_multi<2, 2, uint16_t, 4>
                                      : (const void*)k_gateup_swiglu_multi<4, 2, uint16_t, 2>;
        } else if (B == 3) {
            fn = (const void*)k_gateup_swiglu_multi<4, 3, uint16_t, 2>;
        } else {
            fn = (const void*)k_gateup_swiglu_multi<4, 4, uint16_t, 2>;
        }
    } else if (kind == 2) {
        dyn_smem = lmhead_s1_multi_dyn_smem(B, K);
        if (dyn_smem > 32768u) return false;
        name = "lmhead_s1_multi";
        fn = (B == 2) ? (const void*)k_lmhead_planar_s1_multi<2, 2, 4, false>
           : (B == 3) ? (const void*)k_lmhead_planar_s1_multi<4, 3, 2, false>
                      : (const void*)k_lmhead_planar_s1_multi<4, 4, 2, false>;
    } else {
        return false;
    }
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) return false;
    int nblk = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblk, fn, GEMV_THREADS, dyn_smem) != cudaSuccess) return false;
    out->name = name;
    out->B = B;
    out->num_regs = a.numRegs;
    out->static_smem = (size_t)a.sharedSizeBytes;
    out->dyn_smem = dyn_smem;
    out->local_bytes = (size_t)a.localSizeBytes;
    out->blocks_per_smm = nblk;
    return true;
}

int specdec_multi_max_spill_bytes() {
    const void* fns[] = {
        (const void*)k_gemv_q4_multi<2, 2, float, 4>,
        (const void*)k_gemv_q4_multi<4, 2, float, 2>,
        (const void*)k_gemv_q4_multi<2, 2, uint16_t, 4>,
        (const void*)k_gemv_q4_multi<4, 2, uint16_t, 2>,
        (const void*)k_gemv_q4_multi<2, 3, float, 4>,
        (const void*)k_gemv_q4_multi<4, 3, float, 2>,
        (const void*)k_gemv_q4_multi<2, 3, uint16_t, 4>,
        (const void*)k_gemv_q4_multi<4, 3, uint16_t, 2>,
        (const void*)k_gemv_q4_multi<2, 4, float, 4>,
        (const void*)k_gemv_q4_multi<4, 4, float, 2>,
        (const void*)k_gemv_q4_multi<2, 4, uint16_t, 4>,
        (const void*)k_gemv_q4_multi<4, 4, uint16_t, 2>,
        (const void*)k_gateup_swiglu_multi<2, 2, float, 4>,
        (const void*)k_gateup_swiglu_multi<4, 2, float, 2>,
        (const void*)k_gateup_swiglu_multi<2, 2, uint16_t, 4>,
        (const void*)k_gateup_swiglu_multi<4, 2, uint16_t, 2>,
        (const void*)k_gateup_swiglu_multi<4, 3, float, 2>,
        (const void*)k_gateup_swiglu_multi<4, 3, uint16_t, 2>,
        (const void*)k_gateup_swiglu_multi<4, 4, float, 2>,
        (const void*)k_gateup_swiglu_multi<4, 4, uint16_t, 2>,
        (const void*)k_lmhead_planar_s1_multi<2, 2, 4, true>,
        (const void*)k_lmhead_planar_s1_multi<4, 3, 2, true>,
        (const void*)k_lmhead_planar_s1_multi<4, 4, 2, true>,
        (const void*)k_lmhead_planar_s1_multi<2, 2, 4, false>,
        (const void*)k_lmhead_planar_s1_multi<4, 3, 2, false>,
        (const void*)k_lmhead_planar_s1_multi<4, 4, 2, false>,
        (const void*)k_lmhead_planar_s2_multi,
        (const void*)k_sample_candidates,
        (const void*)k_qkv_fused_multi<2, 2, uint16_t, 4, true>,
        (const void*)k_qkv_fused_multi<4, 3, uint16_t, 2, true>,
        (const void*)k_qkv_fused_multi<4, 4, uint16_t, 2, true>,
        (const void*)k_qkv_fused_multi<2, 2, uint16_t, 4, false>,
        (const void*)k_qkv_fused_multi<4, 3, uint16_t, 2, false>,
        (const void*)k_qkv_fused_multi<4, 4, uint16_t, 2, false>,
        (const void*)k_shortconv_verify,
        (const void*)k_shortconv_commit,
        (const void*)k_sandwich_next_norm_batched,
    };
    size_t max_spill = 0;
    for (const void* fn : fns) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a, fn) == cudaSuccess) {
            if ((size_t)a.localSizeBytes > max_spill) max_spill = (size_t)a.localSizeBytes;
        }
    }
    return (int)max_spill;
}

} // namespace mxw_cuda
