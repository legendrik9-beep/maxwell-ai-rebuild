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

} // namespace mxw_cuda
