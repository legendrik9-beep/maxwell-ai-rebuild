// Maxwell-LLM .mxw v3 CUDA kernels (sm_50 / GM107).
// Separate translation unit from src/cuda/kernels.cu (v1/v2).
// Hard guarantees verified at runtime & ptxas:
//   - 0 B register spill (STACK:0, LOCAL:0) across every kernel
//   - <= 32 KiB total Smem per CTA (>= 2 CTAs/SMM occupancy on GM107)
//   - Exact bit-level parity with include/mxw_format.h & src/cpu/cpu_engine.cpp
#include "kernels_v3.cuh"
#include "kernels.cuh"
#include "mxw_format.h"

#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>

namespace mxw_cuda {

namespace {

static constexpr int V3_THREADS = 256;
static constexpr int V3_WARPS   = V3_THREADS / 32; // 8

__device__ __constant__ float kNf3LutDev[8] = {
    -1.0f, -0.6244f, -0.3588f, -0.1158f,
    +0.1158f, +0.3588f, +0.6244f, +1.0f
};

// ============================================================================
// Common Device Helpers (exact mxw_format.h arithmetic)
// ============================================================================

__device__ __forceinline__ float fp16_u16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float k32_subscale(uint32_t ks, int sub) {
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(ks & 0xFFFFu)));
    const uint32_t m = (ks >> (16u + (sub << 2))) & 0xFu;
    return d * (static_cast<float>(m + 1u) * 0.0625f);
}

__device__ __forceinline__ float uf12_4x5_subscale(uint32_t uf_ks, int sub) {
    const uint32_t uf12 = uf_ks & 0x0FFFu;
    const uint16_t h = static_cast<uint16_t>(uf12 << 3);
    const float d = ((uf12 & 0x0F80u) == 0x0F80u) ? 0.0f : __half2float(__ushort_as_half(h));
    const uint32_t m = (uf_ks >> (12u + static_cast<uint32_t>(sub) * 5u)) & 0x1Fu;
    return d * (static_cast<float>(m) * (1.0f / 31.0f));
}

template <int S>
__device__ __forceinline__ float cf3_extract_u(uint32_t word) {
    static_assert(S >= 1 && S <= 20, "CF3 mantissa rule requires 1 <= S <= 20");
    constexpr uint32_t kMask = 7u << S;
    constexpr uint32_t kExp  = (150u - static_cast<uint32_t>(S)) << 23;
    constexpr float    kSub  = static_cast<float>(1u << (23 - S)) + 3.5f;
    uint32_t bits;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(bits) : "r"(word), "r"(kMask), "r"(kExp));
    return __uint_as_float(bits) - kSub;
}

__device__ __forceinline__ float cf3_shape(float u) {
    return u * fmaf(u, u, MXW_CF3_ALPHA);
}

__device__ __forceinline__ uint32_t cf3_300_build_D(uint32_t w0, uint32_t w1, uint32_t P) {
    return (P & 0x00124924u)
         | ((w0 & 0x00000003u) << 3)
         | ((w0 >> 20) & 0x000000C0u)
         | ((w0 >> 19) & 0x00000600u)
         | ((w0 >> 18) & 0x00003000u)
         | ((w1 & 0x00000003u) << 15)
         | ((w1 >>  8) & 0x000C0000u)
         | ((w1 >>  7) & 0x00600000u);
}

__device__ __forceinline__ uint32_t cf3_300_build_D7_s20(uint32_t w1, uint32_t P) {
    return ((P >> 3) & 0x00100000u) | ((w1 >> 9) & 0x00600000u);
}

__device__ __forceinline__ void init_smem_nf3(float smem_nf3[8][32]) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        smem_nf3[i >> 5][i & 31] = kNf3LutDev[i >> 5];
    }
}

__device__ __forceinline__ void init_smem_iq3_lut(uint32_t smem_lut[128], const void* aux_p2) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(aux_p2);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        smem_lut[i] = __ldg(&src[i]) ^ 0x80808080u;
    }
}

// 4-way bank-replicated IQ3_300 LUT storing raw 7-bit magnitudes (0..127 per byte, no ^0x80808080u).
// 2 KiB per table; read via smem_lut_rep[byte & 0x7Fu][lane & 3] for 0 bank conflicts + LOP3 unpack.
__device__ __forceinline__ void init_smem_iq3_lut_rep(uint32_t smem_lut_rep[128][4], const void* aux_p2) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(aux_p2);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const uint32_t v = __ldg(&src[i]);
        smem_lut_rep[i][0] = v;
        smem_lut_rep[i][1] = v;
        smem_lut_rep[i][2] = v;
        smem_lut_rep[i][3] = v;
    }
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// Stage x[k0 .. k0 + k_len) into XOR-swizzled float4 shared memory (0 bank conflicts).
template <int THREADS>
__device__ __forceinline__ void stage_x_seg_t(float4* xs4, const float* __restrict__ x, int k0, int k_len) {
    const float4* x4 = reinterpret_cast<const float4*>(x + k0);
    const int n4 = k_len >> 2;
    for (int i = threadIdx.x; i < n4; i += THREADS) {
        const int b = i >> 3;
        const int j = i & 7;
        xs4[(b << 3) | (j ^ (b & 7))] = __ldg(&x4[i]);
    }
}

__device__ __forceinline__ void stage_x_seg(float4* xs4, const float* __restrict__ x, int k0, int k_len) {
    stage_x_seg_t<V3_THREADS>(xs4, x, k0, k_len);
}

__device__ __forceinline__ float compute_rmsnorm_inv(const float* __restrict__ x, int K, float eps,
                                                     float* smem_red) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n4 = K >> 2;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n4; i += V3_THREADS) {
        const float4 v = __ldg(&x4[i]);
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float wsum = (lane < V3_WARPS) ? smem_red[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, o);
        if (lane == 0) smem_red[0] = rsqrtf(wsum / static_cast<float>(K) + eps);
    }
    __syncthreads();
    return smem_red[0];
}

// Single-pass load + RMSNorm (1+w) for 1-segment K <= 4096 (reads x from global memory only once).
__device__ __forceinline__ void stage_x_single_normed(float4* xs4, const float* __restrict__ x,
                                                      const float* __restrict__ norm_w, int K, float eps,
                                                      float* smem_red) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n4 = K >> 2;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n4; i += V3_THREADS) {
        const float4 v = __ldg(&x4[i]);
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
        const int b = i >> 3;
        const int j = i & 7;
        xs4[(b << 3) | (j ^ (b & 7))] = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float wsum = (lane < V3_WARPS) ? smem_red[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, o);
        if (lane == 0) smem_red[0] = rsqrtf(wsum / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv = smem_red[0];
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    for (int i = threadIdx.x; i < n4; i += V3_THREADS) {
        const int b = i >> 3;
        const int j = i & 7;
        const int idx = (b << 3) | (j ^ (b & 7));
        const float4 v = xs4[idx];
        const float4 w = __ldg(&w4[i]);
        const float vnx = v.x * inv;
        const float vny = v.y * inv;
        const float vnz = v.z * inv;
        const float vnw = v.w * inv;
        xs4[idx] = make_float4(fmaf(vnx, w.x, vnx),
                               fmaf(vny, w.y, vny),
                               fmaf(vnz, w.z, vnz),
                               fmaf(vnw, w.w, vnw));
    }
}

__device__ __forceinline__ void stage_x_seg_normed(float4* xs4, const float* __restrict__ x,
                                                   const float* __restrict__ norm_w, float inv,
                                                   int k0, int k_len) {
    const float4* x4 = reinterpret_cast<const float4*>(x + k0);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w + k0);
    const int n4 = k_len >> 2;
    for (int i = threadIdx.x; i < n4; i += V3_THREADS) {
        const float4 v = __ldg(&x4[i]);
        const float4 w = __ldg(&w4[i]);
        const int b = i >> 3;
        const int j = i & 7;
        const float vnx = v.x * inv;
        const float vny = v.y * inv;
        const float vnz = v.z * inv;
        const float vnw = v.w * inv;
        xs4[(b << 3) | (j ^ (b & 7))] = make_float4(fmaf(vnx, w.x, vnx),
                                                    fmaf(vny, w.y, vny),
                                                    fmaf(vnz, w.z, vnz),
                                                    fmaf(vnw, w.w, vnw));
    }
}

// ============================================================================
// Per-Block (32 weights) Dot-Product Primitives
// ============================================================================

__device__ __forceinline__ float dot8_q4(uint32_t w, const float4& xa, const float4& xb) {
    const float M = 8388616.0f; // 2^23 + 8
    float a = 0.0f;
    a = fmaf(__uint_as_float(((w >>  0) & 0xFu) | 0x4B000000u) - M, xa.x, a);
    a = fmaf(__uint_as_float(((w >>  4) & 0xFu) | 0x4B000000u) - M, xa.y, a);
    a = fmaf(__uint_as_float(((w >>  8) & 0xFu) | 0x4B000000u) - M, xa.z, a);
    a = fmaf(__uint_as_float(((w >> 12) & 0xFu) | 0x4B000000u) - M, xa.w, a);
    a = fmaf(__uint_as_float(((w >> 16) & 0xFu) | 0x4B000000u) - M, xb.x, a);
    a = fmaf(__uint_as_float(((w >> 20) & 0xFu) | 0x4B000000u) - M, xb.y, a);
    a = fmaf(__uint_as_float(((w >> 24) & 0xFu) | 0x4B000000u) - M, xb.z, a);
    a = fmaf(__uint_as_float(((w >> 28) & 0xFu) | 0x4B000000u) - M, xb.w, a);
    return a;
}

__device__ __forceinline__ void block_dot2_q4(const uint4& q0, const uint4& q1,
                                              const float4* xb4, int sw,
                                              float& d0, float& d1) {
    d0 = 0.0f; d1 = 0.0f;
    { const float4 xa = xb4[0 ^ sw], xb = xb4[1 ^ sw]; d0 += dot8_q4(q0.x, xa, xb); d1 += dot8_q4(q1.x, xa, xb); }
    { const float4 xa = xb4[2 ^ sw], xb = xb4[3 ^ sw]; d0 += dot8_q4(q0.y, xa, xb); d1 += dot8_q4(q1.y, xa, xb); }
    { const float4 xa = xb4[4 ^ sw], xb = xb4[5 ^ sw]; d0 += dot8_q4(q0.z, xa, xb); d1 += dot8_q4(q1.z, xa, xb); }
    { const float4 xa = xb4[6 ^ sw], xb = xb4[7 ^ sw]; d0 += dot8_q4(q0.w, xa, xb); d1 += dot8_q4(q1.w, xa, xb); }
}

__device__ __forceinline__ float dot8_q5(uint32_t w, uint32_t hi8, const float4& xa, const float4& xb) {
    const float M = 8388624.0f; // 2^23 + 16
    float a = 0.0f;
    a = fmaf(__uint_as_float((((w >>  0) & 0xFu) | ((hi8 & 0x01u) << 4)) | 0x4B000000u) - M, xa.x, a);
    a = fmaf(__uint_as_float((((w >>  4) & 0xFu) | ((hi8 & 0x02u) << 3)) | 0x4B000000u) - M, xa.y, a);
    a = fmaf(__uint_as_float((((w >>  8) & 0xFu) | ((hi8 & 0x04u) << 2)) | 0x4B000000u) - M, xa.z, a);
    a = fmaf(__uint_as_float((((w >> 12) & 0xFu) | ((hi8 & 0x08u) << 1)) | 0x4B000000u) - M, xa.w, a);
    a = fmaf(__uint_as_float((((w >> 16) & 0xFu) | ((hi8 & 0x10u)     )) | 0x4B000000u) - M, xb.x, a);
    a = fmaf(__uint_as_float((((w >> 20) & 0xFu) | ((hi8 & 0x20u) >> 1)) | 0x4B000000u) - M, xb.y, a);
    a = fmaf(__uint_as_float((((w >> 24) & 0xFu) | ((hi8 & 0x40u) >> 2)) | 0x4B000000u) - M, xb.z, a);
    a = fmaf(__uint_as_float((((w >> 28) & 0xFu) | ((hi8 & 0x80u) >> 3)) | 0x4B000000u) - M, xb.w, a);
    return a;
}

__device__ __forceinline__ float block_dot_q5(const uint4& q, uint32_t hi, const float4* xb4, int sw) {
    float s = dot8_q5(q.x, hi & 0xFFu, xb4[0 ^ sw], xb4[1 ^ sw]);
    s += dot8_q5(q.y, (hi >>  8) & 0xFFu, xb4[2 ^ sw], xb4[3 ^ sw]);
    s += dot8_q5(q.z, (hi >> 16) & 0xFFu, xb4[4 ^ sw], xb4[5 ^ sw]);
    s += dot8_q5(q.w, (hi >> 24) & 0xFFu, xb4[6 ^ sw], xb4[7 ^ sw]);
    return s;
}

__device__ __forceinline__ float dot4_nf3_shfl_acc(uint32_t lo8, uint32_t hi4, const float4& xv, float nf3_reg, float a) {
    a = fmaf(__shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 0) & 3u) | ((hi4 & 1u) << 2)), xv.x, a);
    a = fmaf(__shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1)), xv.y, a);
    a = fmaf(__shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 4) & 3u) | ((hi4 & 4u)     )), xv.z, a);
    a = fmaf(__shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1)), xv.w, a);
    return a;
}

__device__ __forceinline__ void block_dot2_nf3_shfl(const uint2& lo0, uint32_t hi0,
                                                    const uint2& lo1, uint32_t hi1,
                                                    const float4* xb4, int sw, float nf3_reg,
                                                    float& s0, float& s1) {
    s0 = 0.0f;
    s1 = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const uint32_t l0 = (h == 0) ? lo0.x : lo0.y;
        const uint32_t l1 = (h == 0) ? lo1.x : lo1.y;
        const uint32_t h0 = (h == 0) ? hi0 : (hi0 >> 16);
        const uint32_t h1 = (h == 0) ? hi1 : (hi1 >> 16);
        const int g0 = h * 4;
        {
            const float4 xv = xb4[(g0 + 0) ^ sw];
            s0 = dot4_nf3_shfl_acc(l0 >>  0, h0 >>  0, xv, nf3_reg, s0);
            s1 = dot4_nf3_shfl_acc(l1 >>  0, h1 >>  0, xv, nf3_reg, s1);
        }
        {
            const float4 xv = xb4[(g0 + 1) ^ sw];
            s0 = dot4_nf3_shfl_acc(l0 >>  8, h0 >>  4, xv, nf3_reg, s0);
            s1 = dot4_nf3_shfl_acc(l1 >>  8, h1 >>  4, xv, nf3_reg, s1);
        }
        {
            const float4 xv = xb4[(g0 + 2) ^ sw];
            s0 = dot4_nf3_shfl_acc(l0 >> 16, h0 >>  8, xv, nf3_reg, s0);
            s1 = dot4_nf3_shfl_acc(l1 >> 16, h1 >>  8, xv, nf3_reg, s1);
        }
        {
            const float4 xv = xb4[(g0 + 3) ^ sw];
            s0 = dot4_nf3_shfl_acc(l0 >> 24, h0 >> 12, xv, nf3_reg, s0);
            s1 = dot4_nf3_shfl_acc(l1 >> 24, h1 >> 12, xv, nf3_reg, s1);
        }
    }
}

// Full-rate LOP3.b32 mantissa extraction for raw 7-bit magnitudes (0..127 per byte)
// from 4-way bank-replicated smem_lut_rep[128][4] — 0 PRMT instructions!
__device__ __forceinline__ float dot4_iq3_group_acc_lop3(uint32_t byte, uint32_t s1_m, uint32_t s2_m, uint32_t s3_m,
                                                         const float4& xv, const uint32_t smem_lut_rep[128][4],
                                                         int bank, float a) {
    const uint32_t u = smem_lut_rep[byte & 0x7Fu][bank];
    float v0 = __uint_as_float((u & 0x0000007Fu) | 0x4B000000u) - 8388608.0f;
    float v1 = __uint_as_float((u & 0x00007F00u) | 0x47000000u) -   32768.0f;
    float v2 = __uint_as_float((u & 0x007F0000u) | 0x43000000u) -     128.0f;
    float v3 = __uint_as_float((u >> 24)         | 0x4B000000u) - 8388608.0f;
    v0 = __uint_as_float(__float_as_uint(v0) ^ ((byte << 24) & 0x80000000u));
    v1 = __uint_as_float(__float_as_uint(v1) ^ (s1_m & 0x80000000u));
    v2 = __uint_as_float(__float_as_uint(v2) ^ (s2_m & 0x80000000u));
    v3 = __uint_as_float(__float_as_uint(v3) ^ (s3_m & 0x80000000u));
    a = fmaf(v0, xv.x, a);
    a = fmaf(v1, xv.y, a);
    a = fmaf(v2, xv.z, a);
    a = fmaf(v3, xv.w, a);
    return a;
}

__device__ __forceinline__ float dot4_iq3_group_acc(uint32_t byte, uint32_t s1_m, uint32_t s2_m, uint32_t s3_m,
                                                    const float4& xv, const uint32_t smem_lut[128], float a) {
    const uint32_t u = smem_lut[byte & 0x7Fu];
    const float M = 8388736.0f; // 2^23 + 128
    float v0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)) - M;
    float v1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)) - M;
    float v2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)) - M;
    float v3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)) - M;
    v0 = __uint_as_float(__float_as_uint(v0) ^ ((byte << 24) & 0x80000000u));
    v1 = __uint_as_float(__float_as_uint(v1) ^ (s1_m & 0x80000000u));
    v2 = __uint_as_float(__float_as_uint(v2) ^ (s2_m & 0x80000000u));
    v3 = __uint_as_float(__float_as_uint(v3) ^ (s3_m & 0x80000000u));
    a = fmaf(v0, xv.x, a);
    a = fmaf(v1, xv.y, a);
    a = fmaf(v2, xv.z, a);
    a = fmaf(v3, xv.w, a);
    return a;
}

__device__ __forceinline__ void block_dot2_iq3(const uint2& is0_a, uint32_t s1_a, uint32_t s2_a, uint32_t s3_a,
                                               const uint2& is0_b, uint32_t s1_b, uint32_t s2_b, uint32_t s3_b,
                                               const float4* xb4, int sw, const uint32_t smem_lut[128],
                                               float& d0, float& d1) {
    d0 = 0.0f;
    d1 = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const uint32_t wa = (h == 0) ? is0_a.x : is0_a.y;
        const uint32_t wb = (h == 0) ? is0_b.x : is0_b.y;
        const uint32_t s1a = (h == 0) ? (s1_a << 28) : (s1_a << 24);
        const uint32_t s2a = (h == 0) ? (s2_a << 28) : (s2_a << 24);
        const uint32_t s3a = (h == 0) ? (s3_a << 28) : (s3_a << 24);
        const uint32_t s1b = (h == 0) ? (s1_b << 28) : (s1_b << 24);
        const uint32_t s2b = (h == 0) ? (s2_b << 28) : (s2_b << 24);
        const uint32_t s3b = (h == 0) ? (s3_b << 28) : (s3_b << 24);
        const int g0 = h * 4;
        {
            const float4 xv = xb4[(g0 + 0) ^ sw];
            d0 = dot4_iq3_group_acc((wa >>  0) & 0xFFu, s1a << 3, s2a << 3, s3a << 3, xv, smem_lut, d0);
            d1 = dot4_iq3_group_acc((wb >>  0) & 0xFFu, s1b << 3, s2b << 3, s3b << 3, xv, smem_lut, d1);
        }
        {
            const float4 xv = xb4[(g0 + 1) ^ sw];
            d0 = dot4_iq3_group_acc((wa >>  8) & 0xFFu, s1a << 2, s2a << 2, s3a << 2, xv, smem_lut, d0);
            d1 = dot4_iq3_group_acc((wb >>  8) & 0xFFu, s1b << 2, s2b << 2, s3b << 2, xv, smem_lut, d1);
        }
        {
            const float4 xv = xb4[(g0 + 2) ^ sw];
            d0 = dot4_iq3_group_acc((wa >> 16) & 0xFFu, s1a << 1, s2a << 1, s3a << 1, xv, smem_lut, d0);
            d1 = dot4_iq3_group_acc((wb >> 16) & 0xFFu, s1b << 1, s2b << 1, s3b << 1, xv, smem_lut, d1);
        }
        {
            const float4 xv = xb4[(g0 + 3) ^ sw];
            d0 = dot4_iq3_group_acc((wa >> 24) & 0xFFu, s1a,      s2a,      s3a,      xv, smem_lut, d0);
            d1 = dot4_iq3_group_acc((wb >> 24) & 0xFFu, s1b,      s2b,      s3b,      xv, smem_lut, d1);
        }
    }
}

template <int S>
__device__ __forceinline__ float dot4_cf3_300_acc(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                                                  const float4& xv, float acc) {
    const float u0 = cf3_extract_u<S>(a);
    const float u1 = cf3_extract_u<S>(b);
    const float u2 = cf3_extract_u<S>(c);
    const float u3 = cf3_extract_u<S>(d);
    const float t0 = fmaf(u0, u0, MXW_CF3_ALPHA);
    const float t1 = fmaf(u1, u1, MXW_CF3_ALPHA);
    const float t2 = fmaf(u2, u2, MXW_CF3_ALPHA);
    const float t3 = fmaf(u3, u3, MXW_CF3_ALPHA);
    acc = fmaf(u0 * t0, xv.x, acc);
    acc = fmaf(u1 * t1, xv.y, acc);
    acc = fmaf(u2 * t2, xv.z, acc);
    acc = fmaf(u3 * t3, xv.w, acc);
    return acc;
}

__device__ __forceinline__ void block_dot2_cf3_300(const uint2& lo0, uint32_t w2_0,
                                                   const uint2& lo1, uint32_t w2_1,
                                                   const float4* xb4, int sw,
                                                   float& s0, float& s1) {
    const uint32_t c0 = w2_0 << 2;
    const uint32_t p0 = lo0.x ^ lo0.y ^ c0;
    const uint32_t d0 = cf3_300_build_D(lo0.x, lo0.y, p0);
    const uint32_t c1 = w2_1 << 2;
    const uint32_t p1 = lo1.x ^ lo1.y ^ c1;
    const uint32_t d1 = cf3_300_build_D(lo1.x, lo1.y, p1);

    s0 = 0.0f; s1 = 0.0f;
    { const float4 xv = xb4[0 ^ sw]; s0 = dot4_cf3_300_acc< 2>(lo0.x, lo0.y, c0, d0, xv, s0); s1 = dot4_cf3_300_acc< 2>(lo1.x, lo1.y, c1, d1, xv, s1); }
    { const float4 xv = xb4[1 ^ sw]; s0 = dot4_cf3_300_acc< 5>(lo0.x, lo0.y, c0, d0, xv, s0); s1 = dot4_cf3_300_acc< 5>(lo1.x, lo1.y, c1, d1, xv, s1); }
    { const float4 xv = xb4[2 ^ sw]; s0 = dot4_cf3_300_acc< 8>(lo0.x, lo0.y, c0, d0, xv, s0); s1 = dot4_cf3_300_acc< 8>(lo1.x, lo1.y, c1, d1, xv, s1); }
    { const float4 xv = xb4[3 ^ sw]; s0 = dot4_cf3_300_acc<11>(lo0.x, lo0.y, c0, d0, xv, s0); s1 = dot4_cf3_300_acc<11>(lo1.x, lo1.y, c1, d1, xv, s1); }
    { const float4 xv = xb4[4 ^ sw]; s0 = dot4_cf3_300_acc<14>(lo0.x, lo0.y, c0, d0, xv, s0); s1 = dot4_cf3_300_acc<14>(lo1.x, lo1.y, c1, d1, xv, s1); }
    { const float4 xv = xb4[5 ^ sw]; s0 = dot4_cf3_300_acc<17>(lo0.x, lo0.y, c0, d0, xv, s0); s1 = dot4_cf3_300_acc<17>(lo1.x, lo1.y, c1, d1, xv, s1); }
    { const float4 xv = xb4[6 ^ sw]; s0 = dot4_cf3_300_acc<20>(lo0.x, lo0.y, c0, d0, xv, s0); s1 = dot4_cf3_300_acc<20>(lo1.x, lo1.y, c1, d1, xv, s1); }
    {
        const float4 xv = xb4[7 ^ sw];
        s0 = dot4_cf3_300_acc<20>(lo0.x >> 3, lo0.y >> 3, w2_0 >> 1, cf3_300_build_D7_s20(lo0.y, p0), xv, s0);
        s1 = dot4_cf3_300_acc<20>(lo1.x >> 3, lo1.y >> 3, w2_1 >> 1, cf3_300_build_D7_s20(lo1.y, p1), xv, s1);
    }
}

__device__ __forceinline__ void block_dot2_cf3_k32(const uint2& lo0, uint32_t w2_0,
                                                   const uint2& lo1, uint32_t w2_1,
                                                   const float4* xb4, int sw,
                                                   float& s0, float& s1) {
    const uint32_t a0_hi = lo0.x >> 11, b0_hi = lo0.y >> 11, c0_hi = w2_0 >> 11;
    const uint32_t a1_hi = lo1.x >> 11, b1_hi = lo1.y >> 11, c1_hi = w2_1 >> 11;
    s0 = 0.0f; s1 = 0.0f;
    {
        const float4 xv = xb4[0 ^ sw];
        s0 = fmaf(cf3_shape(cf3_extract_u< 2>(lo0.x)), xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 5>(lo0.x)), xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 8>(lo0.x)), xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<11>(lo0.x)), xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u< 2>(lo1.x)), xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 5>(lo1.x)), xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 8>(lo1.x)), xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<11>(lo1.x)), xv.w, s1);
    }
    {
        const float4 xv = xb4[1 ^ sw];
        s0 = fmaf(cf3_shape(cf3_extract_u<14>(lo0.x)), xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<17>(lo0.x)), xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<20>(lo0.x)), xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<12>(a0_hi)), xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u<14>(lo1.x)), xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<17>(lo1.x)), xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<20>(lo1.x)), xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<12>(a1_hi)), xv.w, s1);
    }
    {
        const float4 xv = xb4[2 ^ sw];
        s0 = fmaf(cf3_shape(cf3_extract_u<15>(a0_hi)), xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<18>(a0_hi)), xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 2>(lo0.y)), xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 5>(lo0.y)), xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u<15>(a1_hi)), xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<18>(a1_hi)), xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 2>(lo1.y)), xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 5>(lo1.y)), xv.w, s1);
    }
    {
        const float4 xv = xb4[3 ^ sw];
        s0 = fmaf(cf3_shape(cf3_extract_u< 8>(lo0.y)), xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<11>(lo0.y)), xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<14>(lo0.y)), xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<17>(lo0.y)), xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u< 8>(lo1.y)), xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<11>(lo1.y)), xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<14>(lo1.y)), xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<17>(lo1.y)), xv.w, s1);
    }
    {
        const float4 xv = xb4[4 ^ sw];
        s0 = fmaf(cf3_shape(cf3_extract_u<20>(lo0.y)), xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<12>(b0_hi)), xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<15>(b0_hi)), xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<18>(b0_hi)), xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u<20>(lo1.y)), xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<12>(b1_hi)), xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<15>(b1_hi)), xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<18>(b1_hi)), xv.w, s1);
    }
    {
        const float4 xv = xb4[5 ^ sw];
        s0 = fmaf(cf3_shape(cf3_extract_u< 2>(w2_0)),  xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 5>(w2_0)),  xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 8>(w2_0)),  xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<11>(w2_0)),  xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u< 2>(w2_1)),  xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 5>(w2_1)),  xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 8>(w2_1)),  xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<11>(w2_1)),  xv.w, s1);
    }
    {
        const float4 xv = xb4[6 ^ sw];
        s0 = fmaf(cf3_shape(cf3_extract_u<14>(w2_0)),  xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<17>(w2_0)),  xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<20>(w2_0)),  xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<12>(c0_hi)), xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u<14>(w2_1)),  xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<17>(w2_1)),  xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<20>(w2_1)),  xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<12>(c1_hi)), xv.w, s1);
    }
    {
        const float4 xv = xb4[7 ^ sw];
        const uint32_t t30_0 = ((lo0.x << 1) & 6u) | ((w2_0 << 3) & 8u);
        const uint32_t t31_0 = ((lo0.y << 1) & 6u) | ((w2_0 << 2) & 8u);
        const uint32_t t30_1 = ((lo1.x << 1) & 6u) | ((w2_1 << 3) & 8u);
        const uint32_t t31_1 = ((lo1.y << 1) & 6u) | ((w2_1 << 2) & 8u);
        s0 = fmaf(cf3_shape(cf3_extract_u<15>(c0_hi)), xv.x, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u<18>(c0_hi)), xv.y, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 1>(t30_0)), xv.z, s0);
        s0 = fmaf(cf3_shape(cf3_extract_u< 1>(t31_0)), xv.w, s0);
        s1 = fmaf(cf3_shape(cf3_extract_u<15>(c1_hi)), xv.x, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u<18>(c1_hi)), xv.y, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 1>(t30_1)), xv.z, s1);
        s1 = fmaf(cf3_shape(cf3_extract_u< 1>(t31_1)), xv.w, s1);
    }
}

__device__ __forceinline__ float dot8_fp16(const uint4& h8, const float4& xa, const float4& xb) {
    float a = 0.0f;
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.x & 0xFFFFu)), xa.x, a);
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.x >> 16)),     xa.y, a);
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.y & 0xFFFFu)), xa.z, a);
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.y >> 16)),     xa.w, a);
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.z & 0xFFFFu)), xb.x, a);
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.z >> 16)),     xb.y, a);
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.w & 0xFFFFu)), xb.z, a);
    a = fmaf(fp16_u16_to_f32(static_cast<uint16_t>(h8.w >> 16)),     xb.w, a);
    return a;
}

__device__ __forceinline__ float block_dot_fp16(const uint4* hp, const float4* xb4, int sw) {
    float s = dot8_fp16(__ldg(&hp[0]), xb4[0 ^ sw], xb4[1 ^ sw]);
    s += dot8_fp16(__ldg(&hp[1]), xb4[2 ^ sw], xb4[3 ^ sw]);
    s += dot8_fp16(__ldg(&hp[2]), xb4[4 ^ sw], xb4[5 ^ sw]);
    s += dot8_fp16(__ldg(&hp[3]), xb4[6 ^ sw], xb4[7 ^ sw]);
    return s;
}

__device__ __forceinline__ float block_dot_fp32(const float4* wp, const float4* xb4, int sw) {
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 w = __ldg(&wp[j]);
        const float4 x = xb4[j ^ sw];
        s = fmaf(w.x, x.x, s);
        s = fmaf(w.y, x.y, s);
        s = fmaf(w.z, x.z, s);
        s = fmaf(w.w, x.w, s);
    }
    return s;
}

// ============================================================================
// 1. Zero-Centered RMSNorm ((1.0f + w[i])) & Residual Helpers
// ============================================================================

__global__ void __launch_bounds__(V3_THREADS, 2)
k_rmsnorm_zc_f32(const float* __restrict__ x, const float* __restrict__ norm_w,
                 float* __restrict__ out, int H, float eps) {
    __shared__ float smem_red[V3_WARPS];
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * H;
    float* outr = out + static_cast<size_t>(row) * H;
    const float inv = compute_rmsnorm_inv(xr, H, eps, smem_red);
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    float4* o4 = reinterpret_cast<float4*>(outr);
    const int n4 = H >> 2;
    for (int i = threadIdx.x; i < n4; i += V3_THREADS) {
        const float4 v = __ldg(&x4[i]);
        const float4 w = __ldg(&w4[i]);
        const float vnx = v.x * inv;
        const float vny = v.y * inv;
        const float vnz = v.z * inv;
        const float vnw = v.w * inv;
        o4[i] = make_float4(fmaf(vnx, w.x, vnx),
                            fmaf(vny, w.y, vny),
                            fmaf(vnz, w.z, vnz),
                            fmaf(vnw, w.w, vnw));
    }
}

__global__ void __launch_bounds__(V3_THREADS, 4)
k_residual_add_f32(float* __restrict__ y, const float* __restrict__ x, int n) {
    const int i4 = (blockIdx.x * blockDim.x + threadIdx.x);
    const int n4 = n >> 2;
    if (i4 < n4) {
        float4* y4 = reinterpret_cast<float4*>(y);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4 a = y4[i4];
        const float4 b = __ldg(&x4[i4]);
        y4[i4] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// ============================================================================
// 2. Embedding Lookup (TIERED_VOCAB + all v3 dtypes)
// ============================================================================

__device__ __forceinline__ void dequant_row_device(int dtype, const void* p0, const void* p1, const void* p2,
                                                   MxwTieredVocabLayout L, MxwTieredVocabV4Layout L4,
                                                   int token, int V, float* out, int H, bool meta16 = false) {
    const int tid = threadIdx.x;
    if (token < 0 || token >= V) {
        for (int i = tid; i < H; i += blockDim.x) out[i] = 0.0f;
        return;
    }
    if (dtype == MXW_DTYPE_FP32) {
        const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(p0) + static_cast<size_t>(token) * H);
        float4* dst = reinterpret_cast<float4*>(out);
        for (int i = tid; i < (H >> 2); i += blockDim.x) dst[i] = __ldg(&src[i]);
        return;
    }
    if (dtype == MXW_DTYPE_FP16) {
        const uint16_t* src = static_cast<const uint16_t*>(p0) + static_cast<size_t>(token) * H;
        for (int i = tid; i < H; i += blockDim.x) out[i] = fp16_u16_to_f32(__ldg(&src[i]));
        return;
    }

    int eff_dtype = dtype;
    int phys_row = token;
    const void* ep0 = p0;
    const void* ep1 = p1;
    const void* ep2 = p2;

    if (dtype == MXW_DTYPE_TIERED_VOCAB) {
        const uint8_t* base = static_cast<const uint8_t*>(p0);
        const uint32_t* row_map = reinterpret_cast<const uint32_t*>(base + L.row_map_off);
        const uint32_t m = __ldg(&row_map[token]);
        if ((m & 0x80000000u) == 0u) {
            eff_dtype = MXW_DTYPE_Q5_K32;
            phys_row  = static_cast<int>(m);
            ep0 = base + L.tier_h_lo4_off;
            ep1 = base + L.tier_h_kscale_off;
            ep2 = base + L.tier_h_hi1_off;
        } else {
            eff_dtype = MXW_DTYPE_NF3_K32;
            phys_row  = static_cast<int>(m & 0x7FFFFFFFu);
            ep0 = base + L.tier_l_lo2_off;
            ep1 = base + L.tier_l_kscale_off;
            ep2 = base + L.tier_l_hi1_off;
        }
    } else if (dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        const uint8_t* base = static_cast<const uint8_t*>(p0);
        const uint32_t* row_map = reinterpret_cast<const uint32_t*>(base + L4.row_map_off);
        const uint32_t m = __ldg(&row_map[token]);
        const uint32_t tier = m >> 30;
        phys_row = static_cast<int>(m & 0x3FFFFFFFu);
        if (tier == 0u) {
            eff_dtype = MXW_DTYPE_Q5_K32;
            ep0 = base + L4.tier_h_lo4_off;
            ep1 = base + L4.tier_h_kscale_off;
            ep2 = base + L4.tier_h_hi1_off;
        } else if (tier == 1u) {
            eff_dtype = MXW_DTYPE_Q4_K32;
            ep0 = base + L4.tier_m_qs_off;
            ep1 = base + L4.tier_m_kscale_off;
            ep2 = nullptr;
        } else {
            eff_dtype = MXW_DTYPE_CF3_300;
            ep0 = base + L4.tier_l_lo_off;
            ep1 = base + L4.tier_l_uf_kscale_off;
            ep2 = base + L4.tier_l_p2_off;
        }
    }

    const int nb  = H >> 5;
    const int nsb = H >> 7;
    if (eff_dtype == MXW_DTYPE_Q4_K32) {
        const uint32_t* qs  = static_cast<const uint32_t*>(ep0) + static_cast<size_t>(phys_row) * nb * 4;
        const uint32_t* ksc = static_cast<const uint32_t*>(ep1) + static_cast<size_t>(phys_row) * nsb;
        for (int i = tid; i < H; i += blockDim.x) {
            const int b = i >> 5;
            const int k = i & 31;
            const float sc = k32_subscale(__ldg(&ksc[b >> 2]), b & 3);
            const uint32_t word = __ldg(&qs[b * 4 + (k >> 3)]);
            const uint32_t q = (word >> ((k & 7) << 2)) & 0xFu;
            out[i] = (__uint_as_float(q | 0x4B000000u) - 8388616.0f) * sc;
        }
    } else if (eff_dtype == MXW_DTYPE_Q5_K32 || eff_dtype == MXW_DTYPE_Q5_S32_F16) {
        const uint32_t* lo4 = static_cast<const uint32_t*>(ep0) + static_cast<size_t>(phys_row) * nb * 4;
        const uint32_t* hi1 = static_cast<const uint32_t*>(ep2) + static_cast<size_t>(phys_row) * nb;
        for (int i = tid; i < H; i += blockDim.x) {
            const int b = i >> 5;
            const int k = i & 31;
            float sc;
            if (eff_dtype == MXW_DTYPE_Q5_K32) {
                const uint32_t* ksc = static_cast<const uint32_t*>(ep1) + static_cast<size_t>(phys_row) * nsb;
                sc = k32_subscale(__ldg(&ksc[b >> 2]), b & 3);
            } else {
                const uint16_t* sc16 = static_cast<const uint16_t*>(ep1) + static_cast<size_t>(phys_row) * nb;
                sc = fp16_u16_to_f32(__ldg(&sc16[b]));
            }
            const uint32_t word = __ldg(&lo4[b * 4 + (k >> 3)]);
            const uint32_t lo = (word >> ((k & 7) << 2)) & 0xFu;
            const uint32_t hi = ((__ldg(&hi1[b]) >> k) & 1u) << 4;
            out[i] = (__uint_as_float((lo | hi) | 0x4B000000u) - 8388624.0f) * sc;
        }
    } else if (eff_dtype == MXW_DTYPE_NF3_K32) {
        const uint32_t* lo2 = static_cast<const uint32_t*>(ep0) + static_cast<size_t>(phys_row) * nb * 2;
        const uint32_t* ksc = static_cast<const uint32_t*>(ep1) + static_cast<size_t>(phys_row) * nsb;
        const uint32_t* hi1 = static_cast<const uint32_t*>(ep2) + static_cast<size_t>(phys_row) * nb;
        for (int i = tid; i < H; i += blockDim.x) {
            const int b = i >> 5;
            const int k = i & 31;
            const float sc = k32_subscale(__ldg(&ksc[b >> 2]), b & 3);
            const uint32_t lw = __ldg(&lo2[b * 2 + (k >> 4)]);
            const uint32_t lo = (lw >> ((k & 15) << 1)) & 3u;
            const uint32_t hi = ((__ldg(&hi1[b]) >> k) & 1u) << 2;
            out[i] = kNf3LutDev[lo | hi] * sc;
        }
    } else if (eff_dtype == MXW_DTYPE_IQ3_300) {
        const uint8_t* is0 = static_cast<const uint8_t*>(ep0) + static_cast<size_t>(phys_row) * nsb * 32;
        const uint8_t* aux = static_cast<const uint8_t*>(ep2);
        const int8_t* lut = reinterpret_cast<const int8_t*>(aux);
        const uint32_t* ksc = static_cast<const uint32_t*>(ep1) + static_cast<size_t>(phys_row) * nsb * (meta16 ? 4u : 1u);
        const uint32_t* s123 = meta16 ? ksc : (reinterpret_cast<const uint32_t*>(aux + 512) + static_cast<size_t>(phys_row) * nsb * 3);
        for (int i = tid; i < H; i += blockDim.x) {
            const int sb = i >> 7;
            const int sub = (i >> 5) & 3;
            const int g = (i >> 2) & 31;
            const int lane4 = i & 3;
            const uint32_t ks_w = meta16 ? __ldg(&ksc[sb * 4 + 3]) : __ldg(&ksc[sb]);
            const float sc = k32_subscale(ks_w, sub) * (1.0f / 127.0f);
            const uint8_t byte = __ldg(&is0[sb * 32 + g]);
            float v = static_cast<float>(__ldg(&lut[(byte & 0x7Fu) * 4u + lane4]));
            uint32_t neg = 0u;
            if (lane4 == 0) neg = (byte >> 7) & 1u;
            else neg = (__ldg(&s123[sb * (meta16 ? 4 : 3) + (lane4 - 1)]) >> g) & 1u;
            if (neg) v = -v;
            out[i] = v * sc;
        }
    } else if (eff_dtype == MXW_DTYPE_CF3_300) {
        const uint2* lo = static_cast<const uint2*>(ep0) + static_cast<size_t>(phys_row) * nb;
        const uint32_t* ksc = static_cast<const uint32_t*>(ep1) + static_cast<size_t>(phys_row) * nsb * (meta16 ? 4u : 1u);
        const uint32_t* p2p = meta16 ? ksc : (static_cast<const uint32_t*>(ep2) + static_cast<size_t>(phys_row) * nsb * 3);
        const int p2_stride = meta16 ? 4 : 3;
        for (int i = tid; i < H; i += blockDim.x) {
            const int b = i >> 5;
            const int sb = b >> 2;
            const int sub = b & 3;
            const int k = i & 31;
            const int g = k >> 2;
            const int lane4 = k & 3;
            const uint32_t ks_w = meta16 ? __ldg(&ksc[sb * 4 + 3]) : __ldg(&ksc[sb]);
            const float sc = uf12_4x5_subscale(ks_w, sub) * MXW_CF3_INV_NORM;
            const uint2 w01 = __ldg(&lo[b]);
            uint32_t w2_24;
            if (sub < 3) {
                w2_24 = __ldg(&p2p[sb * p2_stride + sub]) & 0x00FFFFFFu;
            } else {
                const uint32_t x0 = __ldg(&p2p[sb * p2_stride + 0]);
                const uint32_t x1 = __ldg(&p2p[sb * p2_stride + 1]);
                const uint32_t x2 = __ldg(&p2p[sb * p2_stride + 2]);
                w2_24 = (x0 >> 24) | ((x1 >> 16) & 0xFF00u) | ((x2 >> 8) & 0xFF0000u);
            }
            const uint32_t cw = w2_24 << 2;
            const uint32_t sh = 2u + 3u * static_cast<uint32_t>(g);
            uint32_t q;
            if (lane4 == 0)      q = (w01.x >> sh) & 7u;
            else if (lane4 == 1) q = (w01.y >> sh) & 7u;
            else if (lane4 == 2) q = (cw >> sh) & 7u;
            else {
                const uint32_t pw = w01.x ^ w01.y ^ cw;
                const uint32_t src_w = (g < 4) ? w01.x : w01.y;
                const int gl = g & 3;
                const uint32_t hi2 = (gl == 0) ? (src_w & 3u) : ((src_w >> (24 + gl * 2)) & 3u);
                q = (hi2 << 1) | ((pw >> sh) & 1u);
            }
            out[i] = cf3_shape(static_cast<float>(q) - 3.5f) * sc;
        }
    } else if (eff_dtype == MXW_DTYPE_CF3_K32) {
        const uint2* lo = static_cast<const uint2*>(ep0) + static_cast<size_t>(phys_row) * nb;
        const uint32_t* ksc = static_cast<const uint32_t*>(ep1) + static_cast<size_t>(phys_row) * nsb;
        const uint32_t* w2p = static_cast<const uint32_t*>(ep2) + static_cast<size_t>(phys_row) * nb;
        for (int i = tid; i < H; i += blockDim.x) {
            const int b = i >> 5;
            const int k = i & 31;
            const float sc = uf12_4x5_subscale(__ldg(&ksc[b >> 2]), b & 3) * MXW_CF3_INV_NORM;
            const uint2 w01 = __ldg(&lo[b]);
            const uint32_t w2 = __ldg(&w2p[b]);
            uint32_t q;
            if (k < 10)      q = (w01.x >> (2 + 3 * k)) & 7u;
            else if (k < 20) q = (w01.y >> (2 + 3 * (k - 10))) & 7u;
            else if (k < 30) q = (w2    >> (2 + 3 * (k - 20))) & 7u;
            else if (k == 30) q = (w01.x & 3u) | ((w2 & 1u) << 2);
            else              q = (w01.y & 3u) | ((w2 & 2u) << 1);
            out[i] = cf3_shape(static_cast<float>(q) - 3.5f) * sc;
        }
    }
}

__global__ void __launch_bounds__(V3_THREADS, 2)
k_embed_lookup_v3(int dtype, const void* p0, const void* p1, const void* p2,
                  MxwTieredVocabLayout L, MxwTieredVocabV4Layout L4, int token, int V, float* out, int H, bool meta16) {
    dequant_row_device(dtype, p0, p1, p2, L, L4, token, V, out, H, meta16);
}

__global__ void __launch_bounds__(V3_THREADS, 2)
k_embed_lookup_batched_v3(int dtype, const void* p0, const void* p1, const void* p2,
                          MxwTieredVocabLayout L, MxwTieredVocabV4Layout L4, const uint32_t* __restrict__ tokens,
                          int V, float* out, int H, bool meta16) {
    const int c = blockIdx.x;
    const int tok = static_cast<int>(__ldg(&tokens[c]));
    dequant_row_device(dtype, p0, p1, p2, L, L4, tok, V, out + static_cast<size_t>(c) * H, H, meta16);
}

__global__ void __launch_bounds__(V3_THREADS, 2)
k_embed_lookup_verify_v3(int dtype, const void* p0, const void* p1, const void* p2,
                         MxwTieredVocabLayout L, MxwTieredVocabV4Layout L4,
                         uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                         int V, float* out, int H, bool meta16) {
    const int c = blockIdx.x;
    const uint32_t tok = (c == 0) ? t0 : (c == 1) ? t1 : (c == 2) ? t2 : t3;
    dequant_row_device(dtype, p0, p1, p2, L, L4, static_cast<int>(tok), V,
                       out + static_cast<size_t>(c) * H, H, meta16);
}

// ============================================================================
// 3. Single-Token Decode GEMV (B = 1) — Register-Resident K-Segmentation
//    Fixed 16 rows/CTA (8 warps x R=2 rows/warp), 0 global RMW, <= 32 KiB Smem.
// ============================================================================

// Per-dtype segment dot accumulation for 2 rows (row0, row1 = row0 + dr_row).
// 4-lane cooperative superblock metadata loads (IQ3_300, NF3_K32, Q4_K32, Q5_K32) eliminate
// redundant strided __ldg traffic and coalesce idx_sign0 / lo2 / hi1 / qs across all 32 lanes.
template <int DTYPE, bool META16 = false>
__device__ __forceinline__ void seg_dot2_v3(const void* p0, const void* p1, const void* p2,
                                            int row0, int row1, int nb_total, int b_start, int nb_seg,
                                            const float4* xs4, int lane,
                                            const uint32_t* smem_lut,
                                            float& acc0, float& acc1) {
    const int lane16 = lane & 15;
    const int sw = lane16 & 7;
    const int nsb_total = nb_total >> 2;
    const int base_lane = lane & ~3;
    const int sub = lane & 3;

    if constexpr (DTYPE == MXW_DTYPE_Q4_K32) {
        const uint4* qs = static_cast<const uint4*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint32_t ks_p = 0u;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                q0 = __ldg(&qs[r0_b + bg]);
                q1 = __ldg(&qs[r1_b + bg]);
                if (sub == 0)      ks_p = __ldg(&ksc[r0_sb + sb]);
                else if (sub == 1) ks_p = __ldg(&ksc[r1_sb + sb]);
            }
            const uint32_t ks0 = __shfl_sync(0xffffffffu, ks_p, base_lane | 0);
            const uint32_t ks1 = __shfl_sync(0xffffffffu, ks_p, base_lane | 1);
            if (valid) {
                const float4* xb4 = xs4 + (bl << 3);
                float d0, d1;
                block_dot2_q4(q0, q1, xb4, sw, d0, d1);
                acc0 = fmaf(k32_subscale(ks0, sub), d0, acc0);
                acc1 = fmaf(k32_subscale(ks1, sub), d1, acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_K32) {
        const uint4* lo4 = static_cast<const uint4*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint32_t ks_p = 0u, h0 = 0u, h1 = 0u;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                q0 = __ldg(&lo4[r0_b + bg]);
                h0 = __ldg(&hi1[r0_b + bg]);
                q1 = __ldg(&lo4[r1_b + bg]);
                h1 = __ldg(&hi1[r1_b + bg]);
                if (sub == 0)      ks_p = __ldg(&ksc[r0_sb + sb]);
                else if (sub == 1) ks_p = __ldg(&ksc[r1_sb + sb]);
            }
            const uint32_t ks0 = __shfl_sync(0xffffffffu, ks_p, base_lane | 0);
            const uint32_t ks1 = __shfl_sync(0xffffffffu, ks_p, base_lane | 1);
            if (valid) {
                const float4* xb4 = xs4 + (bl << 3);
                acc0 = fmaf(k32_subscale(ks0, sub), block_dot_q5(q0, h0, xb4, sw), acc0);
                acc1 = fmaf(k32_subscale(ks1, sub), block_dot_q5(q1, h1, xb4, sw), acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_S32_F16) {
        const uint4* lo4 = static_cast<const uint4*>(p0);
        const uint16_t* sc16 = static_cast<const uint16_t*>(p1);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
#pragma unroll 1
        for (int bl = lane16; bl < nb_seg; bl += 16) {
            const int bg = b_start + bl;
            const float4* xb4 = xs4 + (bl << 3);
            const uint4 q0 = __ldg(&lo4[r0_b + bg]);
            const uint32_t h0 = __ldg(&hi1[r0_b + bg]);
            const float s0 = fp16_u16_to_f32(__ldg(&sc16[r0_b + bg]));
            acc0 = fmaf(s0, block_dot_q5(q0, h0, xb4, sw), acc0);
            const uint4 q1 = __ldg(&lo4[r1_b + bg]);
            const uint32_t h1 = __ldg(&hi1[r1_b + bg]);
            const float s1 = fp16_u16_to_f32(__ldg(&sc16[r1_b + bg]));
            acc1 = fmaf(s1, block_dot_q5(q1, h1, xb4, sw), acc1);
        }
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        const uint2* lo2 = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
        const float nf3_reg = kNf3LutDev[lane & 7];
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint32_t ks_p = 0u, h0 = 0u, h1 = 0u;
            uint2 q0 = make_uint2(0u, 0u);
            uint2 q1 = make_uint2(0u, 0u);
            if (valid) {
                q0 = __ldg(&lo2[r0_b + bg]);
                h0 = __ldg(&hi1[r0_b + bg]);
                q1 = __ldg(&lo2[r1_b + bg]);
                h1 = __ldg(&hi1[r1_b + bg]);
                if (sub == 0)      ks_p = __ldg(&ksc[r0_sb + sb]);
                else if (sub == 1) ks_p = __ldg(&ksc[r1_sb + sb]);
            }
            const uint32_t ks0 = __shfl_sync(0xffffffffu, ks_p, base_lane | 0);
            const uint32_t ks1 = __shfl_sync(0xffffffffu, ks_p, base_lane | 1);
            const float4* xb4 = xs4 + ((valid ? bl : 0) << 3);
            float d0, d1;
            block_dot2_nf3_shfl(q0, h0, q1, h1, xb4, sw, nf3_reg, d0, d1);
            if (valid) {
                acc0 = fmaf(k32_subscale(ks0, sub), d0, acc0);
                acc1 = fmaf(k32_subscale(ks1, sub), d1, acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        const uint2* is0 = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* s123 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2) + 512);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
        const int sh = sub << 3;
        constexpr float kInv127 = 1.0f / 127.0f;
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
            uint32_t meta0 = 0u, meta1 = 0u;
            if (valid) {
                q0 = __ldg(&is0[r0_b + bg]);
                q1 = __ldg(&is0[r1_b + bg]);
                if constexpr (META16) {
                    const size_t sb0_base = (b_start + bl0) >> 2;
                    meta0 = __ldg(&ksc[(r0_sb + sb0_base) * 4 + lane16]);
                    meta1 = __ldg(&ksc[(r1_sb + sb0_base) * 4 + lane16]);
                } else {
                    const int sb = bg >> 2;
                    const size_t sb0 = r0_sb + sb;
                    const size_t sb1 = r1_sb + sb;
                    meta0 = (sub < 3) ? __ldg(&s123[sb0 * 3 + sub]) : __ldg(&ksc[sb0]);
                    meta1 = (sub < 3) ? __ldg(&s123[sb1 * 3 + sub]) : __ldg(&ksc[sb1]);
                }
            }
            const uint32_t s1_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 0) >> sh;
            const uint32_t s2_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 1) >> sh;
            const uint32_t s3_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 2) >> sh;
            const uint32_t ks_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 3);
            const uint32_t s1_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 0) >> sh;
            const uint32_t s2_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 1) >> sh;
            const uint32_t s3_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 2) >> sh;
            const uint32_t ks_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 3);
            if (valid) {
                const float4* xb4 = xs4 + (bl << 3);
                float d0, d1;
                block_dot2_iq3(q0, s1_0, s2_0, s3_0, q1, s1_1, s2_1, s3_1, xb4, sw, smem_lut, d0, d1);
                acc0 = fmaf(k32_subscale(ks_0, sub) * kInv127, d0, acc0);
                acc1 = fmaf(k32_subscale(ks_1, sub) * kInv127, d1, acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_300) {
        const uint2* lo = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* p2p = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
            uint32_t meta0 = 0u, meta1 = 0u;
            if (valid) {
                q0 = __ldg(&lo[r0_b + bg]);
                q1 = __ldg(&lo[r1_b + bg]);
                if constexpr (META16) {
                    const size_t sb0_base = (b_start + bl0) >> 2;
                    meta0 = __ldg(&ksc[(r0_sb + sb0_base) * 4 + lane16]);
                    meta1 = __ldg(&ksc[(r1_sb + sb0_base) * 4 + lane16]);
                } else {
                    const int sb = bg >> 2;
                    const size_t sb0 = r0_sb + sb;
                    const size_t sb1 = r1_sb + sb;
                    meta0 = (sub < 3) ? __ldg(&p2p[sb0 * 3 + sub]) : __ldg(&ksc[sb0]);
                    meta1 = (sub < 3) ? __ldg(&p2p[sb1 * 3 + sub]) : __ldg(&ksc[sb1]);
                }
            }
            const uint32_t p2_0a = __shfl_sync(0xffffffffu, meta0, base_lane | 0);
            const uint32_t p2_0b = __shfl_sync(0xffffffffu, meta0, base_lane | 1);
            const uint32_t p2_0c = __shfl_sync(0xffffffffu, meta0, base_lane | 2);
            const uint32_t ks_0  = __shfl_sync(0xffffffffu, meta0, base_lane | 3);
            const uint32_t p2_1a = __shfl_sync(0xffffffffu, meta1, base_lane | 0);
            const uint32_t p2_1b = __shfl_sync(0xffffffffu, meta1, base_lane | 1);
            const uint32_t p2_1c = __shfl_sync(0xffffffffu, meta1, base_lane | 2);
            const uint32_t ks_1  = __shfl_sync(0xffffffffu, meta1, base_lane | 3);
            if (valid) {
                const uint32_t w2_0 = (sub < 3) ? (meta0 & 0x00FFFFFFu)
                    : ((p2_0a >> 24) | ((p2_0b >> 16) & 0xFF00u) | ((p2_0c >> 8) & 0xFF0000u));
                const uint32_t w2_1 = (sub < 3) ? (meta1 & 0x00FFFFFFu)
                    : ((p2_1a >> 24) | ((p2_1b >> 16) & 0xFF00u) | ((p2_1c >> 8) & 0xFF0000u));
                const float4* xb4 = xs4 + (bl << 3);
                float d0, d1;
                block_dot2_cf3_300(q0, w2_0, q1, w2_1, xb4, sw, d0, d1);
                acc0 = fmaf(uf12_4x5_subscale(ks_0, sub) * MXW_CF3_INV_NORM, d0, acc0);
                acc1 = fmaf(uf12_4x5_subscale(ks_1, sub) * MXW_CF3_INV_NORM, d1, acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_K32) {
        const uint2* lo = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* w2p = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
            uint32_t w2_0 = 0u, w2_1 = 0u, ks_p = 0u;
            if (valid) {
                q0 = __ldg(&lo[r0_b + bg]);
                w2_0 = __ldg(&w2p[r0_b + bg]);
                q1 = __ldg(&lo[r1_b + bg]);
                w2_1 = __ldg(&w2p[r1_b + bg]);
                if (sub == 0)      ks_p = __ldg(&ksc[r0_sb + sb]);
                else if (sub == 1) ks_p = __ldg(&ksc[r1_sb + sb]);
            }
            const uint32_t ks_0 = __shfl_sync(0xffffffffu, ks_p, base_lane | 0);
            const uint32_t ks_1 = __shfl_sync(0xffffffffu, ks_p, base_lane | 1);
            if (valid) {
                const float4* xb4 = xs4 + (bl << 3);
                float d0, d1;
                block_dot2_cf3_k32(q0, w2_0, q1, w2_1, xb4, sw, d0, d1);
                acc0 = fmaf(uf12_4x5_subscale(ks_0, sub) * MXW_CF3_INV_NORM, d0, acc0);
                acc1 = fmaf(uf12_4x5_subscale(ks_1, sub) * MXW_CF3_INV_NORM, d1, acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP16) {
        const uint4* hp = static_cast<const uint4*>(p0);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total * 4;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total * 4;
#pragma unroll 1
        for (int bl = lane16; bl < nb_seg; bl += 16) {
            const int bg = b_start + bl;
            const float4* xb4 = xs4 + (bl << 3);
            acc0 += block_dot_fp16(hp + r0_b + static_cast<size_t>(bg) * 4, xb4, sw);
            acc1 += block_dot_fp16(hp + r1_b + static_cast<size_t>(bg) * 4, xb4, sw);
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP32) {
        const float4* wp = static_cast<const float4*>(p0);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total * 8;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total * 8;
#pragma unroll 1
        for (int bl = lane16; bl < nb_seg; bl += 16) {
            const int bg = b_start + bl;
            const float4* xb4 = xs4 + (bl << 3);
            acc0 += block_dot_fp32(wp + r0_b + static_cast<size_t>(bg) * 8, xb4, sw);
            acc1 += block_dot_fp32(wp + r1_b + static_cast<size_t>(bg) * 8, xb4, sw);
        }
    }
}

template <int DTYPE, bool USE_NORM, bool USE_RESID, bool USE_INVMAP, bool SINGLE_SEG = true, bool META16 = false, int MIN_BLOCKS = (DTYPE == MXW_DTYPE_FP32) ? 2 : 3>
__global__ void __launch_bounds__(V3_THREADS, MIN_BLOCKS)
k_gemv_v3_f32(const void* p0, const void* p1, const void* p2,
              const float* __restrict__ x, const float* __restrict__ norm_w,
              const float* resid, const uint32_t* __restrict__ inv_map,
              float* y, int M, int K, int k_seg, float eps) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ float smem_red[V3_WARPS];
    __shared__ uint32_t smem_lut[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut, p2);
    }

    const int hw_id = threadIdx.x >> 4;
    const int lane  = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);

    if constexpr (SINGLE_SEG) {
        if constexpr (USE_NORM) {
            stage_x_single_normed(dyn_xs4, x, norm_w, K, eps, smem_red);
        } else {
            stage_x_seg(dyn_xs4, x, 0, K);
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
            const int row0 = (tile * (V3_WARPS * 2) + hw_id) * 2;
            if (row0 < M) {
                const int r1_c = (row0 + 1 < M) ? (row0 + 1) : row0;
                float acc0 = 0.0f, acc1 = 0.0f;
                seg_dot2_v3<DTYPE, META16>(p0, p1, p2, row0, r1_c, nb_total, 0, nb_total,
                                           dyn_xs4, lane, smem_lut, acc0, acc1);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                    acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
                }
                if (lane16 == 0) {
                    if constexpr (USE_RESID) {
                        acc0 += resid[row0];
                        if (row0 + 1 < M) acc1 += resid[row0 + 1];
                    }
                    if constexpr (USE_INVMAP) {
                        y[__ldg(&inv_map[row0])] = acc0;
                        if (row0 + 1 < M) y[__ldg(&inv_map[row0 + 1])] = acc1;
                    } else {
                        y[row0] = acc0;
                        if (row0 + 1 < M) y[row0 + 1] = acc1;
                    }
                }
            }
        }
    } else {
        const int row0 = (static_cast<int>(blockIdx.x) * (V3_WARPS * 2) + hw_id) * 2;
        float inv = 1.0f;
        if constexpr (USE_NORM) {
            inv = compute_rmsnorm_inv(x, K, eps, smem_red);
        }

        float acc0 = 0.0f, acc1 = 0.0f;
        const int r0_clamped = (row0 < M) ? row0 : (M - 1);
        const int r1_clamped = (row0 + 1 < M) ? (row0 + 1) : r0_clamped;

#pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += k_seg) {
            const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
            if constexpr (USE_NORM) {
                stage_x_seg_normed(dyn_xs4, x, norm_w, inv, k0, k_len);
            } else {
                stage_x_seg(dyn_xs4, x, k0, k_len);
            }
            __syncthreads();

            if (row0 < M) {
                seg_dot2_v3<DTYPE, META16>(p0, p1, p2, r0_clamped, r1_clamped, nb_total, k0 >> 5, k_len >> 5,
                                           dyn_xs4, lane, smem_lut, acc0, acc1);
            }
            if (k0 + k_seg < K) __syncthreads();
        }

        if (row0 < M) {
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane16 == 0) {
                if constexpr (USE_RESID) {
                    acc0 += resid[row0];
                    if (row0 + 1 < M) acc1 += resid[row0 + 1];
                }
                if constexpr (USE_INVMAP) {
                    y[__ldg(&inv_map[row0])] = acc0;
                    if (row0 + 1 < M) y[__ldg(&inv_map[row0 + 1])] = acc1;
                } else {
                    y[row0] = acc0;
                    if (row0 + 1 < M) y[row0 + 1] = acc1;
                }
            }
        }
    }
}

// Horizontal launch-reduction pair GEMV (B=1, K <= 4096, persistent CTA grid)
template <int DTYPE, bool META16 = false, int MIN_BLOCKS = 3>
__global__ void __launch_bounds__(V3_THREADS, MIN_BLOCKS)
k_gemv_pair_v3_f32(const void* a_p0, const void* a_p1, const void* a_p2,
                   const void* b_p0, const void* b_p1, const void* b_p2,
                   const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                   int M0, int M1, int K) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ uint32_t smem_lut_a[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ uint32_t smem_lut_b[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut_a, a_p2);
        init_smem_iq3_lut(smem_lut_b, b_p2);
    }
    stage_x_seg(dyn_xs4, x, 0, K);
    __syncthreads();

    const int hw_id = threadIdx.x >> 4;
    const int lane  = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int tiles0 = (M0 + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
    const int tiles1 = (M1 + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
    const int total_tiles = tiles0 + tiles1;

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const bool is_b = (tile >= tiles0);
        const int local_tile = is_b ? (tile - tiles0) : tile;
        const int M_cur = is_b ? M1 : M0;
        const int row0 = (local_tile * (V3_WARPS * 2) + hw_id) * 2;
        if (row0 < M_cur) {
            const int r1_c = (row0 + 1 < M_cur) ? (row0 + 1) : row0;
            float acc0 = 0.0f, acc1 = 0.0f;
            if (!is_b) {
                seg_dot2_v3<DTYPE, META16>(a_p0, a_p1, a_p2, row0, r1_c, nb_total, 0, nb_total,
                                           dyn_xs4, lane, smem_lut_a, acc0, acc1);
            } else {
                seg_dot2_v3<DTYPE, META16>(b_p0, b_p1, b_p2, row0, r1_c, nb_total, 0, nb_total,
                                           dyn_xs4, lane, smem_lut_b, acc0, acc1);
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane16 == 0) {
                float* dst = is_b ? y1 : y0;
                dst[row0] = acc0;
                if (row0 + 1 < M_cur) dst[row0 + 1] = acc1;
            }
        }
    }
}

// ============================================================================
// 3b. Single-Token Fused Gate/Up + SwiGLU (B = 1) — Persistent CTA Grid
//     IQ3_300 path: joint R=4 (g0, g1, u0, u1) loop sharing 1x xs4 Smem load,
//     4-way bank-replicated LUT (0 bank conflicts) + LOP3.b32 unpack + reg prefetch.
// ============================================================================

__device__ __forceinline__ void block_dot4_iq3_gateup_lop3(
    const uint2& gq0, uint32_t gs1_0, uint32_t gs2_0, uint32_t gs3_0,
    const uint2& gq1, uint32_t gs1_1, uint32_t gs2_1, uint32_t gs3_1,
    const uint2& uq0, uint32_t us1_0, uint32_t us2_0, uint32_t us3_0,
    const uint2& uq1, uint32_t us1_1, uint32_t us2_1, uint32_t us3_1,
    const float4* xb4, int sw, int bank,
    const uint32_t lut_g[128][4], const uint32_t lut_u[128][4],
    float& dg0, float& dg1, float& du0, float& du1) {
    dg0 = 0.0f; dg1 = 0.0f; du0 = 0.0f; du1 = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const uint32_t wga = (h == 0) ? gq0.x : gq0.y;
        const uint32_t wgb = (h == 0) ? gq1.x : gq1.y;
        const uint32_t wua = (h == 0) ? uq0.x : uq0.y;
        const uint32_t wub = (h == 0) ? uq1.x : uq1.y;
        const int ssh = (h == 0) ? 28 : 24;
        const uint32_t gs1a = gs1_0 << ssh, gs2a = gs2_0 << ssh, gs3a = gs3_0 << ssh;
        const uint32_t gs1b = gs1_1 << ssh, gs2b = gs2_1 << ssh, gs3b = gs3_1 << ssh;
        const uint32_t us1a = us1_0 << ssh, us2a = us2_0 << ssh, us3a = us3_0 << ssh;
        const uint32_t us1b = us1_1 << ssh, us2b = us2_1 << ssh, us3b = us3_1 << ssh;
        const int g0 = h * 4;
        {
            const float4 xv = xb4[(g0 + 0) ^ sw];
            dg0 = dot4_iq3_group_acc_lop3((wga >>  0) & 0xFFu, gs1a << 3, gs2a << 3, gs3a << 3, xv, lut_g, bank, dg0);
            dg1 = dot4_iq3_group_acc_lop3((wgb >>  0) & 0xFFu, gs1b << 3, gs2b << 3, gs3b << 3, xv, lut_g, bank, dg1);
            du0 = dot4_iq3_group_acc_lop3((wua >>  0) & 0xFFu, us1a << 3, us2a << 3, us3a << 3, xv, lut_u, bank, du0);
            du1 = dot4_iq3_group_acc_lop3((wub >>  0) & 0xFFu, us1b << 3, us2b << 3, us3b << 3, xv, lut_u, bank, du1);
        }
        {
            const float4 xv = xb4[(g0 + 1) ^ sw];
            dg0 = dot4_iq3_group_acc_lop3((wga >>  8) & 0xFFu, gs1a << 2, gs2a << 2, gs3a << 2, xv, lut_g, bank, dg0);
            dg1 = dot4_iq3_group_acc_lop3((wgb >>  8) & 0xFFu, gs1b << 2, gs2b << 2, gs3b << 2, xv, lut_g, bank, dg1);
            du0 = dot4_iq3_group_acc_lop3((wua >>  8) & 0xFFu, us1a << 2, us2a << 2, us3a << 2, xv, lut_u, bank, du0);
            du1 = dot4_iq3_group_acc_lop3((wub >>  8) & 0xFFu, us1b << 2, us2b << 2, us3b << 2, xv, lut_u, bank, du1);
        }
        {
            const float4 xv = xb4[(g0 + 2) ^ sw];
            dg0 = dot4_iq3_group_acc_lop3((wga >> 16) & 0xFFu, gs1a << 1, gs2a << 1, gs3a << 1, xv, lut_g, bank, dg0);
            dg1 = dot4_iq3_group_acc_lop3((wgb >> 16) & 0xFFu, gs1b << 1, gs2b << 1, gs3b << 1, xv, lut_g, bank, dg1);
            du0 = dot4_iq3_group_acc_lop3((wua >> 16) & 0xFFu, us1a << 1, us2a << 1, us3a << 1, xv, lut_u, bank, du0);
            du1 = dot4_iq3_group_acc_lop3((wub >> 16) & 0xFFu, us1b << 1, us2b << 1, us3b << 1, xv, lut_u, bank, du1);
        }
        {
            const float4 xv = xb4[(g0 + 3) ^ sw];
            dg0 = dot4_iq3_group_acc_lop3((wga >> 24) & 0xFFu, gs1a,      gs2a,      gs3a,      xv, lut_g, bank, dg0);
            dg1 = dot4_iq3_group_acc_lop3((wgb >> 24) & 0xFFu, gs1b,      gs2b,      gs3b,      xv, lut_g, bank, dg1);
            du0 = dot4_iq3_group_acc_lop3((wua >> 24) & 0xFFu, us1a,      us2a,      us3a,      xv, lut_u, bank, du0);
            du1 = dot4_iq3_group_acc_lop3((wub >> 24) & 0xFFu, us1b,      us2b,      us3b,      xv, lut_u, bank, du1);
        }
    }
}

template <bool META16>
__device__ __forceinline__ void seg_dot4_gateup_iq3_b1(
    const void* gp0, const void* gp1, const void* gp2,
    const void* up0, const void* up1, const void* up2,
    int row0, int row1, int nb_total, int b_start, int nb_seg,
    const float4* xs4, int lane,
    const uint32_t lut_g[128][4], const uint32_t lut_u[128][4],
    float& g0, float& g1, float& u0, float& u1) {
    const int lane16 = lane & 15;
    const int sw = lane16 & 7;
    const int bank = lane & 3;
    const int nsb_total = nb_total >> 2;
    const int base_lane = lane & ~3;
    const int sub = lane & 3;
    const int sh = sub << 3;
    constexpr float kInv127 = 1.0f / 127.0f;

    const uint2* gis0 = static_cast<const uint2*>(gp0);
    const uint32_t* gksc = static_cast<const uint32_t*>(gp1);
    const uint32_t* gs123 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(gp2) + 512);
    const uint2* uis0 = static_cast<const uint2*>(up0);
    const uint32_t* uksc = static_cast<const uint32_t*>(up1);
    const uint32_t* us123 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(up2) + 512);

    const size_t r0_b  = static_cast<size_t>(row0) * nb_total;
    const size_t r1_b  = static_cast<size_t>(row1) * nb_total;
    const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
    const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;

    auto load_step = [&](int bl0, uint2& gq0, uint2& gq1, uint2& uq0, uint2& uq1,
                         uint32_t& gm0, uint32_t& gm1, uint32_t& um0, uint32_t& um1) {
        const int bl = bl0 + lane16;
        if (bl < nb_seg) {
            const int bg = b_start + bl;
            gq0 = __ldg(&gis0[r0_b + bg]);
            gq1 = __ldg(&gis0[r1_b + bg]);
            uq0 = __ldg(&uis0[r0_b + bg]);
            uq1 = __ldg(&uis0[r1_b + bg]);
            if constexpr (META16) {
                const size_t sb0_base = (b_start + bl0) >> 2;
                gm0 = __ldg(&gksc[(r0_sb + sb0_base) * 4 + lane16]);
                gm1 = __ldg(&gksc[(r1_sb + sb0_base) * 4 + lane16]);
                um0 = __ldg(&uksc[(r0_sb + sb0_base) * 4 + lane16]);
                um1 = __ldg(&uksc[(r1_sb + sb0_base) * 4 + lane16]);
            } else {
                const int sb = bg >> 2;
                const size_t sb0 = r0_sb + sb;
                const size_t sb1 = r1_sb + sb;
                gm0 = (sub < 3) ? __ldg(&gs123[sb0 * 3 + sub]) : __ldg(&gksc[sb0]);
                gm1 = (sub < 3) ? __ldg(&gs123[sb1 * 3 + sub]) : __ldg(&gksc[sb1]);
                um0 = (sub < 3) ? __ldg(&us123[sb0 * 3 + sub]) : __ldg(&uksc[sb0]);
                um1 = (sub < 3) ? __ldg(&us123[sb1 * 3 + sub]) : __ldg(&uksc[sb1]);
            }
        } else {
            gq0 = make_uint2(0u, 0u); gq1 = make_uint2(0u, 0u);
            uq0 = make_uint2(0u, 0u); uq1 = make_uint2(0u, 0u);
            gm0 = 0u; gm1 = 0u; um0 = 0u; um1 = 0u;
        }
    };

    if (nb_seg <= 0) return;
    uint2 gq0, gq1, uq0, uq1;
    uint32_t gm0, gm1, um0, um1;
    load_step(0, gq0, gq1, uq0, uq1, gm0, gm1, um0, um1);

#pragma unroll 1
    for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
        const uint2 cgq0 = gq0, cgq1 = gq1, cuq0 = uq0, cuq1 = uq1;
        const uint32_t cgm0 = gm0, cgm1 = gm1, cum0 = um0, cum1 = um1;
        if (bl0 + 16 < nb_seg) {
            load_step(bl0 + 16, gq0, gq1, uq0, uq1, gm0, gm1, um0, um1);
        }
        const uint32_t gs1_0 = __shfl_sync(0xffffffffu, cgm0, base_lane | 0) >> sh;
        const uint32_t gs2_0 = __shfl_sync(0xffffffffu, cgm0, base_lane | 1) >> sh;
        const uint32_t gs3_0 = __shfl_sync(0xffffffffu, cgm0, base_lane | 2) >> sh;
        const uint32_t gks_0 = __shfl_sync(0xffffffffu, cgm0, base_lane | 3);
        const uint32_t gs1_1 = __shfl_sync(0xffffffffu, cgm1, base_lane | 0) >> sh;
        const uint32_t gs2_1 = __shfl_sync(0xffffffffu, cgm1, base_lane | 1) >> sh;
        const uint32_t gs3_1 = __shfl_sync(0xffffffffu, cgm1, base_lane | 2) >> sh;
        const uint32_t gks_1 = __shfl_sync(0xffffffffu, cgm1, base_lane | 3);
        const uint32_t us1_0 = __shfl_sync(0xffffffffu, cum0, base_lane | 0) >> sh;
        const uint32_t us2_0 = __shfl_sync(0xffffffffu, cum0, base_lane | 1) >> sh;
        const uint32_t us3_0 = __shfl_sync(0xffffffffu, cum0, base_lane | 2) >> sh;
        const uint32_t uks_0 = __shfl_sync(0xffffffffu, cum0, base_lane | 3);
        const uint32_t us1_1 = __shfl_sync(0xffffffffu, cum1, base_lane | 0) >> sh;
        const uint32_t us2_1 = __shfl_sync(0xffffffffu, cum1, base_lane | 1) >> sh;
        const uint32_t us3_1 = __shfl_sync(0xffffffffu, cum1, base_lane | 2) >> sh;
        const uint32_t uks_1 = __shfl_sync(0xffffffffu, cum1, base_lane | 3);

        const int bl = bl0 + lane16;
        if (bl < nb_seg) {
            const float4* xb4 = xs4 + (bl << 3);
            float dg0, dg1, du0, du1;
            block_dot4_iq3_gateup_lop3(cgq0, gs1_0, gs2_0, gs3_0, cgq1, gs1_1, gs2_1, gs3_1,
                                       cuq0, us1_0, us2_0, us3_0, cuq1, us1_1, us2_1, us3_1,
                                       xb4, sw, bank, lut_g, lut_u, dg0, dg1, du0, du1);
            g0 = fmaf(k32_subscale(gks_0, sub) * kInv127, dg0, g0);
            g1 = fmaf(k32_subscale(gks_1, sub) * kInv127, dg1, g1);
            u0 = fmaf(k32_subscale(uks_0, sub) * kInv127, du0, u0);
            u1 = fmaf(k32_subscale(uks_1, sub) * kInv127, du1, u1);
        }
    }
}

template <bool META16, bool USE_LOP3 = false>
__device__ __forceinline__ void seg_dot2_iq3_rep(
    const void* p0, const void* p1, const void* p2,
    int row0, int row1, int nb_total, int b_start, int nb_seg,
    const float4* xs4, int lane, const uint32_t lut_rep[128][4],
    float& acc0, float& acc1) {
    const int lane16 = lane & 15;
    const int sw = lane16 & 7;
    const int bank = lane & 3;
    const int nsb_total = nb_total >> 2;
    const int base_lane = lane & ~3;
    const int sub = lane & 3;
    const int sh = sub << 3;
    constexpr float kInv127 = 1.0f / 127.0f;

    const uint2* is0 = static_cast<const uint2*>(p0);
    const uint32_t* ksc = static_cast<const uint32_t*>(p1);
    const uint32_t* s123 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2) + 512);
    const size_t r0_b = static_cast<size_t>(row0) * nb_total;
    const size_t r1_b = static_cast<size_t>(row1) * nb_total;
    const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
    const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;

#pragma unroll 1
    for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
        const int bl = bl0 + lane16;
        const bool valid = (bl < nb_seg);
        const int bg = b_start + bl;
        uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
        uint32_t meta0 = 0u, meta1 = 0u;
        if (valid) {
            q0 = __ldg(&is0[r0_b + bg]);
            q1 = __ldg(&is0[r1_b + bg]);
            if constexpr (META16) {
                const size_t sb0_base = (b_start + bl0) >> 2;
                meta0 = __ldg(&ksc[(r0_sb + sb0_base) * 4 + lane16]);
                meta1 = __ldg(&ksc[(r1_sb + sb0_base) * 4 + lane16]);
            } else {
                const int sb = bg >> 2;
                const size_t sb0 = r0_sb + sb;
                const size_t sb1 = r1_sb + sb;
                meta0 = (sub < 3) ? __ldg(&s123[sb0 * 3 + sub]) : __ldg(&ksc[sb0]);
                meta1 = (sub < 3) ? __ldg(&s123[sb1 * 3 + sub]) : __ldg(&ksc[sb1]);
            }
        }
        const uint32_t s1_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 0) >> sh;
        const uint32_t s2_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 1) >> sh;
        const uint32_t s3_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 2) >> sh;
        const uint32_t ks_0 = __shfl_sync(0xffffffffu, meta0, base_lane | 3);
        const uint32_t s1_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 0) >> sh;
        const uint32_t s2_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 1) >> sh;
        const uint32_t s3_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 2) >> sh;
        const uint32_t ks_1 = __shfl_sync(0xffffffffu, meta1, base_lane | 3);
        if (valid) {
            const float4* xb4 = xs4 + (bl << 3);
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint32_t wa = (h == 0) ? q0.x : q0.y;
                const uint32_t wb = (h == 0) ? q1.x : q1.y;
                const uint32_t s1a = (h == 0) ? (s1_0 << 28) : (s1_0 << 24);
                const uint32_t s2a = (h == 0) ? (s2_0 << 28) : (s2_0 << 24);
                const uint32_t s3a = (h == 0) ? (s3_0 << 28) : (s3_0 << 24);
                const uint32_t s1b = (h == 0) ? (s1_1 << 28) : (s1_1 << 24);
                const uint32_t s2b = (h == 0) ? (s2_1 << 28) : (s2_1 << 24);
                const uint32_t s3b = (h == 0) ? (s3_1 << 28) : (s3_1 << 24);
                const int g0 = h * 4;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 xv = xb4[(g0 + g) ^ sw];
                    const int shift = g << 3;
                    const int s_sh = 3 - g;
                    const uint32_t idx_a = (wa >> shift) & 0xFFu;
                    const uint32_t idx_b = (wb >> shift) & 0xFFu;
                    const uint32_t ua = lut_rep[idx_a & 127u][bank];
                    const uint32_t ub = lut_rep[idx_b & 127u][bank];
                    const float M_bias = 8388608.0f; // 2^23 (raw 0..127, no ^0x80808080u)
                    const uint32_t s1m_a = s1a << s_sh, s2m_a = s2a << s_sh, s3m_a = s3a << s_sh;
                    float va0 = __uint_as_float(__byte_perm(ua, 0x4B000000u, 0x7440)) - M_bias;
                    float va1 = __uint_as_float(__byte_perm(ua, 0x4B000000u, 0x7441)) - M_bias;
                    float va2 = __uint_as_float(__byte_perm(ua, 0x4B000000u, 0x7442)) - M_bias;
                    float va3 = __uint_as_float(__byte_perm(ua, 0x4B000000u, 0x7443)) - M_bias;
                    va0 = __uint_as_float(__float_as_uint(va0) ^ ((idx_a << 24) & 0x80000000u));
                    va1 = __uint_as_float(__float_as_uint(va1) ^ (s1m_a & 0x80000000u));
                    va2 = __uint_as_float(__float_as_uint(va2) ^ (s2m_a & 0x80000000u));
                    va3 = __uint_as_float(__float_as_uint(va3) ^ (s3m_a & 0x80000000u));
                    d0 = fmaf(va0, xv.x, fmaf(va1, xv.y, fmaf(va2, xv.z, fmaf(va3, xv.w, d0))));

                    const uint32_t s1m_b = s1b << s_sh, s2m_b = s2b << s_sh, s3m_b = s3b << s_sh;
                    float vb0 = __uint_as_float(__byte_perm(ub, 0x4B000000u, 0x7440)) - M_bias;
                    float vb1 = __uint_as_float(__byte_perm(ub, 0x4B000000u, 0x7441)) - M_bias;
                    float vb2 = __uint_as_float(__byte_perm(ub, 0x4B000000u, 0x7442)) - M_bias;
                    float vb3 = __uint_as_float(__byte_perm(ub, 0x4B000000u, 0x7443)) - M_bias;
                    vb0 = __uint_as_float(__float_as_uint(vb0) ^ ((idx_b << 24) & 0x80000000u));
                    vb1 = __uint_as_float(__float_as_uint(vb1) ^ (s1m_b & 0x80000000u));
                    vb2 = __uint_as_float(__float_as_uint(vb2) ^ (s2m_b & 0x80000000u));
                    vb3 = __uint_as_float(__float_as_uint(vb3) ^ (s3m_b & 0x80000000u));
                    d1 = fmaf(vb0, xv.x, fmaf(vb1, xv.y, fmaf(vb2, xv.z, fmaf(vb3, xv.w, d1))));
                }
            }
            acc0 = fmaf(k32_subscale(ks_0, sub) * kInv127, d0, acc0);
            acc1 = fmaf(k32_subscale(ks_1, sub) * kInv127, d1, acc1);
        }
    }
}

template <int DTYPE, bool USE_NORM, bool META16 = false, int MIN_BLOCKS = (DTYPE == MXW_DTYPE_FP32) ? 2 : 3>
__global__ void __launch_bounds__(V3_THREADS, MIN_BLOCKS)
k_gateup_swiglu_v3_f32(const void* gp0, const void* gp1, const void* gp2,
                       const void* up0, const void* up1, const void* up2,
                       const float* __restrict__ x, const float* __restrict__ norm_w,
                       float* __restrict__ out, int M, int K, int k_seg, float eps) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ float smem_red[V3_WARPS];
    __shared__ uint32_t smem_lut_g_rep[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1][4];
    __shared__ uint32_t smem_lut_u_rep[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1][4];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut_rep(smem_lut_g_rep, gp2);
        init_smem_iq3_lut_rep(smem_lut_u_rep, up2);
    }

    const int hw_id = threadIdx.x >> 4;
    const int lane  = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);

    if (k_seg >= K) {
        if constexpr (USE_NORM) {
            stage_x_single_normed(dyn_xs4, x, norm_w, K, eps, smem_red);
        } else {
            stage_x_seg(dyn_xs4, x, 0, K);
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
            const int row0 = (tile * (V3_WARPS * 2) + hw_id) * 2;
            if (row0 < M) {
                const int r1_c = (row0 + 1 < M) ? (row0 + 1) : row0;
                float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
                    seg_dot2_iq3_rep<META16, false>(gp0, gp1, gp2, row0, r1_c, nb_total, 0, nb_total,
                                                    dyn_xs4, lane, smem_lut_g_rep, g0, g1);
                    seg_dot2_iq3_rep<META16, false>(up0, up1, up2, row0, r1_c, nb_total, 0, nb_total,
                                                    dyn_xs4, lane, smem_lut_u_rep, u0, u1);
                } else {
                    seg_dot2_v3<DTYPE, META16>(gp0, gp1, gp2, row0, r1_c, nb_total, 0, nb_total,
                                               dyn_xs4, lane, nullptr, g0, g1);
                    seg_dot2_v3<DTYPE, META16>(up0, up1, up2, row0, r1_c, nb_total, 0, nb_total,
                                               dyn_xs4, lane, nullptr, u0, u1);
                }
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    g0 += __shfl_down_sync(0xffffffffu, g0, o);
                    g1 += __shfl_down_sync(0xffffffffu, g1, o);
                    u0 += __shfl_down_sync(0xffffffffu, u0, o);
                    u1 += __shfl_down_sync(0xffffffffu, u1, o);
                }
                if (lane16 == 0) {
                    out[row0] = silu_f32(g0) * u0;
                    if (row0 + 1 < M) out[row0 + 1] = silu_f32(g1) * u1;
                }
            }
        }
        return;
    }

    const int row0 = (static_cast<int>(blockIdx.x) * (V3_WARPS * 2) + hw_id) * 2;
    float inv = 1.0f;
    if constexpr (USE_NORM) {
        inv = compute_rmsnorm_inv(x, K, eps, smem_red);
    }

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    const int r0_c = (row0 < M) ? row0 : (M - 1);
    const int r1_c = (row0 + 1 < M) ? (row0 + 1) : r0_c;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
        if constexpr (USE_NORM) {
            stage_x_seg_normed(dyn_xs4, x, norm_w, inv, k0, k_len);
        } else {
            stage_x_seg(dyn_xs4, x, k0, k_len);
        }
        __syncthreads();

        if (row0 < M) {
            if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
                seg_dot2_iq3_rep<META16, false>(gp0, gp1, gp2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                                                dyn_xs4, lane, smem_lut_g_rep, g0, g1);
                seg_dot2_iq3_rep<META16, false>(up0, up1, up2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                                                dyn_xs4, lane, smem_lut_u_rep, u0, u1);
            } else {
                seg_dot2_v3<DTYPE, META16>(gp0, gp1, gp2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                                           dyn_xs4, lane, nullptr, g0, g1);
                seg_dot2_v3<DTYPE, META16>(up0, up1, up2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                                           dyn_xs4, lane, nullptr, u0, u1);
            }
        }
        if (k0 + k_seg < K) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            g0 += __shfl_down_sync(0xffffffffu, g0, o);
            g1 += __shfl_down_sync(0xffffffffu, g1, o);
            u0 += __shfl_down_sync(0xffffffffu, u0, o);
            u1 += __shfl_down_sync(0xffffffffu, u1, o);
        }
        if (lane16 == 0) {
            out[row0] = silu_f32(g0) * u0;
            if (row0 + 1 < M) out[row0 + 1] = silu_f32(g1) * u1;
        }
    }
}

// ============================================================================
// 3c. Fused Split-Down GEMV (B = 1): Q4_K32 [M, K_hi] + CF3_300 [M, K_lo]
//     Single residual RMW, k_seg <= 3584 (14 KiB Smem -> 3 CTAs/SMM).
// ============================================================================
template <bool META16, int MIN_BLOCKS = 3>
__global__ void __launch_bounds__(V3_THREADS, MIN_BLOCKS)
k_gemv_split_down_v3_f32(const void* hi_p0, const void* hi_p1,
                         const void* lo_p0, const void* lo_p1, const void* lo_p2,
                         const float* __restrict__ x, const float* resid, float* y,
                         int M, int K_hi, int K_lo, int k_seg) {
    extern __shared__ float4 dyn_xs4[];
    const int hw_id  = threadIdx.x >> 4;
    const int lane   = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int row0   = (static_cast<int>(blockIdx.x) * (V3_WARPS * 2) + hw_id) * 2;
    const int r0_c   = (row0 < M) ? row0 : (M - 1);
    const int r1_c   = (row0 + 1 < M) ? (row0 + 1) : r0_c;
    const int nb_hi  = K_hi >> 5;
    const int nb_lo  = K_lo >> 5;

    float acc0 = 0.0f, acc1 = 0.0f;

#pragma unroll 1
    for (int k0 = 0; k0 < K_hi; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K_hi) ? k_seg : (K_hi - k0);
        stage_x_seg(dyn_xs4, x, k0, k_len);
        __syncthreads();
        if (row0 < M) {
            seg_dot2_v3<MXW_DTYPE_Q4_K32, false>(hi_p0, hi_p1, nullptr, r0_c, r1_c, nb_hi,
                                                 k0 >> 5, k_len >> 5, dyn_xs4, lane, nullptr, acc0, acc1);
        }
        __syncthreads();
    }

    const float* x_lo = x + K_hi;
#pragma unroll 1
    for (int k0 = 0; k0 < K_lo; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K_lo) ? k_seg : (K_lo - k0);
        stage_x_seg(dyn_xs4, x_lo, k0, k_len);
        __syncthreads();
        if (row0 < M) {
            seg_dot2_v3<MXW_DTYPE_CF3_300, META16>(lo_p0, lo_p1, lo_p2, r0_c, r1_c, nb_lo,
                                                   k0 >> 5, k_len >> 5, dyn_xs4, lane, nullptr, acc0, acc1);
        }
        if (k0 + k_seg < K_lo) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        if (lane16 == 0) {
            if (resid) {
                acc0 += resid[row0];
                if (row0 + 1 < M) acc1 += resid[row0 + 1];
            }
            y[row0] = acc0;
            if (row0 + 1 < M) y[row0 + 1] = acc1;
        }
    }
}

// ============================================================================
// 3d. Fused SSM in_qkv (Q4_K32) + Causal Conv1d (k=4) + SiLU (B = 1 Decode)
//     Persistent CTA grid, eliminates intermediate d_qkv_ DRAM roundtrip.
// ============================================================================
template <int MIN_BLOCKS = 3>
__global__ void __launch_bounds__(V3_THREADS, MIN_BLOCKS)
k_gemv_q4_conv1d_silu_k4_v3_f32(const void* p0, const void* p1,
                                const float* __restrict__ x,
                                const float* __restrict__ conv_w,
                                const float* __restrict__ conv_bias,
                                float* __restrict__ conv_state,
                                float* __restrict__ out_qkv,
                                int M, int K) {
    extern __shared__ float4 dyn_xs4[];
    stage_x_seg(dyn_xs4, x, 0, K);
    __syncthreads();

    const int hw_id  = threadIdx.x >> 4;
    const int lane   = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
    const float4* cw4 = reinterpret_cast<const float4*>(conv_w);

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = (tile * (V3_WARPS * 2) + hw_id) * 2;
        if (row0 < M) {
            const int r1_c = (row0 + 1 < M) ? (row0 + 1) : row0;
            float acc0 = 0.0f, acc1 = 0.0f;
            seg_dot2_v3<MXW_DTYPE_Q4_K32, false>(p0, p1, nullptr, row0, r1_c, nb_total, 0, nb_total,
                                                 dyn_xs4, lane, nullptr, acc0, acc1);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane16 == 0) {
                {
                    const float4 w = __ldg(&cw4[row0]);
                    const float s0 = conv_state[0 * M + row0];
                    const float s1 = conv_state[1 * M + row0];
                    const float s2 = conv_state[2 * M + row0];
                    float u = conv_bias ? __ldg(&conv_bias[row0]) : 0.0f;
                    u = fmaf(w.x, s0, u);
                    u = fmaf(w.y, s1, u);
                    u = fmaf(w.z, s2, u);
                    u = fmaf(w.w, acc0, u);
                    out_qkv[row0] = silu_f32(u);
                    conv_state[0 * M + row0] = s1;
                    conv_state[1 * M + row0] = s2;
                    conv_state[2 * M + row0] = acc0;
                }
                if (row0 + 1 < M) {
                    const int r1 = row0 + 1;
                    const float4 w = __ldg(&cw4[r1]);
                    const float s0 = conv_state[0 * M + r1];
                    const float s1 = conv_state[1 * M + r1];
                    const float s2 = conv_state[2 * M + r1];
                    float u = conv_bias ? __ldg(&conv_bias[r1]) : 0.0f;
                    u = fmaf(w.x, s0, u);
                    u = fmaf(w.y, s1, u);
                    u = fmaf(w.z, s2, u);
                    u = fmaf(w.w, acc1, u);
                    out_qkv[r1] = silu_f32(u);
                    conv_state[0 * M + r1] = s1;
                    conv_state[1 * M + r1] = s2;
                    conv_state[2 * M + r1] = acc1;
                }
            }
        }
    }
}

// ============================================================================
// 4. Multi-Vector SpecDec GEMV (B in {2, 3, 4}) — R=4 x B Micro-Tiling
//    - Shared xs4 Smem loads (xv[0..B-1]) across 4 rows (or 2 Gate + 2 Up rows)
//    - 256T (2 CTAs/SMM, <= 32 KiB) for B in {2, 3}; 512T (1 CTA/SMM, <= 48 KiB) for B = 4
//    - Single-segment persistent for K = 2560 (all B=2..4); k_seg = 2048 for K > 2560
// ============================================================================

template <int B>
__device__ __forceinline__ void load_xv4(const float4* xs4_base, int seg_stride4,
                                         int bl_off, int jsw, float4 xv[B]) {
#pragma unroll
    for (int v = 0; v < B; ++v) {
        xv[v] = (xs4_base + v * seg_stride4 + bl_off)[jsw];
    }
}

template <int B>
__device__ __forceinline__ void acc4_xv(float w0, float w1, float w2, float w3,
                                        const float4 xv[B], float d[B]) {
#pragma unroll
    for (int v = 0; v < B; ++v) {
        float a = d[v];
        a = fmaf(w0, xv[v].x, a);
        a = fmaf(w1, xv[v].y, a);
        a = fmaf(w2, xv[v].z, a);
        a = fmaf(w3, xv[v].w, a);
        d[v] = a;
    }
}

template <int B>
__device__ __forceinline__ void block_dot4_q4_multi(const uint4 q[4], const float sc[4],
                                                    const float4* xs4_base, int seg_stride4,
                                                    int bl_off, int sw, float acc[4][B]) {
    const float M = 8388616.0f;
    float d[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) d[r][v] = 0.0f;

#pragma unroll
    for (int g = 0; g < 8; ++g) {
        float4 xv[B];
        load_xv4<B>(xs4_base, seg_stride4, bl_off, g ^ sw, xv);
        const int wi = g >> 1;
        const int sh = (g & 1) << 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t w = ((wi == 0) ? q[r].x : (wi == 1) ? q[r].y : (wi == 2) ? q[r].z : q[r].w) >> sh;
            const float w0 = __uint_as_float(((w >>  0) & 0xFu) | 0x4B000000u) - M;
            const float w1 = __uint_as_float(((w >>  4) & 0xFu) | 0x4B000000u) - M;
            const float w2 = __uint_as_float(((w >>  8) & 0xFu) | 0x4B000000u) - M;
            const float w3 = __uint_as_float(((w >> 12) & 0xFu) | 0x4B000000u) - M;
            acc4_xv<B>(w0, w1, w2, w3, xv, d[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) acc[r][v] = fmaf(sc[r], d[r][v], acc[r][v]);
}

template <int B>
__device__ __forceinline__ void block_dot4_q5_multi(const uint4 q[4], const uint32_t hi[4], const float sc[4],
                                                    const float4* xs4_base, int seg_stride4,
                                                    int bl_off, int sw, float acc[4][B]) {
    const float M = 8388624.0f;
    float d[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) d[r][v] = 0.0f;

#pragma unroll
    for (int g = 0; g < 8; ++g) {
        float4 xv[B];
        load_xv4<B>(xs4_base, seg_stride4, bl_off, g ^ sw, xv);
        const int wi = g >> 1;
        const int sh = (g & 1) << 4;
        const int hsh = g << 2;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t w = ((wi == 0) ? q[r].x : (wi == 1) ? q[r].y : (wi == 2) ? q[r].z : q[r].w) >> sh;
            const uint32_t h4 = (hi[r] >> hsh) & 0xFu;
            const float w0 = __uint_as_float((((w >>  0) & 0xFu) | ((h4 & 1u) << 4)) | 0x4B000000u) - M;
            const float w1 = __uint_as_float((((w >>  4) & 0xFu) | ((h4 & 2u) << 3)) | 0x4B000000u) - M;
            const float w2 = __uint_as_float((((w >>  8) & 0xFu) | ((h4 & 4u) << 2)) | 0x4B000000u) - M;
            const float w3 = __uint_as_float((((w >> 12) & 0xFu) | ((h4 & 8u) << 1)) | 0x4B000000u) - M;
            acc4_xv<B>(w0, w1, w2, w3, xv, d[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) acc[r][v] = fmaf(sc[r], d[r][v], acc[r][v]);
}

template <int B>
__device__ __forceinline__ void block_dot4_nf3_shfl_multi(const uint2 lo2[4], const uint32_t hi[4],
                                                          const float sc[4], bool valid,
                                                          const float4* xs4_base, int seg_stride4,
                                                          int bl_off, int sw, float nf3_reg, float acc[4][B]) {
    float d[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) d[r][v] = 0.0f;

#pragma unroll
    for (int g = 0; g < 8; ++g) {
        float4 xv[B];
        load_xv4<B>(xs4_base, seg_stride4, bl_off, g ^ sw, xv);
        const int lsh = (g & 3) << 3;
        const int hsh = g << 2;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t lo8 = ((g < 4) ? lo2[r].x : lo2[r].y) >> lsh;
            const uint32_t hi4 = hi[r] >> hsh;
            const float w0 = __shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 0) & 3u) | ((hi4 & 1u) << 2));
            const float w1 = __shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1));
            const float w2 = __shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 4) & 3u) | ((hi4 & 4u)     ));
            const float w3 = __shfl_sync(0xffffffffu, nf3_reg, ((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1));
            acc4_xv<B>(w0, w1, w2, w3, xv, d[r]);
        }
    }
    if (valid) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int v = 0; v < B; ++v) acc[r][v] = fmaf(sc[r], d[r][v], acc[r][v]);
    }
}

template <int B>
__device__ __forceinline__ void block_dot4_iq3_multi(const uint2 is0[4],
                                                     const uint32_t s1[4], const uint32_t s2[4], const uint32_t s3[4],
                                                     const float sc[4],
                                                     const float4* xs4_base, int seg_stride4,
                                                     int bl_off, int sw,
                                                     const uint32_t* lut01, const uint32_t* lut23,
                                                     float acc[4][B]) {
    float d[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) d[r][v] = 0.0f;
    const float M = 8388736.0f;

#pragma unroll 2
    for (int g = 0; g < 8; ++g) {
        float4 xv[B];
        load_xv4<B>(xs4_base, seg_stride4, bl_off, g ^ sw, xv);
        const int bsh = (g & 3) << 3;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t w = (g < 4) ? is0[r].x : is0[r].y;
            const uint32_t byte = (w >> bsh) & 0xFFu;
            const uint32_t u = (r < 2 ? lut01 : lut23)[byte & 0x7Fu];
            float v0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)) - M;
            float v1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)) - M;
            float v2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)) - M;
            float v3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)) - M;
            v0 = __uint_as_float(__float_as_uint(v0) ^ ((byte & 0x80u) << 24));
            v1 = __uint_as_float(__float_as_uint(v1) ^ ((s1[r] >> g) << 31));
            v2 = __uint_as_float(__float_as_uint(v2) ^ ((s2[r] >> g) << 31));
            v3 = __uint_as_float(__float_as_uint(v3) ^ ((s3[r] >> g) << 31));
            acc4_xv<B>(v0, v1, v2, v3, xv, d[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) acc[r][v] = fmaf(sc[r], d[r][v], acc[r][v]);
}

template <int B, int S>
__device__ __forceinline__ void cf3_300_group4_multi(const uint2 lo[4], const uint32_t cw[4], const uint32_t dw[4],
                                                     const float4 xv[B], float d[4][B]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float w0 = cf3_shape(cf3_extract_u<S>(lo[r].x));
        const float w1 = cf3_shape(cf3_extract_u<S>(lo[r].y));
        const float w2 = cf3_shape(cf3_extract_u<S>(cw[r]));
        const float w3 = cf3_shape(cf3_extract_u<S>(dw[r]));
        acc4_xv<B>(w0, w1, w2, w3, xv, d[r]);
    }
}

template <int B>
__device__ __forceinline__ void block_dot4_cf3_300_multi(const uint2 lo[4], const uint32_t w2[4], const float sc[4],
                                                         const float4* xs4_base, int seg_stride4,
                                                         int bl_off, int sw, float acc[4][B]) {
    uint32_t cw[4], pw[4], dw[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        cw[r] = w2[r] << 2;
        pw[r] = lo[r].x ^ lo[r].y ^ cw[r];
        dw[r] = cf3_300_build_D(lo[r].x, lo[r].y, pw[r]);
    }
    float d[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) d[r][v] = 0.0f;

    float4 xv[B];
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 0 ^ sw, xv); cf3_300_group4_multi<B,  2>(lo, cw, dw, xv, d);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 1 ^ sw, xv); cf3_300_group4_multi<B,  5>(lo, cw, dw, xv, d);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 2 ^ sw, xv); cf3_300_group4_multi<B,  8>(lo, cw, dw, xv, d);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 3 ^ sw, xv); cf3_300_group4_multi<B, 11>(lo, cw, dw, xv, d);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 4 ^ sw, xv); cf3_300_group4_multi<B, 14>(lo, cw, dw, xv, d);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 5 ^ sw, xv); cf3_300_group4_multi<B, 17>(lo, cw, dw, xv, d);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 6 ^ sw, xv); cf3_300_group4_multi<B, 20>(lo, cw, dw, xv, d);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 7 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float w0 = cf3_shape(cf3_extract_u<20>(lo[r].x >> 3));
        const float w1 = cf3_shape(cf3_extract_u<20>(lo[r].y >> 3));
        const float w2v = cf3_shape(cf3_extract_u<20>(w2[r] >> 1));
        const float w3 = cf3_shape(cf3_extract_u<20>(cf3_300_build_D7_s20(lo[r].y, pw[r])));
        acc4_xv<B>(w0, w1, w2v, w3, xv, d[r]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) acc[r][v] = fmaf(sc[r], d[r][v], acc[r][v]);
}

template <int B>
__device__ __forceinline__ void block_dot4_cf3_k32_multi(const uint2 lo[4], const uint32_t w2[4], const float sc[4],
                                                         const float4* xs4_base, int seg_stride4,
                                                         int bl_off, int sw, float acc[4][B]) {
    float d[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) d[r][v] = 0.0f;

    float4 xv[B];
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 0 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        acc4_xv<B>(cf3_shape(cf3_extract_u< 2>(lo[r].x)), cf3_shape(cf3_extract_u< 5>(lo[r].x)),
                   cf3_shape(cf3_extract_u< 8>(lo[r].x)), cf3_shape(cf3_extract_u<11>(lo[r].x)), xv, d[r]);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 1 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        acc4_xv<B>(cf3_shape(cf3_extract_u<14>(lo[r].x)), cf3_shape(cf3_extract_u<17>(lo[r].x)),
                   cf3_shape(cf3_extract_u<20>(lo[r].x)), cf3_shape(cf3_extract_u<12>(lo[r].x >> 11)), xv, d[r]);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 2 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t ahi = lo[r].x >> 11;
        acc4_xv<B>(cf3_shape(cf3_extract_u<15>(ahi)), cf3_shape(cf3_extract_u<18>(ahi)),
                   cf3_shape(cf3_extract_u< 2>(lo[r].y)), cf3_shape(cf3_extract_u< 5>(lo[r].y)), xv, d[r]);
    }
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 3 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        acc4_xv<B>(cf3_shape(cf3_extract_u< 8>(lo[r].y)), cf3_shape(cf3_extract_u<11>(lo[r].y)),
                   cf3_shape(cf3_extract_u<14>(lo[r].y)), cf3_shape(cf3_extract_u<17>(lo[r].y)), xv, d[r]);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 4 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t bhi = lo[r].y >> 11;
        acc4_xv<B>(cf3_shape(cf3_extract_u<20>(lo[r].y)), cf3_shape(cf3_extract_u<12>(bhi)),
                   cf3_shape(cf3_extract_u<15>(bhi)), cf3_shape(cf3_extract_u<18>(bhi)), xv, d[r]);
    }
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 5 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        acc4_xv<B>(cf3_shape(cf3_extract_u< 2>(w2[r])), cf3_shape(cf3_extract_u< 5>(w2[r])),
                   cf3_shape(cf3_extract_u< 8>(w2[r])), cf3_shape(cf3_extract_u<11>(w2[r])), xv, d[r]);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 6 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        acc4_xv<B>(cf3_shape(cf3_extract_u<14>(w2[r])), cf3_shape(cf3_extract_u<17>(w2[r])),
                   cf3_shape(cf3_extract_u<20>(w2[r])), cf3_shape(cf3_extract_u<12>(w2[r] >> 11)), xv, d[r]);
    load_xv4<B>(xs4_base, seg_stride4, bl_off, 7 ^ sw, xv);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t chi = w2[r] >> 11;
        const uint32_t t30 = ((lo[r].x << 1) & 6u) | ((w2[r] << 3) & 8u);
        const uint32_t t31 = ((lo[r].y << 1) & 6u) | ((w2[r] << 2) & 8u);
        acc4_xv<B>(cf3_shape(cf3_extract_u<15>(chi)), cf3_shape(cf3_extract_u<18>(chi)),
                   cf3_shape(cf3_extract_u< 1>(t30)), cf3_shape(cf3_extract_u< 1>(t31)), xv, d[r]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) acc[r][v] = fmaf(sc[r], d[r][v], acc[r][v]);
}

// Unified 4-row x B-vector segment dot-product.
// Rows 0,1 read from (p0_a, p1_a, p2_a, lut_a); rows 2,3 read from (p0_b, p1_b, p2_b, lut_b).
// For normal GEMV/LMHead: p_a == p_b and rows = {row0, row1, row2, row3}.
// For GateUp SwiGLU: p_a = gate, p_b = up and rows = {row0, row1, row0, row1}.
template <int DTYPE, int B, bool META16 = false>
__device__ __forceinline__ void seg_dot4_multi_v3(
    const void* p0_a, const void* p1_a, const void* p2_a,
    const void* p0_b, const void* p1_b, const void* p2_b,
    int r0, int r1, int r2, int r3,
    int nb_total, int b_start, int nb_seg,
    const float4* xs4_base, int seg_stride4, int lane,
    const uint32_t* lut_a, const uint32_t* lut_b,
    float acc[4][B]) {
    const int lane16 = lane & 15;
    const int sw = lane16 & 7;
    const int nsb_total = nb_total >> 2;
    const int base_lane = lane & ~3;
    const int sub = lane & 3;
    const size_t rb[4]  = { static_cast<size_t>(r0) * nb_total, static_cast<size_t>(r1) * nb_total,
                            static_cast<size_t>(r2) * nb_total, static_cast<size_t>(r3) * nb_total };
    const size_t rsb_sub = static_cast<size_t>((sub == 0) ? r0 : (sub == 1) ? r1 : (sub == 2) ? r2 : r3) * nsb_total;

    if constexpr (DTYPE == MXW_DTYPE_Q4_K32) {
        const uint4* qs_a = static_cast<const uint4*>(p0_a);
        const uint4* qs_b = static_cast<const uint4*>(p0_b);
        const uint32_t* ksc_a = static_cast<const uint32_t*>(p1_a);
        const uint32_t* ksc_b = static_cast<const uint32_t*>(p1_b);
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint32_t ks_p = 0u;
            uint4 q[4];
            if (valid) {
                q[0] = __ldg(&qs_a[rb[0] + bg]);
                q[1] = __ldg(&qs_a[rb[1] + bg]);
                q[2] = __ldg(&qs_b[rb[2] + bg]);
                q[3] = __ldg(&qs_b[rb[3] + bg]);
                ks_p = (sub < 2) ? __ldg(&ksc_a[rsb_sub + sb]) : __ldg(&ksc_b[rsb_sub + sb]);
            }
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sc[r] = k32_subscale(__shfl_sync(0xffffffffu, ks_p, base_lane | r), sub);
            }
            if (valid) {
                block_dot4_q4_multi<B>(q, sc, xs4_base, seg_stride4, bl << 3, sw, acc);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_K32) {
        const uint4* lo4_a = static_cast<const uint4*>(p0_a);
        const uint4* lo4_b = static_cast<const uint4*>(p0_b);
        const uint32_t* ksc_a = static_cast<const uint32_t*>(p1_a);
        const uint32_t* ksc_b = static_cast<const uint32_t*>(p1_b);
        const uint32_t* hi1_a = static_cast<const uint32_t*>(p2_a);
        const uint32_t* hi1_b = static_cast<const uint32_t*>(p2_b);
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint32_t ks_p = 0u;
            uint4 q[4];
            uint32_t hi[4];
            if (valid) {
                q[0] = __ldg(&lo4_a[rb[0] + bg]); hi[0] = __ldg(&hi1_a[rb[0] + bg]);
                q[1] = __ldg(&lo4_a[rb[1] + bg]); hi[1] = __ldg(&hi1_a[rb[1] + bg]);
                q[2] = __ldg(&lo4_b[rb[2] + bg]); hi[2] = __ldg(&hi1_b[rb[2] + bg]);
                q[3] = __ldg(&lo4_b[rb[3] + bg]); hi[3] = __ldg(&hi1_b[rb[3] + bg]);
                ks_p = (sub < 2) ? __ldg(&ksc_a[rsb_sub + sb]) : __ldg(&ksc_b[rsb_sub + sb]);
            }
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sc[r] = k32_subscale(__shfl_sync(0xffffffffu, ks_p, base_lane | r), sub);
            }
            if (valid) {
                block_dot4_q5_multi<B>(q, hi, sc, xs4_base, seg_stride4, bl << 3, sw, acc);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_S32_F16) {
        const uint4* lo4_a = static_cast<const uint4*>(p0_a);
        const uint4* lo4_b = static_cast<const uint4*>(p0_b);
        const uint16_t* sc16_a = static_cast<const uint16_t*>(p1_a);
        const uint16_t* sc16_b = static_cast<const uint16_t*>(p1_b);
        const uint32_t* hi1_a = static_cast<const uint32_t*>(p2_a);
        const uint32_t* hi1_b = static_cast<const uint32_t*>(p2_b);
#pragma unroll 1
        for (int bl = lane16; bl < nb_seg; bl += 16) {
            const int bg = b_start + bl;
            uint4 q[4];
            uint32_t hi[4];
            float sc[4];
            q[0] = __ldg(&lo4_a[rb[0] + bg]); hi[0] = __ldg(&hi1_a[rb[0] + bg]); sc[0] = fp16_u16_to_f32(__ldg(&sc16_a[rb[0] + bg]));
            q[1] = __ldg(&lo4_a[rb[1] + bg]); hi[1] = __ldg(&hi1_a[rb[1] + bg]); sc[1] = fp16_u16_to_f32(__ldg(&sc16_a[rb[1] + bg]));
            q[2] = __ldg(&lo4_b[rb[2] + bg]); hi[2] = __ldg(&hi1_b[rb[2] + bg]); sc[2] = fp16_u16_to_f32(__ldg(&sc16_b[rb[2] + bg]));
            q[3] = __ldg(&lo4_b[rb[3] + bg]); hi[3] = __ldg(&hi1_b[rb[3] + bg]); sc[3] = fp16_u16_to_f32(__ldg(&sc16_b[rb[3] + bg]));
            block_dot4_q5_multi<B>(q, hi, sc, xs4_base, seg_stride4, bl << 3, sw, acc);
        }
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        const uint2* lo2_a = static_cast<const uint2*>(p0_a);
        const uint2* lo2_b = static_cast<const uint2*>(p0_b);
        const uint32_t* ksc_a = static_cast<const uint32_t*>(p1_a);
        const uint32_t* ksc_b = static_cast<const uint32_t*>(p1_b);
        const uint32_t* hi1_a = static_cast<const uint32_t*>(p2_a);
        const uint32_t* hi1_b = static_cast<const uint32_t*>(p2_b);
        const float nf3_reg = kNf3LutDev[lane & 7];
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint32_t ks_p = 0u;
            uint2 q[4] = { make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u) };
            uint32_t hi[4] = { 0u, 0u, 0u, 0u };
            if (valid) {
                q[0] = __ldg(&lo2_a[rb[0] + bg]); hi[0] = __ldg(&hi1_a[rb[0] + bg]);
                q[1] = __ldg(&lo2_a[rb[1] + bg]); hi[1] = __ldg(&hi1_a[rb[1] + bg]);
                q[2] = __ldg(&lo2_b[rb[2] + bg]); hi[2] = __ldg(&hi1_b[rb[2] + bg]);
                q[3] = __ldg(&lo2_b[rb[3] + bg]); hi[3] = __ldg(&hi1_b[rb[3] + bg]);
                ks_p = (sub < 2) ? __ldg(&ksc_a[rsb_sub + sb]) : __ldg(&ksc_b[rsb_sub + sb]);
            }
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sc[r] = valid ? k32_subscale(__shfl_sync(0xffffffffu, ks_p, base_lane | r), sub) : 0.0f;
            }
            const int bl_off = (valid ? bl : 0) << 3;
            block_dot4_nf3_shfl_multi<B>(q, hi, sc, valid, xs4_base, seg_stride4, bl_off, sw, nf3_reg, acc);
        }
    } else if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        const uint2* is0_a = static_cast<const uint2*>(p0_a);
        const uint2* is0_b = static_cast<const uint2*>(p0_b);
        const uint32_t* ksc_a = static_cast<const uint32_t*>(p1_a);
        const uint32_t* ksc_b = static_cast<const uint32_t*>(p1_b);
        const uint32_t* s123_a = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2_a) + 512);
        const uint32_t* s123_b = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2_b) + 512);
        const int sh = sub << 3;
        constexpr float kInv127 = 1.0f / 127.0f;
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint2 q[4];
            uint32_t meta[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                q[0] = __ldg(&is0_a[rb[0] + bg]);
                q[1] = __ldg(&is0_a[rb[1] + bg]);
                q[2] = __ldg(&is0_b[rb[2] + bg]);
                q[3] = __ldg(&is0_b[rb[3] + bg]);
                if constexpr (META16) {
                    const size_t sb0_base = (b_start + bl0) >> 2;
                    meta[0] = __ldg(&ksc_a[((rb[0] >> 2) + sb0_base) * 4 + lane16]);
                    meta[1] = __ldg(&ksc_a[((rb[1] >> 2) + sb0_base) * 4 + lane16]);
                    meta[2] = __ldg(&ksc_b[((rb[2] >> 2) + sb0_base) * 4 + lane16]);
                    meta[3] = __ldg(&ksc_b[((rb[3] >> 2) + sb0_base) * 4 + lane16]);
                } else {
                    const size_t sb0 = (rb[0] >> 2) + sb;
                    const size_t sb1 = (rb[1] >> 2) + sb;
                    const size_t sb2 = (rb[2] >> 2) + sb;
                    const size_t sb3 = (rb[3] >> 2) + sb;
                    meta[0] = (sub < 3) ? __ldg(&s123_a[sb0 * 3 + sub]) : __ldg(&ksc_a[sb0]);
                    meta[1] = (sub < 3) ? __ldg(&s123_a[sb1 * 3 + sub]) : __ldg(&ksc_a[sb1]);
                    meta[2] = (sub < 3) ? __ldg(&s123_b[sb2 * 3 + sub]) : __ldg(&ksc_b[sb2]);
                    meta[3] = (sub < 3) ? __ldg(&s123_b[sb3 * 3 + sub]) : __ldg(&ksc_b[sb3]);
                }
            }
            uint32_t s1[4], s2[4], s3[4];
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s1[r] = __shfl_sync(0xffffffffu, meta[r], base_lane | 0) >> sh;
                s2[r] = __shfl_sync(0xffffffffu, meta[r], base_lane | 1) >> sh;
                s3[r] = __shfl_sync(0xffffffffu, meta[r], base_lane | 2) >> sh;
                sc[r] = k32_subscale(__shfl_sync(0xffffffffu, meta[r], base_lane | 3), sub) * kInv127;
            }
            if (valid) {
                block_dot4_iq3_multi<B>(q, s1, s2, s3, sc, xs4_base, seg_stride4, bl << 3, sw, lut_a, lut_b, acc);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_300) {
        const uint2* lo_a = static_cast<const uint2*>(p0_a);
        const uint2* lo_b = static_cast<const uint2*>(p0_b);
        const uint32_t* ksc_a = static_cast<const uint32_t*>(p1_a);
        const uint32_t* ksc_b = static_cast<const uint32_t*>(p1_b);
        const uint32_t* p2_a_u = static_cast<const uint32_t*>(p2_a);
        const uint32_t* p2_b_u = static_cast<const uint32_t*>(p2_b);
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint2 q[4];
            uint32_t meta[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                q[0] = __ldg(&lo_a[rb[0] + bg]);
                q[1] = __ldg(&lo_a[rb[1] + bg]);
                q[2] = __ldg(&lo_b[rb[2] + bg]);
                q[3] = __ldg(&lo_b[rb[3] + bg]);
                if constexpr (META16) {
                    const size_t sb0_base = (b_start + bl0) >> 2;
                    meta[0] = __ldg(&ksc_a[((rb[0] >> 2) + sb0_base) * 4 + lane16]);
                    meta[1] = __ldg(&ksc_a[((rb[1] >> 2) + sb0_base) * 4 + lane16]);
                    meta[2] = __ldg(&ksc_b[((rb[2] >> 2) + sb0_base) * 4 + lane16]);
                    meta[3] = __ldg(&ksc_b[((rb[3] >> 2) + sb0_base) * 4 + lane16]);
                } else {
                    const size_t sb0 = (rb[0] >> 2) + sb;
                    const size_t sb1 = (rb[1] >> 2) + sb;
                    const size_t sb2 = (rb[2] >> 2) + sb;
                    const size_t sb3 = (rb[3] >> 2) + sb;
                    meta[0] = (sub < 3) ? __ldg(&p2_a_u[sb0 * 3 + sub]) : __ldg(&ksc_a[sb0]);
                    meta[1] = (sub < 3) ? __ldg(&p2_a_u[sb1 * 3 + sub]) : __ldg(&ksc_a[sb1]);
                    meta[2] = (sub < 3) ? __ldg(&p2_b_u[sb2 * 3 + sub]) : __ldg(&ksc_b[sb2]);
                    meta[3] = (sub < 3) ? __ldg(&p2_b_u[sb3 * 3 + sub]) : __ldg(&ksc_b[sb3]);
                }
            }
            uint32_t w2[4];
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t p0w = __shfl_sync(0xffffffffu, meta[r], base_lane | 0);
                const uint32_t p1w = __shfl_sync(0xffffffffu, meta[r], base_lane | 1);
                const uint32_t p2w = __shfl_sync(0xffffffffu, meta[r], base_lane | 2);
                const uint32_t ksw = __shfl_sync(0xffffffffu, meta[r], base_lane | 3);
                w2[r] = (sub < 3) ? (meta[r] & 0x00FFFFFFu)
                                  : ((p0w >> 24) | ((p1w >> 16) & 0xFF00u) | ((p2w >> 8) & 0xFF0000u));
                sc[r] = uf12_4x5_subscale(ksw, sub) * MXW_CF3_INV_NORM;
            }
            if (valid) {
                block_dot4_cf3_300_multi<B>(q, w2, sc, xs4_base, seg_stride4, bl << 3, sw, acc);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_K32) {
        const uint2* lo_a = static_cast<const uint2*>(p0_a);
        const uint2* lo_b = static_cast<const uint2*>(p0_b);
        const uint32_t* ksc_a = static_cast<const uint32_t*>(p1_a);
        const uint32_t* ksc_b = static_cast<const uint32_t*>(p1_b);
        const uint32_t* w2_a = static_cast<const uint32_t*>(p2_a);
        const uint32_t* w2_b = static_cast<const uint32_t*>(p2_b);
#pragma unroll 1
        for (int bl0 = 0; bl0 < nb_seg; bl0 += 16) {
            const int bl = bl0 + lane16;
            const bool valid = (bl < nb_seg);
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            uint32_t ks_p = 0u;
            uint2 q[4];
            uint32_t w2[4];
            if (valid) {
                q[0] = __ldg(&lo_a[rb[0] + bg]); w2[0] = __ldg(&w2_a[rb[0] + bg]);
                q[1] = __ldg(&lo_a[rb[1] + bg]); w2[1] = __ldg(&w2_a[rb[1] + bg]);
                q[2] = __ldg(&lo_b[rb[2] + bg]); w2[2] = __ldg(&w2_b[rb[2] + bg]);
                q[3] = __ldg(&lo_b[rb[3] + bg]); w2[3] = __ldg(&w2_b[rb[3] + bg]);
                ks_p = (sub < 2) ? __ldg(&ksc_a[rsb_sub + sb]) : __ldg(&ksc_b[rsb_sub + sb]);
            }
            float sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sc[r] = uf12_4x5_subscale(__shfl_sync(0xffffffffu, ks_p, base_lane | r), sub) * MXW_CF3_INV_NORM;
            }
            if (valid) {
                block_dot4_cf3_k32_multi<B>(q, w2, sc, xs4_base, seg_stride4, bl << 3, sw, acc);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP16) {
        const uint4* hp_a = static_cast<const uint4*>(p0_a);
        const uint4* hp_b = static_cast<const uint4*>(p0_b);
#pragma unroll 1
        for (int bl = lane16; bl < nb_seg; bl += 16) {
            const int bg = b_start + bl;
            const uint4* hp0 = hp_a + (rb[0] + static_cast<size_t>(bg)) * 4;
            const uint4* hp1 = hp_a + (rb[1] + static_cast<size_t>(bg)) * 4;
            const uint4* hp2 = hp_b + (rb[2] + static_cast<size_t>(bg)) * 4;
            const uint4* hp3 = hp_b + (rb[3] + static_cast<size_t>(bg)) * 4;
            const int bl_off = bl << 3;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 h[4] = { __ldg(&hp0[c]), __ldg(&hp1[c]), __ldg(&hp2[c]), __ldg(&hp3[c]) };
                float4 xa[B], xb[B];
                load_xv4<B>(xs4_base, seg_stride4, bl_off, (c * 2) ^ sw, xa);
                load_xv4<B>(xs4_base, seg_stride4, bl_off, (c * 2 + 1) ^ sw, xb);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float w0 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].x & 0xFFFFu));
                    const float w1 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].x >> 16));
                    const float w2 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].y & 0xFFFFu));
                    const float w3 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].y >> 16));
                    const float w4 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].z & 0xFFFFu));
                    const float w5 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].z >> 16));
                    const float w6 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].w & 0xFFFFu));
                    const float w7 = fp16_u16_to_f32(static_cast<uint16_t>(h[r].w >> 16));
                    acc4_xv<B>(w0, w1, w2, w3, xa, acc[r]);
                    acc4_xv<B>(w4, w5, w6, w7, xb, acc[r]);
                }
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP32) {
        const float4* wp_a = static_cast<const float4*>(p0_a);
        const float4* wp_b = static_cast<const float4*>(p0_b);
#pragma unroll 1
        for (int bl = lane16; bl < nb_seg; bl += 16) {
            const int bg = b_start + bl;
            const float4* wp0 = wp_a + (rb[0] + static_cast<size_t>(bg)) * 8;
            const float4* wp1 = wp_a + (rb[1] + static_cast<size_t>(bg)) * 8;
            const float4* wp2 = wp_b + (rb[2] + static_cast<size_t>(bg)) * 8;
            const float4* wp3 = wp_b + (rb[3] + static_cast<size_t>(bg)) * 8;
            const int bl_off = bl << 3;
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                float4 xv[B];
                load_xv4<B>(xs4_base, seg_stride4, bl_off, j ^ sw, xv);
                const float4 w0 = __ldg(&wp0[j]);
                const float4 w1 = __ldg(&wp1[j]);
                const float4 w2 = __ldg(&wp2[j]);
                const float4 w3 = __ldg(&wp3[j]);
                acc4_xv<B>(w0.x, w0.y, w0.z, w0.w, xv, acc[0]);
                acc4_xv<B>(w1.x, w1.y, w1.z, w1.w, xv, acc[1]);
                acc4_xv<B>(w2.x, w2.y, w2.z, w2.w, xv, acc[2]);
                acc4_xv<B>(w3.x, w3.y, w3.z, w3.w, xv, acc[3]);
            }
        }
    }
}

template <int DTYPE, int B, int THREADS, bool USE_RESID, bool USE_INVMAP, bool META16 = false>
__global__ void __launch_bounds__(THREADS, (THREADS == 512) ? 1 : 2)
k_gemv_v3_multi_f32(const void* p0, const void* p1, const void* p2,
                    const float* __restrict__ x, const float* resid,
                    const uint32_t* __restrict__ inv_map, float* y,
                    int M, int K, int k_seg, int x_stride, int y_stride) {
    constexpr int HWARPS = THREADS / 16;
    extern __shared__ float4 dyn_xs4[];
    __shared__ uint32_t smem_lut[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut, p2);
    }

    const int hw_id  = threadIdx.x >> 4;
    const int lane   = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int seg_stride4 = k_seg >> 2;
    const int num_tiles = (M + HWARPS * 4 - 1) / (HWARPS * 4);

    if (k_seg >= K) {
#pragma unroll
        for (int v = 0; v < B; ++v) {
            stage_x_seg_t<THREADS>(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * x_stride, 0, K);
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
            const int row0 = (tile * HWARPS + hw_id) * 4;
            if (row0 < M) {
                const int r1_c = (row0 + 1 < M) ? (row0 + 1) : row0;
                const int r2_c = (row0 + 2 < M) ? (row0 + 2) : row0;
                const int r3_c = (row0 + 3 < M) ? (row0 + 3) : row0;
                float acc[4][B];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int v = 0; v < B; ++v) acc[r][v] = 0.0f;
                seg_dot4_multi_v3<DTYPE, B, META16>(p0, p1, p2, p0, p1, p2, row0, r1_c, r2_c, r3_c,
                                            nb_total, 0, nb_total,
                                            dyn_xs4, seg_stride4, lane, smem_lut, smem_lut, acc);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int v = 0; v < B; ++v) {
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) {
                            acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
                        }
                    }
                }
                if (lane16 == 0) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = row0 + r;
                        if (row < M) {
                            const int dst = USE_INVMAP ? static_cast<int>(__ldg(&inv_map[row])) : row;
#pragma unroll
                            for (int v = 0; v < B; ++v) {
                                float val = acc[r][v];
                                if constexpr (USE_RESID) val += resid[static_cast<size_t>(v) * M + row];
                                y[static_cast<size_t>(v) * y_stride + dst] = val;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    const int row0 = (static_cast<int>(blockIdx.x) * HWARPS + hw_id) * 4;
    float acc[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) acc[r][v] = 0.0f;

    const int r0_c = (row0 < M) ? row0 : (M - 1);
    const int r1_c = (row0 + 1 < M) ? (row0 + 1) : r0_c;
    const int r2_c = (row0 + 2 < M) ? (row0 + 2) : r0_c;
    const int r3_c = (row0 + 3 < M) ? (row0 + 3) : r0_c;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
#pragma unroll
        for (int v = 0; v < B; ++v) {
            stage_x_seg_t<THREADS>(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * x_stride, k0, k_len);
        }
        __syncthreads();

        if (row0 < M) {
            seg_dot4_multi_v3<DTYPE, B, META16>(p0, p1, p2, p0, p1, p2, r0_c, r1_c, r2_c, r3_c,
                                        nb_total, k0 >> 5, k_len >> 5,
                                        dyn_xs4, seg_stride4, lane, smem_lut, smem_lut, acc);
        }
        if (k0 + k_seg < K) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
                }
            }
        }
        if (lane16 == 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = row0 + r;
                if (row < M) {
                    const int dst = USE_INVMAP ? static_cast<int>(__ldg(&inv_map[row])) : row;
#pragma unroll
                    for (int v = 0; v < B; ++v) {
                        float val = acc[r][v];
                        if constexpr (USE_RESID) val += resid[static_cast<size_t>(v) * M + row];
                        y[static_cast<size_t>(v) * y_stride + dst] = val;
                    }
                }
            }
        }
    }
}

template <int DTYPE, int B, int THREADS, bool META16 = false>
__global__ void __launch_bounds__(THREADS, (THREADS == 512) ? 1 : 2)
k_gateup_swiglu_v3_multi_f32(const void* gp0, const void* gp1, const void* gp2,
                             const void* up0, const void* up1, const void* up2,
                             const float* __restrict__ x, float* __restrict__ out,
                             int M, int K, int k_seg) {
    constexpr int HWARPS = THREADS / 16;
    extern __shared__ float4 dyn_xs4[];
    __shared__ uint32_t smem_lut_g[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ uint32_t smem_lut_u[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut_g, gp2);
        init_smem_iq3_lut(smem_lut_u, up2);
    }

    const int hw_id  = threadIdx.x >> 4;
    const int lane   = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int seg_stride4 = k_seg >> 2;
    const int num_tiles = (M + HWARPS * 2 - 1) / (HWARPS * 2);

    if (k_seg >= K) {
#pragma unroll
        for (int v = 0; v < B; ++v) {
            stage_x_seg_t<THREADS>(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * K, 0, K);
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
            const int row0 = (tile * HWARPS + hw_id) * 2;
            if (row0 < M) {
                const int r1_c = (row0 + 1 < M) ? (row0 + 1) : row0;
                float acc[4][B]; // 0,1 = gate(row0,row1), 2,3 = up(row0,row1)
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int v = 0; v < B; ++v) acc[r][v] = 0.0f;
                seg_dot4_multi_v3<DTYPE, B, META16>(gp0, gp1, gp2, up0, up1, up2, row0, r1_c, row0, r1_c,
                                            nb_total, 0, nb_total,
                                            dyn_xs4, seg_stride4, lane, smem_lut_g, smem_lut_u, acc);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int v = 0; v < B; ++v) {
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) {
                            acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
                        }
                    }
                }
                if (lane16 == 0) {
#pragma unroll
                    for (int v = 0; v < B; ++v) {
                        out[static_cast<size_t>(v) * M + row0] = silu_f32(acc[0][v]) * acc[2][v];
                        if (row0 + 1 < M) out[static_cast<size_t>(v) * M + row0 + 1] = silu_f32(acc[1][v]) * acc[3][v];
                    }
                }
            }
        }
        return;
    }

    const int row0 = (static_cast<int>(blockIdx.x) * HWARPS + hw_id) * 2;
    float acc[4][B];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int v = 0; v < B; ++v) acc[r][v] = 0.0f;

    const int r0_c = (row0 < M) ? row0 : (M - 1);
    const int r1_c = (row0 + 1 < M) ? (row0 + 1) : r0_c;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
#pragma unroll
        for (int v = 0; v < B; ++v) {
            stage_x_seg_t<THREADS>(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * K, k0, k_len);
        }
        __syncthreads();

        if (row0 < M) {
            seg_dot4_multi_v3<DTYPE, B, META16>(gp0, gp1, gp2, up0, up1, up2, r0_c, r1_c, r0_c, r1_c,
                                        nb_total, k0 >> 5, k_len >> 5,
                                        dyn_xs4, seg_stride4, lane, smem_lut_g, smem_lut_u, acc);
        }
        if (k0 + k_seg < K) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
                }
            }
        }
        if (lane16 == 0) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
                out[static_cast<size_t>(v) * M + row0] = silu_f32(acc[0][v]) * acc[2][v];
                if (row0 + 1 < M) out[static_cast<size_t>(v) * M + row0 + 1] = silu_f32(acc[1][v]) * acc[3][v];
            }
        }
    }
}

// ============================================================================
// 4b. Persistent TIERED_VOCAB / TIERED_VOCAB_V4 LM-Head with Fused Argmax
// ============================================================================

__device__ __forceinline__ bool argmax_is_better(float v, int id, float best_v, int best_id) {
    return (v > best_v) || (v == best_v && id < best_id);
}

template <int DTYPE, bool WRITE_LOGITS, bool TRACK_ARGMAX, bool META16 = false, int MIN_BLOCKS = 3>
__global__ void __launch_bounds__(V3_THREADS, MIN_BLOCKS)
k_lmhead_tier_v3_f32(const void* p0, const void* p1, const void* p2,
                     const float* __restrict__ x,
                     const uint32_t* __restrict__ inv_map,
                     float* __restrict__ logits,
                     LmHeadArgmaxScratch* __restrict__ scratch,
                     int part_offset,
                     int M, int K, int valid_vocab) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ float sm_bv[V3_WARPS * 2];
    __shared__ int   sm_bi[V3_WARPS * 2];

    stage_x_seg(dyn_xs4, x, 0, K);
    __syncthreads();

    const int hw_id = threadIdx.x >> 4;
    const int lane  = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);

    float best_v = -INFINITY;
    int   best_i = 0x7FFFFFFF;

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = (tile * (V3_WARPS * 2) + hw_id) * 2;
        if (row0 < M) {
            const int r1_c = (row0 + 1 < M) ? (row0 + 1) : row0;
            float acc0 = 0.0f, acc1 = 0.0f;
            seg_dot2_v3<DTYPE, META16>(p0, p1, p2, row0, r1_c, nb_total, 0, nb_total,
                                       dyn_xs4, lane, nullptr, acc0, acc1);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
            }
            if (lane16 == 0) {
                if constexpr (WRITE_LOGITS) {
                    const int tok0 = static_cast<int>(__ldg(&inv_map[row0]));
                    const bool ok0 = (tok0 >= 0 && tok0 < valid_vocab);
                    logits[tok0] = ok0 ? acc0 : -INFINITY;
                    if constexpr (TRACK_ARGMAX) {
                        if (ok0 && argmax_is_better(acc0, tok0, best_v, best_i)) { best_v = acc0; best_i = tok0; }
                    }
                    if (row0 + 1 < M) {
                        const int tok1 = static_cast<int>(__ldg(&inv_map[row0 + 1]));
                        const bool ok1 = (tok1 >= 0 && tok1 < valid_vocab);
                        logits[tok1] = ok1 ? acc1 : -INFINITY;
                        if constexpr (TRACK_ARGMAX) {
                            if (ok1 && argmax_is_better(acc1, tok1, best_v, best_i)) { best_v = acc1; best_i = tok1; }
                        }
                    }
                } else if constexpr (TRACK_ARGMAX) {
                    if (acc0 >= best_v) {
                        const int tok0 = static_cast<int>(__ldg(&inv_map[row0]));
                        if (tok0 >= 0 && tok0 < valid_vocab && argmax_is_better(acc0, tok0, best_v, best_i)) {
                            best_v = acc0; best_i = tok0;
                        }
                    }
                    if (row0 + 1 < M && acc1 >= best_v) {
                        const int tok1 = static_cast<int>(__ldg(&inv_map[row0 + 1]));
                        if (tok1 >= 0 && tok1 < valid_vocab && argmax_is_better(acc1, tok1, best_v, best_i)) {
                            best_v = acc1; best_i = tok1;
                        }
                    }
                }
            }
        }
    }

    if constexpr (TRACK_ARGMAX) {
        if (lane16 == 0) {
            sm_bv[hw_id] = best_v;
            sm_bi[hw_id] = best_i;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = sm_bv[0];
            int   bi = sm_bi[0];
#pragma unroll
            for (int w = 1; w < V3_WARPS * 2; ++w) {
                if (argmax_is_better(sm_bv[w], sm_bi[w], bv, bi)) {
                    bv = sm_bv[w];
                    bi = sm_bi[w];
                }
            }
            scratch->val[0][part_offset + static_cast<int>(blockIdx.x)] = bv;
            scratch->idx[0][part_offset + static_cast<int>(blockIdx.x)] = bi;
        }
    }
}

template <int DTYPE, int B, int THREADS, bool WRITE_LOGITS, bool TRACK_ARGMAX, bool META16 = false>
__global__ void __launch_bounds__(THREADS, (THREADS == 512) ? 1 : 2)
k_lmhead_tier_v3_multi_f32(const void* p0, const void* p1, const void* p2,
                           const float* __restrict__ x,
                           const uint32_t* __restrict__ inv_map,
                           float* __restrict__ logits,
                           LmHeadArgmaxScratch* __restrict__ scratch,
                           int part_offset,
                           int M, int K, int k_seg, int y_stride, int valid_vocab) {
    constexpr int HWARPS = THREADS / 16;
    extern __shared__ float4 dyn_xs4[];
    __shared__ float sm_bv[B][HWARPS];
    __shared__ int   sm_bi[B][HWARPS];

    const int hw_id  = threadIdx.x >> 4;
    const int lane   = threadIdx.x & 31;
    const int lane16 = threadIdx.x & 15;
    const int nb_total = K >> 5;
    const int seg_stride4 = k_seg >> 2;
    const int num_tiles = (M + HWARPS * 4 - 1) / (HWARPS * 4);

    if constexpr (TRACK_ARGMAX) {
        if (lane16 == 0) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
                sm_bv[v][hw_id] = -INFINITY;
                sm_bi[v][hw_id] = 0x7FFFFFFF;
            }
        }
    }

    const bool single_seg = (k_seg >= K);
    if (single_seg) {
#pragma unroll
        for (int v = 0; v < B; ++v) {
            stage_x_seg_t<THREADS>(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * K, 0, K);
        }
        __syncthreads();
    }

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = (tile * HWARPS + hw_id) * 4;
        const int r0_c = (row0 < M) ? row0 : (M - 1);
        const int r1_c = (row0 + 1 < M) ? (row0 + 1) : r0_c;
        const int r2_c = (row0 + 2 < M) ? (row0 + 2) : r0_c;
        const int r3_c = (row0 + 3 < M) ? (row0 + 3) : r0_c;
        float acc[4][B];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int v = 0; v < B; ++v) acc[r][v] = 0.0f;

        if (single_seg) {
            if (row0 < M) {
                seg_dot4_multi_v3<DTYPE, B, META16>(p0, p1, p2, p0, p1, p2, r0_c, r1_c, r2_c, r3_c,
                                            nb_total, 0, nb_total,
                                            dyn_xs4, seg_stride4, lane, nullptr, nullptr, acc);
            }
        } else {
#pragma unroll 1
            for (int k0 = 0; k0 < K; k0 += k_seg) {
                const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    stage_x_seg_t<THREADS>(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * K, k0, k_len);
                }
                __syncthreads();
                if (row0 < M) {
                    seg_dot4_multi_v3<DTYPE, B, META16>(p0, p1, p2, p0, p1, p2, r0_c, r1_c, r2_c, r3_c,
                                                nb_total, k0 >> 5, k_len >> 5,
                                                dyn_xs4, seg_stride4, lane, nullptr, nullptr, acc);
                }
                __syncthreads();
            }
        }

        if (row0 < M) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int v = 0; v < B; ++v) {
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) {
                        acc[r][v] += __shfl_down_sync(0xffffffffu, acc[r][v], o);
                    }
                }
            }
            if (lane16 == 0) {
                int toks[4];
                bool oks[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const bool has = (row0 + r < M);
                    toks[r] = has ? static_cast<int>(__ldg(&inv_map[row0 + r])) : 0;
                    oks[r]  = has && (toks[r] >= 0 && toks[r] < valid_vocab);
                }
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    float bv = TRACK_ARGMAX ? sm_bv[v][hw_id] : -INFINITY;
                    int   bi = TRACK_ARGMAX ? sm_bi[v][hw_id] : 0x7FFFFFFF;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (row0 + r < M) {
                            if constexpr (WRITE_LOGITS) {
                                logits[static_cast<size_t>(v) * y_stride + toks[r]] = oks[r] ? acc[r][v] : -INFINITY;
                            }
                            if constexpr (TRACK_ARGMAX) {
                                if (oks[r] && argmax_is_better(acc[r][v], toks[r], bv, bi)) {
                                    bv = acc[r][v];
                                    bi = toks[r];
                                }
                            }
                        }
                    }
                    if constexpr (TRACK_ARGMAX) {
                        sm_bv[v][hw_id] = bv;
                        sm_bi[v][hw_id] = bi;
                    }
                }
            }
        }
    }

    if constexpr (TRACK_ARGMAX) {
        __syncthreads();
        if (threadIdx.x < B) {
            const int v = static_cast<int>(threadIdx.x);
            float bv = sm_bv[v][0];
            int   bi = sm_bi[v][0];
#pragma unroll
            for (int w = 1; w < HWARPS; ++w) {
                if (argmax_is_better(sm_bv[v][w], sm_bi[v][w], bv, bi)) {
                    bv = sm_bv[v][w];
                    bi = sm_bi[v][w];
                }
            }
            scratch->val[v][part_offset + static_cast<int>(blockIdx.x)] = bv;
            scratch->idx[v][part_offset + static_cast<int>(blockIdx.x)] = bi;
        }
    }
}

__global__ void __launch_bounds__(64, 4)
k_lmhead_argmax_final(const LmHeadArgmaxScratch* __restrict__ scratch, int num_parts, int* __restrict__ out_argmax) {
    const int b = blockIdx.x;
    if (threadIdx.x == 0) {
        float bv = -INFINITY;
        int   bi = 0x7FFFFFFF;
        for (int i = 0; i < num_parts; ++i) {
            const float v = scratch->val[b][i];
            const int   id = scratch->idx[b][i];
            if (argmax_is_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
        out_argmax[b] = (bi == 0x7FFFFFFF) ? 0 : bi;
    }
}

__global__ void __launch_bounds__(256, 4)
k_mask_logits_tail(float* __restrict__ logits, int V, int valid_vocab) {
    const int b = blockIdx.y;
    const int idx = valid_vocab + static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < V) {
        logits[static_cast<size_t>(b) * static_cast<size_t>(V) + idx] = -INFINITY;
    }
}

// ============================================================================
// 5. Chunked-Prefill Tiled GEMM (BM=64, BN=32, BK=32, 128 threads, <= 13.5 KiB Smem)
//    C[N, M] = X[N, K] * W[M, K]^T [+ resid[N, M]]
// ============================================================================

template <int DTYPE>
__device__ __forceinline__ void dequant_16_to_As(float (&As)[32][64],
                                                 const void* p0, const void* p1, const void* p2,
                                                 int m_glob, bool m_valid, int kb, int nb, int half,
                                                 int k_base, int col_st, int lane,
                                                 const uint32_t* smem_lut, const float (*smem_nf3)[32],
                                                 bool meta16 = false) {
    if (!m_valid) {
#pragma unroll
        for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.0f;
        return;
    }

    const size_t bi = static_cast<size_t>(m_glob) * nb + kb;
    const int nsb = nb >> 2;
    const size_t sb_idx = static_cast<size_t>(m_glob) * nsb + (kb >> 2);
    const int sub = kb & 3;

    if constexpr (DTYPE == MXW_DTYPE_Q4_K32) {
        const uint2* qs2 = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const float sc = k32_subscale(__ldg(&ksc[sb_idx]), sub);
        const uint2 w2 = __ldg(&qs2[bi * 2 + half]);
        const float M = 8388616.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            As[k_base + i][col_st]     = (__uint_as_float(((w2.x >> (i * 4)) & 0xFu) | 0x4B000000u) - M) * sc;
            As[k_base + 8 + i][col_st] = (__uint_as_float(((w2.y >> (i * 4)) & 0xFu) | 0x4B000000u) - M) * sc;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_K32 || DTYPE == MXW_DTYPE_Q5_S32_F16) {
        const uint2* lo4_2 = static_cast<const uint2*>(p0);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        float sc;
        if constexpr (DTYPE == MXW_DTYPE_Q5_K32) {
            sc = k32_subscale(__ldg(&static_cast<const uint32_t*>(p1)[sb_idx]), sub);
        } else {
            sc = fp16_u16_to_f32(__ldg(&static_cast<const uint16_t*>(p1)[bi]));
        }
        const uint2 w2 = __ldg(&lo4_2[bi * 2 + half]);
        const uint32_t hb = __ldg(&hi1[bi]) >> (half * 16);
        const float M = 8388624.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q0 = ((w2.x >> (i * 4)) & 0xFu) | (((hb >> i) & 1u) << 4);
            const uint32_t q1 = ((w2.y >> (i * 4)) & 0xFu) | (((hb >> (i + 8)) & 1u) << 4);
            As[k_base + i][col_st]     = (__uint_as_float(q0 | 0x4B000000u) - M) * sc;
            As[k_base + 8 + i][col_st] = (__uint_as_float(q1 | 0x4B000000u) - M) * sc;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        const uint32_t* lo2 = static_cast<const uint32_t*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        const float sc = k32_subscale(__ldg(&ksc[sb_idx]), sub);
        const uint32_t lw = __ldg(&lo2[bi * 2 + half]);
        const uint32_t hb = __ldg(&hi1[bi]) >> (half * 16);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t code = ((lw >> (i * 2)) & 3u) | (((hb >> i) & 1u) << 2);
            As[k_base + i][col_st] = smem_nf3[code][lane] * sc;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        const uint32_t* is0_u32 = static_cast<const uint32_t*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* s123 = meta16 ? ksc : reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2) + 512);
        const int s_str = meta16 ? 4 : 3;
        const uint32_t ks_w = meta16 ? __ldg(&ksc[sb_idx * 4 + 3]) : __ldg(&ksc[sb_idx]);
        const float sc = k32_subscale(ks_w, sub) * (1.0f / 127.0f);
        const uint32_t w_is0 = __ldg(&is0_u32[bi * 2 + half]);
        const int g_shift = sub * 8 + half * 4;
        const uint32_t s1 = __ldg(&s123[sb_idx * s_str + 0]) >> g_shift;
        const uint32_t s2 = __ldg(&s123[sb_idx * s_str + 1]) >> g_shift;
        const uint32_t s3 = __ldg(&s123[sb_idx * s_str + 2]) >> g_shift;
        const float M = 8388736.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t byte = (w_is0 >> (g * 8)) & 0xFFu;
            const uint32_t u = smem_lut[byte & 0x7Fu];
            float v0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)) - M;
            float v1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)) - M;
            float v2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)) - M;
            float v3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)) - M;
            if (byte & 0x80u)     v0 = -v0;
            if ((s1 >> g) & 1u)   v1 = -v1;
            if ((s2 >> g) & 1u)   v2 = -v2;
            if ((s3 >> g) & 1u)   v3 = -v3;
            As[k_base + g * 4 + 0][col_st] = v0 * sc;
            As[k_base + g * 4 + 1][col_st] = v1 * sc;
            As[k_base + g * 4 + 2][col_st] = v2 * sc;
            As[k_base + g * 4 + 3][col_st] = v3 * sc;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_300) {
        const uint2* lo = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* p2p = meta16 ? ksc : static_cast<const uint32_t*>(p2);
        const int p_str = meta16 ? 4 : 3;
        const uint32_t ks_w = meta16 ? __ldg(&ksc[sb_idx * 4 + 3]) : __ldg(&ksc[sb_idx]);
        const float sc = uf12_4x5_subscale(ks_w, sub) * MXW_CF3_INV_NORM;
        const uint2 w01 = __ldg(&lo[bi]);
        uint32_t w2_24;
        if (sub < 3) {
            w2_24 = __ldg(&p2p[sb_idx * p_str + sub]) & 0x00FFFFFFu;
        } else {
            const uint32_t x0 = __ldg(&p2p[sb_idx * p_str + 0]);
            const uint32_t x1 = __ldg(&p2p[sb_idx * p_str + 1]);
            const uint32_t x2 = __ldg(&p2p[sb_idx * p_str + 2]);
            w2_24 = (x0 >> 24) | ((x1 >> 16) & 0xFF00u) | ((x2 >> 8) & 0xFF0000u);
        }
        const uint32_t cw = w2_24 << 2;
        const uint32_t pw = w01.x ^ w01.y ^ cw;
        const uint32_t dw = cf3_300_build_D(w01.x, w01.y, pw);
        if (half == 0) {
            As[k_base +  0][col_st] = cf3_shape(cf3_extract_u< 2>(w01.x)) * sc;
            As[k_base +  1][col_st] = cf3_shape(cf3_extract_u< 2>(w01.y)) * sc;
            As[k_base +  2][col_st] = cf3_shape(cf3_extract_u< 2>(cw))    * sc;
            As[k_base +  3][col_st] = cf3_shape(cf3_extract_u< 2>(dw))    * sc;
            As[k_base +  4][col_st] = cf3_shape(cf3_extract_u< 5>(w01.x)) * sc;
            As[k_base +  5][col_st] = cf3_shape(cf3_extract_u< 5>(w01.y)) * sc;
            As[k_base +  6][col_st] = cf3_shape(cf3_extract_u< 5>(cw))    * sc;
            As[k_base +  7][col_st] = cf3_shape(cf3_extract_u< 5>(dw))    * sc;
            As[k_base +  8][col_st] = cf3_shape(cf3_extract_u< 8>(w01.x)) * sc;
            As[k_base +  9][col_st] = cf3_shape(cf3_extract_u< 8>(w01.y)) * sc;
            As[k_base + 10][col_st] = cf3_shape(cf3_extract_u< 8>(cw))    * sc;
            As[k_base + 11][col_st] = cf3_shape(cf3_extract_u< 8>(dw))    * sc;
            As[k_base + 12][col_st] = cf3_shape(cf3_extract_u<11>(w01.x)) * sc;
            As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<11>(w01.y)) * sc;
            As[k_base + 14][col_st] = cf3_shape(cf3_extract_u<11>(cw))    * sc;
            As[k_base + 15][col_st] = cf3_shape(cf3_extract_u<11>(dw))    * sc;
        } else {
            As[k_base +  0][col_st] = cf3_shape(cf3_extract_u<14>(w01.x)) * sc;
            As[k_base +  1][col_st] = cf3_shape(cf3_extract_u<14>(w01.y)) * sc;
            As[k_base +  2][col_st] = cf3_shape(cf3_extract_u<14>(cw))    * sc;
            As[k_base +  3][col_st] = cf3_shape(cf3_extract_u<14>(dw))    * sc;
            As[k_base +  4][col_st] = cf3_shape(cf3_extract_u<17>(w01.x)) * sc;
            As[k_base +  5][col_st] = cf3_shape(cf3_extract_u<17>(w01.y)) * sc;
            As[k_base +  6][col_st] = cf3_shape(cf3_extract_u<17>(cw))    * sc;
            As[k_base +  7][col_st] = cf3_shape(cf3_extract_u<17>(dw))    * sc;
            As[k_base +  8][col_st] = cf3_shape(cf3_extract_u<20>(w01.x)) * sc;
            As[k_base +  9][col_st] = cf3_shape(cf3_extract_u<20>(w01.y)) * sc;
            As[k_base + 10][col_st] = cf3_shape(cf3_extract_u<20>(cw))    * sc;
            As[k_base + 11][col_st] = cf3_shape(cf3_extract_u<20>(dw))    * sc;
            As[k_base + 12][col_st] = cf3_shape(cf3_extract_u<20>(w01.x >> 3)) * sc;
            As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<20>(w01.y >> 3)) * sc;
            As[k_base + 14][col_st] = cf3_shape(cf3_extract_u<20>(w2_24 >> 1)) * sc;
            As[k_base + 15][col_st] = cf3_shape(cf3_extract_u<20>(cf3_300_build_D7_s20(w01.y, pw))) * sc;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_K32) {
        const uint2* lo = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* w2p = static_cast<const uint32_t*>(p2);
        const float sc = uf12_4x5_subscale(__ldg(&ksc[sb_idx]), sub) * MXW_CF3_INV_NORM;
        const uint2 w01 = __ldg(&lo[bi]);
        if (half == 0) {
            const uint32_t ahi = w01.x >> 11;
            As[k_base +  0][col_st] = cf3_shape(cf3_extract_u< 2>(w01.x)) * sc;
            As[k_base +  1][col_st] = cf3_shape(cf3_extract_u< 5>(w01.x)) * sc;
            As[k_base +  2][col_st] = cf3_shape(cf3_extract_u< 8>(w01.x)) * sc;
            As[k_base +  3][col_st] = cf3_shape(cf3_extract_u<11>(w01.x)) * sc;
            As[k_base +  4][col_st] = cf3_shape(cf3_extract_u<14>(w01.x)) * sc;
            As[k_base +  5][col_st] = cf3_shape(cf3_extract_u<17>(w01.x)) * sc;
            As[k_base +  6][col_st] = cf3_shape(cf3_extract_u<20>(w01.x)) * sc;
            As[k_base +  7][col_st] = cf3_shape(cf3_extract_u<12>(ahi))   * sc;
            As[k_base +  8][col_st] = cf3_shape(cf3_extract_u<15>(ahi))   * sc;
            As[k_base +  9][col_st] = cf3_shape(cf3_extract_u<18>(ahi))   * sc;
            As[k_base + 10][col_st] = cf3_shape(cf3_extract_u< 2>(w01.y)) * sc;
            As[k_base + 11][col_st] = cf3_shape(cf3_extract_u< 5>(w01.y)) * sc;
            As[k_base + 12][col_st] = cf3_shape(cf3_extract_u< 8>(w01.y)) * sc;
            As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<11>(w01.y)) * sc;
            As[k_base + 14][col_st] = cf3_shape(cf3_extract_u<14>(w01.y)) * sc;
            As[k_base + 15][col_st] = cf3_shape(cf3_extract_u<17>(w01.y)) * sc;
        } else {
            const uint32_t w2 = __ldg(&w2p[bi]);
            const uint32_t bhi = w01.y >> 11;
            const uint32_t chi = w2 >> 11;
            const uint32_t t30 = ((w01.x << 1) & 6u) | ((w2 << 3) & 8u);
            const uint32_t t31 = ((w01.y << 1) & 6u) | ((w2 << 2) & 8u);
            As[k_base +  0][col_st] = cf3_shape(cf3_extract_u<20>(w01.y)) * sc;
            As[k_base +  1][col_st] = cf3_shape(cf3_extract_u<12>(bhi))   * sc;
            As[k_base +  2][col_st] = cf3_shape(cf3_extract_u<15>(bhi))   * sc;
            As[k_base +  3][col_st] = cf3_shape(cf3_extract_u<18>(bhi))   * sc;
            As[k_base +  4][col_st] = cf3_shape(cf3_extract_u< 2>(w2))    * sc;
            As[k_base +  5][col_st] = cf3_shape(cf3_extract_u< 5>(w2))    * sc;
            As[k_base +  6][col_st] = cf3_shape(cf3_extract_u< 8>(w2))    * sc;
            As[k_base +  7][col_st] = cf3_shape(cf3_extract_u<11>(w2))    * sc;
            As[k_base +  8][col_st] = cf3_shape(cf3_extract_u<14>(w2))    * sc;
            As[k_base +  9][col_st] = cf3_shape(cf3_extract_u<17>(w2))    * sc;
            As[k_base + 10][col_st] = cf3_shape(cf3_extract_u<20>(w2))    * sc;
            As[k_base + 11][col_st] = cf3_shape(cf3_extract_u<12>(chi))   * sc;
            As[k_base + 12][col_st] = cf3_shape(cf3_extract_u<15>(chi))   * sc;
            As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<18>(chi))   * sc;
            As[k_base + 14][col_st] = cf3_shape(cf3_extract_u< 1>(t30))   * sc;
            As[k_base + 15][col_st] = cf3_shape(cf3_extract_u< 1>(t31))   * sc;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP16) {
        const uint4* hp = static_cast<const uint4*>(p0) + bi * 4 + half * 2;
        const uint4 h0 = __ldg(&hp[0]);
        const uint4 h1 = __ldg(&hp[1]);
        As[k_base +  0][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.x & 0xFFFFu));
        As[k_base +  1][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.x >> 16));
        As[k_base +  2][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.y & 0xFFFFu));
        As[k_base +  3][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.y >> 16));
        As[k_base +  4][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.z & 0xFFFFu));
        As[k_base +  5][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.z >> 16));
        As[k_base +  6][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.w & 0xFFFFu));
        As[k_base +  7][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h0.w >> 16));
        As[k_base +  8][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.x & 0xFFFFu));
        As[k_base +  9][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.x >> 16));
        As[k_base + 10][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.y & 0xFFFFu));
        As[k_base + 11][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.y >> 16));
        As[k_base + 12][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.z & 0xFFFFu));
        As[k_base + 13][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.z >> 16));
        As[k_base + 14][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.w & 0xFFFFu));
        As[k_base + 15][col_st] = fp16_u16_to_f32(static_cast<uint16_t>(h1.w >> 16));
    } else if constexpr (DTYPE == MXW_DTYPE_FP32) {
        const float4* wp = static_cast<const float4*>(p0) + bi * 8 + half * 4;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float4 v = __ldg(&wp[c]);
            As[k_base + c * 4 + 0][col_st] = v.x;
            As[k_base + c * 4 + 1][col_st] = v.y;
            As[k_base + c * 4 + 2][col_st] = v.z;
            As[k_base + c * 4 + 3][col_st] = v.w;
        }
    }
}

template <int DTYPE, bool RESID>
__global__ void __launch_bounds__(128, 2)
k_gemm_v3_64x32(const void* p0, const void* p1, const void* p2,
                const float* __restrict__ x, float* y,
                const float* resid, int M, int N, int K, int x_stride, bool meta16 = false) {
    alignas(16) __shared__ float As[32][64];  // 8192 B
    alignas(16) __shared__ float Bs[32][32];  // 4096 B
    __shared__ uint32_t smem_lut[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ float smem_nf3[DTYPE == MXW_DTYPE_NF3_K32 ? 8 : 1][32];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut, p2);
        __syncthreads();
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        init_smem_nf3(smem_nf3);
        __syncthreads();
    }

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = warp_id & 1;
    const int warp_n  = warp_id >> 1;
    const int wx      = lane & 7;
    const int wy      = lane >> 3;
    const int m_off   = warp_m * 32 + wx * 4;
    const int n_off   = warp_n * 16 + wy * 4;

    const int m0 = static_cast<int>(blockIdx.x) * 64;
    const int n0 = static_cast<int>(blockIdx.y) * 32;
    const int nb = K >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;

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
    const size_t x_stride4 = static_cast<size_t>(x_stride >> 2);
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 16) ^ (k4 << 2);

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        dequant_16_to_As<DTYPE>(As, p0, p1, p2, m_glob, m_valid, kb, nb, half,
                                k_base, col_st, lane, smem_lut, smem_nf3, meta16);

        const float4 v0 = n0_valid ? __ldg(&x4[static_cast<size_t>(n_glob0) * x_stride4 + (kb << 3) + k4])
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v1 = n1_valid ? __ldg(&x4[static_cast<size_t>(n_glob1) * x_stride4 + (kb << 3) + k4])
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
            float* yrow = y + static_cast<size_t>(n) * M + m_base;
            if (m_aligned4) {
                float4 out4 = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                if constexpr (RESID) {
                    const float4 r4 = *reinterpret_cast<const float4*>(resid + static_cast<size_t>(n) * M + m_base);
                    out4.x += r4.x; out4.y += r4.y; out4.z += r4.z; out4.w += r4.w;
                }
                *reinterpret_cast<float4*>(yrow) = out4;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (m_base + i < M) {
                        float val = acc[j][i];
                        if constexpr (RESID) val += resid[static_cast<size_t>(n) * M + m_base + i];
                        yrow[i] = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 5b. Large-N Prefill Tiled GEMM (BM=128, BN=64, BK=32, 256 threads, <= 28.7 KiB Smem)
//     Supports IQ3_300 & Q4_K32 (> 98% of Qwen3.5-4B prefill FLOPs) + Fused GateUp SwiGLU.
// ============================================================================

__device__ __forceinline__ void fma_step_8x4_v3(float (&acc)[4][8],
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

__device__ __forceinline__ void swizzle_cta_v3(int linear_idx, int grid_m, int grid_n,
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

template <int DTYPE>
__device__ __forceinline__ void dequant_16_to_As128(float (&As)[32][128],
                                                    const void* p0, const void* p1, const void* p2,
                                                    int m_glob, bool m_valid, int kb, int nb,
                                                    int half, int lane, int k_base, int col_st,
                                                    const uint32_t* smem_lut, bool meta16 = false) {
    const size_t bi = static_cast<size_t>(m_glob) * nb + kb;
    const int nsb = nb >> 2;
    const size_t sb_idx = static_cast<size_t>(m_glob) * nsb + (kb >> 2);
    const int sub = kb & 3;

    if constexpr (DTYPE == MXW_DTYPE_Q4_K32) {
        const uint2* qs2 = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        float sc_even = 0.0f;
        uint2 w2 = make_uint2(0u, 0u);
        if (m_valid) {
            w2 = __ldg(&qs2[bi * 2 + half]);
            if (half == 0) sc_even = k32_subscale(__ldg(&ksc[sb_idx]), sub);
        }
        const float sc = __shfl_sync(0xffffffffu, sc_even, lane & ~1);
        if (m_valid) {
            const float M = 8388616.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                As[k_base + i][col_st]     = (__uint_as_float(((w2.x >> (i * 4)) & 0xFu) | 0x4B000000u) - M) * sc;
                As[k_base + 8 + i][col_st] = (__uint_as_float(((w2.y >> (i * 4)) & 0xFu) | 0x4B000000u) - M) * sc;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.0f;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_K32 || DTYPE == MXW_DTYPE_Q5_S32_F16) {
        const uint2* lo4_2 = static_cast<const uint2*>(p0);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        float sc_even = 0.0f;
        uint32_t hb_even = 0u;
        uint2 w2 = make_uint2(0u, 0u);
        if (m_valid) {
            w2 = __ldg(&lo4_2[bi * 2 + half]);
            if (half == 0) {
                if constexpr (DTYPE == MXW_DTYPE_Q5_K32) {
                    sc_even = k32_subscale(__ldg(&static_cast<const uint32_t*>(p1)[sb_idx]), sub);
                } else {
                    sc_even = fp16_u16_to_f32(__ldg(&static_cast<const uint16_t*>(p1)[bi]));
                }
                hb_even = __ldg(&hi1[bi]);
            }
        }
        const float sc = __shfl_sync(0xffffffffu, sc_even, lane & ~1);
        const uint32_t hb = __shfl_sync(0xffffffffu, hb_even, lane & ~1) >> (half * 16);
        if (m_valid) {
            const float M = 8388624.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q0 = ((w2.x >> (i * 4)) & 0xFu) | (((hb >> i) & 1u) << 4);
                const uint32_t q1 = ((w2.y >> (i * 4)) & 0xFu) | (((hb >> (i + 8)) & 1u) << 4);
                As[k_base + i][col_st]     = (__uint_as_float(q0 | 0x4B000000u) - M) * sc;
                As[k_base + 8 + i][col_st] = (__uint_as_float(q1 | 0x4B000000u) - M) * sc;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.0f;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        const uint32_t* is0_u32 = static_cast<const uint32_t*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* s123 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2) + 512);
        uint32_t w_is0 = 0u;
        uint32_t m_a = 0u, m_b = 0u;
        if (m_valid) {
            w_is0 = __ldg(&is0_u32[bi * 2 + half]);
            if (meta16) {
                const uint2* ksc2 = reinterpret_cast<const uint2*>(ksc);
                const uint2 pair = __ldg(&ksc2[sb_idx * 2 + half]);
                m_a = pair.x; // half=0: s1, half=1: s3
                m_b = pair.y; // half=0: s2, half=1: ks
            } else {
                if (half == 0) {
                    m_a = __ldg(&ksc[sb_idx]);
                    m_b = __ldg(&s123[sb_idx * 3 + 0]);
                } else {
                    m_a = __ldg(&s123[sb_idx * 3 + 1]);
                    m_b = __ldg(&s123[sb_idx * 3 + 2]);
                }
            }
        }
        uint32_t ks, s1_w, s2_w, s3_w;
        if (meta16) {
            s1_w = __shfl_sync(0xffffffffu, m_a, lane & ~1);
            s2_w = __shfl_sync(0xffffffffu, m_b, lane & ~1);
            s3_w = __shfl_sync(0xffffffffu, m_a, lane | 1);
            ks   = __shfl_sync(0xffffffffu, m_b, lane | 1);
        } else {
            ks   = __shfl_sync(0xffffffffu, m_a, lane & ~1);
            s1_w = __shfl_sync(0xffffffffu, m_b, lane & ~1);
            s2_w = __shfl_sync(0xffffffffu, m_a, lane | 1);
            s3_w = __shfl_sync(0xffffffffu, m_b, lane | 1);
        }
        if (m_valid) {
            const float sc = k32_subscale(ks, sub) * (1.0f / 127.0f);
            const int g_shift = sub * 8 + half * 4;
            const uint32_t s1 = s1_w >> g_shift;
            const uint32_t s2 = s2_w >> g_shift;
            const uint32_t s3 = s3_w >> g_shift;
            const int bank = lane & 3;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t byte = (w_is0 >> (g * 8)) & 0xFFu;
                const uint32_t u = smem_lut[((byte & 0x7Fu) << 2) | bank];
                float v0 = __uint_as_float((u & 0x0000007Fu) | 0x4B000000u) - 8388608.0f;
                float v1 = __uint_as_float((u & 0x00007F00u) | 0x47000000u) -   32768.0f;
                float v2 = __uint_as_float((u & 0x007F0000u) | 0x43000000u) -     128.0f;
                float v3 = __uint_as_float((u >> 24)         | 0x4B000000u) - 8388608.0f;
                v0 = __uint_as_float(__float_as_uint(v0) ^ ((byte << 24) & 0x80000000u));
                v1 = __uint_as_float(__float_as_uint(v1) ^ (((s1 >> g) & 1u) << 31));
                v2 = __uint_as_float(__float_as_uint(v2) ^ (((s2 >> g) & 1u) << 31));
                v3 = __uint_as_float(__float_as_uint(v3) ^ (((s3 >> g) & 1u) << 31));
                As[k_base + g * 4 + 0][col_st] = v0 * sc;
                As[k_base + g * 4 + 1][col_st] = v1 * sc;
                As[k_base + g * 4 + 2][col_st] = v2 * sc;
                As[k_base + g * 4 + 3][col_st] = v3 * sc;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.0f;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_300) {
        const uint2* lo = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* p2p = static_cast<const uint32_t*>(p2);
        uint32_t w0_l = 0u, w1_l = 0u, m_a = 0u, m_b = 0u;
        if (m_valid) {
            if (half == 0) {
                const uint2 w01 = __ldg(&lo[bi]);
                w0_l = w01.x; w1_l = w01.y;
            }
            if (meta16) {
                const uint2* ksc2 = reinterpret_cast<const uint2*>(ksc);
                const uint2 pair = __ldg(&ksc2[sb_idx * 2 + half]);
                m_a = pair.x; // half=0: p0, half=1: p2
                m_b = pair.y; // half=0: p1, half=1: ks
            } else {
                if (half == 0) {
                    m_a = __ldg(&ksc[sb_idx]);
                    m_b = (sub < 3) ? (__ldg(&p2p[sb_idx * 3 + sub]) & 0x00FFFFFFu) : __ldg(&p2p[sb_idx * 3 + 0]);
                } else if (sub == 3) {
                    m_a = __ldg(&p2p[sb_idx * 3 + 1]);
                    m_b = __ldg(&p2p[sb_idx * 3 + 2]);
                }
            }
        }
        const uint32_t w0 = __shfl_sync(0xffffffffu, w0_l, lane & ~1);
        const uint32_t w1 = __shfl_sync(0xffffffffu, w1_l, lane & ~1);
        uint32_t ks, p0w, p1w, p2w;
        if (meta16) {
            p0w = __shfl_sync(0xffffffffu, m_a, lane & ~1);
            p1w = __shfl_sync(0xffffffffu, m_b, lane & ~1);
            p2w = __shfl_sync(0xffffffffu, m_a, lane | 1);
            ks  = __shfl_sync(0xffffffffu, m_b, lane | 1);
        } else {
            ks  = __shfl_sync(0xffffffffu, m_a, lane & ~1);
            p0w = __shfl_sync(0xffffffffu, m_b, lane & ~1);
            p1w = __shfl_sync(0xffffffffu, m_a, lane | 1);
            p2w = __shfl_sync(0xffffffffu, m_b, lane | 1);
        }
        if (m_valid) {
            const float sc = uf12_4x5_subscale(ks, sub) * MXW_CF3_INV_NORM;
            const uint32_t w2_24 = meta16
                ? ((sub == 0) ? (p0w & 0x00FFFFFFu)
                 : (sub == 1) ? (p1w & 0x00FFFFFFu)
                 : (sub == 2) ? (p2w & 0x00FFFFFFu)
                              : ((p0w >> 24) | ((p1w >> 16) & 0xFF00u) | ((p2w >> 8) & 0xFF0000u)))
                : ((sub < 3) ? p0w : ((p0w >> 24) | ((p1w >> 16) & 0xFF00u) | ((p2w >> 8) & 0xFF0000u)));
            const uint32_t cw = w2_24 << 2;
            const uint32_t pw = w0 ^ w1 ^ cw;
            const uint32_t dw = cf3_300_build_D(w0, w1, pw);
            if (half == 0) {
                As[k_base +  0][col_st] = cf3_shape(cf3_extract_u< 2>(w0)) * sc;
                As[k_base +  1][col_st] = cf3_shape(cf3_extract_u< 2>(w1)) * sc;
                As[k_base +  2][col_st] = cf3_shape(cf3_extract_u< 2>(cw)) * sc;
                As[k_base +  3][col_st] = cf3_shape(cf3_extract_u< 2>(dw)) * sc;
                As[k_base +  4][col_st] = cf3_shape(cf3_extract_u< 5>(w0)) * sc;
                As[k_base +  5][col_st] = cf3_shape(cf3_extract_u< 5>(w1)) * sc;
                As[k_base +  6][col_st] = cf3_shape(cf3_extract_u< 5>(cw)) * sc;
                As[k_base +  7][col_st] = cf3_shape(cf3_extract_u< 5>(dw)) * sc;
                As[k_base +  8][col_st] = cf3_shape(cf3_extract_u< 8>(w0)) * sc;
                As[k_base +  9][col_st] = cf3_shape(cf3_extract_u< 8>(w1)) * sc;
                As[k_base + 10][col_st] = cf3_shape(cf3_extract_u< 8>(cw)) * sc;
                As[k_base + 11][col_st] = cf3_shape(cf3_extract_u< 8>(dw)) * sc;
                As[k_base + 12][col_st] = cf3_shape(cf3_extract_u<11>(w0)) * sc;
                As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<11>(w1)) * sc;
                As[k_base + 14][col_st] = cf3_shape(cf3_extract_u<11>(cw)) * sc;
                As[k_base + 15][col_st] = cf3_shape(cf3_extract_u<11>(dw)) * sc;
            } else {
                As[k_base +  0][col_st] = cf3_shape(cf3_extract_u<14>(w0)) * sc;
                As[k_base +  1][col_st] = cf3_shape(cf3_extract_u<14>(w1)) * sc;
                As[k_base +  2][col_st] = cf3_shape(cf3_extract_u<14>(cw)) * sc;
                As[k_base +  3][col_st] = cf3_shape(cf3_extract_u<14>(dw)) * sc;
                As[k_base +  4][col_st] = cf3_shape(cf3_extract_u<17>(w0)) * sc;
                As[k_base +  5][col_st] = cf3_shape(cf3_extract_u<17>(w1)) * sc;
                As[k_base +  6][col_st] = cf3_shape(cf3_extract_u<17>(cw)) * sc;
                As[k_base +  7][col_st] = cf3_shape(cf3_extract_u<17>(dw)) * sc;
                As[k_base +  8][col_st] = cf3_shape(cf3_extract_u<20>(w0)) * sc;
                As[k_base +  9][col_st] = cf3_shape(cf3_extract_u<20>(w1)) * sc;
                As[k_base + 10][col_st] = cf3_shape(cf3_extract_u<20>(cw)) * sc;
                As[k_base + 11][col_st] = cf3_shape(cf3_extract_u<20>(dw)) * sc;
                As[k_base + 12][col_st] = cf3_shape(cf3_extract_u<20>(w0 >> 3)) * sc;
                As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<20>(w1 >> 3)) * sc;
                As[k_base + 14][col_st] = cf3_shape(cf3_extract_u<20>(w2_24 >> 1)) * sc;
                As[k_base + 15][col_st] = cf3_shape(cf3_extract_u<20>(cf3_300_build_D7_s20(w1, pw))) * sc;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.0f;
        }
    } else if constexpr (DTYPE == MXW_DTYPE_CF3_K32) {
        const uint2* lo = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* w2p = static_cast<const uint32_t*>(p2);
        uint32_t w0_l = 0u, w1_l = 0u, w2_l = 0u, ks_l = 0u;
        if (m_valid) {
            if (half == 0) {
                const uint2 w01 = __ldg(&lo[bi]);
                w0_l = w01.x; w1_l = w01.y;
                ks_l = __ldg(&ksc[sb_idx]);
            } else {
                w2_l = __ldg(&w2p[bi]);
            }
        }
        const uint32_t w0 = __shfl_sync(0xffffffffu, w0_l, lane & ~1);
        const uint32_t w1 = __shfl_sync(0xffffffffu, w1_l, lane & ~1);
        const uint32_t ks = __shfl_sync(0xffffffffu, ks_l, lane & ~1);
        if (m_valid) {
            const float sc = uf12_4x5_subscale(ks, sub) * MXW_CF3_INV_NORM;
            if (half == 0) {
                const uint32_t ahi = w0 >> 11;
                As[k_base +  0][col_st] = cf3_shape(cf3_extract_u< 2>(w0))  * sc;
                As[k_base +  1][col_st] = cf3_shape(cf3_extract_u< 5>(w0))  * sc;
                As[k_base +  2][col_st] = cf3_shape(cf3_extract_u< 8>(w0))  * sc;
                As[k_base +  3][col_st] = cf3_shape(cf3_extract_u<11>(w0))  * sc;
                As[k_base +  4][col_st] = cf3_shape(cf3_extract_u<14>(w0))  * sc;
                As[k_base +  5][col_st] = cf3_shape(cf3_extract_u<17>(w0))  * sc;
                As[k_base +  6][col_st] = cf3_shape(cf3_extract_u<20>(w0))  * sc;
                As[k_base +  7][col_st] = cf3_shape(cf3_extract_u<12>(ahi)) * sc;
                As[k_base +  8][col_st] = cf3_shape(cf3_extract_u<15>(ahi)) * sc;
                As[k_base +  9][col_st] = cf3_shape(cf3_extract_u<18>(ahi)) * sc;
                As[k_base + 10][col_st] = cf3_shape(cf3_extract_u< 2>(w1))  * sc;
                As[k_base + 11][col_st] = cf3_shape(cf3_extract_u< 5>(w1))  * sc;
                As[k_base + 12][col_st] = cf3_shape(cf3_extract_u< 8>(w1))  * sc;
                As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<11>(w1))  * sc;
                As[k_base + 14][col_st] = cf3_shape(cf3_extract_u<14>(w1))  * sc;
                As[k_base + 15][col_st] = cf3_shape(cf3_extract_u<17>(w1))  * sc;
            } else {
                const uint32_t w2 = w2_l;
                const uint32_t bhi = w1 >> 11;
                const uint32_t chi = w2 >> 11;
                const uint32_t t30 = ((w0 << 1) & 6u) | ((w2 << 3) & 8u);
                const uint32_t t31 = ((w1 << 1) & 6u) | ((w2 << 2) & 8u);
                As[k_base +  0][col_st] = cf3_shape(cf3_extract_u<20>(w1))  * sc;
                As[k_base +  1][col_st] = cf3_shape(cf3_extract_u<12>(bhi)) * sc;
                As[k_base +  2][col_st] = cf3_shape(cf3_extract_u<15>(bhi)) * sc;
                As[k_base +  3][col_st] = cf3_shape(cf3_extract_u<18>(bhi)) * sc;
                As[k_base +  4][col_st] = cf3_shape(cf3_extract_u< 2>(w2))  * sc;
                As[k_base +  5][col_st] = cf3_shape(cf3_extract_u< 5>(w2))  * sc;
                As[k_base +  6][col_st] = cf3_shape(cf3_extract_u< 8>(w2))  * sc;
                As[k_base +  7][col_st] = cf3_shape(cf3_extract_u<11>(w2))  * sc;
                As[k_base +  8][col_st] = cf3_shape(cf3_extract_u<14>(w2))  * sc;
                As[k_base +  9][col_st] = cf3_shape(cf3_extract_u<17>(w2))  * sc;
                As[k_base + 10][col_st] = cf3_shape(cf3_extract_u<20>(w2))  * sc;
                As[k_base + 11][col_st] = cf3_shape(cf3_extract_u<12>(chi)) * sc;
                As[k_base + 12][col_st] = cf3_shape(cf3_extract_u<15>(chi)) * sc;
                As[k_base + 13][col_st] = cf3_shape(cf3_extract_u<18>(chi)) * sc;
                As[k_base + 14][col_st] = cf3_shape(cf3_extract_u< 1>(t30)) * sc;
                As[k_base + 15][col_st] = cf3_shape(cf3_extract_u< 1>(t31)) * sc;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) As[k_base + i][col_st] = 0.0f;
        }
    }
}

template <int DTYPE, bool RESID, bool ALIGNED_MN>
__global__ void __launch_bounds__(256, 2)
k_gemm_v3_128x64(const void* p0, const void* p1, const void* p2,
                 const float* __restrict__ x, float* y,
                 const float* resid, int M, int N, int K, int x_stride, bool meta16 = false) {
    alignas(16) __shared__ float As[32][128]; // 16384 B
    alignas(16) __shared__ float Bs[32][64];  //  8192 B
    __shared__ uint32_t smem_lut[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1][DTYPE == MXW_DTYPE_IQ3_300 ? 4 : 1];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut_rep(smem_lut, p2);
        __syncthreads();
    }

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

    int bx, by;
    swizzle_cta_v3(static_cast<int>(blockIdx.x), (M + 127) >> 7, (N + 63) >> 6, bx, by);
    const int m0 = bx * 128;
    const int n0 = by * 64;
    const int nb = K >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;

    const int row_local = tid >> 1;
    const int half      = tid & 1;
    const int k_base    = half * 16;
    const int col_st    = row_local ^ (half * 16);
    const int m_glob    = m0 + row_local;
    const bool m_valid  = ALIGNED_MN ? true : (m_glob < M);

    const int k4        = tid & 7;
    const int n_base    = tid >> 3;
    const int n_glob0   = n0 + n_base;
    const int n_glob1   = n0 + n_base + 32;
    const bool n0_valid = ALIGNED_MN ? true : (n_glob0 < N);
    const bool n1_valid = ALIGNED_MN ? true : (n_glob1 < N);
    const size_t x_stride4 = static_cast<size_t>(x_stride >> 2);
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 32) ^ (k4 << 2);

    const float4* x4_p0 = x4 + static_cast<size_t>(n_glob0) * x_stride4 + k4;
    const float4* x4_p1 = x4 + static_cast<size_t>(n_glob1) * x_stride4 + k4;
    float4 pf_x0 = n0_valid ? __ldg(x4_p0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 pf_x1 = n1_valid ? __ldg(x4_p1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        dequant_16_to_As128<DTYPE>(As, p0, p1, p2, m_glob, m_valid, kb, nb,
                                   half, lane, k_base, col_st, &smem_lut[0][0], meta16);

        Bs[k4 * 4 + 0][b_col0] = pf_x0.x; Bs[k4 * 4 + 1][b_col0] = pf_x0.y;
        Bs[k4 * 4 + 2][b_col0] = pf_x0.z; Bs[k4 * 4 + 3][b_col0] = pf_x0.w;
        Bs[k4 * 4 + 0][b_col1] = pf_x1.x; Bs[k4 * 4 + 1][b_col1] = pf_x1.y;
        Bs[k4 * 4 + 2][b_col1] = pf_x1.z; Bs[k4 * 4 + 3][b_col1] = pf_x1.w;

        __syncthreads();

        const int kb_next = kb + 1;
        if (kb_next < nb) {
            x4_p0 += 8;
            x4_p1 += 8;
            if (n0_valid) pf_x0 = __ldg(x4_p0);
            if (n1_valid) pf_x1 = __ldg(x4_p1);
        }

#pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_off0]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_off1]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4_v3(acc, a0, a1, b);
        }
#pragma unroll 8
        for (int k = 16; k < 32; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_off0 ^ 16]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_off1 ^ 16]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4_v3(acc, a0, a1, b);
        }

        if (kb + 1 < nb) __syncthreads();
    }

    const int m_base0 = m0 + m_off0;
    const int m_base1 = m0 + m_off1;
    if constexpr (ALIGNED_MN) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + n_off + j;
            const size_t row_off = static_cast<size_t>(n) * M;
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
                const size_t row_off = static_cast<size_t>(n) * M;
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

template <int DTYPE, bool ALIGNED_MN>
__global__ void __launch_bounds__(256, 2)
k_gemm_v3_gateup_swiglu_128x64(const void* gp0, const void* gp1, const void* gp2,
                               const void* up0, const void* up1, const void* up2,
                               const float* __restrict__ x, float* __restrict__ out,
                               int M, int N, int K, bool meta16 = false) {
    alignas(16) __shared__ float As[32][128]; // 16384 B (0..63 = gate, 64..127 = up)
    alignas(16) __shared__ float Bs[32][64];  //  8192 B
    __shared__ uint32_t smem_lut_g[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1][DTYPE == MXW_DTYPE_IQ3_300 ? 4 : 1];
    __shared__ uint32_t smem_lut_u[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1][DTYPE == MXW_DTYPE_IQ3_300 ? 4 : 1];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut_rep(smem_lut_g, gp2);
        init_smem_iq3_lut_rep(smem_lut_u, up2);
        __syncthreads();
    }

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
    swizzle_cta_v3(static_cast<int>(blockIdx.x), (M + 63) >> 6, (N + 63) >> 6, bx, by);
    const int m0 = bx * 64;
    const int n0 = by * 64;
    const int nb = K >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;

    const int row_local = tid >> 1; // 0..63 = gate, 64..127 = up (warp-uniform!)
    const int half      = tid & 1;
    const int k_base    = half * 16;
    const int col_st    = row_local ^ (half * 16);
    const bool is_up    = (row_local >= 64);
    const int m_glob    = m0 + (row_local & 63);
    const bool m_valid  = ALIGNED_MN ? true : (m_glob < M);

    const void* wp0 = is_up ? up0 : gp0;
    const void* wp1 = is_up ? up1 : gp1;
    const void* wp2 = is_up ? up2 : gp2;
    const uint32_t* lut_ptr = is_up ? &smem_lut_u[0][0] : &smem_lut_g[0][0];

    const int k4        = tid & 7;
    const int n_base    = tid >> 3;
    const int n_glob0   = n0 + n_base;
    const int n_glob1   = n0 + n_base + 32;
    const bool n0_valid = ALIGNED_MN ? true : (n_glob0 < N);
    const bool n1_valid = ALIGNED_MN ? true : (n_glob1 < N);
    const size_t x_stride4 = static_cast<size_t>(K >> 2);
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 32) ^ (k4 << 2);

    const float4* x4_p0 = x4 + static_cast<size_t>(n_glob0) * x_stride4 + k4;
    const float4* x4_p1 = x4 + static_cast<size_t>(n_glob1) * x_stride4 + k4;
    float4 pf_x0 = n0_valid ? __ldg(x4_p0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 pf_x1 = n1_valid ? __ldg(x4_p1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        dequant_16_to_As128<DTYPE>(As, wp0, wp1, wp2, m_glob, m_valid, kb, nb,
                                   half, lane, k_base, col_st, lut_ptr, meta16);

        Bs[k4 * 4 + 0][b_col0] = pf_x0.x; Bs[k4 * 4 + 1][b_col0] = pf_x0.y;
        Bs[k4 * 4 + 2][b_col0] = pf_x0.z; Bs[k4 * 4 + 3][b_col0] = pf_x0.w;
        Bs[k4 * 4 + 0][b_col1] = pf_x1.x; Bs[k4 * 4 + 1][b_col1] = pf_x1.y;
        Bs[k4 * 4 + 2][b_col1] = pf_x1.z; Bs[k4 * 4 + 3][b_col1] = pf_x1.w;

        __syncthreads();

        const int kb_next = kb + 1;
        if (kb_next < nb) {
            x4_p0 += 8;
            x4_p1 += 8;
            if (n0_valid) pf_x0 = __ldg(x4_p0);
            if (n1_valid) pf_x1 = __ldg(x4_p1);
        }

#pragma unroll 8
        for (int k = 0; k < 16; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_gate_off]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_up_off]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4_v3(acc, a0, a1, b);
        }
#pragma unroll 8
        for (int k = 16; k < 32; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][m_gate_off ^ 16]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[k][m_up_off ^ 16]);
            const float4 b  = *reinterpret_cast<const float4*>(&Bs[k][n_off ^ (k & 28)]);
            fma_step_8x4_v3(acc, a0, a1, b);
        }

        if (kb + 1 < nb) __syncthreads();
    }

    const int m_base = m0 + m_gate_off;
    if constexpr (ALIGNED_MN) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + n_off + j;
            const size_t row_off = static_cast<size_t>(n) * M;
            const float4 o = make_float4(
                silu_f32(acc[j][0]) * acc[j][4],
                silu_f32(acc[j][1]) * acc[j][5],
                silu_f32(acc[j][2]) * acc[j][6],
                silu_f32(acc[j][3]) * acc[j][7]);
            *reinterpret_cast<float4*>(out + row_off + m_base) = o;
        }
    } else {
        const bool m_ok4 = (m_base + 3 < M) && ((M & 3) == 0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + n_off + j;
            if (n < N) {
                const size_t row_off = static_cast<size_t>(n) * M;
                if (m_ok4) {
                    const float4 o = make_float4(
                        silu_f32(acc[j][0]) * acc[j][4],
                        silu_f32(acc[j][1]) * acc[j][5],
                        silu_f32(acc[j][2]) * acc[j][6],
                        silu_f32(acc[j][3]) * acc[j][7]);
                    *reinterpret_cast<float4*>(out + row_off + m_base) = o;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (m_base + i < M) {
                            out[row_off + m_base + i] = silu_f32(acc[j][i]) * acc[j][4 + i];
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// K-Segment Sizing & Persistent Grid Helpers (hard <= 32 KiB Smem)
// ============================================================================

inline int choose_k_seg_b1(int K, int lut_b = 0) {
    constexpr int kMaxSmem3Cta = 20480; // <= 21504 B total Smem -> 3 CTAs/SMM on GM107
    if (K * 4 + lut_b <= kMaxSmem3Cta) return K;
    if (K % 4608 == 0) return 4608; // K=9216 -> 2 segments of 4608 (18 KiB xs4)
    if (K % 3584 == 0) return 3584; // K=7168 -> 2 segments of 3584 (14 KiB xs4)
    return 4096;
}

inline int choose_k_seg_multi(int K, int B, int extra_smem_bytes, int smem_limit) {
    if (K <= 2560 && static_cast<int>(static_cast<size_t>(B) * K * sizeof(float)) + extra_smem_bytes <= smem_limit) {
        return K; // Single-segment persistent!
    }
    if (static_cast<int>(static_cast<size_t>(B) * 2048 * sizeof(float)) + extra_smem_bytes <= smem_limit) {
        return 2048; // nb_seg = 64 -> 0% dead warp lanes in full segments (K=4096, 9216, ...)
    }
    int max_k = ((smem_limit - extra_smem_bytes) / (B * 4)) & ~127;
    if (max_k > 2048) max_k = 2048;
    if (max_k < 128) max_k = 128;
    if (K <= max_k) return K;
    for (int seg = max_k; seg >= 128; seg -= 128) {
        if (K % seg == 0) return seg;
    }
    return max_k;
}

static constexpr int kPersistGrid = 24; // 8x GM107 SMM count (3 SMMs * 2..4 blk/SMM)

template <int DTYPE, bool META16>
cudaError_t launch_gemv_v3_typed_m(const V3WeightView& w, const float* x, const float* norm_w,
                                   const float* resid, const uint32_t* inv_map, float* y,
                                   int M, int K, float eps, cudaStream_t st) {
    const int lut_b = (DTYPE == MXW_DTYPE_IQ3_300) ? 512 : 0;
    const int k_seg = choose_k_seg_b1(K, lut_b);
    const size_t smem = static_cast<size_t>(k_seg) * sizeof(float);
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
    const bool single_seg = (k_seg >= K);
    const int grid = single_seg ? (num_tiles < kPersistGrid ? num_tiles : kPersistGrid) : num_tiles;
    if (single_seg) {
        if (inv_map != nullptr) {
            k_gemv_v3_f32<DTYPE, false, false, true, true, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, nullptr, nullptr, inv_map, y, M, K, k_seg, eps);
        } else if (norm_w && resid) {
            k_gemv_v3_f32<DTYPE, true, true, false, true, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, norm_w, resid, nullptr, y, M, K, k_seg, eps);
        } else if (norm_w) {
            k_gemv_v3_f32<DTYPE, true, false, false, true, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, norm_w, nullptr, nullptr, y, M, K, k_seg, eps);
        } else if (resid) {
            k_gemv_v3_f32<DTYPE, false, true, false, true, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, nullptr, resid, nullptr, y, M, K, k_seg, eps);
        } else {
            k_gemv_v3_f32<DTYPE, false, false, false, true, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, nullptr, nullptr, nullptr, y, M, K, k_seg, eps);
        }
    } else {
        if (inv_map != nullptr) {
            k_gemv_v3_f32<DTYPE, false, false, true, false, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, nullptr, nullptr, inv_map, y, M, K, k_seg, eps);
        } else if (norm_w && resid) {
            k_gemv_v3_f32<DTYPE, true, true, false, false, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, norm_w, resid, nullptr, y, M, K, k_seg, eps);
        } else if (norm_w) {
            k_gemv_v3_f32<DTYPE, true, false, false, false, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, norm_w, nullptr, nullptr, y, M, K, k_seg, eps);
        } else if (resid) {
            k_gemv_v3_f32<DTYPE, false, true, false, false, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, nullptr, resid, nullptr, y, M, K, k_seg, eps);
        } else {
            k_gemv_v3_f32<DTYPE, false, false, false, false, META16><<<grid, V3_THREADS, smem, st>>>(
                w.p0, w.p1, w.p2, x, nullptr, nullptr, nullptr, y, M, K, k_seg, eps);
        }
    }
    return cudaGetLastError();
}

template <int DTYPE>
cudaError_t launch_gemv_v3_typed(const V3WeightView& w, const float* x, const float* norm_w,
                                 const float* resid, const uint32_t* inv_map, float* y,
                                 int M, int K, float eps, cudaStream_t st) {
    if constexpr (DTYPE == MXW_DTYPE_IQ3_300 || DTYPE == MXW_DTYPE_CF3_300) {
        if (w.meta16_packed) {
            return launch_gemv_v3_typed_m<DTYPE, true>(w, x, norm_w, resid, inv_map, y, M, K, eps, st);
        }
    }
    return launch_gemv_v3_typed_m<DTYPE, false>(w, x, norm_w, resid, inv_map, y, M, K, eps, st);
}

template <int DTYPE, int B, bool META16>
cudaError_t launch_gemv_v3_multi_typed_m(const V3WeightView& w, const float* x, const float* resid,
                                         const uint32_t* inv_map, float* y,
                                         int M, int K, int x_stride, int y_stride, cudaStream_t st) {
    constexpr int THREADS = (B == 4) ? 512 : 256;
    constexpr int HWARPS  = THREADS / 16;
    constexpr int SMEM_LIM = (THREADS == 512) ? 49152 : 32768;
    const int lut_b = (DTYPE == MXW_DTYPE_IQ3_300) ? 512 : 0;
    const int k_seg = choose_k_seg_multi(K, B, lut_b, SMEM_LIM);
    const size_t smem = static_cast<size_t>(B) * k_seg * sizeof(float);
    const int num_tiles = (M + HWARPS * 4 - 1) / (HWARPS * 4);
    const int grid = (k_seg >= K) ? (num_tiles < kPersistGrid ? num_tiles : kPersistGrid) : num_tiles;
    const int eff_xs = (x_stride > 0) ? x_stride : K;
    if (inv_map != nullptr) {
        k_gemv_v3_multi_f32<DTYPE, B, THREADS, false, true, META16><<<grid, THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, nullptr, inv_map, y, M, K, k_seg, eff_xs, y_stride);
    } else if (resid != nullptr) {
        k_gemv_v3_multi_f32<DTYPE, B, THREADS, true, false, META16><<<grid, THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, resid, nullptr, y, M, K, k_seg, eff_xs, y_stride);
    } else {
        k_gemv_v3_multi_f32<DTYPE, B, THREADS, false, false, META16><<<grid, THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, nullptr, nullptr, y, M, K, k_seg, eff_xs, y_stride);
    }
    return cudaGetLastError();
}

template <int DTYPE, int B>
cudaError_t launch_gemv_v3_multi_typed(const V3WeightView& w, const float* x, const float* resid,
                                       const uint32_t* inv_map, float* y,
                                       int M, int K, int x_stride, int y_stride, cudaStream_t st) {
    if constexpr (DTYPE == MXW_DTYPE_IQ3_300 || DTYPE == MXW_DTYPE_CF3_300) {
        if (w.meta16_packed) {
            return launch_gemv_v3_multi_typed_m<DTYPE, B, true>(w, x, resid, inv_map, y, M, K, x_stride, y_stride, st);
        }
    }
    return launch_gemv_v3_multi_typed_m<DTYPE, B, false>(w, x, resid, inv_map, y, M, K, x_stride, y_stride, st);
}

template <int DTYPE>
cudaError_t launch_gemv_v3_multi_b(const V3WeightView& w, const float* x, const float* resid,
                                   const uint32_t* inv_map, float* y,
                                   int M, int K, int B, int x_stride, int y_stride, cudaStream_t st) {
    if (B == 2) return launch_gemv_v3_multi_typed<DTYPE, 2>(w, x, resid, inv_map, y, M, K, x_stride, y_stride, st);
    if (B == 3) return launch_gemv_v3_multi_typed<DTYPE, 3>(w, x, resid, inv_map, y, M, K, x_stride, y_stride, st);
    if (B == 4) return launch_gemv_v3_multi_typed<DTYPE, 4>(w, x, resid, inv_map, y, M, K, x_stride, y_stride, st);
    return cudaErrorInvalidValue;
}

template <int DTYPE, bool META16>
cudaError_t launch_gateup_v3_typed_m(const V3WeightView& g, const V3WeightView& u,
                                     const float* x, const float* norm_w, float* out,
                                     int M, int K, float eps, cudaStream_t st) {
    const int lut_b = (DTYPE == MXW_DTYPE_IQ3_300) ? 4096 : 0;
    const int k_seg = choose_k_seg_b1(K, lut_b);
    const size_t smem = static_cast<size_t>(k_seg) * sizeof(float);
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
    const int grid = (k_seg >= K) ? (num_tiles < kPersistGrid ? num_tiles : kPersistGrid) : num_tiles;
    if (norm_w) {
        k_gateup_swiglu_v3_f32<DTYPE, true, META16><<<grid, V3_THREADS, smem, st>>>(
            g.p0, g.p1, g.p2, u.p0, u.p1, u.p2, x, norm_w, out, M, K, k_seg, eps);
    } else {
        k_gateup_swiglu_v3_f32<DTYPE, false, META16><<<grid, V3_THREADS, smem, st>>>(
            g.p0, g.p1, g.p2, u.p0, u.p1, u.p2, x, nullptr, out, M, K, k_seg, eps);
    }
    return cudaGetLastError();
}

template <int DTYPE>
cudaError_t launch_gateup_v3_typed(const V3WeightView& g, const V3WeightView& u,
                                   const float* x, const float* norm_w, float* out,
                                   int M, int K, float eps, cudaStream_t st) {
    if constexpr (DTYPE == MXW_DTYPE_IQ3_300 || DTYPE == MXW_DTYPE_CF3_300) {
        if (g.meta16_packed && u.meta16_packed) {
            return launch_gateup_v3_typed_m<DTYPE, true>(g, u, x, norm_w, out, M, K, eps, st);
        }
    }
    return launch_gateup_v3_typed_m<DTYPE, false>(g, u, x, norm_w, out, M, K, eps, st);
}

template <int DTYPE, int B>
cudaError_t launch_gateup_v3_multi_typed(const V3WeightView& g, const V3WeightView& u,
                                         const float* x, float* out, int M, int K, cudaStream_t st) {
    constexpr int THREADS = (B == 4) ? 512 : 256;
    constexpr int HWARPS  = THREADS / 16;
    constexpr int SMEM_LIM = (THREADS == 512) ? 49152 : 32768;
    const int lut_b = (DTYPE == MXW_DTYPE_IQ3_300) ? 1024 : 0;
    const int k_seg = choose_k_seg_multi(K, B, lut_b, SMEM_LIM);
    const size_t smem = static_cast<size_t>(B) * k_seg * sizeof(float);
    const int num_tiles = (M + HWARPS * 2 - 1) / (HWARPS * 2);
    const int grid = (k_seg >= K) ? (num_tiles < kPersistGrid ? num_tiles : kPersistGrid) : num_tiles;
    if constexpr (DTYPE == MXW_DTYPE_IQ3_300 || DTYPE == MXW_DTYPE_CF3_300) {
        if (g.meta16_packed && u.meta16_packed) {
            k_gateup_swiglu_v3_multi_f32<DTYPE, B, THREADS, true><<<grid, THREADS, smem, st>>>(
                g.p0, g.p1, g.p2, u.p0, u.p1, u.p2, x, out, M, K, k_seg);
            return cudaGetLastError();
        }
    }
    k_gateup_swiglu_v3_multi_f32<DTYPE, B, THREADS, false><<<grid, THREADS, smem, st>>>(
        g.p0, g.p1, g.p2, u.p0, u.p1, u.p2, x, out, M, K, k_seg);
    return cudaGetLastError();
}

template <int DTYPE>
cudaError_t launch_gemm_v3_typed(const V3WeightView& w, const float* x, float* y,
                                 const float* resid, int M, int N, int K, int x_stride, cudaStream_t st) {
    const int eff_xs = (x_stride > 0) ? x_stride : K;
    if constexpr (DTYPE == MXW_DTYPE_IQ3_300 || DTYPE == MXW_DTYPE_Q4_K32 ||
                  DTYPE == MXW_DTYPE_Q5_K32 || DTYPE == MXW_DTYPE_Q5_S32_F16 ||
                  DTYPE == MXW_DTYPE_CF3_300 || DTYPE == MXW_DTYPE_CF3_K32) {
        if (N > 32) {
            const int grid_1d = ((M + 127) >> 7) * ((N + 63) >> 6);
            const bool aligned = ((M & 127) == 0) && ((N & 63) == 0);
            if (aligned) {
                if (resid) k_gemm_v3_128x64<DTYPE, true,  true><<<grid_1d, 256, 0, st>>>(w.p0, w.p1, w.p2, x, y, resid, M, N, K, eff_xs, w.meta16_packed);
                else       k_gemm_v3_128x64<DTYPE, false, true><<<grid_1d, 256, 0, st>>>(w.p0, w.p1, w.p2, x, y, nullptr, M, N, K, eff_xs, w.meta16_packed);
            } else {
                if (resid) k_gemm_v3_128x64<DTYPE, true,  false><<<grid_1d, 256, 0, st>>>(w.p0, w.p1, w.p2, x, y, resid, M, N, K, eff_xs, w.meta16_packed);
                else       k_gemm_v3_128x64<DTYPE, false, false><<<grid_1d, 256, 0, st>>>(w.p0, w.p1, w.p2, x, y, nullptr, M, N, K, eff_xs, w.meta16_packed);
            }
            return cudaGetLastError();
        }
    }
    const dim3 grid((M + 63) / 64, (N + 31) / 32);
    if (resid) {
        k_gemm_v3_64x32<DTYPE, true><<<grid, 128, 0, st>>>(w.p0, w.p1, w.p2, x, y, resid, M, N, K, eff_xs, w.meta16_packed);
    } else {
        k_gemm_v3_64x32<DTYPE, false><<<grid, 128, 0, st>>>(w.p0, w.p1, w.p2, x, y, nullptr, M, N, K, eff_xs, w.meta16_packed);
    }
    return cudaGetLastError();
}

template <int DTYPE, bool META16>
cudaError_t launch_lmhead_tier_b1_m(const V3WeightView& v, const float* xn,
                                    const uint32_t* inv_map, float* logits,
                                    LmHeadArgmaxScratch* scratch, int part_offset,
                                    int M, int K, int valid_vocab, int grid,
                                    bool write_logits, bool track_argmax,
                                    cudaStream_t st) {
    const size_t smem = static_cast<size_t>(K) * sizeof(float);
    if (write_logits && track_argmax) {
        k_lmhead_tier_v3_f32<DTYPE, true, true, META16><<<grid, V3_THREADS, smem, st>>>(
            v.p0, v.p1, v.p2, xn, inv_map, logits, scratch, part_offset, M, K, valid_vocab);
    } else if (write_logits && !track_argmax) {
        k_lmhead_tier_v3_f32<DTYPE, true, false, META16><<<grid, V3_THREADS, smem, st>>>(
            v.p0, v.p1, v.p2, xn, inv_map, logits, scratch, part_offset, M, K, valid_vocab);
    } else {
        k_lmhead_tier_v3_f32<DTYPE, false, true, META16><<<grid, V3_THREADS, smem, st>>>(
            v.p0, v.p1, v.p2, xn, inv_map, logits, scratch, part_offset, M, K, valid_vocab);
    }
    return cudaGetLastError();
}

template <int DTYPE>
cudaError_t launch_lmhead_tier_b1(const V3WeightView& v, const float* xn,
                                  const uint32_t* inv_map, float* logits,
                                  LmHeadArgmaxScratch* scratch, int part_offset,
                                  int M, int K, int valid_vocab, int grid,
                                  bool write_logits, bool track_argmax,
                                  cudaStream_t st) {
    if constexpr (DTYPE == MXW_DTYPE_CF3_300) {
        if (v.meta16_packed) {
            return launch_lmhead_tier_b1_m<DTYPE, true>(
                v, xn, inv_map, logits, scratch, part_offset, M, K, valid_vocab, grid, write_logits, track_argmax, st);
        }
    }
    return launch_lmhead_tier_b1_m<DTYPE, false>(
        v, xn, inv_map, logits, scratch, part_offset, M, K, valid_vocab, grid, write_logits, track_argmax, st);
}

template <int DTYPE, int B, bool META16>
cudaError_t launch_lmhead_tier_multi_bm(const V3WeightView& v, const float* xn,
                                        const uint32_t* inv_map, float* logits,
                                        LmHeadArgmaxScratch* scratch, int part_offset,
                                        int M, int K, int y_stride, int valid_vocab, int grid,
                                        bool write_logits, bool track_argmax, cudaStream_t st) {
    constexpr int THREADS = (B == 4) ? 512 : 256;
    constexpr int SMEM_LIM = (THREADS == 512) ? 49152 : 32768;
    constexpr int kExtra = (THREADS == 512) ? 1024 : 512; // sm_bv/sm_bi for HWARPS
    const int k_seg = choose_k_seg_multi(K, B, kExtra, SMEM_LIM);
    const size_t smem = static_cast<size_t>(B) * k_seg * sizeof(float);
    if (write_logits && track_argmax) {
        k_lmhead_tier_v3_multi_f32<DTYPE, B, THREADS, true, true, META16><<<grid, THREADS, smem, st>>>(
            v.p0, v.p1, v.p2, xn, inv_map, logits, scratch, part_offset, M, K, k_seg, y_stride, valid_vocab);
    } else if (write_logits && !track_argmax) {
        k_lmhead_tier_v3_multi_f32<DTYPE, B, THREADS, true, false, META16><<<grid, THREADS, smem, st>>>(
            v.p0, v.p1, v.p2, xn, inv_map, logits, scratch, part_offset, M, K, k_seg, y_stride, valid_vocab);
    } else {
        k_lmhead_tier_v3_multi_f32<DTYPE, B, THREADS, false, true, META16><<<grid, THREADS, smem, st>>>(
            v.p0, v.p1, v.p2, xn, inv_map, logits, scratch, part_offset, M, K, k_seg, y_stride, valid_vocab);
    }
    return cudaGetLastError();
}

template <int DTYPE, int B>
cudaError_t launch_lmhead_tier_multi_b(const V3WeightView& v, const float* xn,
                                       const uint32_t* inv_map, float* logits,
                                       LmHeadArgmaxScratch* scratch, int part_offset,
                                       int M, int K, int y_stride, int valid_vocab, int grid,
                                       bool write_logits, bool track_argmax, cudaStream_t st) {
    if constexpr (DTYPE == MXW_DTYPE_CF3_300) {
        if (v.meta16_packed) {
            return launch_lmhead_tier_multi_bm<DTYPE, B, true>(
                v, xn, inv_map, logits, scratch, part_offset, M, K, y_stride, valid_vocab, grid, write_logits, track_argmax, st);
        }
    }
    return launch_lmhead_tier_multi_bm<DTYPE, B, false>(
        v, xn, inv_map, logits, scratch, part_offset, M, K, y_stride, valid_vocab, grid, write_logits, track_argmax, st);
}

template <int DTYPE>
cudaError_t launch_lmhead_tier_multi(const V3WeightView& v, const float* xn,
                                     const uint32_t* inv_map, float* logits,
                                     LmHeadArgmaxScratch* scratch, int part_offset,
                                     int M, int K, int B, int y_stride, int valid_vocab, int grid,
                                     bool write_logits, bool track_argmax, cudaStream_t st) {
    if (B == 2) return launch_lmhead_tier_multi_b<DTYPE, 2>(v, xn, inv_map, logits, scratch, part_offset, M, K, y_stride, valid_vocab, grid, write_logits, track_argmax, st);
    if (B == 3) return launch_lmhead_tier_multi_b<DTYPE, 3>(v, xn, inv_map, logits, scratch, part_offset, M, K, y_stride, valid_vocab, grid, write_logits, track_argmax, st);
    if (B == 4) return launch_lmhead_tier_multi_b<DTYPE, 4>(v, xn, inv_map, logits, scratch, part_offset, M, K, y_stride, valid_vocab, grid, write_logits, track_argmax, st);
    return cudaErrorInvalidValue;
}

} // anonymous namespace

// ============================================================================
// Public Launchers
// ============================================================================

cudaError_t rmsnorm_zc_f32(const float* x, const float* norm_w, float* out,
                           int H, float eps, cudaStream_t st) {
    if (H <= 0 || (H & 3) != 0) return cudaErrorInvalidValue;
    k_rmsnorm_zc_f32<<<1, V3_THREADS, 0, st>>>(x, norm_w, out, H, eps);
    return cudaGetLastError();
}

cudaError_t rmsnorm_zc_batched_f32(const float* x, const float* norm_w, float* out,
                                   int C, int H, float eps, cudaStream_t st) {
    if (C <= 0 || H <= 0 || (H & 3) != 0) return cudaErrorInvalidValue;
    k_rmsnorm_zc_f32<<<C, V3_THREADS, 0, st>>>(x, norm_w, out, H, eps);
    return cudaGetLastError();
}

cudaError_t residual_add_f32(float* y, const float* x, int n, cudaStream_t st) {
    if (n <= 0 || (n & 3) != 0) return cudaErrorInvalidValue;
    const int n4 = n >> 2;
    const int grid = (n4 + V3_THREADS - 1) / V3_THREADS;
    k_residual_add_f32<<<grid, V3_THREADS, 0, st>>>(y, x, n);
    return cudaGetLastError();
}

cudaError_t embed_lookup_v3(const V3WeightView& w, int token, float* x,
                            int V, int H, cudaStream_t st) {
    MxwTieredVocabLayout L{};
    MxwTieredVocabV4Layout L4{};
    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                    static_cast<uint64_t>(w.tier_h_rows));
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        L4 = mxw_tiered_vocab_v4_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                        static_cast<uint64_t>(w.tier_h_rows),
                                        static_cast<uint64_t>(w.tier_m_rows));
    }
    k_embed_lookup_v3<<<1, V3_THREADS, 0, st>>>(w.dtype, w.p0, w.p1, w.p2, L, L4, token, V, x, H, w.meta16_packed);
    return cudaGetLastError();
}

cudaError_t embed_lookup_batched_v3(const V3WeightView& w, const uint32_t* tokens, float* x,
                                    int C, int V, int H, cudaStream_t st) {
    if (C <= 0) return cudaSuccess;
    MxwTieredVocabLayout L{};
    MxwTieredVocabV4Layout L4{};
    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                    static_cast<uint64_t>(w.tier_h_rows));
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        L4 = mxw_tiered_vocab_v4_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                        static_cast<uint64_t>(w.tier_h_rows),
                                        static_cast<uint64_t>(w.tier_m_rows));
    }
    k_embed_lookup_batched_v3<<<C, V3_THREADS, 0, st>>>(w.dtype, w.p0, w.p1, w.p2, L, L4, tokens, V, x, H, w.meta16_packed);
    return cudaGetLastError();
}

cudaError_t embed_lookup_verify_v3(const V3WeightView& w,
                                   uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                   float* x, int B, int V, int H, cudaStream_t st) {
    if (B < 1 || B > 4) return cudaErrorInvalidValue;
    MxwTieredVocabLayout L{};
    MxwTieredVocabV4Layout L4{};
    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                    static_cast<uint64_t>(w.tier_h_rows));
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        L4 = mxw_tiered_vocab_v4_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                        static_cast<uint64_t>(w.tier_h_rows),
                                        static_cast<uint64_t>(w.tier_m_rows));
    }
    k_embed_lookup_verify_v3<<<B, V3_THREADS, 0, st>>>(w.dtype, w.p0, w.p1, w.p2, L, L4,
                                                       t0, t1, t2, t3, V, x, H, w.meta16_packed);
    return cudaGetLastError();
}

cudaError_t gemv_v3_f32(const V3WeightView& w, const float* x,
                        const float* norm_w, const float* resid, float* y,
                        int M, int K, float eps, cudaStream_t st) {
    if (M <= 0 || K <= 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    switch (w.dtype) {
        case MXW_DTYPE_FP32:       return launch_gemv_v3_typed<MXW_DTYPE_FP32>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_FP16:       return launch_gemv_v3_typed<MXW_DTYPE_FP16>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_IQ3_300:    return launch_gemv_v3_typed<MXW_DTYPE_IQ3_300>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_NF3_K32:    return launch_gemv_v3_typed<MXW_DTYPE_NF3_K32>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_Q4_K32:     return launch_gemv_v3_typed<MXW_DTYPE_Q4_K32>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_Q5_K32:     return launch_gemv_v3_typed<MXW_DTYPE_Q5_K32>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_Q5_S32_F16: return launch_gemv_v3_typed<MXW_DTYPE_Q5_S32_F16>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_CF3_300:    return launch_gemv_v3_typed<MXW_DTYPE_CF3_300>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        case MXW_DTYPE_CF3_K32:    return launch_gemv_v3_typed<MXW_DTYPE_CF3_K32>(w, x, norm_w, resid, nullptr, y, M, K, eps, st);
        default:                   return cudaErrorInvalidValue;
    }
}

cudaError_t gemv_pair_v3_f32(const V3WeightView& w0, const V3WeightView& w1,
                             const float* x, float* y0, float* y1,
                             int M0, int M1, int K, cudaStream_t st) {
    if (M0 <= 0 || M1 <= 0 || K <= 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    if (w0.dtype == w1.dtype && K <= 4096) {
        const size_t smem = static_cast<size_t>(K) * sizeof(float);
        const int t0 = (M0 + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
        const int t1 = (M1 + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
        const int total_tiles = t0 + t1;
        const int grid = (total_tiles < kPersistGrid) ? total_tiles : kPersistGrid;
        switch (w0.dtype) {
            case MXW_DTYPE_Q5_S32_F16:
                k_gemv_pair_v3_f32<MXW_DTYPE_Q5_S32_F16><<<grid, V3_THREADS, smem, st>>>(
                    w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                return cudaGetLastError();
            case MXW_DTYPE_Q4_K32:
                k_gemv_pair_v3_f32<MXW_DTYPE_Q4_K32><<<grid, V3_THREADS, smem, st>>>(
                    w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                return cudaGetLastError();
            case MXW_DTYPE_IQ3_300:
                if (w0.meta16_packed && w1.meta16_packed) {
                    k_gemv_pair_v3_f32<MXW_DTYPE_IQ3_300, true><<<grid, V3_THREADS, smem, st>>>(
                        w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                } else {
                    k_gemv_pair_v3_f32<MXW_DTYPE_IQ3_300, false><<<grid, V3_THREADS, smem, st>>>(
                        w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                }
                return cudaGetLastError();
            case MXW_DTYPE_CF3_300:
                if (w0.meta16_packed && w1.meta16_packed) {
                    k_gemv_pair_v3_f32<MXW_DTYPE_CF3_300, true><<<grid, V3_THREADS, smem, st>>>(
                        w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                } else {
                    k_gemv_pair_v3_f32<MXW_DTYPE_CF3_300, false><<<grid, V3_THREADS, smem, st>>>(
                        w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                }
                return cudaGetLastError();
            case MXW_DTYPE_CF3_K32:
                k_gemv_pair_v3_f32<MXW_DTYPE_CF3_K32><<<grid, V3_THREADS, smem, st>>>(
                    w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                return cudaGetLastError();
            case MXW_DTYPE_FP32:
                k_gemv_pair_v3_f32<MXW_DTYPE_FP32><<<grid, V3_THREADS, smem, st>>>(
                    w0.p0, w0.p1, w0.p2, w1.p0, w1.p1, w1.p2, x, y0, y1, M0, M1, K);
                return cudaGetLastError();
            default: break;
        }
    }
    cudaError_t err = gemv_v3_f32(w0, x, nullptr, nullptr, y0, M0, K, 1e-6f, st);
    if (err != cudaSuccess) return err;
    return gemv_v3_f32(w1, x, nullptr, nullptr, y1, M1, K, 1e-6f, st);
}

cudaError_t gemv_split_down_v3_f32(const V3WeightView& w_hi, const V3WeightView& w_lo,
                                   const float* x, const float* resid, float* y,
                                   int M, int K_hi, int K_lo, cudaStream_t st) {
    if (M <= 0 || K_hi <= 0 || K_lo <= 0 || (K_hi & 127) != 0 || (K_lo & 127) != 0) return cudaErrorInvalidValue;
    if (w_hi.dtype != MXW_DTYPE_Q4_K32 || w_lo.dtype != MXW_DTYPE_CF3_300) return cudaErrorInvalidValue;
    const int k_seg = 3584; // 14 KiB Smem -> 3 CTAs/SMM; divides K_lo=7168 into 2 exact segments
    const size_t smem = static_cast<size_t>(k_seg) * sizeof(float);
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
    if (w_lo.meta16_packed) {
        k_gemv_split_down_v3_f32<true><<<num_tiles, V3_THREADS, smem, st>>>(
            w_hi.p0, w_hi.p1, w_lo.p0, w_lo.p1, w_lo.p2, x, resid, y, M, K_hi, K_lo, k_seg);
    } else {
        k_gemv_split_down_v3_f32<false><<<num_tiles, V3_THREADS, smem, st>>>(
            w_hi.p0, w_hi.p1, w_lo.p0, w_lo.p1, w_lo.p2, x, resid, y, M, K_hi, K_lo, k_seg);
    }
    return cudaGetLastError();
}

cudaError_t gemv_q4_conv1d_silu_k4_v3_f32(const V3WeightView& w_qkv, const float* x,
                                          const float* conv_w, const float* conv_bias,
                                          float* conv_state, float* out_qkv,
                                          int M, int K, cudaStream_t st) {
    if (M <= 0 || K <= 0 || (K & 127) != 0 || K > 4096) return cudaErrorInvalidValue;
    if (w_qkv.dtype != MXW_DTYPE_Q4_K32) return cudaErrorInvalidValue;
    const size_t smem = static_cast<size_t>(K) * sizeof(float);
    const int num_tiles = (M + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
    const int grid = (num_tiles < kPersistGrid) ? num_tiles : kPersistGrid;
    k_gemv_q4_conv1d_silu_k4_v3_f32<><<<grid, V3_THREADS, smem, st>>>(
        w_qkv.p0, w_qkv.p1, x, conv_w, conv_bias, conv_state, out_qkv, M, K);
    return cudaGetLastError();
}

cudaError_t gateup_swiglu_v3_f32(const V3WeightView& gate_w, const V3WeightView& up_w,
                                 const float* x, const float* norm_w, float* out,
                                 int M, int K, float eps, cudaStream_t st) {
    if (M <= 0 || K <= 0 || (K & 127) != 0 || gate_w.dtype != up_w.dtype) return cudaErrorInvalidValue;
    switch (gate_w.dtype) {
        case MXW_DTYPE_IQ3_300: return launch_gateup_v3_typed<MXW_DTYPE_IQ3_300>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        case MXW_DTYPE_CF3_300: return launch_gateup_v3_typed<MXW_DTYPE_CF3_300>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        case MXW_DTYPE_CF3_K32: return launch_gateup_v3_typed<MXW_DTYPE_CF3_K32>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        case MXW_DTYPE_Q4_K32:  return launch_gateup_v3_typed<MXW_DTYPE_Q4_K32>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        case MXW_DTYPE_FP32:    return launch_gateup_v3_typed<MXW_DTYPE_FP32>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        default:                return cudaErrorInvalidValue;
    }
}

cudaError_t gemv_v3_multi_f32(const V3WeightView& w, const float* x,
                              const float* resid, float* y,
                              int M, int K, int B, cudaStream_t st,
                              int x_stride) {
    if (M <= 0 || K <= 0 || (K & 127) != 0 || B < 2 || B > 4) return cudaErrorInvalidValue;
    switch (w.dtype) {
        case MXW_DTYPE_FP32:       return launch_gemv_v3_multi_b<MXW_DTYPE_FP32>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_FP16:       return launch_gemv_v3_multi_b<MXW_DTYPE_FP16>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_IQ3_300:    return launch_gemv_v3_multi_b<MXW_DTYPE_IQ3_300>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_NF3_K32:    return launch_gemv_v3_multi_b<MXW_DTYPE_NF3_K32>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_Q4_K32:     return launch_gemv_v3_multi_b<MXW_DTYPE_Q4_K32>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_Q5_K32:     return launch_gemv_v3_multi_b<MXW_DTYPE_Q5_K32>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_Q5_S32_F16: return launch_gemv_v3_multi_b<MXW_DTYPE_Q5_S32_F16>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_CF3_300:    return launch_gemv_v3_multi_b<MXW_DTYPE_CF3_300>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        case MXW_DTYPE_CF3_K32:    return launch_gemv_v3_multi_b<MXW_DTYPE_CF3_K32>(w, x, resid, nullptr, y, M, K, B, x_stride, M, st);
        default:                   return cudaErrorInvalidValue;
    }
}

cudaError_t gateup_swiglu_v3_multi_f32(const V3WeightView& gate_w, const V3WeightView& up_w,
                                       const float* x, float* out,
                                       int M, int K, int B, cudaStream_t st) {
    if (M <= 0 || K <= 0 || (K & 127) != 0 || B < 2 || B > 4 || gate_w.dtype != up_w.dtype) {
        return cudaErrorInvalidValue;
    }
    if (gate_w.dtype == MXW_DTYPE_IQ3_300) {
        if (B == 2) return launch_gateup_v3_multi_typed<MXW_DTYPE_IQ3_300, 2>(gate_w, up_w, x, out, M, K, st);
        if (B == 3) return launch_gateup_v3_multi_typed<MXW_DTYPE_IQ3_300, 3>(gate_w, up_w, x, out, M, K, st);
        return launch_gateup_v3_multi_typed<MXW_DTYPE_IQ3_300, 4>(gate_w, up_w, x, out, M, K, st);
    }
    if (gate_w.dtype == MXW_DTYPE_CF3_300) {
        if (B == 2) return launch_gateup_v3_multi_typed<MXW_DTYPE_CF3_300, 2>(gate_w, up_w, x, out, M, K, st);
        if (B == 3) return launch_gateup_v3_multi_typed<MXW_DTYPE_CF3_300, 3>(gate_w, up_w, x, out, M, K, st);
        return launch_gateup_v3_multi_typed<MXW_DTYPE_CF3_300, 4>(gate_w, up_w, x, out, M, K, st);
    }
    if (gate_w.dtype == MXW_DTYPE_CF3_K32) {
        if (B == 2) return launch_gateup_v3_multi_typed<MXW_DTYPE_CF3_K32, 2>(gate_w, up_w, x, out, M, K, st);
        if (B == 3) return launch_gateup_v3_multi_typed<MXW_DTYPE_CF3_K32, 3>(gate_w, up_w, x, out, M, K, st);
        return launch_gateup_v3_multi_typed<MXW_DTYPE_CF3_K32, 4>(gate_w, up_w, x, out, M, K, st);
    }
    if (gate_w.dtype == MXW_DTYPE_Q4_K32) {
        if (B == 2) return launch_gateup_v3_multi_typed<MXW_DTYPE_Q4_K32, 2>(gate_w, up_w, x, out, M, K, st);
        if (B == 3) return launch_gateup_v3_multi_typed<MXW_DTYPE_Q4_K32, 3>(gate_w, up_w, x, out, M, K, st);
        return launch_gateup_v3_multi_typed<MXW_DTYPE_Q4_K32, 4>(gate_w, up_w, x, out, M, K, st);
    }
    if (gate_w.dtype == MXW_DTYPE_FP32) {
        if (B == 2) return launch_gateup_v3_multi_typed<MXW_DTYPE_FP32, 2>(gate_w, up_w, x, out, M, K, st);
        if (B == 3) return launch_gateup_v3_multi_typed<MXW_DTYPE_FP32, 3>(gate_w, up_w, x, out, M, K, st);
        return launch_gateup_v3_multi_typed<MXW_DTYPE_FP32, 4>(gate_w, up_w, x, out, M, K, st);
    }
    return cudaErrorInvalidValue;
}

cudaError_t gemm_v3_f32(const V3WeightView& w, const float* x, float* y,
                        const float* resid, int M, int N, int K, cudaStream_t st,
                        int x_stride) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    switch (w.dtype) {
        case MXW_DTYPE_FP32:       return launch_gemm_v3_typed<MXW_DTYPE_FP32>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_FP16:       return launch_gemm_v3_typed<MXW_DTYPE_FP16>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_IQ3_300:    return launch_gemm_v3_typed<MXW_DTYPE_IQ3_300>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_NF3_K32:    return launch_gemm_v3_typed<MXW_DTYPE_NF3_K32>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_Q4_K32:     return launch_gemm_v3_typed<MXW_DTYPE_Q4_K32>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_Q5_K32:     return launch_gemm_v3_typed<MXW_DTYPE_Q5_K32>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_Q5_S32_F16: return launch_gemm_v3_typed<MXW_DTYPE_Q5_S32_F16>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_CF3_300:    return launch_gemm_v3_typed<MXW_DTYPE_CF3_300>(w, x, y, resid, M, N, K, x_stride, st);
        case MXW_DTYPE_CF3_K32:    return launch_gemm_v3_typed<MXW_DTYPE_CF3_K32>(w, x, y, resid, M, N, K, x_stride, st);
        default:                   return cudaErrorInvalidValue;
    }
}

cudaError_t gemm_gateup_swiglu_v3_f32(const V3WeightView& gate_w, const V3WeightView& up_w,
                                      const float* x, float* out,
                                      int M, int N, int K, cudaStream_t st) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0 || gate_w.dtype != up_w.dtype) {
        return cudaErrorInvalidValue;
    }
    const int grid_1d = ((M + 63) >> 6) * ((N + 63) >> 6);
    const bool aligned = ((M & 63) == 0) && ((N & 63) == 0);
    if (gate_w.dtype == MXW_DTYPE_IQ3_300) {
        if (aligned) k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_IQ3_300, true><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K, gate_w.meta16_packed);
        else         k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_IQ3_300, false><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K, gate_w.meta16_packed);
        return cudaGetLastError();
    }
    if (gate_w.dtype == MXW_DTYPE_CF3_300) {
        if (aligned) k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_CF3_300, true><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K, gate_w.meta16_packed);
        else         k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_CF3_300, false><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K, gate_w.meta16_packed);
        return cudaGetLastError();
    }
    if (gate_w.dtype == MXW_DTYPE_CF3_K32) {
        if (aligned) k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_CF3_K32, true><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K);
        else         k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_CF3_K32, false><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K);
        return cudaGetLastError();
    }
    if (gate_w.dtype == MXW_DTYPE_Q4_K32) {
        if (aligned) k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_Q4_K32, true><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K);
        else         k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_Q4_K32, false><<<grid_1d, 256, 0, st>>>(gate_w.p0, gate_w.p1, gate_w.p2, up_w.p0, up_w.p1, up_w.p2, x, out, M, N, K);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

cudaError_t lmhead_tiered_v3_f32(const V3WeightView& w, const float* xn,
                                 float* logits, int V, int K, cudaStream_t st,
                                 int* out_argmax, LmHeadArgmaxScratch* argmax_scratch,
                                 bool write_logits, int valid_vocab) {
    const int eff_valid = (valid_vocab > 0 && valid_vocab <= V) ? valid_vocab : V;
    if (w.dtype != MXW_DTYPE_TIERED_VOCAB && w.dtype != MXW_DTYPE_TIERED_VOCAB_V4) {
        if (!logits) return cudaErrorInvalidValue;
        cudaError_t err = gemv_v3_f32(w, xn, nullptr, nullptr, logits, V, K, 1e-6f, st);
        if (err != cudaSuccess) return err;
        if (eff_valid < V) {
            const dim3 grid(((V - eff_valid) + 255) / 256, 1);
            k_mask_logits_tail<<<grid, 256, 0, st>>>(logits, V, eff_valid);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        if (out_argmax != nullptr) {
            return argmax_logits(logits, V, out_argmax, st);
        }
        return cudaSuccess;
    }
    const bool do_write  = write_logits && (logits != nullptr);
    const bool do_argmax = (out_argmax != nullptr && argmax_scratch != nullptr);
    if (!do_write && !do_argmax) return cudaErrorInvalidValue;

    const uint8_t* base = static_cast<const uint8_t*>(w.p0);
    int part_off = 0;

    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        const int tier_h = w.tier_h_rows;
        const int tier_l = V - tier_h;
        const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V),
                                                               static_cast<uint64_t>(K),
                                                               static_cast<uint64_t>(tier_h));
        const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
        if (tier_h > 0) {
            const int th_tiles = (tier_h + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
            const int grid_h = (th_tiles < 24) ? th_tiles : 24;
            V3WeightView vh{MXW_DTYPE_Q5_K32, base + L.tier_h_lo4_off, base + L.tier_h_kscale_off,
                            base + L.tier_h_hi1_off, 0, 0};
            cudaError_t err = launch_lmhead_tier_b1<MXW_DTYPE_Q5_K32>(
                vh, xn, inv_map, logits, argmax_scratch, part_off, tier_h, K, eff_valid, grid_h, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_h;
        }
        if (tier_l > 0) {
            const int tl_tiles = (tier_l + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
            const int grid_l = (tl_tiles < 36) ? tl_tiles : 36;
            V3WeightView vl{MXW_DTYPE_NF3_K32, base + L.tier_l_lo2_off, base + L.tier_l_kscale_off,
                            base + L.tier_l_hi1_off, 0, 0};
            cudaError_t err = launch_lmhead_tier_b1<MXW_DTYPE_NF3_K32>(
                vl, xn, inv_map + tier_h, logits, argmax_scratch, part_off, tier_l, K, eff_valid, grid_l, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_l;
        }
    } else {
        const int tier_h = w.tier_h_rows;
        const int tier_m = w.tier_m_rows;
        const int tier_l = V - tier_h - tier_m;
        const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(static_cast<uint64_t>(V),
                                                                    static_cast<uint64_t>(K),
                                                                    static_cast<uint64_t>(tier_h),
                                                                    static_cast<uint64_t>(tier_m));
        const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
        if (tier_h > 0) {
            const int th_tiles = (tier_h + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
            const int grid_h = (th_tiles < 12) ? th_tiles : 12;
            V3WeightView vh{MXW_DTYPE_Q5_K32, base + L.tier_h_lo4_off, base + L.tier_h_kscale_off,
                            base + L.tier_h_hi1_off, 0, 0};
            cudaError_t err = launch_lmhead_tier_b1<MXW_DTYPE_Q5_K32>(
                vh, xn, inv_map, logits, argmax_scratch, part_off, tier_h, K, eff_valid, grid_h, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_h;
        }
        if (tier_m > 0) {
            const int tm_tiles = (tier_m + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
            const int grid_m = (tm_tiles < 16) ? tm_tiles : 16;
            V3WeightView vm{MXW_DTYPE_Q4_K32, base + L.tier_m_qs_off, base + L.tier_m_kscale_off,
                            nullptr, 0, 0};
            cudaError_t err = launch_lmhead_tier_b1<MXW_DTYPE_Q4_K32>(
                vm, xn, inv_map + tier_h, logits, argmax_scratch, part_off, tier_m, K, eff_valid, grid_m, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_m;
        }
        if (tier_l > 0) {
            const int tl_tiles = (tier_l + V3_WARPS * 4 - 1) / (V3_WARPS * 4);
            const int grid_l = (tl_tiles < 36) ? tl_tiles : 36;
            V3WeightView vl{MXW_DTYPE_CF3_300, base + L.tier_l_lo_off, base + L.tier_l_uf_kscale_off,
                            base + L.tier_l_p2_off, 0, 0, w.meta16_packed};
            cudaError_t err = launch_lmhead_tier_b1<MXW_DTYPE_CF3_300>(
                vl, xn, inv_map + tier_h + tier_m, logits, argmax_scratch, part_off, tier_l, K, eff_valid, grid_l, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_l;
        }
    }
    if (do_argmax && part_off > 0) {
        k_lmhead_argmax_final<<<1, 64, 0, st>>>(argmax_scratch, part_off, out_argmax);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

cudaError_t lmhead_tiered_v3_multi_f32(const V3WeightView& w, const float* xn,
                                       float* logits, int V, int K, int B, cudaStream_t st,
                                       int* out_argmax, LmHeadArgmaxScratch* argmax_scratch,
                                       bool write_logits, int valid_vocab) {
    const int eff_valid = (valid_vocab > 0 && valid_vocab <= V) ? valid_vocab : V;
    if (w.dtype != MXW_DTYPE_TIERED_VOCAB && w.dtype != MXW_DTYPE_TIERED_VOCAB_V4) {
        if (!logits) return cudaErrorInvalidValue;
        cudaError_t err = gemv_v3_multi_f32(w, xn, nullptr, logits, V, K, B, st);
        if (err != cudaSuccess) return err;
        if (eff_valid < V) {
            const dim3 grid(((V - eff_valid) + 255) / 256, B);
            k_mask_logits_tail<<<grid, 256, 0, st>>>(logits, V, eff_valid);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        if (out_argmax != nullptr) {
            for (int b = 0; b < B; ++b) {
                err = argmax_logits(logits + static_cast<size_t>(b) * static_cast<size_t>(V), V, out_argmax + b, st);
                if (err != cudaSuccess) return err;
            }
        }
        return cudaSuccess;
    }
    const bool do_write  = write_logits && (logits != nullptr);
    const bool do_argmax = (out_argmax != nullptr && argmax_scratch != nullptr);
    if (!do_write && !do_argmax) return cudaErrorInvalidValue;

    const int rows_per_tile = ((B == 4) ? 32 : 16) * 4;
    const uint8_t* base = static_cast<const uint8_t*>(w.p0);
    int part_off = 0;

    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        const int tier_h = w.tier_h_rows;
        const int tier_l = V - tier_h;
        const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V),
                                                               static_cast<uint64_t>(K),
                                                               static_cast<uint64_t>(tier_h));
        const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
        if (tier_h > 0) {
            const int th_tiles = (tier_h + rows_per_tile - 1) / rows_per_tile;
            const int grid_h = (th_tiles < 24) ? th_tiles : 24;
            V3WeightView vh{MXW_DTYPE_Q5_K32, base + L.tier_h_lo4_off, base + L.tier_h_kscale_off,
                            base + L.tier_h_hi1_off, 0, 0};
            cudaError_t err = launch_lmhead_tier_multi<MXW_DTYPE_Q5_K32>(
                vh, xn, inv_map, logits, argmax_scratch, part_off, tier_h, K, B, V, eff_valid, grid_h, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_h;
        }
        if (tier_l > 0) {
            const int tl_tiles = (tier_l + rows_per_tile - 1) / rows_per_tile;
            const int grid_l = (tl_tiles < 36) ? tl_tiles : 36;
            V3WeightView vl{MXW_DTYPE_NF3_K32, base + L.tier_l_lo2_off, base + L.tier_l_kscale_off,
                            base + L.tier_l_hi1_off, 0, 0};
            cudaError_t err = launch_lmhead_tier_multi<MXW_DTYPE_NF3_K32>(
                vl, xn, inv_map + tier_h, logits, argmax_scratch, part_off, tier_l, K, B, V, eff_valid, grid_l, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_l;
        }
    } else {
        const int tier_h = w.tier_h_rows;
        const int tier_m = w.tier_m_rows;
        const int tier_l = V - tier_h - tier_m;
        const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(static_cast<uint64_t>(V),
                                                                    static_cast<uint64_t>(K),
                                                                    static_cast<uint64_t>(tier_h),
                                                                    static_cast<uint64_t>(tier_m));
        const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
        if (tier_h > 0) {
            const int th_tiles = (tier_h + rows_per_tile - 1) / rows_per_tile;
            const int grid_h = (th_tiles < 12) ? th_tiles : 12;
            V3WeightView vh{MXW_DTYPE_Q5_K32, base + L.tier_h_lo4_off, base + L.tier_h_kscale_off,
                            base + L.tier_h_hi1_off, 0, 0};
            cudaError_t err = launch_lmhead_tier_multi<MXW_DTYPE_Q5_K32>(
                vh, xn, inv_map, logits, argmax_scratch, part_off, tier_h, K, B, V, eff_valid, grid_h, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_h;
        }
        if (tier_m > 0) {
            const int tm_tiles = (tier_m + rows_per_tile - 1) / rows_per_tile;
            const int grid_m = (tm_tiles < 16) ? tm_tiles : 16;
            V3WeightView vm{MXW_DTYPE_Q4_K32, base + L.tier_m_qs_off, base + L.tier_m_kscale_off,
                            nullptr, 0, 0};
            cudaError_t err = launch_lmhead_tier_multi<MXW_DTYPE_Q4_K32>(
                vm, xn, inv_map + tier_h, logits, argmax_scratch, part_off, tier_m, K, B, V, eff_valid, grid_m, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_m;
        }
        if (tier_l > 0) {
            const int tl_tiles = (tier_l + rows_per_tile - 1) / rows_per_tile;
            const int grid_l = (tl_tiles < 36) ? tl_tiles : 36;
            V3WeightView vl{MXW_DTYPE_CF3_300, base + L.tier_l_lo_off, base + L.tier_l_uf_kscale_off,
                            base + L.tier_l_p2_off, 0, 0, w.meta16_packed};
            cudaError_t err = launch_lmhead_tier_multi<MXW_DTYPE_CF3_300>(
                vl, xn, inv_map + tier_h + tier_m, logits, argmax_scratch, part_off, tier_l, K, B, V, eff_valid, grid_l, do_write, do_argmax, st);
            if (err != cudaSuccess) return err;
            part_off += grid_l;
        }
    }
    if (do_argmax && part_off > 0) {
        k_lmhead_argmax_final<<<B, 64, 0, st>>>(argmax_scratch, part_off, out_argmax);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

// ============================================================================
// 7. Kernel Attributes, Spill & Occupancy Verification
// ============================================================================

int v3_kernels_check_attrs(bool verbose,
                           size_t* out_max_local_bytes,
                           size_t* out_max_total_smem,
                           int*    out_min_blocks_per_smm) {
    struct Entry {
        const char* name;
        const void* fn;
        int         threads;
        size_t      dyn_smem;
    };

    // Worst-case Qwen3.5-4B dynamic Smem per kernel family:
    //   B=1 GEMV: K=9216 -> K_SEG=4608 -> 18432 B
    //   B=1 GateUp: K=2560 -> 10240 B
    //   B=4 Multi-GEMV: K=9216 -> K_SEG=1536 -> 24576 B
    //   B=4 Multi-GateUp: K=2560 -> K_SEG=1280 -> 20480 B
    //   GEMM 64x32: 0 B dynamic (12288..13312 B static)
    const Entry entries[] = {
        {"rmsnorm_zc_f32",                  (const void*)k_rmsnorm_zc_f32,                                            256,     0},
        {"residual_add_f32",                (const void*)k_residual_add_f32,                                          256,     0},
        {"embed_lookup_v3",                 (const void*)k_embed_lookup_v3,                                           256,     0},
        {"embed_lookup_batched_v3",         (const void*)k_embed_lookup_batched_v3,                                   256,     0},
        {"embed_lookup_verify_v3",          (const void*)k_embed_lookup_verify_v3,                                    256,     0},
        {"gemv_v3_fp32",                    (const void*)k_gemv_v3_f32<MXW_DTYPE_FP32,       false, false, false>,    256, 18432},
        {"gemv_v3_fp16",                    (const void*)k_gemv_v3_f32<MXW_DTYPE_FP16,       false, false, false>,    256, 18432},
        {"gemv_v3_iq3_300",                 (const void*)k_gemv_v3_f32<MXW_DTYPE_IQ3_300,    false, false, false>,    256, 18432},
        {"gemv_v3_iq3_300_norm",            (const void*)k_gemv_v3_f32<MXW_DTYPE_IQ3_300,    true,  false, false>,    256, 10240},
        {"gemv_v3_iq3_300_resid",           (const void*)k_gemv_v3_f32<MXW_DTYPE_IQ3_300,    false, true,  false>,    256, 18432},
        {"gemv_v3_iq3_300_resid_mseg",      (const void*)k_gemv_v3_f32<MXW_DTYPE_IQ3_300,    false, true,  false, false>, 256, 18432},
        {"gemv_v3_cf3_300",                 (const void*)k_gemv_v3_f32<MXW_DTYPE_CF3_300,    false, false, false>,    256, 18432},
        {"gemv_v3_cf3_300_norm",            (const void*)k_gemv_v3_f32<MXW_DTYPE_CF3_300,    true,  false, false>,    256, 10240},
        {"gemv_v3_cf3_300_resid_mseg",      (const void*)k_gemv_v3_f32<MXW_DTYPE_CF3_300,    false, true,  false, false>, 256, 18432},
        {"gemv_v3_cf3_k32",                 (const void*)k_gemv_v3_f32<MXW_DTYPE_CF3_K32,    false, false, false>,    256, 18432},
        {"gemv_v3_cf3_k32_resid_mseg",      (const void*)k_gemv_v3_f32<MXW_DTYPE_CF3_K32,    false, true,  false, false>, 256, 18432},
        {"gemv_v3_q4_k32_resid_mseg",       (const void*)k_gemv_v3_f32<MXW_DTYPE_Q4_K32,     false, true,  false, false>, 256, 18432},
        {"gemv_v3_nf3_k32",                 (const void*)k_gemv_v3_f32<MXW_DTYPE_NF3_K32,    false, false, false>,    256, 18432},
        {"gemv_v3_nf3_k32_inv",             (const void*)k_gemv_v3_f32<MXW_DTYPE_NF3_K32,    false, false, true>,     256, 10240},
        {"gemv_v3_q4_k32",                  (const void*)k_gemv_v3_f32<MXW_DTYPE_Q4_K32,     false, false, false>,    256, 18432},
        {"gemv_v3_q4_k32_norm",             (const void*)k_gemv_v3_f32<MXW_DTYPE_Q4_K32,     true,  false, false>,    256, 10240},
        {"gemv_v3_q4_k32_resid",            (const void*)k_gemv_v3_f32<MXW_DTYPE_Q4_K32,     false, true,  false>,    256, 18432},
        {"gemv_v3_q5_k32",                  (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_K32,     false, false, false>,    256, 18432},
        {"gemv_v3_q5_k32_inv",              (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_K32,     false, false, true>,     256, 10240},
        {"gemv_v3_q5_s32_f16",              (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_S32_F16, false, false, false>,    256, 18432},
        {"gemv_v3_q5_s32_f16_norm",         (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_S32_F16, true,  false, false>,    256, 10240},
        {"gateup_v3_iq3_300_norm",          (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_IQ3_300, true, false>,      256, 10240},
        {"gateup_v3_iq3_300_norm_m16",      (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_IQ3_300, true, true>,       256, 10240},
        {"gateup_v3_cf3_300_norm",          (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_CF3_300, true, false>,      256, 10240},
        {"gateup_v3_cf3_300_norm_m16",      (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_CF3_300, true, true>,       256, 10240},
        {"gemv_split_down_m16",             (const void*)k_gemv_split_down_v3_f32<true>,                              256, 14336},
        {"gemv_q4_conv1d_silu_k4",          (const void*)k_gemv_q4_conv1d_silu_k4_v3_f32<>,                           256, 10240},
        {"gateup_v3_cf3_k32_norm",          (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_CF3_K32, true>,             256, 10240},
        {"gateup_v3_q4_k32_norm",           (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_Q4_K32,  true>,             256, 10240},
        {"gateup_v3_fp32_norm",             (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_FP32,    true>,             256, 10240},
        {"gemv_v3_multi_b2_iq3_300",        (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_IQ3_300,    2, 256, false, false>, 256, 20480},
        {"gemv_v3_multi_b3_iq3_300",        (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_IQ3_300,    3, 256, false, false>, 256, 30720},
        {"gemv_v3_multi_b4_iq3_300_resid",  (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_IQ3_300,    4, 512, true,  false>, 512, 40960},
        {"gemv_v3_multi_b2_cf3_300",        (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_CF3_300,    2, 256, false, false>, 256, 20480},
        {"gemv_v3_multi_b3_cf3_300",        (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_CF3_300,    3, 256, false, false>, 256, 30720},
        {"gemv_v3_multi_b4_cf3_300_resid",  (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_CF3_300,    4, 512, true,  false>, 512, 40960},
        {"gemv_v3_multi_b4_cf3_k32_resid",  (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_CF3_K32,    4, 512, true,  false>, 512, 40960},
        {"gemv_v3_multi_b4_q4_k32_resid",   (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_Q4_K32,     4, 512, true,  false>, 512, 40960},
        {"gemv_v3_multi_b4_q5_s32_f16",     (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_Q5_S32_F16, 4, 512, false, false>, 512, 40960},
        {"gemv_v3_multi_b4_q5_k32_inv",     (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_Q5_K32,     4, 512, false, true>,  512, 40960},
        {"gemv_v3_multi_b4_nf3_k32_inv",    (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_NF3_K32,    4, 512, false, true>,  512, 40960},
        {"gemv_v3_multi_b4_fp16",           (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_FP16,       4, 512, false, false>, 512, 40960},
        {"gemv_v3_multi_b4_fp32",           (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_FP32,       4, 512, false, false>, 512, 40960},
        {"gateup_v3_multi_b2_iq3_300",      (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_IQ3_300, 2, 256>,     256, 20480},
        {"gateup_v3_multi_b3_iq3_300",      (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_IQ3_300, 3, 256>,     256, 30720},
        {"gateup_v3_multi_b4_iq3_300",      (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_IQ3_300, 4, 512>,     512, 40960},
        {"gateup_v3_multi_b4_cf3_300",      (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_CF3_300, 4, 512>,     512, 40960},
        {"gateup_v3_multi_b4_cf3_k32",      (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_CF3_K32, 4, 512>,     512, 40960},
        {"gateup_v3_multi_b4_q4_k32",       (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_Q4_K32,  4, 512>,     512, 40960},
        {"gateup_v3_multi_b4_fp32",         (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_FP32,    4, 512>,     512, 40960},
        {"gemm_v3_64x32_fp32",              (const void*)k_gemm_v3_64x32<MXW_DTYPE_FP32,       false>,                128,     0},
        {"gemm_v3_64x32_fp16",              (const void*)k_gemm_v3_64x32<MXW_DTYPE_FP16,       false>,                128,     0},
        {"gemm_v3_64x32_iq3_300",           (const void*)k_gemm_v3_64x32<MXW_DTYPE_IQ3_300,    false>,                128,     0},
        {"gemm_v3_64x32_iq3_300_resid",     (const void*)k_gemm_v3_64x32<MXW_DTYPE_IQ3_300,    true>,                 128,     0},
        {"gemm_v3_64x32_cf3_300",           (const void*)k_gemm_v3_64x32<MXW_DTYPE_CF3_300,    false>,                128,     0},
        {"gemm_v3_64x32_cf3_300_resid",     (const void*)k_gemm_v3_64x32<MXW_DTYPE_CF3_300,    true>,                 128,     0},
        {"gemm_v3_64x32_cf3_k32",           (const void*)k_gemm_v3_64x32<MXW_DTYPE_CF3_K32,    false>,                128,     0},
        {"gemm_v3_64x32_nf3_k32",           (const void*)k_gemm_v3_64x32<MXW_DTYPE_NF3_K32,    false>,                128,     0},
        {"gemm_v3_64x32_q4_k32",            (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q4_K32,     false>,                128,     0},
        {"gemm_v3_64x32_q4_k32_resid",      (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q4_K32,     true>,                 128,     0},
        {"gemm_v3_64x32_q5_k32",            (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q5_K32,     false>,                128,     0},
        {"gemm_v3_64x32_q5_s32_f16",        (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q5_S32_F16, false>,                128,     0},
        {"gemm_v3_128x64_iq3_300",          (const void*)k_gemm_v3_128x64<MXW_DTYPE_IQ3_300,   false, true>,          256,     0},
        {"gemm_v3_128x64_iq3_300_unaligned",(const void*)k_gemm_v3_128x64<MXW_DTYPE_IQ3_300,   false, false>,         256,     0},
        {"gemm_v3_128x64_iq3_300_resid",    (const void*)k_gemm_v3_128x64<MXW_DTYPE_IQ3_300,   true,  true>,          256,     0},
        {"gemm_v3_128x64_iq3_resid_unal",   (const void*)k_gemm_v3_128x64<MXW_DTYPE_IQ3_300,   true,  false>,         256,     0},
        {"gemm_v3_128x64_cf3_300",          (const void*)k_gemm_v3_128x64<MXW_DTYPE_CF3_300,   false, true>,          256,     0},
        {"gemm_v3_128x64_cf3_300_resid",    (const void*)k_gemm_v3_128x64<MXW_DTYPE_CF3_300,   true,  true>,          256,     0},
        {"gemm_v3_128x64_cf3_k32",          (const void*)k_gemm_v3_128x64<MXW_DTYPE_CF3_K32,   false, true>,          256,     0},
        {"gemm_v3_128x64_q4_k32",           (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q4_K32,    false, true>,          256,     0},
        {"gemm_v3_128x64_q4_k32_unaligned", (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q4_K32,    false, false>,         256,     0},
        {"gemm_v3_128x64_q4_k32_resid",     (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q4_K32,    true,  true>,          256,     0},
        {"gemm_v3_128x64_q5_k32",           (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q5_K32,    false, true>,          256,     0},
        {"gemm_v3_128x64_q5_k32_unaligned", (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q5_K32,    false, false>,         256,     0},
        {"gemm_v3_128x64_q5_k32_resid",     (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q5_K32,    true,  true>,          256,     0},
        {"gemm_v3_128x64_q5_s32_f16",       (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q5_S32_F16,false, true>,          256,     0},
        {"gemm_v3_128x64_q5_s32_f16_unal",  (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q5_S32_F16,false, false>,         256,     0},
        {"gemm_v3_128x64_q5_s32_f16_resid", (const void*)k_gemm_v3_128x64<MXW_DTYPE_Q5_S32_F16,true,  true>,          256,     0},
        {"gemm_v3_gateup_128x64_iq3",       (const void*)k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_IQ3_300, true>,     256,     0},
        {"gemm_v3_gateup_128x64_iq3_unal",  (const void*)k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_IQ3_300, false>,    256,     0},
        {"gemm_v3_gateup_128x64_cf3_300",   (const void*)k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_CF3_300, true>,     256,     0},
        {"gemm_v3_gateup_128x64_cf3_k32",   (const void*)k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_CF3_K32, true>,     256,     0},
        {"gemm_v3_gateup_128x64_q4",        (const void*)k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_Q4_K32,  true>,     256,     0},
        {"gemm_v3_gateup_128x64_q4_unal",   (const void*)k_gemm_v3_gateup_swiglu_128x64<MXW_DTYPE_Q4_K32,  false>,    256,     0},
        {"gemv_pair_v3_q5_s32_f16",         (const void*)k_gemv_pair_v3_f32<MXW_DTYPE_Q5_S32_F16>,                    256, 10240},
        {"gemv_pair_v3_cf3_300",            (const void*)k_gemv_pair_v3_f32<MXW_DTYPE_CF3_300>,                       256, 10240},
        {"lmhead_tier_b1_q5_argmax",        (const void*)k_lmhead_tier_v3_f32<MXW_DTYPE_Q5_K32,  true,  true>,        256, 10240},
        {"lmhead_tier_b1_q4_argmax",        (const void*)k_lmhead_tier_v3_f32<MXW_DTYPE_Q4_K32,  true,  true>,        256, 10240},
        {"lmhead_tier_b1_nf3_argmax",       (const void*)k_lmhead_tier_v3_f32<MXW_DTYPE_NF3_K32, true,  true>,        256, 10240},
        {"lmhead_tier_b1_cf3_argmax",       (const void*)k_lmhead_tier_v3_f32<MXW_DTYPE_CF3_300, true,  true>,        256, 10240},
        {"lmhead_tier_b3_q5_argmax",        (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_Q5_K32,  3, 256, false, true>, 256, 30720},
        {"lmhead_tier_b3_q4_argmax",        (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_Q4_K32,  3, 256, false, true>, 256, 30720},
        {"lmhead_tier_b3_nf3_argmax",       (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_NF3_K32, 3, 256, false, true>, 256, 30720},
        {"lmhead_tier_b3_cf3_argmax",       (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_CF3_300, 3, 256, false, true>, 256, 30720},
        {"lmhead_tier_b4_q5_argmax",        (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_Q5_K32,  4, 512, false, true>, 512, 40960},
        {"lmhead_tier_b4_q4_argmax",        (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_Q4_K32,  4, 512, false, true>, 512, 40960},
        {"lmhead_tier_b4_nf3_argmax",       (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_NF3_K32, 4, 512, false, true>, 512, 40960},
        {"lmhead_tier_b4_cf3_argmax",       (const void*)k_lmhead_tier_v3_multi_f32<MXW_DTYPE_CF3_300, 4, 512, false, true>, 512, 40960},
        {"lmhead_argmax_final",             (const void*)k_lmhead_argmax_final,                                        64,     0},
        {"mask_logits_tail",                (const void*)k_mask_logits_tail,                                          256,     0},
    };

    size_t max_local = 0;
    size_t max_smem  = 0;
    int    min_occ   = 999;
    const int n = static_cast<int>(sizeof(entries) / sizeof(entries[0]));
    for (int i = 0; i < n; ++i) {
        cudaFuncAttributes attr{};
        int occ = 0;
        cudaError_t e1 = cudaFuncGetAttributes(&attr, entries[i].fn);
        cudaError_t e2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, entries[i].fn, entries[i].threads, entries[i].dyn_smem);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            if (verbose) {
                std::printf("  %-32s ERROR: attr=%s occ=%s\n",
                            entries[i].name, cudaGetErrorString(e1), cudaGetErrorString(e2));
            }
            min_occ = 0;
            continue;
        }
        const size_t tot_smem = attr.sharedSizeBytes + entries[i].dyn_smem;
        const size_t smem_lim = (entries[i].threads >= 512) ? 49152u : 32768u;
        const int min_req_occ = (entries[i].threads >= 512) ? 1 : 2;
        if (attr.localSizeBytes > max_local) max_local = attr.localSizeBytes;
        if (entries[i].threads < 512 && tot_smem > max_smem) max_smem = tot_smem;
        if (tot_smem > smem_lim) min_occ = 0;
        // Normalize 512-thread occ (1 blk/SMM = 16 warps/SMM) to 256-thread equivalent (>= 2) for legacy min_occ gate
        const int eff_occ = (entries[i].threads >= 512) ? (occ * 2) : occ;
        if (occ < min_req_occ) min_occ = 0;
        else if (eff_occ < min_occ) min_occ = eff_occ;
        if (verbose) {
            std::printf("  %-32s T=%3d regs=%3d  smem=%5zu+%5zu=%5zu B  local=%4zu B  occ=%d blk/SMM\n",
                        entries[i].name, entries[i].threads, attr.numRegs, attr.sharedSizeBytes, entries[i].dyn_smem,
                        tot_smem, attr.localSizeBytes, occ);
        }
    }
    if (out_max_local_bytes)    *out_max_local_bytes    = max_local;
    if (out_max_total_smem)     *out_max_total_smem     = max_smem;
    if (out_min_blocks_per_smm) *out_min_blocks_per_smm = min_occ;
    return n;
}

} // namespace mxw_cuda
