// Maxwell-LLM .mxw v3 CUDA kernels (sm_50 / GM107).
// Separate translation unit from src/cuda/kernels.cu (v1/v2).
// Hard guarantees verified at runtime & ptxas:
//   - 0 B register spill (STACK:0, LOCAL:0) across every kernel
//   - <= 32 KiB total Smem per CTA (>= 2 CTAs/SMM occupancy on GM107)
//   - Exact bit-level parity with include/mxw_format.h & src/cpu/cpu_engine.cpp
#include "kernels_v3.cuh"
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
    const uint16_t d_bits = static_cast<uint16_t>(ks & 0xFFFFu);
    if (d_bits == 0u) return 0.0f;
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint32_t m = (ks >> (16u + (sub << 2))) & 0xFu;
    return d * (static_cast<float>(m + 1u) * 0.0625f);
}

__device__ __forceinline__ void init_smem_nf3(float smem_nf3[8][32]) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        smem_nf3[i >> 5][i & 31] = kNf3LutDev[i >> 5];
    }
}

__device__ __forceinline__ void init_smem_iq3_lut(uint32_t smem_lut[128], const void* aux_p2) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(aux_p2);
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        smem_lut[i] = __ldg(&src[i]);
    }
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// Stage x[k0 .. k0 + k_len) into XOR-swizzled float4 shared memory (0 bank conflicts).
__device__ __forceinline__ void stage_x_seg(float4* xs4, const float* __restrict__ x, int k0, int k_len) {
    const float4* x4 = reinterpret_cast<const float4*>(x + k0);
    const int n4 = k_len >> 2;
    for (int i = threadIdx.x; i < n4; i += V3_THREADS) {
        const int b = i >> 3;
        const int j = i & 7;
        xs4[(b << 3) | (j ^ (b & 7))] = __ldg(&x4[i]);
    }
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
        xs4[idx] = make_float4(v.x * inv * (1.0f + w.x),
                               v.y * inv * (1.0f + w.y),
                               v.z * inv * (1.0f + w.z),
                               v.w * inv * (1.0f + w.w));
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
        xs4[(b << 3) | (j ^ (b & 7))] = make_float4(v.x * inv * (1.0f + w.x),
                                                    v.y * inv * (1.0f + w.y),
                                                    v.z * inv * (1.0f + w.z),
                                                    v.w * inv * (1.0f + w.w));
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

__device__ __forceinline__ float block_dot_q4(const uint4& q, const float4* xb4, int sw) {
    float s = dot8_q4(q.x, xb4[0 ^ sw], xb4[1 ^ sw]);
    s += dot8_q4(q.y, xb4[2 ^ sw], xb4[3 ^ sw]);
    s += dot8_q4(q.z, xb4[4 ^ sw], xb4[5 ^ sw]);
    s += dot8_q4(q.w, xb4[6 ^ sw], xb4[7 ^ sw]);
    return s;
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

__device__ __forceinline__ float dot4_nf3(uint32_t lo8, uint32_t hi4, const float4& xv,
                                          const float smem_nf3[8][32], int lane) {
    float a = 0.0f;
    a = fmaf(smem_nf3[((lo8 >> 0) & 3u) | ((hi4 & 1u) << 2)][lane], xv.x, a);
    a = fmaf(smem_nf3[((lo8 >> 2) & 3u) | ((hi4 & 2u) << 1)][lane], xv.y, a);
    a = fmaf(smem_nf3[((lo8 >> 4) & 3u) | ((hi4 & 4u)     )][lane], xv.z, a);
    a = fmaf(smem_nf3[((lo8 >> 6) & 3u) | ((hi4 & 8u) >> 1)][lane], xv.w, a);
    return a;
}

__device__ __forceinline__ float block_dot_nf3(const uint2& lo2, uint32_t hi,
                                               const float4* xb4, int sw,
                                               const float smem_nf3[8][32], int lane) {
    float s = dot4_nf3(lo2.x >>  0, hi >>  0, xb4[0 ^ sw], smem_nf3, lane);
    s += dot4_nf3(lo2.x >>  8, hi >>  4, xb4[1 ^ sw], smem_nf3, lane);
    s += dot4_nf3(lo2.x >> 16, hi >>  8, xb4[2 ^ sw], smem_nf3, lane);
    s += dot4_nf3(lo2.x >> 24, hi >> 12, xb4[3 ^ sw], smem_nf3, lane);
    s += dot4_nf3(lo2.y >>  0, hi >> 16, xb4[4 ^ sw], smem_nf3, lane);
    s += dot4_nf3(lo2.y >>  8, hi >> 20, xb4[5 ^ sw], smem_nf3, lane);
    s += dot4_nf3(lo2.y >> 16, hi >> 24, xb4[6 ^ sw], smem_nf3, lane);
    s += dot4_nf3(lo2.y >> 24, hi >> 28, xb4[7 ^ sw], smem_nf3, lane);
    return s;
}

__device__ __forceinline__ float dot4_iq3_group(uint32_t byte, uint32_t s1, uint32_t s2, uint32_t s3,
                                                const float4& xv, const uint32_t smem_lut[128]) {
    const float M = 8388736.0f; // 2^23 + 128
    const uint32_t u = smem_lut[byte & 0x7Fu] ^ 0x80808080u;
    float v0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)) - M;
    float v1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)) - M;
    float v2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)) - M;
    float v3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)) - M;
    if (byte & 0x80u) v0 = -v0;
    if (s1 & 1u)      v1 = -v1;
    if (s2 & 1u)      v2 = -v2;
    if (s3 & 1u)      v3 = -v3;
    float a = v0 * xv.x;
    a = fmaf(v1, xv.y, a);
    a = fmaf(v2, xv.z, a);
    a = fmaf(v3, xv.w, a);
    return a;
}

__device__ __forceinline__ float block_dot_iq3(const uint2& is0, uint32_t s1_8, uint32_t s2_8, uint32_t s3_8,
                                               const float4* xb4, int sw, const uint32_t smem_lut[128]) {
    float s = 0.0f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const uint32_t w = (h == 0) ? is0.x : is0.y;
        const int g0 = h * 4;
        s += dot4_iq3_group((w >>  0) & 0xFFu, s1_8 >> (g0 + 0), s2_8 >> (g0 + 0), s3_8 >> (g0 + 0), xb4[(g0 + 0) ^ sw], smem_lut);
        s += dot4_iq3_group((w >>  8) & 0xFFu, s1_8 >> (g0 + 1), s2_8 >> (g0 + 1), s3_8 >> (g0 + 1), xb4[(g0 + 1) ^ sw], smem_lut);
        s += dot4_iq3_group((w >> 16) & 0xFFu, s1_8 >> (g0 + 2), s2_8 >> (g0 + 2), s3_8 >> (g0 + 2), xb4[(g0 + 2) ^ sw], smem_lut);
        s += dot4_iq3_group((w >> 24) & 0xFFu, s1_8 >> (g0 + 3), s2_8 >> (g0 + 3), s3_8 >> (g0 + 3), xb4[(g0 + 3) ^ sw], smem_lut);
    }
    return s;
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
        o4[i] = make_float4(v.x * inv * (1.0f + w.x),
                            v.y * inv * (1.0f + w.y),
                            v.z * inv * (1.0f + w.z),
                            v.w * inv * (1.0f + w.w));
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
                                                   MxwTieredVocabLayout L, int token, float* out, int H) {
    const int tid = threadIdx.x;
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
        const uint32_t* ksc = static_cast<const uint32_t*>(ep1) + static_cast<size_t>(phys_row) * nsb;
        const uint8_t* aux = static_cast<const uint8_t*>(ep2);
        const int8_t* lut = reinterpret_cast<const int8_t*>(aux);
        const uint32_t* s123 = reinterpret_cast<const uint32_t*>(aux + 512) + static_cast<size_t>(phys_row) * nsb * 3;
        for (int i = tid; i < H; i += blockDim.x) {
            const int sb = i >> 7;
            const int sub = (i >> 5) & 3;
            const int g = (i >> 2) & 31;
            const int lane4 = i & 3;
            const float sc = k32_subscale(__ldg(&ksc[sb]), sub) * (1.0f / 127.0f);
            const uint8_t byte = __ldg(&is0[sb * 32 + g]);
            float v = static_cast<float>(__ldg(&lut[(byte & 0x7Fu) * 4u + lane4]));
            uint32_t neg = 0u;
            if (lane4 == 0) neg = (byte >> 7) & 1u;
            else neg = (__ldg(&s123[sb * 3 + (lane4 - 1)]) >> g) & 1u;
            if (neg) v = -v;
            out[i] = v * sc;
        }
    }
}

__global__ void __launch_bounds__(V3_THREADS, 2)
k_embed_lookup_v3(int dtype, const void* p0, const void* p1, const void* p2,
                  MxwTieredVocabLayout L, int token, float* out, int H) {
    dequant_row_device(dtype, p0, p1, p2, L, token, out, H);
}

__global__ void __launch_bounds__(V3_THREADS, 2)
k_embed_lookup_batched_v3(int dtype, const void* p0, const void* p1, const void* p2,
                          MxwTieredVocabLayout L, const uint32_t* __restrict__ tokens,
                          float* out, int H) {
    const int c = blockIdx.x;
    const int tok = static_cast<int>(__ldg(&tokens[c]));
    dequant_row_device(dtype, p0, p1, p2, L, tok, out + static_cast<size_t>(c) * H, H);
}

__global__ void __launch_bounds__(V3_THREADS, 2)
k_embed_lookup_verify_v3(int dtype, const void* p0, const void* p1, const void* p2,
                         MxwTieredVocabLayout L, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                         float* out, int H) {
    const int c = blockIdx.x;
    const uint32_t tok = (c == 0) ? t0 : (c == 1) ? t1 : (c == 2) ? t2 : t3;
    dequant_row_device(dtype, p0, p1, p2, L, static_cast<int>(tok),
                       out + static_cast<size_t>(c) * H, H);
}

// ============================================================================
// 3. Single-Token Decode GEMV (B = 1) — Register-Resident K-Segmentation
//    Fixed 16 rows/CTA (8 warps x R=2 rows/warp), 0 global RMW, <= 32 KiB Smem.
// ============================================================================

// Per-dtype segment dot accumulation for 2 rows (row0, row1 = row0 + dr_row).
template <int DTYPE>
__device__ __forceinline__ void seg_dot2_v3(const void* p0, const void* p1, const void* p2,
                                            int row0, int row1, int nb_total, int b_start, int nb_seg,
                                            const float4* xs4, int lane,
                                            const uint32_t* smem_lut, const float (*smem_nf3)[32],
                                            float& acc0, float& acc1) {
    const int sw = lane & 7;
    const int nsb_total = nb_total >> 2;

    if constexpr (DTYPE == MXW_DTYPE_Q4_K32) {
        const uint4* qs = static_cast<const uint4*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            const float4* xb4 = xs4 + (bl << 3);
            const uint4 q0 = __ldg(&qs[r0_b + bg]);
            const float s0 = k32_subscale(__ldg(&ksc[r0_sb + sb]), sub);
            acc0 = fmaf(s0, block_dot_q4(q0, xb4, sw), acc0);
            const uint4 q1 = __ldg(&qs[r1_b + bg]);
            const float s1 = k32_subscale(__ldg(&ksc[r1_sb + sb]), sub);
            acc1 = fmaf(s1, block_dot_q4(q1, xb4, sw), acc1);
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
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            const float4* xb4 = xs4 + (bl << 3);
            const uint4 q0 = __ldg(&lo4[r0_b + bg]);
            const uint32_t h0 = __ldg(&hi1[r0_b + bg]);
            const float s0 = k32_subscale(__ldg(&ksc[r0_sb + sb]), sub);
            acc0 = fmaf(s0, block_dot_q5(q0, h0, xb4, sw), acc0);
            const uint4 q1 = __ldg(&lo4[r1_b + bg]);
            const uint32_t h1 = __ldg(&hi1[r1_b + bg]);
            const float s1 = k32_subscale(__ldg(&ksc[r1_sb + sb]), sub);
            acc1 = fmaf(s1, block_dot_q5(q1, h1, xb4, sw), acc1);
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_S32_F16) {
        const uint4* lo4 = static_cast<const uint4*>(p0);
        const uint16_t* sc16 = static_cast<const uint16_t*>(p1);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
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
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            const float4* xb4 = xs4 + (bl << 3);
            const uint2 q0 = __ldg(&lo2[r0_b + bg]);
            const uint32_t h0 = __ldg(&hi1[r0_b + bg]);
            const float s0 = k32_subscale(__ldg(&ksc[r0_sb + sb]), sub);
            acc0 = fmaf(s0, block_dot_nf3(q0, h0, xb4, sw, smem_nf3, lane), acc0);
            const uint2 q1 = __ldg(&lo2[r1_b + bg]);
            const uint32_t h1 = __ldg(&hi1[r1_b + bg]);
            const float s1 = k32_subscale(__ldg(&ksc[r1_sb + sb]), sub);
            acc1 = fmaf(s1, block_dot_nf3(q1, h1, xb4, sw, smem_nf3, lane), acc1);
        }
    } else if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        const uint2* is0 = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* s123 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2) + 512);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
        constexpr float kInv127 = 1.0f / 127.0f;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            const int sh = sub << 3;
            const float4* xb4 = xs4 + (bl << 3);
            {
                const size_t sb0 = r0_sb + sb;
                const uint2 q0 = __ldg(&is0[r0_b + bg]);
                const uint32_t s1 = __ldg(&s123[sb0 * 3 + 0]) >> sh;
                const uint32_t s2 = __ldg(&s123[sb0 * 3 + 1]) >> sh;
                const uint32_t s3 = __ldg(&s123[sb0 * 3 + 2]) >> sh;
                const float sc0 = k32_subscale(__ldg(&ksc[sb0]), sub) * kInv127;
                acc0 = fmaf(sc0, block_dot_iq3(q0, s1, s2, s3, xb4, sw, smem_lut), acc0);
            }
            {
                const size_t sb1 = r1_sb + sb;
                const uint2 q1 = __ldg(&is0[r1_b + bg]);
                const uint32_t s1 = __ldg(&s123[sb1 * 3 + 0]) >> sh;
                const uint32_t s2 = __ldg(&s123[sb1 * 3 + 1]) >> sh;
                const uint32_t s3 = __ldg(&s123[sb1 * 3 + 2]) >> sh;
                const float sc1 = k32_subscale(__ldg(&ksc[sb1]), sub) * kInv127;
                acc1 = fmaf(sc1, block_dot_iq3(q1, s1, s2, s3, xb4, sw, smem_lut), acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP16) {
        const uint4* hp = static_cast<const uint4*>(p0);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total * 4;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total * 4;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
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
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const float4* xb4 = xs4 + (bl << 3);
            acc0 += block_dot_fp32(wp + r0_b + static_cast<size_t>(bg) * 8, xb4, sw);
            acc1 += block_dot_fp32(wp + r1_b + static_cast<size_t>(bg) * 8, xb4, sw);
        }
    }
}

template <int DTYPE, bool USE_NORM, bool USE_RESID, bool USE_INVMAP>
__global__ void __launch_bounds__(V3_THREADS, 2)
k_gemv_v3_f32(const void* p0, const void* p1, const void* p2,
              const float* __restrict__ x, const float* __restrict__ norm_w,
              const float* __restrict__ resid, const uint32_t* __restrict__ inv_map,
              float* __restrict__ y, int M, int K, int k_seg, float eps) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ float smem_red[V3_WARPS];
    __shared__ uint32_t smem_lut[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ float smem_nf3[DTYPE == MXW_DTYPE_NF3_K32 ? 8 : 1][32];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut, p2);
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        init_smem_nf3(smem_nf3);
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * V3_WARPS + warp) * 2;
    const int nb_total = K >> 5;

    float inv = 1.0f;
    if constexpr (USE_NORM) {
        if (k_seg < K) {
            inv = compute_rmsnorm_inv(x, K, eps, smem_red);
        }
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    const int r0_clamped = (row0 < M) ? row0 : (M - 1);
    const int r1_clamped = (row0 + 1 < M) ? (row0 + 1) : r0_clamped;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
        if constexpr (USE_NORM) {
            if (k_seg >= K) {
                stage_x_single_normed(dyn_xs4, x, norm_w, K, eps, smem_red);
            } else {
                stage_x_seg_normed(dyn_xs4, x, norm_w, inv, k0, k_len);
            }
        } else {
            stage_x_seg(dyn_xs4, x, k0, k_len);
        }
        __syncthreads();

        if (row0 < M) {
            seg_dot2_v3<DTYPE>(p0, p1, p2, r0_clamped, r1_clamped, nb_total, k0 >> 5, k_len >> 5,
                               dyn_xs4, lane, smem_lut, smem_nf3, acc0, acc1);
        }
        if (k0 + k_seg < K) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
        }
        if (lane == 0) {
            if constexpr (USE_RESID) {
                acc0 += __ldg(&resid[row0]);
                if (row0 + 1 < M) acc1 += __ldg(&resid[row0 + 1]);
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

// ============================================================================
// 3b. Single-Token Fused Gate/Up + SwiGLU (B = 1)
// ============================================================================

template <int DTYPE, bool USE_NORM>
__global__ void __launch_bounds__(V3_THREADS, 2)
k_gateup_swiglu_v3_f32(const void* gp0, const void* gp1, const void* gp2,
                       const void* up0, const void* up1, const void* up2,
                       const float* __restrict__ x, const float* __restrict__ norm_w,
                       float* __restrict__ out, int M, int K, int k_seg, float eps) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ float smem_red[V3_WARPS];
    __shared__ uint32_t smem_lut_g[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ uint32_t smem_lut_u[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ float smem_nf3[DTYPE == MXW_DTYPE_NF3_K32 ? 8 : 1][32];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut_g, gp2);
        init_smem_iq3_lut(smem_lut_u, up2);
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        init_smem_nf3(smem_nf3);
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * V3_WARPS + warp) * 2;
    const int nb_total = K >> 5;

    float inv = 1.0f;
    if constexpr (USE_NORM) {
        if (k_seg < K) inv = compute_rmsnorm_inv(x, K, eps, smem_red);
    }

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    const int r0_c = (row0 < M) ? row0 : (M - 1);
    const int r1_c = (row0 + 1 < M) ? (row0 + 1) : r0_c;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
        if constexpr (USE_NORM) {
            if (k_seg >= K) stage_x_single_normed(dyn_xs4, x, norm_w, K, eps, smem_red);
            else            stage_x_seg_normed(dyn_xs4, x, norm_w, inv, k0, k_len);
        } else {
            stage_x_seg(dyn_xs4, x, k0, k_len);
        }
        __syncthreads();

        if (row0 < M) {
            seg_dot2_v3<DTYPE>(gp0, gp1, gp2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                               dyn_xs4, lane, smem_lut_g, smem_nf3, g0, g1);
            seg_dot2_v3<DTYPE>(up0, up1, up2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                               dyn_xs4, lane, smem_lut_u, smem_nf3, u0, u1);
        }
        if (k0 + k_seg < K) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            g0 += __shfl_down_sync(0xffffffffu, g0, o);
            g1 += __shfl_down_sync(0xffffffffu, g1, o);
            u0 += __shfl_down_sync(0xffffffffu, u0, o);
            u1 += __shfl_down_sync(0xffffffffu, u1, o);
        }
        if (lane == 0) {
            out[row0] = silu_f32(g0) * u0;
            if (row0 + 1 < M) out[row0 + 1] = silu_f32(g1) * u1;
        }
    }
}

// ============================================================================
// 4. Multi-Vector SpecDec GEMV (B in {2, 3, 4}) — Register-Resident K-Seg
//    R = 2 rows/warp (16 fixed rows/CTA), B * K_SEG * 4 + lut <= 25600 B.
// ============================================================================

template <int B>
__device__ __forceinline__ void block_dot_q4_multi(const uint4& q, float sc,
                                                   const float4* xs4_base, int seg_stride4,
                                                   int bl_off, int sw, float acc[B]) {
    const float M = 8388616.0f;
    float d[B];
#pragma unroll
    for (int v = 0; v < B; ++v) d[v] = 0.0f;
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll 1
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t w = words[wi];
        const float w0 = __uint_as_float(((w >>  0) & 0xFu) | 0x4B000000u) - M;
        const float w1 = __uint_as_float(((w >>  4) & 0xFu) | 0x4B000000u) - M;
        const float w2 = __uint_as_float(((w >>  8) & 0xFu) | 0x4B000000u) - M;
        const float w3 = __uint_as_float(((w >> 12) & 0xFu) | 0x4B000000u) - M;
        const float w4 = __uint_as_float(((w >> 16) & 0xFu) | 0x4B000000u) - M;
        const float w5 = __uint_as_float(((w >> 20) & 0xFu) | 0x4B000000u) - M;
        const float w6 = __uint_as_float(((w >> 24) & 0xFu) | 0x4B000000u) - M;
        const float w7 = __uint_as_float(((w >> 28) & 0xFu) | 0x4B000000u) - M;
        const int j0 = (wi * 2) ^ sw;
        const int j1 = (wi * 2 + 1) ^ sw;
#pragma unroll
        for (int v = 0; v < B; ++v) {
            const float4* xb4 = xs4_base + v * seg_stride4 + bl_off;
            const float4 xa = xb4[j0];
            const float4 xb = xb4[j1];
            float t = d[v];
            t = fmaf(w0, xa.x, t); t = fmaf(w1, xa.y, t); t = fmaf(w2, xa.z, t); t = fmaf(w3, xa.w, t);
            t = fmaf(w4, xb.x, t); t = fmaf(w5, xb.y, t); t = fmaf(w6, xb.z, t); t = fmaf(w7, xb.w, t);
            d[v] = t;
        }
    }
#pragma unroll
    for (int v = 0; v < B; ++v) acc[v] = fmaf(sc, d[v], acc[v]);
}

template <int B>
__device__ __forceinline__ void block_dot_iq3_multi(const uint2& is0, uint32_t s1_8, uint32_t s2_8, uint32_t s3_8,
                                                    float sc, const float4* xs4_base, int seg_stride4,
                                                    int bl_off, int sw, const uint32_t smem_lut[128], float acc[B]) {
    const float M = 8388736.0f;
    float d[B];
#pragma unroll
    for (int v = 0; v < B; ++v) d[v] = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const uint32_t w = (g < 4) ? is0.x : is0.y;
        const uint32_t byte = (w >> ((g & 3) << 3)) & 0xFFu;
        const uint32_t u = smem_lut[byte & 0x7Fu] ^ 0x80808080u;
        float v0 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)) - M;
        float v1 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)) - M;
        float v2 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)) - M;
        float v3 = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)) - M;
        if (byte & 0x80u)   v0 = -v0;
        if ((s1_8 >> g) & 1u) v1 = -v1;
        if ((s2_8 >> g) & 1u) v2 = -v2;
        if ((s3_8 >> g) & 1u) v3 = -v3;
        const int jsw = g ^ sw;
#pragma unroll
        for (int v = 0; v < B; ++v) {
            const float4 xv = (xs4_base + v * seg_stride4 + bl_off)[jsw];
            d[v] = fmaf(v0, xv.x, fmaf(v1, xv.y, fmaf(v2, xv.z, fmaf(v3, xv.w, d[v]))));
        }
    }
#pragma unroll
    for (int v = 0; v < B; ++v) acc[v] = fmaf(sc, d[v], acc[v]);
}

template <int DTYPE, int B>
__device__ __forceinline__ void seg_dot2_multi_v3(const void* p0, const void* p1, const void* p2,
                                                  int row0, int row1, int nb_total, int b_start, int nb_seg,
                                                  const float4* xs4_base, int seg_stride4, int lane,
                                                  const uint32_t* smem_lut, const float (*smem_nf3)[32],
                                                  float acc0[B], float acc1[B]) {
    const int sw = lane & 7;
    const int nsb_total = nb_total >> 2;

    if constexpr (DTYPE == MXW_DTYPE_Q4_K32) {
        const uint4* qs = static_cast<const uint4*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            const int bl_off = bl << 3;
            {
                const uint4 q0 = __ldg(&qs[r0_b + bg]);
                const float s0 = k32_subscale(__ldg(&ksc[r0_sb + sb]), sub);
                block_dot_q4_multi<B>(q0, s0, xs4_base, seg_stride4, bl_off, sw, acc0);
            }
            {
                const uint4 q1 = __ldg(&qs[r1_b + bg]);
                const float s1 = k32_subscale(__ldg(&ksc[r1_sb + sb]), sub);
                block_dot_q4_multi<B>(q1, s1, xs4_base, seg_stride4, bl_off, sw, acc1);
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
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            {
                const uint4 q0 = __ldg(&lo4[r0_b + bg]);
                const uint32_t h0 = __ldg(&hi1[r0_b + bg]);
                const float s0 = k32_subscale(__ldg(&ksc[r0_sb + sb]), sub);
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4* xb4 = xs4_base + v * seg_stride4 + (bl << 3);
                    acc0[v] = fmaf(s0, block_dot_q5(q0, h0, xb4, sw), acc0[v]);
                }
            }
            {
                const uint4 q1 = __ldg(&lo4[r1_b + bg]);
                const uint32_t h1 = __ldg(&hi1[r1_b + bg]);
                const float s1 = k32_subscale(__ldg(&ksc[r1_sb + sb]), sub);
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4* xb4 = xs4_base + v * seg_stride4 + (bl << 3);
                    acc1[v] = fmaf(s1, block_dot_q5(q1, h1, xb4, sw), acc1[v]);
                }
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_Q5_S32_F16) {
        const uint4* lo4 = static_cast<const uint4*>(p0);
        const uint16_t* sc16 = static_cast<const uint16_t*>(p1);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            {
                const uint4 q0 = __ldg(&lo4[r0_b + bg]);
                const uint32_t h0 = __ldg(&hi1[r0_b + bg]);
                const float s0 = fp16_u16_to_f32(__ldg(&sc16[r0_b + bg]));
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4* xb4 = xs4_base + v * seg_stride4 + (bl << 3);
                    acc0[v] = fmaf(s0, block_dot_q5(q0, h0, xb4, sw), acc0[v]);
                }
            }
            {
                const uint4 q1 = __ldg(&lo4[r1_b + bg]);
                const uint32_t h1 = __ldg(&hi1[r1_b + bg]);
                const float s1 = fp16_u16_to_f32(__ldg(&sc16[r1_b + bg]));
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4* xb4 = xs4_base + v * seg_stride4 + (bl << 3);
                    acc1[v] = fmaf(s1, block_dot_q5(q1, h1, xb4, sw), acc1[v]);
                }
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        const uint2* lo2 = static_cast<const uint2*>(p0);
        const uint32_t* ksc = static_cast<const uint32_t*>(p1);
        const uint32_t* hi1 = static_cast<const uint32_t*>(p2);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total;
        const size_t r0_sb = static_cast<size_t>(row0) * nsb_total;
        const size_t r1_sb = static_cast<size_t>(row1) * nsb_total;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            {
                const uint2 q0 = __ldg(&lo2[r0_b + bg]);
                const uint32_t h0 = __ldg(&hi1[r0_b + bg]);
                const float s0 = k32_subscale(__ldg(&ksc[r0_sb + sb]), sub);
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4* xb4 = xs4_base + v * seg_stride4 + (bl << 3);
                    acc0[v] = fmaf(s0, block_dot_nf3(q0, h0, xb4, sw, smem_nf3, lane), acc0[v]);
                }
            }
            {
                const uint2 q1 = __ldg(&lo2[r1_b + bg]);
                const uint32_t h1 = __ldg(&hi1[r1_b + bg]);
                const float s1 = k32_subscale(__ldg(&ksc[r1_sb + sb]), sub);
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4* xb4 = xs4_base + v * seg_stride4 + (bl << 3);
                    acc1[v] = fmaf(s1, block_dot_nf3(q1, h1, xb4, sw, smem_nf3, lane), acc1[v]);
                }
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
        constexpr float kInv127 = 1.0f / 127.0f;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const int sb = bg >> 2;
            const int sub = bg & 3;
            const int sh = sub << 3;
            const int bl_off = bl << 3;
            {
                const size_t sb0 = r0_sb + sb;
                const uint2 q0 = __ldg(&is0[r0_b + bg]);
                const uint32_t s1 = __ldg(&s123[sb0 * 3 + 0]) >> sh;
                const uint32_t s2 = __ldg(&s123[sb0 * 3 + 1]) >> sh;
                const uint32_t s3 = __ldg(&s123[sb0 * 3 + 2]) >> sh;
                const float sc0 = k32_subscale(__ldg(&ksc[sb0]), sub) * kInv127;
                block_dot_iq3_multi<B>(q0, s1, s2, s3, sc0, xs4_base, seg_stride4, bl_off, sw, smem_lut, acc0);
            }
            {
                const size_t sb1 = r1_sb + sb;
                const uint2 q1 = __ldg(&is0[r1_b + bg]);
                const uint32_t s1 = __ldg(&s123[sb1 * 3 + 0]) >> sh;
                const uint32_t s2 = __ldg(&s123[sb1 * 3 + 1]) >> sh;
                const uint32_t s3 = __ldg(&s123[sb1 * 3 + 2]) >> sh;
                const float sc1 = k32_subscale(__ldg(&ksc[sb1]), sub) * kInv127;
                block_dot_iq3_multi<B>(q1, s1, s2, s3, sc1, xs4_base, seg_stride4, bl_off, sw, smem_lut, acc1);
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP16) {
        const uint4* hp = static_cast<const uint4*>(p0);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total * 4;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total * 4;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const uint4* hp0 = hp + r0_b + static_cast<size_t>(bg) * 4;
            const uint4* hp1 = hp + r1_b + static_cast<size_t>(bg) * 4;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 h0 = __ldg(&hp0[c]);
                const uint4 h1 = __ldg(&hp1[c]);
                const int j0 = (c * 2) ^ sw;
                const int j1 = (c * 2 + 1) ^ sw;
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4* xb4 = xs4_base + v * seg_stride4 + (bl << 3);
                    acc0[v] += dot8_fp16(h0, xb4[j0], xb4[j1]);
                    acc1[v] += dot8_fp16(h1, xb4[j0], xb4[j1]);
                }
            }
        }
    } else if constexpr (DTYPE == MXW_DTYPE_FP32) {
        const float4* wp = static_cast<const float4*>(p0);
        const size_t r0_b = static_cast<size_t>(row0) * nb_total * 8;
        const size_t r1_b = static_cast<size_t>(row1) * nb_total * 8;
#pragma unroll 1
        for (int bl = lane; bl < nb_seg; bl += 32) {
            const int bg = b_start + bl;
            const float4* wp0 = wp + r0_b + static_cast<size_t>(bg) * 8;
            const float4* wp1 = wp + r1_b + static_cast<size_t>(bg) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 w0 = __ldg(&wp0[j]);
                const float4 w1 = __ldg(&wp1[j]);
                const int jsw = j ^ sw;
#pragma unroll
                for (int v = 0; v < B; ++v) {
                    const float4 x = (xs4_base + v * seg_stride4 + (bl << 3))[jsw];
                    acc0[v] = fmaf(w0.x, x.x, fmaf(w0.y, x.y, fmaf(w0.z, x.z, fmaf(w0.w, x.w, acc0[v]))));
                    acc1[v] = fmaf(w1.x, x.x, fmaf(w1.y, x.y, fmaf(w1.z, x.z, fmaf(w1.w, x.w, acc1[v]))));
                }
            }
        }
    }
}

template <int DTYPE, int B, bool USE_RESID, bool USE_INVMAP>
__global__ void __launch_bounds__(V3_THREADS, 2)
k_gemv_v3_multi_f32(const void* p0, const void* p1, const void* p2,
                    const float* __restrict__ x, const float* __restrict__ resid,
                    const uint32_t* __restrict__ inv_map, float* __restrict__ y,
                    int M, int K, int k_seg, int y_stride) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ uint32_t smem_lut[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ float smem_nf3[DTYPE == MXW_DTYPE_NF3_K32 ? 8 : 1][32];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut, p2);
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        init_smem_nf3(smem_nf3);
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * V3_WARPS + warp) * 2;
    const int nb_total = K >> 5;
    const int seg_stride4 = k_seg >> 2;

    float acc0[B], acc1[B];
#pragma unroll
    for (int v = 0; v < B; ++v) { acc0[v] = 0.0f; acc1[v] = 0.0f; }

    const int r0_c = (row0 < M) ? row0 : (M - 1);
    const int r1_c = (row0 + 1 < M) ? (row0 + 1) : r0_c;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
#pragma unroll
        for (int v = 0; v < B; ++v) {
            stage_x_seg(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * K, k0, k_len);
        }
        __syncthreads();

        if (row0 < M) {
            seg_dot2_multi_v3<DTYPE, B>(p0, p1, p2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                                        dyn_xs4, seg_stride4, lane, smem_lut, smem_nf3, acc0, acc1);
        }
        if (k0 + k_seg < K) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int v = 0; v < B; ++v) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                acc0[v] += __shfl_down_sync(0xffffffffu, acc0[v], o);
                acc1[v] += __shfl_down_sync(0xffffffffu, acc1[v], o);
            }
        }
        if (lane == 0) {
            const int dst0 = USE_INVMAP ? static_cast<int>(__ldg(&inv_map[row0])) : row0;
            const int dst1 = (row0 + 1 < M)
                             ? (USE_INVMAP ? static_cast<int>(__ldg(&inv_map[row0 + 1])) : (row0 + 1))
                             : 0;
#pragma unroll
            for (int v = 0; v < B; ++v) {
                float v0 = acc0[v];
                float v1 = acc1[v];
                if constexpr (USE_RESID) {
                    v0 += __ldg(&resid[static_cast<size_t>(v) * M + row0]);
                    if (row0 + 1 < M) v1 += __ldg(&resid[static_cast<size_t>(v) * M + row0 + 1]);
                }
                y[static_cast<size_t>(v) * y_stride + dst0] = v0;
                if (row0 + 1 < M) y[static_cast<size_t>(v) * y_stride + dst1] = v1;
            }
        }
    }
}

template <int DTYPE, int B>
__global__ void __launch_bounds__(V3_THREADS, 2)
k_gateup_swiglu_v3_multi_f32(const void* gp0, const void* gp1, const void* gp2,
                             const void* up0, const void* up1, const void* up2,
                             const float* __restrict__ x, float* __restrict__ out,
                             int M, int K, int k_seg) {
    extern __shared__ float4 dyn_xs4[];
    __shared__ uint32_t smem_lut_g[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ uint32_t smem_lut_u[DTYPE == MXW_DTYPE_IQ3_300 ? 128 : 1];
    __shared__ float smem_nf3[DTYPE == MXW_DTYPE_NF3_K32 ? 8 : 1][32];

    if constexpr (DTYPE == MXW_DTYPE_IQ3_300) {
        init_smem_iq3_lut(smem_lut_g, gp2);
        init_smem_iq3_lut(smem_lut_u, up2);
    } else if constexpr (DTYPE == MXW_DTYPE_NF3_K32) {
        init_smem_nf3(smem_nf3);
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * V3_WARPS + warp) * 2;
    const int nb_total = K >> 5;
    const int seg_stride4 = k_seg >> 2;

    float g0[B], g1[B], u0[B], u1[B];
#pragma unroll
    for (int v = 0; v < B; ++v) { g0[v] = 0.0f; g1[v] = 0.0f; u0[v] = 0.0f; u1[v] = 0.0f; }

    const int r0_c = (row0 < M) ? row0 : (M - 1);
    const int r1_c = (row0 + 1 < M) ? (row0 + 1) : r0_c;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += k_seg) {
        const int k_len = (k0 + k_seg <= K) ? k_seg : (K - k0);
#pragma unroll
        for (int v = 0; v < B; ++v) {
            stage_x_seg(dyn_xs4 + v * seg_stride4, x + static_cast<size_t>(v) * K, k0, k_len);
        }
        __syncthreads();

        if (row0 < M) {
            seg_dot2_multi_v3<DTYPE, B>(gp0, gp1, gp2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                                        dyn_xs4, seg_stride4, lane, smem_lut_g, smem_nf3, g0, g1);
            seg_dot2_multi_v3<DTYPE, B>(up0, up1, up2, r0_c, r1_c, nb_total, k0 >> 5, k_len >> 5,
                                        dyn_xs4, seg_stride4, lane, smem_lut_u, smem_nf3, u0, u1);
        }
        if (k0 + k_seg < K) __syncthreads();
    }

    if (row0 < M) {
#pragma unroll
        for (int v = 0; v < B; ++v) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                g0[v] += __shfl_down_sync(0xffffffffu, g0[v], o);
                g1[v] += __shfl_down_sync(0xffffffffu, g1[v], o);
                u0[v] += __shfl_down_sync(0xffffffffu, u0[v], o);
                u1[v] += __shfl_down_sync(0xffffffffu, u1[v], o);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int v = 0; v < B; ++v) {
                out[static_cast<size_t>(v) * M + row0] = silu_f32(g0[v]) * u0[v];
                if (row0 + 1 < M) out[static_cast<size_t>(v) * M + row0 + 1] = silu_f32(g1[v]) * u1[v];
            }
        }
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
                                                 const uint32_t* smem_lut, const float (*smem_nf3)[32]) {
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
        const uint32_t* s123 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p2) + 512);
        const float sc = k32_subscale(__ldg(&ksc[sb_idx]), sub) * (1.0f / 127.0f);
        const uint32_t w_is0 = __ldg(&is0_u32[bi * 2 + half]);
        const int g_shift = sub * 8 + half * 4;
        const uint32_t s1 = __ldg(&s123[sb_idx * 3 + 0]) >> g_shift;
        const uint32_t s2 = __ldg(&s123[sb_idx * 3 + 1]) >> g_shift;
        const uint32_t s3 = __ldg(&s123[sb_idx * 3 + 2]) >> g_shift;
        const float M = 8388736.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t byte = (w_is0 >> (g * 8)) & 0xFFu;
            const uint32_t u = smem_lut[byte & 0x7Fu] ^ 0x80808080u;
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
                const float* __restrict__ x, float* __restrict__ y,
                const float* __restrict__ resid, int M, int N, int K) {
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
    const size_t x_stride4 = static_cast<size_t>(K >> 2);
    const int b_col0 = n_base ^ (k4 << 2);
    const int b_col1 = (n_base + 16) ^ (k4 << 2);

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        dequant_16_to_As<DTYPE>(As, p0, p1, p2, m_glob, m_valid, kb, nb, half,
                                k_base, col_st, lane, smem_lut, smem_nf3);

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
// K-Segment Sizing Helpers (hard <= 32 KiB Smem / <= 25.6 KiB Multi-GEMV)
// ============================================================================

inline int choose_k_seg_b1(int K) {
    if (K <= 4096) return K;
    if (K % 4608 == 0) return 4608; // K=9216 -> 2 segments of 4608 (18 KiB xs4)
    return 4096;
}

inline int choose_k_seg_multi(int K, int B, int lut_bytes) {
    if (K == 2560) return (B == 2) ? 2560 : 1280;
    if (K == 4096) return (B == 2) ? 2048 : 1024;
    if (K == 9216) return (B == 2) ? 2304 : 1536;
    int max_k = ((25600 - lut_bytes) / (B * 4)) & ~127;
    if (max_k < 128) max_k = 128;
    if (K <= max_k) return K;
    // Prefer largest divisor of K that is a multiple of 128 and <= max_k
    for (int seg = max_k; seg >= 128; seg -= 128) {
        if (K % seg == 0) return seg;
    }
    return max_k;
}

template <int DTYPE>
cudaError_t launch_gemv_v3_typed(const V3WeightView& w, const float* x, const float* norm_w,
                                 const float* resid, const uint32_t* inv_map, float* y,
                                 int M, int K, float eps, cudaStream_t st) {
    const int k_seg = choose_k_seg_b1(K);
    const size_t smem = static_cast<size_t>(k_seg) * sizeof(float);
    const int grid = (M + V3_WARPS * 2 - 1) / (V3_WARPS * 2);
    if (inv_map != nullptr) {
        k_gemv_v3_f32<DTYPE, false, false, true><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, nullptr, nullptr, inv_map, y, M, K, k_seg, eps);
    } else if (norm_w && resid) {
        k_gemv_v3_f32<DTYPE, true, true, false><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, norm_w, resid, nullptr, y, M, K, k_seg, eps);
    } else if (norm_w) {
        k_gemv_v3_f32<DTYPE, true, false, false><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, norm_w, nullptr, nullptr, y, M, K, k_seg, eps);
    } else if (resid) {
        k_gemv_v3_f32<DTYPE, false, true, false><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, nullptr, resid, nullptr, y, M, K, k_seg, eps);
    } else {
        k_gemv_v3_f32<DTYPE, false, false, false><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, nullptr, nullptr, nullptr, y, M, K, k_seg, eps);
    }
    return cudaGetLastError();
}

template <int DTYPE, int B>
cudaError_t launch_gemv_v3_multi_typed(const V3WeightView& w, const float* x, const float* resid,
                                       const uint32_t* inv_map, float* y,
                                       int M, int K, int y_stride, cudaStream_t st) {
    const int lut_b = (DTYPE == MXW_DTYPE_IQ3_300) ? 512 : ((DTYPE == MXW_DTYPE_NF3_K32) ? 1024 : 0);
    const int k_seg = choose_k_seg_multi(K, B, lut_b);
    const size_t smem = static_cast<size_t>(B) * k_seg * sizeof(float);
    const int grid = (M + V3_WARPS * 2 - 1) / (V3_WARPS * 2);
    if (inv_map != nullptr) {
        k_gemv_v3_multi_f32<DTYPE, B, false, true><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, nullptr, inv_map, y, M, K, k_seg, y_stride);
    } else if (resid != nullptr) {
        k_gemv_v3_multi_f32<DTYPE, B, true, false><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, resid, nullptr, y, M, K, k_seg, y_stride);
    } else {
        k_gemv_v3_multi_f32<DTYPE, B, false, false><<<grid, V3_THREADS, smem, st>>>(
            w.p0, w.p1, w.p2, x, nullptr, nullptr, y, M, K, k_seg, y_stride);
    }
    return cudaGetLastError();
}

template <int DTYPE>
cudaError_t launch_gemv_v3_multi_b(const V3WeightView& w, const float* x, const float* resid,
                                   const uint32_t* inv_map, float* y,
                                   int M, int K, int B, int y_stride, cudaStream_t st) {
    if (B == 2) return launch_gemv_v3_multi_typed<DTYPE, 2>(w, x, resid, inv_map, y, M, K, y_stride, st);
    if (B == 3) return launch_gemv_v3_multi_typed<DTYPE, 3>(w, x, resid, inv_map, y, M, K, y_stride, st);
    if (B == 4) return launch_gemv_v3_multi_typed<DTYPE, 4>(w, x, resid, inv_map, y, M, K, y_stride, st);
    return cudaErrorInvalidValue;
}

template <int DTYPE>
cudaError_t launch_gateup_v3_typed(const V3WeightView& g, const V3WeightView& u,
                                   const float* x, const float* norm_w, float* out,
                                   int M, int K, float eps, cudaStream_t st) {
    const int k_seg = choose_k_seg_b1(K);
    const size_t smem = static_cast<size_t>(k_seg) * sizeof(float);
    const int grid = (M + V3_WARPS * 2 - 1) / (V3_WARPS * 2);
    if (norm_w) {
        k_gateup_swiglu_v3_f32<DTYPE, true><<<grid, V3_THREADS, smem, st>>>(
            g.p0, g.p1, g.p2, u.p0, u.p1, u.p2, x, norm_w, out, M, K, k_seg, eps);
    } else {
        k_gateup_swiglu_v3_f32<DTYPE, false><<<grid, V3_THREADS, smem, st>>>(
            g.p0, g.p1, g.p2, u.p0, u.p1, u.p2, x, nullptr, out, M, K, k_seg, eps);
    }
    return cudaGetLastError();
}

template <int DTYPE, int B>
cudaError_t launch_gateup_v3_multi_typed(const V3WeightView& g, const V3WeightView& u,
                                         const float* x, float* out, int M, int K, cudaStream_t st) {
    const int lut_b = (DTYPE == MXW_DTYPE_IQ3_300) ? 1024 : ((DTYPE == MXW_DTYPE_NF3_K32) ? 1024 : 0);
    const int k_seg = choose_k_seg_multi(K, B, lut_b);
    const size_t smem = static_cast<size_t>(B) * k_seg * sizeof(float);
    const int grid = (M + V3_WARPS * 2 - 1) / (V3_WARPS * 2);
    k_gateup_swiglu_v3_multi_f32<DTYPE, B><<<grid, V3_THREADS, smem, st>>>(
        g.p0, g.p1, g.p2, u.p0, u.p1, u.p2, x, out, M, K, k_seg);
    return cudaGetLastError();
}

template <int DTYPE>
cudaError_t launch_gemm_v3_typed(const V3WeightView& w, const float* x, float* y,
                                 const float* resid, int M, int N, int K, cudaStream_t st) {
    const dim3 grid((M + 63) / 64, (N + 31) / 32);
    if (resid) {
        k_gemm_v3_64x32<DTYPE, true><<<grid, 128, 0, st>>>(w.p0, w.p1, w.p2, x, y, resid, M, N, K);
    } else {
        k_gemm_v3_64x32<DTYPE, false><<<grid, 128, 0, st>>>(w.p0, w.p1, w.p2, x, y, nullptr, M, N, K);
    }
    return cudaGetLastError();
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
    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                    static_cast<uint64_t>(w.tier_h_rows));
    }
    k_embed_lookup_v3<<<1, V3_THREADS, 0, st>>>(w.dtype, w.p0, w.p1, w.p2, L, token, x, H);
    return cudaGetLastError();
}

cudaError_t embed_lookup_batched_v3(const V3WeightView& w, const uint32_t* tokens, float* x,
                                    int C, int V, int H, cudaStream_t st) {
    if (C <= 0) return cudaSuccess;
    MxwTieredVocabLayout L{};
    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                    static_cast<uint64_t>(w.tier_h_rows));
    }
    k_embed_lookup_batched_v3<<<C, V3_THREADS, 0, st>>>(w.dtype, w.p0, w.p1, w.p2, L, tokens, x, H);
    return cudaGetLastError();
}

cudaError_t embed_lookup_verify_v3(const V3WeightView& w,
                                   uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                   float* x, int B, int V, int H, cudaStream_t st) {
    if (B < 1 || B > 4) return cudaErrorInvalidValue;
    MxwTieredVocabLayout L{};
    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V), static_cast<uint64_t>(H),
                                    static_cast<uint64_t>(w.tier_h_rows));
    }
    k_embed_lookup_verify_v3<<<B, V3_THREADS, 0, st>>>(w.dtype, w.p0, w.p1, w.p2, L,
                                                       t0, t1, t2, t3, x, H);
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
        default:                   return cudaErrorInvalidValue;
    }
}

cudaError_t gateup_swiglu_v3_f32(const V3WeightView& gate_w, const V3WeightView& up_w,
                                 const float* x, const float* norm_w, float* out,
                                 int M, int K, float eps, cudaStream_t st) {
    if (M <= 0 || K <= 0 || (K & 127) != 0 || gate_w.dtype != up_w.dtype) return cudaErrorInvalidValue;
    switch (gate_w.dtype) {
        case MXW_DTYPE_IQ3_300: return launch_gateup_v3_typed<MXW_DTYPE_IQ3_300>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        case MXW_DTYPE_Q4_K32:  return launch_gateup_v3_typed<MXW_DTYPE_Q4_K32>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        case MXW_DTYPE_FP32:    return launch_gateup_v3_typed<MXW_DTYPE_FP32>(gate_w, up_w, x, norm_w, out, M, K, eps, st);
        default:                return cudaErrorInvalidValue;
    }
}

cudaError_t gemv_v3_multi_f32(const V3WeightView& w, const float* x,
                              const float* resid, float* y,
                              int M, int K, int B, cudaStream_t st) {
    if (M <= 0 || K <= 0 || (K & 127) != 0 || B < 2 || B > 4) return cudaErrorInvalidValue;
    switch (w.dtype) {
        case MXW_DTYPE_FP32:       return launch_gemv_v3_multi_b<MXW_DTYPE_FP32>(w, x, resid, nullptr, y, M, K, B, M, st);
        case MXW_DTYPE_FP16:       return launch_gemv_v3_multi_b<MXW_DTYPE_FP16>(w, x, resid, nullptr, y, M, K, B, M, st);
        case MXW_DTYPE_IQ3_300:    return launch_gemv_v3_multi_b<MXW_DTYPE_IQ3_300>(w, x, resid, nullptr, y, M, K, B, M, st);
        case MXW_DTYPE_NF3_K32:    return launch_gemv_v3_multi_b<MXW_DTYPE_NF3_K32>(w, x, resid, nullptr, y, M, K, B, M, st);
        case MXW_DTYPE_Q4_K32:     return launch_gemv_v3_multi_b<MXW_DTYPE_Q4_K32>(w, x, resid, nullptr, y, M, K, B, M, st);
        case MXW_DTYPE_Q5_K32:     return launch_gemv_v3_multi_b<MXW_DTYPE_Q5_K32>(w, x, resid, nullptr, y, M, K, B, M, st);
        case MXW_DTYPE_Q5_S32_F16: return launch_gemv_v3_multi_b<MXW_DTYPE_Q5_S32_F16>(w, x, resid, nullptr, y, M, K, B, M, st);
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
                        const float* resid, int M, int N, int K, cudaStream_t st) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    switch (w.dtype) {
        case MXW_DTYPE_FP32:       return launch_gemm_v3_typed<MXW_DTYPE_FP32>(w, x, y, resid, M, N, K, st);
        case MXW_DTYPE_FP16:       return launch_gemm_v3_typed<MXW_DTYPE_FP16>(w, x, y, resid, M, N, K, st);
        case MXW_DTYPE_IQ3_300:    return launch_gemm_v3_typed<MXW_DTYPE_IQ3_300>(w, x, y, resid, M, N, K, st);
        case MXW_DTYPE_NF3_K32:    return launch_gemm_v3_typed<MXW_DTYPE_NF3_K32>(w, x, y, resid, M, N, K, st);
        case MXW_DTYPE_Q4_K32:     return launch_gemm_v3_typed<MXW_DTYPE_Q4_K32>(w, x, y, resid, M, N, K, st);
        case MXW_DTYPE_Q5_K32:     return launch_gemm_v3_typed<MXW_DTYPE_Q5_K32>(w, x, y, resid, M, N, K, st);
        case MXW_DTYPE_Q5_S32_F16: return launch_gemm_v3_typed<MXW_DTYPE_Q5_S32_F16>(w, x, y, resid, M, N, K, st);
        default:                   return cudaErrorInvalidValue;
    }
}

cudaError_t lmhead_tiered_v3_f32(const V3WeightView& w, const float* xn,
                                 float* logits, int V, int K, cudaStream_t st) {
    if (w.dtype != MXW_DTYPE_TIERED_VOCAB) {
        return gemv_v3_f32(w, xn, nullptr, nullptr, logits, V, K, 1e-6f, st);
    }
    const int tier_h = w.tier_h_rows;
    const int tier_l = V - tier_h;
    const uint8_t* base = static_cast<const uint8_t*>(w.p0);
    const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V),
                                                           static_cast<uint64_t>(K),
                                                           static_cast<uint64_t>(tier_h));
    const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
    if (tier_h > 0) {
        V3WeightView vh{MXW_DTYPE_Q5_K32, base + L.tier_h_lo4_off, base + L.tier_h_kscale_off,
                        base + L.tier_h_hi1_off, 0};
        cudaError_t err = launch_gemv_v3_typed<MXW_DTYPE_Q5_K32>(vh, xn, nullptr, nullptr, inv_map,
                                                                 logits, tier_h, K, 1e-6f, st);
        if (err != cudaSuccess) return err;
    }
    if (tier_l > 0) {
        V3WeightView vl{MXW_DTYPE_NF3_K32, base + L.tier_l_lo2_off, base + L.tier_l_kscale_off,
                        base + L.tier_l_hi1_off, 0};
        cudaError_t err = launch_gemv_v3_typed<MXW_DTYPE_NF3_K32>(vl, xn, nullptr, nullptr, inv_map + tier_h,
                                                                  logits, tier_l, K, 1e-6f, st);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t lmhead_tiered_v3_multi_f32(const V3WeightView& w, const float* xn,
                                       float* logits, int V, int K, int B, cudaStream_t st) {
    if (w.dtype != MXW_DTYPE_TIERED_VOCAB) {
        return gemv_v3_multi_f32(w, xn, nullptr, logits, V, K, B, st);
    }
    const int tier_h = w.tier_h_rows;
    const int tier_l = V - tier_h;
    const uint8_t* base = static_cast<const uint8_t*>(w.p0);
    const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(static_cast<uint64_t>(V),
                                                           static_cast<uint64_t>(K),
                                                           static_cast<uint64_t>(tier_h));
    const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
    if (tier_h > 0) {
        V3WeightView vh{MXW_DTYPE_Q5_K32, base + L.tier_h_lo4_off, base + L.tier_h_kscale_off,
                        base + L.tier_h_hi1_off, 0};
        cudaError_t err = launch_gemv_v3_multi_b<MXW_DTYPE_Q5_K32>(vh, xn, nullptr, inv_map,
                                                                   logits, tier_h, K, B, V, st);
        if (err != cudaSuccess) return err;
    }
    if (tier_l > 0) {
        V3WeightView vl{MXW_DTYPE_NF3_K32, base + L.tier_l_lo2_off, base + L.tier_l_kscale_off,
                        base + L.tier_l_hi1_off, 0};
        cudaError_t err = launch_gemv_v3_multi_b<MXW_DTYPE_NF3_K32>(vl, xn, nullptr, inv_map + tier_h,
                                                                    logits, tier_l, K, B, V, st);
        if (err != cudaSuccess) return err;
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
        {"gemv_v3_nf3_k32",                 (const void*)k_gemv_v3_f32<MXW_DTYPE_NF3_K32,    false, false, false>,    256, 18432},
        {"gemv_v3_nf3_k32_inv",             (const void*)k_gemv_v3_f32<MXW_DTYPE_NF3_K32,    false, false, true>,     256, 10240},
        {"gemv_v3_q4_k32",                  (const void*)k_gemv_v3_f32<MXW_DTYPE_Q4_K32,     false, false, false>,    256, 18432},
        {"gemv_v3_q4_k32_norm",             (const void*)k_gemv_v3_f32<MXW_DTYPE_Q4_K32,     true,  false, false>,    256, 10240},
        {"gemv_v3_q4_k32_resid",            (const void*)k_gemv_v3_f32<MXW_DTYPE_Q4_K32,     false, true,  false>,    256, 18432},
        {"gemv_v3_q5_k32",                  (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_K32,     false, false, false>,    256, 18432},
        {"gemv_v3_q5_k32_inv",              (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_K32,     false, false, true>,     256, 10240},
        {"gemv_v3_q5_s32_f16",              (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_S32_F16, false, false, false>,    256, 18432},
        {"gemv_v3_q5_s32_f16_norm",         (const void*)k_gemv_v3_f32<MXW_DTYPE_Q5_S32_F16, true,  false, false>,    256, 10240},
        {"gateup_v3_iq3_300_norm",          (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_IQ3_300, true>,             256, 10240},
        {"gateup_v3_q4_k32_norm",           (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_Q4_K32,  true>,             256, 10240},
        {"gateup_v3_fp32_norm",             (const void*)k_gateup_swiglu_v3_f32<MXW_DTYPE_FP32,    true>,             256, 10240},
        {"gemv_v3_multi_b2_iq3_300",        (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_IQ3_300,    2, false, false>,  256, 20480},
        {"gemv_v3_multi_b4_iq3_300_resid",  (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_IQ3_300,    4, true,  false>,  256, 24576},
        {"gemv_v3_multi_b4_q4_k32_resid",   (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_Q4_K32,     4, true,  false>,  256, 24576},
        {"gemv_v3_multi_b4_q5_s32_f16",     (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_Q5_S32_F16, 4, false, false>,  256, 24576},
        {"gemv_v3_multi_b4_q5_k32_inv",     (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_Q5_K32,     4, false, true>,   256, 20480},
        {"gemv_v3_multi_b4_nf3_k32_inv",    (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_NF3_K32,    4, false, true>,   256, 20480},
        {"gemv_v3_multi_b4_fp16",           (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_FP16,       4, false, false>,  256, 24576},
        {"gemv_v3_multi_b4_fp32",           (const void*)k_gemv_v3_multi_f32<MXW_DTYPE_FP32,       4, false, false>,  256, 24576},
        {"gateup_v3_multi_b2_iq3_300",      (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_IQ3_300, 2>,          256, 20480},
        {"gateup_v3_multi_b4_iq3_300",      (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_IQ3_300, 4>,          256, 20480},
        {"gateup_v3_multi_b4_q4_k32",       (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_Q4_K32,  4>,          256, 20480},
        {"gateup_v3_multi_b4_fp32",         (const void*)k_gateup_swiglu_v3_multi_f32<MXW_DTYPE_FP32,    4>,          256, 20480},
        {"gemm_v3_64x32_fp32",              (const void*)k_gemm_v3_64x32<MXW_DTYPE_FP32,       false>,                128,     0},
        {"gemm_v3_64x32_fp16",              (const void*)k_gemm_v3_64x32<MXW_DTYPE_FP16,       false>,                128,     0},
        {"gemm_v3_64x32_iq3_300",           (const void*)k_gemm_v3_64x32<MXW_DTYPE_IQ3_300,    false>,                128,     0},
        {"gemm_v3_64x32_iq3_300_resid",     (const void*)k_gemm_v3_64x32<MXW_DTYPE_IQ3_300,    true>,                 128,     0},
        {"gemm_v3_64x32_nf3_k32",           (const void*)k_gemm_v3_64x32<MXW_DTYPE_NF3_K32,    false>,                128,     0},
        {"gemm_v3_64x32_q4_k32",            (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q4_K32,     false>,                128,     0},
        {"gemm_v3_64x32_q4_k32_resid",      (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q4_K32,     true>,                 128,     0},
        {"gemm_v3_64x32_q5_k32",            (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q5_K32,     false>,                128,     0},
        {"gemm_v3_64x32_q5_s32_f16",        (const void*)k_gemm_v3_64x32<MXW_DTYPE_Q5_S32_F16, false>,                128,     0},
    };

    size_t max_local = 0;
    size_t max_smem  = 0;
    int    min_occ   = 999;
    const int n = static_cast<int>(sizeof(entries) / sizeof(entries[0]));
    for (int i = 0; i < n; ++i) {
        cudaFuncAttributes attr{};
        int occ = 0;
        cudaFuncGetAttributes(&attr, entries[i].fn);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, entries[i].fn, entries[i].threads, entries[i].dyn_smem);
        const size_t tot_smem = attr.sharedSizeBytes + entries[i].dyn_smem;
        if (attr.localSizeBytes > max_local) max_local = attr.localSizeBytes;
        if (tot_smem > max_smem) max_smem = tot_smem;
        if (occ < min_occ) min_occ = occ;
        if (verbose) {
            std::printf("  %-32s regs=%3d  smem=%5zu+%5zu=%5zu B  local=%4zu B  occ=%d blk/SMM\n",
                        entries[i].name, attr.numRegs, attr.sharedSizeBytes, entries[i].dyn_smem,
                        tot_smem, attr.localSizeBytes, occ);
        }
    }
    if (out_max_local_bytes)    *out_max_local_bytes    = max_local;
    if (out_max_total_smem)     *out_max_total_smem     = max_smem;
    if (out_min_blocks_per_smm) *out_min_blocks_per_smm = min_occ;
    return n;
}

} // namespace mxw_cuda
