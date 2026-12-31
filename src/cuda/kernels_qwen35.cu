// Maxwell-LLM Qwen3.5-4B CUDA sequence kernels (sm_50 / GM107).
// Separate translation unit from src/cuda/kernels.cu (v1/v2) and src/cuda/kernels_v3.cu (GEMV/GEMM).
// Hard guarantees verified via cuobjdump + runtime attributes:
//   - 0 B register spill (STACK:0, LOCAL:0) across every kernel
//   - <= 32 KiB total Smem per CTA (>= 2 CTAs/SMM occupancy on GM107)
//   - Exact mathematical parity with src/cpu/cpu_engine.cpp & tools/qwen35_common.py
#include "kernels_qwen35.cuh"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>

namespace mxw_cuda {

namespace {

// ============================================================================
// Common Device Helpers
// ============================================================================

__device__ __forceinline__ float silu_f32(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_down_32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, o);
    }
    return v;
}

// Cody-Waite FP64 range reduction to [-pi/4, pi/4] + degree-14/15 Horner polynomial.
// Avoids libdevice sincos(double) 48 B Payne-Hanek stack frame on sm_50 -> 0 B spill,
// bit-identical FP32 cos/sin vs CPU std::cos/std::sin.
__device__ __forceinline__ void rope_sincos_f64(double a, float& out_s, float& out_c) {
    constexpr double kInvPiOver2 = 0.636619772367581343075535053490057448;
    constexpr double kPiOver2Hi  = 1.570796326794896557998981734272092581;
    constexpr double kPiOver2Lo  = 6.12323399573676588613032966137500146e-17;
    const long long k = llrint(a * kInvPiOver2);
    const double kd = static_cast<double>(k);
    const int q = static_cast<int>(k & 3ll);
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
    out_s = static_cast<float>(sv);
    out_c = static_cast<float>(cv);
}

// ============================================================================
// Part A: Gated DeltaNet Kernels
// ============================================================================

// 1a. Causal Depthwise Conv1d (k = 4) + SiLU — Decode (B = 1), in-place safe
__global__ void __launch_bounds__(256)
k_conv1d_silu_k4_decode_f32(const float* __restrict__ qkv_in,
                            const float* __restrict__ conv_w,
                            const float* __restrict__ conv_bias,
                            float* __restrict__ conv_state,
                            float* __restrict__ qkv_out,
                            int D_conv) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D_conv) return;

    const float4 w = __ldg(&reinterpret_cast<const float4*>(conv_w)[d]);
    const float s0 = conv_state[0 * D_conv + d];
    const float s1 = conv_state[1 * D_conv + d];
    const float s2 = conv_state[2 * D_conv + d];
    const float x  = qkv_in[d];

    float u = conv_bias ? __ldg(&conv_bias[d]) : 0.0f;
    u = fmaf(w.x, s0, u);
    u = fmaf(w.y, s1, u);
    u = fmaf(w.z, s2, u);
    u = fmaf(w.w, x,  u);

    qkv_out[d] = silu_f32(u);
    conv_state[0 * D_conv + d] = s1;
    conv_state[1 * D_conv + d] = s2;
    conv_state[2 * D_conv + d] = x;
}

// 1b. Causal Depthwise Conv1d (k = 4) + SiLU — Prefill (T tokens, 1 state load + 1 state store)
__global__ void __launch_bounds__(256)
k_conv1d_silu_k4_prefill_f32(const float* __restrict__ qkv_in,
                             const float* __restrict__ conv_w,
                             const float* __restrict__ conv_bias,
                             float* __restrict__ conv_state,
                             float* __restrict__ qkv_out,
                             int T,
                             int D_conv) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D_conv) return;

    const float4 w = __ldg(&reinterpret_cast<const float4*>(conv_w)[d]);
    const float b  = conv_bias ? __ldg(&conv_bias[d]) : 0.0f;
    float s0 = conv_state[0 * D_conv + d];
    float s1 = conv_state[1 * D_conv + d];
    float s2 = conv_state[2 * D_conv + d];

    for (int t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(D_conv) + d;
        const float x = qkv_in[idx];
        float u = fmaf(w.x, s0, b);
        u = fmaf(w.y, s1, u);
        u = fmaf(w.z, s2, u);
        u = fmaf(w.w, x,  u);
        qkv_out[idx] = silu_f32(u);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[0 * D_conv + d] = s0;
    conv_state[1 * D_conv + d] = s1;
    conv_state[2 * D_conv + d] = s2;
}

// 1c. Causal Depthwise Conv1d (k = 4) + SiLU — SpecDec Verify (B in {2, 3, 4}, non-mutating)
__global__ void __launch_bounds__(256)
k_conv1d_silu_k4_verify_f32(const float* __restrict__ qkv_in,
                            const float* __restrict__ conv_w,
                            const float* __restrict__ conv_bias,
                            const float* __restrict__ conv_state,
                            float* __restrict__ conv_ring,
                            float* __restrict__ qkv_out,
                            int B,
                            int D_conv) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D_conv) return;

    const float4 w = __ldg(&reinterpret_cast<const float4*>(conv_w)[d]);
    const float b  = conv_bias ? __ldg(&conv_bias[d]) : 0.0f;
    float s0 = conv_state[0 * D_conv + d];
    float s1 = conv_state[1 * D_conv + d];
    float s2 = conv_state[2 * D_conv + d];

    conv_ring[0 * D_conv + d] = s0;
    conv_ring[1 * D_conv + d] = s1;
    conv_ring[2 * D_conv + d] = s2;

    for (int t = 0; t < B; ++t) {
        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(D_conv) + d;
        const float x = qkv_in[idx];
        conv_ring[(3 + t) * D_conv + d] = x;
        float u = fmaf(w.x, s0, b);
        u = fmaf(w.y, s1, u);
        u = fmaf(w.z, s2, u);
        u = fmaf(w.w, x,  u);
        qkv_out[idx] = silu_f32(u);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

// 1d. SpecDec Conv1d Commit — single launch over all num_ssm_layers via float4
__global__ void __launch_bounds__(256)
k_conv1d_k4_commit_f32(const float* __restrict__ conv_ring,
                       float* __restrict__ conv_state,
                       int n_commit,
                       int D_conv4) {
    const int i4 = blockIdx.x * 256 + threadIdx.x;
    if (i4 >= D_conv4) return;
    const int layer = blockIdx.y;

    const float4* ring4 = reinterpret_cast<const float4*>(conv_ring) +
                          static_cast<size_t>(layer) * kQwen35ConvRingRows * D_conv4;
    float4* state4      = reinterpret_cast<float4*>(conv_state) +
                          static_cast<size_t>(layer) * kQwen35ConvHist * D_conv4;

    state4[0 * D_conv4 + i4] = ring4[(n_commit + 0) * D_conv4 + i4];
    state4[1 * D_conv4 + i4] = ring4[(n_commit + 1) * D_conv4 + i4];
    state4[2 * D_conv4 + i4] = ring4[(n_commit + 2) * D_conv4 + i4];
}

// 2. Register-Resident FP32 Delta-Rule Recurrence (2-Col-Per-Thread Quarter-Warp SHFL, 3x fewer LDS!)
//    grid = dim3(2, 32, num_layers), block = 128 (4 warps = 4 x 16-col tiles = 64 cols of head h_v)
//    - blockIdx.x = tile_pair in [0..1], blockIdx.y = h_v in [0..31], h_k = h_v >> 1 in [0..15]
//    - Within each warp (32 lanes):
//        q_k = lane >> 3 (0..3) -> owns 32 D_k rows (dk_off = q_k * 32)
//        col = lane & 7  (0..7) -> owns 2 d_v columns: d_v0 = base + col, d_v1 = base + col + 8
//      Each thread holds float s0[32], s1[32] (64 regs total) and REUSES every sm_k/sm_q float4
//      across BOTH columns (2x arithmetic intensity per LDS.128!) AND caches kr[8] in registers!
//    - Cross-quarter-warp reduction is 2 shuffles (XOR 16, XOR 8) -> ZERO inner __syncthreads()!
__global__ void __launch_bounds__(128)
k_deltanet_alpha_init_f32(float* __restrict__ ssm_alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ssm_alpha[i] = 1.0f;
}

template <bool WRITE_STATE, bool OUTPUT_O>
__global__ void __launch_bounds__(128, 2)
k_deltanet_recurrence_f32(const float* __restrict__ qkv_all,
                          const float* __restrict__ ba_all,
                          const float* __restrict__ A_log_all,
                          const float* __restrict__ dt_bias_all,
                          uint16_t* __restrict__ S_all,
                          float* __restrict__ ssm_alpha_all,
                          float* __restrict__ o_raw,
                          int T,
                          int layer_qkv_stride,
                          int layer_ba_stride,
                          float eps_l2) {
    constexpr float kQScale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    const int tile_pair = blockIdx.x;       // 0..1
    const int h_v       = blockIdx.y;       // 0..31
    const int layer     = blockIdx.z;
    const int h_k       = h_v >> 1;
    const int warp      = threadIdx.x >> 5; // 0..3
    const int lane      = threadIdx.x & 31; // 0..31
    const int q_k       = lane >> 3;        // 0..3 (32 D_k rows each)
    const int col       = lane & 7;         // 0..7
    const int d_v0      = tile_pair * 64 + warp * 16 + col * 2;
    const int d_v1      = d_v0 + 1;
    const int dk_off    = q_k * 32;

    __shared__ float4 sm_k[8][4][9]; // 4608 B: [tt][q_k][0..7] padded stride 9 -> 0 bank conflicts!
    __shared__ float4 sm_q[8][4][9]; // 4608 B: [tt][q_k][0..7] padded stride 9 -> 0 bank conflicts!
    __shared__ float2 sm_v[8][32];   // 2048 B: [tt][warp*8 + col] -> 0 global LDG in inner loop!
    __shared__ float  sm_beta[8];
    __shared__ float  sm_decay[8];
    __shared__ float  sm_inv_decay[8];

    const float* qkv_layer = qkv_all + static_cast<size_t>(layer) * static_cast<size_t>(layer_qkv_stride);
    const float* ba_layer  = ba_all  + static_cast<size_t>(layer) * static_cast<size_t>(layer_ba_stride);
    uint16_t* S_head       = S_all   + (static_cast<size_t>(layer) * 32u + static_cast<size_t>(h_v)) * (128u * 128u);

    const float neg_exp_a = -expf(__ldg(&A_log_all[layer * 32 + h_v]));
    const float dt_bias_v = __ldg(&dt_bias_all[layer * 32 + h_v]);

    // 1x State Load into s0[32], s1[32] via coalesced 32-bit __half2 loads (unscaled: S_true = alpha * S_reg)
    float s0[32], s1[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const __half2 hv = *reinterpret_cast<const __half2*>(S_head + static_cast<size_t>(dk_off + i) * 128u + d_v0);
        const float2 sv = __half22float2(hv);
        s0[i] = sv.x;
        s1[i] = sv.y;
    }
    float alpha = ssm_alpha_all ? __ldg(&ssm_alpha_all[layer * 32 + h_v]) : 1.0f;
    if (!(alpha > 0.0f) || !isfinite(alpha)) alpha = 1.0f;
    float inv_alpha = 1.0f / alpha;

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int n_chunk = min(8, T - t0);

        // Stage up to 8 timesteps across the 4 warps (2 steps per warp -> 1 barrier per 8 steps!)
        for (int pass = 0; pass < 2; ++pass) {
            const int tw_local = pass * 4 + warp;
            if (tw_local < n_chunk) {
                const int tw = t0 + tw_local;
                const float* qkv_w = qkv_layer + static_cast<size_t>(tw) * 8192u;
                const float4 kv4 = __ldg(&reinterpret_cast<const float4*>(qkv_w + 2048 + h_k * 128)[lane]);
                float k_ss = fmaf(kv4.w, kv4.w, fmaf(kv4.z, kv4.z, fmaf(kv4.y, kv4.y, kv4.x * kv4.x)));
                k_ss = warp_sum_32(k_ss);
                const float k_inv = rsqrtf(k_ss + eps_l2);
                sm_k[tw_local][q_k][col] = make_float4(kv4.x * k_inv, kv4.y * k_inv, kv4.z * k_inv, kv4.w * k_inv);

                if constexpr (OUTPUT_O) {
                    const float4 qv4 = __ldg(&reinterpret_cast<const float4*>(qkv_w + h_k * 128)[lane]);
                    float q_ss = fmaf(qv4.w, qv4.w, fmaf(qv4.z, qv4.z, fmaf(qv4.y, qv4.y, qv4.x * qv4.x)));
                    q_ss = warp_sum_32(q_ss);
                    const float q_inv = rsqrtf(q_ss + eps_l2) * kQScale;
                    sm_q[tw_local][q_k][col] = make_float4(qv4.x * q_inv, qv4.y * q_inv, qv4.z * q_inv, qv4.w * q_inv);
                }

                // Coalesced 256B load of all 64 V floats (32 float2) for this tile_pair
                sm_v[tw_local][lane] = __ldg(&reinterpret_cast<const float2*>(
                    qkv_w + 4096 + h_v * 128 + tile_pair * 64)[lane]);

                if (lane == 0) {
                    const float* ba_w = ba_layer + static_cast<size_t>(tw) * 64u;
                    const float b_val = __ldg(&ba_w[h_v]);
                    const float a_val = __ldg(&ba_w[32 + h_v]);
                    sm_beta[tw_local] = sigmoid_f32(b_val);
                    const float u = a_val + dt_bias_v;
                    const float sp = (u > 20.0f) ? u : log1pf(expf(u));
                    const float dec_arg = neg_exp_a * sp;
                    sm_decay[tw_local]     = expf(dec_arg);
                    sm_inv_decay[tw_local] = expf(-dec_arg);
                }
            }
        }
        __syncthreads();

        // Zero-barrier, zero-LDG inner loop: 8x LDS.128 for k (cached in kr[8]) + 8x LDS.128 for q across BOTH cols!
        const int v_idx = warp * 8 + col;
        for (int tt = 0; tt < n_chunk; ++tt) {
            const float decay_t     = sm_decay[tt];
            const float inv_decay_t = sm_inv_decay[tt];
            const float beta_t      = sm_beta[tt];
            const float2 vv         = sm_v[tt][v_idx];
            const float v_val0      = vv.x;
            const float v_val1      = vv.y;

            alpha *= decay_t;
            inv_alpha *= inv_decay_t;
            if (alpha < 1e-6f || !isfinite(inv_alpha)) {
#pragma unroll
                for (int i = 0; i < 32; ++i) { s0[i] *= alpha; s1[i] *= alpha; }
                alpha = 1.0f;
                inv_alpha = 1.0f;
            }

            float4 kr[8];
            float vp0 = 0.0f, vp1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                kr[j] = sm_k[tt][q_k][j];
                const int b = j * 4;
                vp0 = fmaf(s0[b + 0], kr[j].x, vp0); vp1 = fmaf(s1[b + 0], kr[j].x, vp1);
                vp0 = fmaf(s0[b + 1], kr[j].y, vp0); vp1 = fmaf(s1[b + 1], kr[j].y, vp1);
                vp0 = fmaf(s0[b + 2], kr[j].z, vp0); vp1 = fmaf(s1[b + 2], kr[j].z, vp1);
                vp0 = fmaf(s0[b + 3], kr[j].w, vp0); vp1 = fmaf(s1[b + 3], kr[j].w, vp1);
            }
            vp0 += __shfl_xor_sync(0xffffffffu, vp0, 16);
            vp1 += __shfl_xor_sync(0xffffffffu, vp1, 16);
            vp0 += __shfl_xor_sync(0xffffffffu, vp0, 8);
            vp1 += __shfl_xor_sync(0xffffffffu, vp1, 8);

            const float ds0 = beta_t * (v_val0 - alpha * vp0) * inv_alpha;
            const float ds1 = beta_t * (v_val1 - alpha * vp1) * inv_alpha;

            if constexpr (OUTPUT_O) {
                float ov0 = 0.0f, ov1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 q4 = sm_q[tt][q_k][j];
                    const int b = j * 4;
                    s0[b + 0] = fmaf(kr[j].x, ds0, s0[b + 0]); ov0 = fmaf(s0[b + 0], q4.x, ov0);
                    s1[b + 0] = fmaf(kr[j].x, ds1, s1[b + 0]); ov1 = fmaf(s1[b + 0], q4.x, ov1);
                    s0[b + 1] = fmaf(kr[j].y, ds0, s0[b + 1]); ov0 = fmaf(s0[b + 1], q4.y, ov0);
                    s1[b + 1] = fmaf(kr[j].y, ds1, s1[b + 1]); ov1 = fmaf(s1[b + 1], q4.y, ov1);
                    s0[b + 2] = fmaf(kr[j].z, ds0, s0[b + 2]); ov0 = fmaf(s0[b + 2], q4.z, ov0);
                    s1[b + 2] = fmaf(kr[j].z, ds1, s1[b + 2]); ov1 = fmaf(s1[b + 2], q4.z, ov1);
                    s0[b + 3] = fmaf(kr[j].w, ds0, s0[b + 3]); ov0 = fmaf(s0[b + 3], q4.w, ov0);
                    s1[b + 3] = fmaf(kr[j].w, ds1, s1[b + 3]); ov1 = fmaf(s1[b + 3], q4.w, ov1);
                }
                ov0 += __shfl_xor_sync(0xffffffffu, ov0, 16);
                ov1 += __shfl_xor_sync(0xffffffffu, ov1, 16);
                ov0 += __shfl_xor_sync(0xffffffffu, ov0, 8);
                ov1 += __shfl_xor_sync(0xffffffffu, ov1, 8);
                if (q_k == 0) {
                    const size_t obase = static_cast<size_t>(t0 + tt) * 4096u + h_v * 128 + d_v0;
                    *reinterpret_cast<float2*>(o_raw + obase) = make_float2(alpha * ov0, alpha * ov1);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int b = j * 4;
                    s0[b + 0] = fmaf(kr[j].x, ds0, s0[b + 0]); s1[b + 0] = fmaf(kr[j].x, ds1, s1[b + 0]);
                    s0[b + 1] = fmaf(kr[j].y, ds0, s0[b + 1]); s1[b + 1] = fmaf(kr[j].y, ds1, s1[b + 1]);
                    s0[b + 2] = fmaf(kr[j].z, ds0, s0[b + 2]); s1[b + 2] = fmaf(kr[j].z, ds1, s1[b + 2]);
                    s0[b + 3] = fmaf(kr[j].w, ds0, s0[b + 3]); s1[b + 3] = fmaf(kr[j].w, ds1, s1[b + 3]);
                }
            }
        }
        __syncthreads();
    }

    // 1x State Store via coalesced 32-bit __half2 stores.
    // Race-free deferred-alpha flush: decision depends ONLY on alpha (identical across tile_pair=0/1!).
    if constexpr (WRITE_STATE) {
        float write_scale = 1.0f;
        float alpha_out   = alpha;
        if (alpha <= 0.5f) {
            write_scale = alpha;
            alpha_out   = 1.0f;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float x0 = fminf(fmaxf(s0[i] * write_scale, -65504.0f), 65504.0f);
            float x1 = fminf(fmaxf(s1[i] * write_scale, -65504.0f), 65504.0f);
            *reinterpret_cast<__half2*>(S_head + static_cast<size_t>(dk_off + i) * 128u + d_v0) =
                __float22half2_rn(make_float2(x0, x1));
        }
        if (ssm_alpha_all && tile_pair == 0 && threadIdx.x == 0) {
            ssm_alpha_all[layer * 32 + h_v] = alpha_out;
        }
    }
    (void)d_v1;
}

// 3. Fused Qwen3_5RMSNormGated (NO +1.0f!) * SiLU(z)
//    grid = dim3(32, T), block = 128
__global__ void __launch_bounds__(128)
k_deltanet_rmsnorm_gated_silu_f32(const float* __restrict__ o_raw,
                                  const float* __restrict__ z,
                                  const float* __restrict__ norm_w,
                                  float* __restrict__ out,
                                  float eps,
                                  int norm_head_stride) {
    const int h_v  = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    __shared__ float sm_ss[4];

    const size_t idx = (static_cast<size_t>(t) * 32u + static_cast<size_t>(h_v)) * 128u + d;
    const float x = o_raw[idx];
    float ss = warp_sum_down_32(x * x);
    if (lane == 0) sm_ss[warp] = ss;
    __syncthreads();

    const float tot_ss = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3];
    const float inv = rsqrtf(tot_ss * (1.0f / 128.0f) + eps);
    const float w   = __ldg(&norm_w[h_v * norm_head_stride + d]);
    const float zv  = __ldg(&z[idx]);
    out[idx] = x * inv * w * silu_f32(zv);
}

// Generic-shape fallback kernels for small synthetic tests (e.g. H_k=2, H_v=4, D_k=32, D_v=32; 0 B spill)
__global__ void __launch_bounds__(32)
k_deltanet_recurrence_generic_f32(const float* __restrict__ qkv,
                                  const float* __restrict__ ba,
                                  const float* __restrict__ A_log,
                                  const float* __restrict__ dt_bias,
                                  uint16_t* __restrict__ S_layer,
                                  float* __restrict__ ssm_alpha,
                                  float* __restrict__ o_raw,
                                  int T, int H_k, int H_v, int D_k, int D_v,
                                  float eps_l2) {
    __shared__ float sm_q[128];
    __shared__ float sm_k[128];

    const int h_v     = blockIdx.x;
    const int lane    = threadIdx.x;
    const int gqa     = H_v / H_k;
    const int h_k     = h_v / gqa;
    const int key_dim = H_k * D_k;
    const int val_dim = H_v * D_v;
    const int d_conv  = 2 * key_dim + val_dim;
    const float q_scale = rsqrtf(static_cast<float>(D_k));
    const float neg_exp_a = -expf(__ldg(&A_log[h_v]));
    const float dt_bias_v = __ldg(&dt_bias[h_v]);
    uint16_t* S_head = S_layer + static_cast<size_t>(h_v) * static_cast<size_t>(D_k) * static_cast<size_t>(D_v);

    float alpha = ssm_alpha ? __ldg(&ssm_alpha[h_v]) : 1.0f;
    if (!(alpha > 0.0f) || !isfinite(alpha)) alpha = 1.0f;
    float inv_alpha = 1.0f / alpha;

    for (int t = 0; t < T; ++t) {
        const float* qkv_t = qkv + static_cast<size_t>(t) * static_cast<size_t>(d_conv);
        const float* ba_t  = ba  + static_cast<size_t>(t) * static_cast<size_t>(2 * H_v);
        const float* q_src = qkv_t + h_k * D_k;
        const float* k_src = qkv_t + key_dim + h_k * D_k;
        const float* v_src = qkv_t + 2 * key_dim + h_v * D_v;

        float qss = 0.0f, kss = 0.0f;
        for (int i = lane; i < D_k; i += 32) {
            const float qv = q_src[i];
            const float kv = k_src[i];
            qss = fmaf(qv, qv, qss);
            kss = fmaf(kv, kv, kss);
        }
        qss = warp_sum_32(qss);
        kss = warp_sum_32(kss);
        const float q_inv = rsqrtf(qss + eps_l2) * q_scale;
        const float k_inv = rsqrtf(kss + eps_l2);
        for (int i = lane; i < D_k; i += 32) {
            sm_q[i] = q_src[i] * q_inv;
            sm_k[i] = k_src[i] * k_inv;
        }
        __syncwarp();

        const float beta  = sigmoid_f32(ba_t[h_v]);
        const float u     = ba_t[H_v + h_v] + dt_bias_v;
        const float sp    = (u > 20.0f) ? u : log1pf(expf(u));
        const float dec_arg = neg_exp_a * sp;
        const float decay = expf(dec_arg);
        const float inv_decay = expf(-dec_arg);

        float next_alpha = alpha * decay;
        float next_inv_alpha = inv_alpha * inv_decay;
        const bool flush = (next_alpha < 1e-6f || !isfinite(next_inv_alpha));

        for (int dv = lane; dv < D_v; dv += 32) {
            float kv_mem = 0.0f;
            for (int dk = 0; dk < D_k; ++dk) {
                float s = __half2float(__ushort_as_half(S_head[dk * D_v + dv])) * (flush ? next_alpha : 1.0f);
                if (flush) S_head[dk * D_v + dv] = __half_as_ushort(__float2half_rn(s));
                kv_mem = fmaf(s, sm_k[dk], kv_mem);
            }
            const float eff_a = flush ? 1.0f : next_alpha;
            const float eff_ia = flush ? 1.0f : next_inv_alpha;
            const float delta = (v_src[dv] - eff_a * kv_mem) * beta * eff_ia;
            float ov = 0.0f;
            for (int dk = 0; dk < D_k; ++dk) {
                float s = __half2float(__ushort_as_half(S_head[dk * D_v + dv]));
                s = fmaf(sm_k[dk], delta, s);
                S_head[dk * D_v + dv] = __half_as_ushort(__float2half_rn(fminf(fmaxf(s, -65504.0f), 65504.0f)));
                ov = fmaf(s, sm_q[dk], ov);
            }
            o_raw[static_cast<size_t>(t) * static_cast<size_t>(val_dim) + h_v * D_v + dv] = ov * eff_a;
        }
        alpha = flush ? 1.0f : next_alpha;
        inv_alpha = flush ? 1.0f : next_inv_alpha;
        __syncwarp();
    }
    if (alpha <= 0.5f) {
        for (int dv = lane; dv < D_v; dv += 32) {
            for (int dk = 0; dk < D_k; ++dk) {
                float s = __half2float(__ushort_as_half(S_head[dk * D_v + dv])) * alpha;
                S_head[dk * D_v + dv] = __half_as_ushort(__float2half_rn(fminf(fmaxf(s, -65504.0f), 65504.0f)));
            }
        }
        alpha = 1.0f;
    }
    if (ssm_alpha && lane == 0) {
        ssm_alpha[h_v] = alpha;
    }
}

__global__ void __launch_bounds__(32)
k_deltanet_rmsnorm_gated_silu_generic_f32(const float* __restrict__ o_raw,
                                          const float* __restrict__ z,
                                          const float* __restrict__ norm_w,
                                          float* __restrict__ out,
                                          int H_v, int D_v, float eps,
                                          int norm_head_stride) {
    const int h_v  = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(H_v) + static_cast<size_t>(h_v)) *
                        static_cast<size_t>(D_v);
    float ss = 0.0f;
    for (int d = lane; d < D_v; d += 32) {
        const float x = o_raw[base + d];
        ss = fmaf(x, x, ss);
    }
    ss = warp_sum_32(ss);
    const float inv = rsqrtf(ss / static_cast<float>(D_v) + eps);
    const float* nw = norm_w + static_cast<size_t>(h_v) * static_cast<size_t>(norm_head_stride);
    for (int d = lane; d < D_v; d += 32) {
        out[base + d] = o_raw[base + d] * inv * __ldg(&nw[d]) * silu_f32(__ldg(&z[base + d]));
    }
}

// ============================================================================
// Part B: D = 256 Split-Half Partial-RoPE & HYBRID-KV Gated Full Attention
// ============================================================================

// 1. Partial-RoPE Cos/Sin Table (rot_dim = 64 -> 32 pairs)
__global__ void __launch_bounds__(32)
k_rope_table_qwen35(int start_pos, const double* __restrict__ inv_freq, float* __restrict__ cs) {
    const int j   = threadIdx.x; // 0..31
    const int c   = blockIdx.x;
    const int pos = start_pos + c;
    const double a = static_cast<double>(pos) * __ldg(&inv_freq[j]);
    float s, co;
    rope_sincos_f64(a, s, co);
    cs[c * 64 + j]      = co;
    cs[c * 64 + 32 + j] = s;
}

// Pack 8 signed int8 values in [-127..127] into uint2
__device__ __forceinline__ uint2 pack_i8x8(const float x[8], float inv) {
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(x[i] * inv);
        q = max(-127, min(127, q));
        lo |= (static_cast<uint32_t>(q & 0xFF) << (i * 8));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(x[4 + i] * inv);
        q = max(-127, min(127, q));
        hi |= (static_cast<uint32_t>(q & 0xFF) << (i * 8));
    }
    return make_uint2(lo, hi);
}

// Pack 8 symmetric INT4 values [-8..7] + 8 into uint32_t (low nibble = even, high nibble = odd)
__device__ __forceinline__ uint32_t pack_i4x8(const float x[8], float inv) {
    uint32_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = __float2int_rn(x[i] * inv);
        q = max(-8, min(7, q)) + 8;
        packed |= (static_cast<uint32_t>(q & 0xF) << (i * 4));
    }
    return packed;
}

// 2. Per-Head Zero-Centered (1+w) QK-RMSNorm + Split-Half Partial-RoPE [0..63] + KV Write
//    grid = dim3(nH + nKV, C), block = 32 (1 warp per head per token; lane owns d = lane*8 + 0..7)
template <bool HYBRID>
__global__ void __launch_bounds__(32)
k_qknorm_partial_rope_kv_v3(float* __restrict__ q,
                            const float* __restrict__ k,
                            const float* __restrict__ v,
                            const float* __restrict__ q_norm,
                            const float* __restrict__ k_norm,
                            const float* __restrict__ cs,
                            HybridKvPointers kv,
                            float* __restrict__ kc_f32,
                            float* __restrict__ vc_f32,
                            int start_pos,
                            int max_seq,
                            int nH,
                            int nKV,
                            float eps) {
    if constexpr (!HYBRID) { (void)kv; }
    else { (void)kc_f32; (void)vc_f32; }

    const int head_idx = blockIdx.x;
    const int c        = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31
    const int d0       = lane * 8;
    const bool is_q    = (head_idx < nH);
    const int kvh      = head_idx - nH;

    const float* src_ptr = is_q
        ? (q + (static_cast<size_t>(c) * nH  + head_idx) * 256u + d0)
        : (k + (static_cast<size_t>(c) * nKV + kvh)      * 256u + d0);

    const float4 a = *reinterpret_cast<const float4*>(src_ptr + 0);
    const float4 b = *reinterpret_cast<const float4*>(src_ptr + 4);
    float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};

    // Zero-centered (1.0f + w) RMSNorm over D = 256
    const float* norm_w = is_q ? q_norm : k_norm;
    if (norm_w) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
        ss = warp_sum_32(ss);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
        const float4 wa = __ldg(reinterpret_cast<const float4*>(norm_w + d0 + 0));
        const float4 wb = __ldg(reinterpret_cast<const float4*>(norm_w + d0 + 4));
        const float vn0 = x[0] * inv; x[0] = fmaf(vn0, wa.x, vn0);
        const float vn1 = x[1] * inv; x[1] = fmaf(vn1, wa.y, vn1);
        const float vn2 = x[2] * inv; x[2] = fmaf(vn2, wa.z, vn2);
        const float vn3 = x[3] * inv; x[3] = fmaf(vn3, wa.w, vn3);
        const float vn4 = x[4] * inv; x[4] = fmaf(vn4, wb.x, vn4);
        const float vn5 = x[5] * inv; x[5] = fmaf(vn5, wb.y, vn5);
        const float vn6 = x[6] * inv; x[6] = fmaf(vn6, wb.z, vn6);
        const float vn7 = x[7] * inv; x[7] = fmaf(vn7, wb.w, vn7);
    }

    // Split-Half Partial RoPE on dims [0..63]: pair (j, j+32) == (lane, lane ^ 4)
    float partner[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        partner[i] = __shfl_xor_sync(0xffffffffu, x[i], 4);
    }
    if (lane < 8) {
        const int j0 = (lane & 3) * 8;
        const float* cs_c = cs + static_cast<size_t>(c) * 64u;
        const float4 ca = __ldg(reinterpret_cast<const float4*>(cs_c + j0 + 0));
        const float4 cb = __ldg(reinterpret_cast<const float4*>(cs_c + j0 + 4));
        const float4 sa = __ldg(reinterpret_cast<const float4*>(cs_c + 32 + j0 + 0));
        const float4 sb = __ldg(reinterpret_cast<const float4*>(cs_c + 32 + j0 + 4));
        const float cv[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
        const float sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
        if (lane < 4) {
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = fmaf(-partner[i], sv[i], x[i] * cv[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = fmaf(partner[i], sv[i], x[i] * cv[i]);
        }
    }

    if (is_q) {
        float* dst = q + (static_cast<size_t>(c) * nH + head_idx) * 256u + d0;
        *reinterpret_cast<float4*>(dst + 0) = make_float4(x[0], x[1], x[2], x[3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(x[4], x[5], x[6], x[7]);
        return;
    }

    // KV Write at slot = kvh * max_seq + (start_pos + c)
    const size_t slot = static_cast<size_t>(kvh) * static_cast<size_t>(max_seq) +
                        static_cast<size_t>(start_pos + c);
    const float* v_src = v + (static_cast<size_t>(c) * nKV + kvh) * 256u + d0;
    const float4 va = __ldg(reinterpret_cast<const float4*>(v_src + 0));
    const float4 vb = __ldg(reinterpret_cast<const float4*>(v_src + 4));

    if constexpr (!HYBRID) {
        float* k_dst = kc_f32 + slot * 256u + d0;
        float* v_dst = vc_f32 + slot * 256u + d0;
        *reinterpret_cast<float4*>(k_dst + 0) = make_float4(x[0], x[1], x[2], x[3]);
        *reinterpret_cast<float4*>(k_dst + 4) = make_float4(x[4], x[5], x[6], x[7]);
        *reinterpret_cast<float4*>(v_dst + 0) = va;
        *reinterpret_cast<float4*>(v_dst + 4) = vb;
    } else {
        const int blk = lane >> 2; // 0..7 (4 lanes = 32 dims per quantization block)

        // Quantize K: blk 0..1 (lane < 8) -> INT8; blk 2..7 (lane >= 8) -> INT4
        float k_amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) k_amax = fmaxf(k_amax, fabsf(x[i]));
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, 2));
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, 1));

        if (lane < 8) {
            const uint16_t sf16 = __half_as_ushort(__float2half_rn(k_amax / 127.0f));
            const float s   = __half2float(__ushort_as_half(sf16));
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            reinterpret_cast<uint2*>(kv.k_rot)[slot * 8u + lane] = pack_i8x8(x, inv);
            if ((lane & 3) == 0) kv.k_scales[slot * 8u + blk] = sf16;
        } else {
            const uint16_t sf16 = __half_as_ushort(__float2half_rn(k_amax / 7.0f));
            const float s   = __half2float(__ushort_as_half(sf16));
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            reinterpret_cast<uint32_t*>(kv.k_pass)[slot * 24u + (lane - 8)] = pack_i4x8(x, inv);
            if ((lane & 3) == 0) kv.k_scales[slot * 8u + blk] = sf16;
        }

        // Quantize V: all 8 blocks -> INT4
        const float vx[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
        float v_amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v_amax = fmaxf(v_amax, fabsf(vx[i]));
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, 2));
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, 1));

        const uint16_t vsf16 = __half_as_ushort(__float2half_rn(v_amax / 7.0f));
        const float vs   = __half2float(__ushort_as_half(vsf16));
        const float vinv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        reinterpret_cast<uint32_t*>(kv.v_data)[slot * 32u + lane] = pack_i4x8(vx, vinv);
        if ((lane & 3) == 0) kv.v_scales[slot * 8u + blk] = vsf16;
    }
}

// ============================================================================
// Coalesced KV-Slot Load & Dequantize (D = 256, lane owns dims lane*8 + 0..7)
// ============================================================================

__device__ __forceinline__ void unpack_i4x8_scaled(uint32_t w, float sc, float4& o0, float4& o1) {
    const float M = 8388616.0f; // 2^23 + 8
    o0.x = (__uint_as_float(((w >>  0) & 0xFu) | 0x4B000000u) - M) * sc;
    o0.y = (__uint_as_float(((w >>  4) & 0xFu) | 0x4B000000u) - M) * sc;
    o0.z = (__uint_as_float(((w >>  8) & 0xFu) | 0x4B000000u) - M) * sc;
    o0.w = (__uint_as_float(((w >> 12) & 0xFu) | 0x4B000000u) - M) * sc;
    o1.x = (__uint_as_float(((w >> 16) & 0xFu) | 0x4B000000u) - M) * sc;
    o1.y = (__uint_as_float(((w >> 20) & 0xFu) | 0x4B000000u) - M) * sc;
    o1.z = (__uint_as_float(((w >> 24) & 0xFu) | 0x4B000000u) - M) * sc;
    o1.w = (__uint_as_float(((w >> 28) & 0xFu) | 0x4B000000u) - M) * sc;
}

__device__ __forceinline__ void unpack_i8x8_scaled(uint2 u, float sc, float4& o0, float4& o1) {
    const uint32_t a = u.x ^ 0x80808080u;
    const uint32_t b = u.y ^ 0x80808080u;
    o0.x = (__uint_as_float((a & 0x000000FFu)        | 0x4B000000u) - 8388736.0f) * sc;
    o0.y = (__uint_as_float((a & 0x0000FF00u)        | 0x47000000u) -   32896.0f) * sc;
    o0.z = (__uint_as_float(((a >> 16) & 0xFFu)      | 0x4B000000u) - 8388736.0f) * sc;
    o0.w = (__uint_as_float((a >> 24)                | 0x4B000000u) - 8388736.0f) * sc;
    o1.x = (__uint_as_float((b & 0x000000FFu)        | 0x4B000000u) - 8388736.0f) * sc;
    o1.y = (__uint_as_float((b & 0x0000FF00u)        | 0x47000000u) -   32896.0f) * sc;
    o1.z = (__uint_as_float(((b >> 16) & 0xFFu)      | 0x4B000000u) - 8388736.0f) * sc;
    o1.w = (__uint_as_float((b >> 24)                | 0x4B000000u) - 8388736.0f) * sc;
}

template <bool HYBRID>
__device__ __forceinline__ void load_kv_slot_d256_f4(const HybridKvPointers& kv,
                                                     const float* __restrict__ kc_f32,
                                                     const float* __restrict__ vc_f32,
                                                     size_t slot,
                                                     int lane,
                                                     float4& k0, float4& k1,
                                                     float4& v0, float4& v1) {
    if constexpr (!HYBRID) {
        (void)kv;
        const float4* k4 = reinterpret_cast<const float4*>(kc_f32 + slot * 256u);
        const float4* v4 = reinterpret_cast<const float4*>(vc_f32 + slot * 256u);
        k0 = __ldg(&k4[lane * 2 + 0]);
        k1 = __ldg(&k4[lane * 2 + 1]);
        v0 = __ldg(&v4[lane * 2 + 0]);
        v1 = __ldg(&v4[lane * 2 + 1]);
    } else {
        (void)kc_f32; (void)vc_f32;
        const int blk = lane >> 2;
        const float k_sc = __half2float(__ushort_as_half(__ldg(&kv.k_scales[slot * 8u + blk])));
        const float v_sc = __half2float(__ushort_as_half(__ldg(&kv.v_scales[slot * 8u + blk])));
        if (lane < 8) {
            const uint2 kr = __ldg(&reinterpret_cast<const uint2*>(kv.k_rot)[slot * 8u + lane]);
            unpack_i8x8_scaled(kr, k_sc, k0, k1);
        } else {
            const uint32_t kp = __ldg(&reinterpret_cast<const uint32_t*>(kv.k_pass)[slot * 24u + (lane - 8)]);
            unpack_i4x8_scaled(kp, k_sc, k0, k1);
        }
        const uint32_t vp = __ldg(&reinterpret_cast<const uint32_t*>(kv.v_data)[slot * 32u + lane]);
        unpack_i4x8_scaled(vp, v_sc, v0, v1);
    }
}

// Base-2 Online-Softmax update over 8 accumulators using 2x float4 LDS.128 (0 bank conflicts!)
__device__ __forceinline__ void online_softmax_step_exp2_f4(
    float d, const float4& v0, const float4& v1, float& m, float& l, float o[8]) {
    if (d > m) {
        const float al = (m == -INFINITY) ? 0.0f : fast_exp2f(m - d);
        l = fmaf(l, al, 1.0f);
        m = d;
        o[0] = fmaf(o[0], al, v0.x); o[1] = fmaf(o[1], al, v0.y);
        o[2] = fmaf(o[2], al, v0.z); o[3] = fmaf(o[3], al, v0.w);
        o[4] = fmaf(o[4], al, v1.x); o[5] = fmaf(o[5], al, v1.y);
        o[6] = fmaf(o[6], al, v1.z); o[7] = fmaf(o[7], al, v1.w);
    } else {
        const float e = fast_exp2f(d - m);
        l += e;
        o[0] = fmaf(e, v0.x, o[0]); o[1] = fmaf(e, v0.y, o[1]);
        o[2] = fmaf(e, v0.z, o[2]); o[3] = fmaf(e, v0.w, o[3]);
        o[4] = fmaf(e, v1.x, o[4]); o[5] = fmaf(e, v1.y, o[5]);
        o[6] = fmaf(e, v1.z, o[6]); o[7] = fmaf(e, v1.w, o[7]);
    }
}

__device__ __forceinline__ void store_gated_out_d256(float* __restrict__ out,
                                                     const float* __restrict__ attn_gate,
                                                     size_t head_offset,
                                                     int lane,
                                                     float inv_l,
                                                     const float o[8]) {
    const int d0 = lane * 8;
    float r[8];
    if (attn_gate) {
        const float4 ga = __ldg(reinterpret_cast<const float4*>(attn_gate + head_offset + d0 + 0));
        const float4 gb = __ldg(reinterpret_cast<const float4*>(attn_gate + head_offset + d0 + 4));
        r[0] = o[0] * inv_l * sigmoid_f32(ga.x);
        r[1] = o[1] * inv_l * sigmoid_f32(ga.y);
        r[2] = o[2] * inv_l * sigmoid_f32(ga.z);
        r[3] = o[3] * inv_l * sigmoid_f32(ga.w);
        r[4] = o[4] * inv_l * sigmoid_f32(gb.x);
        r[5] = o[5] * inv_l * sigmoid_f32(gb.y);
        r[6] = o[6] * inv_l * sigmoid_f32(gb.z);
        r[7] = o[7] * inv_l * sigmoid_f32(gb.w);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = o[i] * inv_l;
    }
    float* dst = out + head_offset + d0;
    *reinterpret_cast<float4*>(dst + 0) = make_float4(r[0], r[1], r[2], r[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(r[4], r[5], r[6], r[7]);
}

// Exact IEEE-754 FP16->FP32 conversion (preserves subnormals, 0 B spill)
__device__ __forceinline__ float fast_fp16_scale_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void unpack_i4x8_raw(uint32_t w, float4& o0, float4& o1) {
    const float M = 8388616.0f; // 2^23 + 8
    const uint32_t lo = w & 0x0F0F0F0Fu;
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    o0.x = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7440)) - M;
    o0.y = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7440)) - M;
    o0.z = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7441)) - M;
    o0.w = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7441)) - M;
    o1.x = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7442)) - M;
    o1.y = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7442)) - M;
    o1.z = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7443)) - M;
    o1.w = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7443)) - M;
}

// Base-2 Online-Softmax update with factored v_sc + single-inst hardware ex2.approx.ftz.f32
// Caller initializes m = -1e30f (so fast_exp2f(m - d) == 0.0f on first token with 0 branches!)
__device__ __forceinline__ void online_softmax_step_exp2_f4_sc(
    float d, float v_sc, const float4& v0, const float4& v1, float& m, float& l, float o[8]) {
    if (d > m) {
        const float al = fast_exp2f(m - d);
        l = fmaf(l, al, 1.0f);
        m = d;
        o[0] = fmaf(o[0], al, v_sc * v0.x); o[1] = fmaf(o[1], al, v_sc * v0.y);
        o[2] = fmaf(o[2], al, v_sc * v0.z); o[3] = fmaf(o[3], al, v_sc * v0.w);
        o[4] = fmaf(o[4], al, v_sc * v1.x); o[5] = fmaf(o[5], al, v_sc * v1.y);
        o[6] = fmaf(o[6], al, v_sc * v1.z); o[7] = fmaf(o[7], al, v_sc * v1.w);
    } else {
        const float bt = fast_exp2f(d - m);
        l += bt;
        const float e = bt * v_sc;
        o[0] = fmaf(e, v0.x, o[0]); o[1] = fmaf(e, v0.y, o[1]);
        o[2] = fmaf(e, v0.z, o[2]); o[3] = fmaf(e, v0.w, o[3]);
        o[4] = fmaf(e, v1.x, o[4]); o[5] = fmaf(e, v1.y, o[5]);
        o[6] = fmaf(e, v1.z, o[6]); o[7] = fmaf(e, v1.w, o[7]);
    }
}

__device__ __forceinline__ void warp_sum4_32(float& a, float& b, float& c, float& d) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
        c += __shfl_xor_sync(0xffffffffu, c, o);
        d += __shfl_xor_sync(0xffffffffu, d, o);
    }
}

// 3a. GQA-4:1 Software-Pipelined Zero-Smem-Loop Flash-Decode (B = 1, D = 256, Split-K)
//     grid = dim3(nKV, num_splits), block = 128 (4 warps stride t += 4 with 0 barriers/0 Smem in loop!)
//     Overlaps LDG(V_cur) + LDG(K_next) with dot(Q, K_cur) + warp_sum4 + online_softmax(V_cur).
template <bool HYBRID>
__global__ void __launch_bounds__(128, 4)
k_attention_decode_d256(const float* __restrict__ q,
                        HybridKvPointers kv,
                        const float* __restrict__ kc_f32,
                        const float* __restrict__ vc_f32,
                        const float* __restrict__ attn_gate,
                        float* __restrict__ out,
                        float* __restrict__ part_o,
                        float* __restrict__ part_m,
                        float* __restrict__ part_l,
                        int len,
                        int max_seq,
                        int num_splits) {
    constexpr float kScaleLog2 = 0.09016844005556021f; // (1 / sqrt(256)) * log2(e)

    __shared__ float4 sm_o[4][2][32]; // 4096 B (epilogue warp merge only)
    __shared__ float  sm_m[4];
    __shared__ float  sm_l[4];

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int h0   = kvh * 4;

    float q_r[4][8];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4* q4 = reinterpret_cast<const float4*>(q + static_cast<size_t>(h0 + g) * 256u);
        const float4 qa = __ldg(&q4[lane * 2 + 0]);
        const float4 qb = __ldg(&q4[lane * 2 + 1]);
        if constexpr (HYBRID) {
            if (lane < 8) {
                q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.y * kScaleLog2;
                q_r[g][2] = qa.z * kScaleLog2; q_r[g][3] = qa.w * kScaleLog2;
                q_r[g][4] = qb.x * kScaleLog2; q_r[g][5] = qb.y * kScaleLog2;
                q_r[g][6] = qb.z * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
            } else {
                // Reorder even/odd dims (0,2,4,6 | 1,3,5,7) to match branchless unified i8/i4 unpack!
                q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.z * kScaleLog2;
                q_r[g][2] = qb.x * kScaleLog2; q_r[g][3] = qb.z * kScaleLog2;
                q_r[g][4] = qa.y * kScaleLog2; q_r[g][5] = qa.w * kScaleLog2;
                q_r[g][6] = qb.y * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
            }
        } else {
            q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.y * kScaleLog2;
            q_r[g][2] = qa.z * kScaleLog2; q_r[g][3] = qa.w * kScaleLog2;
            q_r[g][4] = qb.x * kScaleLog2; q_r[g][5] = qb.y * kScaleLog2;
            q_r[g][6] = qb.z * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
        }
    }

    float o[4][8];
    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    }

    const int chunk = (len + num_splits - 1) / num_splits;
    const int t_beg = sp * chunk;
    const int t_end = min(len, t_beg + chunk);
    const size_t kvh_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_seq);

    int t = t_beg + warp;
    if (t < t_end) {
        if constexpr (HYBRID) {
            const int blk = lane >> 2;
            const bool is_rot = (lane < 8);
            const float k_bias = is_rot ? 8388736.0f : 8388616.0f;

            const size_t slot0 = kvh_base + static_cast<size_t>(t);
            const uint16_t* p_ksc = kv.k_scales + slot0 * 8u + blk;
            const uint16_t* p_vsc = kv.v_scales + slot0 * 8u + blk;
            const uint32_t* p_v   = reinterpret_cast<const uint32_t*>(kv.v_data) + slot0 * 32u + lane;
            const uint2*    p_kr  = reinterpret_cast<const uint2*>(kv.k_rot) + slot0 * 8u + lane;
            const uint32_t* p_kp  = reinterpret_cast<const uint32_t*>(kv.k_pass) + slot0 * 24u + (lane - 8);

            uint16_t ksc_h = __ldg(p_ksc);
            uint32_t k_lo = 0u, k_hi = 0u;
            if (is_rot) { const uint2 u = __ldg(p_kr); k_lo = u.x; k_hi = u.y; }
            else        { k_lo = __ldg(p_kp); }
            uint16_t vsc_h = __ldg(p_vsc);
            uint32_t vp_w  = __ldg(p_v);

            auto process_cur = [&](uint16_t ksc, uint32_t klo, uint32_t khi, uint16_t vsc, uint32_t vpw) {
                // Zero-divergence unified K unpack across all 32 lanes (i8 for lane<8, i4 for lane>=8)!
                const float k_sc = fast_fp16_scale_to_f32(ksc);
                const uint32_t ka_u = is_rot ? (klo ^ 0x80808080u) : (klo & 0x0F0F0F0Fu);
                const uint32_t kb_u = is_rot ? (khi ^ 0x80808080u) : ((klo >> 4) & 0x0F0F0F0Fu);
                float4 ka, kb;
                ka.x = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7440)) - k_bias;
                ka.y = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7441)) - k_bias;
                ka.z = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7442)) - k_bias;
                ka.w = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7443)) - k_bias;
                kb.x = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7440)) - k_bias;
                kb.y = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7441)) - k_bias;
                kb.z = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7442)) - k_bias;
                kb.w = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7443)) - k_bias;

                float d0 = fmaf(q_r[0][0], ka.x, fmaf(q_r[0][1], ka.y, fmaf(q_r[0][2], ka.z, q_r[0][3] * ka.w)));
                d0 = fmaf(q_r[0][4], kb.x, fmaf(q_r[0][5], kb.y, fmaf(q_r[0][6], kb.z, fmaf(q_r[0][7], kb.w, d0)))) * k_sc;
                float d1 = fmaf(q_r[1][0], ka.x, fmaf(q_r[1][1], ka.y, fmaf(q_r[1][2], ka.z, q_r[1][3] * ka.w)));
                d1 = fmaf(q_r[1][4], kb.x, fmaf(q_r[1][5], kb.y, fmaf(q_r[1][6], kb.z, fmaf(q_r[1][7], kb.w, d1)))) * k_sc;
                float d2 = fmaf(q_r[2][0], ka.x, fmaf(q_r[2][1], ka.y, fmaf(q_r[2][2], ka.z, q_r[2][3] * ka.w)));
                d2 = fmaf(q_r[2][4], kb.x, fmaf(q_r[2][5], kb.y, fmaf(q_r[2][6], kb.z, fmaf(q_r[2][7], kb.w, d2)))) * k_sc;
                float d3 = fmaf(q_r[3][0], ka.x, fmaf(q_r[3][1], ka.y, fmaf(q_r[3][2], ka.z, q_r[3][3] * ka.w)));
                d3 = fmaf(q_r[3][4], kb.x, fmaf(q_r[3][5], kb.y, fmaf(q_r[3][6], kb.z, fmaf(q_r[3][7], kb.w, d3)))) * k_sc;
                warp_sum4_32(d0, d1, d2, d3);

                const float v_sc = fast_fp16_scale_to_f32(vsc);
                float4 va, vb;
                unpack_i4x8_raw(vpw, va, vb);
                online_softmax_step_exp2_f4_sc(d0, v_sc, va, vb, m[0], l[0], o[0]);
                online_softmax_step_exp2_f4_sc(d1, v_sc, va, vb, m[1], l[1], o[1]);
                online_softmax_step_exp2_f4_sc(d2, v_sc, va, vb, m[2], l[2], o[2]);
                online_softmax_step_exp2_f4_sc(d3, v_sc, va, vb, m[3], l[3], o[3]);
            };

            // Branch-free, 64-bit-mul-free pointer-increment prefetch loop
            for (; t + 4 < t_end; t += 4) {
                p_ksc += 32; p_vsc += 32; p_v += 128; p_kr += 32; p_kp += 96;
                const uint16_t ksc_n = __ldg(p_ksc);
                uint32_t klo_n = 0u, khi_n = 0u;
                if (is_rot) { const uint2 u = __ldg(p_kr); klo_n = u.x; khi_n = u.y; }
                else        { klo_n = __ldg(p_kp); }
                const uint16_t vsc_n = __ldg(p_vsc);
                const uint32_t vp_n  = __ldg(p_v);

                process_cur(ksc_h, k_lo, k_hi, vsc_h, vp_w);

                ksc_h = ksc_n; k_lo = klo_n; k_hi = khi_n;
                vsc_h = vsc_n; vp_w = vp_n;
            }
            process_cur(ksc_h, k_lo, k_hi, vsc_h, vp_w);
        } else {
            for (; t < t_end; t += 4) {
                const size_t slot = kvh_base + static_cast<size_t>(t);
                const float4* k4 = reinterpret_cast<const float4*>(kc_f32 + slot * 256u);
                const float4* v4 = reinterpret_cast<const float4*>(vc_f32 + slot * 256u);
                const float4 ka = __ldg(&k4[lane * 2 + 0]);
                const float4 kb = __ldg(&k4[lane * 2 + 1]);
                const float4 va = __ldg(&v4[lane * 2 + 0]);
                const float4 vb = __ldg(&v4[lane * 2 + 1]);

                float d0 = fmaf(q_r[0][0], ka.x, fmaf(q_r[0][1], ka.y, fmaf(q_r[0][2], ka.z, q_r[0][3] * ka.w)));
                d0 = fmaf(q_r[0][4], kb.x, fmaf(q_r[0][5], kb.y, fmaf(q_r[0][6], kb.z, fmaf(q_r[0][7], kb.w, d0))));
                float d1 = fmaf(q_r[1][0], ka.x, fmaf(q_r[1][1], ka.y, fmaf(q_r[1][2], ka.z, q_r[1][3] * ka.w)));
                d1 = fmaf(q_r[1][4], kb.x, fmaf(q_r[1][5], kb.y, fmaf(q_r[1][6], kb.z, fmaf(q_r[1][7], kb.w, d1))));
                float d2 = fmaf(q_r[2][0], ka.x, fmaf(q_r[2][1], ka.y, fmaf(q_r[2][2], ka.z, q_r[2][3] * ka.w)));
                d2 = fmaf(q_r[2][4], kb.x, fmaf(q_r[2][5], kb.y, fmaf(q_r[2][6], kb.z, fmaf(q_r[2][7], kb.w, d2))));
                float d3 = fmaf(q_r[3][0], ka.x, fmaf(q_r[3][1], ka.y, fmaf(q_r[3][2], ka.z, q_r[3][3] * ka.w)));
                d3 = fmaf(q_r[3][4], kb.x, fmaf(q_r[3][5], kb.y, fmaf(q_r[3][6], kb.z, fmaf(q_r[3][7], kb.w, d3))));
                warp_sum4_32(d0, d1, d2, d3);

                online_softmax_step_exp2_f4_sc(d0, 1.0f, va, vb, m[0], l[0], o[0]);
                online_softmax_step_exp2_f4_sc(d1, 1.0f, va, vb, m[1], l[1], o[1]);
                online_softmax_step_exp2_f4_sc(d2, 1.0f, va, vb, m[2], l[2], o[2]);
                online_softmax_step_exp2_f4_sc(d3, 1.0f, va, vb, m[3], l[3], o[3]);
            }
        }
    }

    // Merge 4 warps sequentially for g = 0..3 (reusing 4 KiB Smem)
    for (int g = 0; g < 4; ++g) {
        sm_o[warp][0][lane] = make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
        sm_o[warp][1][lane] = make_float4(o[g][4], o[g][5], o[g][6], o[g][7]);
        if (lane == 0) {
            sm_m[warp] = m[g];
            sm_l[warp] = l[g];
        }
        __syncthreads();

        if (warp == 0) {
            const int h = h0 + g;
            const float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float om[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float l_tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float lw_i = sm_l[w];
                if (lw_i > 0.0f) {
                    const float sc = exp2f(sm_m[w] - m_max);
                    l_tot = fmaf(lw_i, sc, l_tot);
                    const float4 pa = sm_o[w][0][lane];
                    const float4 pb = sm_o[w][1][lane];
                    om[0] = fmaf(pa.x, sc, om[0]); om[1] = fmaf(pa.y, sc, om[1]);
                    om[2] = fmaf(pa.z, sc, om[2]); om[3] = fmaf(pa.w, sc, om[3]);
                    om[4] = fmaf(pb.x, sc, om[4]); om[5] = fmaf(pb.y, sc, om[5]);
                    om[6] = fmaf(pb.z, sc, om[6]); om[7] = fmaf(pb.w, sc, om[7]);
                }
            }
            if (num_splits == 1) {
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                store_gated_out_d256(out, attn_gate, static_cast<size_t>(h) * 256u, lane, inv_l, om);
            } else {
                const size_t p_idx = static_cast<size_t>(h) * static_cast<size_t>(num_splits) + sp;
                float* po_dst = part_o + p_idx * 256u + lane * 8;
                *reinterpret_cast<float4*>(po_dst + 0) = make_float4(om[0], om[1], om[2], om[3]);
                *reinterpret_cast<float4*>(po_dst + 4) = make_float4(om[4], om[5], om[6], om[7]);
                if (lane == 0) {
                    part_m[p_idx] = m_max;
                    part_l[p_idx] = l_tot;
                }
            }
        }
        __syncthreads();
    }
}

// 3b. Split-K Combine + Elementwise Sigmoid Gate (shared by Decode B=1 and Verify B=2..4)
//     grid = dim3(nH, B), block = 32
__global__ void __launch_bounds__(32)
k_attention_combine_d256(const float* __restrict__ part_o,
                         const float* __restrict__ part_m,
                         const float* __restrict__ part_l,
                         const float* __restrict__ attn_gate,
                         float* __restrict__ out,
                         int nH,
                         int num_splits) {
    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const size_t bh = static_cast<size_t>(b) * static_cast<size_t>(nH) + static_cast<size_t>(h);
    const size_t base_sp = bh * static_cast<size_t>(num_splits);

    float m_max = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ms = __ldg(&part_m[base_sp + sp]);
        m_max = fmaxf(m_max, ms);
    }

    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float l_tot = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = __ldg(&part_l[base_sp + sp]);
        if (ls > 0.0f) {
            const float ms = __ldg(&part_m[base_sp + sp]);
            const float w  = exp2f(ms - m_max);
            l_tot = fmaf(ls, w, l_tot);
            const float4* po4 = reinterpret_cast<const float4*>(part_o + (base_sp + sp) * 256u);
            const float4 pa = __ldg(&po4[lane * 2 + 0]);
            const float4 pb = __ldg(&po4[lane * 2 + 1]);
            o[0] = fmaf(pa.x, w, o[0]);
            o[1] = fmaf(pa.y, w, o[1]);
            o[2] = fmaf(pa.z, w, o[2]);
            o[3] = fmaf(pa.w, w, o[3]);
            o[4] = fmaf(pb.x, w, o[4]);
            o[5] = fmaf(pb.y, w, o[5]);
            o[6] = fmaf(pb.z, w, o[6]);
            o[7] = fmaf(pb.w, w, o[7]);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    store_gated_out_d256(out, attn_gate, bh * 256u, lane, inv_l, o);
}

// Fast branchless unified KV-slot load for GQA-4:1 Verify & Prefill (D=256).
// When HYBRID==true, lane>=8 stores K in even/odd order (0,2,4,6 | 1,3,5,7),
// matching the reordered q_r[g][0..7] layout in k_attention_decode/verify/prefill.
template <bool HYBRID>
__device__ __forceinline__ void load_kv_slot_d256_fast(const HybridKvPointers& kv,
                                                       const float* __restrict__ kc_f32,
                                                       const float* __restrict__ vc_f32,
                                                       size_t slot,
                                                       int lane,
                                                       float4& k0, float4& k1,
                                                       float4& v0, float4& v1) {
    if constexpr (!HYBRID) {
        (void)kv;
        const float4* k4 = reinterpret_cast<const float4*>(kc_f32 + slot * 256u);
        const float4* v4 = reinterpret_cast<const float4*>(vc_f32 + slot * 256u);
        k0 = __ldg(&k4[lane * 2 + 0]);
        k1 = __ldg(&k4[lane * 2 + 1]);
        v0 = __ldg(&v4[lane * 2 + 0]);
        v1 = __ldg(&v4[lane * 2 + 1]);
    } else {
        (void)kc_f32; (void)vc_f32;
        const int blk = lane >> 2;
        const bool is_rot = (lane < 8);
        const float k_bias0 = is_rot ? 8388736.0f : 8388616.0f;
        const float k_bias1 = is_rot ?   32896.0f :   32776.0f;
        const float k_sc = fast_fp16_scale_to_f32(__ldg(&kv.k_scales[slot * 8u + blk]));
        const float v_sc = fast_fp16_scale_to_f32(__ldg(&kv.v_scales[slot * 8u + blk]));
        uint32_t k_lo = 0u, k_hi = 0u;
        if (is_rot) {
            const uint2 u = __ldg(&reinterpret_cast<const uint2*>(kv.k_rot)[slot * 8u + lane]);
            k_lo = u.x; k_hi = u.y;
        } else {
            k_lo = __ldg(&reinterpret_cast<const uint32_t*>(kv.k_pass)[slot * 24u + (lane - 8)]);
        }
        const uint32_t vpw = __ldg(&reinterpret_cast<const uint32_t*>(kv.v_data)[slot * 32u + lane]);
        const uint32_t ka_u = is_rot ? (k_lo ^ 0x80808080u) : (k_lo & 0x0F0F0F0Fu);
        const uint32_t kb_u = is_rot ? (k_hi ^ 0x80808080u) : ((k_lo >> 4) & 0x0F0F0F0Fu);
        k0.x = (__uint_as_float((ka_u & 0x000000FFu)        | 0x4B000000u) - k_bias0) * k_sc;
        k0.y = (__uint_as_float((ka_u & 0x0000FF00u)        | 0x47000000u) - k_bias1) * k_sc;
        k0.z = (__uint_as_float(((ka_u >> 16) & 0xFFu)      | 0x4B000000u) - k_bias0) * k_sc;
        k0.w = (__uint_as_float((ka_u >> 24)                | 0x4B000000u) - k_bias0) * k_sc;
        k1.x = (__uint_as_float((kb_u & 0x000000FFu)        | 0x4B000000u) - k_bias0) * k_sc;
        k1.y = (__uint_as_float((kb_u & 0x0000FF00u)        | 0x47000000u) - k_bias1) * k_sc;
        k1.z = (__uint_as_float(((kb_u >> 16) & 0xFFu)      | 0x4B000000u) - k_bias0) * k_sc;
        k1.w = (__uint_as_float((kb_u >> 24)                | 0x4B000000u) - k_bias0) * k_sc;
        float4 va, vb;
        unpack_i4x8_raw(vpw, va, vb);
        v0 = make_float4(va.x * v_sc, va.y * v_sc, va.z * v_sc, va.w * v_sc);
        v1 = make_float4(vb.x * v_sc, vb.y * v_sc, vb.z * v_sc, vb.w * v_sc);
    }
}

__device__ __forceinline__ void online_softmax_step_exp2_f4_fast(
    float d, const float4& v0, const float4& v1, float& m, float& l, float o[8]) {
    if (d > m) {
        const float al = fast_exp2f(m - d);
        l = fmaf(l, al, 1.0f);
        m = d;
        o[0] = fmaf(o[0], al, v0.x); o[1] = fmaf(o[1], al, v0.y);
        o[2] = fmaf(o[2], al, v0.z); o[3] = fmaf(o[3], al, v0.w);
        o[4] = fmaf(o[4], al, v1.x); o[5] = fmaf(o[5], al, v1.y);
        o[6] = fmaf(o[6], al, v1.z); o[7] = fmaf(o[7], al, v1.w);
    } else {
        const float e = fast_exp2f(d - m);
        l += e;
        o[0] = fmaf(e, v0.x, o[0]); o[1] = fmaf(e, v0.y, o[1]);
        o[2] = fmaf(e, v0.z, o[2]); o[3] = fmaf(e, v0.w, o[3]);
        o[4] = fmaf(e, v1.x, o[4]); o[5] = fmaf(e, v1.y, o[5]);
        o[6] = fmaf(e, v1.z, o[6]); o[7] = fmaf(e, v1.w, o[7]);
    }
}

// 4. GQA-4:1 SpecDec Verify Attention (B in {2, 3, 4}, D = 256, Split-K Zero-Smem-Loop + L2 KV Sharing)
//    grid = dim3(B, nKV, num_splits), block = 128 (4 warps stride t += 4 with 0 barriers/0 Smem in loop!)
//    All B blocks for the same (kvh, sp) launch concurrently and share the KV chunk in the 2 MiB L2 cache!
template <bool HYBRID, int B>
__global__ void __launch_bounds__(128, 4)
k_attention_verify_d256(const float* __restrict__ q,
                        HybridKvPointers kv,
                        const float* __restrict__ kc_f32,
                        const float* __restrict__ vc_f32,
                        const float* __restrict__ attn_gate,
                        float* __restrict__ out,
                        float* __restrict__ part_o,
                        float* __restrict__ part_m,
                        float* __restrict__ part_l,
                        int start_pos,
                        int max_seq,
                        int nH,
                        int num_splits) {
    constexpr float kScaleLog2 = 0.09016844005556021f; // (1 / sqrt(256)) * log2(e)

    __shared__ float4 sm_o[4][2][32]; // 4096 B (epilogue warp merge only)
    __shared__ float  sm_m[4];
    __shared__ float  sm_l[4];

    const int b    = blockIdx.x;       // 0 .. B - 1
    const int kvh  = blockIdx.y;       // 0 .. nKV - 1
    const int sp   = blockIdx.z;       // 0 .. num_splits - 1
    const int warp = threadIdx.x >> 5; // 0 .. 3
    const int lane = threadIdx.x & 31;
    const int h0   = kvh * 4;
    const size_t b_base = static_cast<size_t>(b) * static_cast<size_t>(nH) + static_cast<size_t>(h0);

    float q_r[4][8];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4* q4 = reinterpret_cast<const float4*>(q + (b_base + static_cast<size_t>(g)) * 256u);
        const float4 qa  = __ldg(&q4[lane * 2 + 0]);
        const float4 qb  = __ldg(&q4[lane * 2 + 1]);
        if constexpr (HYBRID) {
            if (lane < 8) {
                q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.y * kScaleLog2;
                q_r[g][2] = qa.z * kScaleLog2; q_r[g][3] = qa.w * kScaleLog2;
                q_r[g][4] = qb.x * kScaleLog2; q_r[g][5] = qb.y * kScaleLog2;
                q_r[g][6] = qb.z * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
            } else {
                q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.z * kScaleLog2;
                q_r[g][2] = qb.x * kScaleLog2; q_r[g][3] = qb.z * kScaleLog2;
                q_r[g][4] = qa.y * kScaleLog2; q_r[g][5] = qa.w * kScaleLog2;
                q_r[g][6] = qb.y * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
            }
        } else {
            q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.y * kScaleLog2;
            q_r[g][2] = qa.z * kScaleLog2; q_r[g][3] = qa.w * kScaleLog2;
            q_r[g][4] = qb.x * kScaleLog2; q_r[g][5] = qb.y * kScaleLog2;
            q_r[g][6] = qb.z * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
        }
    }

    float o[4][8];
    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    }

    const int len_max = start_pos + B;
    const int len_b   = start_pos + b + 1;
    const int chunk   = (len_max + num_splits - 1) / num_splits;
    const int t_beg   = sp * chunk;
    const int t_end   = min(len_b, t_beg + chunk);
    const size_t kvh_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_seq);

    int t = t_beg + warp;
    if (t < t_end) {
        if constexpr (HYBRID) {
            const int blk = lane >> 2;
            const bool is_rot = (lane < 8);
            const float k_bias = is_rot ? 8388736.0f : 8388616.0f;

            const size_t slot0 = kvh_base + static_cast<size_t>(t);
            const uint16_t* p_ksc = kv.k_scales + slot0 * 8u + blk;
            const uint16_t* p_vsc = kv.v_scales + slot0 * 8u + blk;
            const uint32_t* p_v   = reinterpret_cast<const uint32_t*>(kv.v_data) + slot0 * 32u + lane;
            const uint2*    p_kr  = reinterpret_cast<const uint2*>(kv.k_rot) + slot0 * 8u + lane;
            const uint32_t* p_kp  = reinterpret_cast<const uint32_t*>(kv.k_pass) + slot0 * 24u + (lane - 8);

            uint16_t ksc_h = __ldg(p_ksc);
            uint32_t k_lo = 0u, k_hi = 0u;
            if (is_rot) { const uint2 u = __ldg(p_kr); k_lo = u.x; k_hi = u.y; }
            else        { k_lo = __ldg(p_kp); }
            uint16_t vsc_h = __ldg(p_vsc);
            uint32_t vp_w  = __ldg(p_v);

            auto process_cur = [&](uint16_t ksc, uint32_t klo, uint32_t khi, uint16_t vsc, uint32_t vpw) {
                const float k_sc = fast_fp16_scale_to_f32(ksc);
                const uint32_t ka_u = is_rot ? (klo ^ 0x80808080u) : (klo & 0x0F0F0F0Fu);
                const uint32_t kb_u = is_rot ? (khi ^ 0x80808080u) : ((klo >> 4) & 0x0F0F0F0Fu);
                float4 ka, kb;
                ka.x = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7440)) - k_bias;
                ka.y = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7441)) - k_bias;
                ka.z = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7442)) - k_bias;
                ka.w = __uint_as_float(__byte_perm(ka_u, 0x4B000000u, 0x7443)) - k_bias;
                kb.x = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7440)) - k_bias;
                kb.y = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7441)) - k_bias;
                kb.z = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7442)) - k_bias;
                kb.w = __uint_as_float(__byte_perm(kb_u, 0x4B000000u, 0x7443)) - k_bias;

                float d0 = fmaf(q_r[0][0], ka.x, fmaf(q_r[0][1], ka.y, fmaf(q_r[0][2], ka.z, q_r[0][3] * ka.w)));
                d0 = fmaf(q_r[0][4], kb.x, fmaf(q_r[0][5], kb.y, fmaf(q_r[0][6], kb.z, fmaf(q_r[0][7], kb.w, d0)))) * k_sc;
                float d1 = fmaf(q_r[1][0], ka.x, fmaf(q_r[1][1], ka.y, fmaf(q_r[1][2], ka.z, q_r[1][3] * ka.w)));
                d1 = fmaf(q_r[1][4], kb.x, fmaf(q_r[1][5], kb.y, fmaf(q_r[1][6], kb.z, fmaf(q_r[1][7], kb.w, d1)))) * k_sc;
                float d2 = fmaf(q_r[2][0], ka.x, fmaf(q_r[2][1], ka.y, fmaf(q_r[2][2], ka.z, q_r[2][3] * ka.w)));
                d2 = fmaf(q_r[2][4], kb.x, fmaf(q_r[2][5], kb.y, fmaf(q_r[2][6], kb.z, fmaf(q_r[2][7], kb.w, d2)))) * k_sc;
                float d3 = fmaf(q_r[3][0], ka.x, fmaf(q_r[3][1], ka.y, fmaf(q_r[3][2], ka.z, q_r[3][3] * ka.w)));
                d3 = fmaf(q_r[3][4], kb.x, fmaf(q_r[3][5], kb.y, fmaf(q_r[3][6], kb.z, fmaf(q_r[3][7], kb.w, d3)))) * k_sc;
                warp_sum4_32(d0, d1, d2, d3);

                const float v_sc = fast_fp16_scale_to_f32(vsc);
                float4 va, vb;
                unpack_i4x8_raw(vpw, va, vb);
                online_softmax_step_exp2_f4_sc(d0, v_sc, va, vb, m[0], l[0], o[0]);
                online_softmax_step_exp2_f4_sc(d1, v_sc, va, vb, m[1], l[1], o[1]);
                online_softmax_step_exp2_f4_sc(d2, v_sc, va, vb, m[2], l[2], o[2]);
                online_softmax_step_exp2_f4_sc(d3, v_sc, va, vb, m[3], l[3], o[3]);
            };

            for (; t + 4 < t_end; t += 4) {
                p_ksc += 32; p_vsc += 32; p_v += 128; p_kr += 32; p_kp += 96;
                const uint16_t ksc_n = __ldg(p_ksc);
                uint32_t klo_n = 0u, khi_n = 0u;
                if (is_rot) { const uint2 u = __ldg(p_kr); klo_n = u.x; khi_n = u.y; }
                else        { klo_n = __ldg(p_kp); }
                const uint16_t vsc_n = __ldg(p_vsc);
                const uint32_t vp_n  = __ldg(p_v);

                process_cur(ksc_h, k_lo, k_hi, vsc_h, vp_w);

                ksc_h = ksc_n; k_lo = klo_n; k_hi = khi_n;
                vsc_h = vsc_n; vp_w = vp_n;
            }
            process_cur(ksc_h, k_lo, k_hi, vsc_h, vp_w);
        } else {
            for (; t < t_end; t += 4) {
                const size_t slot = kvh_base + static_cast<size_t>(t);
                const float4* k4 = reinterpret_cast<const float4*>(kc_f32 + slot * 256u);
                const float4* v4 = reinterpret_cast<const float4*>(vc_f32 + slot * 256u);
                const float4 ka = __ldg(&k4[lane * 2 + 0]);
                const float4 kb = __ldg(&k4[lane * 2 + 1]);
                const float4 va = __ldg(&v4[lane * 2 + 0]);
                const float4 vb = __ldg(&v4[lane * 2 + 1]);

                float d0 = fmaf(q_r[0][0], ka.x, fmaf(q_r[0][1], ka.y, fmaf(q_r[0][2], ka.z, q_r[0][3] * ka.w)));
                d0 = fmaf(q_r[0][4], kb.x, fmaf(q_r[0][5], kb.y, fmaf(q_r[0][6], kb.z, fmaf(q_r[0][7], kb.w, d0))));
                float d1 = fmaf(q_r[1][0], ka.x, fmaf(q_r[1][1], ka.y, fmaf(q_r[1][2], ka.z, q_r[1][3] * ka.w)));
                d1 = fmaf(q_r[1][4], kb.x, fmaf(q_r[1][5], kb.y, fmaf(q_r[1][6], kb.z, fmaf(q_r[1][7], kb.w, d1))));
                float d2 = fmaf(q_r[2][0], ka.x, fmaf(q_r[2][1], ka.y, fmaf(q_r[2][2], ka.z, q_r[2][3] * ka.w)));
                d2 = fmaf(q_r[2][4], kb.x, fmaf(q_r[2][5], kb.y, fmaf(q_r[2][6], kb.z, fmaf(q_r[2][7], kb.w, d2))));
                float d3 = fmaf(q_r[3][0], ka.x, fmaf(q_r[3][1], ka.y, fmaf(q_r[3][2], ka.z, q_r[3][3] * ka.w)));
                d3 = fmaf(q_r[3][4], kb.x, fmaf(q_r[3][5], kb.y, fmaf(q_r[3][6], kb.z, fmaf(q_r[3][7], kb.w, d3))));
                warp_sum4_32(d0, d1, d2, d3);

                online_softmax_step_exp2_f4_sc(d0, 1.0f, va, vb, m[0], l[0], o[0]);
                online_softmax_step_exp2_f4_sc(d1, 1.0f, va, vb, m[1], l[1], o[1]);
                online_softmax_step_exp2_f4_sc(d2, 1.0f, va, vb, m[2], l[2], o[2]);
                online_softmax_step_exp2_f4_sc(d3, 1.0f, va, vb, m[3], l[3], o[3]);
            }
        }
    }

    // Merge 4 warps sequentially for g = 0..3
    for (int g = 0; g < 4; ++g) {
        sm_o[warp][0][lane] = make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
        sm_o[warp][1][lane] = make_float4(o[g][4], o[g][5], o[g][6], o[g][7]);
        if (lane == 0) {
            sm_m[warp] = m[g];
            sm_l[warp] = l[g];
        }
        __syncthreads();

        if (warp == 0) {
            const size_t bh = b_base + static_cast<size_t>(g);
            const float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float om[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float l_tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float lw_i = sm_l[w];
                if (lw_i > 0.0f) {
                    const float sc = exp2f(sm_m[w] - m_max);
                    l_tot = fmaf(lw_i, sc, l_tot);
                    const float4 pa = sm_o[w][0][lane];
                    const float4 pb = sm_o[w][1][lane];
                    om[0] = fmaf(pa.x, sc, om[0]); om[1] = fmaf(pa.y, sc, om[1]);
                    om[2] = fmaf(pa.z, sc, om[2]); om[3] = fmaf(pa.w, sc, om[3]);
                    om[4] = fmaf(pb.x, sc, om[4]); om[5] = fmaf(pb.y, sc, om[5]);
                    om[6] = fmaf(pb.z, sc, om[6]); om[7] = fmaf(pb.w, sc, om[7]);
                }
            }
            if (num_splits == 1) {
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                store_gated_out_d256(out, attn_gate, bh * 256u, lane, inv_l, om);
            } else {
                const size_t p_idx = bh * static_cast<size_t>(num_splits) + sp;
                float* po_dst = part_o + p_idx * 256u + lane * 8;
                *reinterpret_cast<float4*>(po_dst + 0) = make_float4(om[0], om[1], om[2], om[3]);
                *reinterpret_cast<float4*>(po_dst + 4) = make_float4(om[4], om[5], om[6], om[7]);
                if (lane == 0) {
                    part_m[p_idx] = m_max;
                    part_l[p_idx] = l_tot;
                }
            }
        }
        __syncthreads();
    }
}

// 5. GQA-4:1 Causal Online-Softmax Flash-Prefill (C queries starting at start_pos, D = 256)
//    grid = dim3(nKV, (C + 7) / 8), block = 256 (8 warps = 8 queries x 4 GQA heads/warp in regs!)
//    Smem = Ks[8][2][32] + Vs[8][2][32] = 16 KiB (>= 2 CTAs/SMM, 0 B spill)
template <bool HYBRID>
__global__ void __launch_bounds__(256, 2)
k_attention_prefill_d256(const float* __restrict__ q,
                         HybridKvPointers kv,
                         const float* __restrict__ kc_f32,
                         const float* __restrict__ vc_f32,
                         const float* __restrict__ attn_gate,
                         float* __restrict__ out,
                         int start_pos,
                         int C,
                         int max_seq,
                         int nH) {
    constexpr float kScaleLog2 = 0.09016844005556021f; // (1 / sqrt(256)) * log2(e)

    __shared__ float4 Ks[8][2][32];
    __shared__ float4 Vs[8][2][32];

    const int c_base  = blockIdx.x * 8;
    const int kvh     = blockIdx.y;
    const int warp    = threadIdx.x >> 5; // 0..7 -> query index within tile
    const int lane    = threadIdx.x & 31;
    const int c       = c_base + warp;
    const int h0      = kvh * 4;
    const bool active = (c < C);
    const size_t c_base_h = static_cast<size_t>(c) * static_cast<size_t>(nH) + static_cast<size_t>(h0);

    float q_r[4][8];
    if (active) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4* q4 = reinterpret_cast<const float4*>(q + (c_base_h + static_cast<size_t>(g)) * 256u);
            const float4 qa  = __ldg(&q4[lane * 2 + 0]);
            const float4 qb  = __ldg(&q4[lane * 2 + 1]);
            if constexpr (HYBRID) {
                if (lane < 8) {
                    q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.y * kScaleLog2;
                    q_r[g][2] = qa.z * kScaleLog2; q_r[g][3] = qa.w * kScaleLog2;
                    q_r[g][4] = qb.x * kScaleLog2; q_r[g][5] = qb.y * kScaleLog2;
                    q_r[g][6] = qb.z * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
                } else {
                    q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.z * kScaleLog2;
                    q_r[g][2] = qb.x * kScaleLog2; q_r[g][3] = qb.z * kScaleLog2;
                    q_r[g][4] = qa.y * kScaleLog2; q_r[g][5] = qa.w * kScaleLog2;
                    q_r[g][6] = qb.y * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
                }
            } else {
                q_r[g][0] = qa.x * kScaleLog2; q_r[g][1] = qa.y * kScaleLog2;
                q_r[g][2] = qa.z * kScaleLog2; q_r[g][3] = qa.w * kScaleLog2;
                q_r[g][4] = qb.x * kScaleLog2; q_r[g][5] = qb.y * kScaleLog2;
                q_r[g][6] = qb.z * kScaleLog2; q_r[g][7] = qb.w * kScaleLog2;
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int i = 0; i < 8; ++i) q_r[g][i] = 0.0f;
    }

    float o[4][8];
    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    }

    const int len_blk = start_pos + min(C, c_base + 8);
    const int len_c   = active ? (start_pos + c + 1) : 0;
    const size_t kvh_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_seq);

    for (int t0 = 0; t0 < len_blk; t0 += 8) {
        const int t_load = t0 + warp;
        if (t_load < len_blk) {
            float4 k0, k1, v0, v1;
            load_kv_slot_d256_fast<HYBRID>(kv, kc_f32, vc_f32, kvh_base + static_cast<size_t>(t_load),
                                           lane, k0, k1, v0, v1);
            Ks[warp][0][lane] = k0; Ks[warp][1][lane] = k1;
            Vs[warp][0][lane] = v0; Vs[warp][1][lane] = v1;
        }
        __syncthreads();

        const int n_tok = active ? min(8, len_c - t0) : 0;
        for (int j = 0; j < n_tok; ++j) {
            const float4 ka = Ks[j][0][lane];
            const float4 kb = Ks[j][1][lane];
            float d0 = fmaf(q_r[0][0], ka.x, fmaf(q_r[0][1], ka.y, fmaf(q_r[0][2], ka.z, q_r[0][3] * ka.w)));
            d0 = fmaf(q_r[0][4], kb.x, fmaf(q_r[0][5], kb.y, fmaf(q_r[0][6], kb.z, fmaf(q_r[0][7], kb.w, d0))));
            float d1 = fmaf(q_r[1][0], ka.x, fmaf(q_r[1][1], ka.y, fmaf(q_r[1][2], ka.z, q_r[1][3] * ka.w)));
            d1 = fmaf(q_r[1][4], kb.x, fmaf(q_r[1][5], kb.y, fmaf(q_r[1][6], kb.z, fmaf(q_r[1][7], kb.w, d1))));
            float d2 = fmaf(q_r[2][0], ka.x, fmaf(q_r[2][1], ka.y, fmaf(q_r[2][2], ka.z, q_r[2][3] * ka.w)));
            d2 = fmaf(q_r[2][4], kb.x, fmaf(q_r[2][5], kb.y, fmaf(q_r[2][6], kb.z, fmaf(q_r[2][7], kb.w, d2))));
            float d3 = fmaf(q_r[3][0], ka.x, fmaf(q_r[3][1], ka.y, fmaf(q_r[3][2], ka.z, q_r[3][3] * ka.w)));
            d3 = fmaf(q_r[3][4], kb.x, fmaf(q_r[3][5], kb.y, fmaf(q_r[3][6], kb.z, fmaf(q_r[3][7], kb.w, d3))));
            warp_sum4_32(d0, d1, d2, d3);

            const float4 va = Vs[j][0][lane];
            const float4 vb = Vs[j][1][lane];
            online_softmax_step_exp2_f4_fast(d0, va, vb, m[0], l[0], o[0]);
            online_softmax_step_exp2_f4_fast(d1, va, vb, m[1], l[1], o[1]);
            online_softmax_step_exp2_f4_fast(d2, va, vb, m[2], l[2], o[2]);
            online_softmax_step_exp2_f4_fast(d3, va, vb, m[3], l[3], o[3]);
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float inv_l = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
            store_gated_out_d256(out, attn_gate, (c_base_h + static_cast<size_t>(g)) * 256u, lane, inv_l, o[g]);
        }
    }
}

// 5b. FP32 GQA-4:1-Folded 2D Register-Tiled FlashAttention-2 Prefill (D = 256)
//     BM = 32 (8 Q-positions x 4 GQA heads), BN = 128 KV slots, BD = 16, T = 256 (2 CTAs/SMM = 16 warps/SMM).
//     Phase 1 (S = Q @ K^T): BOTH Q and K in Smem, 4x4 reg micro-tile (16 FFMA / 2 LDS.128 = 8.0 FFMA/LDS!).
//     Phase 2 (O += P @ V):  BK = 8 XOR-swizzled Vs4[8][64], 8x4 reg micro-tile (32 FFMA / 3 LDS.128 = 10.7 FFMA/LDS!).
//     Smem: max(Qs[16][36]+Ks[16][132]=10752 B, Vs4[8][64]=8192 B) + Ps_T[128][32] (16384 B) + meta (384 B)
//           = 27520 B (26.9 KiB <= 32 KiB -> 2 CTAs/SMM, 0 B register spill!).
template <bool HYBRID>
__global__ void __launch_bounds__(256, 2)
k_attention_prefill_d256_fa2(const float* __restrict__ q,
                             HybridKvPointers kv,
                             const float* __restrict__ kc_f32,
                             const float* __restrict__ vc_f32,
                             const float* __restrict__ attn_gate,
                             float* __restrict__ out,
                             int start_pos,
                             int C,
                             int max_seq,
                             int nH) {
    constexpr float kScaleLog2 = 0.09016844005556021f; // (1 / sqrt(256)) * log2(e)

    __shared__ union {
        struct {
            alignas(16) float Qs[16][36];  //  2304 B
            alignas(16) float Ks[16][132]; //  8448 B
        } qk;                              // 10752 B
        alignas(16) float4 Vs4[8][64];     //  8192 B (XOR-swizzled: c4 ^ (slot & 7))
    } buf;
    alignas(16) __shared__ float Ps_T[128][32]; // 16384 B
    __shared__ float row_m[32];
    __shared__ float row_l[32];
    __shared__ float row_alpha[32];

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;   // 0..7
    const int lane     = tid & 31;   // 0..31
    const int c_base   = blockIdx.x * 8;
    const int kvh      = blockIdx.y;
    const int h0       = kvh * 4;
    const size_t kvh_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_seq);

    // Phase 1 mapping (S = Q @ K^T, [32, 256] x [256, 128] -> [32, 128]):
    //   8 warps = 2 (warp_m1) x 4 (warp_n1), each warp covers 16 rows x 32 cols.
    //   32 lanes = 4 (wx) x 8 (wy), each thread computes 4 rows x 4 cols = 16 floats (4x4 micro-tile!).
    const int warp_m1  = warp >> 2;  // 0..1
    const int warp_n1  = warp & 3;   // 0..3
    const int wx       = lane & 3;   // 0..3
    const int wy       = lane >> 2;  // 0..7
    const int s_m_off  = warp_m1 * 16 + wx * 4;
    const int s_n_off  = warp_n1 * 32 + wy * 4;

    // Phase 2 mapping (O += P @ V, [32, 128] x [128, 256] -> [32, 256]):
    //   8 warps = 4 (warp_m2) x 2 (warp_d2), each warp covers 8 rows x 128 dims.
    const int warp_m2  = warp >> 1;  // 0..3
    const int warp_d2  = warp & 1;   // 0..1
    const int o_m_base = warp_m2 * 8;
    const int c4_o     = warp_d2 * 32 + lane;

    // Load indices for Qs[16][36] (tid = qm * 8 + qd2)
    const int qm       = tid >> 3;   // 0..31
    const int qd2      = tid & 7;    // 0..7
    const int q_idx_l  = c_base + (qm >> 2);
    const bool q_ok_l  = (q_idx_l < C);
    const size_t q_l_base = (static_cast<size_t>(q_idx_l) * static_cast<size_t>(nH) +
                             static_cast<size_t>(h0 + (qm & 3))) * 256u;

    // Load indices for Ks[16][132] (tid = ks_slot * 2 + kd8)
    const int ks_slot  = tid >> 1;   // 0..127
    const int kd8      = tid & 1;    // 0..1

    // Load indices for Vs4[8][64] (1 warp per KV slot, 8 dims per lane!)
    const int v_blk    = lane >> 2;  // 0..7
    const int vc4_load = lane * 2;
    const int v_swiz   = warp & 7;

    if (tid < 32) {
        row_m[tid] = -1e30f;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 0.0f;
    }

    float4 o_acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) o_acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int min_q_pos_in_tile = start_pos + c_base;
    const int max_q_pos_in_tile = start_pos + min(C, c_base + 8) - 1;
    const int len_blk = max_q_pos_in_tile + 1;

    for (int t0 = 0; t0 < len_blk; t0 += 128) {
        if (t0 > max_q_pos_in_tile) break;
        const int n_tok = min(128, len_blk - t0);
        const bool full_tile = (n_tok == 128) && (t0 + 127 <= min_q_pos_in_tile);

        // --- Phase 1: S = Q @ K^T (stream D=256 in 16 chunks of BD=16, 4x4 reg tile!) ---
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        float s20 = 0.0f, s21 = 0.0f, s22 = 0.0f, s23 = 0.0f;
        float s30 = 0.0f, s31 = 0.0f, s32 = 0.0f, s33 = 0.0f;
        const bool k_ok = (ks_slot < n_tok);
        const size_t k_slot_glob = kvh_base + static_cast<size_t>(t0 + ks_slot);
        float k_sc_cur = 0.0f;

#pragma unroll 1
        for (int b16 = 0; b16 < 16; ++b16) {
            const int d0 = b16 * 16;
            const int blk = b16 >> 1;
            const int d8_off = (b16 & 1) * 16 + kd8 * 8;

            // Load Q chunk [32][16] into Qs[d][m]
            float2 qv = make_float2(0.0f, 0.0f);
            if (q_ok_l) {
                qv = __ldg(reinterpret_cast<const float2*>(q + q_l_base + d0 + qd2 * 2));
            }
            buf.qk.Qs[qd2 * 2 + 0][qm] = qv.x;
            buf.qk.Qs[qd2 * 2 + 1][qm] = qv.y;

            // Load K chunk [128][16] into Ks[d][n]
            float4 k0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 k1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k_ok) {
                if constexpr (!HYBRID) {
                    const float4* kp4 = reinterpret_cast<const float4*>(kc_f32 + k_slot_glob * 256u + d0) + kd8 * 2;
                    k0 = __ldg(&kp4[0]);
                    k1 = __ldg(&kp4[1]);
                } else {
                    if ((b16 & 1) == 0) {
                        k_sc_cur = fast_fp16_scale_to_f32(__ldg(&kv.k_scales[k_slot_glob * 8u + blk]));
                    }
                    if (b16 < 4) {
                        const uint2 kr = __ldg(reinterpret_cast<const uint2*>(
                            kv.k_rot + k_slot_glob * 64u + d0 + kd8 * 8));
                        unpack_i8x8_scaled(kr, k_sc_cur, k0, k1);
                    } else {
                        const uint32_t kp = __ldg(reinterpret_cast<const uint32_t*>(
                            kv.k_pass + k_slot_glob * 96u + (blk - 2) * 16 + (d8_off >> 1)));
                        unpack_i4x8_scaled(kp, k_sc_cur, k0, k1);
                    }
                }
            }
            buf.qk.Ks[kd8 * 8 + 0][ks_slot] = k0.x;
            buf.qk.Ks[kd8 * 8 + 1][ks_slot] = k0.y;
            buf.qk.Ks[kd8 * 8 + 2][ks_slot] = k0.z;
            buf.qk.Ks[kd8 * 8 + 3][ks_slot] = k0.w;
            buf.qk.Ks[kd8 * 8 + 4][ks_slot] = k1.x;
            buf.qk.Ks[kd8 * 8 + 5][ks_slot] = k1.y;
            buf.qk.Ks[kd8 * 8 + 6][ks_slot] = k1.z;
            buf.qk.Ks[kd8 * 8 + 7][ks_slot] = k1.w;
            __syncthreads();

#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float4 qa = *reinterpret_cast<const float4*>(&buf.qk.Qs[k][s_m_off]);
                const float4 kb = *reinterpret_cast<const float4*>(&buf.qk.Ks[k][s_n_off]);
                s00 = fmaf(qa.x, kb.x, s00); s01 = fmaf(qa.x, kb.y, s01);
                s02 = fmaf(qa.x, kb.z, s02); s03 = fmaf(qa.x, kb.w, s03);
                s10 = fmaf(qa.y, kb.x, s10); s11 = fmaf(qa.y, kb.y, s11);
                s12 = fmaf(qa.y, kb.z, s12); s13 = fmaf(qa.y, kb.w, s13);
                s20 = fmaf(qa.z, kb.x, s20); s21 = fmaf(qa.z, kb.y, s21);
                s22 = fmaf(qa.z, kb.z, s22); s23 = fmaf(qa.z, kb.w, s23);
                s30 = fmaf(qa.w, kb.x, s30); s31 = fmaf(qa.w, kb.y, s31);
                s32 = fmaf(qa.w, kb.z, s32); s33 = fmaf(qa.w, kb.w, s33);
            }
            __syncthreads();
        }

        // Write causal-masked S to Ps_T[128][32]
        const int q0_pos = start_pos + c_base + (s_m_off >> 2);
        const bool q0_ok = (c_base + (s_m_off >> 2)) < C;
        if (full_tile && q0_ok) {
            Ps_T[s_n_off + 0][s_m_off + 0] = s00 * kScaleLog2;
            Ps_T[s_n_off + 1][s_m_off + 0] = s01 * kScaleLog2;
            Ps_T[s_n_off + 2][s_m_off + 0] = s02 * kScaleLog2;
            Ps_T[s_n_off + 3][s_m_off + 0] = s03 * kScaleLog2;
            Ps_T[s_n_off + 0][s_m_off + 1] = s10 * kScaleLog2;
            Ps_T[s_n_off + 1][s_m_off + 1] = s11 * kScaleLog2;
            Ps_T[s_n_off + 2][s_m_off + 1] = s12 * kScaleLog2;
            Ps_T[s_n_off + 3][s_m_off + 1] = s13 * kScaleLog2;
            Ps_T[s_n_off + 0][s_m_off + 2] = s20 * kScaleLog2;
            Ps_T[s_n_off + 1][s_m_off + 2] = s21 * kScaleLog2;
            Ps_T[s_n_off + 2][s_m_off + 2] = s22 * kScaleLog2;
            Ps_T[s_n_off + 3][s_m_off + 2] = s23 * kScaleLog2;
            Ps_T[s_n_off + 0][s_m_off + 3] = s30 * kScaleLog2;
            Ps_T[s_n_off + 1][s_m_off + 3] = s31 * kScaleLog2;
            Ps_T[s_n_off + 2][s_m_off + 3] = s32 * kScaleLog2;
            Ps_T[s_n_off + 3][s_m_off + 3] = s33 * kScaleLog2;
        } else {
            const bool vm0 = q0_ok && (s_n_off + 0 < n_tok) && (t0 + s_n_off + 0 <= q0_pos);
            const bool vm1 = q0_ok && (s_n_off + 1 < n_tok) && (t0 + s_n_off + 1 <= q0_pos);
            const bool vm2 = q0_ok && (s_n_off + 2 < n_tok) && (t0 + s_n_off + 2 <= q0_pos);
            const bool vm3 = q0_ok && (s_n_off + 3 < n_tok) && (t0 + s_n_off + 3 <= q0_pos);
            Ps_T[s_n_off + 0][s_m_off + 0] = vm0 ? (s00 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 1][s_m_off + 0] = vm1 ? (s01 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 2][s_m_off + 0] = vm2 ? (s02 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 3][s_m_off + 0] = vm3 ? (s03 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 0][s_m_off + 1] = vm0 ? (s10 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 1][s_m_off + 1] = vm1 ? (s11 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 2][s_m_off + 1] = vm2 ? (s12 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 3][s_m_off + 1] = vm3 ? (s13 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 0][s_m_off + 2] = vm0 ? (s20 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 1][s_m_off + 2] = vm1 ? (s21 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 2][s_m_off + 2] = vm2 ? (s22 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 3][s_m_off + 2] = vm3 ? (s23 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 0][s_m_off + 3] = vm0 ? (s30 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 1][s_m_off + 3] = vm1 ? (s31 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 2][s_m_off + 3] = vm2 ? (s32 * kScaleLog2) : -1e30f;
            Ps_T[s_n_off + 3][s_m_off + 3] = vm3 ? (s33 * kScaleLog2) : -1e30f;
        }
        __syncthreads();

        // --- Tile-level Online Softmax (8 threads per row, cached in regs!) ---
        {
            const int sm_row = tid >> 3; // 0..31
            const int sm_sub = tid & 7;  // 0..7
            float sv[16];
            float tm = -1e30f;
            if (n_tok == 128) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float v = Ps_T[sm_sub * 16 + i][sm_row];
                    sv[i] = v;
                    tm = fmaxf(tm, v);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int col = sm_sub * 16 + i;
                    const float v = (col < n_tok) ? Ps_T[col][sm_row] : -1e30f;
                    sv[i] = v;
                    tm = fmaxf(tm, v);
                }
            }
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 4));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
            const float m_old = row_m[sm_row];
            const float m_new = fmaxf(m_old, tm);
            const float alpha = (m_old > -1e29f && m_new > -1e29f) ? fast_exp2f(m_old - m_new) : 0.0f;
            float tl = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int col = sm_sub * 16 + i;
                const float p = (sv[i] > -1e29f) ? fast_exp2f(sv[i] - m_new) : 0.0f;
                tl += p;
                if (col < n_tok) Ps_T[col][sm_row] = p;
            }
            tl += __shfl_xor_sync(0xffffffffu, tl, 4);
            tl += __shfl_xor_sync(0xffffffffu, tl, 2);
            tl += __shfl_xor_sync(0xffffffffu, tl, 1);
            if (sm_sub == 0) {
                row_m[sm_row] = m_new;
                row_l[sm_row] = fmaf(row_l[sm_row], alpha, tl);
                row_alpha[sm_row] = alpha;
            }
        }
        __syncthreads();

        // Rescale O accumulator once per 128-token KV tile
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float al = row_alpha[o_m_base + r];
            o_acc[r].x *= al; o_acc[r].y *= al; o_acc[r].z *= al; o_acc[r].w *= al;
        }

        // --- Phase 2: O += P @ V (stream BN=128 in sub-tiles of BK=8, 1 warp/slot, 0 bank conflicts!) ---
        if (n_tok == 128) {
#pragma unroll 1
            for (int k0 = 0; k0 < 128; k0 += 8) {
                {
                    const size_t slot = kvh_base + static_cast<size_t>(t0 + k0 + warp);
                    float4 v0, v1;
                    if constexpr (!HYBRID) {
                        const float4* v4 = reinterpret_cast<const float4*>(vc_f32 + slot * 256u) + vc4_load;
                        v0 = __ldg(&v4[0]);
                        v1 = __ldg(&v4[1]);
                    } else {
                        const float v_sc = fast_fp16_scale_to_f32(__ldg(&kv.v_scales[slot * 8u + v_blk]));
                        const uint32_t vp = __ldg(&reinterpret_cast<const uint32_t*>(kv.v_data)[slot * 32u + lane]);
                        unpack_i4x8_scaled(vp, v_sc, v0, v1);
                    }
                    buf.Vs4[warp][(vc4_load + 0) ^ v_swiz] = v0;
                    buf.Vs4[warp][(vc4_load + 1) ^ v_swiz] = v1;
                }
                __syncthreads();

#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 p0 = *reinterpret_cast<const float4*>(&Ps_T[k0 + k][o_m_base + 0]);
                    const float4 p1 = *reinterpret_cast<const float4*>(&Ps_T[k0 + k][o_m_base + 4]);
                    const float4 vv = buf.Vs4[k][c4_o ^ (k & 7)];
                    o_acc[0].x = fmaf(p0.x, vv.x, o_acc[0].x); o_acc[0].y = fmaf(p0.x, vv.y, o_acc[0].y);
                    o_acc[0].z = fmaf(p0.x, vv.z, o_acc[0].z); o_acc[0].w = fmaf(p0.x, vv.w, o_acc[0].w);
                    o_acc[1].x = fmaf(p0.y, vv.x, o_acc[1].x); o_acc[1].y = fmaf(p0.y, vv.y, o_acc[1].y);
                    o_acc[1].z = fmaf(p0.y, vv.z, o_acc[1].z); o_acc[1].w = fmaf(p0.y, vv.w, o_acc[1].w);
                    o_acc[2].x = fmaf(p0.z, vv.x, o_acc[2].x); o_acc[2].y = fmaf(p0.z, vv.y, o_acc[2].y);
                    o_acc[2].z = fmaf(p0.z, vv.z, o_acc[2].z); o_acc[2].w = fmaf(p0.z, vv.w, o_acc[2].w);
                    o_acc[3].x = fmaf(p0.w, vv.x, o_acc[3].x); o_acc[3].y = fmaf(p0.w, vv.y, o_acc[3].y);
                    o_acc[3].z = fmaf(p0.w, vv.z, o_acc[3].z); o_acc[3].w = fmaf(p0.w, vv.w, o_acc[3].w);
                    o_acc[4].x = fmaf(p1.x, vv.x, o_acc[4].x); o_acc[4].y = fmaf(p1.x, vv.y, o_acc[4].y);
                    o_acc[4].z = fmaf(p1.x, vv.z, o_acc[4].z); o_acc[4].w = fmaf(p1.x, vv.w, o_acc[4].w);
                    o_acc[5].x = fmaf(p1.y, vv.x, o_acc[5].x); o_acc[5].y = fmaf(p1.y, vv.y, o_acc[5].y);
                    o_acc[5].z = fmaf(p1.y, vv.z, o_acc[5].z); o_acc[5].w = fmaf(p1.y, vv.w, o_acc[5].w);
                    o_acc[6].x = fmaf(p1.z, vv.x, o_acc[6].x); o_acc[6].y = fmaf(p1.z, vv.y, o_acc[6].y);
                    o_acc[6].z = fmaf(p1.z, vv.z, o_acc[6].z); o_acc[6].w = fmaf(p1.z, vv.w, o_acc[6].w);
                    o_acc[7].x = fmaf(p1.w, vv.x, o_acc[7].x); o_acc[7].y = fmaf(p1.w, vv.y, o_acc[7].y);
                    o_acc[7].z = fmaf(p1.w, vv.z, o_acc[7].z); o_acc[7].w = fmaf(p1.w, vv.w, o_acc[7].w);
                }
                __syncthreads();
            }
        } else {
            for (int k0 = 0; k0 < n_tok; k0 += 8) {
                const int k_cnt = min(8, n_tok - k0);
                if (warp < k_cnt) {
                    const size_t slot = kvh_base + static_cast<size_t>(t0 + k0 + warp);
                    float4 v0, v1;
                    if constexpr (!HYBRID) {
                        const float4* v4 = reinterpret_cast<const float4*>(vc_f32 + slot * 256u) + vc4_load;
                        v0 = __ldg(&v4[0]);
                        v1 = __ldg(&v4[1]);
                    } else {
                        const float v_sc = fast_fp16_scale_to_f32(__ldg(&kv.v_scales[slot * 8u + v_blk]));
                        const uint32_t vp = __ldg(&reinterpret_cast<const uint32_t*>(kv.v_data)[slot * 32u + lane]);
                        unpack_i4x8_scaled(vp, v_sc, v0, v1);
                    }
                    buf.Vs4[warp][(vc4_load + 0) ^ v_swiz] = v0;
                    buf.Vs4[warp][(vc4_load + 1) ^ v_swiz] = v1;
                }
                __syncthreads();

#pragma unroll 4
                for (int k = 0; k < k_cnt; ++k) {
                    const float4 p0 = *reinterpret_cast<const float4*>(&Ps_T[k0 + k][o_m_base + 0]);
                    const float4 p1 = *reinterpret_cast<const float4*>(&Ps_T[k0 + k][o_m_base + 4]);
                    const float4 vv = buf.Vs4[k][c4_o ^ (k & 7)];
                    o_acc[0].x = fmaf(p0.x, vv.x, o_acc[0].x); o_acc[0].y = fmaf(p0.x, vv.y, o_acc[0].y);
                    o_acc[0].z = fmaf(p0.x, vv.z, o_acc[0].z); o_acc[0].w = fmaf(p0.x, vv.w, o_acc[0].w);
                    o_acc[1].x = fmaf(p0.y, vv.x, o_acc[1].x); o_acc[1].y = fmaf(p0.y, vv.y, o_acc[1].y);
                    o_acc[1].z = fmaf(p0.y, vv.z, o_acc[1].z); o_acc[1].w = fmaf(p0.y, vv.w, o_acc[1].w);
                    o_acc[2].x = fmaf(p0.z, vv.x, o_acc[2].x); o_acc[2].y = fmaf(p0.z, vv.y, o_acc[2].y);
                    o_acc[2].z = fmaf(p0.z, vv.z, o_acc[2].z); o_acc[2].w = fmaf(p0.z, vv.w, o_acc[2].w);
                    o_acc[3].x = fmaf(p0.w, vv.x, o_acc[3].x); o_acc[3].y = fmaf(p0.w, vv.y, o_acc[3].y);
                    o_acc[3].z = fmaf(p0.w, vv.z, o_acc[3].z); o_acc[3].w = fmaf(p0.w, vv.w, o_acc[3].w);
                    o_acc[4].x = fmaf(p1.x, vv.x, o_acc[4].x); o_acc[4].y = fmaf(p1.x, vv.y, o_acc[4].y);
                    o_acc[4].z = fmaf(p1.x, vv.z, o_acc[4].z); o_acc[4].w = fmaf(p1.x, vv.w, o_acc[4].w);
                    o_acc[5].x = fmaf(p1.y, vv.x, o_acc[5].x); o_acc[5].y = fmaf(p1.y, vv.y, o_acc[5].y);
                    o_acc[5].z = fmaf(p1.y, vv.z, o_acc[5].z); o_acc[5].w = fmaf(p1.y, vv.w, o_acc[5].w);
                    o_acc[6].x = fmaf(p1.z, vv.x, o_acc[6].x); o_acc[6].y = fmaf(p1.z, vv.y, o_acc[6].y);
                    o_acc[6].z = fmaf(p1.z, vv.z, o_acc[6].z); o_acc[6].w = fmaf(p1.z, vv.w, o_acc[6].w);
                    o_acc[7].x = fmaf(p1.w, vv.x, o_acc[7].x); o_acc[7].y = fmaf(p1.w, vv.y, o_acc[7].y);
                    o_acc[7].z = fmaf(p1.w, vv.z, o_acc[7].z); o_acc[7].w = fmaf(p1.w, vv.w, o_acc[7].w);
                }
                __syncthreads();
            }
        }
    }

    // --- Final normalize + optional sigmoid gate + float4 store ---
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int m = o_m_base + r;
        const int q_idx = c_base + (m >> 2);
        if (q_idx < C) {
            const int g = m & 3;
            const float inv_l = (row_l[m] > 0.0f) ? (1.0f / row_l[m]) : 0.0f;
            const size_t head_off = (static_cast<size_t>(q_idx) * static_cast<size_t>(nH) +
                                     static_cast<size_t>(h0 + g)) * 256u +
                                    static_cast<size_t>(c4_o * 4);
            float4 res = make_float4(o_acc[r].x * inv_l, o_acc[r].y * inv_l,
                                     o_acc[r].z * inv_l, o_acc[r].w * inv_l);
            if (attn_gate) {
                const float4 gv = __ldg(reinterpret_cast<const float4*>(attn_gate + head_off));
                res.x *= sigmoid_f32(gv.x);
                res.y *= sigmoid_f32(gv.y);
                res.z *= sigmoid_f32(gv.z);
                res.w *= sigmoid_f32(gv.w);
            }
            *reinterpret_cast<float4*>(out + head_off) = res;
        }
    }
}

// Generic-GQA fallback for non-4:1 models (e.g. synthetic nH=4, nKV=2, D=256; 0 B spill)
template <bool HYBRID>
__global__ void __launch_bounds__(32)
k_attention_generic_d256(const float* __restrict__ q,
                         HybridKvPointers kv,
                         const float* __restrict__ kc_f32,
                         const float* __restrict__ vc_f32,
                         const float* __restrict__ attn_gate,
                         float* __restrict__ out,
                         int start_pos,
                         int max_seq,
                         int nH,
                         int nKV) {
    constexpr float kScaleLog2 = 0.09016844005556021f;
    const int h    = blockIdx.x;
    const int c    = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh  = h / (nH / nKV);
    const size_t ch = static_cast<size_t>(c) * static_cast<size_t>(nH) + static_cast<size_t>(h);

    const float4* q4 = reinterpret_cast<const float4*>(q + ch * 256u);
    const float4 qa = __ldg(&q4[lane * 2 + 0]);
    const float4 qb = __ldg(&q4[lane * 2 + 1]);
    const float q_reg[8] = {
        qa.x * kScaleLog2, qa.y * kScaleLog2, qa.z * kScaleLog2, qa.w * kScaleLog2,
        qb.x * kScaleLog2, qb.y * kScaleLog2, qb.z * kScaleLog2, qb.w * kScaleLog2
    };

    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY;
    float l = 0.0f;

    const int len_c = start_pos + c + 1;
    const size_t kvh_base = static_cast<size_t>(kvh) * static_cast<size_t>(max_seq);
    for (int t = 0; t < len_c; ++t) {
        float4 ka, kb, va, vb;
        load_kv_slot_d256_f4<HYBRID>(kv, kc_f32, vc_f32, kvh_base + static_cast<size_t>(t),
                                     lane, ka, kb, va, vb);
        float dot = fmaf(q_reg[0], ka.x, fmaf(q_reg[1], ka.y, fmaf(q_reg[2], ka.z, q_reg[3] * ka.w)));
        dot = fmaf(q_reg[4], kb.x, fmaf(q_reg[5], kb.y, fmaf(q_reg[6], kb.z, fmaf(q_reg[7], kb.w, dot))));
        dot = warp_sum_32(dot);
        online_softmax_step_exp2_f4(dot, va, vb, m, l, o);
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    store_gated_out_d256(out, attn_gate, ch * 256u, lane, inv_l, o);
}

static inline int choose_d256_splits(int len, int nKV) {
    if (len <= 256) return 1;
    // Target exact full waves on GM107 (3 SMMs x 4 CTAs/SMM = 12 CTAs/wave -> 4*3k = 12k CTAs)
    int splits = 3;
    if (len >= 1024) splits = 6;
    if (len >= 3072) splits = 9;
    if (len >= 6144) splits = 12;
    if (splits > kQwen35AttnMaxSplits) splits = kQwen35AttnMaxSplits;
    if (splits > len) splits = len;
    (void)nKV;
    return splits;
}

} // anonymous namespace

// ============================================================================
// Public Host Wrappers — Part A: Gated DeltaNet
// ============================================================================

cudaError_t conv1d_silu_k4_decode_f32(const float* qkv_in,
                                      const float* conv_w,
                                      const float* conv_bias,
                                      float* conv_state_layer,
                                      float* qkv_out,
                                      int D_conv,
                                      cudaStream_t st) {
    if (!qkv_in || !conv_w || !conv_state_layer || !qkv_out || D_conv <= 0) {
        return cudaErrorInvalidValue;
    }
    const int grid = (D_conv + 255) / 256;
    k_conv1d_silu_k4_decode_f32<<<grid, 256, 0, st>>>(
        qkv_in, conv_w, conv_bias, conv_state_layer, qkv_out, D_conv);
    return cudaGetLastError();
}

cudaError_t conv1d_silu_k4_prefill_f32(const float* qkv_in,
                                       const float* conv_w,
                                       const float* conv_bias,
                                       float* conv_state_layer,
                                       float* qkv_out,
                                       int T,
                                       int D_conv,
                                       cudaStream_t st) {
    if (!qkv_in || !conv_w || !conv_state_layer || !qkv_out || T <= 0 || D_conv <= 0) {
        return cudaErrorInvalidValue;
    }
    const int grid = (D_conv + 255) / 256;
    k_conv1d_silu_k4_prefill_f32<<<grid, 256, 0, st>>>(
        qkv_in, conv_w, conv_bias, conv_state_layer, qkv_out, T, D_conv);
    return cudaGetLastError();
}

cudaError_t conv1d_silu_k4_verify_f32(const float* qkv_in,
                                      const float* conv_w,
                                      const float* conv_bias,
                                      const float* conv_state_layer,
                                      float* conv_ring_layer,
                                      float* qkv_out,
                                      int B,
                                      int D_conv,
                                      cudaStream_t st) {
    if (!qkv_in || !conv_w || !conv_state_layer || !conv_ring_layer || !qkv_out ||
        B < 2 || B > 4 || D_conv <= 0) {
        return cudaErrorInvalidValue;
    }
    const int grid = (D_conv + 255) / 256;
    k_conv1d_silu_k4_verify_f32<<<grid, 256, 0, st>>>(
        qkv_in, conv_w, conv_bias, conv_state_layer, conv_ring_layer, qkv_out, B, D_conv);
    return cudaGetLastError();
}

cudaError_t conv1d_k4_commit_f32(const float* conv_ring,
                                 float* conv_state,
                                 int num_ssm_layers,
                                 int n_commit,
                                 int D_conv,
                                 cudaStream_t st) {
    if (!conv_ring || !conv_state || num_ssm_layers <= 0 ||
        n_commit < 1 || n_commit > 4 || D_conv <= 0 || (D_conv & 3) != 0) {
        return cudaErrorInvalidValue;
    }
    const int D_conv4 = D_conv >> 2;
    const dim3 grid((D_conv4 + 255) / 256, num_ssm_layers);
    k_conv1d_k4_commit_f32<<<grid, 256, 0, st>>>(conv_ring, conv_state, n_commit, D_conv4);
    return cudaGetLastError();
}

cudaError_t deltanet_alpha_init_f32(float* ssm_alpha,
                                    int num_heads_total,
                                    cudaStream_t st) {
    if (!ssm_alpha || num_heads_total <= 0) return cudaErrorInvalidValue;
    const int threads = 128;
    const int blocks = (num_heads_total + threads - 1) / threads;
    k_deltanet_alpha_init_f32<<<blocks, threads, 0, st>>>(ssm_alpha, num_heads_total);
    return cudaGetLastError();
}

cudaError_t deltanet_recurrence_f32(const float* qkv,
                                    const float* ba,
                                    const float* A_log,
                                    const float* dt_bias,
                                    uint16_t* S_layer,
                                    float* ssm_alpha,
                                    float* o_raw,
                                    int T,
                                    bool write_state,
                                    float eps_l2,
                                    cudaStream_t st,
                                    int H_k,
                                    int H_v,
                                    int D_k,
                                    int D_v) {
    if (!qkv || !ba || !A_log || !dt_bias || !S_layer || !o_raw || T <= 0) {
        return cudaErrorInvalidValue;
    }
    if (H_k == 16 && H_v == 32 && D_k == 128 && D_v == 128) {
        const dim3 grid(2, 32, 1);
        if (write_state) {
            k_deltanet_recurrence_f32<true, true><<<grid, 128, 0, st>>>(
                qkv, ba, A_log, dt_bias, S_layer, ssm_alpha, o_raw, T, 0, 0, eps_l2);
        } else {
            k_deltanet_recurrence_f32<false, true><<<grid, 128, 0, st>>>(
                qkv, ba, A_log, dt_bias, S_layer, ssm_alpha, o_raw, T, 0, 0, eps_l2);
        }
        return cudaGetLastError();
    }
    if (!write_state || H_k <= 0 || H_v <= 0 || (H_v % H_k) != 0 || D_k <= 0 || D_k > 128 || D_v <= 0) {
        return cudaErrorInvalidValue;
    }
    k_deltanet_recurrence_generic_f32<<<H_v, 32, 0, st>>>(
        qkv, ba, A_log, dt_bias, S_layer, ssm_alpha, o_raw, T, H_k, H_v, D_k, D_v, eps_l2);
    return cudaGetLastError();
}

cudaError_t deltanet_commit_verify_f32(const float* replay_qkv,
                                       const float* replay_ba,
                                       const float* A_log_all,
                                       const float* dt_bias_all,
                                       uint16_t* S_all,
                                       float* ssm_alpha_all,
                                       int num_ssm_layers,
                                       int max_B,
                                       int n_commit,
                                       float eps_l2,
                                       cudaStream_t st) {
    if (!replay_qkv || !replay_ba || !A_log_all || !dt_bias_all || !S_all ||
        num_ssm_layers <= 0 || max_B < 1 || n_commit < 1 || n_commit > max_B) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(2, 32, num_ssm_layers);
    k_deltanet_recurrence_f32<true, false><<<grid, 128, 0, st>>>(
        replay_qkv, replay_ba, A_log_all, dt_bias_all, S_all, ssm_alpha_all, nullptr,
        n_commit, max_B * 8192, max_B * 64, eps_l2);
    return cudaGetLastError();
}

cudaError_t deltanet_rmsnorm_gated_silu_f32(const float* o_raw,
                                            const float* z,
                                            const float* norm_w,
                                            float* out,
                                            int T,
                                            float eps,
                                            cudaStream_t st,
                                            int H_v,
                                            int D_v,
                                            bool per_head_norm) {
    if (!o_raw || !z || !norm_w || !out || T <= 0 || H_v <= 0 || D_v <= 0) {
        return cudaErrorInvalidValue;
    }
    const int norm_stride = per_head_norm ? D_v : 0;
    if (H_v == 32 && D_v == 128) {
        const dim3 grid(32, T);
        k_deltanet_rmsnorm_gated_silu_f32<<<grid, 128, 0, st>>>(o_raw, z, norm_w, out, eps, norm_stride);
    } else {
        const dim3 grid(H_v, T);
        k_deltanet_rmsnorm_gated_silu_generic_f32<<<grid, 32, 0, st>>>(
            o_raw, z, norm_w, out, H_v, D_v, eps, norm_stride);
    }
    return cudaGetLastError();
}

// ============================================================================
// Public Host Wrappers — Part B: D = 256 Partial-RoPE & HYBRID-KV Attention
// ============================================================================

cudaError_t rope_table_qwen35(int pos, const double* inv_freq, float* cs, cudaStream_t st) {
    if (!inv_freq || !cs || pos < 0) return cudaErrorInvalidValue;
    k_rope_table_qwen35<<<1, 32, 0, st>>>(pos, inv_freq, cs);
    return cudaGetLastError();
}

cudaError_t rope_table_qwen35_batched(int start_pos, int C, const double* inv_freq, float* cs,
                                      cudaStream_t st) {
    if (!inv_freq || !cs || start_pos < 0 || C <= 0) return cudaErrorInvalidValue;
    k_rope_table_qwen35<<<C, 32, 0, st>>>(start_pos, inv_freq, cs);
    return cudaGetLastError();
}

cudaError_t qknorm_partial_rope_kv_hybrid_v3(float* q, const float* k, const float* v,
                                             const float* q_norm, const float* k_norm,
                                             const float* cs,
                                             const HybridKvPointers& kv_layer,
                                             int start_pos, int C, int max_seq,
                                             int nH, int nKV, float eps,
                                             cudaStream_t st) {
    if (!q || !k || !v || !cs || !kv_layer.k_rot || !kv_layer.k_pass ||
        !kv_layer.k_scales || !kv_layer.v_data || !kv_layer.v_scales ||
        C <= 0 || start_pos < 0 || start_pos + C > max_seq || nH <= 0 || nKV <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(nH + nKV, C);
    k_qknorm_partial_rope_kv_v3<true><<<grid, 32, 0, st>>>(
        q, k, v, q_norm, k_norm, cs, kv_layer, nullptr, nullptr, start_pos, max_seq, nH, nKV, eps);
    return cudaGetLastError();
}

cudaError_t qknorm_partial_rope_kv_f32_v3(float* q, const float* k, const float* v,
                                          const float* q_norm, const float* k_norm,
                                          const float* cs,
                                          float* kc_layer, float* vc_layer,
                                          int start_pos, int C, int max_seq,
                                          int nH, int nKV, float eps,
                                          cudaStream_t st) {
    if (!q || !k || !v || !cs || !kc_layer || !vc_layer ||
        C <= 0 || start_pos < 0 || start_pos + C > max_seq || nH <= 0 || nKV <= 0) {
        return cudaErrorInvalidValue;
    }
    HybridKvPointers dummy{};
    const dim3 grid(nH + nKV, C);
    k_qknorm_partial_rope_kv_v3<false><<<grid, 32, 0, st>>>(
        q, k, v, q_norm, k_norm, cs, dummy, kc_layer, vc_layer, start_pos, max_seq, nH, nKV, eps);
    return cudaGetLastError();
}

cudaError_t attention_decode_d256_hybrid_v3(const float* q,
                                            const HybridKvPointers& kv_layer,
                                            const float* attn_gate,
                                            float* out,
                                            float* part_o, float* part_m, float* part_l,
                                            int len, int max_seq, int nH, int nKV,
                                            cudaStream_t st) {
    if (!q || !out || !kv_layer.k_rot || !kv_layer.k_pass || !kv_layer.k_scales ||
        !kv_layer.v_data || !kv_layer.v_scales || len <= 0 || len > max_seq ||
        nKV <= 0 || nH <= 0 || (nH % nKV) != 0) {
        return cudaErrorInvalidValue;
    }
    if (nH != nKV * 4) {
        k_attention_generic_d256<true><<<dim3(nH, 1), 32, 0, st>>>(
            q, kv_layer, nullptr, nullptr, attn_gate, out, len - 1, max_seq, nH, nKV);
        return cudaGetLastError();
    }
    const int num_splits = choose_d256_splits(len, nKV);
    if (num_splits > 1 && (!part_o || !part_m || !part_l)) return cudaErrorInvalidValue;

    const dim3 grid(nKV, num_splits);
    k_attention_decode_d256<true><<<grid, 128, 0, st>>>(
        q, kv_layer, nullptr, nullptr, attn_gate, out, part_o, part_m, part_l, len, max_seq, num_splits);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || num_splits == 1) return err;

    k_attention_combine_d256<<<dim3(nH, 1), 32, 0, st>>>(
        part_o, part_m, part_l, attn_gate, out, nH, num_splits);
    return cudaGetLastError();
}

cudaError_t attention_decode_d256_f32_v3(const float* q,
                                         const float* kc_layer, const float* vc_layer,
                                         const float* attn_gate,
                                         float* out,
                                         float* part_o, float* part_m, float* part_l,
                                         int len, int max_seq, int nH, int nKV,
                                         cudaStream_t st) {
    if (!q || !kc_layer || !vc_layer || !out || len <= 0 || len > max_seq ||
        nKV <= 0 || nH <= 0 || (nH % nKV) != 0) {
        return cudaErrorInvalidValue;
    }
    if (nH != nKV * 4) {
        HybridKvPointers dummy{};
        k_attention_generic_d256<false><<<dim3(nH, 1), 32, 0, st>>>(
            q, dummy, kc_layer, vc_layer, attn_gate, out, len - 1, max_seq, nH, nKV);
        return cudaGetLastError();
    }
    const int num_splits = choose_d256_splits(len, nKV);
    if (num_splits > 1 && (!part_o || !part_m || !part_l)) return cudaErrorInvalidValue;

    HybridKvPointers dummy{};
    const dim3 grid(nKV, num_splits);
    k_attention_decode_d256<false><<<grid, 128, 0, st>>>(
        q, dummy, kc_layer, vc_layer, attn_gate, out, part_o, part_m, part_l, len, max_seq, num_splits);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || num_splits == 1) return err;

    k_attention_combine_d256<<<dim3(nH, 1), 32, 0, st>>>(
        part_o, part_m, part_l, attn_gate, out, nH, num_splits);
    return cudaGetLastError();
}

template <bool HYBRID>
static cudaError_t launch_verify_d256(const float* q,
                                      const HybridKvPointers& kv_layer,
                                      const float* kc_layer, const float* vc_layer,
                                      const float* attn_gate,
                                      float* out,
                                      float* part_o, float* part_m, float* part_l,
                                      int start_pos, int B, int max_seq, int nH, int nKV,
                                      cudaStream_t st) {
    if (!q || !out || B < 2 || B > 4 || start_pos < 0 || start_pos + B > max_seq ||
        nKV <= 0 || nH != nKV * 4) {
        return cudaErrorInvalidValue;
    }
    const int len_max    = start_pos + B;
    const int num_splits = choose_d256_splits(len_max, nKV);
    if (num_splits > 1 && (!part_o || !part_m || !part_l)) return cudaErrorInvalidValue;

    const dim3 grid(B, nKV, num_splits);
    if (B == 2) {
        k_attention_verify_d256<HYBRID, 2><<<grid, 128, 0, st>>>(
            q, kv_layer, kc_layer, vc_layer, attn_gate, out, part_o, part_m, part_l,
            start_pos, max_seq, nH, num_splits);
    } else if (B == 3) {
        k_attention_verify_d256<HYBRID, 3><<<grid, 128, 0, st>>>(
            q, kv_layer, kc_layer, vc_layer, attn_gate, out, part_o, part_m, part_l,
            start_pos, max_seq, nH, num_splits);
    } else {
        k_attention_verify_d256<HYBRID, 4><<<grid, 128, 0, st>>>(
            q, kv_layer, kc_layer, vc_layer, attn_gate, out, part_o, part_m, part_l,
            start_pos, max_seq, nH, num_splits);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || num_splits == 1) return err;

    k_attention_combine_d256<<<dim3(nH, B), 32, 0, st>>>(
        part_o, part_m, part_l, attn_gate, out, nH, num_splits);
    return cudaGetLastError();
}

cudaError_t attention_verify_d256_hybrid_v3(const float* q,
                                            const HybridKvPointers& kv_layer,
                                            const float* attn_gate,
                                            float* out,
                                            float* part_o, float* part_m, float* part_l,
                                            int start_pos, int B, int max_seq, int nH, int nKV,
                                            cudaStream_t st) {
    if (!kv_layer.k_rot || !kv_layer.k_pass || !kv_layer.k_scales ||
        !kv_layer.v_data || !kv_layer.v_scales) {
        return cudaErrorInvalidValue;
    }
    return launch_verify_d256<true>(q, kv_layer, nullptr, nullptr, attn_gate, out,
                                    part_o, part_m, part_l, start_pos, B, max_seq, nH, nKV, st);
}

cudaError_t attention_verify_d256_f32_v3(const float* q,
                                         const float* kc_layer, const float* vc_layer,
                                         const float* attn_gate,
                                         float* out,
                                         float* part_o, float* part_m, float* part_l,
                                         int start_pos, int B, int max_seq, int nH, int nKV,
                                         cudaStream_t st) {
    if (!kc_layer || !vc_layer) return cudaErrorInvalidValue;
    HybridKvPointers dummy{};
    return launch_verify_d256<false>(q, dummy, kc_layer, vc_layer, attn_gate, out,
                                     part_o, part_m, part_l, start_pos, B, max_seq, nH, nKV, st);
}

cudaError_t attention_prefill_d256_hybrid_v3(const float* q,
                                             const HybridKvPointers& kv_layer,
                                             const float* attn_gate,
                                             float* out,
                                             int start_pos, int C, int max_seq, int nH, int nKV,
                                             cudaStream_t st) {
    if (!q || !out || !kv_layer.k_rot || !kv_layer.k_pass || !kv_layer.k_scales ||
        !kv_layer.v_data || !kv_layer.v_scales || C <= 0 || start_pos < 0 ||
        start_pos + C > max_seq || nKV <= 0 || nH <= 0 || (nH % nKV) != 0) {
        return cudaErrorInvalidValue;
    }
    if (nH != nKV * 4) {
        k_attention_generic_d256<true><<<dim3(nH, C), 32, 0, st>>>(
            q, kv_layer, nullptr, nullptr, attn_gate, out, start_pos, max_seq, nH, nKV);
        return cudaGetLastError();
    }
    const dim3 grid((C + 7) / 8, nKV);
    k_attention_prefill_d256_fa2<true><<<grid, 256, 0, st>>>(
        q, kv_layer, nullptr, nullptr, attn_gate, out, start_pos, C, max_seq, nH);
    return cudaGetLastError();
}

cudaError_t attention_prefill_d256_f32_v3(const float* q,
                                          const float* kc_layer, const float* vc_layer,
                                          const float* attn_gate,
                                          float* out,
                                          int start_pos, int C, int max_seq, int nH, int nKV,
                                          cudaStream_t st) {
    if (!q || !kc_layer || !vc_layer || !out || C <= 0 || start_pos < 0 ||
        start_pos + C > max_seq || nKV <= 0 || nH <= 0 || (nH % nKV) != 0) {
        return cudaErrorInvalidValue;
    }
    HybridKvPointers dummy{};
    if (nH != nKV * 4) {
        k_attention_generic_d256<false><<<dim3(nH, C), 32, 0, st>>>(
            q, dummy, kc_layer, vc_layer, attn_gate, out, start_pos, max_seq, nH, nKV);
        return cudaGetLastError();
    }
    const dim3 grid((C + 7) / 8, nKV);
    k_attention_prefill_d256_fa2<false><<<grid, 256, 0, st>>>(
        q, dummy, kc_layer, vc_layer, attn_gate, out, start_pos, C, max_seq, nH);
    return cudaGetLastError();
}

// ============================================================================
// Part B.5: GPU-Resident Hybrid SpecDec Drafter (Suffix-Scan + 4-Way MXNG)
// ============================================================================

__device__ __forceinline__ uint32_t draft_seq_get(const uint32_t* __restrict__ d_hist,
                                                  uint32_t hist_start,
                                                  uint32_t L,
                                                  uint32_t next_tok,
                                                  uint32_t idx) {
    return (idx + 1u == L) ? next_tok : __ldg(&d_hist[hist_start + idx]);
}

__device__ __forceinline__ bool ngram_probe_warp0(const uint2* __restrict__ d_ngram_buckets,
                                                  uint32_t num_buckets_mask,
                                                  uint32_t active_vocab,
                                                  const uint32_t* __restrict__ s_tail,
                                                  uint32_t tail_len,
                                                  int lane,
                                                  uint32_t& out_tok,
                                                  uint32_t& out_conf) {
    bool hit = false;
    uint32_t cand_val = 0u;
    if (lane < 12) { // orders 5, 4, 3 only (order 2 disabled in Stage 2)
        const uint32_t order = 5u - static_cast<uint32_t>(lane >> 2);
        const uint32_t way   = static_cast<uint32_t>(lane & 3);
        if (tail_len >= order) {
            uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(order) * 0xBF58476D1CE4E5B9ULL);
            const uint32_t base = tail_len - order;
            for (uint32_t i = 0u; i < order; ++i) {
                const uint32_t tok = s_tail[base + i];
                h ^= static_cast<uint64_t>(tok) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
                h *= 0x94D049BB133111EBULL;
                h ^= (h >> 31);
            }
            const uint32_t bucket = static_cast<uint32_t>(h) & num_buckets_mask;
            const uint32_t key_fp = static_cast<uint32_t>(h >> 32) | 1u;
            const uint2 slot = __ldg(&d_ngram_buckets[(bucket << 2) + way]);
            if (slot.x == key_fp) {
                const uint32_t tok_id = slot.y & 0x3FFFFu;
                if (tok_id < active_vocab) {
                    hit = true;
                    cand_val = slot.y;
                }
            }
        }
    }
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, hit);
    if (mask == 0u) return false;
    const int winner_lane = __ffs(static_cast<int>(mask)) - 1;
    const uint32_t win_val = __shfl_sync(0xFFFFFFFFu, cand_val, winner_lane);
    out_tok  = win_val & 0x3FFFFu;
    out_conf = (win_val >> 18) & 0xFFu;
    return true;
}

__global__ void __launch_bounds__(256, 1)
k_specdec_draft_gpu(const uint32_t* __restrict__ d_hist,
                    uint32_t hist_start,
                    uint32_t hist_len,
                    uint32_t next_tok,
                    const uint2* __restrict__ d_ngram_buckets,
                    uint32_t num_buckets_mask,
                    uint32_t active_vocab,
                    int max_draft,
                    int accept_streak,
                    uint32_t* __restrict__ d_out) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (max_draft < 1) {
        if (tid == 0) d_out[0] = 0u;
        return;
    }
    if (max_draft > 3) max_draft = 3;

    const uint32_t L = (hist_len >= hist_start) ? ((hist_len - hist_start) + 1u) : 1u;

    __shared__ uint32_t s_best[8];
    __shared__ uint32_t s_tail[8]; // last <= 5 tokens + up to 2 virtual drafts

    // Stage 1: Parallel GPU History-Suffix-Scan over seq[0 .. L-2]
    uint32_t best_score = 0u;
    if (L >= 3u) {
        const uint32_t q0 = next_tok;
        const uint32_t q1 = __ldg(&d_hist[hist_start + L - 2u]);
        const uint32_t q2 = (L >= 3u) ? __ldg(&d_hist[hist_start + L - 3u]) : 0xFFFFFFFFu;
        const uint32_t q3 = (L >= 4u) ? __ldg(&d_hist[hist_start + L - 4u]) : 0xFFFFFFFFu;

        // pos is the end index of the candidate suffix in seq[0..L-2], so seq[pos+1] exists.
        for (uint32_t pos = static_cast<uint32_t>(tid); pos + 1u < L; pos += 256u) {
            if (__ldg(&d_hist[hist_start + pos]) != q0) continue;
            if (pos == 0u || __ldg(&d_hist[hist_start + pos - 1u]) != q1) continue;
            uint32_t mlen = 2u;
            if (pos >= 2u && L >= 3u && __ldg(&d_hist[hist_start + pos - 2u]) == q2) {
                mlen = 3u;
                if (pos >= 3u && L >= 4u && __ldg(&d_hist[hist_start + pos - 3u]) == q3) {
                    mlen = 4u;
                }
            }
            const uint32_t score = (mlen << 24) | (pos & 0x00FFFFFFu);
            if (score > best_score) best_score = score;
        }
    }

    // Warp reduction for max best_score
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, best_score, offset);
        if (other > best_score) best_score = other;
    }
    if (lane == 0) s_best[warp] = best_score;
    __syncthreads();

    if (warp != 0) return;

    uint32_t win_score = (lane < 8) ? s_best[lane] : 0u;
    for (int offset = 4; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, win_score, offset);
        if (other > win_score) win_score = other;
    }
    win_score = __shfl_sync(0xFFFFFFFFu, win_score, 0);

    const uint32_t best_len = win_score >> 24;
    const uint32_t best_pos = win_score & 0x00FFFFFFu;

    uint32_t nd = 0u;
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u;

    if (best_len >= 3u || (best_len == 2u && accept_streak > 0)) {
        if (lane == 0) {
            for (int d = 0; d < max_draft; ++d) {
                const uint32_t idx = best_pos + 1u + static_cast<uint32_t>(d);
                if (idx >= L) break;
                const uint32_t tok = draft_seq_get(d_hist, hist_start, L, next_tok, idx);
                if (tok >= active_vocab) break;
                if (nd == 0u) d0 = tok;
                else if (nd == 1u) d1 = tok;
                else d2 = tok;
                ++nd;
            }
        }
        nd = __shfl_sync(0xFFFFFFFFu, nd, 0);
        if (nd > 0u) {
            if (lane == 0) {
                d_out[0] = nd;
                d_out[1] = d0;
                d_out[2] = d1;
                d_out[3] = d2;
            }
            return;
        }
    }

    // Stage 2: Parallel 4-Way N-Gram Lookup in VRAM (if table loaded and Stage 1 found nothing)
    // High-precision gating: orders {5,4,3} only, max 2 drafts (B <= 3; B=4 exclusive to Stage 1).
    if (d_ngram_buckets != nullptr && L >= 3u) {
        const uint32_t tail_len = (L < 5u) ? L : 5u;
        if (lane < static_cast<int>(tail_len)) {
            s_tail[lane] = draft_seq_get(d_hist, hist_start, L, next_tok, L - tail_len + static_cast<uint32_t>(lane));
        }
        __syncwarp();

        uint32_t tok0 = 0u, conf0 = 0u;
        if (ngram_probe_warp0(d_ngram_buckets, num_buckets_mask, active_vocab,
                              s_tail, tail_len, lane, tok0, conf0) &&
            conf0 >= 166u) {
            nd = 1u;
            d0 = tok0;

            if (max_draft >= 2) {
                if (lane == 0) s_tail[tail_len] = tok0;
                __syncwarp();
                uint32_t tok1 = 0u, conf1 = 0u;
                if (ngram_probe_warp0(d_ngram_buckets, num_buckets_mask, active_vocab,
                                      s_tail, tail_len + 1u, lane, tok1, conf1) &&
                    conf1 >= 191u &&
                    (conf0 * conf1) >= (255u * 140u) &&
                    !(tok1 == tok0 && tok0 == next_tok)) {
                    nd = 2u;
                    d1 = tok1;
                }
            }
        }
    }

    if (lane == 0) {
        d_out[0] = nd;
        d_out[1] = d0;
        d_out[2] = d1;
        d_out[3] = d2;
    }
}

cudaError_t specdec_draft_gpu_v3(const uint32_t* d_hist,
                                 uint32_t hist_start,
                                 uint32_t hist_len,
                                 uint32_t next_tok,
                                 const uint2* d_ngram_buckets,
                                 uint32_t num_buckets_mask,
                                 uint32_t active_vocab,
                                 int max_draft,
                                 int accept_streak,
                                 uint32_t* d_out,
                                 cudaStream_t st) {
    k_specdec_draft_gpu<<<1, 256, 0, st>>>(
        d_hist, hist_start, hist_len, next_tok,
        d_ngram_buckets, num_buckets_mask, active_vocab,
        max_draft, accept_streak, d_out);
    return cudaGetLastError();
}

// ============================================================================
// Part C: Kernel Attributes, Spill & Occupancy Verification
// ============================================================================

int qwen35_kernels_check_attrs(bool verbose,
                               size_t* out_max_local_bytes,
                               size_t* out_max_total_smem,
                               int*    out_min_blocks_per_smm) {
    struct Entry {
        const char* name;
        const void* fn;
        int         threads;
        size_t      dyn_smem;
    };

    const Entry entries[] = {
        {"conv1d_silu_k4_decode_f32",       (const void*)k_conv1d_silu_k4_decode_f32,                 256, 0},
        {"conv1d_silu_k4_prefill_f32",      (const void*)k_conv1d_silu_k4_prefill_f32,                256, 0},
        {"conv1d_silu_k4_verify_f32",       (const void*)k_conv1d_silu_k4_verify_f32,                 256, 0},
        {"conv1d_k4_commit_f32",            (const void*)k_conv1d_k4_commit_f32,                      256, 0},
        {"deltanet_recurrence_rw",          (const void*)k_deltanet_recurrence_f32<true,  true>,      128, 0},
        {"deltanet_recurrence_ro_verify",   (const void*)k_deltanet_recurrence_f32<false, true>,      128, 0},
        {"deltanet_recurrence_commit",      (const void*)k_deltanet_recurrence_f32<true,  false>,     128, 0},
        {"deltanet_rmsnorm_gated_silu",     (const void*)k_deltanet_rmsnorm_gated_silu_f32,           128, 0},
        {"rope_table_qwen35",               (const void*)k_rope_table_qwen35,                          32, 0},
        {"qknorm_partial_rope_kv_hybrid",   (const void*)k_qknorm_partial_rope_kv_v3<true>,            32, 0},
        {"qknorm_partial_rope_kv_f32",      (const void*)k_qknorm_partial_rope_kv_v3<false>,           32, 0},
        {"attn_decode_d256_hybrid",         (const void*)k_attention_decode_d256<true>,               128, 0},
        {"attn_decode_d256_f32",            (const void*)k_attention_decode_d256<false>,              128, 0},
        {"attn_combine_d256",               (const void*)k_attention_combine_d256,                     32, 0},
        {"attn_verify_d256_hybrid_b2",      (const void*)k_attention_verify_d256<true,  2>,           128, 0},
        {"attn_verify_d256_hybrid_b3",      (const void*)k_attention_verify_d256<true,  3>,           128, 0},
        {"attn_verify_d256_hybrid_b4",      (const void*)k_attention_verify_d256<true,  4>,           128, 0},
        {"attn_verify_d256_f32_b2",         (const void*)k_attention_verify_d256<false, 2>,           128, 0},
        {"attn_verify_d256_f32_b3",         (const void*)k_attention_verify_d256<false, 3>,           128, 0},
        {"attn_verify_d256_f32_b4",         (const void*)k_attention_verify_d256<false, 4>,           128, 0},
        {"attn_prefill_d256_hybrid",        (const void*)k_attention_prefill_d256<true>,              256, 0},
        {"attn_prefill_d256_f32",           (const void*)k_attention_prefill_d256<false>,             256, 0},
        {"attn_prefill_d256_fa2_hybrid",    (const void*)k_attention_prefill_d256_fa2<true>,          256, 0},
        {"attn_prefill_d256_fa2_f32",       (const void*)k_attention_prefill_d256_fa2<false>,         256, 0},
        {"specdec_draft_gpu",               (const void*)k_specdec_draft_gpu,                         256, 0},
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
            std::printf("  %-32s thr=%3d  regs=%3d  smem=%5zu B  local=%4zu B  occ=%2d blk/SMM\n",
                        entries[i].name, entries[i].threads, attr.numRegs,
                        tot_smem, attr.localSizeBytes, occ);
        }
    }
    if (out_max_local_bytes)    *out_max_local_bytes    = max_local;
    if (out_max_total_smem)     *out_max_total_smem     = max_smem;
    if (out_min_blocks_per_smm) *out_min_blocks_per_smm = min_occ;
    return n;
}

} // namespace mxw_cuda
