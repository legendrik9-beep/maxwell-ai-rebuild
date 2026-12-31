// Maxwell-LLM Qwen3.5-4B CUDA sequence kernel verification & Quadro K620 benchmark suite.
// Verifies:
//   1. 0 B spill (localSizeBytes == 0), <= 32 KiB Smem, >= 2 CTAs/SMM on GM107 (sm_50)
//   2. Gated DeltaNet Conv1d + SiLU (Decode, Prefill, Verify + Commit rollback) vs exact CPU FP32
//   3. Gated DeltaNet Recurrence + RMSNormGated*SiLU (T=1, 37, 128, 512, Verify + Commit) vs CPU FP32
//   4. D=256 (1+w) QK-RMSNorm + Split-Half Partial-RoPE + HYBRID/FP32 KV-Write vs CPU
//   5. D=256 GQA-4:1 Attention Decode/Verify/Prefill in FP32 & HYBRID KV @ len=64, 257, 4096, 8192
//   6. Real Quadro K620 cudaEventRecord timings (single-layer + 24x DeltaNet / 8x Attention)
#include "kernels_qwen35.cuh"
#include "mxw_format.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(err__));                                              \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CHECK_TRUE(cond, ...)                                                                     \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                    \
            std::fprintf(stderr, "\n");                                                           \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace {

struct Rng {
    uint64_t s = 0xD1B54A32D192ED03ull;
    uint32_t u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * (static_cast<float>(u32() & 0xFFFFFFu) / 16777216.0f);
    }
};

uint16_t fp32_to_fp16_cpu(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t ab   = bits & 0x7FFFFFFFu;
    if (ab >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (ab < 0x38800000u)  return static_cast<uint16_t>(sign);
    const uint32_t exp  = (ab >> 23) - 112u;
    const uint32_t mant = ab & 0x007FFFFFu;
    const uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t rounded = ((exp << 10) | half_mant);
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) rounded += 1u;
    return static_cast<uint16_t>(sign | rounded);
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_TRUE(a.size() == b.size(), "Size mismatch %zu vs %zu", a.size(), b.size());
    return max_abs_diff(a.data(), b.data(), a.size());
}

// ============================================================================
// Exact CPU Reference Implementations (1:1 with src/cpu/cpu_engine.cpp)
// ============================================================================

void cpu_conv1d_silu_k4(const float* qkv_in, const float* conv_w, const float* conv_bias,
                        std::vector<float>& conv_state, std::vector<float>& qkv_out,
                        int T, int D_conv) {
    qkv_out.resize(static_cast<size_t>(T) * D_conv);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D_conv; ++d) {
            const float x = qkv_in[static_cast<size_t>(t) * D_conv + d];
            float& s0 = conv_state[0 * D_conv + d];
            float& s1 = conv_state[1 * D_conv + d];
            float& s2 = conv_state[2 * D_conv + d];
            const float* cw = conv_w + static_cast<size_t>(d) * 4u;
            float u = conv_bias ? conv_bias[d] : 0.0f;
            u += cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * x;
            s0 = s1;
            s1 = s2;
            s2 = x;
            qkv_out[static_cast<size_t>(t) * D_conv + d] = u / (1.0f + std::exp(-u));
        }
    }
}

void cpu_deltanet_step(const float* qkv_t, const float* ba_t, const float* z_t,
                       const float* A_log, const float* dt_bias, const float* norm_w,
                       std::vector<float>& S, float* out_t, float eps_l2, float eps_norm) {
    constexpr int Hk = 16, Hv = 32, Dk = 128, Dv = 128;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));

    std::vector<float> q(Hk * Dk), k(Hk * Dk);
    std::memcpy(q.data(), qkv_t, Hk * Dk * sizeof(float));
    std::memcpy(k.data(), qkv_t + 2048, Hk * Dk * sizeof(float));
    const float* v_base = qkv_t + 4096;

    for (int hk = 0; hk < Hk; ++hk) {
        double qss = 0.0, kss = 0.0;
        for (int i = 0; i < Dk; ++i) {
            qss += static_cast<double>(q[hk * Dk + i]) * q[hk * Dk + i];
            kss += static_cast<double>(k[hk * Dk + i]) * k[hk * Dk + i];
        }
        const float qinv = static_cast<float>(static_cast<double>(q_scale) / std::sqrt(qss + eps_l2));
        const float kinv = static_cast<float>(1.0 / std::sqrt(kss + eps_l2));
        for (int i = 0; i < Dk; ++i) {
            q[hk * Dk + i] *= qinv;
            k[hk * Dk + i] *= kinv;
        }
    }

    std::vector<float> kv_mem(Dv), delta(Dv), oh(Dv);
    for (int hv = 0; hv < Hv; ++hv) {
        const int hk = hv / 2;
        const float* qh = q.data() + hk * Dk;
        const float* kh = k.data() + hk * Dk;
        const float* vh = v_base + hv * Dv;
        const float* zh = z_t + hv * Dv;
        float* Sh = S.data() + static_cast<size_t>(hv) * Dk * Dv;

        const float beta = 1.0f / (1.0f + std::exp(-ba_t[hv]));
        const float u    = ba_t[32 + hv] + dt_bias[hv];
        const float sp   = (u > 20.0f) ? u : std::log1p(std::exp(u));
        const float decay = std::exp(-std::exp(A_log[hv]) * sp);

        std::fill(kv_mem.begin(), kv_mem.end(), 0.0f);
        for (int dk = 0; dk < Dk; ++dk) {
            float* row = Sh + dk * Dv;
            const float kd = kh[dk];
            for (int dv = 0; dv < Dv; ++dv) {
                row[dv] *= decay;
                kv_mem[dv] += row[dv] * kd;
            }
        }
        for (int dv = 0; dv < Dv; ++dv) delta[dv] = (vh[dv] - kv_mem[dv]) * beta;

        std::fill(oh.begin(), oh.end(), 0.0f);
        for (int dk = 0; dk < Dk; ++dk) {
            float* row = Sh + dk * Dv;
            const float kd = kh[dk];
            const float qd = qh[dk];
            for (int dv = 0; dv < Dv; ++dv) {
                row[dv] += kd * delta[dv];
                oh[dv] += row[dv] * qd;
            }
        }

        if (out_t) {
            double ss = 0.0;
            for (int dv = 0; dv < Dv; ++dv) ss += static_cast<double>(oh[dv]) * oh[dv];
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / Dv + eps_norm));
            float* dst = out_t + hv * Dv;
            for (int dv = 0; dv < Dv; ++dv) {
                const float g = zh[dv];
                dst[dv] = oh[dv] * inv * norm_w[dv] * (g / (1.0f + std::exp(-g)));
            }
        }
    }
}

struct CpuHybridKv {
    int nKV = 4, max_seq = 0;
    std::vector<int8_t>   k_rot;    // [nKV * max_seq, 64]
    std::vector<uint8_t>  k_pass;   // [nKV * max_seq, 96]
    std::vector<uint16_t> k_scales; // [nKV * max_seq, 8]
    std::vector<uint8_t>  v_data;   // [nKV * max_seq, 128]
    std::vector<uint16_t> v_scales; // [nKV * max_seq, 8]

    void init(int nkv, int mseq) {
        nKV = nkv; max_seq = mseq;
        const size_t slots = static_cast<size_t>(nKV) * max_seq;
        k_rot.assign(slots * 64u, 0);
        k_pass.assign(slots * 96u, 0);
        k_scales.assign(slots * 8u, 0);
        v_data.assign(slots * 128u, 0);
        v_scales.assign(slots * 8u, 0);
    }

    void store_head(int kvh, int pos, const float* kh, const float* vh) {
        const size_t slot = static_cast<size_t>(kvh) * max_seq + pos;
        int8_t*   kr  = k_rot.data()    + slot * 64u;
        uint8_t*  kp  = k_pass.data()   + slot * 96u;
        uint16_t* ksc = k_scales.data() + slot * 8u;
        uint8_t*  vd  = v_data.data()   + slot * 128u;
        uint16_t* vsc = v_scales.data() + slot * 8u;

        for (int b = 0; b < 2; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(kh[b * 32 + i]));
            const uint16_t sf16 = fp32_to_fp16_cpu(amax / 127.0f);
            ksc[b] = sf16;
            const float s = mxw_fp16_to_fp32(sf16);
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::rint(kh[b * 32 + i] * inv));
                kr[b * 32 + i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
        for (int b = 0; b < 6; ++b) {
            const float* kb = kh + 64 + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(kb[i]));
            const uint16_t sf16 = fp32_to_fp16_cpu(amax / 7.0f);
            ksc[2 + b] = sf16;
            const float s = mxw_fp16_to_fp32(sf16);
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            for (int i = 0; i < 16; ++i) {
                int q0 = std::max(-8, std::min(7, static_cast<int>(std::rint(kb[2 * i] * inv)))) + 8;
                int q1 = std::max(-8, std::min(7, static_cast<int>(std::rint(kb[2 * i + 1] * inv)))) + 8;
                kp[b * 16 + i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
        for (int b = 0; b < 8; ++b) {
            const float* vb = vh + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vb[i]));
            const uint16_t sf16 = fp32_to_fp16_cpu(amax / 7.0f);
            vsc[b] = sf16;
            const float s = mxw_fp16_to_fp32(sf16);
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            for (int i = 0; i < 16; ++i) {
                int q0 = std::max(-8, std::min(7, static_cast<int>(std::rint(vb[2 * i] * inv)))) + 8;
                int q1 = std::max(-8, std::min(7, static_cast<int>(std::rint(vb[2 * i + 1] * inv)))) + 8;
                vd[b * 16 + i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }

    void dequant_k(int kvh, int pos, float out[256]) const {
        const size_t slot = static_cast<size_t>(kvh) * max_seq + pos;
        const int8_t*   kr  = k_rot.data()    + slot * 64u;
        const uint8_t*  kp  = k_pass.data()   + slot * 96u;
        const uint16_t* ksc = k_scales.data() + slot * 8u;
        for (int b = 0; b < 2; ++b) {
            const float s = mxw_fp16_to_fp32(ksc[b]);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = static_cast<float>(kr[b * 32 + i]) * s;
        }
        for (int b = 0; b < 6; ++b) {
            const float s = mxw_fp16_to_fp32(ksc[2 + b]);
            for (int i = 0; i < 16; ++i) {
                const uint8_t pk = kp[b * 16 + i];
                out[64 + b * 32 + 2 * i + 0] = static_cast<float>(static_cast<int>(pk & 0xFu) - 8) * s;
                out[64 + b * 32 + 2 * i + 1] = static_cast<float>(static_cast<int>(pk >> 4) - 8) * s;
            }
        }
    }

    void dequant_v(int kvh, int pos, float out[256]) const {
        const size_t slot = static_cast<size_t>(kvh) * max_seq + pos;
        const uint8_t*  vd  = v_data.data()   + slot * 128u;
        const uint16_t* vsc = v_scales.data() + slot * 8u;
        for (int b = 0; b < 8; ++b) {
            const float s = mxw_fp16_to_fp32(vsc[b]);
            for (int i = 0; i < 16; ++i) {
                const uint8_t pk = vd[b * 16 + i];
                out[b * 32 + 2 * i + 0] = static_cast<float>(static_cast<int>(pk & 0xFu) - 8) * s;
                out[b * 32 + 2 * i + 1] = static_cast<float>(static_cast<int>(pk >> 4) - 8) * s;
            }
        }
    }
};

struct DevHybridKv {
    mxw_cuda::HybridKvPointers ptrs{};
    size_t total_slots = 0;
    void alloc(size_t slots) {
        free_all();
        total_slots = slots;
        CUDA_CHECK(cudaMalloc(&ptrs.k_rot,    slots * 64u));
        CUDA_CHECK(cudaMalloc(&ptrs.k_pass,   slots * 96u));
        CUDA_CHECK(cudaMalloc(&ptrs.k_scales, slots * 8u * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&ptrs.v_data,   slots * 128u));
        CUDA_CHECK(cudaMalloc(&ptrs.v_scales, slots * 8u * sizeof(uint16_t)));
    }
    void upload(const CpuHybridKv& cpu) {
        CUDA_CHECK(cudaMemcpy(ptrs.k_rot,    cpu.k_rot.data(),    cpu.k_rot.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ptrs.k_pass,   cpu.k_pass.data(),   cpu.k_pass.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ptrs.k_scales, cpu.k_scales.data(), cpu.k_scales.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ptrs.v_data,   cpu.v_data.data(),   cpu.v_data.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ptrs.v_scales, cpu.v_scales.data(), cpu.v_scales.size() * 2, cudaMemcpyHostToDevice));
    }
    void download(CpuHybridKv& cpu) const {
        CUDA_CHECK(cudaMemcpy(cpu.k_rot.data(),    ptrs.k_rot,    cpu.k_rot.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cpu.k_pass.data(),   ptrs.k_pass,   cpu.k_pass.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cpu.k_scales.data(), ptrs.k_scales, cpu.k_scales.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cpu.v_data.data(),   ptrs.v_data,   cpu.v_data.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cpu.v_scales.data(), ptrs.v_scales, cpu.v_scales.size() * 2, cudaMemcpyDeviceToHost));
    }
    void free_all() {
        if (ptrs.k_rot)    cudaFree(ptrs.k_rot);
        if (ptrs.k_pass)   cudaFree(ptrs.k_pass);
        if (ptrs.k_scales) cudaFree(ptrs.k_scales);
        if (ptrs.v_data)   cudaFree(ptrs.v_data);
        if (ptrs.v_scales) cudaFree(ptrs.v_scales);
        ptrs = {};
        total_slots = 0;
    }
    ~DevHybridKv() { free_all(); }
};

void cpu_qknorm_partial_rope(float* vec, const float* norm_w, const float* cs_c, float eps) {
    if (norm_w) {
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) ss += static_cast<double>(vec[d]) * vec[d];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / 256.0 + eps));
        for (int d = 0; d < 256; ++d) vec[d] = vec[d] * inv * (1.0f + norm_w[d]);
    }
    for (int j = 0; j < 32; ++j) {
        const float x0 = vec[j];
        const float x1 = vec[j + 32];
        const float c  = cs_c[j];
        const float s  = cs_c[32 + j];
        vec[j]      = x0 * c - x1 * s;
        vec[j + 32] = x1 * c + x0 * s;
    }
}

void cpu_attention_token(const float* q_t, const float* gate_t,
                         const CpuHybridKv* hyb, const float* kc_f32, const float* vc_f32,
                         int len, int max_seq, int nH, int nKV, float* out_t) {
    const int G = nH / nKV;
    const float scale = 1.0f / std::sqrt(256.0f);
    std::vector<float> scores(len);
    float kd[256], vd[256];

    for (int h = 0; h < nH; ++h) {
        const int kvh = h / G;
        const float* qh = q_t + h * 256;
        float mx = -INFINITY;
        for (int t = 0; t < len; ++t) {
            const float* kp = nullptr;
            if (hyb) {
                hyb->dequant_k(kvh, t, kd);
                kp = kd;
            } else {
                kp = kc_f32 + (static_cast<size_t>(kvh) * max_seq + t) * 256u;
            }
            double dot = 0.0;
            for (int d = 0; d < 256; ++d) dot += static_cast<double>(qh[d]) * kp[d];
            const float sc = static_cast<float>(dot) * scale;
            scores[t] = sc;
            if (sc > mx) mx = sc;
        }
        double sum_e = 0.0;
        for (int t = 0; t < len; ++t) {
            const float e = std::exp(scores[t] - mx);
            scores[t] = e;
            sum_e += e;
        }
        const float inv_s = static_cast<float>(1.0 / sum_e);
        double acc[256];
        std::fill(acc, acc + 256, 0.0);
        for (int t = 0; t < len; ++t) {
            const float p = scores[t] * inv_s;
            const float* vp = nullptr;
            if (hyb) {
                hyb->dequant_v(kvh, t, vd);
                vp = vd;
            } else {
                vp = vc_f32 + (static_cast<size_t>(kvh) * max_seq + t) * 256u;
            }
            for (int d = 0; d < 256; ++d) acc[d] += static_cast<double>(p) * vp[d];
        }
        float* oh = out_t + h * 256;
        for (int d = 0; d < 256; ++d) {
            float val = static_cast<float>(acc[d]);
            if (gate_t) {
                const float g = gate_t[h * 256 + d];
                val *= 1.0f / (1.0f + std::exp(-g));
            }
            oh[d] = val;
        }
    }
}

// ============================================================================
// Test 1: Spill & Occupancy Gate
// ============================================================================
void test_spill_and_occupancy() {
    std::printf("=== [1] Spill, Shared Memory & Occupancy Gate ===\n");
    size_t max_local = 0, max_smem = 0;
    int min_occ = 0;
    const int n = mxw_cuda::qwen35_kernels_check_attrs(true, &max_local, &max_smem, &min_occ);
    std::printf("  Summary (%d kernels): max_local=%zu B, max_smem=%zu B, min_occ=%d blk/SMM\n",
                n, max_local, max_smem, min_occ);
    CHECK_TRUE(max_local == 0, "Register spill detected: max_local=%zu B", max_local);
    CHECK_TRUE(max_smem <= 32768, "Shared memory > 32 KiB: %zu B", max_smem);
    CHECK_TRUE(min_occ >= 2, "Occupancy < 2 blk/SMM: %d", min_occ);
    std::printf("  PASS [1]\n\n");
}

// ============================================================================
// Test 2: Gated DeltaNet Numerics & Rollback Tests
// ============================================================================
void test_deltanet_conv1d() {
    std::printf("=== [2a] Gated DeltaNet Conv1d (k=4) + SiLU + SpecDec Verify/Commit ===\n");
    Rng rng;
    constexpr int D = 8192;
    constexpr int T = 128;

    std::vector<float> h_in(T * D), h_w(D * 4), h_bias(D), h_s0(3 * D);
    for (float& x : h_in)   x = rng.f32(-1.5f, 1.5f);
    for (float& x : h_w)    x = rng.f32(-0.5f, 0.5f);
    for (float& x : h_bias) x = rng.f32(-0.2f, 0.2f);
    for (float& x : h_s0)   x = rng.f32(-1.0f, 1.0f);

    // CPU reference
    std::vector<float> cpu_state = h_s0, cpu_out;
    cpu_conv1d_silu_k4(h_in.data(), h_w.data(), h_bias.data(), cpu_state, cpu_out, T, D);

    float *d_in, *d_w, *d_bias, *d_st, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,   T * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w,    D * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st,   3 * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,  T * D * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in,   h_in.data(),   T * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w,    h_w.data(),    D * 4 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), D * sizeof(float),     cudaMemcpyHostToDevice));

    // GPU Prefill (T=128)
    CUDA_CHECK(cudaMemcpy(d_st, h_s0.data(), 3 * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::conv1d_silu_k4_prefill_f32(d_in, d_w, d_bias, d_st, d_out, T, D));
    std::vector<float> gpu_pre_out(T * D), gpu_pre_st(3 * D);
    CUDA_CHECK(cudaMemcpy(gpu_pre_out.data(), d_out, T * D * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_pre_st.data(),  d_st,  3 * D * sizeof(float), cudaMemcpyDeviceToHost));

    const float err_pre_out = max_abs_diff(gpu_pre_out, cpu_out);
    const float err_pre_st  = max_abs_diff(gpu_pre_st, cpu_state);
    std::printf("  Conv1d Prefill(T=128) vs CPU: out_err=%.3e, state_err=%.3e\n", err_pre_out, err_pre_st);
    CHECK_TRUE(err_pre_out < 1e-5f && err_pre_st == 0.0f, "Conv1d prefill mismatch");

    // GPU Step-by-Step Decode (128x in-place)
    CUDA_CHECK(cudaMemcpy(d_st,  h_s0.data(), 3 * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out, h_in.data(), T * D * sizeof(float), cudaMemcpyHostToDevice));
    for (int t = 0; t < T; ++t) {
        float* ptr = d_out + static_cast<size_t>(t) * D;
        CUDA_CHECK(mxw_cuda::conv1d_silu_k4_decode_f32(ptr, d_w, d_bias, d_st, ptr, D));
    }
    std::vector<float> gpu_dec_out(T * D), gpu_dec_st(3 * D);
    CUDA_CHECK(cudaMemcpy(gpu_dec_out.data(), d_out, T * D * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_dec_st.data(),  d_st,  3 * D * sizeof(float), cudaMemcpyDeviceToHost));
    const float err_dec_out = max_abs_diff(gpu_dec_out, cpu_out);
    const float err_dec_st  = max_abs_diff(gpu_dec_st, cpu_state);
    std::printf("  Conv1d 128x Decode(in-place) vs CPU: out_err=%.3e, state_err=%.3e\n", err_dec_out, err_dec_st);
    CHECK_TRUE(err_dec_out < 1e-5f && err_dec_st == 0.0f, "Conv1d decode mismatch");

    // Verify (B=4) non-mutation + Commit (n_commit = 1, 2, 3, 4) across 24 layers
    constexpr int L_ssm = 24;
    constexpr int B = 4;
    float *d_ring, *d_st_all;
    CUDA_CHECK(cudaMalloc(&d_ring,   L_ssm * mxw_cuda::kQwen35ConvRingRows * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st_all, L_ssm * 3 * D * sizeof(float)));

    std::vector<float> h_st_all(L_ssm * 3 * D);
    for (int l = 0; l < L_ssm; ++l) std::memcpy(h_st_all.data() + l * 3 * D, h_s0.data(), 3 * D * sizeof(float));

    for (int n_commit = 1; n_commit <= 4; ++n_commit) {
        CUDA_CHECK(cudaMemcpy(d_st_all, h_st_all.data(), h_st_all.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int l = 0; l < L_ssm; ++l) {
            CUDA_CHECK(mxw_cuda::conv1d_silu_k4_verify_f32(
                d_in, d_w, d_bias,
                d_st_all + static_cast<size_t>(l) * 3 * D,
                d_ring   + static_cast<size_t>(l) * mxw_cuda::kQwen35ConvRingRows * D,
                d_out, B, D));
        }
        // Check non-mutation of conv_state
        std::vector<float> st_after_verify(L_ssm * 3 * D);
        CUDA_CHECK(cudaMemcpy(st_after_verify.data(), d_st_all, st_after_verify.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_TRUE(max_abs_diff(st_after_verify, h_st_all) == 0.0f, "Conv1d verify mutated conv_state!");

        // Check verify outputs match first B tokens of CPU
        std::vector<float> ver_out(B * D);
        CUDA_CHECK(cudaMemcpy(ver_out.data(), d_out, B * D * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_TRUE(max_abs_diff(ver_out.data(), cpu_out.data(), B * D) < 1e-5f, "Conv1d verify output mismatch");

        // Commit n_commit steps in 1 launch over all 24 layers
        CUDA_CHECK(mxw_cuda::conv1d_k4_commit_f32(d_ring, d_st_all, L_ssm, n_commit, D));
        std::vector<float> st_after_commit(L_ssm * 3 * D);
        CUDA_CHECK(cudaMemcpy(st_after_commit.data(), d_st_all, st_after_commit.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> exp_st = h_s0, exp_out;
        cpu_conv1d_silu_k4(h_in.data(), h_w.data(), h_bias.data(), exp_st, exp_out, n_commit, D);
        for (int l = 0; l < L_ssm; ++l) {
            const float diff = max_abs_diff(st_after_commit.data() + l * 3 * D, exp_st.data(), 3 * D);
            CHECK_TRUE(diff == 0.0f, "Conv1d commit(n=%d, layer=%d) state diff=%.3e", n_commit, l, diff);
        }
    }
    std::printf("  Conv1d Verify(B=4) non-mutation & Commit(n=1..4, 24 layers): diff=0.000e+00 (exact)\n");

    cudaFree(d_ring); cudaFree(d_st_all);
    cudaFree(d_in); cudaFree(d_w); cudaFree(d_bias); cudaFree(d_st); cudaFree(d_out);
    std::printf("  PASS [2a]\n\n");
}

void test_deltanet_recurrence() {
    std::printf("=== [2b] Gated DeltaNet Recurrence + RMSNormGated*SiLU (T=1, 37, 128, 512, Rollback) ===\n");
    Rng rng;
    constexpr int S_elems = 32 * 128 * 128;
    constexpr int T_max = 512;

    std::vector<float> h_qkv(T_max * 8192), h_ba(T_max * 64), h_z(T_max * 4096);
    std::vector<float> h_alog(32), h_dtbias(32), h_normw(128), h_S0(S_elems);
    for (float& x : h_qkv)    x = rng.f32(-0.8f, 0.8f);
    for (float& x : h_ba)     x = rng.f32(-1.5f, 1.5f);
    for (float& x : h_z)      x = rng.f32(-1.5f, 1.5f);
    for (float& x : h_alog)   x = rng.f32(-3.0f, -0.5f);
    for (float& x : h_dtbias) x = rng.f32(-0.5f, 0.5f);
    for (float& x : h_normw)  x = rng.f32(0.5f, 1.5f);
    for (float& x : h_S0)     x = rng.f32(-0.1f, 0.1f);
    // Force head 0 to be a slow-decay memory head (1 - gamma ~ 1e-4) to catch FP16 decay stagnation!
    h_alog[0] = -8.5f;
    h_dtbias[0] = -0.5f;

    auto f32_to_fp16_bits = [](float f) -> uint16_t {
        uint32_t x; std::memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
    };
    auto fp16_bits_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t x;
        if (exp == 0) {
            if (mant == 0) x = sign;
            else {
                int e = -14;
                while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
                mant &= 0x3FFu;
                x = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            x = sign | 0x7F800000u | (mant << 13);
        } else {
            x = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float f; std::memcpy(&f, &x, 4); return f;
    };
    auto pack_s_fp16 = [&](const std::vector<float>& src) {
        std::vector<uint16_t> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_fp16_bits(src[i]);
        return dst;
    };
    auto unpack_s_fp16 = [&](const std::vector<uint16_t>& src, const std::vector<float>& alpha) {
        std::vector<float> dst(src.size());
        const size_t head_sz = 128u * 128u;
        for (size_t h = 0; h < 32u; ++h) {
            const float a = alpha[h];
            for (size_t i = 0; i < head_sz; ++i) {
                dst[h * head_sz + i] = fp16_bits_to_f32(src[h * head_sz + i]) * a;
            }
        }
        return dst;
    };
    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? static_cast<float>(dot / std::sqrt(na * nb)) : 0.0f;
    };
    const std::vector<uint16_t> h_S0_h = pack_s_fp16(h_S0);
    std::vector<float> h_S0_q(S_elems);
    for (size_t i = 0; i < S_elems; ++i) h_S0_q[i] = fp16_bits_to_f32(h_S0_h[i]);

    float *d_qkv, *d_ba, *d_z, *d_alog, *d_dtbias, *d_normw, *d_alpha, *d_oraw, *d_out;
    uint16_t* d_S;
    CUDA_CHECK(cudaMalloc(&d_qkv,    T_max * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ba,     T_max * 64   * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z,      T_max * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alog,   32           * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dtbias, 32           * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_normw,  128          * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_S,      S_elems      * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_alpha,  32           * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_oraw,   T_max * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,    T_max * 4096 * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_qkv,    h_qkv.data(),    h_qkv.size()    * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ba,     h_ba.data(),     h_ba.size()     * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z,      h_z.data(),      h_z.size()      * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alog,   h_alog.data(),   h_alog.size()   * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dtbias, h_dtbias.data(), h_dtbias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_normw,  h_normw.data(),  h_normw.size()  * sizeof(float), cudaMemcpyHostToDevice));

    // Test T = 16, 37, 128, 512 (Prefill vs CPU and T=512 x B=1 Decode vs CPU with slow-decay head 0!)
    const int test_Ts[] = {16, 37, 128, 512};
    for (int T : test_Ts) {
        std::vector<float> cpu_S = h_S0_q;
        std::vector<float> cpu_out(T * 4096);
        for (int t = 0; t < T; ++t) {
            cpu_deltanet_step(h_qkv.data() + t * 8192, h_ba.data() + t * 64, h_z.data() + t * 4096,
                              h_alog.data(), h_dtbias.data(), h_normw.data(),
                              cpu_S, cpu_out.data() + t * 4096, 1e-6f, 1e-6f);
        }

        // GPU Prefill(T)
        CUDA_CHECK(cudaMemcpy(d_S, h_S0_h.data(), S_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(mxw_cuda::deltanet_alpha_init_f32(d_alpha, 32));
        CUDA_CHECK(mxw_cuda::deltanet_recurrence_f32(d_qkv, d_ba, d_alog, d_dtbias, d_S, d_alpha, d_oraw, T, true));
        CUDA_CHECK(mxw_cuda::deltanet_rmsnorm_gated_silu_f32(d_oraw, d_z, d_normw, d_out, T));
        std::vector<float> gpu_out(T * 4096), gpu_alpha(32);
        std::vector<uint16_t> gpu_Sh(S_elems);
        CUDA_CHECK(cudaMemcpy(gpu_out.data(),   d_out,   T * 4096 * sizeof(float),    cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_Sh.data(),    d_S,     S_elems  * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_alpha.data(), d_alpha, 32       * sizeof(float),    cudaMemcpyDeviceToHost));
        const std::vector<float> gpu_S = unpack_s_fp16(gpu_Sh, gpu_alpha);

        const float err_out = max_abs_diff(gpu_out, cpu_out);
        const float err_S   = max_abs_diff(gpu_S, cpu_S);
        const float cos_out = cosine_sim(gpu_out, cpu_out);
        std::printf("  DeltaNet FP16 Prefill(T=%3d) vs CPU: out_err=%.3e (cos=%.6f), state_err=%.3e\n",
                    T, err_out, cos_out, err_S);
        CHECK_TRUE(err_out < 5e-3f && err_S < 5e-3f && cos_out > 0.9999f,
                   "DeltaNet T=%d mismatch (out=%.3e, S=%.3e, cos=%.6f)", T, err_out, err_S, cos_out);

        // Compare against T x single-step Decode(B=1) including T=512 (slow-decay anti-stagnation test!)
        if (T == 16 || T == 512) {
            CUDA_CHECK(cudaMemcpy(d_S, h_S0_h.data(), S_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(mxw_cuda::deltanet_alpha_init_f32(d_alpha, 32));
            for (int t = 0; t < T; ++t) {
                CUDA_CHECK(mxw_cuda::deltanet_recurrence_f32(
                    d_qkv + t * 8192, d_ba + t * 64, d_alog, d_dtbias, d_S, d_alpha, d_oraw + t * 4096, 1, true));
                CUDA_CHECK(mxw_cuda::deltanet_rmsnorm_gated_silu_f32(
                    d_oraw + t * 4096, d_z + t * 4096, d_normw, d_out + t * 4096, 1));
            }
            std::vector<float> dec_out(T * 4096), dec_alpha(32);
            std::vector<uint16_t> dec_Sh(S_elems);
            CUDA_CHECK(cudaMemcpy(dec_out.data(),   d_out,   T * 4096 * sizeof(float),    cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dec_Sh.data(),    d_S,     S_elems  * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(dec_alpha.data(), d_alpha, 32       * sizeof(float),    cudaMemcpyDeviceToHost));
            const std::vector<float> dec_S = unpack_s_fp16(dec_Sh, dec_alpha);

            const float derr_out = max_abs_diff(dec_out, cpu_out);
            const float derr_S   = max_abs_diff(dec_S, cpu_S);
            const float dcos_out = cosine_sim(dec_out, cpu_out);
            std::printf("  DeltaNet FP16 %dx Decode(B=1) vs CPU: out_err=%.3e (cos=%.6f), state_err=%.3e, alpha[0]=%.6f\n",
                        T, derr_out, dcos_out, derr_S, dec_alpha[0]);
            CHECK_TRUE(derr_S < 5e-3f && dcos_out > 0.9999f && derr_out < 2e-2f,
                       "DeltaNet FP16 decode vs CPU mismatch (out=%.3e, S=%.3e, cos=%.6f)", derr_out, derr_S, dcos_out);
        }
    }

    // SpecDec Verify (B=4, write_state=false) + Rollback check + Replay-Commit (n_commit=2)
    CUDA_CHECK(cudaMemcpy(d_S, h_S0_h.data(), S_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::deltanet_alpha_init_f32(d_alpha, 32));
    CUDA_CHECK(mxw_cuda::deltanet_recurrence_f32(d_qkv, d_ba, d_alog, d_dtbias, d_S, d_alpha, d_oraw, 4, false));
    CUDA_CHECK(mxw_cuda::deltanet_rmsnorm_gated_silu_f32(d_oraw, d_z, d_normw, d_out, 4));
    std::vector<uint16_t> S_after_verify_h(S_elems);
    std::vector<float> a_after_verify(32);
    CUDA_CHECK(cudaMemcpy(S_after_verify_h.data(), d_S,     S_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(a_after_verify.data(),   d_alpha, 32      * sizeof(float),    cudaMemcpyDeviceToHost));
    const bool ver_mut_ok = (S_after_verify_h == h_S0_h) &&
                            std::all_of(a_after_verify.begin(), a_after_verify.end(), [](float v){ return v == 1.0f; });
    CHECK_TRUE(ver_mut_ok, "DeltaNet verify mutated FP16 S_0 or alpha!");

    // Replay-Commit n_commit = 2
    CUDA_CHECK(mxw_cuda::deltanet_commit_verify_f32(d_qkv, d_ba, d_alog, d_dtbias, d_S, d_alpha, 1, 4, 2));
    std::vector<uint16_t> S_after_commit_h(S_elems);
    std::vector<float> a_after_commit(32);
    CUDA_CHECK(cudaMemcpy(S_after_commit_h.data(), d_S,     S_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(a_after_commit.data(),   d_alpha, 32      * sizeof(float),    cudaMemcpyDeviceToHost));
    const std::vector<float> S_after_commit = unpack_s_fp16(S_after_commit_h, a_after_commit);

    // Compare against 2 regular B=1 GPU steps
    CUDA_CHECK(cudaMemcpy(d_S, h_S0_h.data(), S_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::deltanet_alpha_init_f32(d_alpha, 32));
    for (int t = 0; t < 2; ++t) {
        CUDA_CHECK(mxw_cuda::deltanet_recurrence_f32(
            d_qkv + t * 8192, d_ba + t * 64, d_alog, d_dtbias, d_S, d_alpha, d_oraw + t * 4096, 1, true));
    }
    std::vector<uint16_t> S_ref2_h(S_elems);
    std::vector<float> a_ref2(32);
    CUDA_CHECK(cudaMemcpy(S_ref2_h.data(), d_S,     S_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(a_ref2.data(),   d_alpha, 32      * sizeof(float),    cudaMemcpyDeviceToHost));
    const std::vector<float> S_ref2 = unpack_s_fp16(S_ref2_h, a_ref2);
    const float commit_err = max_abs_diff(S_after_commit, S_ref2);
    std::printf("  DeltaNet Verify(B=4) non-mutation: %s | Commit(n=2) vs 2x B=1: state_err=%.3e\n",
                ver_mut_ok ? "exact 0" : "FAIL", commit_err);
    CHECK_TRUE(commit_err < 1e-3f, "DeltaNet commit mismatch: %.3e", commit_err);

    cudaFree(d_qkv); cudaFree(d_ba); cudaFree(d_z);
    cudaFree(d_alog); cudaFree(d_dtbias); cudaFree(d_normw);
    cudaFree(d_S); cudaFree(d_alpha); cudaFree(d_oraw); cudaFree(d_out);
    std::printf("  PASS [2b]\n\n");
}

// ============================================================================
// Test 3: D = 256 Partial-RoPE, HYBRID-KV Write & GQA-4:1 Attention Tests
// ============================================================================
void test_d256_attention() {
    std::printf("=== [3] D=256 Partial-RoPE, HYBRID/FP32 KV-Write & GQA-4:1 Attention ===\n");
    Rng rng;
    constexpr int nH = 16, nKV = 4, D = 256;
    constexpr int max_seq = 8192;

    // 3a. RoPE table + QK-Norm + Split-Half Partial-RoPE + HYBRID/FP32 KV Write
    std::vector<double> h_inv_freq(32);
    for (int j = 0; j < 32; ++j) {
        h_inv_freq[j] = 1.0 / std::pow(10000000.0, static_cast<double>(2 * j) / 64.0);
    }
    double* d_inv_freq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_inv_freq, 32 * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_inv_freq, h_inv_freq.data(), 32 * sizeof(double), cudaMemcpyHostToDevice));

    constexpr int C_rope = 16;
    const int start_p = 4091;
    float* d_cs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cs, C_rope * 64 * sizeof(float)));
    CUDA_CHECK(mxw_cuda::rope_table_qwen35_batched(start_p, C_rope, d_inv_freq, d_cs));
    std::vector<float> h_cs(C_rope * 64), cpu_cs(C_rope * 64);
    CUDA_CHECK(cudaMemcpy(h_cs.data(), d_cs, C_rope * 64 * sizeof(float), cudaMemcpyDeviceToHost));
    for (int c = 0; c < C_rope; ++c) {
        for (int j = 0; j < 32; ++j) {
            const double a = static_cast<double>(start_p + c) * h_inv_freq[j];
            cpu_cs[c * 64 + j]      = static_cast<float>(std::cos(a));
            cpu_cs[c * 64 + 32 + j] = static_cast<float>(std::sin(a));
        }
    }
    const float rope_err = max_abs_diff(h_cs, cpu_cs);
    std::printf("  Partial-RoPE table (pos=%d..%d) vs CPU: max_err=%.3e\n", start_p, start_p + C_rope - 1, rope_err);
    CHECK_TRUE(rope_err < 1e-6f, "RoPE table mismatch: %.3e", rope_err);

    // Test qknorm_partial_rope_kv (both FP32 and HYBRID)
    std::vector<float> h_q(C_rope * nH * D), h_k(C_rope * nKV * D), h_v(C_rope * nKV * D);
    std::vector<float> h_qn(D), h_kn(D);
    for (float& x : h_q)  x = rng.f32(-1.5f, 1.5f);
    for (float& x : h_k)  x = rng.f32(-1.5f, 1.5f);
    for (float& x : h_v)  x = rng.f32(-1.5f, 1.5f);
    for (float& x : h_qn) x = rng.f32(-0.3f, 0.3f);
    for (float& x : h_kn) x = rng.f32(-0.3f, 0.3f);

    std::vector<float> cpu_q = h_q;
    std::vector<float> cpu_kc_small(nKV * C_rope * D), cpu_vc_small(nKV * C_rope * D);
    CpuHybridKv cpu_hyb_small;
    cpu_hyb_small.init(nKV, C_rope);
    for (int c = 0; c < C_rope; ++c) {
        for (int h = 0; h < nH; ++h) {
            cpu_qknorm_partial_rope(cpu_q.data() + (c * nH + h) * D, h_qn.data(), cpu_cs.data() + c * 64, 1e-6f);
        }
        for (int kvh = 0; kvh < nKV; ++kvh) {
            std::vector<float> kh(D);
            std::memcpy(kh.data(), h_k.data() + (c * nKV + kvh) * D, D * sizeof(float));
            cpu_qknorm_partial_rope(kh.data(), h_kn.data(), cpu_cs.data() + c * 64, 1e-6f);
            const float* vh = h_v.data() + (c * nKV + kvh) * D;
            std::memcpy(cpu_kc_small.data() + (kvh * C_rope + c) * D, kh.data(), D * sizeof(float));
            std::memcpy(cpu_vc_small.data() + (kvh * C_rope + c) * D, vh, D * sizeof(float));
            cpu_hyb_small.store_head(kvh, c, kh.data(), vh);
        }
    }

    float *d_q, *d_k, *d_v, *d_qn, *d_kn, *d_kc_s, *d_vc_s;
    CUDA_CHECK(cudaMalloc(&d_q,    h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k,    h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v,    h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qn,   D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kn,   D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc_s, cpu_kc_small.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vc_s, cpu_vc_small.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_k,  h_k.data(),  h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v,  h_v.data(),  h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    // FP32 KV write
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::qknorm_partial_rope_kv_f32_v3(
        d_q, d_k, d_v, d_qn, d_kn, d_cs, d_kc_s, d_vc_s, 0, C_rope, C_rope, nH, nKV, 1e-6f));
    std::vector<float> gpu_q(h_q.size()), gpu_kc_s(cpu_kc_small.size()), gpu_vc_s(cpu_vc_small.size());
    CUDA_CHECK(cudaMemcpy(gpu_q.data(),    d_q,    gpu_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_kc_s.data(), d_kc_s, gpu_kc_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_vc_s.data(), d_vc_s, gpu_vc_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const float q_err = max_abs_diff(gpu_q, cpu_q);
    const float k_err = max_abs_diff(gpu_kc_s, cpu_kc_small);
    const float v_err = max_abs_diff(gpu_vc_s, cpu_vc_small);
    std::printf("  QK-Norm+PartialRoPE+FP32-KV: q_err=%.3e, k_err=%.3e, v_err=%.3e\n", q_err, k_err, v_err);
    CHECK_TRUE(q_err < 1e-5f && k_err < 1e-5f && v_err == 0.0f, "FP32 QK-Norm/RoPE mismatch");

    // HYBRID KV write
    DevHybridKv dev_hyb_small;
    dev_hyb_small.alloc(static_cast<size_t>(nKV) * C_rope);
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::qknorm_partial_rope_kv_hybrid_v3(
        d_q, d_k, d_v, d_qn, d_kn, d_cs, dev_hyb_small.ptrs, 0, C_rope, C_rope, nH, nKV, 1e-6f));
    CpuHybridKv gpu_hyb_small;
    gpu_hyb_small.init(nKV, C_rope);
    dev_hyb_small.download(gpu_hyb_small);

    float hyb_k_dq_err = 0.0f, hyb_v_dq_err = 0.0f;
    for (int kvh = 0; kvh < nKV; ++kvh) {
        for (int c = 0; c < C_rope; ++c) {
            float ck[256], gk[256], cv[256], gv[256];
            cpu_hyb_small.dequant_k(kvh, c, ck); gpu_hyb_small.dequant_k(kvh, c, gk);
            cpu_hyb_small.dequant_v(kvh, c, cv); gpu_hyb_small.dequant_v(kvh, c, gv);
            hyb_k_dq_err = std::max(hyb_k_dq_err, max_abs_diff(ck, gk, 256));
            hyb_v_dq_err = std::max(hyb_v_dq_err, max_abs_diff(cv, gv, 256));
        }
    }
    std::printf("  QK-Norm+PartialRoPE+HYBRID-KV dequant vs CPU: k_err=%.3e, v_err=%.3e\n", hyb_k_dq_err, hyb_v_dq_err);
    CHECK_TRUE(hyb_k_dq_err < 1e-5f && hyb_v_dq_err < 1e-5f, "HYBRID KV write mismatch");

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qn); cudaFree(d_kn);
    cudaFree(d_kc_s); cudaFree(d_vc_s); cudaFree(d_cs); cudaFree(d_inv_freq);
    dev_hyb_small.free_all();

    // 3b. Attention Decode, Verify (B=2,3,4), Prefill (C=1,19,128) at len = 64, 257, 4096, 8192
    std::vector<float> h_kc_full(static_cast<size_t>(nKV) * max_seq * D);
    std::vector<float> h_vc_full(static_cast<size_t>(nKV) * max_seq * D);
    for (float& x : h_kc_full) x = rng.f32(-0.8f, 0.8f);
    for (float& x : h_vc_full) x = rng.f32(-0.8f, 0.8f);

    CpuHybridKv cpu_hyb_full;
    cpu_hyb_full.init(nKV, max_seq);
    for (int kvh = 0; kvh < nKV; ++kvh) {
        for (int pos = 0; pos < max_seq; ++pos) {
            const size_t off = (static_cast<size_t>(kvh) * max_seq + pos) * D;
            cpu_hyb_full.store_head(kvh, pos, h_kc_full.data() + off, h_vc_full.data() + off);
        }
    }

    float *d_kc, *d_vc;
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc_full.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc_full.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc_full.data(), h_kc_full.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc_full.data(), h_vc_full.size() * sizeof(float), cudaMemcpyHostToDevice));

    DevHybridKv dev_hyb_full;
    dev_hyb_full.alloc(static_cast<size_t>(nKV) * max_seq);
    dev_hyb_full.upload(cpu_hyb_full);

    constexpr int C_max = 128;
    std::vector<float> h_Q(C_max * nH * D), h_G(C_max * nH * D);
    for (float& x : h_Q) x = rng.f32(-1.0f, 1.0f);
    for (float& x : h_G) x = rng.f32(-2.0f, 2.0f);

    float *d_Q, *d_G, *d_O, *d_po, *d_pm, *d_pl;
    CUDA_CHECK(cudaMalloc(&d_Q,  h_Q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_G,  h_G.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O,  h_Q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, 4 * nH * mxw_cuda::kQwen35AttnMaxSplits * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pm, 4 * nH * mxw_cuda::kQwen35AttnMaxSplits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, 4 * nH * mxw_cuda::kQwen35AttnMaxSplits * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_G, h_G.data(), h_G.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Decode parity at len = 64, 257, 4096, 8192 (both FP32 and HYBRID)
    const int test_lens[] = {64, 257, 4096, 8192};
    for (int len : test_lens) {
        std::vector<float> cpu_o_f32(nH * D), cpu_o_hyb(nH * D), gpu_o(nH * D);
        cpu_attention_token(h_Q.data(), h_G.data(), nullptr, h_kc_full.data(), h_vc_full.data(),
                            len, max_seq, nH, nKV, cpu_o_f32.data());
        cpu_attention_token(h_Q.data(), h_G.data(), &cpu_hyb_full, nullptr, nullptr,
                            len, max_seq, nH, nKV, cpu_o_hyb.data());

        CUDA_CHECK(mxw_cuda::attention_decode_d256_f32_v3(
            d_Q, d_kc, d_vc, d_G, d_O, d_po, d_pm, d_pl, len, max_seq, nH, nKV));
        CUDA_CHECK(cudaMemcpy(gpu_o.data(), d_O, nH * D * sizeof(float), cudaMemcpyDeviceToHost));
        const float err_f32 = max_abs_diff(gpu_o, cpu_o_f32);

        CUDA_CHECK(mxw_cuda::attention_decode_d256_hybrid_v3(
            d_Q, dev_hyb_full.ptrs, d_G, d_O, d_po, d_pm, d_pl, len, max_seq, nH, nKV));
        CUDA_CHECK(cudaMemcpy(gpu_o.data(), d_O, nH * D * sizeof(float), cudaMemcpyDeviceToHost));
        const float err_hyb = max_abs_diff(gpu_o, cpu_o_hyb);

        std::printf("  Attn Decode(len=%4d): FP32_err=%.3e, HYBRID_err=%.3e\n", len, err_f32, err_hyb);
        CHECK_TRUE(err_f32 < 5e-5f && err_hyb < 5e-5f, "Decode len=%d mismatch", len);
    }

    // Verify (B = 2, 3, 4) parity at start_pos = 63, 256, 4092
    const int ver_starts[] = {63, 256, 4092};
    for (int sp : ver_starts) {
        for (int B = 2; B <= 4; ++B) {
            std::vector<float> cpu_o_f32(B * nH * D), cpu_o_hyb(B * nH * D), gpu_o(B * nH * D);
            for (int b = 0; b < B; ++b) {
                cpu_attention_token(h_Q.data() + b * nH * D, h_G.data() + b * nH * D,
                                    nullptr, h_kc_full.data(), h_vc_full.data(),
                                    sp + b + 1, max_seq, nH, nKV, cpu_o_f32.data() + b * nH * D);
                cpu_attention_token(h_Q.data() + b * nH * D, h_G.data() + b * nH * D,
                                    &cpu_hyb_full, nullptr, nullptr,
                                    sp + b + 1, max_seq, nH, nKV, cpu_o_hyb.data() + b * nH * D);
            }
            CUDA_CHECK(mxw_cuda::attention_verify_d256_f32_v3(
                d_Q, d_kc, d_vc, d_G, d_O, d_po, d_pm, d_pl, sp, B, max_seq, nH, nKV));
            CUDA_CHECK(cudaMemcpy(gpu_o.data(), d_O, B * nH * D * sizeof(float), cudaMemcpyDeviceToHost));
            const float ef = max_abs_diff(gpu_o, cpu_o_f32);

            CUDA_CHECK(mxw_cuda::attention_verify_d256_hybrid_v3(
                d_Q, dev_hyb_full.ptrs, d_G, d_O, d_po, d_pm, d_pl, sp, B, max_seq, nH, nKV));
            CUDA_CHECK(cudaMemcpy(gpu_o.data(), d_O, B * nH * D * sizeof(float), cudaMemcpyDeviceToHost));
            const float eh = max_abs_diff(gpu_o, cpu_o_hyb);

            CHECK_TRUE(ef < 5e-5f && eh < 5e-5f, "Verify(sp=%d, B=%d) mismatch: f32=%.3e hyb=%.3e", sp, B, ef, eh);
        }
    }
    std::printf("  Attn Verify(B=2,3,4 @ start_pos=63, 256, 4092): all FP32 & HYBRID err < 5e-5\n");

    // Prefill (C = 1, 19, 37@137, 128) parity + Prefill(128) @ 4096 + Verify(B=3) @ 1152 vs sequential Decode(B=1)
    const int pref_Cs[] = {1, 19, 37, 128};
    for (int C : pref_Cs) {
        const int sp = (C == 37) ? 137 : 64;
        std::vector<float> cpu_o_hyb(C * nH * D), gpu_o_hyb(C * nH * D), gpu_o_f32(C * nH * D), cpu_o_f32(C * nH * D);
        for (int c = 0; c < C; ++c) {
            cpu_attention_token(h_Q.data() + c * nH * D, h_G.data() + c * nH * D,
                                &cpu_hyb_full, nullptr, nullptr,
                                sp + c + 1, max_seq, nH, nKV, cpu_o_hyb.data() + c * nH * D);
            if (C <= 19) {
                cpu_attention_token(h_Q.data() + c * nH * D, h_G.data() + c * nH * D,
                                    nullptr, h_kc_full.data(), h_vc_full.data(),
                                    sp + c + 1, max_seq, nH, nKV, cpu_o_f32.data() + c * nH * D);
            }
        }
        CUDA_CHECK(mxw_cuda::attention_prefill_d256_hybrid_v3(
            d_Q, dev_hyb_full.ptrs, d_G, d_O, sp, C, max_seq, nH, nKV));
        CUDA_CHECK(cudaMemcpy(gpu_o_hyb.data(), d_O, C * nH * D * sizeof(float), cudaMemcpyDeviceToHost));
        const float eh = max_abs_diff(gpu_o_hyb, cpu_o_hyb);
        if (C == 37) std::printf("  Prefill HYBRID C=37@137 vs CPU: err=%.3e\n", eh);
        CHECK_TRUE(eh < 5e-4f, "Prefill HYBRID C=%d@%d mismatch: %.3e", C, sp, eh);
        if (C <= 19) {
            CUDA_CHECK(mxw_cuda::attention_prefill_d256_f32_v3(
                d_Q, d_kc, d_vc, d_G, d_O, sp, C, max_seq, nH, nKV));
            CUDA_CHECK(cudaMemcpy(gpu_o_f32.data(), d_O, C * nH * D * sizeof(float), cudaMemcpyDeviceToHost));
            const float ef = max_abs_diff(gpu_o_f32, cpu_o_f32);
            CHECK_TRUE(ef < 5e-5f, "Prefill FP32 C=%d mismatch: %.3e", C, ef);
        }
    }

    // Prefill(128) @ start_pos=4096 + Verify(B=3) @ pos=1152 vs sequential B=1 Decode
    {
        const int sp = 4096, C = 128, B = 3;
        std::vector<float> pre_out(C * nH * D), dec_out(C * nH * D);
        CUDA_CHECK(mxw_cuda::attention_prefill_d256_hybrid_v3(
            d_Q, dev_hyb_full.ptrs, d_G, d_O, sp, C, max_seq, nH, nKV));
        CUDA_CHECK(cudaMemcpy(pre_out.data(), d_O, C * nH * D * sizeof(float), cudaMemcpyDeviceToHost));

        for (int c = 0; c < C; ++c) {
            CUDA_CHECK(mxw_cuda::attention_decode_d256_hybrid_v3(
                d_Q + c * nH * D, dev_hyb_full.ptrs, d_G + c * nH * D, d_O + c * nH * D,
                d_po, d_pm, d_pl, sp + c + 1, max_seq, nH, nKV));
        }
        CUDA_CHECK(cudaMemcpy(dec_out.data(), d_O, C * nH * D * sizeof(float), cudaMemcpyDeviceToHost));
        const float err_pre_vs_dec = max_abs_diff(pre_out, dec_out);

        std::vector<float> ver_out(B * nH * D), ver_dec(B * nH * D);
        CUDA_CHECK(mxw_cuda::attention_verify_d256_hybrid_v3(
            d_Q, dev_hyb_full.ptrs, d_G, d_O, d_po, d_pm, d_pl, 1024 + C, B, max_seq, nH, nKV));
        CUDA_CHECK(cudaMemcpy(ver_out.data(), d_O, B * nH * D * sizeof(float), cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            CUDA_CHECK(mxw_cuda::attention_decode_d256_hybrid_v3(
                d_Q + b * nH * D, dev_hyb_full.ptrs, d_G + b * nH * D, d_O + b * nH * D,
                d_po, d_pm, d_pl, 1024 + C + b + 1, max_seq, nH, nKV));
        }
        CUDA_CHECK(cudaMemcpy(ver_dec.data(), d_O, B * nH * D * sizeof(float), cudaMemcpyDeviceToHost));
        const float err_ver_vs_dec = max_abs_diff(ver_out, ver_dec);

        std::printf("  Prefill(128)@4096 vs 128x Decode: err=%.3e | Verify(B=3)@1152 vs 3x Decode: err=%.3e\n",
                    err_pre_vs_dec, err_ver_vs_dec);
        CHECK_TRUE(err_pre_vs_dec < 5e-4f && err_ver_vs_dec < 5e-5f, "Prefill+Verify vs Decode mismatch");
    }

    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_Q); cudaFree(d_G); cudaFree(d_O);
    cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
    std::printf("  PASS [3]\n\n");
}

// ============================================================================
// Test 4: Real Quadro K620 Latency Benchmarks (cudaEventRecord)
// ============================================================================
template <typename Fn>
float bench_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return ms / static_cast<float>(iters);
}

void bench_k620() {
    std::printf("=== [4] Quadro K620 (sm_50) Real Latencies (cudaEventRecord) ===\n");
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("  GPU: %s (SM %d.%d, %d SMMs, %.0f MiB VRAM)\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));

    // ---- Part A: Gated DeltaNet (24 layers) ----
    constexpr int D_conv = 8192;
    constexpr int T_max  = 512;
    constexpr int S_elems = 32 * 128 * 128;

    float *d_qkv, *d_qkv_out, *d_cw, *d_cb, *d_cst, *d_cring;
    float *d_ba, *d_z, *d_alog, *d_dt, *d_nw, *d_alpha, *d_oraw, *d_out;
    uint16_t* d_S;
    CUDA_CHECK(cudaMalloc(&d_qkv,     T_max * D_conv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_out, T_max * D_conv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw,      D_conv * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cb,      D_conv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cst,     24 * 3 * D_conv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cring,   24 * mxw_cuda::kQwen35ConvRingRows * D_conv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ba,      T_max * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z,       T_max * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alog,    24 * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt,      24 * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nw,      128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_S,       S_elems * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_alpha,   24 * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_oraw,    T_max * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,     T_max * 4096 * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_qkv,  0, T_max * D_conv * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cw,   0, D_conv * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cb,   0, D_conv * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cst,  0, 24 * 3 * D_conv * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ba,   0, T_max * 64 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_z,    0, T_max * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_alog, 0, 24 * 32 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_dt,   0, 24 * 32 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_nw,   0, 128 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_S,    0, S_elems * sizeof(uint16_t)));
    CUDA_CHECK(mxw_cuda::deltanet_alpha_init_f32(d_alpha, 24 * 32));

    // B=1 Decode (1 layer)
    const float dn_dec_1l = bench_ms([&]() {
        mxw_cuda::conv1d_silu_k4_decode_f32(d_qkv, d_cw, d_cb, d_cst, d_qkv_out, D_conv);
        mxw_cuda::deltanet_recurrence_f32(d_qkv_out, d_ba, d_alog, d_dt, d_S, d_alpha, d_oraw, 1, true);
        mxw_cuda::deltanet_rmsnorm_gated_silu_f32(d_oraw, d_z, d_nw, d_out, 1);
    }, 5, 30);
    const double state_rw_bytes = 2.0 * S_elems * sizeof(uint16_t); // 2.0 MiB/layer (FP16)
    const double bw_dec = (state_rw_bytes / (dn_dec_1l * 1e-3)) / 1e9;

    // B=3 Verify (non-mutating, 1 layer) + Replay-Commit (n=2, 1 layer)
    const float dn_ver_1l = bench_ms([&]() {
        mxw_cuda::conv1d_silu_k4_verify_f32(d_qkv, d_cw, d_cb, d_cst, d_cring, d_qkv_out, 3, D_conv);
        mxw_cuda::deltanet_recurrence_f32(d_qkv_out, d_ba, d_alog, d_dt, d_S, d_alpha, d_oraw, 3, false);
        mxw_cuda::deltanet_rmsnorm_gated_silu_f32(d_oraw, d_z, d_nw, d_out, 3);
    }, 5, 20);
    const float dn_com_1l = bench_ms([&]() {
        mxw_cuda::conv1d_k4_commit_f32(d_cring, d_cst, 1, 2, D_conv);
        mxw_cuda::deltanet_commit_verify_f32(d_qkv_out, d_ba, d_alog, d_dt, d_S, d_alpha, 1, 4, 2);
    }, 5, 20);

    // T=128 Prefill (1 layer)
    const float dn_p128_1l = bench_ms([&]() {
        mxw_cuda::conv1d_silu_k4_prefill_f32(d_qkv, d_cw, d_cb, d_cst, d_qkv_out, 128, D_conv);
        mxw_cuda::deltanet_recurrence_f32(d_qkv_out, d_ba, d_alog, d_dt, d_S, d_alpha, d_oraw, 128, true);
        mxw_cuda::deltanet_rmsnorm_gated_silu_f32(d_oraw, d_z, d_nw, d_out, 128);
    }, 2, 10);

    // T=512 Prefill (1 layer + per-kernel breakdown)
    const float dn_p512_conv = bench_ms([&]() {
        mxw_cuda::conv1d_silu_k4_prefill_f32(d_qkv, d_cw, d_cb, d_cst, d_qkv_out, 512, D_conv);
    }, 2, 5);
    const float dn_p512_rec = bench_ms([&]() {
        mxw_cuda::deltanet_recurrence_f32(d_qkv_out, d_ba, d_alog, d_dt, d_S, d_alpha, d_oraw, 512, true);
    }, 2, 5);
    const float dn_p512_norm = bench_ms([&]() {
        mxw_cuda::deltanet_rmsnorm_gated_silu_f32(d_oraw, d_z, d_nw, d_out, 512);
    }, 2, 5);
    const float dn_p512_1l = dn_p512_conv + dn_p512_rec + dn_p512_norm;

    std::printf("  [Gated DeltaNet FP16+alpha] (Conv1d+SiLU + Recurrence + RMSNormGated*SiLU):\n");
    std::printf("    B=1   Decode           : %6.3f ms/layer  |  24x = %7.2f ms  (eff. state BW: %.1f GB/s)\n",
                dn_dec_1l, dn_dec_1l * 24.0f, bw_dec);
    std::printf("    B=3   Verify (no-write): %6.3f ms/layer  |  24x = %7.2f ms\n",
                dn_ver_1l, dn_ver_1l * 24.0f);
    std::printf("    n=2   Replay-Commit    : %6.3f ms/layer  |  24x = %7.2f ms\n",
                dn_com_1l, dn_com_1l * 24.0f);
    std::printf("    T=128 Prefill          : %6.3f ms/layer  |  24x = %7.2f ms\n",
                dn_p128_1l, dn_p128_1l * 24.0f);
    std::printf("    T=512 Prefill          : %6.3f ms/layer  |  24x = %7.2f ms  (conv=%.2f rec=%.2f norm=%.2f, gate: < 180 ms)\n\n",
                dn_p512_1l, dn_p512_1l * 24.0f, dn_p512_conv, dn_p512_rec, dn_p512_norm);

    cudaFree(d_qkv); cudaFree(d_qkv_out); cudaFree(d_cw); cudaFree(d_cb);
    cudaFree(d_cst); cudaFree(d_cring); cudaFree(d_ba); cudaFree(d_z);
    cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_nw); cudaFree(d_S); cudaFree(d_alpha);
    cudaFree(d_oraw); cudaFree(d_out);

    // ---- Part B: D=256 HYBRID-KV Full Attention (8 layers) ----
    constexpr int nH = 16, nKV = 4, D = 256, max_seq = 8192, C_pre = 128;
    DevHybridKv dev_kv;
    dev_kv.alloc(static_cast<size_t>(nKV) * max_seq);
    CUDA_CHECK(cudaMemset(dev_kv.ptrs.k_rot,    0, static_cast<size_t>(nKV) * max_seq * 64u));
    CUDA_CHECK(cudaMemset(dev_kv.ptrs.k_pass,   0, static_cast<size_t>(nKV) * max_seq * 96u));
    CUDA_CHECK(cudaMemset(dev_kv.ptrs.k_scales, 0, static_cast<size_t>(nKV) * max_seq * 8u * 2));
    CUDA_CHECK(cudaMemset(dev_kv.ptrs.v_data,   0, static_cast<size_t>(nKV) * max_seq * 128u));
    CUDA_CHECK(cudaMemset(dev_kv.ptrs.v_scales, 0, static_cast<size_t>(nKV) * max_seq * 8u * 2));

    float *d_Q, *d_K, *d_V, *d_qn, *d_kn, *d_cs, *d_G, *d_O, *d_po, *d_pm, *d_pl;
    CUDA_CHECK(cudaMalloc(&d_Q,  C_pre * nH  * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K,  C_pre * nKV * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V,  C_pre * nKV * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cs, C_pre * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_G,  C_pre * nH * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O,  C_pre * nH * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, 4 * nH * mxw_cuda::kQwen35AttnMaxSplits * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pm, 4 * nH * mxw_cuda::kQwen35AttnMaxSplits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, 4 * nH * mxw_cuda::kQwen35AttnMaxSplits * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_Q,  0, C_pre * nH  * D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_K,  0, C_pre * nKV * D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_V,  0, C_pre * nKV * D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_qn, 0, D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_kn, 0, D * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cs, 0, C_pre * 64 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_G,  0, C_pre * nH * D * sizeof(float)));

    auto bench_dec_attn = [&](int len) {
        return bench_ms([&]() {
            mxw_cuda::qknorm_partial_rope_kv_hybrid_v3(
                d_Q, d_K, d_V, d_qn, d_kn, d_cs, dev_kv.ptrs, len - 1, 1, max_seq, nH, nKV);
            mxw_cuda::attention_decode_d256_hybrid_v3(
                d_Q, dev_kv.ptrs, d_G, d_O, d_po, d_pm, d_pl, len, max_seq, nH, nKV);
        }, 5, 25);
    };

    const float at_d128  = bench_dec_attn(128);
    const float at_d4096 = bench_dec_attn(4096);
    const float at_d8192 = bench_dec_attn(8192);

    const float at_v4096 = bench_ms([&]() {
        mxw_cuda::qknorm_partial_rope_kv_hybrid_v3(
            d_Q, d_K, d_V, d_qn, d_kn, d_cs, dev_kv.ptrs, 4093, 3, max_seq, nH, nKV);
        mxw_cuda::attention_verify_d256_hybrid_v3(
            d_Q, dev_kv.ptrs, d_G, d_O, d_po, d_pm, d_pl, 4093, 3, max_seq, nH, nKV);
    }, 5, 20);

    const float at_p0 = bench_ms([&]() {
        mxw_cuda::qknorm_partial_rope_kv_hybrid_v3(
            d_Q, d_K, d_V, d_qn, d_kn, d_cs, dev_kv.ptrs, 0, 128, max_seq, nH, nKV);
        mxw_cuda::attention_prefill_d256_hybrid_v3(
            d_Q, dev_kv.ptrs, d_G, d_O, 0, 128, max_seq, nH, nKV);
    }, 3, 15);

    const float at_p4096 = bench_ms([&]() {
        mxw_cuda::qknorm_partial_rope_kv_hybrid_v3(
            d_Q, d_K, d_V, d_qn, d_kn, d_cs, dev_kv.ptrs, 4096, 128, max_seq, nH, nKV);
        mxw_cuda::attention_prefill_d256_hybrid_v3(
            d_Q, dev_kv.ptrs, d_G, d_O, 4096, 128, max_seq, nH, nKV);
    }, 2, 5);

    std::printf("  [D=256 HYBRID-KV Full Attention] (QK-Norm+PartialRoPE+KV-Write + Attention+Gate):\n");
    std::printf("    B=1   Decode  @ len=128      : %6.3f ms/layer  |  8x = %6.2f ms\n", at_d128,  at_d128  * 8.0f);
    std::printf("    B=1   Decode  @ len=4096     : %6.3f ms/layer  |  8x = %6.2f ms\n", at_d4096, at_d4096 * 8.0f);
    std::printf("    B=1   Decode  @ len=8192     : %6.3f ms/layer  |  8x = %6.2f ms  (gate: < 6.00 ms)\n", at_d8192, at_d8192 * 8.0f);
    std::printf("    B=3   Verify  @ len=4096     : %6.3f ms/layer  |  8x = %6.2f ms\n", at_v4096, at_v4096 * 8.0f);
    std::printf("    C=128 Prefill @ start=0      : %6.3f ms/layer  |  8x = %6.2f ms\n", at_p0,    at_p0    * 8.0f);
    std::printf("    C=128 Prefill @ start=4096   : %6.3f ms/layer  |  8x = %6.2f ms\n\n", at_p4096, at_p4096 * 8.0f);

    CHECK_TRUE(dn_p512_1l * 24.0f < 180.0f, "24x DeltaNet T=512 exceeded 180 ms gate: %.2f ms", dn_p512_1l * 24.0f);
    CHECK_TRUE(at_d8192 * 8.0f < 6.0f, "8x D=256 HYBRID Attention @ 8k exceeded 6 ms gate: %.2f ms", at_d8192 * 8.0f);

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_qn); cudaFree(d_kn);
    cudaFree(d_cs); cudaFree(d_G); cudaFree(d_O); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
    std::printf("  PASS [4]\n");
}

void test_specdec_draft_gpu() {
    std::printf("[5] GPU-Resident Hybrid SpecDec Drafter (Stage 1 Suffix + Stage 2 MXNG)...\n");

    auto host_mix64 = [](uint32_t order, const uint32_t* ctx, uint32_t num_buckets,
                         uint32_t& out_bucket, uint32_t& out_fp) {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(order) * 0xBF58476D1CE4E5B9ULL);
        for (uint32_t i = 0; i < order; ++i) {
            h ^= static_cast<uint64_t>(ctx[i]) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            h *= 0x94D049BB133111EBULL;
            h ^= (h >> 31);
        }
        out_bucket = static_cast<uint32_t>(h) & (num_buckets - 1u);
        out_fp     = static_cast<uint32_t>(h >> 32) | 1u;
    };

    const uint32_t active_vocab = 248070u;
    const uint32_t num_buckets  = 1024u;
    const uint32_t mask         = num_buckets - 1u;

    uint32_t* d_hist = nullptr;
    uint32_t* d_out  = nullptr;
    uint2*    d_ng   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hist, 64u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out,  4u  * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ng,   num_buckets * 4u * sizeof(uint2)));

    // 1. Stage 1: Suffix match (len=3, most recent wins)
    // History: [10, 20, 30, 100, 101, 102, 10, 20, 30, 200, 201, 202, 10, 20] + next_tok=30
    const uint32_t h_hist1[] = {10, 20, 30, 100, 101, 102, 10, 20, 30, 200, 201, 202, 10, 20};
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist1, sizeof(h_hist1), cudaMemcpyHostToDevice));
    uint32_t h_out[4] = {0, 0, 0, 0};

    CUDA_CHECK(mxw_cuda::specdec_draft_gpu_v3(d_hist, 0, 14, 30, nullptr, 0, active_vocab, 3, 0, d_out));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_out[0] == 3 && h_out[1] == 200 && h_out[2] == 201 && h_out[3] == 202,
               "Stage 1 len=3 recent match failed: nd=%u [%u,%u,%u]", h_out[0], h_out[1], h_out[2], h_out[3]);

    // Stage 1: len=2 gated by accept_streak
    const uint32_t h_hist2[] = {50, 60, 777, 888, 99, 50};
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist2, sizeof(h_hist2), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::specdec_draft_gpu_v3(d_hist, 0, 6, 60, nullptr, 0, active_vocab, 3, 0, d_out));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_out[0] == 0, "Stage 1 len=2 should be gated when accept_streak=0, got nd=%u", h_out[0]);

    CUDA_CHECK(mxw_cuda::specdec_draft_gpu_v3(d_hist, 0, 6, 60, nullptr, 0, active_vocab, 2, 1, d_out));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_out[0] == 2 && h_out[1] == 777 && h_out[2] == 888,
               "Stage 1 len=2 with accept_streak=1 failed: nd=%u [%u,%u]", h_out[0], h_out[1], h_out[2]);

    // 2. Stage 2: MXNG 4-order lookup + confidence gating
    std::vector<uint2> h_ng(num_buckets * 4u, make_uint2(0u, 0u));
    auto insert_ng = [&](uint32_t order, const uint32_t* ctx, uint32_t tok, uint32_t conf) {
        uint32_t b = 0, fp = 0;
        host_mix64(order, ctx, num_buckets, b, fp);
        uint32_t val = (tok & 0x3FFFFu) | ((conf & 0xFFu) << 18) | ((order & 0x7u) << 26);
        for (uint32_t w = 0; w < 4u; ++w) {
            if (h_ng[b * 4u + w].x == 0u) {
                h_ng[b * 4u + w] = make_uint2(fp, val);
                return;
            }
        }
    };

    // Context: [1001, 1002, 1003, 1004] + next_tok=1005
    // Insert order=2 (1004,1005 -> 5000, conf=200) and order=4 (1002,1003,1004,1005 -> 6000, conf=220)
    // Higher order (4) must win -> tok0 = 6000!
    // Chain (order >= 3): (1004, 1005, 6000) -> 6001 (conf=200 >= 191)
    // Stage 2 is capped at 2 drafts (B <= 3).
    const uint32_t c_o2[] = {1004, 1005};
    const uint32_t c_o4[] = {1002, 1003, 1004, 1005};
    const uint32_t c_d1[] = {1004, 1005, 6000};
    const uint32_t c_low[] = {2000, 2001, 2002};
    insert_ng(2, c_o2, 5000, 200);
    insert_ng(4, c_o4, 6000, 220);
    insert_ng(3, c_d1, 6001, 200);
    insert_ng(3, c_low, 7000, 165); // below 166 threshold -> must be rejected

    CUDA_CHECK(cudaMemcpy(d_ng, h_ng.data(), h_ng.size() * sizeof(uint2), cudaMemcpyHostToDevice));

    const uint32_t h_hist3[] = {1001, 1002, 1003, 1004};
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist3, sizeof(h_hist3), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::specdec_draft_gpu_v3(d_hist, 0, 4, 1005, d_ng, mask, active_vocab, 3, 0, d_out));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_out[0] == 2 && h_out[1] == 6000 && h_out[2] == 6001,
               "Stage 2 MXNG 2-draft chain failed: nd=%u [%u,%u]", h_out[0], h_out[1], h_out[2]);

    // Low confidence rejection (conf0 = 165 < 166)
    const uint32_t h_hist4[] = {2000, 2001};
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist4, sizeof(h_hist4), cudaMemcpyHostToDevice));
    CUDA_CHECK(mxw_cuda::specdec_draft_gpu_v3(d_hist, 0, 2, 2002, d_ng, mask, active_vocab, 3, 0, d_out));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_out[0] == 0, "Stage 2 low-conf (165) should be rejected, got nd=%u", h_out[0]);

    cudaFree(d_hist);
    cudaFree(d_out);
    cudaFree(d_ng);
    std::printf("  PASS [5]\n");
}

} // anonymous namespace

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    test_spill_and_occupancy();
    test_deltanet_conv1d();
    test_deltanet_recurrence();
    test_d256_attention();
    bench_k620();
    test_specdec_draft_gpu();
    std::printf("\nALL QWEN3.5 CUDA OPS TESTS & K620 BENCHMARKS PASSED!\n");
    return 0;
}
