// Maxwell-LLM .mxw v3 CUDA kernel verification & sm_50 benchmark suite.
// Verifies 0 B spill, <= 32 KiB Smem, >= 2 CTAs/SMM, exact parity vs CPU reference
// for all 7 v3 dtypes + TIERED_VOCAB, and benchmarks Qwen3.5-4B shapes on Quadro K620.
#include "kernels_v3.cuh"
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

namespace {

// Deterministic PRNG (xorshift64*)
struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * (static_cast<float>(u32() & 0xFFFFFFu) / 16777216.0f);
    }
};

uint16_t f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t ab   = bits & 0x7FFFFFFFu;
    if (ab >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (ab < 0x38800000u)  return static_cast<uint16_t>(sign);
    const uint32_t exp  = (ab >> 23) - 112u;
    const uint32_t mant = ab & 0x007FFFFFu;
    return static_cast<uint16_t>(sign | (((exp << 10) | (mant >> 13)) + ((mant >> 12) & 1u)));
}

uint32_t make_kscale(Rng& rng) {
    // Positive FP16 d_super in [0.02, 0.25] + 4 random 4-bit multipliers
    const uint16_t d = f32_to_f16(rng.f32(0.02f, 0.25f));
    const uint32_t m = rng.u32() & 0xFFFFu;
    return static_cast<uint32_t>(d) | (m << 16);
}

uint32_t make_uf12_kscale(Rng& rng) {
    // Positive FP16 d_super in [0.02, 0.25], upper 12 bits (uf12) + 4 random 5-bit multipliers (include 0!)
    const uint16_t d = f32_to_f16(rng.f32(0.02f, 0.25f));
    const uint32_t uf12 = static_cast<uint32_t>(d >> 3) & 0x0FFFu;
    const uint32_t m0 = (rng.u32() % 32u);
    const uint32_t m1 = (rng.u32() % 32u);
    const uint32_t m2 = (rng.u32() % 32u);
    const uint32_t m3 = (rng.u32() % 32u);
    return uf12 | (m0 << 12) | (m1 << 17) | (m2 << 22) | (m3 << 27);
}

// Synthetic host + device weight bundle for any v3/v4.1 dtype
struct HostDevMatrix {
    int dtype = 0;
    int M = 0, K = 0, tier_h = 0, tier_m = 0;
    std::vector<uint8_t> h0, h1, h2;
    void *d0 = nullptr, *d1 = nullptr, *d2 = nullptr;

    ~HostDevMatrix() { free_dev(); }
    void free_dev() {
        if (d0) cudaFree(d0);
        if (d1) cudaFree(d1);
        if (d2) cudaFree(d2);
        d0 = d1 = d2 = nullptr;
    }
    mxw_cuda::V3WeightView view() const {
        return mxw_cuda::V3WeightView{dtype, d0, d1, d2, tier_h, tier_m};
    }
    void upload() {
        free_dev();
        if (!h0.empty()) { CUDA_CHECK(cudaMalloc(&d0, h0.size())); CUDA_CHECK(cudaMemcpy(d0, h0.data(), h0.size(), cudaMemcpyHostToDevice)); }
        if (!h1.empty()) { CUDA_CHECK(cudaMalloc(&d1, h1.size())); CUDA_CHECK(cudaMemcpy(d1, h1.data(), h1.size(), cudaMemcpyHostToDevice)); }
        if (!h2.empty()) { CUDA_CHECK(cudaMalloc(&d2, h2.size())); CUDA_CHECK(cudaMemcpy(d2, h2.data(), h2.size(), cudaMemcpyHostToDevice)); }
    }
};

void fill_random_matrix(HostDevMatrix& mat, int dtype, int M, int K, Rng& rng, int tier_h = 0, int tier_m = 0) {
    mat.dtype = dtype; mat.M = M; mat.K = K; mat.tier_h = tier_h; mat.tier_m = tier_m;
    mat.h0.clear(); mat.h1.clear(); mat.h2.clear();
    const uint64_t nb  = static_cast<uint64_t>(M) * (K / 32);
    const uint64_t nsb = static_cast<uint64_t>(M) * (K / 128);

    if (dtype == MXW_DTYPE_FP32) {
        mat.h0.resize(mxw_fp32_total_bytes(static_cast<uint64_t>(M) * K), 0);
        auto* p = reinterpret_cast<float*>(mat.h0.data());
        for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i) p[i] = rng.f32(-0.5f, 0.5f);
    } else if (dtype == MXW_DTYPE_FP16) {
        mat.h0.resize(mxw_fp16_total_bytes(static_cast<uint64_t>(M) * K), 0);
        auto* p = reinterpret_cast<uint16_t*>(mat.h0.data());
        for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i) p[i] = f32_to_f16(rng.f32(-0.5f, 0.5f));
    } else if (dtype == MXW_DTYPE_Q4_K32) {
        mat.h0.resize(mxw_q4_k32_p0_bytes(nsb), 0);
        mat.h1.resize(mxw_k32_scales_bytes(nsb), 0);
        auto* p0 = reinterpret_cast<uint32_t*>(mat.h0.data());
        auto* p1 = reinterpret_cast<uint32_t*>(mat.h1.data());
        for (uint64_t i = 0; i < nsb * 16; ++i) p0[i] = rng.u32();
        for (uint64_t i = 0; i < nsb; ++i)      p1[i] = make_kscale(rng);
    } else if (dtype == MXW_DTYPE_Q5_K32) {
        mat.h0.resize(mxw_q5_k32_p0_bytes(nsb), 0);
        mat.h1.resize(mxw_k32_scales_bytes(nsb), 0);
        mat.h2.resize(mxw_q5_k32_p2_bytes(nsb), 0);
        auto* p0 = reinterpret_cast<uint32_t*>(mat.h0.data());
        auto* p1 = reinterpret_cast<uint32_t*>(mat.h1.data());
        auto* p2 = reinterpret_cast<uint32_t*>(mat.h2.data());
        for (uint64_t i = 0; i < nsb * 16; ++i) p0[i] = rng.u32();
        for (uint64_t i = 0; i < nsb; ++i)      p1[i] = make_kscale(rng);
        for (uint64_t i = 0; i < nsb * 4; ++i)  p2[i] = rng.u32();
    } else if (dtype == MXW_DTYPE_Q5_S32_F16) {
        mat.h0.resize(mxw_q5_s32_f16_p0_bytes(nb), 0);
        mat.h1.resize(mxw_q5_s32_f16_p1_bytes(nb), 0);
        mat.h2.resize(mxw_q5_s32_f16_p2_bytes(nb), 0);
        auto* p0 = reinterpret_cast<uint32_t*>(mat.h0.data());
        auto* p1 = reinterpret_cast<uint16_t*>(mat.h1.data());
        auto* p2 = reinterpret_cast<uint32_t*>(mat.h2.data());
        for (uint64_t i = 0; i < nb * 4; ++i) p0[i] = rng.u32();
        for (uint64_t i = 0; i < nb; ++i)     p1[i] = f32_to_f16(rng.f32(0.01f, 0.2f));
        for (uint64_t i = 0; i < nb; ++i)     p2[i] = rng.u32();
    } else if (dtype == MXW_DTYPE_NF3_K32) {
        mat.h0.resize(mxw_nf3_k32_p0_bytes(nsb), 0);
        mat.h1.resize(mxw_k32_scales_bytes(nsb), 0);
        mat.h2.resize(mxw_nf3_k32_p2_bytes(nsb), 0);
        auto* p0 = reinterpret_cast<uint32_t*>(mat.h0.data());
        auto* p1 = reinterpret_cast<uint32_t*>(mat.h1.data());
        auto* p2 = reinterpret_cast<uint32_t*>(mat.h2.data());
        for (uint64_t i = 0; i < nsb * 8; ++i) p0[i] = rng.u32();
        for (uint64_t i = 0; i < nsb; ++i)     p1[i] = make_kscale(rng);
        for (uint64_t i = 0; i < nsb * 4; ++i) p2[i] = rng.u32();
    } else if (dtype == MXW_DTYPE_IQ3_300) {
        mat.h0.resize(mxw_iq3_300_p0_bytes(nsb), 0);
        mat.h1.resize(mxw_k32_scales_bytes(nsb), 0);
        mat.h2.resize(mxw_iq3_300_p2_bytes(nsb), 0);
        for (uint64_t i = 0; i < nsb * 32; ++i) mat.h0[i] = static_cast<uint8_t>(rng.u32() & 0xFFu);
        auto* p1 = reinterpret_cast<uint32_t*>(mat.h1.data());
        for (uint64_t i = 0; i < nsb; ++i) p1[i] = make_kscale(rng);
        // LUT[128][4] in [0..127] (positive magnitudes as int8_t)
        auto* lut = reinterpret_cast<int8_t*>(mat.h2.data());
        for (int i = 0; i < 512; ++i) lut[i] = static_cast<int8_t>(rng.u32() % 128u);
        auto* s123 = reinterpret_cast<uint32_t*>(mat.h2.data() + 512);
        for (uint64_t i = 0; i < nsb * 3; ++i) s123[i] = rng.u32();
    } else if (dtype == MXW_DTYPE_TIERED_VOCAB) {
        const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(M, K, tier_h);
        mat.h0.resize(L.total_bytes, 0);
        auto* row_map = reinterpret_cast<uint32_t*>(mat.h0.data() + L.row_map_off);
        auto* inv_map = reinterpret_cast<uint32_t*>(mat.h0.data() + L.inv_map_off);
        // Permute logical rows into Tier-H and Tier-L
        std::vector<uint32_t> perm(M);
        for (int i = 0; i < M; ++i) perm[i] = static_cast<uint32_t>(i);
        for (int i = M - 1; i > 0; --i) {
            int j = static_cast<int>(rng.u32() % static_cast<uint32_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }
        for (int p = 0; p < tier_h; ++p) {
            uint32_t logical = perm[p];
            row_map[logical] = static_cast<uint32_t>(p);
            inv_map[p] = logical;
        }
        for (int p = 0; p < M - tier_h; ++p) {
            uint32_t logical = perm[tier_h + p];
            row_map[logical] = 0x80000000u | static_cast<uint32_t>(p);
            inv_map[tier_h + p] = logical;
        }
        const uint64_t sbh = static_cast<uint64_t>(tier_h) * (K / 128);
        const uint64_t sbl = static_cast<uint64_t>(M - tier_h) * (K / 128);
        auto* h_lo4 = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_h_lo4_off);
        auto* h_ksc = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_h_kscale_off);
        auto* h_hi1 = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_h_hi1_off);
        for (uint64_t i = 0; i < sbh * 16; ++i) h_lo4[i] = rng.u32();
        for (uint64_t i = 0; i < sbh; ++i)      h_ksc[i] = make_kscale(rng);
        for (uint64_t i = 0; i < sbh * 4; ++i)  h_hi1[i] = rng.u32();
        auto* l_lo2 = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_l_lo2_off);
        auto* l_ksc = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_l_kscale_off);
        auto* l_hi1 = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_l_hi1_off);
        for (uint64_t i = 0; i < sbl * 8; ++i)  l_lo2[i] = rng.u32();
        for (uint64_t i = 0; i < sbl; ++i)      l_ksc[i] = make_kscale(rng);
        for (uint64_t i = 0; i < sbl * 4; ++i)  l_hi1[i] = rng.u32();
    } else if (dtype == MXW_DTYPE_CF3_300) {
        mat.h0.resize(mxw_cf3_300_p0_bytes(nsb), 0);
        mat.h1.resize(mxw_k32_scales_bytes(nsb), 0);
        mat.h2.resize(mxw_cf3_300_p2_bytes(nsb), 0);
        auto* p0 = reinterpret_cast<uint32_t*>(mat.h0.data());
        auto* p1 = reinterpret_cast<uint32_t*>(mat.h1.data());
        auto* p2 = reinterpret_cast<uint32_t*>(mat.h2.data());
        for (uint64_t sb = 0; sb < nsb; ++sb) {
            p1[sb] = make_uf12_kscale(rng);
            uint32_t w2_24[4];
            for (int sub = 0; sub < 4; ++sub) {
                uint8_t q[32];
                for (int g = 0; g < 8; ++g) {
                    q[4 * g + 0] = static_cast<uint8_t>(rng.u32() & 7u);
                    q[4 * g + 1] = static_cast<uint8_t>(rng.u32() & 7u);
                    q[4 * g + 2] = static_cast<uint8_t>(rng.u32() & 7u);
                    uint8_t q3 = static_cast<uint8_t>(rng.u32() & 7u);
                    q3 = static_cast<uint8_t>((q3 & 6u) | ((q[4 * g + 0] ^ q[4 * g + 1] ^ q[4 * g + 2]) & 1u));
                    q[4 * g + 3] = q3;
                }
                const uint64_t blk = sb * 4 + sub;
                mxw_cf3_300_pack32(q, &p0[blk * 2 + 0], &p0[blk * 2 + 1], &w2_24[sub]);
            }
            mxw_cf3_300_pack_p2(w2_24, &p2[sb * 3]);
        }
    } else if (dtype == MXW_DTYPE_CF3_K32) {
        mat.h0.resize(mxw_cf3_k32_p0_bytes(nsb), 0);
        mat.h1.resize(mxw_k32_scales_bytes(nsb), 0);
        mat.h2.resize(mxw_cf3_k32_p2_bytes(nsb), 0);
        auto* p0 = reinterpret_cast<uint32_t*>(mat.h0.data());
        auto* p1 = reinterpret_cast<uint32_t*>(mat.h1.data());
        auto* p2 = reinterpret_cast<uint32_t*>(mat.h2.data());
        for (uint64_t sb = 0; sb < nsb; ++sb) {
            p1[sb] = make_uf12_kscale(rng);
            for (int sub = 0; sub < 4; ++sub) {
                uint8_t q[32];
                for (int i = 0; i < 32; ++i) q[i] = static_cast<uint8_t>(rng.u32() & 7u);
                const uint64_t blk = sb * 4 + sub;
                mxw_cf3_k32_pack32(q, &p0[blk * 2 + 0], &p0[blk * 2 + 1], &p2[blk]);
            }
        }
    } else if (dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(M, K, tier_h, tier_m);
        mat.h0.resize(L.total_bytes, 0);
        auto* row_map = reinterpret_cast<uint32_t*>(mat.h0.data() + L.row_map_off);
        auto* inv_map = reinterpret_cast<uint32_t*>(mat.h0.data() + L.inv_map_off);
        std::vector<uint32_t> perm(M);
        for (int i = 0; i < M; ++i) perm[i] = static_cast<uint32_t>(i);
        for (int i = M - 1; i > 0; --i) {
            int j = static_cast<int>(rng.u32() % static_cast<uint32_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }
        const int tier_l = M - tier_h - tier_m;
        for (int p = 0; p < tier_h; ++p) {
            uint32_t logical = perm[p];
            row_map[logical] = static_cast<uint32_t>(p);
            inv_map[p] = logical;
        }
        for (int p = 0; p < tier_m; ++p) {
            uint32_t logical = perm[tier_h + p];
            row_map[logical] = (1u << 30) | static_cast<uint32_t>(p);
            inv_map[tier_h + p] = logical;
        }
        for (int p = 0; p < tier_l; ++p) {
            uint32_t logical = perm[tier_h + tier_m + p];
            row_map[logical] = (2u << 30) | static_cast<uint32_t>(p);
            inv_map[tier_h + tier_m + p] = logical;
        }
        const uint64_t sbh = static_cast<uint64_t>(tier_h) * (K / 128);
        const uint64_t sbm = static_cast<uint64_t>(tier_m) * (K / 128);
        const uint64_t sbl = static_cast<uint64_t>(tier_l) * (K / 128);
        auto* h_lo4 = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_h_lo4_off);
        auto* h_ksc = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_h_kscale_off);
        auto* h_hi1 = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_h_hi1_off);
        for (uint64_t i = 0; i < sbh * 16; ++i) h_lo4[i] = rng.u32();
        for (uint64_t i = 0; i < sbh; ++i)      h_ksc[i] = make_kscale(rng);
        for (uint64_t i = 0; i < sbh * 4; ++i)  h_hi1[i] = rng.u32();
        auto* m_qs  = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_m_qs_off);
        auto* m_ksc = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_m_kscale_off);
        for (uint64_t i = 0; i < sbm * 16; ++i) m_qs[i]  = rng.u32();
        for (uint64_t i = 0; i < sbm; ++i)      m_ksc[i] = make_kscale(rng);
        auto* l_lo  = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_l_lo_off);
        auto* l_ksc = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_l_uf_kscale_off);
        auto* l_p2  = reinterpret_cast<uint32_t*>(mat.h0.data() + L.tier_l_p2_off);
        for (uint64_t i = 0; i < sbl * 8; ++i)  l_lo[i]  = rng.u32();
        for (uint64_t i = 0; i < sbl; ++i)      l_ksc[i] = make_uf12_kscale(rng);
        for (uint64_t i = 0; i < sbl * 3; ++i)  l_p2[i]  = rng.u32();
    }
    mat.upload();
}

// Exact CPU reference row dequantization matching cpu_engine.cpp
void cpu_dequant_row(const HostDevMatrix& mat, int row, std::vector<float>& out) {
    const int K = mat.K;
    out.assign(K, 0.0f);
    int dt = mat.dtype;
    int pr = row;
    const uint8_t* p0 = mat.h0.data();
    const uint8_t* p1 = mat.h1.data();
    const uint8_t* p2 = mat.h2.data();
    if (dt == MXW_DTYPE_TIERED_VOCAB) {
        const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(mat.M, K, mat.tier_h);
        const uint32_t* rm = reinterpret_cast<const uint32_t*>(p0 + L.row_map_off);
        const uint32_t m = rm[row];
        if ((m & 0x80000000u) == 0u) {
            dt = MXW_DTYPE_Q5_K32; pr = static_cast<int>(m);
            p1 = p0 + L.tier_h_kscale_off; p2 = p0 + L.tier_h_hi1_off; p0 = p0 + L.tier_h_lo4_off;
        } else {
            dt = MXW_DTYPE_NF3_K32; pr = static_cast<int>(m & 0x7FFFFFFFu);
            p1 = p0 + L.tier_l_kscale_off; p2 = p0 + L.tier_l_hi1_off; p0 = p0 + L.tier_l_lo2_off;
        }
    } else if (dt == MXW_DTYPE_TIERED_VOCAB_V4) {
        const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(mat.M, K, mat.tier_h, mat.tier_m);
        const uint32_t* rm = reinterpret_cast<const uint32_t*>(p0 + L.row_map_off);
        const uint32_t m = rm[row];
        const uint32_t tier = m >> 30;
        pr = static_cast<int>(m & 0x3FFFFFFFu);
        if (tier == 0u) {
            dt = MXW_DTYPE_Q5_K32;
            p1 = p0 + L.tier_h_kscale_off; p2 = p0 + L.tier_h_hi1_off; p0 = p0 + L.tier_h_lo4_off;
        } else if (tier == 1u) {
            dt = MXW_DTYPE_Q4_K32;
            p1 = p0 + L.tier_m_kscale_off; p2 = nullptr; p0 = p0 + L.tier_m_qs_off;
        } else {
            dt = MXW_DTYPE_CF3_300;
            p1 = p0 + L.tier_l_uf_kscale_off; p2 = p0 + L.tier_l_p2_off; p0 = p0 + L.tier_l_lo_off;
        }
    }
    const int nb = K / 32, nsb = K / 128;
    if (dt == MXW_DTYPE_FP32) {
        std::memcpy(out.data(), reinterpret_cast<const float*>(p0) + static_cast<size_t>(pr) * K, K * 4);
    } else if (dt == MXW_DTYPE_FP16) {
        const auto* h = reinterpret_cast<const uint16_t*>(p0) + static_cast<size_t>(pr) * K;
        for (int i = 0; i < K; ++i) out[i] = mxw_fp16_to_fp32(h[i]);
    } else if (dt == MXW_DTYPE_Q4_K32) {
        const auto* qs  = reinterpret_cast<const uint32_t*>(p0) + static_cast<size_t>(pr) * nb * 4;
        const auto* ksc = reinterpret_cast<const uint32_t*>(p1) + static_cast<size_t>(pr) * nsb;
        for (int b = 0; b < nb; ++b) {
            const float sc = mxw_k32_subblock_scale(ksc[b >> 2], b & 3);
            for (int i = 0; i < 32; ++i) {
                const int q = static_cast<int>((qs[b * 4 + (i >> 3)] >> ((i & 7) * 4)) & 0xFu) - 8;
                out[b * 32 + i] = static_cast<float>(q) * sc;
            }
        }
    } else if (dt == MXW_DTYPE_Q5_K32 || dt == MXW_DTYPE_Q5_S32_F16) {
        const auto* lo4 = reinterpret_cast<const uint32_t*>(p0) + static_cast<size_t>(pr) * nb * 4;
        const auto* hi1 = reinterpret_cast<const uint32_t*>(p2) + static_cast<size_t>(pr) * nb;
        for (int b = 0; b < nb; ++b) {
            const float sc = (dt == MXW_DTYPE_Q5_K32)
                ? mxw_k32_subblock_scale(reinterpret_cast<const uint32_t*>(p1)[static_cast<size_t>(pr) * nsb + (b >> 2)], b & 3)
                : mxw_fp16_to_fp32(reinterpret_cast<const uint16_t*>(p1)[static_cast<size_t>(pr) * nb + b]);
            const uint32_t hb = hi1[b];
            for (int i = 0; i < 32; ++i) {
                const uint32_t lo = (lo4[b * 4 + (i >> 3)] >> ((i & 7) * 4)) & 0xFu;
                const uint32_t hi = ((hb >> i) & 1u) << 4;
                out[b * 32 + i] = static_cast<float>(static_cast<int>(lo | hi) - 16) * sc;
            }
        }
    } else if (dt == MXW_DTYPE_NF3_K32) {
        const auto* lo2 = reinterpret_cast<const uint32_t*>(p0) + static_cast<size_t>(pr) * nb * 2;
        const auto* ksc = reinterpret_cast<const uint32_t*>(p1) + static_cast<size_t>(pr) * nsb;
        const auto* hi1 = reinterpret_cast<const uint32_t*>(p2) + static_cast<size_t>(pr) * nb;
        for (int b = 0; b < nb; ++b) {
            const float sc = mxw_k32_subblock_scale(ksc[b >> 2], b & 3);
            const uint32_t hb = hi1[b];
            for (int i = 0; i < 32; ++i) {
                const uint32_t lw = lo2[b * 2 + (i >> 4)];
                const uint32_t code = ((lw >> ((i & 15) * 2)) & 3u) | (((hb >> i) & 1u) << 2);
                out[b * 32 + i] = kMxwNf3Lut[code] * sc;
            }
        }
    } else if (dt == MXW_DTYPE_IQ3_300) {
        const uint8_t* is0 = p0 + static_cast<size_t>(pr) * nsb * 32;
        const auto* ksc = reinterpret_cast<const uint32_t*>(p1) + static_cast<size_t>(pr) * nsb;
        const auto* lut = reinterpret_cast<const int8_t*>(p2);
        const auto* s123 = reinterpret_cast<const uint32_t*>(p2 + 512) + static_cast<size_t>(pr) * nsb * 3;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint32_t w1 = s123[sb * 3 + 0], w2 = s123[sb * 3 + 1], w3 = s123[sb * 3 + 2];
            for (int sub = 0; sub < 4; ++sub) {
                const float sc = mxw_k32_subblock_scale(ksc[sb], sub) * (1.0f / 127.0f);
                for (int g = sub * 8; g < sub * 8 + 8; ++g) {
                    const uint8_t byte = is0[sb * 32 + g];
                    const int8_t* lv = lut + (byte & 0x7Fu) * 4;
                    float v0 = static_cast<float>(lv[0]); if (byte & 0x80u) v0 = -v0;
                    float v1 = static_cast<float>(lv[1]); if ((w1 >> g) & 1u) v1 = -v1;
                    float v2 = static_cast<float>(lv[2]); if ((w2 >> g) & 1u) v2 = -v2;
                    float v3 = static_cast<float>(lv[3]); if ((w3 >> g) & 1u) v3 = -v3;
                    out[sb * 128 + g * 4 + 0] = v0 * sc;
                    out[sb * 128 + g * 4 + 1] = v1 * sc;
                    out[sb * 128 + g * 4 + 2] = v2 * sc;
                    out[sb * 128 + g * 4 + 3] = v3 * sc;
                }
            }
        }
    } else if (dt == MXW_DTYPE_CF3_300) {
        const auto* lo  = reinterpret_cast<const uint32_t*>(p0) + static_cast<size_t>(pr) * nsb * 8;
        const auto* ksc = reinterpret_cast<const uint32_t*>(p1) + static_cast<size_t>(pr) * nsb;
        const auto* p2u = reinterpret_cast<const uint32_t*>(p2) + static_cast<size_t>(pr) * nsb * 3;
        for (int sb = 0; sb < nsb; ++sb) {
            for (int sub = 0; sub < 4; ++sub) {
                const float sc = mxw_uf12_4x5_subblock_scale(ksc[sb], static_cast<uint32_t>(sub)) * MXW_CF3_INV_NORM;
                const uint32_t w2_24 = mxw_cf3_300_unpack_w2_24(&p2u[sb * 3], static_cast<uint32_t>(sub));
                uint8_t q[32];
                const int blk = sb * 4 + sub;
                mxw_cf3_300_unpack32(lo[blk * 2 + 0], lo[blk * 2 + 1], w2_24, q);
                for (int i = 0; i < 32; ++i) out[blk * 32 + i] = mxw_cf3_shape_u(static_cast<float>(q[i]) - 3.5f) * sc;
            }
        }
    } else if (dt == MXW_DTYPE_CF3_K32) {
        const auto* lo  = reinterpret_cast<const uint32_t*>(p0) + static_cast<size_t>(pr) * nsb * 8;
        const auto* ksc = reinterpret_cast<const uint32_t*>(p1) + static_cast<size_t>(pr) * nsb;
        const auto* w2p = reinterpret_cast<const uint32_t*>(p2) + static_cast<size_t>(pr) * nsb * 4;
        for (int sb = 0; sb < nsb; ++sb) {
            for (int sub = 0; sub < 4; ++sub) {
                const float sc = mxw_uf12_4x5_subblock_scale(ksc[sb], static_cast<uint32_t>(sub)) * MXW_CF3_INV_NORM;
                uint8_t q[32];
                const int blk = sb * 4 + sub;
                mxw_cf3_k32_unpack32(lo[blk * 2 + 0], lo[blk * 2 + 1], w2p[blk], q);
                for (int i = 0; i < 32; ++i) out[blk * 32 + i] = mxw_cf3_shape_u(static_cast<float>(q[i]) - 3.5f) * sc;
            }
        }
    }
}

void cpu_matvec(const HostDevMatrix& mat, const float* x, float* y, const float* resid = nullptr) {
    std::vector<float> row;
    for (int r = 0; r < mat.M; ++r) {
        cpu_dequant_row(mat, r, row);
        double acc = 0.0;
        for (int k = 0; k < mat.K; ++k) acc += static_cast<double>(row[k]) * static_cast<double>(x[k]);
        if (resid) acc += static_cast<double>(resid[r]);
        y[r] = static_cast<float>(acc);
    }
}

void cpu_rmsnorm_zc(const float* x, const float* w, float* out, int H, float eps) {
    double ss = 0.0;
    for (int i = 0; i < H; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / H + eps));
    for (int i = 0; i < H; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

const char* dtype_name(int dt) {
    switch (dt) {
        case MXW_DTYPE_FP32: return "FP32";
        case MXW_DTYPE_FP16: return "FP16";
        case MXW_DTYPE_IQ3_300: return "IQ3_300";
        case MXW_DTYPE_NF3_K32: return "NF3_K32";
        case MXW_DTYPE_Q4_K32: return "Q4_K32";
        case MXW_DTYPE_Q5_K32: return "Q5_K32";
        case MXW_DTYPE_Q5_S32_F16: return "Q5_S32_F16";
        case MXW_DTYPE_TIERED_VOCAB: return "TIERED_VOCAB";
        case MXW_DTYPE_CF3_300: return "CF3_300";
        case MXW_DTYPE_CF3_K32: return "CF3_K32";
        case MXW_DTYPE_TIERED_VOCAB_V4: return "TIERED_VOCAB_V4";
        default: return "?";
    }
}

bool test_attrs() {
    std::printf("\n[TEST 1] Kernel Attributes: 0 B Spill, <= 32 KiB Smem, >= 2 CTAs/SMM\n");
    size_t max_local = 0, max_smem = 0;
    int min_occ = 0;
    const int n = mxw_cuda::v3_kernels_check_attrs(true, &max_local, &max_smem, &min_occ);
    std::printf("  Summary (%d kernels): max_local=%zu B  max_smem=%zu B  min_occ=%d blk/SMM\n",
                n, max_local, max_smem, min_occ);
    if (max_local != 0 || max_smem > 32768 || min_occ < 2) {
        std::fprintf(stderr, "  FAIL: gate violated (need local==0, smem<=32768, occ>=2)!\n");
        return false;
    }
    std::printf("  PASS\n");
    return true;
}

bool test_rmsnorm_and_embed(Rng& rng) {
    std::printf("\n[TEST 2] Zero-Centered RMSNorm (B=1, C=7) & Embedding Lookup (TIERED_VOCAB + all dtypes)\n");
    const int H = 2560, C = 7;
    std::vector<float> hx(C * H), hw(H), hgot(C * H), href(C * H);
    for (float& v : hx) v = rng.f32(-2.0f, 2.0f);
    for (float& v : hw) v = rng.f32(-0.5f, 0.5f);
    float *dx, *dw, *dout;
    CUDA_CHECK(cudaMalloc(&dx, C * H * 4));
    CUDA_CHECK(cudaMalloc(&dw, H * 4));
    CUDA_CHECK(cudaMalloc(&dout, C * H * 4));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), C * H * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), H * 4, cudaMemcpyHostToDevice));

    CUDA_CHECK(mxw_cuda::rmsnorm_zc_f32(dx, dw, dout, H, 1e-6f));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, H * 4, cudaMemcpyDeviceToHost));
    cpu_rmsnorm_zc(hx.data(), hw.data(), href.data(), H, 1e-6f);
    float err1 = max_abs_diff(std::vector<float>(hgot.begin(), hgot.begin() + H),
                              std::vector<float>(href.begin(), href.begin() + H));

    CUDA_CHECK(mxw_cuda::rmsnorm_zc_batched_f32(dx, dw, dout, C, H, 1e-6f));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, C * H * 4, cudaMemcpyDeviceToHost));
    for (int c = 0; c < C; ++c) cpu_rmsnorm_zc(hx.data() + c * H, hw.data(), href.data() + c * H, H, 1e-6f);
    float errC = max_abs_diff(hgot, href);
    std::printf("  rmsnorm_zc B=1 max_err=%.2e  C=%d max_err=%.2e\n", err1, C, errC);
    if (err1 > 1e-5f || errC > 1e-5f) return false;

    // Embedding lookup: TIERED_VOCAB (V=256, tier_h=64, H=2560)
    HostDevMatrix emb;
    fill_random_matrix(emb, MXW_DTYPE_TIERED_VOCAB, 256, H, rng, 64);
    std::vector<uint32_t> htoks = {0, 17, 63, 128, 200, 255, 42};
    uint32_t* dtoks = nullptr;
    CUDA_CHECK(cudaMalloc(&dtoks, C * 4));
    CUDA_CHECK(cudaMemcpy(dtoks, htoks.data(), C * 4, cudaMemcpyHostToDevice));

    // Single
    CUDA_CHECK(mxw_cuda::embed_lookup_v3(emb.view(), static_cast<int>(htoks[3]), dout, 256, H));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, H * 4, cudaMemcpyDeviceToHost));
    cpu_dequant_row(emb, static_cast<int>(htoks[3]), href);
    float e_single = max_abs_diff(std::vector<float>(hgot.begin(), hgot.begin() + H), href);

    // Batched
    CUDA_CHECK(mxw_cuda::embed_lookup_batched_v3(emb.view(), dtoks, dout, C, 256, H));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, C * H * 4, cudaMemcpyDeviceToHost));
    float e_batch = 0.0f;
    for (int c = 0; c < C; ++c) {
        cpu_dequant_row(emb, static_cast<int>(htoks[c]), href);
        e_batch = std::max(e_batch, max_abs_diff(std::vector<float>(hgot.begin() + c * H, hgot.begin() + (c + 1) * H), href));
    }

    // Verify (B=4 by-value)
    CUDA_CHECK(mxw_cuda::embed_lookup_verify_v3(emb.view(), htoks[0], htoks[1], htoks[2], htoks[3], dout, 4, 256, H));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, 4 * H * 4, cudaMemcpyDeviceToHost));
    float e_ver = 0.0f;
    for (int c = 0; c < 4; ++c) {
        cpu_dequant_row(emb, static_cast<int>(htoks[c]), href);
        e_ver = std::max(e_ver, max_abs_diff(std::vector<float>(hgot.begin() + c * H, hgot.begin() + (c + 1) * H), href));
    }
    std::printf("  embed TIERED_VOCAB: single=%.2e  batched=%.2e  verify(B=4)=%.2e\n", e_single, e_batch, e_ver);

    // Embedding lookup: TIERED_VOCAB_V4 (V=256, tier_h=32, tier_m=64, H=2560)
    HostDevMatrix emb4;
    fill_random_matrix(emb4, MXW_DTYPE_TIERED_VOCAB_V4, 256, H, rng, 32, 64);
    CUDA_CHECK(mxw_cuda::embed_lookup_v3(emb4.view(), static_cast<int>(htoks[3]), dout, 256, H));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, H * 4, cudaMemcpyDeviceToHost));
    cpu_dequant_row(emb4, static_cast<int>(htoks[3]), href);
    float e4_single = max_abs_diff(std::vector<float>(hgot.begin(), hgot.begin() + H), href);
    CUDA_CHECK(mxw_cuda::embed_lookup_batched_v3(emb4.view(), dtoks, dout, C, 256, H));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, C * H * 4, cudaMemcpyDeviceToHost));
    float e4_batch = 0.0f;
    for (int c = 0; c < C; ++c) {
        cpu_dequant_row(emb4, static_cast<int>(htoks[c]), href);
        e4_batch = std::max(e4_batch, max_abs_diff(std::vector<float>(hgot.begin() + c * H, hgot.begin() + (c + 1) * H), href));
    }
    CUDA_CHECK(mxw_cuda::embed_lookup_verify_v3(emb4.view(), htoks[0], htoks[1], htoks[2], htoks[3], dout, 4, 256, H));
    CUDA_CHECK(cudaMemcpy(hgot.data(), dout, 4 * H * 4, cudaMemcpyDeviceToHost));
    float e4_ver = 0.0f;
    for (int c = 0; c < 4; ++c) {
        cpu_dequant_row(emb4, static_cast<int>(htoks[c]), href);
        e4_ver = std::max(e4_ver, max_abs_diff(std::vector<float>(hgot.begin() + c * H, hgot.begin() + (c + 1) * H), href));
    }
    std::printf("  embed TIERED_VOCAB_V4: single=%.2e  batched=%.2e  verify(B=4)=%.2e\n", e4_single, e4_batch, e4_ver);
    cudaFree(dtoks); cudaFree(dx); cudaFree(dw); cudaFree(dout);
    if (e_single > 1e-5f || e_batch > 1e-5f || e_ver > 1e-5f ||
        e4_single > 1e-5f || e4_batch > 1e-5f || e4_ver > 1e-5f) return false;
    std::printf("  PASS\n");
    return true;
}

bool test_gemv_and_swiglu_b1(Rng& rng) {
    std::printf("\n[TEST 3] B=1 Decode GEMV (all 9 dtypes incl. CF3_300/CF3_K32, K=2560/4096/9216) & GateUp SwiGLU\n");
    const int dtypes[] = {MXW_DTYPE_FP32, MXW_DTYPE_FP16, MXW_DTYPE_IQ3_300,
                          MXW_DTYPE_NF3_K32, MXW_DTYPE_Q4_K32, MXW_DTYPE_Q5_K32, MXW_DTYPE_Q5_S32_F16,
                          MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32};
    const int ks[] = {2560, 4096, 9216};
    const int M = 131; // non-multiple of 16 to test tail rows

    for (int K : ks) {
        std::vector<float> hx(K), hnw(K), hxn(K), hres(M), hgot(M), href(M);
        for (float& v : hx) v = rng.f32(-1.0f, 1.0f);
        for (float& v : hnw) v = rng.f32(-0.3f, 0.3f);
        for (float& v : hres) v = rng.f32(-1.0f, 1.0f);
        cpu_rmsnorm_zc(hx.data(), hnw.data(), hxn.data(), K, 1e-6f);

        float *dx, *dnw, *dy;
        CUDA_CHECK(cudaMalloc(&dx, K * 4));
        CUDA_CHECK(cudaMalloc(&dnw, K * 4));
        CUDA_CHECK(cudaMalloc(&dy, M * 4));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dnw, hnw.data(), K * 4, cudaMemcpyHostToDevice));

        for (int dt : dtypes) {
            HostDevMatrix mat;
            fill_random_matrix(mat, dt, M, K, rng);

            // Plain
            CUDA_CHECK(mxw_cuda::gemv_v3_f32(mat.view(), dx, nullptr, nullptr, dy, M, K));
            CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * 4, cudaMemcpyDeviceToHost));
            cpu_matvec(mat, hx.data(), href.data());
            float e_plain = max_abs_diff(hgot, href);

            // Fused norm + resid (with resid == y aliasing!)
            CUDA_CHECK(cudaMemcpy(dy, hres.data(), M * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(mxw_cuda::gemv_v3_f32(mat.view(), dx, dnw, dy, dy, M, K, 1e-6f));
            CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * 4, cudaMemcpyDeviceToHost));
            cpu_matvec(mat, hxn.data(), href.data(), hres.data());
            float e_fused = max_abs_diff(hgot, href);

            if (e_plain > 2e-3f || e_fused > 2e-3f) {
                std::fprintf(stderr, "  FAIL gemv_v3 %s K=%d: plain=%.3e fused=%.3e\n",
                             dtype_name(dt), K, e_plain, e_fused);
                return false;
            }
        }
        cudaFree(dx); cudaFree(dnw); cudaFree(dy);
        std::printf("  K=%4d: all 7 dtypes (plain + fused norm/resid-alias) PASS\n", K);
    }

    // Fused GateUp SwiGLU B=1 (IQ3_300, Q4_K32, FP32) at K=2560, M=131
    const int K = 2560;
    std::vector<float> hx(K), hnw(K), hxn(K), hg(M), hu(M), href(M), hgot(M);
    for (float& v : hx) v = rng.f32(-1.0f, 1.0f);
    for (float& v : hnw) v = rng.f32(-0.3f, 0.3f);
    cpu_rmsnorm_zc(hx.data(), hnw.data(), hxn.data(), K, 1e-6f);
    float *dx, *dnw, *dout;
    CUDA_CHECK(cudaMalloc(&dx, K * 4));
    CUDA_CHECK(cudaMalloc(&dnw, K * 4));
    CUDA_CHECK(cudaMalloc(&dout, M * 4));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dnw, hnw.data(), K * 4, cudaMemcpyHostToDevice));

    for (int dt : {MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32, MXW_DTYPE_Q4_K32, MXW_DTYPE_FP32}) {
        HostDevMatrix mg, mu;
        fill_random_matrix(mg, dt, M, K, rng);
        fill_random_matrix(mu, dt, M, K, rng);
        CUDA_CHECK(mxw_cuda::gateup_swiglu_v3_f32(mg.view(), mu.view(), dx, dnw, dout, M, K, 1e-6f));
        CUDA_CHECK(cudaMemcpy(hgot.data(), dout, M * 4, cudaMemcpyDeviceToHost));
        cpu_matvec(mg, hxn.data(), hg.data());
        cpu_matvec(mu, hxn.data(), hu.data());
        for (int i = 0; i < M; ++i) href[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
        float e = max_abs_diff(hgot, href);
        std::printf("  gateup_swiglu B=1 %-8s max_err=%.2e\n", dtype_name(dt), e);
        if (e > 5e-3f) return false;
    }
    cudaFree(dx); cudaFree(dnw); cudaFree(dout);
    std::printf("  PASS\n");
    return true;
}

bool test_multi_gemv_and_swiglu(Rng& rng) {
    std::printf("\n[TEST 4] Multi-Vector SpecDec GEMV (all 9 dtypes, B=2..4, K=2560/4096/9216) & Multi GateUp SwiGLU\n");
    const int dtypes[] = {MXW_DTYPE_FP32, MXW_DTYPE_FP16, MXW_DTYPE_IQ3_300,
                          MXW_DTYPE_NF3_K32, MXW_DTYPE_Q4_K32, MXW_DTYPE_Q5_K32, MXW_DTYPE_Q5_S32_F16,
                          MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32};
    const int M = 131;

    for (int K : {2560, 4096, 9216}) {
        for (int B : {2, 3, 4}) {
            std::vector<float> hx(B * K), hres(B * M), hgot(B * M), href(B * M);
            for (float& v : hx) v = rng.f32(-1.0f, 1.0f);
            for (float& v : hres) v = rng.f32(-1.0f, 1.0f);
            float *dx, *dy;
            CUDA_CHECK(cudaMalloc(&dx, B * K * 4));
            CUDA_CHECK(cudaMalloc(&dy, B * M * 4));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), B * K * 4, cudaMemcpyHostToDevice));

            for (int dt : dtypes) {
                HostDevMatrix mat;
                fill_random_matrix(mat, dt, M, K, rng);
                CUDA_CHECK(cudaMemcpy(dy, hres.data(), B * M * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(mxw_cuda::gemv_v3_multi_f32(mat.view(), dx, dy, dy, M, K, B));
                CUDA_CHECK(cudaMemcpy(hgot.data(), dy, B * M * 4, cudaMemcpyDeviceToHost));
                for (int b = 0; b < B; ++b) {
                    cpu_matvec(mat, hx.data() + b * K, href.data() + b * M, hres.data() + b * M);
                }
                float e = max_abs_diff(hgot, href);
                if (e > 2e-3f) {
                    std::fprintf(stderr, "  FAIL multi_gemv %s K=%d B=%d err=%.3e\n", dtype_name(dt), K, B, e);
                    return false;
                }
            }
            cudaFree(dx); cudaFree(dy);
        }
        std::printf("  K=%4d B=2,3,4: all 7 dtypes (with resid-alias) PASS\n", K);
    }

    // Multi GateUp SwiGLU (B=2,3,4, K=2560)
    const int K = 2560;
    for (int B : {2, 3, 4}) {
        std::vector<float> hx(B * K), hg(M), hu(M), href(B * M), hgot(B * M);
        for (float& v : hx) v = rng.f32(-1.0f, 1.0f);
        float *dx, *dout;
        CUDA_CHECK(cudaMalloc(&dx, B * K * 4));
        CUDA_CHECK(cudaMalloc(&dout, B * M * 4));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), B * K * 4, cudaMemcpyHostToDevice));
        for (int dt : {MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32, MXW_DTYPE_Q4_K32, MXW_DTYPE_FP32}) {
            HostDevMatrix mg, mu;
            fill_random_matrix(mg, dt, M, K, rng);
            fill_random_matrix(mu, dt, M, K, rng);
            CUDA_CHECK(mxw_cuda::gateup_swiglu_v3_multi_f32(mg.view(), mu.view(), dx, dout, M, K, B));
            CUDA_CHECK(cudaMemcpy(hgot.data(), dout, B * M * 4, cudaMemcpyDeviceToHost));
            for (int b = 0; b < B; ++b) {
                cpu_matvec(mg, hx.data() + b * K, hg.data());
                cpu_matvec(mu, hx.data() + b * K, hu.data());
                for (int i = 0; i < M; ++i) href[b * M + i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
            }
            float e = max_abs_diff(hgot, href);
            if (e > 5e-3f) {
                std::fprintf(stderr, "  FAIL multi_gateup %s B=%d err=%.3e\n", dtype_name(dt), B, e);
                return false;
            }
        }
        cudaFree(dx); cudaFree(dout);
    }
    std::printf("  multi_gateup_swiglu B=2,3,4 (IQ3_300, Q4_K32, FP32) PASS\n");
    return true;
}

bool test_gemm_and_tiered_lmhead(Rng& rng) {
    std::printf("\n[TEST 5] Chunked-Prefill GEMM (all 9 dtypes, N=37, M=131, K=2560), Split-Column x_stride & TIERED_VOCAB(_V4)\n");
    const int dtypes[] = {MXW_DTYPE_FP32, MXW_DTYPE_FP16, MXW_DTYPE_IQ3_300,
                          MXW_DTYPE_NF3_K32, MXW_DTYPE_Q4_K32, MXW_DTYPE_Q5_K32, MXW_DTYPE_Q5_S32_F16,
                          MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32};
    const int M = 131, N = 37, K = 2560;
    std::vector<float> hx(N * K), hres(N * M), hgot(N * M), href(N * M);
    for (float& v : hx) v = rng.f32(-1.0f, 1.0f);
    for (float& v : hres) v = rng.f32(-1.0f, 1.0f);
    float *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dx, N * K * 4));
    CUDA_CHECK(cudaMalloc(&dy, N * M * 4));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), N * K * 4, cudaMemcpyHostToDevice));

    for (int dt : dtypes) {
        HostDevMatrix mat;
        fill_random_matrix(mat, dt, M, K, rng);
        CUDA_CHECK(cudaMemcpy(dy, hres.data(), N * M * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(mxw_cuda::gemm_v3_f32(mat.view(), dx, dy, dy, M, N, K));
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, N * M * 4, cudaMemcpyDeviceToHost));
        for (int n = 0; n < N; ++n) {
            cpu_matvec(mat, hx.data() + n * K, href.data() + n * M, hres.data() + n * M);
        }
        float e = max_abs_diff(hgot, href);
        std::printf("  gemm_v3 %-10s N=%d M=%d K=%d max_err=%.2e\n", dtype_name(dt), N, M, K, e);
        if (e > 2e-3f) return false;
    }
    cudaFree(dx); cudaFree(dy);

    // TIERED_VOCAB LM-Head (V=512, tier_h=128, K=2560), B=1 and B=4
    const int V = 512, tier_h = 128;
    HostDevMatrix tv;
    fill_random_matrix(tv, MXW_DTYPE_TIERED_VOCAB, V, K, rng, tier_h);
    std::vector<float> hxn(4 * K), hlog(4 * V), href_log(4 * V);
    for (float& v : hxn) v = rng.f32(-1.0f, 1.0f);
    float *dxn, *dlog;
    CUDA_CHECK(cudaMalloc(&dxn, 4 * K * 4));
    CUDA_CHECK(cudaMalloc(&dlog, 4 * V * 4));
    CUDA_CHECK(cudaMemcpy(dxn, hxn.data(), 4 * K * 4, cudaMemcpyHostToDevice));

    CUDA_CHECK(mxw_cuda::lmhead_tiered_v3_f32(tv.view(), dxn, dlog, V, K));
    CUDA_CHECK(cudaMemcpy(hlog.data(), dlog, V * 4, cudaMemcpyDeviceToHost));
    cpu_matvec(tv, hxn.data(), href_log.data());
    float e1 = max_abs_diff(std::vector<float>(hlog.begin(), hlog.begin() + V),
                            std::vector<float>(href_log.begin(), href_log.begin() + V));

    // Verify fused argmax (with and without write_logits)
    int* d_arg = nullptr;
    mxw_cuda::LmHeadArgmaxScratch* d_scr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_arg, 4 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_scr, sizeof(mxw_cuda::LmHeadArgmaxScratch)));
    CUDA_CHECK(mxw_cuda::lmhead_tiered_v3_f32(tv.view(), dxn, nullptr, V, K, 0, d_arg, d_scr, false));
    int h_arg[4] = {-1, -1, -1, -1};
    CUDA_CHECK(cudaMemcpy(h_arg, d_arg, sizeof(int), cudaMemcpyDeviceToHost));
    int ref_arg0 = 0;
    for (int i = 1; i < V; ++i) if (href_log[i] > href_log[ref_arg0]) ref_arg0 = i;

    CUDA_CHECK(mxw_cuda::lmhead_tiered_v3_multi_f32(tv.view(), dxn, dlog, V, K, 4, 0, d_arg, d_scr, true));
    CUDA_CHECK(cudaMemcpy(hlog.data(), dlog, 4 * V * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_arg, d_arg, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 0; b < 4; ++b) cpu_matvec(tv, hxn.data() + b * K, href_log.data() + b * V);
    float e4 = max_abs_diff(hlog, href_log);
    bool arg_ok = true;
    for (int b = 0; b < 4; ++b) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (href_log[b * V + i] > href_log[b * V + best]) best = i;
        if (h_arg[b] != best) arg_ok = false;
    }
    std::printf("  lmhead_tiered_v3 (V=%d, tier_h=%d): B=1 err=%.2e  B=4 err=%.2e  fused_argmax=%s\n",
                V, tier_h, e1, e4, (arg_ok ? "OK" : "MISMATCH"));
    if (e1 > 2e-3f || e4 > 2e-3f || !arg_ok) { cudaFree(d_arg); cudaFree(d_scr); cudaFree(dxn); cudaFree(dlog); return false; }

    // TIERED_VOCAB_V4 LM-Head (V=512, tier_h=64, tier_m=128, valid_vocab=497, K=2560), B=1 and B=4
    {
        const int th4 = 64, tm4 = 128, valid_v = 497;
        HostDevMatrix tv4;
        fill_random_matrix(tv4, MXW_DTYPE_TIERED_VOCAB_V4, V, K, rng, th4, tm4);
        CUDA_CHECK(mxw_cuda::lmhead_tiered_v3_f32(tv4.view(), dxn, dlog, V, K, 0, d_arg, d_scr, true, valid_v));
        CUDA_CHECK(cudaMemcpy(hlog.data(), dlog, V * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_arg, d_arg, sizeof(int), cudaMemcpyDeviceToHost));
        cpu_matvec(tv4, hxn.data(), href_log.data());
        float e4_1 = 0.0f;
        int best0 = 0;
        for (int i = 0; i < valid_v; ++i) {
            e4_1 = std::max(e4_1, std::fabs(hlog[i] - href_log[i]));
            if (href_log[i] > href_log[best0]) best0 = i;
        }
        bool mask_ok = (h_arg[0] == best0);
        for (int i = valid_v; i < V; ++i) if (hlog[i] != -INFINITY) mask_ok = false;

        CUDA_CHECK(mxw_cuda::lmhead_tiered_v3_multi_f32(tv4.view(), dxn, dlog, V, K, 4, 0, d_arg, d_scr, true, valid_v));
        CUDA_CHECK(cudaMemcpy(hlog.data(), dlog, 4 * V * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_arg, d_arg, 4 * sizeof(int), cudaMemcpyDeviceToHost));
        float e4_4 = 0.0f;
        for (int b = 0; b < 4; ++b) {
            cpu_matvec(tv4, hxn.data() + b * K, href_log.data() + b * V);
            int best = 0;
            for (int i = 0; i < valid_v; ++i) {
                e4_4 = std::max(e4_4, std::fabs(hlog[b * V + i] - href_log[b * V + i]));
                if (href_log[b * V + i] > href_log[b * V + best]) best = i;
            }
            if (h_arg[b] != best) mask_ok = false;
            for (int i = valid_v; i < V; ++i) if (hlog[b * V + i] != -INFINITY) mask_ok = false;
        }
        std::printf("  lmhead_tiered_v4 (V=%d, h=%d, m=%d, valid=%d): B=1 err=%.2e  B=4 err=%.2e  mask+argmax=%s\n",
                    V, th4, tm4, valid_v, e4_1, e4_4, mask_ok ? "OK" : "MISMATCH");
        if (e4_1 > 2e-3f || e4_4 > 2e-3f || !mask_ok) {
            cudaFree(d_arg); cudaFree(d_scr); cudaFree(dxn); cudaFree(dlog);
            return false;
        }
    }
    cudaFree(d_arg); cudaFree(d_scr); cudaFree(dxn); cudaFree(dlog);

    // Split-Column DOWN_PROJ_HI (Q4_K32, K_hi=3840) + DOWN_PROJ (CF3_300, K_lo=5376), x_stride=9216
    // Tested across B=1, Verify B=2..4, and Prefill C=128 & C=133!
    {
        const int M_sc = 131, K_hi = 3840, K_lo = 5376, K_tot = 9216;
        HostDevMatrix mhi, mlo;
        fill_random_matrix(mhi, MXW_DTYPE_Q4_K32, M_sc, K_hi, rng);
        fill_random_matrix(mlo, MXW_DTYPE_CF3_300, M_sc, K_lo, rng);
        const int maxC = 133;
        std::vector<float> hx_sc(maxC * K_tot), hres_sc(maxC * M_sc), hgot_sc(maxC * M_sc), href_sc(maxC * M_sc);
        for (float& v : hx_sc) v = rng.f32(-0.5f, 0.5f);
        for (float& v : hres_sc) v = rng.f32(-0.5f, 0.5f);
        float *dx_sc, *dy_sc;
        CUDA_CHECK(cudaMalloc(&dx_sc, static_cast<size_t>(maxC) * K_tot * 4));
        CUDA_CHECK(cudaMalloc(&dy_sc, static_cast<size_t>(maxC) * M_sc * 4));
        CUDA_CHECK(cudaMemcpy(dx_sc, hx_sc.data(), static_cast<size_t>(maxC) * K_tot * 4, cudaMemcpyHostToDevice));

        auto check_split = [&](int C, const char* tag) -> bool {
            CUDA_CHECK(cudaMemcpy(dy_sc, hres_sc.data(), static_cast<size_t>(C) * M_sc * 4, cudaMemcpyHostToDevice));
            if (C == 1) {
                CUDA_CHECK(mxw_cuda::gemv_v3_f32(mhi.view(), dx_sc, nullptr, dy_sc, dy_sc, M_sc, K_hi));
                CUDA_CHECK(mxw_cuda::gemv_v3_f32(mlo.view(), dx_sc + K_hi, nullptr, dy_sc, dy_sc, M_sc, K_lo));
            } else if (C <= 4) {
                CUDA_CHECK(mxw_cuda::gemv_v3_multi_f32(mhi.view(), dx_sc, dy_sc, dy_sc, M_sc, K_hi, C, 0, K_tot));
                CUDA_CHECK(mxw_cuda::gemv_v3_multi_f32(mlo.view(), dx_sc + K_hi, dy_sc, dy_sc, M_sc, K_lo, C, 0, K_tot));
            } else {
                CUDA_CHECK(mxw_cuda::gemm_v3_f32(mhi.view(), dx_sc, dy_sc, dy_sc, M_sc, C, K_hi, 0, K_tot));
                CUDA_CHECK(mxw_cuda::gemm_v3_f32(mlo.view(), dx_sc + K_hi, dy_sc, dy_sc, M_sc, C, K_lo, 0, K_tot));
            }
            CUDA_CHECK(cudaMemcpy(hgot_sc.data(), dy_sc, static_cast<size_t>(C) * M_sc * 4, cudaMemcpyDeviceToHost));
            std::vector<float> tmp(M_sc);
            float mx = 0.0f;
            for (int c = 0; c < C; ++c) {
                cpu_matvec(mhi, hx_sc.data() + static_cast<size_t>(c) * K_tot, tmp.data(), hres_sc.data() + static_cast<size_t>(c) * M_sc);
                cpu_matvec(mlo, hx_sc.data() + static_cast<size_t>(c) * K_tot + K_hi, href_sc.data() + static_cast<size_t>(c) * M_sc, tmp.data());
                for (int i = 0; i < M_sc; ++i) {
                    mx = std::max(mx, std::fabs(hgot_sc[static_cast<size_t>(c) * M_sc + i] - href_sc[static_cast<size_t>(c) * M_sc + i]));
                }
            }
            std::printf("  split_down_proj %-10s (K_hi=%d Q4 + K_lo=%d CF3, stride=%d): max_err=%.2e\n",
                        tag, K_hi, K_lo, K_tot, mx);
            return mx <= 2e-3f;
        };
        bool sc_ok = check_split(1, "B=1") && check_split(2, "B=2") && check_split(3, "B=3") &&
                     check_split(4, "B=4") && check_split(128, "Prefill128") && check_split(133, "Prefill133");
        cudaFree(dx_sc); cudaFree(dy_sc);
        if (!sc_ok) return false;
    }

    // Verify fused 128x64 gemm_gateup_swiglu_v3_f32 (IQ3_300, CF3_300, CF3_K32, Q4_K32, N=64, M=128, K=2560)
    for (int dt : {MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32, MXW_DTYPE_Q4_K32}) {
        const int M = 128, N = 64, K2 = 2560;
        HostDevMatrix mg, mu;
        fill_random_matrix(mg, dt, M, K2, rng);
        fill_random_matrix(mu, dt, M, K2, rng);
        std::vector<float> hx2(N * K2), hout(N * M), href_out(N * M), hg(M), hu(M);
        for (float& v : hx2) v = rng.f32(-0.5f, 0.5f);
        float *dx2, *dout;
        CUDA_CHECK(cudaMalloc(&dx2, N * K2 * 4));
        CUDA_CHECK(cudaMalloc(&dout, N * M * 4));
        CUDA_CHECK(cudaMemcpy(dx2, hx2.data(), N * K2 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(mxw_cuda::gemm_gateup_swiglu_v3_f32(mg.view(), mu.view(), dx2, dout, M, N, K2));
        CUDA_CHECK(cudaMemcpy(hout.data(), dout, N * M * 4, cudaMemcpyDeviceToHost));
        for (int n = 0; n < N; ++n) {
            cpu_matvec(mg, hx2.data() + n * K2, hg.data());
            cpu_matvec(mu, hx2.data() + n * K2, hu.data());
            for (int m = 0; m < M; ++m) {
                const float sg = hg[m] / (1.0f + std::exp(-hg[m]));
                href_out[n * M + m] = sg * hu[m];
            }
        }
        const float eg = max_abs_diff(hout, href_out);
        std::printf("  gemm_gateup_swiglu_v3 %-8s N=64 M=128 K=2560 max_err=%.2e\n", dtype_name(dt), eg);
        cudaFree(dx2); cudaFree(dout);
        if (eg > 2e-3f) return false;
    }
    std::printf("  PASS\n");
    return true;
}

void run_benchmarks(Rng& rng) {
    std::printf("\n[BENCH] Quadro K620 (sm_50) Qwen3.5-4B Shape Benchmarks\n");
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = 30;

    auto bench_gemv = [&](int dt, int M, int K, int B, const char* label) {
        HostDevMatrix mat;
        fill_random_matrix(mat, dt, M, K, rng);
        float *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(B) * K * 4));
        CUDA_CHECK(cudaMalloc(&dy, static_cast<size_t>(B) * M * 4));
        CUDA_CHECK(cudaMemset(dx, 0, static_cast<size_t>(B) * K * 4));
        for (int i = 0; i < 5; ++i) {
            if (B == 1) mxw_cuda::gemv_v3_f32(mat.view(), dx, nullptr, nullptr, dy, M, K);
            else        mxw_cuda::gemv_v3_multi_f32(mat.view(), dx, nullptr, dy, M, K, B);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            if (B == 1) mxw_cuda::gemv_v3_f32(mat.view(), dx, nullptr, nullptr, dy, M, K);
            else        mxw_cuda::gemv_v3_multi_f32(mat.view(), dx, nullptr, dy, M, K, B);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        ms /= iters;
        const double bytes = static_cast<double>(mat.h0.size() + mat.h1.size() + mat.h2.size());
        const double gbs = (bytes / 1e9) / (ms / 1e3);
        std::printf("  %-38s  %6.3f ms   %5.2f GB/s\n", label, ms, gbs);
        cudaFree(dx); cudaFree(dy);
    };

    bench_gemv(MXW_DTYPE_IQ3_300,    9216, 2560, 1, "GEMV B=1 IQ3_300    [9216x2560]");
    bench_gemv(MXW_DTYPE_CF3_300,    9216, 2560, 1, "GEMV B=1 CF3_300    [9216x2560]");
    bench_gemv(MXW_DTYPE_CF3_K32,    9216, 2560, 1, "GEMV B=1 CF3_K32    [9216x2560]");
    bench_gemv(MXW_DTYPE_IQ3_300,    2560, 9216, 1, "GEMV B=1 IQ3_300    [2560x9216]");
    bench_gemv(MXW_DTYPE_CF3_300,    2560, 9216, 1, "GEMV B=1 CF3_300    [2560x9216]");
    bench_gemv(MXW_DTYPE_Q4_K32,     4096, 2560, 1, "GEMV B=1 Q4_K32     [4096x2560]");
    bench_gemv(MXW_DTYPE_Q5_S32_F16, 2560, 2560, 1, "GEMV B=1 Q5_S32_F16 [2560x2560]");
    bench_gemv(MXW_DTYPE_IQ3_300,    9216, 2560, 4, "GEMV B=4 IQ3_300    [9216x2560]");
    bench_gemv(MXW_DTYPE_CF3_300,    9216, 2560, 4, "GEMV B=4 CF3_300    [9216x2560]");
    bench_gemv(MXW_DTYPE_IQ3_300,    2560, 9216, 4, "GEMV B=4 IQ3_300    [2560x9216]");
    bench_gemv(MXW_DTYPE_CF3_300,    2560, 9216, 4, "GEMV B=4 CF3_300    [2560x9216]");
    bench_gemv(MXW_DTYPE_Q4_K32,     4096, 2560, 4, "GEMV B=4 Q4_K32     [4096x2560]");

    // Split-Column Down-Proj B=1: [2560x3840 Q4_K32] + [2560x5376 CF3_300]
    {
        HostDevMatrix mhi, mlo;
        fill_random_matrix(mhi, MXW_DTYPE_Q4_K32, 2560, 3840, rng);
        fill_random_matrix(mlo, MXW_DTYPE_CF3_300, 2560, 5376, rng);
        float *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, 9216 * 4));
        CUDA_CHECK(cudaMalloc(&dy, 2560 * 4));
        CUDA_CHECK(cudaMemset(dx, 0, 9216 * 4));
        CUDA_CHECK(cudaMemset(dy, 0, 2560 * 4));
        for (int i = 0; i < 5; ++i) {
            mxw_cuda::gemv_v3_f32(mhi.view(), dx, nullptr, dy, dy, 2560, 3840);
            mxw_cuda::gemv_v3_f32(mlo.view(), dx + 3840, nullptr, dy, dy, 2560, 5376);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            mxw_cuda::gemv_v3_f32(mhi.view(), dx, nullptr, dy, dy, 2560, 3840);
            mxw_cuda::gemv_v3_f32(mlo.view(), dx + 3840, nullptr, dy, dy, 2560, 5376);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        ms /= iters;
        const double bytes = static_cast<double>(mhi.h0.size() + mhi.h1.size() + mlo.h0.size() + mlo.h1.size() + mlo.h2.size());
        std::printf("  %-38s  %6.3f ms   %5.2f GB/s\n", "GEMV B=1 Split [3840 Q4 + 5376 CF3]", ms, (bytes / 1e9) / (ms / 1e3));
        cudaFree(dx); cudaFree(dy);
    }

    // GateUp SwiGLU B=1,2,3,4: IQ3_300 vs CF3_300 vs CF3_K32
    for (int dt : {MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32}) {
        const int M = 9216, K = 2560;
        HostDevMatrix mg, mu;
        fill_random_matrix(mg, dt, M, K, rng);
        fill_random_matrix(mu, dt, M, K, rng);
        float *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(4) * K * 4));
        CUDA_CHECK(cudaMalloc(&dy, static_cast<size_t>(4) * M * 4));
        CUDA_CHECK(cudaMemset(dx, 0, static_cast<size_t>(4) * K * 4));
        const double bytes = static_cast<double>(mg.h0.size() + mg.h1.size() + mg.h2.size() +
                                                 mu.h0.size() + mu.h1.size() + mu.h2.size());
        for (int B : {1, 2, 3, 4}) {
            for (int i = 0; i < 3; ++i) {
                if (B == 1) mxw_cuda::gateup_swiglu_v3_f32(mg.view(), mu.view(), dx, nullptr, dy, M, K);
                else        mxw_cuda::gateup_swiglu_v3_multi_f32(mg.view(), mu.view(), dx, dy, M, K, B);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 20; ++i) {
                if (B == 1) mxw_cuda::gateup_swiglu_v3_f32(mg.view(), mu.view(), dx, nullptr, dy, M, K);
                else        mxw_cuda::gateup_swiglu_v3_multi_f32(mg.view(), mu.view(), dx, dy, M, K, B);
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 20;
            std::printf("  GateUp SwiGLU B=%d %-7s [9216x2560]   %6.3f ms   %5.2f GB/s\n",
                        B, dtype_name(dt), ms, (bytes / 1e9) / (ms / 1e3));
        }
        cudaFree(dx); cudaFree(dy);
    }

    // TIERED_VOCAB (32k Q5 / 215k NF3, 268.2 MiB) vs TIERED_VOCAB_V4 (16k Q5 / 49k Q4 / 183k CF3, 225.8 MiB)
    for (int mode = 0; mode < 2; ++mode) {
        const int V = 248320, K = 2560;
        const int tier_h = (mode == 0) ? 32768 : 16384;
        const int tier_m = (mode == 0) ? 0     : 49152;
        const int dt = (mode == 0) ? MXW_DTYPE_TIERED_VOCAB : MXW_DTYPE_TIERED_VOCAB_V4;
        HostDevMatrix tv;
        fill_random_matrix(tv, dt, V, K, rng, tier_h, tier_m);
        float *dx, *dlog;
        int* d_arg;
        mxw_cuda::LmHeadArgmaxScratch* d_scr;
        CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(4) * K * 4));
        CUDA_CHECK(cudaMalloc(&dlog, static_cast<size_t>(4) * V * 4));
        CUDA_CHECK(cudaMalloc(&d_arg, 4 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_scr, sizeof(mxw_cuda::LmHeadArgmaxScratch)));
        CUDA_CHECK(cudaMemset(dx, 0, static_cast<size_t>(4) * K * 4));
        const double bytes = static_cast<double>(tv.h0.size());
        std::printf("  --- %s (%.1f MiB) ---\n", dtype_name(dt), bytes / (1024.0 * 1024.0));
        for (int B : {1, 2, 3, 4}) {
            for (bool wlog : {true, false}) {
                for (int i = 0; i < 2; ++i) {
                    if (B == 1) mxw_cuda::lmhead_tiered_v3_f32(tv.view(), dx, wlog ? dlog : nullptr, V, K, 0, d_arg, d_scr, wlog);
                    else        mxw_cuda::lmhead_tiered_v3_multi_f32(tv.view(), dx, wlog ? dlog : nullptr, V, K, B, 0, d_arg, d_scr, wlog);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int i = 0; i < 5; ++i) {
                    if (B == 1) mxw_cuda::lmhead_tiered_v3_f32(tv.view(), dx, wlog ? dlog : nullptr, V, K, 0, d_arg, d_scr, wlog);
                    else        mxw_cuda::lmhead_tiered_v3_multi_f32(tv.view(), dx, wlog ? dlog : nullptr, V, K, B, 0, d_arg, d_scr, wlog);
                }
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                ms /= 5;
                std::printf("  LMHead %-15s B=%d wlog=%d      %6.3f ms   %5.2f GB/s\n",
                            dtype_name(dt), B, wlog ? 1 : 0, ms, (bytes / 1e9) / (ms / 1e3));
            }
        }
        cudaFree(dx); cudaFree(dlog); cudaFree(d_arg); cudaFree(d_scr);
    }

    // Prefill GEMM N=128 & Fused GateUp SwiGLU N=128
    for (int dt : {MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300, MXW_DTYPE_CF3_K32, MXW_DTYPE_Q4_K32}) {
        const int M = 9216, N = 128, K = 2560;
        HostDevMatrix mat, mat2;
        fill_random_matrix(mat, dt, M, K, rng);
        fill_random_matrix(mat2, dt, M, K, rng);
        float *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, static_cast<size_t>(N) * K * 4));
        CUDA_CHECK(cudaMalloc(&dy, static_cast<size_t>(N) * M * 4));
        CUDA_CHECK(cudaMemset(dx, 0, static_cast<size_t>(N) * K * 4));
        for (int i = 0; i < 3; ++i) mxw_cuda::gemm_v3_f32(mat.view(), dx, dy, nullptr, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < 10; ++i) mxw_cuda::gemm_v3_f32(mat.view(), dx, dy, nullptr, M, N, K);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        ms /= 10;
        const double gflops = (2.0 * M * N * K / 1e9) / (ms / 1e3);
        std::printf("  GEMM N=128 %-10s [9216x2560]        %6.3f ms   %6.1f GFLOP/s\n", dtype_name(dt), ms, gflops);

        for (int i = 0; i < 3; ++i) mxw_cuda::gemm_gateup_swiglu_v3_f32(mat.view(), mat2.view(), dx, dy, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < 10; ++i) mxw_cuda::gemm_gateup_swiglu_v3_f32(mat.view(), mat2.view(), dx, dy, M, N, K);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        ms /= 10;
        const double gflops2 = (4.0 * M * N * K / 1e9) / (ms / 1e3);
        std::printf("  GateUp-GEMM N=128 %-8s [9216x2560]   %6.3f ms   %6.1f GFLOP/s\n", dtype_name(dt), ms, gflops2);
        cudaFree(dx); cudaFree(dy);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

bool test_v42_dense_features(Rng& rng) {
    std::printf("\n=== v4.2-dense Parity & Microbenchmarks (meta16, GateUp, Split-Down, Q4+Conv1d) ===\n");
    bool ok = true;

    auto make_meta16_copy = [](const HostDevMatrix& src, HostDevMatrix& dst) {
        dst.dtype = src.dtype;
        dst.M = src.M; dst.K = src.K;
        dst.tier_h = src.tier_h; dst.tier_m = src.tier_m;
        dst.h0 = src.h0;
        const size_t num_sb = static_cast<size_t>(src.M) * (static_cast<size_t>(src.K) / MXW_SUPERBLOCK_SIZE);
        if (src.dtype == MXW_DTYPE_IQ3_300) {
            // p2 = LUT[512], p1 = meta16[num_sb]
            dst.h2.assign(src.h2.begin(), src.h2.begin() + 512);
            dst.h1.resize(num_sb * 16);
            mxw_cuda::repack_meta16_host(
                reinterpret_cast<const uint32_t*>(src.h1.data()),
                reinterpret_cast<const uint32_t*>(src.h2.data() + 512),
                reinterpret_cast<uint32_t*>(dst.h1.data()), num_sb);
        } else if (src.dtype == MXW_DTYPE_CF3_300) {
            dst.h1.resize(num_sb * 16);
            mxw_cuda::repack_meta16_host(
                reinterpret_cast<const uint32_t*>(src.h1.data()),
                reinterpret_cast<const uint32_t*>(src.h2.data()),
                reinterpret_cast<uint32_t*>(dst.h1.data()), num_sb);
            dst.h2 = dst.h1;
        }
        dst.upload();
    };

    // 1. IQ3_300 & CF3_300 meta16 parity (GEMV + GateUp B=1)
    {
        const int M = 256, K = 2560;
        std::vector<float> hx(K);
        for (int i = 0; i < K; ++i) hx[i] = rng.f32(-1.0f, 1.0f);
        float *dx, *dy_ref, *dy_m16;
        CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy_ref, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy_m16, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        for (int dt : {MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300}) {
            HostDevMatrix mat, mat_m16, up, up_m16;
            fill_random_matrix(mat, dt, M, K, rng);
            make_meta16_copy(mat, mat_m16);
            mxw_cuda::V3WeightView vm = mat_m16.view();
            vm.meta16_packed = true;

            CUDA_CHECK(mxw_cuda::gemv_v3_f32(mat.view(), dx, nullptr, nullptr, dy_ref, M, K));
            CUDA_CHECK(mxw_cuda::gemv_v3_f32(vm,         dx, nullptr, nullptr, dy_m16, M, K));
            std::vector<float> r0(M), r1(M);
            CUDA_CHECK(cudaMemcpy(r0.data(), dy_ref, M * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r1.data(), dy_m16, M * 4, cudaMemcpyDeviceToHost));
            float err = max_abs_diff(r0, r1);
            std::printf("  meta16 GEMV %-10s max_abs_err=%.2e [%s]\n", dtype_name(dt), err, err < 1e-4f ? "PASS" : "FAIL");
            if (!(err < 1e-4f)) ok = false;

            fill_random_matrix(up, dt, M, K, rng);
            make_meta16_copy(up, up_m16);
            mxw_cuda::V3WeightView um = up_m16.view();
            um.meta16_packed = true;
            CUDA_CHECK(mxw_cuda::gateup_swiglu_v3_f32(mat.view(), up.view(), dx, nullptr, dy_ref, M, K));
            CUDA_CHECK(mxw_cuda::gateup_swiglu_v3_f32(vm,         um,        dx, nullptr, dy_m16, M, K));
            CUDA_CHECK(cudaMemcpy(r0.data(), dy_ref, M * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r1.data(), dy_m16, M * 4, cudaMemcpyDeviceToHost));
            err = max_abs_diff(r0, r1);
            std::printf("  meta16 GateUp %-8s max_abs_err=%.2e [%s]\n", dtype_name(dt), err, err < 1e-4f ? "PASS" : "FAIL");
            if (!(err < 1e-4f)) ok = false;
        }
        cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_m16);
    }

    // 2. Fused Split-Down (Q4_K32 [M, 2048] + CF3_300 [M, 7168], meta16) parity
    {
        const int M = 256, K_hi = 2048, K_lo = 7168, K_tot = K_hi + K_lo;
        HostDevMatrix w_hi, w_lo, w_lo_m16;
        fill_random_matrix(w_hi, MXW_DTYPE_Q4_K32,  M, K_hi, rng);
        fill_random_matrix(w_lo, MXW_DTYPE_CF3_300, M, K_lo, rng);
        make_meta16_copy(w_lo, w_lo_m16);
        mxw_cuda::V3WeightView v_lo_m16 = w_lo_m16.view();
        v_lo_m16.meta16_packed = true;

        std::vector<float> hx(K_tot), hres(M);
        for (int i = 0; i < K_tot; ++i) hx[i] = rng.f32(-1.0f, 1.0f);
        for (int i = 0; i < M; ++i)     hres[i] = rng.f32(-1.0f, 1.0f);
        float *dx, *dres, *dy_ref, *dy_fused;
        CUDA_CHECK(cudaMalloc(&dx, K_tot * 4));
        CUDA_CHECK(cudaMalloc(&dres, M * 4));
        CUDA_CHECK(cudaMalloc(&dy_ref, M * 4));
        CUDA_CHECK(cudaMalloc(&dy_fused, M * 4));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K_tot * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dres, hres.data(), M * 4, cudaMemcpyHostToDevice));

        CUDA_CHECK(mxw_cuda::gemv_v3_f32(w_hi.view(), dx,        nullptr, dres,   dy_ref, M, K_hi));
        CUDA_CHECK(mxw_cuda::gemv_v3_f32(w_lo.view(), dx + K_hi, nullptr, dy_ref, dy_ref, M, K_lo));
        CUDA_CHECK(mxw_cuda::gemv_split_down_v3_f32(w_hi.view(), v_lo_m16, dx, dres, dy_fused, M, K_hi, K_lo));

        std::vector<float> r0(M), r1(M);
        CUDA_CHECK(cudaMemcpy(r0.data(), dy_ref,   M * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r1.data(), dy_fused, M * 4, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(r0, r1);
        std::printf("  Split-Down Q4+CF3(m16) max_abs_err=%.2e [%s]\n", err, err < 1e-4f ? "PASS" : "FAIL");
        if (!(err < 1e-4f)) ok = false;
        cudaFree(dx); cudaFree(dres); cudaFree(dy_ref); cudaFree(dy_fused);
    }

    // 3. Fused SSM in_qkv (Q4_K32) + Conv1d(k=4) + SiLU parity
    {
        const int M = 256, K = 2560;
        HostDevMatrix w_qkv;
        fill_random_matrix(w_qkv, MXW_DTYPE_Q4_K32, M, K, rng);
        std::vector<float> hx(K), hcw(M * 4), hcb(M), hst(M * 3);
        for (int i = 0; i < K; ++i)     hx[i]  = rng.f32(-1.0f, 1.0f);
        for (int i = 0; i < M * 4; ++i) hcw[i] = rng.f32(-0.5f, 0.5f);
        for (int i = 0; i < M; ++i)     hcb[i] = rng.f32(-0.2f, 0.2f);
        for (int i = 0; i < M * 3; ++i) hst[i] = rng.f32(-1.0f, 1.0f);

        float *dx, *dcw, *dcb, *dst, *dy_raw, *dy_fused;
        CUDA_CHECK(cudaMalloc(&dx, K * 4));
        CUDA_CHECK(cudaMalloc(&dcw, M * 4 * 4));
        CUDA_CHECK(cudaMalloc(&dcb, M * 4));
        CUDA_CHECK(cudaMalloc(&dst, M * 3 * 4));
        CUDA_CHECK(cudaMalloc(&dy_raw, M * 4));
        CUDA_CHECK(cudaMalloc(&dy_fused, M * 4));
        CUDA_CHECK(cudaMemcpy(dx,  hx.data(),  K * 4,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dcw, hcw.data(), M * 4 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dcb, hcb.data(), M * 4,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst, hst.data(), M * 3 * 4, cudaMemcpyHostToDevice));

        CUDA_CHECK(mxw_cuda::gemv_v3_f32(w_qkv.view(), dx, nullptr, nullptr, dy_raw, M, K));
        std::vector<float> hraw(M), href_out(M), href_st(M * 3);
        CUDA_CHECK(cudaMemcpy(hraw.data(), dy_raw, M * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            float s0 = hst[0 * M + m], s1 = hst[1 * M + m], s2 = hst[2 * M + m];
            float u = hcb[m] + hcw[m * 4 + 0] * s0 + hcw[m * 4 + 1] * s1 + hcw[m * 4 + 2] * s2 + hcw[m * 4 + 3] * hraw[m];
            href_out[m] = u / (1.0f + std::exp(-u));
            href_st[0 * M + m] = s1;
            href_st[1 * M + m] = s2;
            href_st[2 * M + m] = hraw[m];
        }

        CUDA_CHECK(mxw_cuda::gemv_q4_conv1d_silu_k4_v3_f32(w_qkv.view(), dx, dcw, dcb, dst, dy_fused, M, K));
        std::vector<float> hout(M), hst_out(M * 3);
        CUDA_CHECK(cudaMemcpy(hout.data(),    dy_fused, M * 4,     cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hst_out.data(), dst,      M * 3 * 4, cudaMemcpyDeviceToHost));
        float err_o = max_abs_diff(href_out, hout);
        float err_s = max_abs_diff(href_st,  hst_out);
        std::printf("  Q4+Conv1d+SiLU         out_err=%.2e state_err=%.2e [%s]\n",
                    err_o, err_s, (err_o < 1e-4f && err_s < 1e-4f) ? "PASS" : "FAIL");
        if (!(err_o < 1e-4f && err_s < 1e-4f)) ok = false;
        cudaFree(dx); cudaFree(dcw); cudaFree(dcb); cudaFree(dst); cudaFree(dy_raw); cudaFree(dy_fused);
    }

    // 4. Microbenchmarks for v4.2-dense hot kernels
    {
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        auto bench = [&](const char* label, double bytes, auto fn) {
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 10; ++i) fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 10.0f;
            std::printf("  %-36s %6.3f ms   %5.2f GB/s\n", label, ms, (bytes / 1e9) / (ms / 1e3));
        };

        // GateUp IQ3_300 meta16 [9216, 2560]
        {
            const int M = 9216, K = 2560;
            HostDevMatrix g, u, gm, um;
            fill_random_matrix(g, MXW_DTYPE_IQ3_300, M, K, rng);
            fill_random_matrix(u, MXW_DTYPE_IQ3_300, M, K, rng);
            make_meta16_copy(g, gm); make_meta16_copy(u, um);
            mxw_cuda::V3WeightView vg = gm.view(), vu = um.view();
            vg.meta16_packed = true; vu.meta16_packed = true;
            float *dx, *dy;
            CUDA_CHECK(cudaMalloc(&dx, K * 4)); CUDA_CHECK(cudaMalloc(&dy, M * 4));
            CUDA_CHECK(cudaMemset(dx, 0, K * 4));
            const double bytes = 2.0 * static_cast<double>(gm.h0.size() + gm.h1.size());
            bench("GateUp B=1 IQ3_300 meta16 [9216x2560]", bytes, [&]() {
                mxw_cuda::gateup_swiglu_v3_f32(vg, vu, dx, nullptr, dy, M, K);
            });
            cudaFree(dx); cudaFree(dy);
        }
        // Split-Down [2560, 2048+7168]
        {
            const int M = 2560, K_hi = 2048, K_lo = 7168;
            HostDevMatrix wh, wl, wlm;
            fill_random_matrix(wh, MXW_DTYPE_Q4_K32,  M, K_hi, rng);
            fill_random_matrix(wl, MXW_DTYPE_CF3_300, M, K_lo, rng);
            make_meta16_copy(wl, wlm);
            mxw_cuda::V3WeightView vlm = wlm.view(); vlm.meta16_packed = true;
            float *dx, *dy;
            CUDA_CHECK(cudaMalloc(&dx, (K_hi + K_lo) * 4)); CUDA_CHECK(cudaMalloc(&dy, M * 4));
            CUDA_CHECK(cudaMemset(dx, 0, (K_hi + K_lo) * 4));
            CUDA_CHECK(cudaMemset(dy, 0, M * 4));
            const double bytes = static_cast<double>(wh.h0.size() + wh.h1.size() + wlm.h0.size() + wlm.h1.size());
            bench("Split-Down B=1 Q4+CF3(m16) [2560x9216]", bytes, [&]() {
                mxw_cuda::gemv_split_down_v3_f32(wh.view(), vlm, dx, dy, dy, M, K_hi, K_lo);
            });
            cudaFree(dx); cudaFree(dy);
        }
        // 128x64 GEMM N=128 Parity (Q5_S32_F16, Q5_K32, IQ3_300 meta16, CF3_300 meta16) + Speed (M=4096/8192/9216)
        {
            const int N = 128, K = 2560;
            const int Mp = 256;
            std::vector<float> hx(static_cast<size_t>(N) * K);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = rng.f32(-0.5f, 0.5f);
            float *dx, *dy, *dy_ref;
            CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4));
            CUDA_CHECK(cudaMalloc(&dy, static_cast<size_t>(N) * Mp * 4));
            CUDA_CHECK(cudaMalloc(&dy_ref, static_cast<size_t>(N) * Mp * 4));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

            for (int dt : {MXW_DTYPE_Q5_S32_F16, MXW_DTYPE_Q5_K32}) {
                HostDevMatrix mat;
                fill_random_matrix(mat, dt, Mp, K, rng);
                CUDA_CHECK(mxw_cuda::gemm_v3_f32(mat.view(), dx, dy, nullptr, Mp, N, K));
                std::vector<float> hy(static_cast<size_t>(N) * Mp), href(static_cast<size_t>(N) * Mp);
                CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
                for (int n = 0; n < N; ++n) {
                    CUDA_CHECK(mxw_cuda::gemv_v3_f32(mat.view(), dx + static_cast<size_t>(n) * K,
                                                     nullptr, nullptr, dy_ref + static_cast<size_t>(n) * Mp, Mp, K));
                }
                CUDA_CHECK(cudaMemcpy(href.data(), dy_ref, href.size() * 4, cudaMemcpyDeviceToHost));
                const float err = max_abs_diff(hy, href);
                std::printf("  128x64 GEMM N=128 %-10s max_abs_err=%.2e [%s]\n",
                            dtype_name(dt), err, err < 3e-4f ? "PASS" : "FAIL");
                if (!(err < 3e-4f)) ok = false;
            }
            for (int dt : {MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300}) {
                HostDevMatrix mat, mat_m16;
                fill_random_matrix(mat, dt, Mp, K, rng);
                make_meta16_copy(mat, mat_m16);
                mxw_cuda::V3WeightView vm = mat_m16.view();
                vm.meta16_packed = true;
                CUDA_CHECK(mxw_cuda::gemm_v3_f32(mat.view(), dx, dy_ref, nullptr, Mp, N, K));
                CUDA_CHECK(mxw_cuda::gemm_v3_f32(vm,         dx, dy,     nullptr, Mp, N, K));
                std::vector<float> hy(static_cast<size_t>(N) * Mp), href(static_cast<size_t>(N) * Mp);
                CUDA_CHECK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(href.data(), dy_ref, href.size() * 4, cudaMemcpyDeviceToHost));
                const float err = max_abs_diff(hy, href);
                std::printf("  128x64 meta16 N=128 %-8s max_abs_err=%.2e [%s]\n",
                            dtype_name(dt), err, err < 1e-4f ? "PASS" : "FAIL");
                if (!(err < 1e-4f)) ok = false;
            }
            cudaFree(dx); cudaFree(dy); cudaFree(dy_ref);

            for (int M : {4096, 8192, 9216}) {
                float *bx, *by;
                CUDA_CHECK(cudaMalloc(&bx, static_cast<size_t>(N) * K * 4));
                CUDA_CHECK(cudaMalloc(&by, static_cast<size_t>(N) * M * 4));
                CUDA_CHECK(cudaMemset(bx, 0, static_cast<size_t>(N) * K * 4));
                for (int dt : {MXW_DTYPE_Q5_S32_F16, MXW_DTYPE_Q5_K32, MXW_DTYPE_Q4_K32, MXW_DTYPE_IQ3_300, MXW_DTYPE_CF3_300}) {
                    HostDevMatrix mat, mat_m16;
                    fill_random_matrix(mat, dt, M, K, rng);
                    mxw_cuda::V3WeightView vw = mat.view();
                    if (dt == MXW_DTYPE_IQ3_300 || dt == MXW_DTYPE_CF3_300) {
                        make_meta16_copy(mat, mat_m16);
                        vw = mat_m16.view();
                        vw.meta16_packed = true;
                    }
                    for (int i = 0; i < 3; ++i) mxw_cuda::gemm_v3_f32(vw, bx, by, nullptr, M, N, K);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int i = 0; i < 10; ++i) mxw_cuda::gemm_v3_f32(vw, bx, by, nullptr, M, N, K);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    ms /= 10.0f;
                    const double gflops = (2.0 * M * N * K / 1e9) / (ms / 1e3);
                    std::printf("  128x64 N=128 %-10s [%4dx%4d]     %6.3f ms   %6.1f GFLOP/s\n",
                                dtype_name(dt), M, K, ms, gflops);
                }
                cudaFree(bx); cudaFree(by);
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    return ok;
}

} // namespace

int main() {
    Rng rng;
    bool ok = true;
    ok = test_attrs() && ok;
    ok = test_rmsnorm_and_embed(rng) && ok;
    ok = test_gemv_and_swiglu_b1(rng) && ok;
    ok = test_multi_gemv_and_swiglu(rng) && ok;
    ok = test_gemm_and_tiered_lmhead(rng) && ok;
    ok = test_v42_dense_features(rng) && ok;
    if (ok) run_benchmarks(rng);
    std::printf("\n=== test_cuda_kernels_v3: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
