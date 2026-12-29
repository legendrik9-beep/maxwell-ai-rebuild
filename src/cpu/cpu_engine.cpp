#include "engine.h"
#include "mxw_loader.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace mxw {

namespace {

inline uint64_t splitmix64_cpu(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Portable IEEE-754 binary32 -> binary16 conversion with Round-to-Nearest-Even (no F16C). */
inline uint16_t fp32_to_fp16_cpu(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x47800000u) {
        // Overflow -> Inf or NaN
        if (abs_bits > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u) {
        // Subnormal or zero (RNE)
        if (abs_bits < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = abs_bits >> 23;
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        if (shift > 24u) return static_cast<uint16_t>(sign);
        uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    const uint32_t exp = (abs_bits >> 23) - 112u;
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    uint32_t rounded = (exp << 10) | (mant >> 13);
    const uint32_t round_bit = (mant >> 12) & 1u;
    const uint32_t sticky = mant & 0xFFFu;
    if (round_bit && (sticky != 0u || (rounded & 1u) != 0u)) {
        ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
}

inline float rms_norm_scale(const float* x, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    return static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
}

inline void rms_norm(float* out, const float* x, const float* w, uint32_t n, float eps, bool zero_centered) {
    const float inv = rms_norm_scale(x, n, eps);
    if (zero_centered) {
        for (uint32_t i = 0; i < n; ++i) {
            out[i] = x[i] * inv * (1.0f + w[i]);
        }
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            out[i] = x[i] * inv * w[i];
        }
    }
}

/* Qwen3_5RMSNormGated: weight * rms_norm(x, eps) * silu(gate) (NO + 1.0). */
inline void rms_norm_gated(float* out, const float* x, const float* gate, const float* w, uint32_t n, float eps) {
    const float inv = rms_norm_scale(x, n, eps);
    for (uint32_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu_g = g / (1.0f + std::exp(-g));
        out[i] = x[i] * inv * w[i] * silu_g;
    }
}

inline void l2_norm_inplace(float* x, uint32_t n, float eps, float extra_scale = 1.0f) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv = static_cast<float>(static_cast<double>(extra_scale) / std::sqrt(ss + static_cast<double>(eps)));
    for (uint32_t i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

/* Static zero-allocation C++17 worker pool for deterministic row-parallel matvec. */
class CpuThreadPool {
public:
    CpuThreadPool() = default;
    ~CpuThreadPool() { shutdown(); }

    CpuThreadPool(const CpuThreadPool&) = delete;
    CpuThreadPool& operator=(const CpuThreadPool&) = delete;

    void init(uint32_t num_threads) {
        if (num_threads == 0) {
            const uint32_t hc = std::thread::hardware_concurrency();
            num_threads = std::min<uint32_t>(4u, std::max<uint32_t>(1u, hc));
        }
        if (num_threads == num_threads_ && (!workers_.empty() || num_threads == 1)) {
            return;
        }
        shutdown();
        num_threads_ = num_threads;
        if (num_threads_ <= 1) return;

        stop_ = false;
        job_gen_ = 0;
        const uint32_t num_workers = num_threads_ - 1u;
        workers_.reserve(num_workers);
        for (uint32_t w = 0; w < num_workers; ++w) {
            workers_.emplace_back(&CpuThreadPool::worker_loop, this, w + 1u);
        }
    }

    void shutdown() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++job_gen_;
            }
            cv_start_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
            workers_.clear();
        }
        num_threads_ = 1;
    }

    uint32_t num_threads() const { return num_threads_; }

    using SliceFn = void (*)(uint32_t r0, uint32_t r1, const void* ctx);

    void parallel_for(uint32_t total_rows, SliceFn fn, const void* ctx) {
        if (num_threads_ <= 1u || total_rows < 256u) {
            fn(0u, total_rows, ctx);
            return;
        }
        const uint32_t nt = num_threads_;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = fn;
            cur_ctx_ = ctx;
            cur_rows_ = total_rows;
            remaining_.store(nt - 1u, std::memory_order_relaxed);
            ++job_gen_;
        }
        cv_start_.notify_all();

        // Main thread runs slice 0
        const uint32_t r0 = 0u;
        const uint32_t r1 = total_rows / nt;
        if (r1 > r0) fn(r0, r1, ctx);

        // Wait for worker threads
        if (remaining_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_done_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0u; });
        }
    }

private:
    void worker_loop(uint32_t tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            SliceFn fn = nullptr;
            const void* ctx = nullptr;
            uint32_t total_rows = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return job_gen_ != seen_gen; });
                seen_gen = job_gen_;
                if (stop_) return;
                fn = cur_fn_;
                ctx = cur_ctx_;
                total_rows = cur_rows_;
            }
            const uint32_t nt = num_threads_;
            const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * tid) / nt);
            const uint32_t r1 = (tid + 1u == nt)
                                    ? total_rows
                                    : static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (tid + 1u)) / nt);
            if (r1 > r0) {
                fn(r0, r1, ctx);
            }
            if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(mu_done_);
                cv_done_.notify_one();
            }
        }
    }

    uint32_t num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::mutex mu_done_;
    std::condition_variable cv_done_;
    uint64_t job_gen_ = 0;
    bool stop_ = false;
    SliceFn cur_fn_ = nullptr;
    const void* cur_ctx_ = nullptr;
    uint32_t cur_rows_ = 0;
    std::atomic<uint32_t> remaining_{0};
};

/* ============================================================================
 * Row dot-products & dequantization for all v1 / v2 / v3 dtypes
 * ============================================================================ */

inline float read_scale_cpu(const float* scales, uint32_t b) { return scales[b]; }
inline float read_scale_cpu(const uint16_t* scales, uint32_t b) { return mxw_fp16_to_fp32(scales[b]); }

template <typename ScaleT>
inline float dot_q4s_row(const uint32_t* qs, const ScaleT* scales, const float* x, uint32_t cols) {
    const uint32_t nb = cols / MXW_Q4_BLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t* qb = qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
        const float sc = read_scale_cpu(scales, b);
        const float* xb = x + static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE;
        float bsum = 0.0f;
        for (uint32_t w = 0; w < MXW_Q4_WORDS_PER_BLOCK; ++w) {
            uint32_t word = qb[w];
            const uint32_t base = w * 8u;
            for (uint32_t k = 0; k < 8u; ++k) {
                const int32_t q = static_cast<int32_t>(word & 0xFu) - 8;
                bsum += static_cast<float>(q) * xb[base + k];
                word >>= 4;
            }
        }
        sum += bsum * sc;
    }
    return sum;
}

template <typename ScaleT>
inline float dot_q8s_row(const int8_t* qs, const ScaleT* scales, const float* x, uint32_t cols) {
    const uint32_t nb = cols / MXW_Q4_BLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t* qb = qs + static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE;
        const float sc = read_scale_cpu(scales, b);
        const float* xb = x + static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE;
        float bsum = 0.0f;
        for (uint32_t k = 0; k < MXW_Q4_BLOCK_SIZE; ++k) {
            bsum += static_cast<float>(qb[k]) * xb[k];
        }
        sum += bsum * sc;
    }
    return sum;
}

inline float dot_q8sp_f16_row(const uint32_t* hi_qs, const uint32_t* lo_qs,
                              const uint16_t* scales, const float* x, uint32_t cols) {
    const uint32_t nb = cols / MXW_Q4_BLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t* hb = hi_qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
        const uint32_t* lb = lo_qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
        const float sc = mxw_fp16_to_fp32(scales[b]);
        const float* xb = x + static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE;
        float bsum = 0.0f;
        for (uint32_t w = 0; w < MXW_Q4_WORDS_PER_BLOCK; ++w) {
            uint32_t hw = hb[w];
            uint32_t lw = lb[w];
            const uint32_t base = w * 8u;
            for (uint32_t k = 0; k < 8u; ++k) {
                const int32_t q = static_cast<int32_t>(((hw & 0xFu) << 4) | (lw & 0xFu)) - 128;
                bsum += static_cast<float>(q) * xb[base + k];
                hw >>= 4;
                lw >>= 4;
            }
        }
        sum += bsum * sc;
    }
    return sum;
}

inline float dot_q4_k32_row(const uint32_t* qs, const uint32_t* kscales, const float* x, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ksc = kscales[sb];
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_k32_subblock_scale(ksc, b);
            const uint32_t* qb = qs + (static_cast<size_t>(sb) * 4u + b) * 4u;
            const float* xb = x + (static_cast<size_t>(sb) * 4u + b) * 32u;
            float bsum = 0.0f;
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t word = qb[w];
                const uint32_t base = w * 8u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const int32_t q = static_cast<int32_t>(word & 0xFu) - 8;
                    bsum += static_cast<float>(q) * xb[base + k];
                    word >>= 4;
                }
            }
            sum += bsum * sc;
        }
    }
    return sum;
}

inline float dot_q5_k32_row(const uint32_t* lo4, const uint32_t* kscales,
                            const uint32_t* hi1, const float* x, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ksc = kscales[sb];
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_k32_subblock_scale(ksc, b);
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            const uint32_t* qb = lo4 + blk * 4u;
            uint32_t hb = hi1[blk];
            const float* xb = x + blk * 32u;
            float bsum = 0.0f;
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t word = qb[w];
                const uint32_t base = w * 8u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t lo = word & 0xFu;
                    const uint32_t hi = (hb & 1u) << 4;
                    const int32_t q = static_cast<int32_t>(lo | hi) - 16;
                    bsum += static_cast<float>(q) * xb[base + k];
                    word >>= 4;
                    hb >>= 1;
                }
            }
            sum += bsum * sc;
        }
    }
    return sum;
}

inline float dot_q5_s32_f16_row(const uint32_t* lo4, const uint16_t* scales,
                                const uint32_t* hi1, const float* x, uint32_t cols) {
    const uint32_t nb = cols / MXW_Q4_BLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float sc = mxw_fp16_to_fp32(scales[b]);
        const uint32_t* qb = lo4 + static_cast<size_t>(b) * 4u;
        uint32_t hb = hi1[b];
        const float* xb = x + static_cast<size_t>(b) * 32u;
        float bsum = 0.0f;
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t word = qb[w];
            const uint32_t base = w * 8u;
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t lo = word & 0xFu;
                const uint32_t hi = (hb & 1u) << 4;
                const int32_t q = static_cast<int32_t>(lo | hi) - 16;
                bsum += static_cast<float>(q) * xb[base + k];
                word >>= 4;
                hb >>= 1;
            }
        }
        sum += bsum * sc;
    }
    return sum;
}

inline float dot_nf3_k32_row(const uint32_t* lo2, const uint32_t* kscales,
                             const uint32_t* hi1, const float* x, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ksc = kscales[sb];
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_k32_subblock_scale(ksc, b);
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            uint32_t lw0 = lo2[blk * 2u + 0u];
            uint32_t lw1 = lo2[blk * 2u + 1u];
            uint32_t hb = hi1[blk];
            const float* xb = x + blk * 32u;
            float bsum = 0.0f;
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t code = (lw0 & 3u) | ((hb & 1u) << 2);
                bsum += kMxwNf3Lut[code] * xb[i];
                lw0 >>= 2;
                hb >>= 1;
            }
            for (uint32_t i = 16u; i < 32u; ++i) {
                const uint32_t code = (lw1 & 3u) | ((hb & 1u) << 2);
                bsum += kMxwNf3Lut[code] * xb[i];
                lw1 >>= 2;
                hb >>= 1;
            }
            sum += bsum * sc;
        }
    }
    return sum;
}

inline float dot_iq3_300_row(const uint8_t* idx_sign0, const uint32_t* kscales,
                             const int8_t* lut, const uint32_t* signs123,
                             const float* x, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    constexpr float kInv127 = 1.0f / 127.0f;
    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ksc = kscales[sb];
        const uint8_t* is0 = idx_sign0 + static_cast<size_t>(sb) * 32u;
        const uint32_t w1 = signs123[static_cast<size_t>(sb) * 3u + 0u];
        const uint32_t w2 = signs123[static_cast<size_t>(sb) * 3u + 1u];
        const uint32_t w3 = signs123[static_cast<size_t>(sb) * 3u + 2u];
        const float* xs = x + static_cast<size_t>(sb) * 128u;
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_k32_subblock_scale(ksc, b) * kInv127;
            float bsum = 0.0f;
            const uint32_t g_base = b * 8u;
            for (uint32_t g = g_base; g < g_base + 8u; ++g) {
                const uint8_t byte = is0[g];
                const int8_t* lv = lut + static_cast<size_t>(byte & 0x7Fu) * 4u;
                const float* xg = xs + static_cast<size_t>(g) * 4u;
                const float v0 = (byte & 0x80u) ? -static_cast<float>(lv[0]) : static_cast<float>(lv[0]);
                const float v1 = ((w1 >> g) & 1u) ? -static_cast<float>(lv[1]) : static_cast<float>(lv[1]);
                const float v2 = ((w2 >> g) & 1u) ? -static_cast<float>(lv[2]) : static_cast<float>(lv[2]);
                const float v3 = ((w3 >> g) & 1u) ? -static_cast<float>(lv[3]) : static_cast<float>(lv[3]);
                bsum += v0 * xg[0] + v1 * xg[1] + v2 * xg[2] + v3 * xg[3];
            }
            sum += bsum * sc;
        }
    }
    return sum;
}

struct MatvecCtx {
    float* out;
    const MxwFile* file;
    const MxwTensorDesc* w;
    const float* x;
    int tiered_part;       /* 0 = Tier-H, 1 = Tier-M, 2 = Tier-L */
    uint32_t tier_h_rows;
    uint32_t tier_m_rows;
};

inline float dot_cf3_k32_row(const uint32_t* lo, const uint32_t* uf_ksc,
                             const uint32_t* w2_plane, const float* x, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ks = uf_ksc[sb];
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_uf12_4x5_subblock_scale(ks, b) * MXW_CF3_INV_NORM;
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            uint8_t q[32];
            mxw_cf3_k32_unpack32(lo[blk * 2u + 0u], lo[blk * 2u + 1u], w2_plane[blk], q);
            const float* xb = x + blk * 32u;
            float bsum = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                bsum += mxw_cf3_shape_u(static_cast<float>(q[i]) - 3.5f) * xb[i];
            }
            sum += bsum * sc;
        }
    }
    return sum;
}

inline float dot_cf3_300_row(const uint32_t* lo, const uint32_t* uf_ksc,
                             const uint32_t* p2_plane, const float* x, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ks = uf_ksc[sb];
        const uint32_t* p2_sb = p2_plane + static_cast<size_t>(sb) * 3u;
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_uf12_4x5_subblock_scale(ks, b) * MXW_CF3_INV_NORM;
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            const uint32_t w2_24 = mxw_cf3_300_unpack_w2_24(p2_sb, b);
            uint8_t q[32];
            mxw_cf3_300_unpack32(lo[blk * 2u + 0u], lo[blk * 2u + 1u], w2_24, q);
            const float* xb = x + blk * 32u;
            float bsum = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                bsum += mxw_cf3_shape_u(static_cast<float>(q[i]) - 3.5f) * xb[i];
            }
            sum += bsum * sc;
        }
    }
    return sum;
}

inline void dequant_cf3_k32_row(float* out, const uint32_t* lo, const uint32_t* uf_ksc,
                                const uint32_t* w2_plane, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ks = uf_ksc[sb];
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_uf12_4x5_subblock_scale(ks, b) * MXW_CF3_INV_NORM;
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            uint8_t q[32];
            mxw_cf3_k32_unpack32(lo[blk * 2u + 0u], lo[blk * 2u + 1u], w2_plane[blk], q);
            float* ob = out + blk * 32u;
            for (uint32_t i = 0; i < 32u; ++i) {
                ob[i] = mxw_cf3_shape_u(static_cast<float>(q[i]) - 3.5f) * sc;
            }
        }
    }
}

inline void dequant_cf3_300_row(float* out, const uint32_t* lo, const uint32_t* uf_ksc,
                                const uint32_t* p2_plane, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t ks = uf_ksc[sb];
        const uint32_t* p2_sb = p2_plane + static_cast<size_t>(sb) * 3u;
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_uf12_4x5_subblock_scale(ks, b) * MXW_CF3_INV_NORM;
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            const uint32_t w2_24 = mxw_cf3_300_unpack_w2_24(p2_sb, b);
            uint8_t q[32];
            mxw_cf3_300_unpack32(lo[blk * 2u + 0u], lo[blk * 2u + 1u], w2_24, q);
            float* ob = out + blk * 32u;
            for (uint32_t i = 0; i < 32u; ++i) {
                ob[i] = mxw_cf3_shape_u(static_cast<float>(q[i]) - 3.5f) * sc;
            }
        }
    }
}

void matvec_slice(uint32_t r0, uint32_t r1, const void* vctx) {
    const auto& ctx = *static_cast<const MatvecCtx*>(vctx);
    const MxwFile& file = *ctx.file;
    const MxwTensorDesc& w = *ctx.w;
    const float* x = ctx.x;
    float* out = ctx.out;
    const uint32_t cols = w.cols;

    if (w.dtype == MXW_DTYPE_FP32) {
        const float* wf = static_cast<const float*>(file.tensor_data(w));
        for (uint32_t r = r0; r < r1; ++r) {
            const float* wr = wf + static_cast<size_t>(r) * cols;
            double sum = 0.0;
            for (uint32_t c = 0; c < cols; ++c) {
                sum += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            }
            out[r] = static_cast<float>(sum);
        }
    } else if (w.dtype == MXW_DTYPE_FP16) {
        const uint16_t* wf = static_cast<const uint16_t*>(file.tensor_data(w));
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* wr = wf + static_cast<size_t>(r) * cols;
            float sum = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) {
                sum += mxw_fp16_to_fp32(wr[c]) * x[c];
            }
            out[r] = sum;
        }
    } else if (w.dtype == MXW_DTYPE_Q4_S) {
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const float* scales = file.tensor_scales(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_q4s_row(qs + static_cast<size_t>(r) * nb_row * 4u,
                                 scales + static_cast<size_t>(r) * nb_row, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q4_S_F16) {
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint16_t* scales = file.tensor_scales_f16(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_q4s_row(qs + static_cast<size_t>(r) * nb_row * 4u,
                                 scales + static_cast<size_t>(r) * nb_row, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q8_S) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(file.tensor_qs(w));
        const float* scales = file.tensor_scales(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_q8s_row(qs + static_cast<size_t>(r) * nb_row * 32u,
                                 scales + static_cast<size_t>(r) * nb_row, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q8_S_F16) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(file.tensor_qs(w));
        const uint16_t* scales = file.tensor_scales_f16(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_q8s_row(qs + static_cast<size_t>(r) * nb_row * 32u,
                                 scales + static_cast<size_t>(r) * nb_row, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q8_SP_F16) {
        const uint32_t* hi_qs = file.tensor_qs_hi(w);
        const uint32_t* lo_qs = file.tensor_qs_lo(w);
        const uint16_t* scales = file.tensor_scales_f16(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            const size_t w_off = static_cast<size_t>(r) * nb_row * 4u;
            out[r] = dot_q8sp_f16_row(hi_qs + w_off, lo_qs + w_off,
                                      scales + static_cast<size_t>(r) * nb_row, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q4_K32) {
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint32_t* ksc = file.tensor_kscales(w);
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_q4_k32_row(qs + static_cast<size_t>(r) * nsb_row * 16u,
                                    ksc + static_cast<size_t>(r) * nsb_row, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q5_K32) {
        const uint32_t* lo4 = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint32_t* ksc = file.tensor_kscales(w);
        const uint32_t* hi1 = static_cast<const uint32_t*>(file.tensor_aux(w));
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_q5_k32_row(lo4 + static_cast<size_t>(r) * nsb_row * 16u,
                                    ksc + static_cast<size_t>(r) * nsb_row,
                                    hi1 + static_cast<size_t>(r) * nsb_row * 4u, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q5_S32_F16) {
        const uint32_t* lo4 = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(file.tensor_qs(w) + w.scales_offset);
        const uint32_t* hi1 = static_cast<const uint32_t*>(file.tensor_aux(w));
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_q5_s32_f16_row(lo4 + static_cast<size_t>(r) * nb_row * 4u,
                                        sc + static_cast<size_t>(r) * nb_row,
                                        hi1 + static_cast<size_t>(r) * nb_row, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_NF3_K32) {
        const uint32_t* lo2 = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint32_t* ksc = file.tensor_kscales(w);
        const uint32_t* hi1 = static_cast<const uint32_t*>(file.tensor_aux(w));
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_nf3_k32_row(lo2 + static_cast<size_t>(r) * nsb_row * 8u,
                                     ksc + static_cast<size_t>(r) * nsb_row,
                                     hi1 + static_cast<size_t>(r) * nsb_row * 4u, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_IQ3_300) {
        const uint8_t* is0 = file.tensor_qs(w);
        const uint32_t* ksc = file.tensor_kscales(w);
        const uint8_t* aux = static_cast<const uint8_t*>(file.tensor_aux(w));
        const int8_t* lut = reinterpret_cast<const int8_t*>(aux);
        const uint32_t* s123 = reinterpret_cast<const uint32_t*>(aux + 512u);
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_iq3_300_row(is0 + static_cast<size_t>(r) * nsb_row * 32u,
                                     ksc + static_cast<size_t>(r) * nsb_row,
                                     lut,
                                     s123 + static_cast<size_t>(r) * nsb_row * 3u, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_CF3_300) {
        const uint32_t* lo = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint32_t* ksc = file.tensor_kscales(w);
        const uint32_t* p2 = static_cast<const uint32_t*>(file.tensor_aux(w));
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_cf3_300_row(lo + static_cast<size_t>(r) * nsb_row * 8u,
                                     ksc + static_cast<size_t>(r) * nsb_row,
                                     p2 + static_cast<size_t>(r) * nsb_row * 3u, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_CF3_K32) {
        const uint32_t* lo = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint32_t* ksc = file.tensor_kscales(w);
        const uint32_t* w2p = static_cast<const uint32_t*>(file.tensor_aux(w));
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        for (uint32_t r = r0; r < r1; ++r) {
            out[r] = dot_cf3_k32_row(lo + static_cast<size_t>(r) * nsb_row * 8u,
                                     ksc + static_cast<size_t>(r) * nsb_row,
                                     w2p + static_cast<size_t>(r) * nsb_row * 4u, x, cols);
        }
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        const uint8_t* base = file.tensor_qs(w);
        const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(w.rows, w.cols, ctx.tier_h_rows);
        const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        if (ctx.tiered_part == 0) {
            const uint32_t* lo4 = reinterpret_cast<const uint32_t*>(base + L.tier_h_lo4_off);
            const uint32_t* ksc = reinterpret_cast<const uint32_t*>(base + L.tier_h_kscale_off);
            const uint32_t* hi1 = reinterpret_cast<const uint32_t*>(base + L.tier_h_hi1_off);
            for (uint32_t p = r0; p < r1; ++p) {
                out[inv_map[p]] = dot_q5_k32_row(lo4 + static_cast<size_t>(p) * nsb_row * 16u,
                                                 ksc + static_cast<size_t>(p) * nsb_row,
                                                 hi1 + static_cast<size_t>(p) * nsb_row * 4u, x, cols);
            }
        } else {
            const uint32_t* lo2 = reinterpret_cast<const uint32_t*>(base + L.tier_l_lo2_off);
            const uint32_t* ksc = reinterpret_cast<const uint32_t*>(base + L.tier_l_kscale_off);
            const uint32_t* hi1 = reinterpret_cast<const uint32_t*>(base + L.tier_l_hi1_off);
            for (uint32_t p = r0; p < r1; ++p) {
                out[inv_map[ctx.tier_h_rows + p]] = dot_nf3_k32_row(lo2 + static_cast<size_t>(p) * nsb_row * 8u,
                                                                    ksc + static_cast<size_t>(p) * nsb_row,
                                                                    hi1 + static_cast<size_t>(p) * nsb_row * 4u, x, cols);
            }
        }
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        const uint8_t* base = file.tensor_qs(w);
        const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(w.rows, w.cols, ctx.tier_h_rows, ctx.tier_m_rows);
        const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(base + L.inv_map_off);
        const uint32_t nsb_row = cols / MXW_SUPERBLOCK_SIZE;
        if (ctx.tiered_part == 0) {
            const uint32_t* lo4 = reinterpret_cast<const uint32_t*>(base + L.tier_h_lo4_off);
            const uint32_t* ksc = reinterpret_cast<const uint32_t*>(base + L.tier_h_kscale_off);
            const uint32_t* hi1 = reinterpret_cast<const uint32_t*>(base + L.tier_h_hi1_off);
            for (uint32_t p = r0; p < r1; ++p) {
                out[inv_map[p]] = dot_q5_k32_row(lo4 + static_cast<size_t>(p) * nsb_row * 16u,
                                                 ksc + static_cast<size_t>(p) * nsb_row,
                                                 hi1 + static_cast<size_t>(p) * nsb_row * 4u, x, cols);
            }
        } else if (ctx.tiered_part == 1) {
            const uint32_t* qs  = reinterpret_cast<const uint32_t*>(base + L.tier_m_qs_off);
            const uint32_t* ksc = reinterpret_cast<const uint32_t*>(base + L.tier_m_kscale_off);
            for (uint32_t p = r0; p < r1; ++p) {
                out[inv_map[ctx.tier_h_rows + p]] = dot_q4_k32_row(qs + static_cast<size_t>(p) * nsb_row * 16u,
                                                                   ksc + static_cast<size_t>(p) * nsb_row, x, cols);
            }
        } else {
            const uint32_t* lo  = reinterpret_cast<const uint32_t*>(base + L.tier_l_lo_off);
            const uint32_t* ksc = reinterpret_cast<const uint32_t*>(base + L.tier_l_uf_kscale_off);
            const uint32_t* p2  = reinterpret_cast<const uint32_t*>(base + L.tier_l_p2_off);
            for (uint32_t p = r0; p < r1; ++p) {
                out[inv_map[ctx.tier_h_rows + ctx.tier_m_rows + p]] = dot_cf3_300_row(
                    lo + static_cast<size_t>(p) * nsb_row * 8u,
                    ksc + static_cast<size_t>(p) * nsb_row,
                    p2 + static_cast<size_t>(p) * nsb_row * 3u, x, cols);
            }
        }
    }
}

inline void matvec(CpuThreadPool& pool, float* out, const MxwFile& file, const MxwTensorDesc& w, const float* x) {
    if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        const uint32_t tier_h = static_cast<uint32_t>(w.num_blocks);
        const uint32_t tier_l = w.rows - tier_h;
        MatvecCtx ctx_h{out, &file, &w, x, 0, tier_h, 0u};
        pool.parallel_for(tier_h, matvec_slice, &ctx_h);
        MatvecCtx ctx_l{out, &file, &w, x, 2, tier_h, 0u};
        pool.parallel_for(tier_l, matvec_slice, &ctx_l);
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        const uint32_t tier_h = static_cast<uint32_t>(w.num_blocks);
        const uint32_t tier_m = file.header().vocab_tier_m_rows;
        const uint32_t tier_l = w.rows - tier_h - tier_m;
        if (tier_h > 0) {
            MatvecCtx ctx_h{out, &file, &w, x, 0, tier_h, tier_m};
            pool.parallel_for(tier_h, matvec_slice, &ctx_h);
        }
        if (tier_m > 0) {
            MatvecCtx ctx_m{out, &file, &w, x, 1, tier_h, tier_m};
            pool.parallel_for(tier_m, matvec_slice, &ctx_m);
        }
        if (tier_l > 0) {
            MatvecCtx ctx_l{out, &file, &w, x, 2, tier_h, tier_m};
            pool.parallel_for(tier_l, matvec_slice, &ctx_l);
        }
    } else {
        MatvecCtx ctx{out, &file, &w, x, 0, 0u, 0u};
        pool.parallel_for(w.rows, matvec_slice, &ctx);
    }
}

inline void dequant_q5_k32_row(float* out, const uint32_t* lo4, const uint32_t* ksc,
                               const uint32_t* hi1, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t kv = ksc[sb];
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_k32_subblock_scale(kv, b);
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            const uint32_t* qb = lo4 + blk * 4u;
            uint32_t hb = hi1[blk];
            float* ob = out + blk * 32u;
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t word = qb[w];
                const uint32_t base = w * 8u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t q = (word & 0xFu) | ((hb & 1u) << 4);
                    ob[base + k] = static_cast<float>(static_cast<int32_t>(q) - 16) * sc;
                    word >>= 4;
                    hb >>= 1;
                }
            }
        }
    }
}

inline void dequant_nf3_k32_row(float* out, const uint32_t* lo2, const uint32_t* ksc,
                                const uint32_t* hi1, uint32_t cols) {
    const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
    for (uint32_t sb = 0; sb < nsb; ++sb) {
        const uint32_t kv = ksc[sb];
        for (uint32_t b = 0; b < 4u; ++b) {
            const float sc = mxw_k32_subblock_scale(kv, b);
            const size_t blk = static_cast<size_t>(sb) * 4u + b;
            uint32_t lw0 = lo2[blk * 2u + 0u];
            uint32_t lw1 = lo2[blk * 2u + 1u];
            uint32_t hb = hi1[blk];
            float* ob = out + blk * 32u;
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t code = (lw0 & 3u) | ((hb & 1u) << 2);
                ob[i] = kMxwNf3Lut[code] * sc;
                lw0 >>= 2;
                hb >>= 1;
            }
            for (uint32_t i = 16u; i < 32u; ++i) {
                const uint32_t code = (lw1 & 3u) | ((hb & 1u) << 2);
                ob[i] = kMxwNf3Lut[code] * sc;
                lw1 >>= 2;
                hb >>= 1;
            }
        }
    }
}

inline void dequant_row(float* out, const MxwFile& file, const MxwTensorDesc& w, uint32_t row) {
    const uint32_t cols = w.cols;
    if (w.dtype == MXW_DTYPE_FP32) {
        const float* wf = static_cast<const float*>(file.tensor_data(w));
        std::memcpy(out, wf + static_cast<size_t>(row) * cols, cols * sizeof(float));
    } else if (w.dtype == MXW_DTYPE_FP16) {
        const uint16_t* wf = static_cast<const uint16_t*>(file.tensor_data(w)) + static_cast<size_t>(row) * cols;
        for (uint32_t c = 0; c < cols; ++c) out[c] = mxw_fp16_to_fp32(wf[c]);
    } else if (w.dtype == MXW_DTYPE_Q4_S || w.dtype == MXW_DTYPE_Q4_S_F16) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) +
                             static_cast<size_t>(row) * nb_row * 4u;
        const bool is_f16 = (w.dtype == MXW_DTYPE_Q4_S_F16);
        const float* scales_f32 = is_f16 ? nullptr : (file.tensor_scales(w) + static_cast<size_t>(row) * nb_row);
        const uint16_t* scales_f16 = is_f16 ? (file.tensor_scales_f16(w) + static_cast<size_t>(row) * nb_row) : nullptr;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const uint32_t* qb = qs + static_cast<size_t>(b) * 4u;
            const float sc = is_f16 ? mxw_fp16_to_fp32(scales_f16[b]) : scales_f32[b];
            for (uint32_t i = 0; i < 32u; ++i) {
                out[static_cast<size_t>(b) * 32u + i] = mxw_q4s_dequant_elem(qb, sc, i);
            }
        }
    } else if (w.dtype == MXW_DTYPE_Q8_S || w.dtype == MXW_DTYPE_Q8_S_F16) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const int8_t* qs = reinterpret_cast<const int8_t*>(file.tensor_qs(w)) +
                           static_cast<size_t>(row) * nb_row * 32u;
        const bool is_f16 = (w.dtype == MXW_DTYPE_Q8_S_F16);
        const float* scales_f32 = is_f16 ? nullptr : (file.tensor_scales(w) + static_cast<size_t>(row) * nb_row);
        const uint16_t* scales_f16 = is_f16 ? (file.tensor_scales_f16(w) + static_cast<size_t>(row) * nb_row) : nullptr;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const float sc = is_f16 ? mxw_fp16_to_fp32(scales_f16[b]) : scales_f32[b];
            for (uint32_t i = 0; i < 32u; ++i) {
                out[static_cast<size_t>(b) * 32u + i] = static_cast<float>(qs[static_cast<size_t>(b) * 32u + i]) * sc;
            }
        }
    } else if (w.dtype == MXW_DTYPE_Q8_SP_F16) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const size_t w_off = static_cast<size_t>(row) * nb_row * 4u;
        const uint32_t* hi_qs = file.tensor_qs_hi(w) + w_off;
        const uint32_t* lo_qs = file.tensor_qs_lo(w) + w_off;
        const uint16_t* scales_f16 = file.tensor_scales_f16(w) + static_cast<size_t>(row) * nb_row;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const uint32_t* hb = hi_qs + static_cast<size_t>(b) * 4u;
            const uint32_t* lb = lo_qs + static_cast<size_t>(b) * 4u;
            const float sc = mxw_fp16_to_fp32(scales_f16[b]);
            for (uint32_t i = 0; i < 32u; ++i) {
                out[static_cast<size_t>(b) * 32u + i] = static_cast<float>(mxw_q8sp_reconstruct_q(hb, lb, i)) * sc;
            }
        }
    } else if (w.dtype == MXW_DTYPE_Q4_K32) {
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) + static_cast<size_t>(row) * nsb * 16u;
        const uint32_t* ksc = file.tensor_kscales(w) + static_cast<size_t>(row) * nsb;
        for (uint32_t sb = 0; sb < nsb; ++sb) {
            const uint32_t kv = ksc[sb];
            for (uint32_t b = 0; b < 4u; ++b) {
                const float sc = mxw_k32_subblock_scale(kv, b);
                const uint32_t* qb = qs + (static_cast<size_t>(sb) * 4u + b) * 4u;
                float* ob = out + (static_cast<size_t>(sb) * 4u + b) * 32u;
                for (uint32_t i = 0; i < 32u; ++i) ob[i] = mxw_q4s_dequant_elem(qb, sc, i);
            }
        }
    } else if (w.dtype == MXW_DTYPE_Q5_K32) {
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        dequant_q5_k32_row(
            out,
            reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) + static_cast<size_t>(row) * nsb * 16u,
            file.tensor_kscales(w) + static_cast<size_t>(row) * nsb,
            static_cast<const uint32_t*>(file.tensor_aux(w)) + static_cast<size_t>(row) * nsb * 4u,
            cols);
    } else if (w.dtype == MXW_DTYPE_Q5_S32_F16) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const uint32_t* lo4 = reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) + static_cast<size_t>(row) * nb_row * 4u;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(file.tensor_qs(w) + w.scales_offset) + static_cast<size_t>(row) * nb_row;
        const uint32_t* hi1 = static_cast<const uint32_t*>(file.tensor_aux(w)) + static_cast<size_t>(row) * nb_row;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const float s = mxw_fp16_to_fp32(sc[b]);
            const uint32_t* qb = lo4 + static_cast<size_t>(b) * 4u;
            uint32_t hb = hi1[b];
            float* ob = out + static_cast<size_t>(b) * 32u;
            for (uint32_t ww = 0; ww < 4u; ++ww) {
                uint32_t word = qb[ww];
                const uint32_t base = ww * 8u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t q = (word & 0xFu) | ((hb & 1u) << 4);
                    ob[base + k] = static_cast<float>(static_cast<int32_t>(q) - 16) * s;
                    word >>= 4;
                    hb >>= 1;
                }
            }
        }
    } else if (w.dtype == MXW_DTYPE_NF3_K32) {
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        dequant_nf3_k32_row(
            out,
            reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) + static_cast<size_t>(row) * nsb * 8u,
            file.tensor_kscales(w) + static_cast<size_t>(row) * nsb,
            static_cast<const uint32_t*>(file.tensor_aux(w)) + static_cast<size_t>(row) * nsb * 4u,
            cols);
    } else if (w.dtype == MXW_DTYPE_IQ3_300) {
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        const uint8_t* is0 = file.tensor_qs(w) + static_cast<size_t>(row) * nsb * 32u;
        const uint32_t* ksc = file.tensor_kscales(w) + static_cast<size_t>(row) * nsb;
        const uint8_t* aux = static_cast<const uint8_t*>(file.tensor_aux(w));
        const int8_t* lut = reinterpret_cast<const int8_t*>(aux);
        const uint32_t* s123 = reinterpret_cast<const uint32_t*>(aux + 512u) + static_cast<size_t>(row) * nsb * 3u;
        constexpr float kInv127 = 1.0f / 127.0f;
        for (uint32_t sb = 0; sb < nsb; ++sb) {
            const uint32_t kv = ksc[sb];
            const uint8_t* sb_is0 = is0 + static_cast<size_t>(sb) * 32u;
            const uint32_t w1 = s123[static_cast<size_t>(sb) * 3u + 0u];
            const uint32_t w2 = s123[static_cast<size_t>(sb) * 3u + 1u];
            const uint32_t w3 = s123[static_cast<size_t>(sb) * 3u + 2u];
            float* os = out + static_cast<size_t>(sb) * 128u;
            for (uint32_t b = 0; b < 4u; ++b) {
                const float sc = mxw_k32_subblock_scale(kv, b) * kInv127;
                for (uint32_t g = b * 8u; g < b * 8u + 8u; ++g) {
                    const uint8_t byte = sb_is0[g];
                    const int8_t* lv = lut + static_cast<size_t>(byte & 0x7Fu) * 4u;
                    float* og = os + static_cast<size_t>(g) * 4u;
                    og[0] = ((byte & 0x80u) ? -static_cast<float>(lv[0]) : static_cast<float>(lv[0])) * sc;
                    og[1] = (((w1 >> g) & 1u) ? -static_cast<float>(lv[1]) : static_cast<float>(lv[1])) * sc;
                    og[2] = (((w2 >> g) & 1u) ? -static_cast<float>(lv[2]) : static_cast<float>(lv[2])) * sc;
                    og[3] = (((w3 >> g) & 1u) ? -static_cast<float>(lv[3]) : static_cast<float>(lv[3])) * sc;
                }
            }
        }
    } else if (w.dtype == MXW_DTYPE_CF3_300) {
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        dequant_cf3_300_row(
            out,
            reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) + static_cast<size_t>(row) * nsb * 8u,
            file.tensor_kscales(w) + static_cast<size_t>(row) * nsb,
            static_cast<const uint32_t*>(file.tensor_aux(w)) + static_cast<size_t>(row) * nsb * 3u,
            cols);
    } else if (w.dtype == MXW_DTYPE_CF3_K32) {
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        dequant_cf3_k32_row(
            out,
            reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) + static_cast<size_t>(row) * nsb * 8u,
            file.tensor_kscales(w) + static_cast<size_t>(row) * nsb,
            static_cast<const uint32_t*>(file.tensor_aux(w)) + static_cast<size_t>(row) * nsb * 4u,
            cols);
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB) {
        const uint8_t* base = file.tensor_qs(w);
        const uint32_t tier_h = static_cast<uint32_t>(w.num_blocks);
        const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(w.rows, w.cols, tier_h);
        const uint32_t* row_map = reinterpret_cast<const uint32_t*>(base + L.row_map_off);
        const uint32_t entry = row_map[row];
        const bool is_l = (entry >> 31) != 0u;
        const uint32_t phys = entry & 0x7FFFFFFFu;
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        if (!is_l) {
            dequant_q5_k32_row(
                out,
                reinterpret_cast<const uint32_t*>(base + L.tier_h_lo4_off) + static_cast<size_t>(phys) * nsb * 16u,
                reinterpret_cast<const uint32_t*>(base + L.tier_h_kscale_off) + static_cast<size_t>(phys) * nsb,
                reinterpret_cast<const uint32_t*>(base + L.tier_h_hi1_off) + static_cast<size_t>(phys) * nsb * 4u,
                cols);
        } else {
            dequant_nf3_k32_row(
                out,
                reinterpret_cast<const uint32_t*>(base + L.tier_l_lo2_off) + static_cast<size_t>(phys) * nsb * 8u,
                reinterpret_cast<const uint32_t*>(base + L.tier_l_kscale_off) + static_cast<size_t>(phys) * nsb,
                reinterpret_cast<const uint32_t*>(base + L.tier_l_hi1_off) + static_cast<size_t>(phys) * nsb * 4u,
                cols);
        }
    } else if (w.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
        const uint8_t* base = file.tensor_qs(w);
        const uint32_t tier_h = static_cast<uint32_t>(w.num_blocks);
        const uint32_t tier_m = file.header().vocab_tier_m_rows;
        const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(w.rows, w.cols, tier_h, tier_m);
        const uint32_t* row_map = reinterpret_cast<const uint32_t*>(base + L.row_map_off);
        const uint32_t entry = row_map[row];
        const uint32_t tier = entry >> 30;
        const uint32_t phys = entry & 0x3FFFFFFFu;
        const uint32_t nsb = cols / MXW_SUPERBLOCK_SIZE;
        if (tier == 0u) {
            dequant_q5_k32_row(
                out,
                reinterpret_cast<const uint32_t*>(base + L.tier_h_lo4_off) + static_cast<size_t>(phys) * nsb * 16u,
                reinterpret_cast<const uint32_t*>(base + L.tier_h_kscale_off) + static_cast<size_t>(phys) * nsb,
                reinterpret_cast<const uint32_t*>(base + L.tier_h_hi1_off) + static_cast<size_t>(phys) * nsb * 4u,
                cols);
        } else if (tier == 1u) {
            const uint32_t* qs = reinterpret_cast<const uint32_t*>(base + L.tier_m_qs_off) + static_cast<size_t>(phys) * nsb * 16u;
            const uint32_t* ksc = reinterpret_cast<const uint32_t*>(base + L.tier_m_kscale_off) + static_cast<size_t>(phys) * nsb;
            for (uint32_t sb = 0; sb < nsb; ++sb) {
                const uint32_t kv = ksc[sb];
                for (uint32_t b = 0; b < 4u; ++b) {
                    const float sc = mxw_k32_subblock_scale(kv, b);
                    const uint32_t* qb = qs + (static_cast<size_t>(sb) * 4u + b) * 4u;
                    float* ob = out + (static_cast<size_t>(sb) * 4u + b) * 32u;
                    for (uint32_t i = 0; i < 32u; ++i) ob[i] = mxw_q4s_dequant_elem(qb, sc, i);
                }
            }
        } else {
            dequant_cf3_300_row(
                out,
                reinterpret_cast<const uint32_t*>(base + L.tier_l_lo_off) + static_cast<size_t>(phys) * nsb * 8u,
                reinterpret_cast<const uint32_t*>(base + L.tier_l_uf_kscale_off) + static_cast<size_t>(phys) * nsb,
                reinterpret_cast<const uint32_t*>(base + L.tier_l_p2_off) + static_cast<size_t>(phys) * nsb * 3u,
                cols);
        }
    }
}

struct LayerPtrs {
    uint8_t layer_type = MXW_LAYER_FULL_ATTENTION;
    uint32_t kv_idx = 0;   /* Index into full-attn KV or SWA KV pool */
    uint32_t conv_idx = 0; /* Index into ShortConv or GatedDeltaNet state pool */

    const MxwTensorDesc* input_norm = nullptr;
    const MxwTensorDesc* post_attn_norm = nullptr;
    const MxwTensorDesc* post_operator_norm = nullptr;
    const MxwTensorDesc* post_ffn_norm = nullptr;

    /* Attention tensors */
    const MxwTensorDesc* q_norm = nullptr;
    const MxwTensorDesc* k_norm = nullptr;
    const MxwTensorDesc* q_proj = nullptr;
    const MxwTensorDesc* k_proj = nullptr;
    const MxwTensorDesc* v_proj = nullptr;
    const MxwTensorDesc* o_proj = nullptr;
    const MxwTensorDesc* attn_gate_proj = nullptr;

    /* ShortConv tensors */
    const MxwTensorDesc* conv_in_proj = nullptr;
    const MxwTensorDesc* conv_weight = nullptr;
    const MxwTensorDesc* conv_out_proj = nullptr;
    const MxwTensorDesc* conv_bias = nullptr;

    /* Gated DeltaNet tensors (v3) */
    const MxwTensorDesc* ssm_in_qkv = nullptr;
    const MxwTensorDesc* ssm_in_z = nullptr;
    const MxwTensorDesc* ssm_in_ba = nullptr;
    const MxwTensorDesc* ssm_conv1d = nullptr;
    const MxwTensorDesc* ssm_conv_bias = nullptr;
    const MxwTensorDesc* ssm_a_log = nullptr;
    const MxwTensorDesc* ssm_dt_bias = nullptr;
    const MxwTensorDesc* ssm_norm = nullptr;
    const MxwTensorDesc* ssm_out_proj = nullptr;

    /* FFN tensors */
    const MxwTensorDesc* gate_proj = nullptr;
    const MxwTensorDesc* up_proj = nullptr;
    const MxwTensorDesc* down_proj = nullptr;
    const MxwTensorDesc* down_proj_hi = nullptr;
};

using CpuTapCallback = void (*)(int32_t layer_idx,
                                uint32_t pos,
                                const float* hidden,
                                uint32_t hidden_size,
                                void* user_data);

struct KvPool {
    uint32_t num_layers = 0;
    uint32_t cap = 0;
    uint32_t nKV = 0;
    uint32_t D = 0;
    uint32_t kv_dim = 0;
    uint32_t rot_dim = 0;   /* For HYBRID: leading INT8 dims (multiple of 32) */
    uint32_t pass_dim = 0;  /* For HYBRID: D - rot_dim (multiple of 32) */
    KvCacheDtype dtype = KvCacheDtype::FP32;

    std::vector<float> k_f32, v_f32;
    std::vector<int8_t> k_i8, v_i8;
    std::vector<float> k_sc, v_sc;

    /* HYBRID (Option A) buffers:
     * K_rot [0..rot_dim-1]: int8 + FP16 scale per 32
     * K_pass [rot_dim..D-1]: packed int4 (2/byte, sym [-8..7] + 8) + FP16 scale per 32
     * V [0..D-1]: packed int4 (2/byte, sym [-8..7] + 8) + FP16 scale per 32 */
    std::vector<int8_t> hyb_k_rot;
    std::vector<uint8_t> hyb_k_pass;
    std::vector<uint8_t> hyb_v_i4;
    std::vector<uint16_t> hyb_k_sc;
    std::vector<uint16_t> hyb_v_sc;

    uint64_t allocate(uint32_t layers, uint32_t capacity, uint32_t n_kv,
                      uint32_t head_dim, KvCacheDtype dt, uint32_t rot_d = 0) {
        num_layers = layers;
        cap = capacity;
        nKV = n_kv;
        D = head_dim;
        kv_dim = n_kv * head_dim;
        dtype = dt;
        rot_dim = (rot_d > 0 && rot_d <= D && (rot_d % 32u) == 0u) ? rot_d : D;
        pass_dim = D - rot_dim;

        k_f32.clear(); v_f32.clear();
        k_i8.clear(); v_i8.clear();
        k_sc.clear(); v_sc.clear();
        hyb_k_rot.clear(); hyb_k_pass.clear(); hyb_v_i4.clear();
        hyb_k_sc.clear(); hyb_v_sc.clear();

        const size_t kv_slots = static_cast<size_t>(num_layers) * cap * kv_dim;
        const size_t head_slots = static_cast<size_t>(num_layers) * cap * nKV;
        if (dtype == KvCacheDtype::FP32) {
            k_f32.assign(kv_slots, 0.0f);
            v_f32.assign(kv_slots, 0.0f);
            return 2ull * kv_slots * sizeof(float);
        } else if (dtype == KvCacheDtype::INT8) {
            k_i8.assign(kv_slots, 0);
            v_i8.assign(kv_slots, 0);
            k_sc.assign(head_slots, 0.0f);
            v_sc.assign(head_slots, 0.0f);
            return 2ull * (kv_slots * sizeof(int8_t) + head_slots * sizeof(float));
        } else {
            const uint32_t blk_per_head = D / 32u;
            hyb_k_rot.assign(head_slots * rot_dim, 0);
            hyb_k_pass.assign(head_slots * (pass_dim / 2u), 0u);
            hyb_v_i4.assign(head_slots * (D / 2u), 0u);
            hyb_k_sc.assign(head_slots * blk_per_head, 0u);
            hyb_v_sc.assign(head_slots * blk_per_head, 0u);
            return hyb_k_rot.size() + hyb_k_pass.size() + hyb_v_i4.size() +
                   (hyb_k_sc.size() + hyb_v_sc.size()) * sizeof(uint16_t);
        }
    }

    void copy_from(const KvPool& src) {
        if (dtype == KvCacheDtype::FP32) {
            if (!k_f32.empty()) std::memcpy(k_f32.data(), src.k_f32.data(), k_f32.size() * sizeof(float));
            if (!v_f32.empty()) std::memcpy(v_f32.data(), src.v_f32.data(), v_f32.size() * sizeof(float));
        } else if (dtype == KvCacheDtype::INT8) {
            if (!k_i8.empty()) std::memcpy(k_i8.data(), src.k_i8.data(), k_i8.size());
            if (!v_i8.empty()) std::memcpy(v_i8.data(), src.v_i8.data(), v_i8.size());
            if (!k_sc.empty()) std::memcpy(k_sc.data(), src.k_sc.data(), k_sc.size() * sizeof(float));
            if (!v_sc.empty()) std::memcpy(v_sc.data(), src.v_sc.data(), v_sc.size() * sizeof(float));
        } else {
            if (!hyb_k_rot.empty()) std::memcpy(hyb_k_rot.data(), src.hyb_k_rot.data(), hyb_k_rot.size());
            if (!hyb_k_pass.empty()) std::memcpy(hyb_k_pass.data(), src.hyb_k_pass.data(), hyb_k_pass.size());
            if (!hyb_v_i4.empty()) std::memcpy(hyb_v_i4.data(), src.hyb_v_i4.data(), hyb_v_i4.size());
            if (!hyb_k_sc.empty()) std::memcpy(hyb_k_sc.data(), src.hyb_k_sc.data(), hyb_k_sc.size() * sizeof(uint16_t));
            if (!hyb_v_sc.empty()) std::memcpy(hyb_v_sc.data(), src.hyb_v_sc.data(), hyb_v_sc.size() * sizeof(uint16_t));
        }
    }

    void reset() {
        if (dtype == KvCacheDtype::FP32) {
            std::fill(k_f32.begin(), k_f32.end(), 0.0f);
            std::fill(v_f32.begin(), v_f32.end(), 0.0f);
        } else if (dtype == KvCacheDtype::INT8) {
            std::fill(k_i8.begin(), k_i8.end(), static_cast<int8_t>(0));
            std::fill(v_i8.begin(), v_i8.end(), static_cast<int8_t>(0));
            std::fill(k_sc.begin(), k_sc.end(), 0.0f);
            std::fill(v_sc.begin(), v_sc.end(), 0.0f);
        } else {
            std::fill(hyb_k_rot.begin(), hyb_k_rot.end(), static_cast<int8_t>(0));
            std::fill(hyb_k_pass.begin(), hyb_k_pass.end(), static_cast<uint8_t>(0));
            std::fill(hyb_v_i4.begin(), hyb_v_i4.end(), static_cast<uint8_t>(0));
            std::fill(hyb_k_sc.begin(), hyb_k_sc.end(), static_cast<uint16_t>(0));
            std::fill(hyb_v_sc.begin(), hyb_v_sc.end(), static_cast<uint16_t>(0));
        }
    }

    void store(uint32_t layer_idx, uint32_t slot, const float* k, const float* v) {
        const size_t kv_base = (static_cast<size_t>(layer_idx) * cap + slot) * kv_dim;
        if (dtype == KvCacheDtype::FP32) {
            std::memcpy(k_f32.data() + kv_base, k, kv_dim * sizeof(float));
            std::memcpy(v_f32.data() + kv_base, v, kv_dim * sizeof(float));
        } else if (dtype == KvCacheDtype::INT8) {
            const size_t sc_base = (static_cast<size_t>(layer_idx) * cap + slot) * nKV;
            for (uint32_t kvd = 0; kvd < nKV; ++kvd) {
                const float* kh = k + static_cast<size_t>(kvd) * D;
                const float* vh = v + static_cast<size_t>(kvd) * D;
                int8_t* kq = k_i8.data() + kv_base + static_cast<size_t>(kvd) * D;
                int8_t* vq = v_i8.data() + kv_base + static_cast<size_t>(kvd) * D;
                float kmax = 0.0f, vmax = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    kmax = std::max(kmax, std::fabs(kh[d]));
                    vmax = std::max(vmax, std::fabs(vh[d]));
                }
                const float ks = kmax / 127.0f;
                const float vs = vmax / 127.0f;
                k_sc[sc_base + kvd] = ks;
                v_sc[sc_base + kvd] = vs;
                const float iks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
                const float ivs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    const int32_t qk = static_cast<int32_t>(std::rint(kh[d] * iks));
                    const int32_t qv = static_cast<int32_t>(std::rint(vh[d] * ivs));
                    kq[d] = static_cast<int8_t>(std::clamp(qk, -127, 127));
                    vq[d] = static_cast<int8_t>(std::clamp(qv, -127, 127));
                }
            }
        } else {
            const uint32_t nb_head = D / 32u;
            const uint32_t nb_rot = rot_dim / 32u;
            const uint32_t nb_pass = pass_dim / 32u;
            for (uint32_t kvd = 0; kvd < nKV; ++kvd) {
                const size_t h_idx = (static_cast<size_t>(layer_idx) * cap + slot) * nKV + kvd;
                const float* kh = k + static_cast<size_t>(kvd) * D;
                const float* vh = v + static_cast<size_t>(kvd) * D;
                int8_t* kr_dst = hyb_k_rot.data() + h_idx * rot_dim;
                uint8_t* kp_dst = hyb_k_pass.data() + h_idx * (pass_dim / 2u);
                uint8_t* vi_dst = hyb_v_i4.data() + h_idx * (D / 2u);
                uint16_t* ksc_dst = hyb_k_sc.data() + h_idx * nb_head;
                uint16_t* vsc_dst = hyb_v_sc.data() + h_idx * nb_head;

                // K_rot: INT8 with FP16 scale per 32
                for (uint32_t b = 0; b < nb_rot; ++b) {
                    const float* kb = kh + static_cast<size_t>(b) * 32u;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(kb[i]));
                    const uint16_t sf16 = fp32_to_fp16_cpu(amax / 127.0f);
                    ksc_dst[b] = sf16;
                    const float s = mxw_fp16_to_fp32(sf16);
                    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    int8_t* dst = kr_dst + static_cast<size_t>(b) * 32u;
                    for (uint32_t i = 0; i < 32u; ++i) {
                        const int32_t q = static_cast<int32_t>(std::rint(kb[i] * inv));
                        dst[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
                    }
                }
                // K_pass: INT4 symmetric [-8..7] with FP16 scale per 32
                for (uint32_t b = 0; b < nb_pass; ++b) {
                    const float* kb = kh + rot_dim + static_cast<size_t>(b) * 32u;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(kb[i]));
                    const uint16_t sf16 = fp32_to_fp16_cpu(amax / 7.0f);
                    ksc_dst[nb_rot + b] = sf16;
                    const float s = mxw_fp16_to_fp32(sf16);
                    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    uint8_t* dst = kp_dst + static_cast<size_t>(b) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const int32_t q0 = std::clamp(static_cast<int32_t>(std::rint(kb[2u * i] * inv)), -8, 7) + 8;
                        const int32_t q1 = std::clamp(static_cast<int32_t>(std::rint(kb[2u * i + 1u] * inv)), -8, 7) + 8;
                        dst[i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                    }
                }
                // V: INT4 symmetric [-8..7] with FP16 scale per 32
                for (uint32_t b = 0; b < nb_head; ++b) {
                    const float* vb = vh + static_cast<size_t>(b) * 32u;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(vb[i]));
                    const uint16_t sf16 = fp32_to_fp16_cpu(amax / 7.0f);
                    vsc_dst[b] = sf16;
                    const float s = mxw_fp16_to_fp32(sf16);
                    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    uint8_t* dst = vi_dst + static_cast<size_t>(b) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const int32_t q0 = std::clamp(static_cast<int32_t>(std::rint(vb[2u * i] * inv)), -8, 7) + 8;
                        const int32_t q1 = std::clamp(static_cast<int32_t>(std::rint(vb[2u * i + 1u] * inv)), -8, 7) + 8;
                        dst[i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                    }
                }
            }
        }
    }

    float dot_k(uint32_t layer_idx, uint32_t slot, uint32_t kvd, const float* qh) const {
        const size_t kv_off = (static_cast<size_t>(layer_idx) * cap + slot) * kv_dim +
                              static_cast<size_t>(kvd) * D;
        if (dtype == KvCacheDtype::FP32) {
            const float* kh = k_f32.data() + kv_off;
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) dot += qh[d] * kh[d];
            return dot;
        } else if (dtype == KvCacheDtype::INT8) {
            const int8_t* kq = k_i8.data() + kv_off;
            const float ks = k_sc[(static_cast<size_t>(layer_idx) * cap + slot) * nKV + kvd];
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) dot += qh[d] * static_cast<float>(kq[d]);
            return dot * ks;
        } else {
            const uint32_t nb_head = D / 32u;
            const uint32_t nb_rot = rot_dim / 32u;
            const uint32_t nb_pass = pass_dim / 32u;
            const size_t h_idx = (static_cast<size_t>(layer_idx) * cap + slot) * nKV + kvd;
            const int8_t* kr = hyb_k_rot.data() + h_idx * rot_dim;
            const uint8_t* kp = hyb_k_pass.data() + h_idx * (pass_dim / 2u);
            const uint16_t* ksc = hyb_k_sc.data() + h_idx * nb_head;
            float dot = 0.0f;
            for (uint32_t b = 0; b < nb_rot; ++b) {
                const float s = mxw_fp16_to_fp32(ksc[b]);
                const int8_t* kb = kr + static_cast<size_t>(b) * 32u;
                const float* qb = qh + static_cast<size_t>(b) * 32u;
                float bs = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) bs += qb[i] * static_cast<float>(kb[i]);
                dot += bs * s;
            }
            for (uint32_t b = 0; b < nb_pass; ++b) {
                const float s = mxw_fp16_to_fp32(ksc[nb_rot + b]);
                const uint8_t* kb = kp + static_cast<size_t>(b) * 16u;
                const float* qb = qh + rot_dim + static_cast<size_t>(b) * 32u;
                float bs = 0.0f;
                for (uint32_t i = 0; i < 16u; ++i) {
                    const uint8_t pk = kb[i];
                    const int32_t q0 = static_cast<int32_t>(pk & 0xFu) - 8;
                    const int32_t q1 = static_cast<int32_t>(pk >> 4) - 8;
                    bs += qb[2u * i] * static_cast<float>(q0) + qb[2u * i + 1u] * static_cast<float>(q1);
                }
                dot += bs * s;
            }
            return dot;
        }
    }

    void accum_v(uint32_t layer_idx, uint32_t slot, uint32_t kvd, float p, float* oh) const {
        const size_t kv_off = (static_cast<size_t>(layer_idx) * cap + slot) * kv_dim +
                              static_cast<size_t>(kvd) * D;
        if (dtype == KvCacheDtype::FP32) {
            const float* vh = v_f32.data() + kv_off;
            for (uint32_t d = 0; d < D; ++d) oh[d] += p * vh[d];
        } else if (dtype == KvCacheDtype::INT8) {
            const int8_t* vq = v_i8.data() + kv_off;
            const float ps = p * v_sc[(static_cast<size_t>(layer_idx) * cap + slot) * nKV + kvd];
            for (uint32_t d = 0; d < D; ++d) oh[d] += ps * static_cast<float>(vq[d]);
        } else {
            const uint32_t nb_head = D / 32u;
            const size_t h_idx = (static_cast<size_t>(layer_idx) * cap + slot) * nKV + kvd;
            const uint8_t* vi = hyb_v_i4.data() + h_idx * (D / 2u);
            const uint16_t* vsc = hyb_v_sc.data() + h_idx * nb_head;
            for (uint32_t b = 0; b < nb_head; ++b) {
                const float ps = p * mxw_fp16_to_fp32(vsc[b]);
                const uint8_t* vb = vi + static_cast<size_t>(b) * 16u;
                float* ob = oh + static_cast<size_t>(b) * 32u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    const uint8_t pk = vb[i];
                    const int32_t q0 = static_cast<int32_t>(pk & 0xFu) - 8;
                    const int32_t q1 = static_cast<int32_t>(pk >> 4) - 8;
                    ob[2u * i] += ps * static_cast<float>(q0);
                    ob[2u * i + 1u] += ps * static_cast<float>(q1);
                }
            }
        }
    }
};

class CpuEngine final : public InferenceEngine {
public:
    void set_tap_callback(CpuTapCallback cb, void* user_data) {
        tap_cb_ = cb;
        tap_user_data_ = user_data;
    }

    bool load(const std::string& mxw_path,
              const EngineConfig& cfg,
              std::string* err = nullptr) override {
        cfg_ = cfg;
        if (!file_.open(mxw_path, err)) return false;

        const MxwHeader& h = file_.header();
        const bool is_qwen3   = (h.arch_id == MXW_ARCH_QWEN3 || h.arch_id == 0u);
        const bool is_lfm3    = (h.arch_id == MXW_ARCH_LFM3);
        const bool is_qwen3_5 = (h.arch_id == MXW_ARCH_QWEN3_5);
        if (!is_qwen3 && !is_lfm3 && !is_qwen3_5) {
            if (err) *err = "Unsupported model arch_id";
            return false;
        }
        if (cfg_.max_seq_len == 0 || cfg_.max_seq_len > h.max_position_embeddings) {
            if (err) *err = "Invalid max_seq_len";
            return false;
        }

        pool_.init(cfg_.num_threads);

        use_sandwich_            = ((h.flags & MXW_FLAG_SANDWICH_NORM) != 0);
        has_attn_gate_           = ((h.flags & MXW_FLAG_ATTN_GATE) != 0);
        has_elemwise_attn_gate_  = ((h.flags & MXW_FLAG_ELEMWISE_ATTN_GATE) != 0);
        has_qk_norm_             = ((h.flags & MXW_FLAG_QK_NORM) != 0);
        has_conv_bias_           = ((h.flags & MXW_FLAG_CONV_BIAS) != 0);
        zero_centered_rmsnorm_   = ((h.flags & MXW_FLAG_ZERO_CENTERED_RMSNORM) != 0);
        split_half_partial_rope_ = ((h.flags & MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE) != 0);

        conv_k_    = h.conv_kernel;
        conv_hist_ = (conv_k_ > 0) ? (conv_k_ - 1u) : 0u;
        swa_window_ = h.sliding_window;

        lin_nk_ = h.linear_num_key_heads;
        lin_nv_ = h.linear_num_value_heads;
        lin_dk_ = h.linear_key_head_dim;
        lin_dv_ = h.linear_value_head_dim;
        lin_k_  = h.linear_conv_kernel_dim;
        lin_hist_ = (lin_k_ > 0) ? (lin_k_ - 1u) : 0u;
        lin_key_dim_ = lin_nk_ * lin_dk_;
        lin_val_dim_ = lin_nv_ * lin_dv_;
        lin_conv_dim_ = 2u * lin_key_dim_ + lin_val_dim_;

        embed_      = file_.find_tensor(MXW_TENSOR_EMBED_TOKENS, -1);
        final_norm_ = file_.find_tensor(MXW_TENSOR_FINAL_NORM, -1);
        if ((h.flags & MXW_FLAG_TIE_WORD_EMBEDDINGS) != 0) {
            lm_head_ = embed_;
        } else {
            lm_head_ = file_.find_tensor(MXW_TENSOR_LM_HEAD, -1);
        }
        if (!embed_ || !final_norm_ || !lm_head_) {
            if (err) *err = "Missing global tensor(s) in .mxw file";
            return false;
        }

        // Determine valid_vocab_ (mask trailing zero-padding rows such as 248070..248319 in Qwen3.5-4B)
        valid_vocab_ = h.vocab_size;
        if (cfg_.active_vocab_size > 0 && cfg_.active_vocab_size <= h.vocab_size) {
            valid_vocab_ = cfg_.active_vocab_size;
        } else if (h.active_vocab_size > 0 && h.active_vocab_size <= h.vocab_size) {
            valid_vocab_ = h.active_vocab_size;
        } else if (lm_head_->dtype == MXW_DTYPE_TIERED_VOCAB) {
            const uint32_t min_valid = std::max(h.think_end_token_id, h.im_end_token_id) + 1u;
            const uint8_t* base = file_.tensor_qs(*lm_head_);
            const uint32_t tier_h = static_cast<uint32_t>(lm_head_->num_blocks);
            const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(lm_head_->rows, lm_head_->cols, tier_h);
            const uint32_t* row_map = reinterpret_cast<const uint32_t*>(base + L.row_map_off);
            const uint32_t* ksc_h = reinterpret_cast<const uint32_t*>(base + L.tier_h_kscale_off);
            const uint32_t* ksc_l = reinterpret_cast<const uint32_t*>(base + L.tier_l_kscale_off);
            const uint32_t nsb_row = lm_head_->cols / MXW_SUPERBLOCK_SIZE;
            auto row_ksc = [&](uint32_t r) -> const uint32_t* {
                const uint32_t rm = row_map[r];
                const bool is_l = (rm & 0x80000000u) != 0u;
                const uint32_t pr = rm & 0x7FFFFFFFu;
                return (is_l ? ksc_l : ksc_h) + static_cast<size_t>(pr) * nsb_row;
            };
            if (h.vocab_size > min_valid) {
                const uint32_t* last_ksc = row_ksc(h.vocab_size - 1u);
                bool last_all_zero = true;
                for (uint32_t sb = 0; sb < nsb_row; ++sb) {
                    if ((last_ksc[sb] & 0x7FFFu) != 0u) { last_all_zero = false; break; }
                }
                uint32_t v_end = h.vocab_size - 1u;
                while (v_end > min_valid) {
                    const uint32_t* ksc = row_ksc(v_end - 1u);
                    if (last_all_zero) {
                        bool all_zero = true;
                        for (uint32_t sb = 0; sb < nsb_row; ++sb) {
                            if ((ksc[sb] & 0x7FFFu) != 0u) { all_zero = false; break; }
                        }
                        if (!all_zero) break;
                    } else {
                        if (std::memcmp(ksc, last_ksc, static_cast<size_t>(nsb_row) * sizeof(uint32_t)) != 0) break;
                    }
                    --v_end;
                }
                if (last_all_zero) {
                    valid_vocab_ = v_end;
                } else if (h.arch_id == MXW_ARCH_QWEN3_5 && min_valid > 0u &&
                           min_valid < h.vocab_size && (h.vocab_size - min_valid) <= 512u &&
                           (row_map[min_valid - 1u] & 0x80000000u) == 0u) {
                    bool tail_all_tier_l = true;
                    for (uint32_t r = min_valid; r < h.vocab_size; ++r) {
                        if ((row_map[r] & 0x80000000u) == 0u) {
                            tail_all_tier_l = false;
                            break;
                        }
                    }
                    if (tail_all_tier_l) valid_vocab_ = min_valid;
                }
            }
        } else if (lm_head_->dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
            const uint32_t min_valid = std::max(h.think_end_token_id, h.im_end_token_id) + 1u;
            const uint8_t* base = file_.tensor_qs(*lm_head_);
            const uint32_t tier_h = static_cast<uint32_t>(lm_head_->num_blocks);
            const uint32_t tier_m = h.vocab_tier_m_rows;
            const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(lm_head_->rows, lm_head_->cols, tier_h, tier_m);
            const uint32_t* row_map = reinterpret_cast<const uint32_t*>(base + L.row_map_off);
            const uint32_t* ksc_h = reinterpret_cast<const uint32_t*>(base + L.tier_h_kscale_off);
            const uint32_t* ksc_m = reinterpret_cast<const uint32_t*>(base + L.tier_m_kscale_off);
            const uint32_t* ksc_l = reinterpret_cast<const uint32_t*>(base + L.tier_l_uf_kscale_off);
            const uint32_t nsb_row = lm_head_->cols / MXW_SUPERBLOCK_SIZE;
            auto row_is_zero = [&](uint32_t r) -> bool {
                const uint32_t rm = row_map[r];
                const uint32_t tier = rm >> 30;
                const uint32_t pr = rm & 0x3FFFFFFFu;
                const uint32_t* ksc = (tier == 0u ? ksc_h : (tier == 1u ? ksc_m : ksc_l)) + static_cast<size_t>(pr) * nsb_row;
                const uint32_t mask = (tier == 2u) ? 0x0FFFu : 0x7FFFu;
                for (uint32_t sb = 0; sb < nsb_row; ++sb) {
                    if ((ksc[sb] & mask) != 0u) return false;
                }
                return true;
            };
            if (h.vocab_size > min_valid && row_is_zero(h.vocab_size - 1u)) {
                uint32_t v_end = h.vocab_size - 1u;
                while (v_end > min_valid && row_is_zero(v_end - 1u)) --v_end;
                valid_vocab_ = v_end;
            }
        }
        sample_cands_.reserve(h.vocab_size);
        sample_cdf_.reserve(h.vocab_size);

        num_full_attn_ = 0;
        num_swa_attn_  = 0;
        num_conv_      = 0;
        num_gdn_       = 0;
        layers_.assign(h.num_hidden_layers, LayerPtrs{});

        for (uint32_t l = 0; l < h.num_hidden_layers; ++l) {
            auto& lp = layers_[l];
            const int32_t li = static_cast<int32_t>(l);
            lp.layer_type = (h.version == MXW_FORMAT_VERSION)
                                ? static_cast<uint8_t>(MXW_LAYER_FULL_ATTENTION)
                                : h.layer_types[l];

            lp.input_norm     = file_.find_tensor(MXW_TENSOR_INPUT_NORM, li);
            lp.post_attn_norm = file_.find_tensor(MXW_TENSOR_POST_ATTN_NORM, li);
            lp.gate_proj      = file_.find_tensor(MXW_TENSOR_GATE_PROJ, li);
            lp.up_proj        = file_.find_tensor(MXW_TENSOR_UP_PROJ, li);
            lp.down_proj      = file_.find_tensor(MXW_TENSOR_DOWN_PROJ, li);
            lp.down_proj_hi   = file_.find_tensor(MXW_TENSOR_DOWN_PROJ_HI, li);
            if (!lp.input_norm || !lp.post_attn_norm ||
                !lp.gate_proj || !lp.up_proj || !lp.down_proj) {
                if (err) *err = "Missing common tensor(s) in layer " + std::to_string(l);
                return false;
            }
            if (use_sandwich_) {
                lp.post_operator_norm = file_.find_tensor(MXW_TENSOR_POST_OPERATOR_NORM, li);
                lp.post_ffn_norm      = file_.find_tensor(MXW_TENSOR_POST_FFN_NORM, li);
                if (!lp.post_operator_norm || !lp.post_ffn_norm) {
                    if (err) *err = "Missing sandwich norm tensor(s) in layer " + std::to_string(l);
                    return false;
                }
            }

            if (lp.layer_type == MXW_LAYER_CONV) {
                lp.conv_idx      = num_conv_++;
                lp.conv_in_proj  = file_.find_tensor(MXW_TENSOR_CONV_IN_PROJ, li);
                lp.conv_weight   = file_.find_tensor(MXW_TENSOR_CONV_WEIGHT, li);
                lp.conv_out_proj = file_.find_tensor(MXW_TENSOR_CONV_OUT_PROJ, li);
                if (has_conv_bias_) lp.conv_bias = file_.find_tensor(MXW_TENSOR_CONV_BIAS, li);
                if (!lp.conv_in_proj || !lp.conv_weight || !lp.conv_out_proj ||
                    (has_conv_bias_ && !lp.conv_bias)) {
                    if (err) *err = "Missing conv tensor(s) in layer " + std::to_string(l);
                    return false;
                }
            } else if (lp.layer_type == MXW_LAYER_GATED_DELTANET) {
                lp.conv_idx      = num_gdn_++;
                lp.ssm_in_qkv    = file_.find_tensor(MXW_TENSOR_SSM_IN_QKV, li);
                lp.ssm_in_z      = file_.find_tensor(MXW_TENSOR_SSM_IN_Z, li);
                lp.ssm_in_ba     = file_.find_tensor(MXW_TENSOR_SSM_IN_BA, li);
                lp.ssm_conv1d    = file_.find_tensor(MXW_TENSOR_SSM_CONV1D, li);
                lp.ssm_a_log     = file_.find_tensor(MXW_TENSOR_SSM_A_LOG, li);
                lp.ssm_dt_bias   = file_.find_tensor(MXW_TENSOR_SSM_DT_BIAS, li);
                lp.ssm_norm      = file_.find_tensor(MXW_TENSOR_SSM_NORM, li);
                lp.ssm_out_proj  = file_.find_tensor(MXW_TENSOR_SSM_OUT_PROJ, li);
                if (has_conv_bias_) lp.ssm_conv_bias = file_.find_tensor(MXW_TENSOR_SSM_CONV_BIAS, li);
                if (!lp.ssm_in_qkv || !lp.ssm_in_z || !lp.ssm_in_ba || !lp.ssm_conv1d ||
                    !lp.ssm_a_log || !lp.ssm_dt_bias || !lp.ssm_norm || !lp.ssm_out_proj) {
                    if (err) *err = "Missing GatedDeltaNet tensor(s) in layer " + std::to_string(l);
                    return false;
                }
            } else {
                lp.kv_idx = (lp.layer_type == MXW_LAYER_SLIDING_ATTENTION)
                                ? num_swa_attn_++
                                : num_full_attn_++;
                lp.q_proj = file_.find_tensor(MXW_TENSOR_Q_PROJ, li);
                lp.k_proj = file_.find_tensor(MXW_TENSOR_K_PROJ, li);
                lp.v_proj = file_.find_tensor(MXW_TENSOR_V_PROJ, li);
                lp.o_proj = file_.find_tensor(MXW_TENSOR_O_PROJ, li);
                if (has_qk_norm_) {
                    lp.q_norm = file_.find_tensor(MXW_TENSOR_Q_NORM, li);
                    lp.k_norm = file_.find_tensor(MXW_TENSOR_K_NORM, li);
                }
                if (has_attn_gate_ || has_elemwise_attn_gate_) {
                    lp.attn_gate_proj = file_.find_tensor(MXW_TENSOR_ATTN_GATE_PROJ, li);
                }
                if (!lp.q_proj || !lp.k_proj || !lp.v_proj || !lp.o_proj ||
                    (has_qk_norm_ && (!lp.q_norm || !lp.k_norm)) ||
                    ((has_attn_gate_ || has_elemwise_attn_gate_) && !lp.attn_gate_proj)) {
                    if (err) *err = "Missing attention tensor(s) in layer " + std::to_string(l);
                    return false;
                }
            }
        }

        // Pre-compute RoPE inv_freq in double
        const uint32_t D = h.head_dim;
        const uint32_t D2 = D / 2;
        const double theta_global = static_cast<double>(
            (h.rope_theta_global > 0.0f) ? h.rope_theta_global : h.rope_theta);
        const double theta_local = static_cast<double>(
            (h.rope_theta_local > 0.0f) ? h.rope_theta_local : static_cast<float>(theta_global));
        const float factor_global = (h.partial_rotary_factor_global > 0.0f)
                                        ? h.partial_rotary_factor_global : 1.0f;
        const float factor_local  = (h.partial_rotary_factor_local > 0.0f)
                                        ? h.partial_rotary_factor_local : 1.0f;
        rope_angles_global_ = static_cast<uint32_t>(static_cast<int>(factor_global * static_cast<float>(D)) / 2);
        rope_angles_local_  = static_cast<uint32_t>(static_cast<int>(factor_local * static_cast<float>(D)) / 2);

        const double denom_global = split_half_partial_rope_
                                        ? static_cast<double>(2u * rope_angles_global_)
                                        : static_cast<double>(D);
        const double denom_local = split_half_partial_rope_
                                       ? static_cast<double>(2u * rope_angles_local_)
                                       : static_cast<double>(D);

        inv_freq_global_.assign(D2, 0.0);
        for (uint32_t j = 0; j < rope_angles_global_; ++j) {
            inv_freq_global_[j] = 1.0 / std::pow(theta_global, static_cast<double>(2u * j) / denom_global);
        }
        inv_freq_local_.assign(D2, 0.0);
        for (uint32_t j = 0; j < rope_angles_local_; ++j) {
            inv_freq_local_[j] = 1.0 / std::pow(theta_local, static_cast<double>(2u * j) / denom_local);
        }
        cos_global_.assign(D2, 1.0f);
        sin_global_.assign(D2, 0.0f);
        cos_local_.assign(D2, 1.0f);
        sin_local_.assign(D2, 0.0f);

        // Allocate static scratchpad arenas (zero alloc during forward_token)
        const uint32_t H = h.hidden_size;
        const uint32_t I = h.intermediate_size;
        const uint32_t nH = h.num_attention_heads;
        const uint32_t nKV = h.num_key_value_heads;
        const uint32_t q_dim = nH * D;
        const uint32_t kv_dim = nKV * D;
        const uint32_t V = h.vocab_size;

        x_.assign(H, 0.0f);
        xb_.assign(H, 0.0f);
        xb2_.assign(H, 0.0f);
        q_.assign(q_dim, 0.0f);
        k_.assign(kv_dim, 0.0f);
        v_.assign(kv_dim, 0.0f);
        attn_out_.assign(q_dim, 0.0f);
        const uint32_t gate_sz = has_elemwise_attn_gate_ ? q_dim : (has_attn_gate_ ? nH : 0u);
        attn_gate_.assign(gate_sz, 0.0f);
        att_scores_.assign(cfg_.max_seq_len, 0.0f);
        bcx_.assign((num_conv_ > 0) ? (3u * H) : 0u, 0.0f);
        hb_.assign(I, 0.0f);
        hb2_.assign(I, 0.0f);
        logits_.assign(V, 0.0f);

        // Gated DeltaNet scratchpads
        if (num_gdn_ > 0) {
            gdn_qkv_.assign(lin_conv_dim_, 0.0f);
            gdn_z_.assign(lin_val_dim_, 0.0f);
            gdn_ba_.assign(2u * lin_nv_, 0.0f);
            gdn_out_.assign(lin_val_dim_, 0.0f);
            gdn_kv_mem_.assign(lin_dv_, 0.0f);
            gdn_delta_.assign(lin_dv_, 0.0f);
        } else {
            gdn_qkv_.clear(); gdn_z_.clear(); gdn_ba_.clear();
            gdn_out_.clear(); gdn_kv_mem_.clear(); gdn_delta_.clear();
        }

        history_.assign(cfg_.max_seq_len, kInvalidToken);
        seen_stamp_.assign(V, 0u);
        history_len_ = 0;
        seen_epoch_ = 0;

        // Allocate KV cache pools (Full + SWA ring buffer) and recurrent states
        const uint32_t rot_dim_global = 2u * rope_angles_global_;
        uint64_t kv_bytes = 0;
        if (num_full_attn_ > 0) {
            kv_bytes += full_kv_.allocate(num_full_attn_, cfg_.max_seq_len, nKV, D, cfg_.kv_dtype, rot_dim_global);
        } else {
            full_kv_.allocate(0, 0, nKV, D, cfg_.kv_dtype, rot_dim_global);
        }
        if (num_swa_attn_ > 0) {
            const uint32_t swa_cap = std::min(cfg_.max_seq_len, swa_window_);
            kv_bytes += swa_kv_.allocate(num_swa_attn_, swa_cap, nKV, D, cfg_.kv_dtype, 2u * rope_angles_local_);
            kv_bytes += swa_kv_snap_.allocate(num_swa_attn_, swa_cap, nKV, D, cfg_.kv_dtype, 2u * rope_angles_local_);
        } else {
            swa_kv_.allocate(0, 0, nKV, D, cfg_.kv_dtype);
            swa_kv_snap_.allocate(0, 0, nKV, D, cfg_.kv_dtype);
        }

        const size_t conv_slots = static_cast<size_t>(num_conv_) * H * conv_hist_;
        conv_state_.assign(conv_slots, 0.0f);
        conv_state_snap_.assign(conv_slots, 0.0f);
        kv_bytes += 2ull * conv_slots * sizeof(float);

        const size_t gdn_conv_slots = static_cast<size_t>(num_gdn_) * lin_conv_dim_ * lin_hist_;
        const size_t gdn_ssm_slots  = static_cast<size_t>(num_gdn_) * lin_nv_ * lin_dk_ * lin_dv_;
        gdn_conv_state_.assign(gdn_conv_slots, 0.0f);
        gdn_conv_state_snap_.assign(gdn_conv_slots, 0.0f);
        gdn_ssm_state_.assign(gdn_ssm_slots, 0.0f);
        gdn_ssm_state_snap_.assign(gdn_ssm_slots, 0.0f);
        kv_bytes += 2ull * (gdn_conv_slots + gdn_ssm_slots) * sizeof(float);

        snapshot_valid_ = false;
        snapshot_history_len_ = 0;
        snapshot_sample_counter_ = 0;
        snapshot_last_seed_ = ~0ull;
        sample_counter_ = 0;
        last_seed_ = ~0ull;

        mem_.weights_bytes = file_.file_size() - h.data_offset;
        mem_.kv_cache_bytes = kv_bytes;
        mem_.activations_bytes = (x_.size() + xb_.size() + xb2_.size() + q_.size() +
                                  k_.size() + v_.size() + attn_out_.size() +
                                  attn_gate_.size() + att_scores_.size() + bcx_.size() +
                                  hb_.size() + hb2_.size() + logits_.size() +
                                  gdn_qkv_.size() + gdn_z_.size() + gdn_ba_.size() +
                                  gdn_out_.size() + gdn_kv_mem_.size() + gdn_delta_.size()) * sizeof(float);
        return true;
    }

    void reset_kv_cache() override {
        full_kv_.reset();
        swa_kv_.reset();
        std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
        std::fill(gdn_conv_state_.begin(), gdn_conv_state_.end(), 0.0f);
        std::fill(gdn_ssm_state_.begin(), gdn_ssm_state_.end(), 0.0f);
        std::fill(history_.begin(), history_.end(), kInvalidToken);
        history_len_ = 0;
        sample_counter_ = 0;
        last_seed_ = ~0ull;
        snapshot_valid_ = false;
        snapshot_history_len_ = 0;
        snapshot_sample_counter_ = 0;
        snapshot_last_seed_ = ~0ull;
    }

    bool save_state_snapshot() override {
        if (!conv_state_.empty()) {
            std::memcpy(conv_state_snap_.data(), conv_state_.data(), conv_state_.size() * sizeof(float));
        }
        if (!gdn_conv_state_.empty()) {
            std::memcpy(gdn_conv_state_snap_.data(), gdn_conv_state_.data(), gdn_conv_state_.size() * sizeof(float));
        }
        if (!gdn_ssm_state_.empty()) {
            std::memcpy(gdn_ssm_state_snap_.data(), gdn_ssm_state_.data(), gdn_ssm_state_.size() * sizeof(float));
        }
        if (num_swa_attn_ > 0) {
            swa_kv_snap_.copy_from(swa_kv_);
        }
        snapshot_history_len_ = history_len_;
        snapshot_sample_counter_ = sample_counter_;
        snapshot_last_seed_ = last_seed_;
        snapshot_valid_ = true;
        return true;
    }

    bool restore_state_snapshot() override {
        if (!snapshot_valid_) return (num_conv_ == 0 && num_swa_attn_ == 0 && num_gdn_ == 0);
        if (!conv_state_.empty()) {
            std::memcpy(conv_state_.data(), conv_state_snap_.data(), conv_state_.size() * sizeof(float));
        }
        if (!gdn_conv_state_.empty()) {
            std::memcpy(gdn_conv_state_.data(), gdn_conv_state_snap_.data(), gdn_conv_state_.size() * sizeof(float));
        }
        if (!gdn_ssm_state_.empty()) {
            std::memcpy(gdn_ssm_state_.data(), gdn_ssm_state_snap_.data(), gdn_ssm_state_.size() * sizeof(float));
        }
        if (num_swa_attn_ > 0) {
            swa_kv_.copy_from(swa_kv_snap_);
        }
        history_len_ = snapshot_history_len_;
        sample_counter_ = snapshot_sample_counter_;
        last_seed_ = snapshot_last_seed_;
        return true;
    }

    const MxwHeader& model_config() const override { return file_.header(); }
    EngineMemoryUsage memory_usage() const override { return mem_; }
    BackendKind backend_kind() const override { return BackendKind::CPU; }

    bool forward_token(uint32_t token_id,
                       uint32_t pos,
                       bool compute_logits = true,
                       std::string* err = nullptr) override {
        const MxwHeader& h = file_.header();
        if (token_id >= h.vocab_size) {
            if (err) *err = "token_id out of range";
            return false;
        }
        if (pos >= cfg_.max_seq_len) {
            if (err) *err = "pos >= max_seq_len";
            return false;
        }

        const uint32_t H = h.hidden_size;
        const uint32_t I = h.intermediate_size;
        const uint32_t nH = h.num_attention_heads;
        const uint32_t nKV = h.num_key_value_heads;
        const uint32_t D = h.head_dim;
        const uint32_t D2 = D / 2;
        const uint32_t kv_rep = nH / nKV;
        const float eps = h.rms_norm_eps;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

        // 1. Embedding lookup
        dequant_row(x_.data(), file_, *embed_, token_id);

        // Pre-compute cos/sin for current pos
        const double pd = static_cast<double>(pos);
        for (uint32_t j = 0; j < rope_angles_global_; ++j) {
            const double ang = pd * inv_freq_global_[j];
            cos_global_[j] = static_cast<float>(std::cos(ang));
            sin_global_[j] = static_cast<float>(std::sin(ang));
        }
        if (num_swa_attn_ > 0) {
            for (uint32_t j = 0; j < rope_angles_local_; ++j) {
                const double ang = pd * inv_freq_local_[j];
                cos_local_[j] = static_cast<float>(std::cos(ang));
                sin_local_[j] = static_cast<float>(std::sin(ang));
            }
        }

        // 2. Transformer / Hybrid layers
        for (uint32_t l = 0; l < h.num_hidden_layers; ++l) {
            const auto& lp = layers_[l];
            const float* in_norm_w = static_cast<const float*>(file_.tensor_data(*lp.input_norm));
            const float* ffn_norm_w = static_cast<const float*>(file_.tensor_data(*lp.post_attn_norm));

            // Pre-operator RMSNorm
            rms_norm(xb_.data(), x_.data(), in_norm_w, H, eps, zero_centered_rmsnorm_);

            if (lp.layer_type == MXW_LAYER_CONV) {
                // Lfm3ShortConv
                matvec(pool_, bcx_.data(), file_, *lp.conv_in_proj, xb_.data());
                const float* B_ptr = bcx_.data();
                const float* C_ptr = bcx_.data() + H;
                const float* X_ptr = bcx_.data() + 2u * H;
                const float* conv_w = static_cast<const float*>(file_.tensor_data(*lp.conv_weight));
                const float* conv_b = lp.conv_bias
                                          ? static_cast<const float*>(file_.tensor_data(*lp.conv_bias))
                                          : nullptr;
                float* layer_state = conv_state_.data() +
                                     static_cast<size_t>(lp.conv_idx) * H * conv_hist_;

                for (uint32_t d = 0; d < H; ++d) {
                    const float u = B_ptr[d] * X_ptr[d];
                    float* st = layer_state + static_cast<size_t>(d) * conv_hist_;
                    const float* cw = conv_w + static_cast<size_t>(d) * conv_k_;
                    float h_val = conv_b ? conv_b[d] : 0.0f;
                    for (uint32_t k = 0; k < conv_hist_; ++k) h_val += cw[k] * st[k];
                    h_val += cw[conv_hist_] * u;
                    for (uint32_t k = 0; k + 1u < conv_hist_; ++k) st[k] = st[k + 1u];
                    if (conv_hist_ > 0) st[conv_hist_ - 1u] = u;
                    xb2_[d] = C_ptr[d] * h_val;
                }
                matvec(pool_, xb_.data(), file_, *lp.conv_out_proj, xb2_.data());
            } else if (lp.layer_type == MXW_LAYER_GATED_DELTANET) {
                // Qwen3_5GatedDeltaNet
                matvec(pool_, gdn_qkv_.data(), file_, *lp.ssm_in_qkv, xb_.data());
                matvec(pool_, gdn_z_.data(), file_, *lp.ssm_in_z, xb_.data());
                matvec(pool_, gdn_ba_.data(), file_, *lp.ssm_in_ba, xb_.data());

                const float* conv_w = static_cast<const float*>(file_.tensor_data(*lp.ssm_conv1d));
                const float* conv_b = lp.ssm_conv_bias
                                          ? static_cast<const float*>(file_.tensor_data(*lp.ssm_conv_bias))
                                          : nullptr;
                float* cstate = gdn_conv_state_.data() +
                                static_cast<size_t>(lp.conv_idx) * lin_conv_dim_ * lin_hist_;

                // Causal depthwise conv1d (k=4) + SiLU
                for (uint32_t c = 0; c < lin_conv_dim_; ++c) {
                    const float u = gdn_qkv_[c];
                    float* st = cstate + static_cast<size_t>(c) * lin_hist_;
                    const float* cw = conv_w + static_cast<size_t>(c) * lin_k_;
                    float acc = conv_b ? conv_b[c] : 0.0f;
                    for (uint32_t k = 0; k < lin_hist_; ++k) acc += cw[k] * st[k];
                    acc += cw[lin_hist_] * u;
                    for (uint32_t k = 0; k + 1u < lin_hist_; ++k) st[k] = st[k + 1u];
                    if (lin_hist_ > 0) st[lin_hist_ - 1u] = u;
                    gdn_qkv_[c] = acc / (1.0f + std::exp(-acc));
                }

                float* q_base = gdn_qkv_.data();
                float* k_base = gdn_qkv_.data() + lin_key_dim_;
                const float* v_base = gdn_qkv_.data() + 2u * lin_key_dim_;

                const float q_scale = 1.0f / std::sqrt(static_cast<float>(lin_dk_));
                for (uint32_t hk = 0; hk < lin_nk_; ++hk) {
                    l2_norm_inplace(q_base + static_cast<size_t>(hk) * lin_dk_, lin_dk_, 1e-6f, q_scale);
                    l2_norm_inplace(k_base + static_cast<size_t>(hk) * lin_dk_, lin_dk_, 1e-6f, 1.0f);
                }

                const float* b_ptr = gdn_ba_.data();
                const float* a_ptr = gdn_ba_.data() + lin_nv_;
                const float* a_log = static_cast<const float*>(file_.tensor_data(*lp.ssm_a_log));
                const float* dt_bias = static_cast<const float*>(file_.tensor_data(*lp.ssm_dt_bias));
                const float* norm_w = static_cast<const float*>(file_.tensor_data(*lp.ssm_norm));
                const uint32_t gdn_rep = lin_nv_ / lin_nk_;

                float* layer_ssm = gdn_ssm_state_.data() +
                                   static_cast<size_t>(lp.conv_idx) * lin_nv_ * lin_dk_ * lin_dv_;

                for (uint32_t hv = 0; hv < lin_nv_; ++hv) {
                    const uint32_t hk = hv / gdn_rep;
                    const float* qh = q_base + static_cast<size_t>(hk) * lin_dk_;
                    const float* kh = k_base + static_cast<size_t>(hk) * lin_dk_;
                    const float* vh = v_base + static_cast<size_t>(hv) * lin_dv_;
                    const float* zh = gdn_z_.data() + static_cast<size_t>(hv) * lin_dv_;
                    float* oh = gdn_out_.data() + static_cast<size_t>(hv) * lin_dv_;
                    float* S = layer_ssm + static_cast<size_t>(hv) * lin_dk_ * lin_dv_;

                    const float beta = 1.0f / (1.0f + std::exp(-b_ptr[hv]));
                    const float u = a_ptr[hv] + dt_bias[hv];
                    const float sp = (u > 20.0f) ? u : std::log1p(std::exp(u));
                    const float neg_exp_a = -std::exp(a_log[hv]);
                    const float g = (sp == 0.0f) ? 0.0f : (neg_exp_a * sp);
                    const float decay = std::exp(g);

                    // Pass 1: decay S and compute kv_mem[dv] = sum_dk (S[dk, dv] * decay) * kh[dk]
                    std::fill(gdn_kv_mem_.begin(), gdn_kv_mem_.end(), 0.0f);
                    for (uint32_t dk = 0; dk < lin_dk_; ++dk) {
                        float* S_row = S + static_cast<size_t>(dk) * lin_dv_;
                        const float kd = kh[dk];
                        for (uint32_t dv = 0; dv < lin_dv_; ++dv) {
                            const float sv = S_row[dv] * decay;
                            S_row[dv] = sv;
                            gdn_kv_mem_[dv] += sv * kd;
                        }
                    }

                    for (uint32_t dv = 0; dv < lin_dv_; ++dv) {
                        gdn_delta_[dv] = (vh[dv] - gdn_kv_mem_[dv]) * beta;
                    }

                    // Pass 2: S[dk, dv] += kh[dk] * delta[dv] and oh[dv] = sum_dk S[dk, dv] * qh[dk]
                    std::fill(oh, oh + lin_dv_, 0.0f);
                    for (uint32_t dk = 0; dk < lin_dk_; ++dk) {
                        float* S_row = S + static_cast<size_t>(dk) * lin_dv_;
                        const float kd = kh[dk];
                        const float qd = qh[dk];
                        for (uint32_t dv = 0; dv < lin_dv_; ++dv) {
                            const float sv = S_row[dv] + kd * gdn_delta_[dv];
                            S_row[dv] = sv;
                            oh[dv] += sv * qd;
                        }
                    }

                    // Per-head Qwen3_5RMSNormGated (NO +1.0)
                    const float* nw_h = (lp.ssm_norm->cols == lin_nv_ * lin_dv_)
                                            ? (norm_w + static_cast<size_t>(hv) * lin_dv_)
                                            : norm_w;
                    rms_norm_gated(oh, oh, zh, nw_h, lin_dv_, eps);
                }

                matvec(pool_, xb_.data(), file_, *lp.ssm_out_proj, gdn_out_.data());
            } else {
                // Full or Sliding-Window Attention
                const bool is_swa = (lp.layer_type == MXW_LAYER_SLIDING_ATTENTION);
                const float* cos_p = is_swa ? cos_local_.data() : cos_global_.data();
                const float* sin_p = is_swa ? sin_local_.data() : sin_global_.data();
                const uint32_t rope_ang = is_swa ? rope_angles_local_ : rope_angles_global_;
                const uint32_t pair_stride = split_half_partial_rope_ ? rope_ang : D2;

                matvec(pool_, q_.data(), file_, *lp.q_proj, xb_.data());
                matvec(pool_, k_.data(), file_, *lp.k_proj, xb_.data());
                matvec(pool_, v_.data(), file_, *lp.v_proj, xb_.data());

                const float* q_norm_w = lp.q_norm ? static_cast<const float*>(file_.tensor_data(*lp.q_norm)) : nullptr;
                const float* k_norm_w = lp.k_norm ? static_cast<const float*>(file_.tensor_data(*lp.k_norm)) : nullptr;

                // Per-head QK-Norm + Partial RoPE
                for (uint32_t hd = 0; hd < nH; ++hd) {
                    float* qh = q_.data() + static_cast<size_t>(hd) * D;
                    if (q_norm_w) rms_norm(qh, qh, q_norm_w, D, eps, zero_centered_rmsnorm_);
                    for (uint32_t j = 0; j < rope_ang; ++j) {
                        const float x0 = qh[j];
                        const float x1 = qh[j + pair_stride];
                        const float c = cos_p[j];
                        const float s = sin_p[j];
                        qh[j]               = x0 * c - x1 * s;
                        qh[j + pair_stride] = x1 * c + x0 * s;
                    }
                }
                for (uint32_t kvd = 0; kvd < nKV; ++kvd) {
                    float* kh = k_.data() + static_cast<size_t>(kvd) * D;
                    if (k_norm_w) rms_norm(kh, kh, k_norm_w, D, eps, zero_centered_rmsnorm_);
                    for (uint32_t j = 0; j < rope_ang; ++j) {
                        const float x0 = kh[j];
                        const float x1 = kh[j + pair_stride];
                        const float c = cos_p[j];
                        const float s = sin_p[j];
                        kh[j]               = x0 * c - x1 * s;
                        kh[j + pair_stride] = x1 * c + x0 * s;
                    }
                }

                // Store KV into Full or SWA pool
                KvPool& pool = is_swa ? swa_kv_ : full_kv_;
                const uint32_t write_slot = is_swa ? (pos % pool.cap) : pos;
                pool.store(lp.kv_idx, write_slot, k_.data(), v_.data());

                const uint32_t t_start = (is_swa && pos >= swa_window_)
                                             ? (pos - swa_window_ + 1u)
                                             : 0u;
                const uint32_t t_len = pos - t_start + 1u;

                // GQA causal attention
                for (uint32_t hd = 0; hd < nH; ++hd) {
                    const uint32_t kvd = hd / kv_rep;
                    const float* qh = q_.data() + static_cast<size_t>(hd) * D;
                    float max_score = -std::numeric_limits<float>::infinity();
                    for (uint32_t idx = 0; idx < t_len; ++idx) {
                        const uint32_t t = t_start + idx;
                        const uint32_t slot = is_swa ? (t % pool.cap) : t;
                        const float sc = pool.dot_k(lp.kv_idx, slot, kvd, qh) * attn_scale;
                        att_scores_[idx] = sc;
                        if (sc > max_score) max_score = sc;
                    }

                    float sum_exp = 0.0f;
                    for (uint32_t idx = 0; idx < t_len; ++idx) {
                        const float e = std::exp(att_scores_[idx] - max_score);
                        att_scores_[idx] = e;
                        sum_exp += e;
                    }
                    const float inv_sum = 1.0f / sum_exp;
                    for (uint32_t idx = 0; idx < t_len; ++idx) att_scores_[idx] *= inv_sum;

                    float* oh = attn_out_.data() + static_cast<size_t>(hd) * D;
                    std::fill(oh, oh + D, 0.0f);
                    for (uint32_t idx = 0; idx < t_len; ++idx) {
                        const uint32_t t = t_start + idx;
                        const uint32_t slot = is_swa ? (t % pool.cap) : t;
                        pool.accum_v(lp.kv_idx, slot, kvd, att_scores_[idx], oh);
                    }
                }

                // Sigmoid Attention Output Gate (elementwise for Qwen3.5, per-head for LFM3)
                if (lp.attn_gate_proj) {
                    matvec(pool_, attn_gate_.data(), file_, *lp.attn_gate_proj, xb_.data());
                    if (has_elemwise_attn_gate_) {
                        const uint32_t q_dim = nH * D;
                        for (uint32_t i = 0; i < q_dim; ++i) {
                            attn_out_[i] *= 1.0f / (1.0f + std::exp(-attn_gate_[i]));
                        }
                    } else {
                        for (uint32_t hd = 0; hd < nH; ++hd) {
                            const float g = 1.0f / (1.0f + std::exp(-attn_gate_[hd]));
                            float* oh = attn_out_.data() + static_cast<size_t>(hd) * D;
                            for (uint32_t d = 0; d < D; ++d) oh[d] *= g;
                        }
                    }
                }

                // O projection -> xb_
                matvec(pool_, xb_.data(), file_, *lp.o_proj, attn_out_.data());
            }

            // Post-operator Sandwich Norm (if enabled) + residual
            if (lp.post_operator_norm) {
                const float* post_op_w = static_cast<const float*>(file_.tensor_data(*lp.post_operator_norm));
                rms_norm(xb2_.data(), xb_.data(), post_op_w, H, eps, zero_centered_rmsnorm_);
                for (uint32_t i = 0; i < H; ++i) x_[i] += xb2_[i];
            } else {
                for (uint32_t i = 0; i < H; ++i) x_[i] += xb_[i];
            }

            // MLP (SwiGLU) + Post-FFN Sandwich Norm (if enabled) + residual
            rms_norm(xb_.data(), x_.data(), ffn_norm_w, H, eps, zero_centered_rmsnorm_);
            matvec(pool_, hb_.data(), file_, *lp.gate_proj, xb_.data());
            matvec(pool_, hb2_.data(), file_, *lp.up_proj, xb_.data());
            for (uint32_t i = 0; i < I; ++i) {
                const float g = hb_[i];
                const float silu_v = g / (1.0f + std::exp(-g));
                hb_[i] = silu_v * hb2_[i];
            }
            if (lp.down_proj_hi) {
                matvec(pool_, xb2_.data(), file_, *lp.down_proj_hi, hb_.data());
                matvec(pool_, xb_.data(), file_, *lp.down_proj, hb_.data() + lp.down_proj_hi->cols);
                for (uint32_t i = 0; i < H; ++i) xb2_[i] += xb_[i];
            } else {
                matvec(pool_, xb2_.data(), file_, *lp.down_proj, hb_.data());
            }
            if (lp.post_ffn_norm) {
                const float* post_ffn_w = static_cast<const float*>(file_.tensor_data(*lp.post_ffn_norm));
                rms_norm(xb_.data(), xb2_.data(), post_ffn_w, H, eps, zero_centered_rmsnorm_);
                for (uint32_t i = 0; i < H; ++i) x_[i] += xb_[i];
            } else {
                for (uint32_t i = 0; i < H; ++i) x_[i] += xb2_[i];
            }

            if (tap_cb_) {
                tap_cb_(static_cast<int32_t>(l), pos, x_.data(), H, tap_user_data_);
            }
        }

        if (compute_logits || tap_cb_) {
            const float* fn_w = static_cast<const float*>(file_.tensor_data(*final_norm_));
            rms_norm(xb_.data(), x_.data(), fn_w, H, eps, zero_centered_rmsnorm_);
            if (tap_cb_) {
                tap_cb_(-1, pos, xb_.data(), H, tap_user_data_);
            }
            if (compute_logits) {
                matvec(pool_, logits_.data(), file_, *lm_head_, xb_.data());
                for (uint32_t i = valid_vocab_; i < h.vocab_size; ++i) {
                    logits_[i] = -std::numeric_limits<float>::infinity();
                }
            }
        }

        if (pos > history_len_) {
            std::fill(history_.begin() + history_len_, history_.begin() + pos, kInvalidToken);
        }
        history_[pos] = token_id;
        history_len_ = pos + 1;

        return true;
    }

    uint32_t sample_next_token(const SamplingParams& params) override {
        const size_t V = logits_.size();
        if (V == 0) return kInvalidToken;
        if (!std::isfinite(params.temperature) || params.temperature < 0.0f ||
            !std::isfinite(params.top_p) || params.top_p < 0.0f || params.top_p > 1.0f ||
            !(params.repetition_penalty > 0.0f) ||
            !std::isfinite(params.repetition_penalty) ||
            !std::isfinite(params.presence_penalty)) {
            return kInvalidToken;
        }

        if ((params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f) && history_len_ > 0) {
            if (++seen_epoch_ == 0) {
                std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0u);
                seen_epoch_ = 1;
            }
            for (size_t i = 0; i < history_len_; ++i) {
                const uint32_t tok = history_[i];
                if (tok < V && seen_stamp_[tok] != seen_epoch_) {
                    seen_stamp_[tok] = seen_epoch_;
                    float l = logits_[tok];
                    if (params.repetition_penalty != 1.0f) {
                        l = (l > 0.0f) ? (l / params.repetition_penalty) : (l * params.repetition_penalty);
                    }
                    if (params.presence_penalty != 0.0f) {
                        l -= params.presence_penalty;
                    }
                    logits_[tok] = l;
                }
            }
        }

        if (params.temperature <= 0.0f || params.top_k == 1) {
            uint32_t best = 0;
            float best_val = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < V; ++i) {
                const float v = logits_[i];
                if (std::isfinite(v) && v > best_val) {
                    best_val = v;
                    best = static_cast<uint32_t>(i);
                }
            }
            return best;
        }

        if (params.seed != last_seed_) {
            last_seed_ = params.seed;
            sample_counter_ = 0;
        }
        const uint64_t counter = sample_counter_++;

        sample_cands_.clear();
        for (size_t i = 0; i < V; ++i) {
            const float v = logits_[i];
            if (std::isfinite(v)) sample_cands_.push_back(SampleCand{v, static_cast<uint32_t>(i)});
        }
        if (sample_cands_.empty()) return 0u;

        const auto better = [](const SampleCand& a, const SampleCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
        };

        const size_t n_finite = sample_cands_.size();
        size_t k_eff = n_finite;
        bool sorted = false;
        if (params.top_k > 0 && static_cast<size_t>(params.top_k) < n_finite) {
            k_eff = static_cast<size_t>(params.top_k);
            std::partial_sort(sample_cands_.begin(), sample_cands_.begin() + static_cast<std::ptrdiff_t>(k_eff), sample_cands_.end(), better);
            sample_cands_.resize(k_eff);
            sorted = true;
        } else if (params.top_p < 1.0f) {
            std::sort(sample_cands_.begin(), sample_cands_.end(), better);
            sorted = true;
        }

        if (params.top_p <= 0.0f || k_eff == 1) {
            if (!sorted) {
                auto it = std::min_element(sample_cands_.begin(), sample_cands_.end(), better);
                return it->idx;
            }
            return sample_cands_[0].idx;
        }

        float max_l = sample_cands_[0].val;
        if (!sorted) {
            for (size_t i = 1; i < k_eff; ++i) {
                if (sample_cands_[i].val > max_l) max_l = sample_cands_[i].val;
            }
        }

        const double inv_t = 1.0 / static_cast<double>(params.temperature);
        sample_cdf_.resize(k_eff);
        double acc = 0.0;
        for (size_t i = 0; i < k_eff; ++i) {
            acc += std::exp(static_cast<double>(sample_cands_[i].val - max_l) * inv_t);
            sample_cdf_[i] = acc;
        }

        size_t m = k_eff;
        if (params.top_p < 1.0f && acc > 0.0) {
            const double target = static_cast<double>(params.top_p) * acc;
            size_t l = 0, r = k_eff - 1;
            while (l < r) {
                const size_t mid = (l + r) >> 1;
                if (sample_cdf_[mid] >= target) r = mid;
                else l = mid + 1;
            }
            m = l + 1;
        }

        const double u01 = static_cast<double>(splitmix64_cpu(params.seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) *
                           (1.0 / 16777216.0);
        const double u = u01 * sample_cdf_[m - 1];
        size_t l = 0, r = m - 1;
        while (l < r) {
            const size_t mid = (l + r) >> 1;
            if (sample_cdf_[mid] > u) r = mid;
            else l = mid + 1;
        }
        return sample_cands_[l].idx;
    }

    bool copy_logits(float* out_logits, size_t vocab_size) const override {
        if (!out_logits || vocab_size != logits_.size()) return false;
        std::memcpy(out_logits, logits_.data(), vocab_size * sizeof(float));
        return true;
    }

private:
    MxwFile file_;
    EngineConfig cfg_;
    EngineMemoryUsage mem_;
    CpuThreadPool pool_;

    bool use_sandwich_ = false;
    bool has_attn_gate_ = false;
    bool has_elemwise_attn_gate_ = false;
    bool has_qk_norm_ = false;
    bool has_conv_bias_ = false;
    bool zero_centered_rmsnorm_ = false;
    bool split_half_partial_rope_ = false;

    uint32_t conv_k_ = 0;
    uint32_t conv_hist_ = 0;
    uint32_t swa_window_ = 0;
    uint32_t num_full_attn_ = 0;
    uint32_t num_swa_attn_ = 0;
    uint32_t num_conv_ = 0;
    uint32_t num_gdn_ = 0;
    uint32_t rope_angles_global_ = 0;
    uint32_t rope_angles_local_ = 0;

    uint32_t lin_nk_ = 0;
    uint32_t lin_nv_ = 0;
    uint32_t lin_dk_ = 0;
    uint32_t lin_dv_ = 0;
    uint32_t lin_k_ = 0;
    uint32_t lin_hist_ = 0;
    uint32_t lin_key_dim_ = 0;
    uint32_t lin_val_dim_ = 0;
    uint32_t lin_conv_dim_ = 0;

    const MxwTensorDesc* embed_ = nullptr;
    const MxwTensorDesc* final_norm_ = nullptr;
    const MxwTensorDesc* lm_head_ = nullptr;
    std::vector<LayerPtrs> layers_;

    std::vector<double> inv_freq_global_;
    std::vector<double> inv_freq_local_;
    std::vector<float> cos_global_, sin_global_;
    std::vector<float> cos_local_, sin_local_;

    std::vector<float> x_, xb_, xb2_, q_, k_, v_, attn_out_, attn_gate_, att_scores_, bcx_, hb_, hb2_, logits_;
    std::vector<float> gdn_qkv_, gdn_z_, gdn_ba_, gdn_out_, gdn_kv_mem_, gdn_delta_;

    KvPool full_kv_;
    KvPool swa_kv_;
    KvPool swa_kv_snap_;
    std::vector<float> conv_state_;
    std::vector<float> conv_state_snap_;
    std::vector<float> gdn_conv_state_;
    std::vector<float> gdn_conv_state_snap_;
    std::vector<float> gdn_ssm_state_;
    std::vector<float> gdn_ssm_state_snap_;

    bool snapshot_valid_ = false;
    size_t snapshot_history_len_ = 0;
    uint64_t sample_counter_ = 0;
    uint64_t last_seed_ = ~0ull;
    uint64_t snapshot_sample_counter_ = 0;
    uint64_t snapshot_last_seed_ = ~0ull;

    std::vector<uint32_t> history_;
    std::vector<uint32_t> seen_stamp_;
    size_t history_len_ = 0;
    uint32_t seen_epoch_ = 0;
    uint32_t valid_vocab_ = 0;

    struct SampleCand {
        float val;
        uint32_t idx;
    };
    std::vector<SampleCand> sample_cands_;
    std::vector<double> sample_cdf_;

    CpuTapCallback tap_cb_ = nullptr;
    void* tap_user_data_ = nullptr;
};

} /* namespace */

std::unique_ptr<InferenceEngine> create_cpu_engine() {
    return std::make_unique<CpuEngine>();
}

void cpu_engine_set_tap_callback(InferenceEngine* eng,
                                 void (*cb)(int32_t layer_idx,
                                            uint32_t pos,
                                            const float* hidden,
                                            uint32_t hidden_size,
                                            void* user_data),
                                 void* user_data) {
    if (auto* cpu = dynamic_cast<CpuEngine*>(eng)) {
        cpu->set_tap_callback(cb, user_data);
    }
}

} /* namespace mxw */
