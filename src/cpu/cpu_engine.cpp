#include "engine.h"
#include "mxw_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace mxw {

namespace {

inline uint64_t splitmix64_cpu(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline float rms_norm_scale(const float* x, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    return static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
}

inline void rms_norm(float* out, const float* x, const float* w, uint32_t n, float eps) {
    const float inv = rms_norm_scale(x, n, eps);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

inline float read_scale_cpu(const float* scales, uint32_t b) {
    return scales[b];
}
inline float read_scale_cpu(const uint16_t* scales, uint32_t b) {
    return mxw_fp16_to_fp32(scales[b]);
}

template <typename ScaleT>
inline float dot_q4s_row(const uint32_t* qs,
                         const ScaleT* scales,
                         const float* x,
                         uint32_t cols) {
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
inline float dot_q8s_row(const int8_t* qs,
                         const ScaleT* scales,
                         const float* x,
                         uint32_t cols) {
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

inline float dot_q8sp_f16_row(const uint32_t* hi_qs,
                              const uint32_t* lo_qs,
                              const uint16_t* scales,
                              const float* x,
                              uint32_t cols) {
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

inline void matvec(float* out,
                   const MxwFile& file,
                   const MxwTensorDesc& w,
                   const float* x) {
    const uint32_t rows = w.rows;
    const uint32_t cols = w.cols;

    if (w.dtype == MXW_DTYPE_FP32) {
        const float* wf = static_cast<const float*>(file.tensor_data(w));
        for (uint32_t r = 0; r < rows; ++r) {
            const float* wr = wf + static_cast<size_t>(r) * cols;
            double sum = 0.0;
            for (uint32_t c = 0; c < cols; ++c) {
                sum += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
            }
            out[r] = static_cast<float>(sum);
        }
    } else if (w.dtype == MXW_DTYPE_Q4_S) {
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const float* scales = file.tensor_scales(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = 0; r < rows; ++r) {
            out[r] = dot_q4s_row(
                qs + static_cast<size_t>(r) * nb_row * MXW_Q4_WORDS_PER_BLOCK,
                scales + static_cast<size_t>(r) * nb_row,
                x,
                cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q4_S_F16) {
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w));
        const uint16_t* scales = file.tensor_scales_f16(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = 0; r < rows; ++r) {
            out[r] = dot_q4s_row(
                qs + static_cast<size_t>(r) * nb_row * MXW_Q4_WORDS_PER_BLOCK,
                scales + static_cast<size_t>(r) * nb_row,
                x,
                cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q8_S) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(file.tensor_qs(w));
        const float* scales = file.tensor_scales(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = 0; r < rows; ++r) {
            out[r] = dot_q8s_row(
                qs + static_cast<size_t>(r) * nb_row * MXW_Q4_BLOCK_SIZE,
                scales + static_cast<size_t>(r) * nb_row,
                x,
                cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q8_S_F16) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(file.tensor_qs(w));
        const uint16_t* scales = file.tensor_scales_f16(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = 0; r < rows; ++r) {
            out[r] = dot_q8s_row(
                qs + static_cast<size_t>(r) * nb_row * MXW_Q4_BLOCK_SIZE,
                scales + static_cast<size_t>(r) * nb_row,
                x,
                cols);
        }
    } else if (w.dtype == MXW_DTYPE_Q8_SP_F16) {
        const uint32_t* hi_qs = file.tensor_qs_hi(w);
        const uint32_t* lo_qs = file.tensor_qs_lo(w);
        const uint16_t* scales = file.tensor_scales_f16(w);
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        for (uint32_t r = 0; r < rows; ++r) {
            const size_t w_off = static_cast<size_t>(r) * nb_row * MXW_Q4_WORDS_PER_BLOCK;
            out[r] = dot_q8sp_f16_row(
                hi_qs + w_off,
                lo_qs + w_off,
                scales + static_cast<size_t>(r) * nb_row,
                x,
                cols);
        }
    }
}

inline void dequant_row(float* out,
                        const MxwFile& file,
                        const MxwTensorDesc& w,
                        uint32_t row) {
    const uint32_t cols = w.cols;
    if (w.dtype == MXW_DTYPE_FP32) {
        const float* wf = static_cast<const float*>(file.tensor_data(w));
        std::memcpy(out, wf + static_cast<size_t>(row) * cols, cols * sizeof(float));
    } else if (w.dtype == MXW_DTYPE_Q4_S || w.dtype == MXW_DTYPE_Q4_S_F16) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) +
                             static_cast<size_t>(row) * nb_row * MXW_Q4_WORDS_PER_BLOCK;
        const bool is_f16 = (w.dtype == MXW_DTYPE_Q4_S_F16);
        const float* scales_f32 = is_f16 ? nullptr : (file.tensor_scales(w) + static_cast<size_t>(row) * nb_row);
        const uint16_t* scales_f16 = is_f16 ? (file.tensor_scales_f16(w) + static_cast<size_t>(row) * nb_row) : nullptr;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const uint32_t* qb = qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
            const float sc = is_f16 ? mxw_fp16_to_fp32(scales_f16[b]) : scales_f32[b];
            for (uint32_t i = 0; i < MXW_Q4_BLOCK_SIZE; ++i) {
                out[static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE + i] =
                    mxw_q4s_dequant_elem(qb, sc, i);
            }
        }
    } else if (w.dtype == MXW_DTYPE_Q8_S || w.dtype == MXW_DTYPE_Q8_S_F16) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const int8_t* qs = reinterpret_cast<const int8_t*>(file.tensor_qs(w)) +
                           static_cast<size_t>(row) * nb_row * MXW_Q4_BLOCK_SIZE;
        const bool is_f16 = (w.dtype == MXW_DTYPE_Q8_S_F16);
        const float* scales_f32 = is_f16 ? nullptr : (file.tensor_scales(w) + static_cast<size_t>(row) * nb_row);
        const uint16_t* scales_f16 = is_f16 ? (file.tensor_scales_f16(w) + static_cast<size_t>(row) * nb_row) : nullptr;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const float sc = is_f16 ? mxw_fp16_to_fp32(scales_f16[b]) : scales_f32[b];
            for (uint32_t i = 0; i < MXW_Q4_BLOCK_SIZE; ++i) {
                out[static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE + i] =
                    static_cast<float>(qs[static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE + i]) * sc;
            }
        }
    } else if (w.dtype == MXW_DTYPE_Q8_SP_F16) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const size_t w_off = static_cast<size_t>(row) * nb_row * MXW_Q4_WORDS_PER_BLOCK;
        const uint32_t* hi_qs = file.tensor_qs_hi(w) + w_off;
        const uint32_t* lo_qs = file.tensor_qs_lo(w) + w_off;
        const uint16_t* scales_f16 = file.tensor_scales_f16(w) + static_cast<size_t>(row) * nb_row;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const uint32_t* hb = hi_qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
            const uint32_t* lb = lo_qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
            const float sc = mxw_fp16_to_fp32(scales_f16[b]);
            for (uint32_t i = 0; i < MXW_Q4_BLOCK_SIZE; ++i) {
                const int32_t q = mxw_q8sp_reconstruct_q(hb, lb, i);
                out[static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE + i] = static_cast<float>(q) * sc;
            }
        }
    }
}

struct LayerPtrs {
    uint8_t layer_type = MXW_LAYER_FULL_ATTENTION;
    uint32_t kv_idx = 0;   /* Index into full-attn KV or SWA KV pool */
    uint32_t conv_idx = 0; /* Index into conv_state_ pool */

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

    /* FFN tensors */
    const MxwTensorDesc* gate_proj = nullptr;
    const MxwTensorDesc* up_proj = nullptr;
    const MxwTensorDesc* down_proj = nullptr;
};

using CpuTapCallback = void (*)(int32_t layer_idx,
                                uint32_t pos,
                                const float* hidden,
                                uint32_t hidden_size,
                                void* user_data);

struct KvPool {
    uint32_t num_layers = 0;
    uint32_t cap = 0; /* max_seq_len for full_attention, min(max_seq_len, sliding_window) for SWA */
    uint32_t nKV = 0;
    uint32_t D = 0;
    uint32_t kv_dim = 0;
    KvCacheDtype dtype = KvCacheDtype::FP32;

    std::vector<float> k_f32, v_f32;
    std::vector<int8_t> k_i8, v_i8;
    std::vector<float> k_sc, v_sc;

    uint64_t allocate(uint32_t layers, uint32_t capacity, uint32_t n_kv, uint32_t head_dim, KvCacheDtype dt) {
        num_layers = layers;
        cap = capacity;
        nKV = n_kv;
        D = head_dim;
        kv_dim = n_kv * head_dim;
        dtype = dt;

        const size_t kv_slots = static_cast<size_t>(num_layers) * cap * kv_dim;
        const size_t sc_slots = static_cast<size_t>(num_layers) * cap * nKV;
        if (dtype == KvCacheDtype::FP32) {
            k_f32.assign(kv_slots, 0.0f);
            v_f32.assign(kv_slots, 0.0f);
            k_i8.clear();
            v_i8.clear();
            k_sc.clear();
            v_sc.clear();
            return 2ull * kv_slots * sizeof(float);
        } else {
            k_f32.clear();
            v_f32.clear();
            k_i8.assign(kv_slots, 0);
            v_i8.assign(kv_slots, 0);
            k_sc.assign(sc_slots, 0.0f);
            v_sc.assign(sc_slots, 0.0f);
            return 2ull * (kv_slots * sizeof(int8_t) + sc_slots * sizeof(float));
        }
    }

    void copy_from(const KvPool& src) {
        if (dtype == KvCacheDtype::FP32) {
            if (!k_f32.empty()) std::memcpy(k_f32.data(), src.k_f32.data(), k_f32.size() * sizeof(float));
            if (!v_f32.empty()) std::memcpy(v_f32.data(), src.v_f32.data(), v_f32.size() * sizeof(float));
        } else {
            if (!k_i8.empty()) std::memcpy(k_i8.data(), src.k_i8.data(), k_i8.size());
            if (!v_i8.empty()) std::memcpy(v_i8.data(), src.v_i8.data(), v_i8.size());
            if (!k_sc.empty()) std::memcpy(k_sc.data(), src.k_sc.data(), k_sc.size() * sizeof(float));
            if (!v_sc.empty()) std::memcpy(v_sc.data(), src.v_sc.data(), v_sc.size() * sizeof(float));
        }
    }

    void reset() {
        if (dtype == KvCacheDtype::FP32) {
            std::fill(k_f32.begin(), k_f32.end(), 0.0f);
            std::fill(v_f32.begin(), v_f32.end(), 0.0f);
        } else {
            std::fill(k_i8.begin(), k_i8.end(), static_cast<int8_t>(0));
            std::fill(v_i8.begin(), v_i8.end(), static_cast<int8_t>(0));
            std::fill(k_sc.begin(), k_sc.end(), 0.0f);
            std::fill(v_sc.begin(), v_sc.end(), 0.0f);
        }
    }

    void store(uint32_t layer_idx, uint32_t slot, const float* k, const float* v) {
        const size_t kv_base = (static_cast<size_t>(layer_idx) * cap + slot) * kv_dim;
        if (dtype == KvCacheDtype::FP32) {
            std::memcpy(k_f32.data() + kv_base, k, kv_dim * sizeof(float));
            std::memcpy(v_f32.data() + kv_base, v, kv_dim * sizeof(float));
        } else {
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
                    int32_t qk = static_cast<int32_t>(std::rint(kh[d] * iks));
                    int32_t qv = static_cast<int32_t>(std::rint(vh[d] * ivs));
                    kq[d] = static_cast<int8_t>(std::clamp(qk, -127, 127));
                    vq[d] = static_cast<int8_t>(std::clamp(qv, -127, 127));
                }
            }
        }
    }

    float dot_k(uint32_t layer_idx, uint32_t slot, uint32_t kvd, const float* qh) const {
        const size_t kv_off = (static_cast<size_t>(layer_idx) * cap + slot) * kv_dim +
                              static_cast<size_t>(kvd) * D;
        float dot = 0.0f;
        if (dtype == KvCacheDtype::FP32) {
            const float* kh = k_f32.data() + kv_off;
            for (uint32_t d = 0; d < D; ++d) dot += qh[d] * kh[d];
        } else {
            const int8_t* kq = k_i8.data() + kv_off;
            const float ks = k_sc[(static_cast<size_t>(layer_idx) * cap + slot) * nKV + kvd];
            for (uint32_t d = 0; d < D; ++d) dot += qh[d] * static_cast<float>(kq[d]);
            dot *= ks;
        }
        return dot;
    }

    void accum_v(uint32_t layer_idx, uint32_t slot, uint32_t kvd, float p, float* oh) const {
        const size_t kv_off = (static_cast<size_t>(layer_idx) * cap + slot) * kv_dim +
                              static_cast<size_t>(kvd) * D;
        if (dtype == KvCacheDtype::FP32) {
            const float* vh = v_f32.data() + kv_off;
            for (uint32_t d = 0; d < D; ++d) oh[d] += p * vh[d];
        } else {
            const int8_t* vq = v_i8.data() + kv_off;
            const float ps = p * v_sc[(static_cast<size_t>(layer_idx) * cap + slot) * nKV + kvd];
            for (uint32_t d = 0; d < D; ++d) oh[d] += ps * static_cast<float>(vq[d]);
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
        const bool is_qwen3 = (h.arch_id == MXW_ARCH_QWEN3 || h.arch_id == 0u);
        const bool is_lfm3  = (h.arch_id == MXW_ARCH_LFM3);
        if (!is_qwen3 && !is_lfm3) {
            if (err) *err = "Unsupported model arch_id";
            return false;
        }
        if (cfg_.max_seq_len == 0 || cfg_.max_seq_len > h.max_position_embeddings) {
            if (err) *err = "Invalid max_seq_len";
            return false;
        }

        use_sandwich_  = ((h.flags & MXW_FLAG_SANDWICH_NORM) != 0);
        has_attn_gate_ = ((h.flags & MXW_FLAG_ATTN_GATE) != 0);
        has_qk_norm_   = ((h.flags & MXW_FLAG_QK_NORM) != 0);
        has_conv_bias_ = ((h.flags & MXW_FLAG_CONV_BIAS) != 0);
        conv_k_        = h.conv_kernel;
        conv_hist_     = (conv_k_ > 0) ? (conv_k_ - 1u) : 0u;
        swa_window_    = h.sliding_window;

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

        num_full_attn_ = 0;
        num_swa_attn_  = 0;
        num_conv_      = 0;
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
                if (has_conv_bias_) {
                    lp.conv_bias = file_.find_tensor(MXW_TENSOR_CONV_BIAS, li);
                }
                if (!lp.conv_in_proj || !lp.conv_weight || !lp.conv_out_proj ||
                    (has_conv_bias_ && !lp.conv_bias)) {
                    if (err) *err = "Missing conv tensor(s) in layer " + std::to_string(l);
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
                if (has_attn_gate_) {
                    lp.attn_gate_proj = file_.find_tensor(MXW_TENSOR_ATTN_GATE_PROJ, li);
                }
                if (!lp.q_proj || !lp.k_proj || !lp.v_proj || !lp.o_proj ||
                    (has_qk_norm_ && (!lp.q_norm || !lp.k_norm)) ||
                    (has_attn_gate_ && !lp.attn_gate_proj)) {
                    if (err) *err = "Missing attention tensor(s) in layer " + std::to_string(l);
                    return false;
                }
            }
        }

        // Pre-compute RoPE inv_freq in double (supports Zero-Tail Partial RoPE)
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

        inv_freq_global_.assign(D2, 0.0);
        for (uint32_t j = 0; j < rope_angles_global_; ++j) {
            inv_freq_global_[j] = 1.0 / std::pow(theta_global, static_cast<double>(2u * j) / static_cast<double>(D));
        }
        inv_freq_local_.assign(D2, 0.0);
        for (uint32_t j = 0; j < rope_angles_local_; ++j) {
            inv_freq_local_[j] = 1.0 / std::pow(theta_local, static_cast<double>(2u * j) / static_cast<double>(D));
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
        attn_gate_.assign(has_attn_gate_ ? nH : 0u, 0.0f);
        att_scores_.assign(cfg_.max_seq_len, 0.0f);
        bcx_.assign((num_conv_ > 0) ? (3u * H) : 0u, 0.0f);
        hb_.assign(I, 0.0f);
        hb2_.assign(I, 0.0f);
        logits_.assign(V, 0.0f);
        history_.assign(cfg_.max_seq_len, kInvalidToken);
        seen_stamp_.assign(V, 0u);
        history_len_ = 0;
        seen_epoch_ = 0;

        // Allocate KV cache pools (Full + SWA ring buffer) and Conv rolling state
        uint64_t kv_bytes = 0;
        if (num_full_attn_ > 0) {
            kv_bytes += full_kv_.allocate(num_full_attn_, cfg_.max_seq_len, nKV, D, cfg_.kv_dtype);
        } else {
            full_kv_.allocate(0, 0, nKV, D, cfg_.kv_dtype);
        }
        if (num_swa_attn_ > 0) {
            const uint32_t swa_cap = std::min(cfg_.max_seq_len, swa_window_);
            kv_bytes += swa_kv_.allocate(num_swa_attn_, swa_cap, nKV, D, cfg_.kv_dtype);
            kv_bytes += swa_kv_snap_.allocate(num_swa_attn_, swa_cap, nKV, D, cfg_.kv_dtype);
        } else {
            swa_kv_.allocate(0, 0, nKV, D, cfg_.kv_dtype);
            swa_kv_snap_.allocate(0, 0, nKV, D, cfg_.kv_dtype);
        }
        const size_t conv_slots = static_cast<size_t>(num_conv_) * H * conv_hist_;
        conv_state_.assign(conv_slots, 0.0f);
        conv_state_snap_.assign(conv_slots, 0.0f);
        kv_bytes += 2ull * conv_slots * sizeof(float);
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
                                  hb_.size() + hb2_.size() + logits_.size()) * sizeof(float);
        return true;
    }

    void reset_kv_cache() override {
        full_kv_.reset();
        swa_kv_.reset();
        std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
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
        if (!snapshot_valid_) return (num_conv_ == 0 && num_swa_attn_ == 0);
        if (!conv_state_.empty()) {
            std::memcpy(conv_state_.data(), conv_state_snap_.data(), conv_state_.size() * sizeof(float));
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

        // Pre-compute cos/sin for current pos (Zero-Tail Partial RoPE leaves tail cos=1, sin=0)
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

        // 2. Hybrid / Transformer layers
        for (uint32_t l = 0; l < h.num_hidden_layers; ++l) {
            const auto& lp = layers_[l];
            const float* in_norm_w = static_cast<const float*>(file_.tensor_data(*lp.input_norm));
            const float* ffn_norm_w = static_cast<const float*>(file_.tensor_data(*lp.post_attn_norm));

            // Pre-operator RMSNorm (operator_norm / input_layernorm)
            rms_norm(xb_.data(), x_.data(), in_norm_w, H, eps);

            if (lp.layer_type == MXW_LAYER_CONV) {
                // Lfm3ShortConv: in_proj -> split (B, C, x) -> B*x -> causal depthwise conv1d -> C*h -> out_proj
                matvec(bcx_.data(), file_, *lp.conv_in_proj, xb_.data());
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
                    for (uint32_t k = 0; k < conv_hist_; ++k) {
                        h_val += cw[k] * st[k];
                    }
                    h_val += cw[conv_hist_] * u;
                    for (uint32_t k = 0; k + 1u < conv_hist_; ++k) {
                        st[k] = st[k + 1u];
                    }
                    if (conv_hist_ > 0) {
                        st[conv_hist_ - 1u] = u;
                    }
                    xb2_[d] = C_ptr[d] * h_val;
                }
                matvec(xb_.data(), file_, *lp.conv_out_proj, xb2_.data());
            } else {
                // Full or Sliding-Window Attention
                const bool is_swa = (lp.layer_type == MXW_LAYER_SLIDING_ATTENTION);
                const float* cos_p = is_swa ? cos_local_.data() : cos_global_.data();
                const float* sin_p = is_swa ? sin_local_.data() : sin_global_.data();
                const uint32_t rope_ang = is_swa ? rope_angles_local_ : rope_angles_global_;

                matvec(q_.data(), file_, *lp.q_proj, xb_.data());
                matvec(k_.data(), file_, *lp.k_proj, xb_.data());
                matvec(v_.data(), file_, *lp.v_proj, xb_.data());

                const float* q_norm_w = lp.q_norm ? static_cast<const float*>(file_.tensor_data(*lp.q_norm)) : nullptr;
                const float* k_norm_w = lp.k_norm ? static_cast<const float*>(file_.tensor_data(*lp.k_norm)) : nullptr;

                // Per-head QK-Norm + HF half-split (Zero-Tail Partial) RoPE
                for (uint32_t hd = 0; hd < nH; ++hd) {
                    float* qh = q_.data() + static_cast<size_t>(hd) * D;
                    if (q_norm_w) rms_norm(qh, qh, q_norm_w, D, eps);
                    for (uint32_t j = 0; j < rope_ang; ++j) {
                        const float x0 = qh[j];
                        const float x1 = qh[j + D2];
                        const float c = cos_p[j];
                        const float s = sin_p[j];
                        qh[j]      = x0 * c - x1 * s;
                        qh[j + D2] = x1 * c + x0 * s;
                    }
                }
                for (uint32_t kvd = 0; kvd < nKV; ++kvd) {
                    float* kh = k_.data() + static_cast<size_t>(kvd) * D;
                    if (k_norm_w) rms_norm(kh, kh, k_norm_w, D, eps);
                    for (uint32_t j = 0; j < rope_ang; ++j) {
                        const float x0 = kh[j];
                        const float x1 = kh[j + D2];
                        const float c = cos_p[j];
                        const float s = sin_p[j];
                        kh[j]      = x0 * c - x1 * s;
                        kh[j + D2] = x1 * c + x0 * s;
                    }
                }

                // Store KV into Full or SWA Ring-Buffer pool
                KvPool& pool = is_swa ? swa_kv_ : full_kv_;
                const uint32_t write_slot = is_swa ? (pos % pool.cap) : pos;
                pool.store(lp.kv_idx, write_slot, k_.data(), v_.data());

                const uint32_t t_start = (is_swa && pos >= swa_window_)
                                             ? (pos - swa_window_ + 1u)
                                             : 0u;
                const uint32_t t_len = pos - t_start + 1u;

                // GQA causal (or sliding-window) attention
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
                    for (uint32_t idx = 0; idx < t_len; ++idx) {
                        att_scores_[idx] *= inv_sum;
                    }

                    float* oh = attn_out_.data() + static_cast<size_t>(hd) * D;
                    std::fill(oh, oh + D, 0.0f);
                    for (uint32_t idx = 0; idx < t_len; ++idx) {
                        const uint32_t t = t_start + idx;
                        const uint32_t slot = is_swa ? (t % pool.cap) : t;
                        pool.accum_v(lp.kv_idx, slot, kvd, att_scores_[idx], oh);
                    }
                }

                // Per-head Sigmoid Attention Output Gate (computed from post-operator_norm xb_)
                if (lp.attn_gate_proj) {
                    matvec(attn_gate_.data(), file_, *lp.attn_gate_proj, xb_.data());
                    for (uint32_t hd = 0; hd < nH; ++hd) {
                        const float g = 1.0f / (1.0f + std::exp(-attn_gate_[hd]));
                        float* oh = attn_out_.data() + static_cast<size_t>(hd) * D;
                        for (uint32_t d = 0; d < D; ++d) oh[d] *= g;
                    }
                }

                // O projection -> xb_
                matvec(xb_.data(), file_, *lp.o_proj, attn_out_.data());
            }

            // Post-operator Sandwich Norm (if enabled) + residual
            if (lp.post_operator_norm) {
                const float* post_op_w = static_cast<const float*>(file_.tensor_data(*lp.post_operator_norm));
                rms_norm(xb2_.data(), xb_.data(), post_op_w, H, eps);
                for (uint32_t i = 0; i < H; ++i) x_[i] += xb2_[i];
            } else {
                for (uint32_t i = 0; i < H; ++i) x_[i] += xb_[i];
            }

            // MLP (SwiGLU) + Post-FFN Sandwich Norm (if enabled) + residual
            rms_norm(xb_.data(), x_.data(), ffn_norm_w, H, eps);
            matvec(hb_.data(), file_, *lp.gate_proj, xb_.data());
            matvec(hb2_.data(), file_, *lp.up_proj, xb_.data());
            for (uint32_t i = 0; i < I; ++i) {
                const float g = hb_[i];
                const float silu = g / (1.0f + std::exp(-g));
                hb_[i] = silu * hb2_[i];
            }
            matvec(xb2_.data(), file_, *lp.down_proj, hb_.data());
            if (lp.post_ffn_norm) {
                const float* post_ffn_w = static_cast<const float*>(file_.tensor_data(*lp.post_ffn_norm));
                rms_norm(xb_.data(), xb2_.data(), post_ffn_w, H, eps);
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
            rms_norm(xb_.data(), x_.data(), fn_w, H, eps);
            if (tap_cb_) {
                tap_cb_(-1, pos, xb_.data(), H, tap_user_data_);
            }
            if (compute_logits) {
                matvec(logits_.data(), file_, *lm_head_, xb_.data());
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

        struct Cand {
            float val;
            uint32_t idx;
        };
        std::vector<Cand> cands;
        cands.reserve(V);
        for (size_t i = 0; i < V; ++i) {
            const float v = logits_[i];
            if (std::isfinite(v)) {
                cands.push_back(Cand{v, static_cast<uint32_t>(i)});
            }
        }
        if (cands.empty()) return 0u;

        const auto better = [](const Cand& a, const Cand& b) {
            return (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
        };

        const size_t n_finite = cands.size();
        size_t k_eff = n_finite;
        bool sorted = false;
        if (params.top_k > 0 && static_cast<size_t>(params.top_k) < n_finite) {
            k_eff = static_cast<size_t>(params.top_k);
            std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k_eff), cands.end(), better);
            cands.resize(k_eff);
            sorted = true;
        } else if (params.top_p < 1.0f) {
            std::sort(cands.begin(), cands.end(), better);
            sorted = true;
        }

        if (params.top_p <= 0.0f || k_eff == 1) {
            if (!sorted) {
                auto it = std::min_element(cands.begin(), cands.end(), better);
                return it->idx;
            }
            return cands[0].idx;
        }

        float max_l = cands[0].val;
        if (!sorted) {
            for (size_t i = 1; i < k_eff; ++i) {
                if (cands[i].val > max_l) max_l = cands[i].val;
            }
        }

        const double inv_t = 1.0 / static_cast<double>(params.temperature);
        std::vector<double> cdf(k_eff);
        double acc = 0.0;
        for (size_t i = 0; i < k_eff; ++i) {
            acc += std::exp(static_cast<double>(cands[i].val - max_l) * inv_t);
            cdf[i] = acc;
        }

        size_t m = k_eff;
        if (params.top_p < 1.0f && acc > 0.0) {
            const double target = static_cast<double>(params.top_p) * acc;
            size_t l = 0, r = k_eff - 1;
            while (l < r) {
                const size_t mid = (l + r) >> 1;
                if (cdf[mid] >= target) r = mid;
                else l = mid + 1;
            }
            m = l + 1;
        }

        const double u01 = static_cast<double>(splitmix64_cpu(params.seed ^ (counter * 0xD1B54A32D192ED03ull)) >> 40) *
                           (1.0 / 16777216.0);
        const double u = u01 * cdf[m - 1];
        size_t l = 0, r = m - 1;
        while (l < r) {
            const size_t mid = (l + r) >> 1;
            if (cdf[mid] > u) r = mid;
            else l = mid + 1;
        }
        return cands[l].idx;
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

    bool use_sandwich_ = false;
    bool has_attn_gate_ = false;
    bool has_qk_norm_ = false;
    bool has_conv_bias_ = false;
    uint32_t conv_k_ = 0;
    uint32_t conv_hist_ = 0;
    uint32_t swa_window_ = 0;
    uint32_t num_full_attn_ = 0;
    uint32_t num_swa_attn_ = 0;
    uint32_t num_conv_ = 0;
    uint32_t rope_angles_global_ = 0;
    uint32_t rope_angles_local_ = 0;

    const MxwTensorDesc* embed_ = nullptr;
    const MxwTensorDesc* final_norm_ = nullptr;
    const MxwTensorDesc* lm_head_ = nullptr;
    std::vector<LayerPtrs> layers_;

    std::vector<double> inv_freq_global_;
    std::vector<double> inv_freq_local_;
    std::vector<float> cos_global_, sin_global_;
    std::vector<float> cos_local_, sin_local_;

    std::vector<float> x_, xb_, xb2_, q_, k_, v_, attn_out_, attn_gate_, att_scores_, bcx_, hb_, hb2_, logits_;

    KvPool full_kv_;
    KvPool swa_kv_;
    KvPool swa_kv_snap_;
    std::vector<float> conv_state_;
    std::vector<float> conv_state_snap_;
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
