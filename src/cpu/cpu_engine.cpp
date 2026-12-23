#include "engine.h"
#include "mxw_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace mxw {

namespace {

inline float rms_norm_scale(const float* x, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    return 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
}

inline void rms_norm(float* out, const float* x, const float* w, uint32_t n, float eps) {
    const float inv = rms_norm_scale(x, n, eps);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

inline float dot_q4s_row(const uint32_t* qs,
                         const float* scales,
                         const float* x,
                         uint32_t cols) {
    const uint32_t nb = cols / MXW_Q4_BLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t* qb = qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
        const float sc = scales[b];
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

inline float dot_q8s_row(const int8_t* qs,
                         const float* scales,
                         const float* x,
                         uint32_t cols) {
    const uint32_t nb = cols / MXW_Q4_BLOCK_SIZE;
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t* qb = qs + static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE;
        const float sc = scales[b];
        const float* xb = x + static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE;
        float bsum = 0.0f;
        for (uint32_t k = 0; k < MXW_Q4_BLOCK_SIZE; ++k) {
            bsum += static_cast<float>(qb[k]) * xb[k];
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
            float sum = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) {
                sum += wr[c] * x[c];
            }
            out[r] = sum;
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
    } else if (w.dtype == MXW_DTYPE_Q4_S) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(file.tensor_qs(w)) +
                             static_cast<size_t>(row) * nb_row * MXW_Q4_WORDS_PER_BLOCK;
        const float* scales = file.tensor_scales(w) + static_cast<size_t>(row) * nb_row;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const uint32_t* qb = qs + static_cast<size_t>(b) * MXW_Q4_WORDS_PER_BLOCK;
            const float sc = scales[b];
            for (uint32_t i = 0; i < MXW_Q4_BLOCK_SIZE; ++i) {
                out[static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE + i] =
                    mxw_q4s_dequant_elem(qb, sc, i);
            }
        }
    } else if (w.dtype == MXW_DTYPE_Q8_S) {
        const uint32_t nb_row = cols / MXW_Q4_BLOCK_SIZE;
        const int8_t* qs = reinterpret_cast<const int8_t*>(file.tensor_qs(w)) +
                           static_cast<size_t>(row) * nb_row * MXW_Q4_BLOCK_SIZE;
        const float* scales = file.tensor_scales(w) + static_cast<size_t>(row) * nb_row;
        for (uint32_t b = 0; b < nb_row; ++b) {
            const float sc = scales[b];
            for (uint32_t i = 0; i < MXW_Q4_BLOCK_SIZE; ++i) {
                out[static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE + i] =
                    static_cast<float>(qs[static_cast<size_t>(b) * MXW_Q4_BLOCK_SIZE + i]) * sc;
            }
        }
    }
}

struct LayerPtrs {
    const MxwTensorDesc* input_norm = nullptr;
    const MxwTensorDesc* post_attn_norm = nullptr;
    const MxwTensorDesc* q_norm = nullptr;
    const MxwTensorDesc* k_norm = nullptr;
    const MxwTensorDesc* q_proj = nullptr;
    const MxwTensorDesc* k_proj = nullptr;
    const MxwTensorDesc* v_proj = nullptr;
    const MxwTensorDesc* o_proj = nullptr;
    const MxwTensorDesc* gate_proj = nullptr;
    const MxwTensorDesc* up_proj = nullptr;
    const MxwTensorDesc* down_proj = nullptr;
};

class CpuEngine final : public InferenceEngine {
public:
    bool load(const std::string& mxw_path,
              const EngineConfig& cfg,
              std::string* err = nullptr) override {
        cfg_ = cfg;
        if (!file_.open(mxw_path, err)) return false;

        const MxwHeader& h = file_.header();
        if (h.arch_id != MXW_ARCH_QWEN3) {
            if (err) *err = "Unsupported model arch_id (expected MXW_ARCH_QWEN3)";
            return false;
        }
        if (cfg_.max_seq_len == 0 || cfg_.max_seq_len > h.max_position_embeddings) {
            if (err) *err = "Invalid max_seq_len";
            return false;
        }

        embed_  = file_.find_tensor(MXW_TENSOR_EMBED_TOKENS, -1);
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

        layers_.resize(h.num_hidden_layers);
        for (uint32_t l = 0; l < h.num_hidden_layers; ++l) {
            auto& lp = layers_[l];
            const int32_t li = static_cast<int32_t>(l);
            lp.input_norm     = file_.find_tensor(MXW_TENSOR_INPUT_NORM, li);
            lp.post_attn_norm = file_.find_tensor(MXW_TENSOR_POST_ATTN_NORM, li);
            lp.q_norm         = file_.find_tensor(MXW_TENSOR_Q_NORM, li);
            lp.k_norm         = file_.find_tensor(MXW_TENSOR_K_NORM, li);
            lp.q_proj         = file_.find_tensor(MXW_TENSOR_Q_PROJ, li);
            lp.k_proj         = file_.find_tensor(MXW_TENSOR_K_PROJ, li);
            lp.v_proj         = file_.find_tensor(MXW_TENSOR_V_PROJ, li);
            lp.o_proj         = file_.find_tensor(MXW_TENSOR_O_PROJ, li);
            lp.gate_proj      = file_.find_tensor(MXW_TENSOR_GATE_PROJ, li);
            lp.up_proj        = file_.find_tensor(MXW_TENSOR_UP_PROJ, li);
            lp.down_proj      = file_.find_tensor(MXW_TENSOR_DOWN_PROJ, li);
            if (!lp.input_norm || !lp.post_attn_norm || !lp.q_norm || !lp.k_norm ||
                !lp.q_proj || !lp.k_proj || !lp.v_proj || !lp.o_proj ||
                !lp.gate_proj || !lp.up_proj || !lp.down_proj) {
                if (err) *err = "Missing tensor(s) in layer " + std::to_string(l);
                return false;
            }
        }

        // Pre-compute RoPE inv_freq in double per SPEC_MXW.md
        const uint32_t D = h.head_dim;
        const uint32_t D2 = D / 2;
        inv_freq_.resize(D2);
        const double theta = static_cast<double>(h.rope_theta);
        for (uint32_t j = 0; j < D2; ++j) {
            inv_freq_[j] = 1.0 / std::pow(theta, static_cast<double>(2u * j) / static_cast<double>(D));
        }
        cos_buf_.resize(D2);
        sin_buf_.resize(D2);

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
        att_scores_.assign(cfg_.max_seq_len, 0.0f);
        hb_.assign(I, 0.0f);
        hb2_.assign(I, 0.0f);
        logits_.assign(V, 0.0f);
        history_.assign(cfg_.max_seq_len, kInvalidToken);
        seen_stamp_.assign(V, 0u);
        history_len_ = 0;
        seen_epoch_ = 0;

        // Allocate KV cache arena
        const size_t kv_slots = static_cast<size_t>(h.num_hidden_layers) *
                                static_cast<size_t>(cfg_.max_seq_len) *
                                static_cast<size_t>(kv_dim);
        const size_t scale_slots = static_cast<size_t>(h.num_hidden_layers) *
                                   static_cast<size_t>(cfg_.max_seq_len) *
                                   static_cast<size_t>(nKV);
        if (cfg_.kv_dtype == KvCacheDtype::FP32) {
            k_cache_f32_.assign(kv_slots, 0.0f);
            v_cache_f32_.assign(kv_slots, 0.0f);
            k_cache_i8_.clear();
            v_cache_i8_.clear();
            k_scales_.clear();
            v_scales_.clear();
            mem_.kv_cache_bytes = 2ull * kv_slots * sizeof(float);
        } else {
            k_cache_f32_.clear();
            v_cache_f32_.clear();
            k_cache_i8_.assign(kv_slots, 0);
            v_cache_i8_.assign(kv_slots, 0);
            k_scales_.assign(scale_slots, 0.0f);
            v_scales_.assign(scale_slots, 0.0f);
            mem_.kv_cache_bytes = 2ull * (kv_slots * sizeof(int8_t) + scale_slots * sizeof(float));
        }

        mem_.weights_bytes = file_.file_size() - h.data_offset;
        mem_.activations_bytes = (x_.size() + xb_.size() + xb2_.size() + q_.size() +
                                  k_.size() + v_.size() + attn_out_.size() +
                                  att_scores_.size() + hb_.size() + hb2_.size() +
                                  logits_.size()) * sizeof(float);
        return true;
    }

    void reset_kv_cache() override {
        if (cfg_.kv_dtype == KvCacheDtype::FP32) {
            std::fill(k_cache_f32_.begin(), k_cache_f32_.end(), 0.0f);
            std::fill(v_cache_f32_.begin(), v_cache_f32_.end(), 0.0f);
        } else {
            std::fill(k_cache_i8_.begin(), k_cache_i8_.end(), static_cast<int8_t>(0));
            std::fill(v_cache_i8_.begin(), v_cache_i8_.end(), static_cast<int8_t>(0));
            std::fill(k_scales_.begin(), k_scales_.end(), 0.0f);
            std::fill(v_scales_.begin(), v_scales_.end(), 0.0f);
        }
        std::fill(history_.begin(), history_.end(), kInvalidToken);
        history_len_ = 0;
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
        const uint32_t kv_dim = nKV * D;
        const uint32_t kv_rep = nH / nKV;
        const float eps = h.rms_norm_eps;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

        // 1. Embedding lookup
        dequant_row(x_.data(), file_, *embed_, token_id);

        // Pre-compute cos/sin for current pos using double inv_freq
        const double pd = static_cast<double>(pos);
        for (uint32_t j = 0; j < D2; ++j) {
            const double ang = pd * inv_freq_[j];
            cos_buf_[j] = static_cast<float>(std::cos(ang));
            sin_buf_[j] = static_cast<float>(std::sin(ang));
        }

        // 2. Transformer layers
        for (uint32_t l = 0; l < h.num_hidden_layers; ++l) {
            const auto& lp = layers_[l];
            const float* in_norm_w = static_cast<const float*>(file_.tensor_data(*lp.input_norm));
            const float* post_norm_w = static_cast<const float*>(file_.tensor_data(*lp.post_attn_norm));
            const float* q_norm_w = static_cast<const float*>(file_.tensor_data(*lp.q_norm));
            const float* k_norm_w = static_cast<const float*>(file_.tensor_data(*lp.k_norm));

            rms_norm(xb_.data(), x_.data(), in_norm_w, H, eps);

            matvec(q_.data(), file_, *lp.q_proj, xb_.data());
            matvec(k_.data(), file_, *lp.k_proj, xb_.data());
            matvec(v_.data(), file_, *lp.v_proj, xb_.data());

            // Per-head QK-Norm + HF half-split RoPE
            for (uint32_t hd = 0; hd < nH; ++hd) {
                float* qh = q_.data() + static_cast<size_t>(hd) * D;
                rms_norm(qh, qh, q_norm_w, D, eps);
                for (uint32_t j = 0; j < D2; ++j) {
                    const float x0 = qh[j];
                    const float x1 = qh[j + D2];
                    const float c = cos_buf_[j];
                    const float s = sin_buf_[j];
                    qh[j]      = x0 * c - x1 * s;
                    qh[j + D2] = x1 * c + x0 * s;
                }
            }
            for (uint32_t kvd = 0; kvd < nKV; ++kvd) {
                float* kh = k_.data() + static_cast<size_t>(kvd) * D;
                rms_norm(kh, kh, k_norm_w, D, eps);
                for (uint32_t j = 0; j < D2; ++j) {
                    const float x0 = kh[j];
                    const float x1 = kh[j + D2];
                    const float c = cos_buf_[j];
                    const float s = sin_buf_[j];
                    kh[j]      = x0 * c - x1 * s;
                    kh[j + D2] = x1 * c + x0 * s;
                }
            }

            // Store KV at [l, pos]
            const size_t layer_kv_base = static_cast<size_t>(l) * cfg_.max_seq_len * kv_dim;
            const size_t layer_sc_base = static_cast<size_t>(l) * cfg_.max_seq_len * nKV;
            if (cfg_.kv_dtype == KvCacheDtype::FP32) {
                const size_t dst = layer_kv_base + static_cast<size_t>(pos) * kv_dim;
                std::memcpy(k_cache_f32_.data() + dst, k_.data(), kv_dim * sizeof(float));
                std::memcpy(v_cache_f32_.data() + dst, v_.data(), kv_dim * sizeof(float));
            } else {
                const size_t dst_q = layer_kv_base + static_cast<size_t>(pos) * kv_dim;
                const size_t dst_s = layer_sc_base + static_cast<size_t>(pos) * nKV;
                for (uint32_t kvd = 0; kvd < nKV; ++kvd) {
                    const float* kh = k_.data() + static_cast<size_t>(kvd) * D;
                    const float* vh = v_.data() + static_cast<size_t>(kvd) * D;
                    int8_t* kq = k_cache_i8_.data() + dst_q + static_cast<size_t>(kvd) * D;
                    int8_t* vq = v_cache_i8_.data() + dst_q + static_cast<size_t>(kvd) * D;
                    float kmax = 0.0f, vmax = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        kmax = std::max(kmax, std::fabs(kh[d]));
                        vmax = std::max(vmax, std::fabs(vh[d]));
                    }
                    const float ks = kmax / 127.0f;
                    const float vs = vmax / 127.0f;
                    k_scales_[dst_s + kvd] = ks;
                    v_scales_[dst_s + kvd] = vs;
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

            // GQA causal attention
            for (uint32_t hd = 0; hd < nH; ++hd) {
                const uint32_t kvd = hd / kv_rep;
                const float* qh = q_.data() + static_cast<size_t>(hd) * D;
                float max_score = -std::numeric_limits<float>::infinity();
                for (uint32_t t = 0; t <= pos; ++t) {
                    float dot = 0.0f;
                    if (cfg_.kv_dtype == KvCacheDtype::FP32) {
                        const float* kh = k_cache_f32_.data() + layer_kv_base +
                                          static_cast<size_t>(t) * kv_dim +
                                          static_cast<size_t>(kvd) * D;
                        for (uint32_t d = 0; d < D; ++d) {
                            dot += qh[d] * kh[d];
                        }
                    } else {
                        const int8_t* kq = k_cache_i8_.data() + layer_kv_base +
                                           static_cast<size_t>(t) * kv_dim +
                                           static_cast<size_t>(kvd) * D;
                        const float ks = k_scales_[layer_sc_base + static_cast<size_t>(t) * nKV + kvd];
                        for (uint32_t d = 0; d < D; ++d) {
                            dot += qh[d] * static_cast<float>(kq[d]);
                        }
                        dot *= ks;
                    }
                    const float sc = dot * attn_scale;
                    att_scores_[t] = sc;
                    if (sc > max_score) max_score = sc;
                }

                float sum_exp = 0.0f;
                for (uint32_t t = 0; t <= pos; ++t) {
                    const float e = std::exp(att_scores_[t] - max_score);
                    att_scores_[t] = e;
                    sum_exp += e;
                }
                const float inv_sum = 1.0f / sum_exp;
                for (uint32_t t = 0; t <= pos; ++t) {
                    att_scores_[t] *= inv_sum;
                }

                float* oh = attn_out_.data() + static_cast<size_t>(hd) * D;
                std::fill(oh, oh + D, 0.0f);
                for (uint32_t t = 0; t <= pos; ++t) {
                    const float p = att_scores_[t];
                    if (cfg_.kv_dtype == KvCacheDtype::FP32) {
                        const float* vh = v_cache_f32_.data() + layer_kv_base +
                                          static_cast<size_t>(t) * kv_dim +
                                          static_cast<size_t>(kvd) * D;
                        for (uint32_t d = 0; d < D; ++d) {
                            oh[d] += p * vh[d];
                        }
                    } else {
                        const int8_t* vq = v_cache_i8_.data() + layer_kv_base +
                                           static_cast<size_t>(t) * kv_dim +
                                           static_cast<size_t>(kvd) * D;
                        const float ps = p * v_scales_[layer_sc_base + static_cast<size_t>(t) * nKV + kvd];
                        for (uint32_t d = 0; d < D; ++d) {
                            oh[d] += ps * static_cast<float>(vq[d]);
                        }
                    }
                }
            }

            // O projection + residual
            matvec(xb_.data(), file_, *lp.o_proj, attn_out_.data());
            for (uint32_t i = 0; i < H; ++i) x_[i] += xb_[i];

            // MLP (SwiGLU) + residual
            rms_norm(xb_.data(), x_.data(), post_norm_w, H, eps);
            matvec(hb_.data(), file_, *lp.gate_proj, xb_.data());
            matvec(hb2_.data(), file_, *lp.up_proj, xb_.data());
            for (uint32_t i = 0; i < I; ++i) {
                const float g = hb_[i];
                const float silu = g / (1.0f + std::exp(-g));
                hb_[i] = silu * hb2_[i];
            }
            matvec(xb2_.data(), file_, *lp.down_proj, hb_.data());
            for (uint32_t i = 0; i < H; ++i) x_[i] += xb2_[i];
        }

        if (compute_logits) {
            const float* fn_w = static_cast<const float*>(file_.tensor_data(*final_norm_));
            rms_norm(xb_.data(), x_.data(), fn_w, H, eps);
            matvec(logits_.data(), file_, *lm_head_, xb_.data());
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
        if (!(params.repetition_penalty > 0.0f) ||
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
            float best_val = logits_[0];
            for (size_t i = 1; i < V; ++i) {
                if (logits_[i] > best_val) {
                    best_val = logits_[i];
                    best = static_cast<uint32_t>(i);
                }
            }
            return best;
        }

        // Non-greedy fallback sampling (no allocation? keep simple deterministic argmax-like path)
        float max_l = logits_[0];
        for (size_t i = 1; i < V; ++i) {
            if (logits_[i] > max_l) max_l = logits_[i];
        }
        const float inv_t = 1.0f / params.temperature;
        std::mt19937_64 rng(params.seed);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        double sum = 0.0;
        for (size_t i = 0; i < V; ++i) {
            sum += std::exp(static_cast<double>((logits_[i] - max_l) * inv_t));
        }
        double target = dist(rng) * sum;
        double acc = 0.0;
        for (size_t i = 0; i < V; ++i) {
            acc += std::exp(static_cast<double>((logits_[i] - max_l) * inv_t));
            if (acc >= target) return static_cast<uint32_t>(i);
        }
        return static_cast<uint32_t>(V - 1);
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

    const MxwTensorDesc* embed_ = nullptr;
    const MxwTensorDesc* final_norm_ = nullptr;
    const MxwTensorDesc* lm_head_ = nullptr;
    std::vector<LayerPtrs> layers_;

    std::vector<double> inv_freq_;
    std::vector<float> cos_buf_;
    std::vector<float> sin_buf_;

    std::vector<float> x_, xb_, xb2_, q_, k_, v_, attn_out_, att_scores_, hb_, hb2_, logits_;

    std::vector<float> k_cache_f32_, v_cache_f32_;
    std::vector<int8_t> k_cache_i8_, v_cache_i8_;
    std::vector<float> k_scales_, v_scales_;
    std::vector<uint32_t> history_;
    std::vector<uint32_t> seen_stamp_;
    size_t history_len_ = 0;
    uint32_t seen_epoch_ = 0;
};

} /* namespace */

std::unique_ptr<InferenceEngine> create_cpu_engine() {
    return std::make_unique<CpuEngine>();
}

} /* namespace mxw */
