// Maxwell-LLM CUDA engine (v2.0: Qwen3 + LFM3 Hybrid, Chunked Prefill Q4_S GEMM, FP32/INT8 KV, SWA Ring R=512, ShortConv, Snapshot).
// One cudaMalloc (DeviceArena) in load(); no allocation in forward_token()/prefill()/sample_next_token()/snapshot().
#define MXW_ENABLE_CUDA 1
#include "engine.h"
#include "arena.cuh"
#include "kernels.cuh"

#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace mxw {
namespace {

struct LayerW {
    uint8_t layer_type = MXW_LAYER_FULL_ATTENTION;
    int     kv_idx     = -1;       // index in full_kv_ (FULL) or swa_kv_ (SLIDING)
    int     conv_idx   = -1;       // index in conv_state_ (CONV)

    const uint32_t* qs[7]     = {};   // q,k,v,o,gate,up,down
    const void*     sc[7]     = {};   // float* (Q4_S) or uint16_t* (Q4_S_F16)
    bool            sc_f16[7] = {};
    const uint32_t* conv_in_qs  = nullptr;
    const void*     conv_in_sc  = nullptr;
    bool            conv_in_f16 = false;
    const uint32_t* conv_out_qs  = nullptr;
    const void*     conv_out_sc  = nullptr;
    bool            conv_out_f16 = false;
    const float*    conv_w      = nullptr;  // [H, 7] FP32
    const float*    conv_bias   = nullptr;  // optional [H] FP32

    const float*    in_norm            = nullptr;  // operator_norm / input_layernorm
    const float*    post_norm          = nullptr;  // ffn_norm / post_attention_layernorm
    const float*    post_operator_norm = nullptr;  // sandwich post_operator_norm
    const float*    post_ffn_norm      = nullptr;  // sandwich post_ffn_norm
    const float*    q_norm             = nullptr;
    const float*    k_norm             = nullptr;
    const float*    attn_gate_proj     = nullptr;  // [nH, H] FP32
};
enum { W_Q = 0, W_K, W_V, W_O, W_GATE, W_UP, W_DOWN };


#define CK(call, msg)                                                                      \
    do {                                                                                   \
        cudaError_t e_ = (call);                                                           \
        if (e_ != cudaSuccess) { set_err(err, std::string(msg) + ": " + cudaGetErrorString(e_)); return false; } \
    } while (0)

void set_err(std::string* err, const std::string& m) { if (err) *err = m; }

class CudaEngine final : public InferenceEngine {
public:
    ~CudaEngine() override {
        if (stream_) { cudaStreamSynchronize(stream_); cudaStreamDestroy(stream_); }
        if (h_scalar_) cudaFreeHost(h_scalar_);
        // arena_ releases the single device allocation in its destructor
    }

    bool load(const std::string& path, const EngineConfig& cfg, std::string* err) override {
        loaded_ = false;
        if (stream_) { cudaStreamSynchronize(stream_); cudaStreamDestroy(stream_); stream_ = nullptr; }
        if (h_scalar_) { cudaFreeHost(h_scalar_); h_scalar_ = nullptr; h_tokens_ = nullptr; h_pen_tokens_ = nullptr; }
        if (cfg.kv_dtype == KvCacheDtype::HYBRID) {
            set_err(err, "HYBRID KV in CUDA implemented in Run 3");
            return false;
        }
        if (cfg.kv_dtype != KvCacheDtype::FP32 && cfg.kv_dtype != KvCacheDtype::INT8) {
            set_err(err, "unsupported kv_dtype");
            return false;
        }
        kv_dtype_ = cfg.kv_dtype;
        CK(cudaSetDevice(cfg.device_id), "cudaSetDevice");
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { set_err(err, "cannot open " + path); return false; }
        struct Closer { FILE* f; ~Closer() { if (f) std::fclose(f); } } closer{f};

        if (fseeko(f, 0, SEEK_END) != 0) { set_err(err, "cannot seek .mxw file"); return false; }
        const off_t fsize_off = ftello(f);
        if (fsize_off < (off_t)sizeof(MxwHeader) || fseeko(f, 0, SEEK_SET) != 0) {
            set_err(err, "invalid .mxw file size"); return false;
        }
        const uint64_t file_size = (uint64_t)fsize_off;

        if (std::fread(&hdr_, sizeof(hdr_), 1, f) != 1 || hdr_.magic != MXW_MAGIC || hdr_.header_size != sizeof(MxwHeader)) {
            set_err(err, "bad .mxw header"); return false;
        }
        is_lfm3_ = (hdr_.arch_id == MXW_ARCH_LFM3);
        const bool is_qwen3 = (hdr_.arch_id == MXW_ARCH_QWEN3 || hdr_.arch_id == 0u);
        if (is_qwen3) {
            if (hdr_.version != MXW_FORMAT_VERSION) { set_err(err, "bad Qwen3 .mxw version"); return false; }
        } else if (is_lfm3_) {
            if (hdr_.version != MXW_FORMAT_VERSION_V2) { set_err(err, "bad LFM3 .mxw version"); return false; }
        } else {
            set_err(err, "unsupported .mxw arch_id"); return false;
        }
        if (hdr_.total_file_size != file_size) {
            set_err(err, "file size mismatch against header.total_file_size"); return false;
        }
        if ((hdr_.data_offset % MXW_ALIGNMENT) != 0 ||
            hdr_.data_offset < sizeof(MxwHeader) ||
            hdr_.data_offset > file_size) {
            set_err(err, "header.data_offset invalid or not 256-byte aligned"); return false;
        }
        if (hdr_.tensor_table_offset < sizeof(MxwHeader) ||
            hdr_.tensor_table_offset > hdr_.data_offset) {
            set_err(err, "header.tensor_table_offset out of bounds"); return false;
        }
        const uint64_t avail_table = hdr_.data_offset - hdr_.tensor_table_offset;
        if (hdr_.num_tensors == 0 ||
            (uint64_t)hdr_.num_tensors > avail_table / sizeof(MxwTensorDesc)) {
            set_err(err, "corrupted num_tensors or tensor table size"); return false;
        }
        std::vector<MxwTensorDesc> td(hdr_.num_tensors);
        if (fseeko(f, (off_t)hdr_.tensor_table_offset, SEEK_SET) != 0 ||
            std::fread(td.data(), sizeof(MxwTensorDesc), td.size(), f) != td.size()) {
            set_err(err, "cannot read tensor table"); return false;
        }
        L_ = (int)hdr_.num_hidden_layers; H_ = (int)hdr_.hidden_size; I_ = (int)hdr_.intermediate_size;
        nH_ = (int)hdr_.num_attention_heads; nKV_ = (int)hdr_.num_key_value_heads; D_ = (int)hdr_.head_dim;
        V_ = (int)hdr_.vocab_size; eps_ = hdr_.rms_norm_eps;
        max_seq_ = (int)cfg.max_seq_len;
        use_sandwich_  = ((hdr_.flags & MXW_FLAG_SANDWICH_NORM) != 0);
        has_attn_gate_ = ((hdr_.flags & MXW_FLAG_ATTN_GATE) != 0);
        has_qk_norm_   = is_qwen3 || ((hdr_.flags & MXW_FLAG_QK_NORM) != 0);
        has_conv_bias_ = ((hdr_.flags & MXW_FLAG_CONV_BIAS) != 0);
        conv_k_        = (int)hdr_.conv_kernel;
        conv_hist_     = (conv_k_ > 0) ? (conv_k_ - 1) : 0;
        swa_window_    = (int)hdr_.sliding_window;
        theta_global_  = (hdr_.rope_theta_global > 0.f) ? hdr_.rope_theta_global : hdr_.rope_theta;
        theta_local_   = (hdr_.rope_theta_local > 0.f) ? hdr_.rope_theta_local : theta_global_;
        const float fg = (hdr_.partial_rotary_factor_global > 0.f) ? hdr_.partial_rotary_factor_global : 1.0f;
        const float fl = (hdr_.partial_rotary_factor_local > 0.f) ? hdr_.partial_rotary_factor_local : 1.0f;
        rotary_pairs_global_ = (int)(fg * (float)D_) / 2;
        rotary_pairs_local_  = (int)(fl * (float)D_) / 2;

        if (L_ <= 0 || L_ > (int)MXW_MAX_LAYERS || H_ <= 0 || I_ <= 0 || nH_ <= 0 || nKV_ <= 0 || V_ <= 0 ||
            max_seq_ <= 0 || max_seq_ > (int)hdr_.max_position_embeddings ||
            D_ != 128 || nH_ % nKV_ || H_ % 128 || I_ % 128 || (nH_ * D_) % 128 || (nKV_ * D_) % 2 ||
            rotary_pairs_global_ < 0 || rotary_pairs_global_ > 64 ||
            rotary_pairs_local_ < 0 || rotary_pairs_local_ > 64 ||
            mxw_cuda::gemv_smem_bytes(std::max({H_, I_, nH_ * D_})) > 48 * 1024) {
            set_err(err, "unsupported model shape / max_seq_len for CUDA engine"); return false;
        }

        // ---- validate every tensor descriptor before mapping or GPU allocation ----
        auto validate_desc = [&](const MxwTensorDesc& d) -> bool {
            if ((d.data_offset % MXW_ALIGNMENT) != 0 || (d.data_bytes % MXW_ALIGNMENT) != 0) {
                set_err(err, "tensor descriptor not 256-byte aligned"); return false;
            }
            if (d.data_offset < hdr_.data_offset || d.data_offset > file_size ||
                d.data_bytes > file_size - d.data_offset) {
                set_err(err, "tensor payload exceeds file bounds"); return false;
            }
            if ((d.scales_offset % MXW_ALIGNMENT) != 0 || d.scales_offset > d.data_bytes) {
                set_err(err, "tensor scales_offset invalid or misaligned"); return false;
            }
            if (d.rows == 0 || d.cols == 0) {
                set_err(err, "tensor has zero dimension"); return false;
            }
            const uint64_t elems = (uint64_t)d.rows * (uint64_t)d.cols;
            if (d.dtype == MXW_DTYPE_FP32) {
                if (d.scales_offset != 0 || d.num_blocks != 0 || d.data_bytes < mxw_fp32_total_bytes(elems)) {
                    set_err(err, "invalid FP32 tensor metadata"); return false;
                }
            } else if (d.dtype == MXW_DTYPE_Q4_S || d.dtype == MXW_DTYPE_Q4_S_F16) {
                if ((d.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                    set_err(err, "Q4_S tensor cols not divisible by 32"); return false;
                }
                const uint64_t nb = elems / MXW_Q4_BLOCK_SIZE;
                const uint64_t qs_b = mxw_q4s_qs_bytes(nb);
                const uint64_t sc_b = (d.dtype == MXW_DTYPE_Q4_S_F16)
                                          ? mxw_q4s_f16_scales_bytes(nb)
                                          : mxw_q4s_scales_bytes(nb);
                if (d.num_blocks != nb || d.scales_offset != qs_b || d.data_bytes != qs_b + sc_b) {
                    set_err(err, "invalid Q4_S tensor metadata"); return false;
                }
            } else if (d.dtype == MXW_DTYPE_Q8_S || d.dtype == MXW_DTYPE_Q8_S_F16 || d.dtype == MXW_DTYPE_Q8_SP_F16) {
                if ((d.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                    set_err(err, "Q8_S tensor cols not divisible by 32"); return false;
                }
                const uint64_t nb = elems / MXW_Q4_BLOCK_SIZE;
                const uint64_t qs_b = mxw_q8s_qs_bytes(nb);
                const uint64_t sc_b = mxw_dtype_has_f16_scales(d.dtype)
                                          ? mxw_q8s_f16_scales_bytes(nb)
                                          : mxw_q8s_scales_bytes(nb);
                if (d.num_blocks != nb || d.scales_offset != qs_b || d.data_bytes != qs_b + sc_b) {
                    set_err(err, "invalid Q8_S tensor metadata"); return false;
                }
            } else {
                set_err(err, "unsupported tensor dtype in .mxw file"); return false;
            }
            return true;
        };
        for (const auto& d : td) {
            if (!validate_desc(d)) return false;
        }

        // ---- map tensors (v1 Qwen3 + v2 LFM3 hybrid) ----
        // Slot indices per layer:
        //  0..6:  q, k, v, o, gate, up, down
        //  7..10: input_norm, post_attn_norm, q_norm, k_norm
        // 11..17: post_operator_norm, post_ffn_norm, attn_gate_proj, conv_in_proj, conv_weight, conv_out_proj, conv_bias
        constexpr int kNumSlots = 18;
        std::vector<LayerW> lw(L_);
        const MxwTensorDesc *embed = nullptr, *lm_head = nullptr, *fnorm = nullptr;
        std::vector<std::vector<const MxwTensorDesc*>> lt(L_, std::vector<const MxwTensorDesc*>(kNumSlots, nullptr));
        for (const auto& d : td) {
            if (d.layer_idx == -1) {
                if (d.role == MXW_TENSOR_EMBED_TOKENS) {
                    if (embed) { set_err(err, "duplicate embed_tokens tensor"); return false; }
                    embed = &d;
                } else if (d.role == MXW_TENSOR_LM_HEAD) {
                    if (lm_head) { set_err(err, "duplicate lm_head tensor"); return false; }
                    lm_head = &d;
                } else if (d.role == MXW_TENSOR_FINAL_NORM) {
                    if (fnorm) { set_err(err, "duplicate final_norm tensor"); return false; }
                    fnorm = &d;
                } else {
                    set_err(err, "unknown global tensor role"); return false;
                }
                continue;
            }
            if (d.layer_idx < 0 || d.layer_idx >= L_) { set_err(err, "layer index out of range"); return false; }
            int s = -1;
            switch (d.role) {
                case MXW_TENSOR_Q_PROJ:             s = 0; break;
                case MXW_TENSOR_K_PROJ:             s = 1; break;
                case MXW_TENSOR_V_PROJ:             s = 2; break;
                case MXW_TENSOR_O_PROJ:             s = 3; break;
                case MXW_TENSOR_GATE_PROJ:          s = 4; break;
                case MXW_TENSOR_UP_PROJ:            s = 5; break;
                case MXW_TENSOR_DOWN_PROJ:          s = 6; break;
                case MXW_TENSOR_INPUT_NORM:         s = 7; break;
                case MXW_TENSOR_POST_ATTN_NORM:     s = 8; break;
                case MXW_TENSOR_Q_NORM:             s = 9; break;
                case MXW_TENSOR_K_NORM:             s = 10; break;
                case MXW_TENSOR_POST_OPERATOR_NORM: s = 11; break;
                case MXW_TENSOR_POST_FFN_NORM:      s = 12; break;
                case MXW_TENSOR_ATTN_GATE_PROJ:     s = 13; break;
                case MXW_TENSOR_CONV_IN_PROJ:       s = 14; break;
                case MXW_TENSOR_CONV_WEIGHT:        s = 15; break;
                case MXW_TENSOR_CONV_OUT_PROJ:      s = 16; break;
                case MXW_TENSOR_CONV_BIAS:          s = 17; break;
                default: set_err(err, "unknown layer tensor role"); return false;
            }
            if (lt[d.layer_idx][s]) { set_err(err, "duplicate layer tensor"); return false; }
            lt[d.layer_idx][s] = &d;
        }
        if (!lm_head) lm_head = embed;   // tied
        if (!embed || !fnorm || !lm_head) { set_err(err, "missing global tensors"); return false; }

        auto check_req = [&](const MxwTensorDesc* d, uint32_t exp_r, uint32_t exp_c,
                             uint32_t exp_dt, const char* name) -> bool {
            if (!d) { set_err(err, std::string("missing tensor: ") + name); return false; }
            if (d->rows != exp_r || d->cols != exp_c) {
                set_err(err, std::string("shape mismatch for tensor: ") + name); return false;
            }
            if (d->dtype != exp_dt) {
                set_err(err, std::string("dtype mismatch for tensor: ") + name); return false;
            }
            return true;
        };
        auto check_req_q4 = [&](const MxwTensorDesc* d, uint32_t exp_r, uint32_t exp_c,
                                const char* name) -> bool {
            if (!d) { set_err(err, std::string("missing tensor: ") + name); return false; }
            if (d->rows != exp_r || d->cols != exp_c) {
                set_err(err, std::string("shape mismatch for tensor: ") + name); return false;
            }
            if (!mxw_dtype_is_q4(d->dtype)) {
                set_err(err, std::string("dtype mismatch (expected Q4_S/Q4_S_F16) for tensor: ") + name); return false;
            }
            return true;
        };
        if (embed->rows != (uint32_t)V_ || embed->cols != (uint32_t)H_ ||
            lm_head->rows != (uint32_t)V_ || lm_head->cols != (uint32_t)H_ ||
            !check_req(fnorm, 1u, (uint32_t)H_, MXW_DTYPE_FP32, "final_norm")) {
            if (!err || err->empty()) set_err(err, "global tensor shape/dtype mismatch");
            return false;
        }
        for (auto* d : {embed, lm_head})
            if (!mxw_dtype_is_q4(d->dtype) && !mxw_dtype_is_q8(d->dtype)) {
                set_err(err, "embed/lm_head must be Q4_S/Q8_S (FP32 or FP16 scales)"); return false;
            }
        embed_dt_ = (int)embed->dtype; head_dt_ = (int)lm_head->dtype;

        num_full_attn_ = 0;
        num_swa_attn_  = 0;
        num_conv_      = 0;
        has_f16_scales_ = true;
        for (int l = 0; l < L_; ++l) {
            const uint8_t ltype = (hdr_.version == MXW_FORMAT_VERSION)
                                      ? (uint8_t)MXW_LAYER_FULL_ATTENTION
                                      : hdr_.layer_types[l];
            if (ltype != MXW_LAYER_FULL_ATTENTION &&
                ltype != MXW_LAYER_SLIDING_ATTENTION &&
                ltype != MXW_LAYER_CONV) {
                set_err(err, "invalid layer_type in header"); return false;
            }
            lw[l].layer_type = ltype;

            // Common tensors (norms + FFN)
            if (!check_req(lt[l][7], 1u, (uint32_t)H_, MXW_DTYPE_FP32, "input_norm") ||
                !check_req(lt[l][8], 1u, (uint32_t)H_, MXW_DTYPE_FP32, "post_attn_norm") ||
                !check_req_q4(lt[l][4], (uint32_t)I_, (uint32_t)H_, "gate_proj") ||
                !check_req_q4(lt[l][5], (uint32_t)I_, (uint32_t)H_, "up_proj") ||
                !check_req_q4(lt[l][6], (uint32_t)H_, (uint32_t)I_, "down_proj")) {
                return false;
            }
            if (lt[l][4]->dtype != lt[l][5]->dtype) {
                set_err(err, "gate_proj and up_proj must use matching scale dtype"); return false;
            }
            if (!mxw_dtype_has_f16_scales(lt[l][4]->dtype) || !mxw_dtype_has_f16_scales(lt[l][6]->dtype)) {
                has_f16_scales_ = false;
            }
            if (use_sandwich_) {
                if (!check_req(lt[l][11], 1u, (uint32_t)H_, MXW_DTYPE_FP32, "post_operator_norm") ||
                    !check_req(lt[l][12], 1u, (uint32_t)H_, MXW_DTYPE_FP32, "post_ffn_norm")) {
                    return false;
                }
            }
            if (ltype == MXW_LAYER_CONV) {
                if (conv_k_ != 7) { set_err(err, "CUDA ShortConv only supports conv_kernel == 7"); return false; }
                lw[l].conv_idx = num_conv_++;
                if (!check_req_q4(lt[l][14], (uint32_t)(3 * H_), (uint32_t)H_, "conv_in_proj") ||
                    !check_req(lt[l][15], (uint32_t)H_, 7u, MXW_DTYPE_FP32, "conv_weight") ||
                    !check_req_q4(lt[l][16], (uint32_t)H_, (uint32_t)H_, "conv_out_proj")) {
                    return false;
                }
                if (!mxw_dtype_has_f16_scales(lt[l][14]->dtype) || !mxw_dtype_has_f16_scales(lt[l][16]->dtype)) {
                    has_f16_scales_ = false;
                }
                if (has_conv_bias_) {
                    if (!check_req(lt[l][17], 1u, (uint32_t)H_, MXW_DTYPE_FP32, "conv_bias")) return false;
                }
            } else {
                lw[l].kv_idx = (ltype == MXW_LAYER_SLIDING_ATTENTION)
                                   ? num_swa_attn_++
                                   : num_full_attn_++;
                if (!check_req_q4(lt[l][0], (uint32_t)(nH_ * D_), (uint32_t)H_, "q_proj") ||
                    !check_req_q4(lt[l][1], (uint32_t)(nKV_ * D_), (uint32_t)H_, "k_proj") ||
                    !check_req_q4(lt[l][2], (uint32_t)(nKV_ * D_), (uint32_t)H_, "v_proj") ||
                    !check_req_q4(lt[l][3], (uint32_t)H_, (uint32_t)(nH_ * D_), "o_proj")) {
                    return false;
                }
                if (lt[l][0]->dtype != lt[l][1]->dtype || lt[l][0]->dtype != lt[l][2]->dtype) {
                    set_err(err, "q/k/v_proj must use matching scale dtype"); return false;
                }
                if (!mxw_dtype_has_f16_scales(lt[l][0]->dtype) || !mxw_dtype_has_f16_scales(lt[l][3]->dtype)) {
                    has_f16_scales_ = false;
                }
                if (has_qk_norm_) {
                    if (!check_req(lt[l][9], 1u, (uint32_t)D_, MXW_DTYPE_FP32, "q_norm") ||
                        !check_req(lt[l][10], 1u, (uint32_t)D_, MXW_DTYPE_FP32, "k_norm")) {
                        return false;
                    }
                }
                if (has_attn_gate_) {
                    if (!check_req(lt[l][13], (uint32_t)nH_, (uint32_t)H_, MXW_DTYPE_FP32, "attn_gate_proj")) {
                        return false;
                    }
                }
            }
        }

        prefill_chunk_ = (cfg.prefill_chunk_size > 1)
                             ? (int)std::min<uint32_t>(cfg.prefill_chunk_size, (uint32_t)max_seq_)
                             : 0;
        if (num_swa_attn_ > 0) {
            if (swa_window_ <= 0) { set_err(err, "sliding_attention layer requires sliding_window > 0"); return false; }
            swa_ring_size_ = 512;
            while (swa_ring_size_ < swa_window_ + 4) swa_ring_size_ <<= 1;
            if (prefill_chunk_ > 0 && swa_window_ + prefill_chunk_ - 1 > swa_ring_size_) {
                const int max_c = swa_ring_size_ - swa_window_ + 1;
                prefill_chunk_ = (max_c >= 64) ? ((max_c / 64) * 64) : (max_c > 1 ? max_c : 0);
            }
        } else {
            swa_ring_size_ = 0;
        }

        // ---- single-arena sizing: weights + Full-KV + [Conv-State + SWA-KV + Snapshot] + activations ----
        const size_t payload = (size_t)(hdr_.total_file_size - hdr_.data_offset);
        auto A = [](size_t n) { return mxw_cuda::DeviceArena::align_up(n); };
        const bool is_i8 = (kv_dtype_ == KvCacheDtype::INT8);

        const size_t full_kv_slots = (size_t)num_full_attn_ * nKV_ * max_seq_;
        const size_t full_kv_q_per = full_kv_slots * D_ * (is_i8 ? sizeof(int8_t) : sizeof(float));
        const size_t full_kv_s_per = is_i8 ? (full_kv_slots * sizeof(float)) : 0;
        const size_t full_kv_arena = (num_full_attn_ > 0)
                                         ? (2 * A(full_kv_q_per) + (is_i8 ? 2 * A(full_kv_s_per) : 0))
                                         : 0;

        // Contiguous recurrent/SWA state region (so save/restore_state_snapshot is 1 D2D cudaMemcpyAsync)
        conv_state_bytes_ = (num_conv_ > 0) ? ((size_t)num_conv_ * conv_hist_ * H_ * sizeof(float)) : 0;
        const size_t swa_kv_slots = (size_t)num_swa_attn_ * nKV_ * swa_ring_size_;
        const size_t swa_kv_q_per = swa_kv_slots * D_ * (is_i8 ? sizeof(int8_t) : sizeof(float));
        const size_t swa_kv_s_per = is_i8 ? (swa_kv_slots * sizeof(float)) : 0;
        const size_t swa_kv_arena = (num_swa_attn_ > 0)
                                        ? (2 * A(swa_kv_q_per) + (is_i8 ? 2 * A(swa_kv_s_per) : 0))
                                        : 0;
        state_snapshot_bytes_ = (conv_state_bytes_ > 0 ? A(conv_state_bytes_) : 0) + swa_kv_arena;
        const size_t recurrent_arena = (state_snapshot_bytes_ > 0) ? (2 * A(state_snapshot_bytes_)) : 0;

        const size_t qkv_n  = (size_t)(nH_ + 2 * nKV_) * D_;
        const size_t act_n  = std::max<size_t>((size_t)I_, (num_conv_ > 0) ? (size_t)(3 * H_) : 0);
        const int    nblk   = (head_dt_ == MXW_DTYPE_Q8_SP_F16) ? mxw_cuda::lmhead_scratch_elems(V_)
                                                                : mxw_cuda::lmhead_num_blocks(V_);
        size_t prefill_act = 0;
        size_t p_attn_q = 0, p_attn_k = 0, p_attn_v = 0, p_attn_o = 0, p_mlp_g = 0;
        size_t p_conv_bcx = 0, p_conv_y = 0, p_slab_bytes = 0;
        if (prefill_chunk_ > 0) {
            const size_t C = (size_t)prefill_chunk_;
            p_attn_q = A(C * nH_ * D_ * sizeof(float));
            p_attn_k = A(C * nKV_ * D_ * sizeof(float));
            p_attn_v = A(C * nKV_ * D_ * sizeof(float));
            p_attn_o = A(C * nH_ * D_ * sizeof(float));
            p_mlp_g  = A(C * I_ * sizeof(float));
            const size_t p_mlp_u = A(std::min<size_t>(C, (size_t)32) * I_ * sizeof(float));
            p_conv_bcx = (num_conv_ > 0) ? A(C * 3 * H_ * sizeof(float)) : 0;
            p_conv_y   = (num_conv_ > 0) ? A(C * H_ * sizeof(float)) : 0;
            p_slab_bytes = std::max({p_attn_q + p_attn_k + p_attn_v + p_attn_o,
                                     p_mlp_g + p_mlp_u,
                                     p_conv_bcx + p_conv_y});
            prefill_act = (use_sandwich_ ? 3 : 2) * A(C * H_ * sizeof(float)) + p_slab_bytes +
                          (num_swa_attn_ > 0 ? 2 : 1) * A(C * D_ * sizeof(float)) +
                          A((size_t)max_seq_ * sizeof(uint32_t));
        }
        const size_t inv_freq_bytes = ((num_full_attn_ > 0 ? 1 : 0) + (num_swa_attn_ > 0 ? 1 : 0)) *
                                      A((size_t)(D_ / 2) * sizeof(double));
        can_verify_batch_ = (head_dt_ == MXW_DTYPE_Q8_SP_F16) && has_f16_scales_ &&
                            (prefill_chunk_ >= 4) &&
                            (!num_swa_attn_ || swa_ring_size_ >= swa_window_ + 4) &&
                            (H_ <= 4096) && ((size_t)4 * (size_t)H_ * sizeof(float) <= 32768u);
        const size_t part_n = (size_t)(can_verify_batch_ ? 4 : 1) * (size_t)nH_ * mxw_cuda::kAttnMaxSplits;
        size_t verify_act = 0;
        if (can_verify_batch_) {
            const size_t v_conv_ring = (num_conv_ > 0)
                                           ? A((size_t)num_conv_ * (size_t)(conv_hist_ + 4) * (size_t)H_ * sizeof(float))
                                           : 0;
            verify_act = v_conv_ring +
                         A((size_t)4 * (size_t)V_ * sizeof(float)) +
                         A((size_t)4 * (size_t)mxw_cuda::kLmHeadPlanarCands * sizeof(float)) +
                         A((size_t)4 * (size_t)mxw_cuda::kLmHeadPlanarCands * sizeof(int)) +
                         A((size_t)4 * (size_t)mxw_cuda::kLmHeadStage2Blocks * sizeof(float)) +
                         A((size_t)4 * (size_t)mxw_cuda::kLmHeadStage2Blocks * sizeof(int)) +
                         A(256) + A(256);
        }
        const size_t act = (use_sandwich_ ? 3 : 2) * A(H_ * 4) + A(qkv_n * 4) + A((size_t)nH_ * D_ * 4) +
                           (has_attn_gate_ ? A((size_t)4 * (size_t)nH_ * sizeof(float)) : 0) +
                           A(act_n * 4) + (num_swa_attn_ > 0 ? 2 : 1) * A(D_ * 4) + inv_freq_bytes +
                           A(part_n * D_ * 4) + A(part_n * 4) + A(part_n * 4) +
                           A((size_t)V_ * 4) + A(nblk * 4) + A(nblk * 4) + A(256) + A(256) +
                           A(sizeof(mxw_cuda::SampleScratch)) +
                           A((size_t)max_seq_ * sizeof(uint32_t)) + prefill_act + verify_act;
        const size_t total = A(payload) + full_kv_arena + recurrent_arena + act + 4096;
        CK(arena_.init(total), "cudaMalloc(arena)");   // <-- the single cudaMalloc

        char* wbase = static_cast<char*>(arena_.alloc(payload));
        kc_f32_ = vc_f32_ = nullptr;
        kc_i8_ = vc_i8_ = nullptr;
        kc_sc_ = vc_sc_ = nullptr;
        if (num_full_attn_ > 0) {
            if (is_i8) {
                kc_i8_ = static_cast<int8_t*>(arena_.alloc(full_kv_q_per));
                vc_i8_ = static_cast<int8_t*>(arena_.alloc(full_kv_q_per));
                kc_sc_ = static_cast<float*>(arena_.alloc(full_kv_s_per));
                vc_sc_ = static_cast<float*>(arena_.alloc(full_kv_s_per));
            } else {
                kc_f32_ = static_cast<float*>(arena_.alloc(full_kv_q_per));
                vc_f32_ = static_cast<float*>(arena_.alloc(full_kv_q_per));
            }
        }

        d_state_region_ = d_state_snap_ = nullptr;
        d_conv_state_ = nullptr;
        swa_kc_f32_ = swa_vc_f32_ = nullptr;
        swa_kc_i8_ = swa_vc_i8_ = nullptr;
        swa_kc_sc_ = swa_vc_sc_ = nullptr;
        if (state_snapshot_bytes_ > 0) {
            d_state_region_ = static_cast<char*>(arena_.alloc(state_snapshot_bytes_));
            d_state_snap_   = static_cast<char*>(arena_.alloc(state_snapshot_bytes_));
            if (d_state_region_) {
                size_t off = 0;
                if (conv_state_bytes_ > 0) {
                    d_conv_state_ = reinterpret_cast<float*>(d_state_region_ + off);
                    off += A(conv_state_bytes_);
                }
                if (num_swa_attn_ > 0) {
                    if (is_i8) {
                        swa_kc_i8_ = reinterpret_cast<int8_t*>(d_state_region_ + off); off += A(swa_kv_q_per);
                        swa_vc_i8_ = reinterpret_cast<int8_t*>(d_state_region_ + off); off += A(swa_kv_q_per);
                        swa_kc_sc_ = reinterpret_cast<float*>(d_state_region_ + off);  off += A(swa_kv_s_per);
                        swa_vc_sc_ = reinterpret_cast<float*>(d_state_region_ + off);  off += A(swa_kv_s_per);
                    } else {
                        swa_kc_f32_ = reinterpret_cast<float*>(d_state_region_ + off); off += A(swa_kv_q_per);
                        swa_vc_f32_ = reinterpret_cast<float*>(d_state_region_ + off); off += A(swa_kv_q_per);
                    }
                }
            }
        }

        const size_t before_act = arena_.used();
        d_x_ = arena_.alloc_n<float>(H_);
        d_xn_ = arena_.alloc_n<float>(H_);
        d_op_out_ = use_sandwich_ ? arena_.alloc_n<float>(H_) : nullptr;
        d_qkv_ = arena_.alloc_n<float>(qkv_n);
        d_attn_ = arena_.alloc_n<float>((size_t)nH_ * D_);
        d_gate_ = has_attn_gate_ ? arena_.alloc_n<float>((size_t)4 * (size_t)nH_) : nullptr;
        d_act_ = arena_.alloc_n<float>(act_n);
        d_cs_ = arena_.alloc_n<float>(D_);
        d_cs_local_ = (num_swa_attn_ > 0) ? arena_.alloc_n<float>(D_) : nullptr;
        d_inv_freq_global_ = (num_full_attn_ > 0) ? arena_.alloc_n<double>(D_ / 2) : nullptr;
        d_inv_freq_local_  = (num_swa_attn_ > 0)  ? arena_.alloc_n<double>(D_ / 2) : nullptr;
        d_part_o_ = arena_.alloc_n<float>(part_n * D_);
        d_part_m_ = arena_.alloc_n<float>(part_n);
        d_part_l_ = arena_.alloc_n<float>(part_n);
        d_logits_ = arena_.alloc_n<float>(V_);
        d_bval_ = arena_.alloc_n<float>(nblk);
        d_bidx_ = arena_.alloc_n<int>(nblk);
        d_argmax_ = arena_.alloc_n<int>(4);
        d_sample_ = arena_.alloc_n<int>(4);
        d_sample_scratch_ = arena_.alloc_n<mxw_cuda::SampleScratch>(1);
        d_pen_tokens_ = arena_.alloc_n<uint32_t>(max_seq_);
        d_px_ = d_pxn_ = d_pop_ = d_pq_ = d_pk_ = d_pv_ = d_pattn_ = nullptr;
        d_pgate_ = d_pup_ = d_pbcx_ = d_pconvy_ = d_pcs_ = d_pcs_local_ = nullptr;
        d_ptok_ = nullptr;
        bool prefill_ok = true;
        if (prefill_chunk_ > 0) {
            const size_t C = (size_t)prefill_chunk_;
            d_px_  = arena_.alloc_n<float>(C * H_);
            d_pxn_ = arena_.alloc_n<float>(C * H_);
            d_pop_ = use_sandwich_ ? arena_.alloc_n<float>(C * H_) : nullptr;
            char* p_slab = static_cast<char*>(arena_.alloc(p_slab_bytes));
            d_pcs_ = arena_.alloc_n<float>(C * D_);
            d_pcs_local_ = (num_swa_attn_ > 0) ? arena_.alloc_n<float>(C * D_) : nullptr;
            d_ptok_ = arena_.alloc_n<uint32_t>((size_t)max_seq_);
            if (!d_px_ || !d_pxn_ || (use_sandwich_ && !d_pop_) || !p_slab ||
                !d_pcs_ || (num_swa_attn_ > 0 && !d_pcs_local_) || !d_ptok_) {
                prefill_ok = false;
            } else {
                d_pq_     = reinterpret_cast<float*>(p_slab);
                d_pk_     = reinterpret_cast<float*>(p_slab + p_attn_q);
                d_pv_     = reinterpret_cast<float*>(p_slab + p_attn_q + p_attn_k);
                d_pattn_  = reinterpret_cast<float*>(p_slab + p_attn_q + p_attn_k + p_attn_v);
                d_pgate_  = reinterpret_cast<float*>(p_slab);
                d_pup_    = reinterpret_cast<float*>(p_slab + p_mlp_g);
                d_pbcx_   = reinterpret_cast<float*>(p_slab);
                d_pconvy_ = reinterpret_cast<float*>(p_slab + p_conv_bcx);
            }
        }
        d_verify_conv_ring_ = nullptr;
        d_vlogits_ = nullptr;
        d_vcand_val_ = nullptr;
        d_vcand_idx_ = nullptr;
        d_vs2_bval_ = nullptr;
        d_vs2_bidx_ = nullptr;
        d_vdone_cnt_ = nullptr;
        d_vsample_ = nullptr;
        bool verify_ok = true;
        if (can_verify_batch_) {
            if (num_conv_ > 0) {
                d_verify_conv_ring_ = arena_.alloc_n<float>((size_t)num_conv_ * (size_t)(conv_hist_ + 4) * (size_t)H_);
            }
            d_vlogits_   = arena_.alloc_n<float>((size_t)4 * (size_t)V_);
            d_vcand_val_ = arena_.alloc_n<float>((size_t)4 * (size_t)mxw_cuda::kLmHeadPlanarCands);
            d_vcand_idx_ = arena_.alloc_n<int>((size_t)4 * (size_t)mxw_cuda::kLmHeadPlanarCands);
            d_vs2_bval_  = arena_.alloc_n<float>((size_t)4 * (size_t)mxw_cuda::kLmHeadStage2Blocks);
            d_vs2_bidx_  = arena_.alloc_n<int>((size_t)4 * (size_t)mxw_cuda::kLmHeadStage2Blocks);
            d_vdone_cnt_ = arena_.alloc_n<int>(4);
            d_vsample_   = arena_.alloc_n<int>(4);
            if ((num_conv_ > 0 && !d_verify_conv_ring_) || !d_vlogits_ || !d_vcand_val_ || !d_vcand_idx_ ||
                !d_vs2_bval_ || !d_vs2_bidx_ || !d_vdone_cnt_ || !d_vsample_) {
                verify_ok = false;
            }
        }
        const bool full_kv_ok = (num_full_attn_ == 0) ||
                                (is_i8 ? (kc_i8_ && vc_i8_ && kc_sc_ && vc_sc_) : (kc_f32_ && vc_f32_));
        const bool rec_ok = (state_snapshot_bytes_ == 0) || (d_state_region_ && d_state_snap_);
        if (!wbase || !full_kv_ok || !rec_ok || !prefill_ok || !verify_ok || !d_x_ || !d_xn_ ||
            (use_sandwich_ && !d_op_out_) || !d_qkv_ || !d_attn_ || (has_attn_gate_ && !d_gate_) || !d_act_ || !d_cs_ ||
            (num_swa_attn_ > 0 && !d_cs_local_) ||
            (num_full_attn_ > 0 && !d_inv_freq_global_) ||
            (num_swa_attn_ > 0 && !d_inv_freq_local_) ||
            !d_part_o_ || !d_part_m_ || !d_part_l_ ||
            !d_logits_ || !d_bval_ || !d_bidx_ || !d_argmax_ || !d_sample_ || !d_sample_scratch_ || !d_pen_tokens_) {
            set_err(err, "arena overflow"); return false;
        }
        // Precompute FP64 RoPE inv_freq tables once on host (0 B spill in k_rope_table / k_rope_table_batched).
        if (num_full_attn_ > 0) {
            double inv_g[64];
            for (int j = 0; j < D_ / 2; ++j)
                inv_g[j] = std::pow((double)theta_global_, -2.0 * (double)j / (double)D_);
            CK(cudaMemcpy(d_inv_freq_global_, inv_g, (size_t)(D_ / 2) * sizeof(double), cudaMemcpyHostToDevice),
               "upload inv_freq_global");
        }
        if (num_swa_attn_ > 0) {
            double inv_l[64];
            for (int j = 0; j < D_ / 2; ++j)
                inv_l[j] = std::pow((double)theta_local_, -2.0 * (double)j / (double)D_);
            CK(cudaMemcpy(d_inv_freq_local_, inv_l, (size_t)(D_ / 2) * sizeof(double), cudaMemcpyHostToDevice),
               "upload inv_freq_local");
        }
        mem_.weights_bytes = payload;
        mem_.kv_cache_bytes = 2 * (full_kv_q_per + full_kv_s_per) +
                              2 * (swa_kv_q_per + swa_kv_s_per) +
                              conv_state_bytes_ + state_snapshot_bytes_;
        mem_.activations_bytes = arena_.used() - before_act;

        CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        if (state_snapshot_bytes_ > 0) {
            CK(cudaMemsetAsync(d_state_region_, 0, state_snapshot_bytes_, stream_), "zero recurrent state");
        }
        if (head_dt_ == MXW_DTYPE_Q8_SP_F16 && d_bidx_) {
            CK(cudaMemsetAsync(d_bidx_ + mxw_cuda::kLmHeadPlanarCands + mxw_cuda::kLmHeadStage2Blocks,
                               0, sizeof(int), stream_), "zero s2 done_cnt");
        }
        if (d_vdone_cnt_) {
            CK(cudaMemsetAsync(d_vdone_cnt_, 0, 4 * sizeof(int), stream_), "zero verify s2 done_cnt");
        }
        if (d_sample_scratch_) {
            CK(cudaMemsetAsync(d_sample_scratch_, 0, sizeof(mxw_cuda::SampleScratch), stream_), "zero sample scratch");
        }
        snapshot_valid_ = false;
        snapshot_history_len_ = 0;
        snapshot_sample_counter_ = 0;
        snapshot_last_seed_ = ~0ull;
        sample_counter_ = 0;
        last_seed_ = ~0ull;
        verify_pending_ = false;
        verify_B_ = 0;
        verify_pos_ = 0;
        verify_base_counter_ = 0;
        verify_was_stochastic_ = false;

        const size_t h_prefill_bytes = (prefill_chunk_ > 0) ? A((size_t)max_seq_ * sizeof(uint32_t)) : 0;
        const size_t h_pen_bytes = A((size_t)max_seq_ * sizeof(uint32_t));
        const size_t h_pin_bytes = 256 + h_prefill_bytes + h_pen_bytes;
        CK(cudaMallocHost(reinterpret_cast<void**>(&h_scalar_), h_pin_bytes), "cudaMallocHost(scalar+tokens+penalty)");
        h_tokens_ = (prefill_chunk_ > 0)
                        ? reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(h_scalar_) + 256)
                        : nullptr;
        h_pen_tokens_ = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(h_scalar_) + 256 + h_prefill_bytes);
        h_history_.assign((size_t)max_seq_, kInvalidToken);
        seen_stamp_.assign((size_t)V_, 0u);
        seen_epoch_ = 0;
        history_len_ = 0;
        pen_unique_count_ = 0;
        pen_synced_count_ = 0;
        pen_dirty_ = true;

        // ---- weight upload: file payload -> arena through 2 x 8 MiB pinned staging halves ----
        {
            mxw_cuda::PinnedStaging stg;
            CK(stg.init(), "cudaMallocHost(staging 16MiB)");
            struct EventGuard {
                cudaEvent_t ev[2] = {nullptr, nullptr};
                ~EventGuard() {
                    if (ev[0]) cudaEventDestroy(ev[0]);
                    if (ev[1]) cudaEventDestroy(ev[1]);
                }
            } eg;
            CK(cudaEventCreateWithFlags(&eg.ev[0], cudaEventDisableTiming), "event");
            CK(cudaEventCreateWithFlags(&eg.ev[1], cudaEventDisableTiming), "event");
            if (fseeko(f, (off_t)hdr_.data_offset, SEEK_SET) != 0) { set_err(err, "seek failed"); return false; }
            size_t done = 0; int h = 0; bool ok = true;
            while (done < payload) {
                const size_t n = std::min(mxw_cuda::PinnedStaging::kHalf, payload - done);
                if (cudaEventSynchronize(eg.ev[h]) != cudaSuccess) { ok = false; break; }  // half h free again
                if (std::fread(stg.half(h), 1, n, f) != n) { ok = false; break; }
                if (cudaMemcpyAsync(wbase + done, stg.half(h), n, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { ok = false; break; }
                if (cudaEventRecord(eg.ev[h], stream_) != cudaSuccess) { ok = false; break; }
                done += n; h ^= 1;
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) ok = false;
            if (!ok) { set_err(err, "weight upload failed"); return false; }
        }  // staging released here

        auto base = [&](const MxwTensorDesc* d) { return wbase + (d->data_offset - hdr_.data_offset); };
        auto scl  = [&](const MxwTensorDesc* d) -> const void* { return base(d) + d->scales_offset; };
        for (int l = 0; l < L_; ++l) {
            lw[l].in_norm   = reinterpret_cast<const float*>(base(lt[l][7]));
            lw[l].post_norm = reinterpret_cast<const float*>(base(lt[l][8]));
            for (int s = W_GATE; s <= W_DOWN; ++s) {
                lw[l].qs[s]     = reinterpret_cast<const uint32_t*>(base(lt[l][s]));
                lw[l].sc[s]     = scl(lt[l][s]);
                lw[l].sc_f16[s] = (mxw_dtype_has_f16_scales(lt[l][s]->dtype) != 0);
            }
            if (use_sandwich_) {
                lw[l].post_operator_norm = reinterpret_cast<const float*>(base(lt[l][11]));
                lw[l].post_ffn_norm      = reinterpret_cast<const float*>(base(lt[l][12]));
            }
            if (lw[l].layer_type == MXW_LAYER_CONV) {
                lw[l].conv_in_qs   = reinterpret_cast<const uint32_t*>(base(lt[l][14]));
                lw[l].conv_in_sc   = scl(lt[l][14]);
                lw[l].conv_in_f16  = (mxw_dtype_has_f16_scales(lt[l][14]->dtype) != 0);
                lw[l].conv_w       = reinterpret_cast<const float*>(base(lt[l][15]));
                lw[l].conv_out_qs  = reinterpret_cast<const uint32_t*>(base(lt[l][16]));
                lw[l].conv_out_sc  = scl(lt[l][16]);
                lw[l].conv_out_f16 = (mxw_dtype_has_f16_scales(lt[l][16]->dtype) != 0);
                if (lt[l][17]) lw[l].conv_bias = reinterpret_cast<const float*>(base(lt[l][17]));
            } else {
                for (int s = W_Q; s <= W_O; ++s) {
                    lw[l].qs[s]     = reinterpret_cast<const uint32_t*>(base(lt[l][s]));
                    lw[l].sc[s]     = scl(lt[l][s]);
                    lw[l].sc_f16[s] = (mxw_dtype_has_f16_scales(lt[l][s]->dtype) != 0);
                }
                if (lt[l][9])  lw[l].q_norm = reinterpret_cast<const float*>(base(lt[l][9]));
                if (lt[l][10]) lw[l].k_norm = reinterpret_cast<const float*>(base(lt[l][10]));
                if (lt[l][13]) lw[l].attn_gate_proj = reinterpret_cast<const float*>(base(lt[l][13]));
            }
        }
        layers_ = std::move(lw);
        embed_qs_ = base(embed); embed_sc_ = scl(embed);
        head_qs_ = base(lm_head); head_sc_ = scl(lm_head);
        final_norm_ = reinterpret_cast<const float*>(base(fnorm));
        loaded_ = true;
        pos_valid_ = 0;
        return true;
    }

    void reset_kv_cache() override {
        if (loaded_ && state_snapshot_bytes_ > 0 && d_state_region_) {
            (void)cudaMemsetAsync(d_state_region_, 0, state_snapshot_bytes_, stream_);
        }
        if (loaded_ && d_sample_scratch_) {
            (void)cudaMemsetAsync(d_sample_scratch_, 0, sizeof(mxw_cuda::SampleScratch), stream_);
        }
        snapshot_valid_ = false;
        snapshot_history_len_ = 0;
        snapshot_sample_counter_ = 0;
        snapshot_last_seed_ = ~0ull;
        verify_pending_ = false;
        verify_base_counter_ = 0;
        verify_was_stochastic_ = false;
        sample_counter_ = 0;
        last_seed_ = ~0ull;
        history_len_ = 0;
        pen_unique_count_ = 0;
        pen_synced_count_ = 0;
        pen_dirty_ = true;
    }

    bool save_state_snapshot() override {
        if (!loaded_) return false;
        if (verify_pending_) {
            std::fprintf(stderr, "save_state_snapshot: cannot snapshot while verify batch is pending\n");
            return false;
        }
        if (state_snapshot_bytes_ == 0) {
            snapshot_history_len_ = history_len_;
            snapshot_sample_counter_ = sample_counter_;
            snapshot_last_seed_ = last_seed_;
            snapshot_valid_ = true;
            return true;  // Qwen3 no-op for device state
        }
        if (cudaMemcpyAsync(d_state_snap_, d_state_region_, state_snapshot_bytes_,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            return false;
        }
        snapshot_history_len_ = history_len_;
        snapshot_sample_counter_ = sample_counter_;
        snapshot_last_seed_ = last_seed_;
        snapshot_valid_ = true;
        return true;
    }

    bool restore_state_snapshot() override {
        if (!loaded_) return false;
        if (state_snapshot_bytes_ == 0) {
            if (snapshot_valid_) {
                history_len_ = snapshot_history_len_;
                sample_counter_ = snapshot_sample_counter_;
                last_seed_ = snapshot_last_seed_;
                pen_dirty_ = true;
            }
            verify_pending_ = false;
            return true;  // Qwen3 no-op for device state
        }
        if (!snapshot_valid_) return false;
        if (cudaMemcpyAsync(d_state_region_, d_state_snap_, state_snapshot_bytes_,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            return false;
        }
        history_len_ = snapshot_history_len_;
        sample_counter_ = snapshot_sample_counter_;
        last_seed_ = snapshot_last_seed_;
        pen_dirty_ = true;
        verify_pending_ = false;
        return true;
    }

    const MxwHeader& model_config() const override { return hdr_; }
    EngineMemoryUsage memory_usage() const override { return mem_; }
    BackendKind backend_kind() const override { return BackendKind::CUDA; }

    bool forward_token(uint32_t token, uint32_t pos, bool compute_logits, std::string* err) override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (token >= (uint32_t)V_ || pos >= (uint32_t)max_seq_) { set_err(err, "token/pos out of range"); return false; }
        verify_pending_ = false;
        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const int len = (int)pos + 1;
        CK(K::embed_lookup(embed_dt_, embed_qs_, embed_sc_, (int)token, d_x_, H_, st, V_), "embed");
        if (num_full_attn_ > 0) {
            CK(K::rope_table((int)pos, d_inv_freq_global_, D_, d_cs_, st, rotary_pairs_global_), "rope_table_global");
        }
        if (num_swa_attn_ > 0) {
            CK(K::rope_table((int)pos, d_inv_freq_local_, D_, d_cs_local_, st, rotary_pairs_local_), "rope_table_local");
        }
        if (use_sandwich_) {
            CK(K::final_rms_norm(d_x_, layers_[0].in_norm, d_xn_, H_, eps_, st), "layer0_in_norm");
        }
        const size_t full_kv_layer_slots = (size_t)nKV_ * max_seq_;
        const size_t full_kv_layer       = full_kv_layer_slots * D_;
        const size_t swa_kv_layer_slots  = (size_t)nKV_ * swa_ring_size_;
        const size_t swa_kv_layer        = swa_kv_layer_slots * D_;
        const bool is_i8 = (kv_dtype_ == KvCacheDtype::INT8);

        auto call_gemv_q4 = [&](const uint32_t* qs, const void* sc, bool f16, const float* x, float* y, int M, int K) {
            return f16 ? K::gemv_q4_f32(qs, static_cast<const uint16_t*>(sc), x, y, M, K, st)
                       : K::gemv_q4_f32(qs, static_cast<const float*>(sc), x, y, M, K, st);
        };
        auto call_gemv_q4_resid = [&](const uint32_t* qs, const void* sc, bool f16, const float* x, const float* resid, float* out, int M, int K) {
            return f16 ? K::gemv_q4_resid(qs, static_cast<const uint16_t*>(sc), x, resid, out, M, K, st)
                       : K::gemv_q4_resid(qs, static_cast<const float*>(sc), x, resid, out, M, K, st);
        };

        for (int l = 0; l < L_; ++l) {
            const LayerW& w = layers_[l];
            if (w.layer_type == MXW_LAYER_CONV) {
                if (!use_sandwich_) {
                    CK(K::final_rms_norm(d_x_, w.in_norm, d_xn_, H_, eps_, st), "conv_in_norm");
                }
                CK(call_gemv_q4(w.conv_in_qs, w.conv_in_sc, w.conv_in_f16, d_xn_, d_act_, 3 * H_, H_), "conv_in_proj");
                float* cstate = d_conv_state_ + (size_t)w.conv_idx * conv_hist_ * H_;
                CK(K::short_conv1d_decode(d_act_, w.conv_w, w.conv_bias, cstate, d_xn_, H_, st), "short_conv1d_dec");
                if (w.post_operator_norm) {
                    CK(call_gemv_q4(w.conv_out_qs, w.conv_out_sc, w.conv_out_f16, d_xn_, d_op_out_, H_, H_), "conv_out_proj");
                    if (use_sandwich_) {
                        CK(K::sandwich_next_norm(d_x_, d_op_out_, w.post_operator_norm, w.post_norm, d_xn_, H_, eps_, st), "post_op_next_norm");
                    } else {
                        CK(K::rmsnorm_add_residual(d_x_, d_op_out_, w.post_operator_norm, 1, H_, eps_, st), "post_op_norm");
                    }
                } else {
                    CK(call_gemv_q4_resid(w.conv_out_qs, w.conv_out_sc, w.conv_out_f16, d_xn_, d_x_, d_x_, H_, H_), "conv_out_proj");
                }
            } else {
                const bool is_swa = (w.layer_type == MXW_LAYER_SLIDING_ATTENTION);
                const float* cs_ptr = is_swa ? d_cs_local_ : d_cs_;
                const int rot_pairs = is_swa ? rotary_pairs_local_ : rotary_pairs_global_;
                const int swa_win   = is_swa ? swa_window_ : 0;
                const int ring_sz   = is_swa ? swa_ring_size_ : 0;
                const int kv_cap    = is_swa ? swa_ring_size_ : max_seq_;

                const float* qkv_in   = use_sandwich_ ? d_xn_ : d_x_;
                const float* qkv_norm = use_sandwich_ ? nullptr : w.in_norm;
                const float* gate_w   = w.attn_gate_proj;
                float*       gate_out = gate_w ? d_gate_ : nullptr;
                const int    n_gate   = gate_w ? nH_ : 0;
                const uint32_t* qs3[3] = {w.qs[W_Q], w.qs[W_K], w.qs[W_V]};
                if (w.sc_f16[W_Q]) {
                    const uint16_t* sc3[3] = {static_cast<const uint16_t*>(w.sc[W_Q]),
                                              static_cast<const uint16_t*>(w.sc[W_K]),
                                              static_cast<const uint16_t*>(w.sc[W_V])};
                    CK(K::qkv_fused_q4(qs3, sc3, qkv_in, qkv_norm, d_qkv_, nH_ * D_, nKV_ * D_, H_, eps_, st,
                                       gate_w, gate_out, n_gate), "qkv_fused");
                } else {
                    const float* sc3[3] = {static_cast<const float*>(w.sc[W_Q]),
                                           static_cast<const float*>(w.sc[W_K]),
                                           static_cast<const float*>(w.sc[W_V])};
                    CK(K::qkv_fused_q4(qs3, sc3, qkv_in, qkv_norm, d_qkv_, nH_ * D_, nKV_ * D_, H_, eps_, st,
                                       gate_w, gate_out, n_gate), "qkv_fused");
                }

                if (is_i8) {
                    int8_t* kc   = is_swa ? (swa_kc_i8_ + w.kv_idx * swa_kv_layer)       : (kc_i8_ + w.kv_idx * full_kv_layer);
                    int8_t* vc   = is_swa ? (swa_vc_i8_ + w.kv_idx * swa_kv_layer)       : (vc_i8_ + w.kv_idx * full_kv_layer);
                    float*  kc_s = is_swa ? (swa_kc_sc_ + w.kv_idx * swa_kv_layer_slots) : (kc_sc_ + w.kv_idx * full_kv_layer_slots);
                    float*  vc_s = is_swa ? (swa_vc_sc_ + w.kv_idx * swa_kv_layer_slots) : (vc_sc_ + w.kv_idx * full_kv_layer_slots);
                    CK(K::qknorm_rope_kv_i8(d_qkv_, w.q_norm, w.k_norm, cs_ptr, kc, kc_s, vc, vc_s,
                                            (int)pos, kv_cap, nH_, nKV_, eps_, st, rot_pairs, ring_sz), "qknorm_rope_kv_i8");
                    CK(K::attention_decode_i8(d_qkv_, kc, kc_s, vc, vc_s, d_attn_,
                                              d_part_o_, d_part_m_, d_part_l_, len, kv_cap, nH_, nKV_, st,
                                              swa_win, ring_sz, gate_out), "attention_i8");
                } else {
                    float* kc = is_swa ? (swa_kc_f32_ + w.kv_idx * swa_kv_layer) : (kc_f32_ + w.kv_idx * full_kv_layer);
                    float* vc = is_swa ? (swa_vc_f32_ + w.kv_idx * swa_kv_layer) : (vc_f32_ + w.kv_idx * full_kv_layer);
                    CK(K::qknorm_rope_kv(d_qkv_, w.q_norm, w.k_norm, cs_ptr, kc, vc,
                                         (int)pos, kv_cap, nH_, nKV_, eps_, st, rot_pairs, ring_sz), "qknorm_rope_kv");
                    CK(K::attention_decode(d_qkv_, kc, vc, d_attn_,
                                           d_part_o_, d_part_m_, d_part_l_, len, kv_cap, nH_, nKV_, st,
                                           swa_win, ring_sz, gate_out), "attention");
                }
                if (w.post_operator_norm) {
                    CK(call_gemv_q4(w.qs[W_O], w.sc[W_O], w.sc_f16[W_O], d_attn_, d_op_out_, H_, nH_ * D_), "o_proj");
                    if (use_sandwich_) {
                        CK(K::sandwich_next_norm(d_x_, d_op_out_, w.post_operator_norm, w.post_norm, d_xn_, H_, eps_, st), "post_op_next_norm");
                    } else {
                        CK(K::rmsnorm_add_residual(d_x_, d_op_out_, w.post_operator_norm, 1, H_, eps_, st), "post_op_norm");
                    }
                } else {
                    CK(call_gemv_q4_resid(w.qs[W_O], w.sc[W_O], w.sc_f16[W_O], d_attn_, d_x_, d_x_, H_, nH_ * D_), "o_proj");
                }
            }

            // FFN (SwiGLU) + optional post_ffn_norm sandwich residual
            const float* ffn_in   = use_sandwich_ ? d_xn_ : d_x_;
            const float* ffn_norm = use_sandwich_ ? nullptr : w.post_norm;
            if (w.sc_f16[W_GATE]) {
                CK(K::gateup_swiglu_q4(w.qs[W_GATE], static_cast<const uint16_t*>(w.sc[W_GATE]),
                                       w.qs[W_UP], static_cast<const uint16_t*>(w.sc[W_UP]),
                                       ffn_in, ffn_norm, d_act_, I_, H_, eps_, st), "gateup");
            } else {
                CK(K::gateup_swiglu_q4(w.qs[W_GATE], static_cast<const float*>(w.sc[W_GATE]),
                                       w.qs[W_UP], static_cast<const float*>(w.sc[W_UP]),
                                       ffn_in, ffn_norm, d_act_, I_, H_, eps_, st), "gateup");
            }
            if (w.post_ffn_norm) {
                CK(call_gemv_q4(w.qs[W_DOWN], w.sc[W_DOWN], w.sc_f16[W_DOWN], d_act_, d_op_out_, H_, I_), "down_proj");
                const float* next_norm = (l + 1 < L_) ? layers_[l + 1].in_norm : (compute_logits ? final_norm_ : nullptr);
                if (use_sandwich_ && next_norm) {
                    CK(K::sandwich_next_norm(d_x_, d_op_out_, w.post_ffn_norm, next_norm, d_xn_, H_, eps_, st), "post_ffn_next_norm");
                } else {
                    CK(K::rmsnorm_add_residual(d_x_, d_op_out_, w.post_ffn_norm, 1, H_, eps_, st), "post_ffn_norm");
                }
            } else {
                CK(call_gemv_q4_resid(w.qs[W_DOWN], w.sc[W_DOWN], w.sc_f16[W_DOWN], d_act_, d_x_, d_x_, H_, I_), "down_proj");
            }
        }
        if (compute_logits) {
            if (!use_sandwich_) {
                CK(K::final_rms_norm(d_x_, final_norm_, d_xn_, H_, eps_, st), "final_rms_norm");
            }
            CK(K::lmhead_fused(head_dt_, head_qs_, head_sc_, d_xn_, d_logits_, d_bval_, d_bidx_, V_, H_, st, d_argmax_), "lm_head(F6)");
        }
        record_token(token, pos);
        return true;
    }

    // Chunked Prefill (Qwen3 + LFM3 Hybrid): batched Q4_S GEMM + Causal/SWA Attention + ShortConv; only last token runs lm_head.
    bool prefill(const uint32_t* tokens, size_t count, uint32_t start_pos, std::string* err) override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (count == 0) return true;
        if (!tokens) { set_err(err, "null tokens"); return false; }
        if ((size_t)start_pos + count > (size_t)max_seq_) { set_err(err, "pos out of range"); return false; }
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] >= (uint32_t)V_) { set_err(err, "token out of range"); return false; }
        }
        verify_pending_ = false;
        static constexpr int kPrefillMinChunk = 8;
        if (prefill_chunk_ < kPrefillMinChunk || count < (size_t)kPrefillMinChunk) {
            for (size_t i = 0; i < count; ++i)
                if (!forward_token(tokens[i], start_pos + (uint32_t)i, /*compute_logits=*/i + 1 == count, err)) return false;
            CK(cudaStreamSynchronize(stream_), "prefill fallback sync");
            return true;
        }

        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const size_t full_kv_layer_slots = (size_t)nKV_ * max_seq_;
        const size_t full_kv_layer       = full_kv_layer_slots * D_;
        const size_t swa_kv_layer_slots  = (size_t)nKV_ * swa_ring_size_;
        const size_t swa_kv_layer        = swa_kv_layer_slots * D_;
        const bool is_i8 = (kv_dtype_ == KvCacheDtype::INT8);

        auto call_gemm_q4 = [&](const uint32_t* qs, const void* sc, bool f16, const float* x, float* y,
                                const float* resid, int M, int N, int K) {
            return f16 ? K::gemm_q4_f32(qs, static_cast<const uint16_t*>(sc), x, y, resid, M, N, K, st)
                       : K::gemm_q4_f32(qs, static_cast<const float*>(sc), x, y, resid, M, N, K, st);
        };

        // Copy all prompt tokens to device once before the chunk loop so the GPU pipeline never stalls between chunks.
        std::memcpy(h_tokens_, tokens, count * sizeof(uint32_t));
        CK(cudaMemcpyAsync(d_ptok_, h_tokens_, count * sizeof(uint32_t), cudaMemcpyHostToDevice, st), "H2D tokens");

        for (size_t off = 0; off < count; ) {
            const int C = (int)std::min<size_t>(count - off, (size_t)prefill_chunk_);
            const uint32_t chunk_pos = start_pos + (uint32_t)off;
            const bool is_last = (off + (size_t)C == count);
            if (C < kPrefillMinChunk) {
                for (int i = 0; i < C; ++i) {
                    const bool compute_logits = is_last && (i + 1 == C);
                    if (!forward_token(tokens[off + (size_t)i], chunk_pos + (uint32_t)i, compute_logits, err)) return false;
                }
                off += (size_t)C;
                continue;
            }
            CK(K::embed_lookup_batched(embed_dt_, embed_qs_, embed_sc_, d_ptok_ + off, d_px_, C, H_, st, V_), "embed_batched");
            if (num_full_attn_ > 0) {
                CK(K::rope_table_batched((int)chunk_pos, C, d_inv_freq_global_, D_, d_pcs_, st, rotary_pairs_global_), "rope_batched_global");
            }
            if (num_swa_attn_ > 0) {
                CK(K::rope_table_batched((int)chunk_pos, C, d_inv_freq_local_, D_, d_pcs_local_, st, rotary_pairs_local_), "rope_batched_local");
            }

            bool fuse_sandwich = use_sandwich_ && (H_ <= 4096) && (L_ > 0);
            if (fuse_sandwich) {
                for (int l = 0; l < L_; ++l) {
                    if (!layers_[l].post_operator_norm || !layers_[l].post_ffn_norm) {
                        fuse_sandwich = false;
                        break;
                    }
                }
            }
            if (fuse_sandwich) {
                CK(K::rmsnorm_batched(d_px_, layers_[0].in_norm, d_pxn_, C, H_, eps_, st), "layer0_in_norm");
            }

            for (int l = 0; l < L_; ++l) {
                const LayerW& w = layers_[l];
                if (!fuse_sandwich) {
                    CK(K::rmsnorm_batched(d_px_, w.in_norm, d_pxn_, C, H_, eps_, st), "in_norm");
                }

                if (w.layer_type == MXW_LAYER_CONV) {
                    CK(call_gemm_q4(w.conv_in_qs, w.conv_in_sc, w.conv_in_f16, d_pxn_, d_pbcx_, nullptr, 3 * H_, C, H_), "conv_in_proj");
                    float* cstate = d_conv_state_ + (size_t)w.conv_idx * conv_hist_ * H_;
                    CK(K::short_conv1d_prefill(d_pbcx_, w.conv_w, w.conv_bias, cstate, d_pconvy_, C, H_, st), "short_conv1d_pre");
                    if (w.post_operator_norm) {
                        CK(call_gemm_q4(w.conv_out_qs, w.conv_out_sc, w.conv_out_f16, d_pconvy_, d_pop_, nullptr, H_, C, H_), "conv_out_proj");
                        if (fuse_sandwich) {
                            CK(K::sandwich_next_norm_batched(d_px_, d_pop_, w.post_operator_norm, w.post_norm, d_pxn_, C, H_, eps_, st), "post_op_next_norm");
                        } else {
                            CK(K::rmsnorm_add_residual(d_px_, d_pop_, w.post_operator_norm, C, H_, eps_, st), "post_op_norm");
                        }
                    } else {
                        CK(call_gemm_q4(w.conv_out_qs, w.conv_out_sc, w.conv_out_f16, d_pconvy_, d_px_, d_px_, H_, C, H_), "conv_out_proj");
                    }
                } else {
                    const bool is_swa = (w.layer_type == MXW_LAYER_SLIDING_ATTENTION);
                    const float* pcs    = is_swa ? d_pcs_local_ : d_pcs_;
                    const int rot_pairs = is_swa ? rotary_pairs_local_ : rotary_pairs_global_;
                    const int swa_win   = is_swa ? swa_window_ : 0;
                    const int ring_sz   = is_swa ? swa_ring_size_ : 0;
                    const int kv_cap    = is_swa ? swa_ring_size_ : max_seq_;

                    if (C > 32) {
                        if (w.sc_f16[W_Q]) {
                            CK(K::gemm_q4_qkv_f32(w.qs[W_Q], static_cast<const uint16_t*>(w.sc[W_Q]),
                                                  w.qs[W_K], static_cast<const uint16_t*>(w.sc[W_K]),
                                                  w.qs[W_V], static_cast<const uint16_t*>(w.sc[W_V]),
                                                  d_pxn_, d_pq_, d_pk_, d_pv_,
                                                  nH_ * D_, nKV_ * D_, nKV_ * D_, C, H_, st), "qkv_proj");
                        } else {
                            CK(K::gemm_q4_qkv_f32(w.qs[W_Q], static_cast<const float*>(w.sc[W_Q]),
                                                  w.qs[W_K], static_cast<const float*>(w.sc[W_K]),
                                                  w.qs[W_V], static_cast<const float*>(w.sc[W_V]),
                                                  d_pxn_, d_pq_, d_pk_, d_pv_,
                                                  nH_ * D_, nKV_ * D_, nKV_ * D_, C, H_, st), "qkv_proj");
                        }
                    } else {
                        CK(call_gemm_q4(w.qs[W_Q], w.sc[W_Q], w.sc_f16[W_Q], d_pxn_, d_pq_, nullptr, nH_ * D_, C, H_), "q_proj");
                        CK(call_gemm_q4(w.qs[W_K], w.sc[W_K], w.sc_f16[W_K], d_pxn_, d_pk_, nullptr, nKV_ * D_, C, H_), "k_proj");
                        CK(call_gemm_q4(w.qs[W_V], w.sc[W_V], w.sc_f16[W_V], d_pxn_, d_pv_, nullptr, nKV_ * D_, C, H_), "v_proj");
                    }
                    if (is_i8) {
                        int8_t* kc   = is_swa ? (swa_kc_i8_ + w.kv_idx * swa_kv_layer)       : (kc_i8_ + w.kv_idx * full_kv_layer);
                        int8_t* vc   = is_swa ? (swa_vc_i8_ + w.kv_idx * swa_kv_layer)       : (vc_i8_ + w.kv_idx * full_kv_layer);
                        float*  kc_s = is_swa ? (swa_kc_sc_ + w.kv_idx * swa_kv_layer_slots) : (kc_sc_ + w.kv_idx * full_kv_layer_slots);
                        float*  vc_s = is_swa ? (swa_vc_sc_ + w.kv_idx * swa_kv_layer_slots) : (vc_sc_ + w.kv_idx * full_kv_layer_slots);
                        CK(K::qknorm_rope_kv_batched_i8(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm, pcs,
                                                        kc, kc_s, vc, vc_s,
                                                        (int)chunk_pos, C, kv_cap, nH_, nKV_, eps_, st,
                                                        rot_pairs, ring_sz), "qknorm_kv_batched_i8");
                        CK(K::attention_prefill_i8(d_pq_, kc, kc_s, vc, vc_s, d_pattn_,
                                                   (int)chunk_pos, C, kv_cap, nH_, nKV_, st,
                                                   swa_win, ring_sz), "attn_prefill_i8");
                    } else {
                        float* kc = is_swa ? (swa_kc_f32_ + w.kv_idx * swa_kv_layer) : (kc_f32_ + w.kv_idx * full_kv_layer);
                        float* vc = is_swa ? (swa_vc_f32_ + w.kv_idx * swa_kv_layer) : (vc_f32_ + w.kv_idx * full_kv_layer);
                        CK(K::qknorm_rope_kv_batched(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm, pcs, kc, vc,
                                                     (int)chunk_pos, C, kv_cap, nH_, nKV_, eps_, st,
                                                     rot_pairs, ring_sz), "qknorm_kv_batched");
                        CK(K::attention_prefill(d_pq_, kc, vc, d_pattn_,
                                                (int)chunk_pos, C, kv_cap, nH_, nKV_, st,
                                                swa_win, ring_sz), "attn_prefill");
                    }
                    if (w.attn_gate_proj) {
                        // d_pxn_ still holds post-operator_norm x_norm!
                        CK(K::attn_gate_mul_prefill(w.attn_gate_proj, d_pxn_, d_pattn_, C, nH_, D_, H_, st), "attn_gate_pre");
                    }
                    if (w.post_operator_norm) {
                        CK(call_gemm_q4(w.qs[W_O], w.sc[W_O], w.sc_f16[W_O], d_pattn_, d_pop_, nullptr, H_, C, nH_ * D_), "o_proj");
                        if (fuse_sandwich) {
                            CK(K::sandwich_next_norm_batched(d_px_, d_pop_, w.post_operator_norm, w.post_norm, d_pxn_, C, H_, eps_, st), "post_op_next_norm");
                        } else {
                            CK(K::rmsnorm_add_residual(d_px_, d_pop_, w.post_operator_norm, C, H_, eps_, st), "post_op_norm");
                        }
                    } else {
                        CK(call_gemm_q4(w.qs[W_O], w.sc[W_O], w.sc_f16[W_O], d_pattn_, d_px_, d_px_, H_, C, nH_ * D_), "o_proj");
                    }
                }

                // FFN (SwiGLU) + optional post_ffn_norm sandwich residual
                if (!fuse_sandwich) {
                    CK(K::rmsnorm_batched(d_px_, w.post_norm, d_pxn_, C, H_, eps_, st), "post_norm");
                }
                if (C > 32) {
                    if (w.sc_f16[W_GATE]) {
                        CK(K::gemm_q4_gateup_swiglu_f32(w.qs[W_GATE], static_cast<const uint16_t*>(w.sc[W_GATE]),
                                                        w.qs[W_UP],   static_cast<const uint16_t*>(w.sc[W_UP]),
                                                        d_pxn_, d_pgate_, I_, C, H_, st), "gateup_swiglu");
                    } else {
                        CK(K::gemm_q4_gateup_swiglu_f32(w.qs[W_GATE], static_cast<const float*>(w.sc[W_GATE]),
                                                        w.qs[W_UP],   static_cast<const float*>(w.sc[W_UP]),
                                                        d_pxn_, d_pgate_, I_, C, H_, st), "gateup_swiglu");
                    }
                } else {
                    CK(call_gemm_q4(w.qs[W_GATE], w.sc[W_GATE], w.sc_f16[W_GATE], d_pxn_, d_pgate_, nullptr, I_, C, H_), "gate_proj");
                    CK(call_gemm_q4(w.qs[W_UP], w.sc[W_UP], w.sc_f16[W_UP], d_pxn_, d_pup_, nullptr, I_, C, H_), "up_proj");
                    CK(K::swiglu_batched(d_pgate_, d_pup_, C * I_, st), "swiglu");
                }
                if (w.post_ffn_norm) {
                    CK(call_gemm_q4(w.qs[W_DOWN], w.sc[W_DOWN], w.sc_f16[W_DOWN], d_pgate_, d_pop_, nullptr, H_, C, I_), "down_proj");
                    const float* next_norm = (l + 1 < L_) ? layers_[l + 1].in_norm : nullptr;
                    if (fuse_sandwich && next_norm) {
                        CK(K::sandwich_next_norm_batched(d_px_, d_pop_, w.post_ffn_norm, next_norm, d_pxn_, C, H_, eps_, st), "post_ffn_next_norm");
                    } else {
                        CK(K::rmsnorm_add_residual(d_px_, d_pop_, w.post_ffn_norm, C, H_, eps_, st), "post_ffn_norm");
                    }
                } else {
                    CK(call_gemm_q4(w.qs[W_DOWN], w.sc[W_DOWN], w.sc_f16[W_DOWN], d_pgate_, d_px_, d_px_, H_, C, I_), "down_proj");
                }
            }
            if (is_last) {
                const float* last_x = d_px_ + (size_t)(C - 1) * H_;
                CK(K::final_rms_norm(last_x, final_norm_, d_xn_, H_, eps_, st), "final_rms_norm");
                CK(K::lmhead_fused(head_dt_, head_qs_, head_sc_, d_xn_, d_logits_, d_bval_, d_bidx_, V_, H_, st, d_argmax_), "lm_head(F6)");
            }
            off += (size_t)C;
        }
        CK(cudaStreamSynchronize(st), "prefill sync");
        if (start_pos > (uint32_t)history_len_) {
            std::fill(h_history_.begin() + history_len_, h_history_.begin() + start_pos, kInvalidToken);
        }
        std::memcpy(h_history_.data() + start_pos, tokens, count * sizeof(uint32_t));
        history_len_ = (int)(start_pos + count);
        pen_dirty_ = true;
        return true;
    }

    uint32_t sample_next_token(const SamplingParams& p) override {
        if (!loaded_) return kInvalidToken;
        if (!std::isfinite(p.temperature) || p.temperature < 0.0f ||
            !std::isfinite(p.top_p) || p.top_p < 0.0f || p.top_p > 1.0f ||
            !(p.repetition_penalty > 0.0f) || !std::isfinite(p.repetition_penalty) ||
            !std::isfinite(p.presence_penalty))
            return kInvalidToken;
        namespace K = mxw_cuda;
        const bool penalties_active = (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f);
        const bool stochastic = (p.temperature > 0.f && p.top_k != 1);
        const bool use_cand_sample = (stochastic && p.top_k > 0u && p.top_k <= 64u &&
                                      head_dt_ == MXW_DTYPE_Q8_SP_F16);
        bool penalties_applied = false;
        if (penalties_active && history_len_ > 0) {
            if (pen_dirty_) {
                if (++seen_epoch_ == 0) {
                    std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0u);
                    seen_epoch_ = 1;
                }
                pen_unique_count_ = 0;
                for (int i = 0; i < history_len_; ++i) {
                    const uint32_t t = h_history_[i];
                    if (t < (uint32_t)V_ && seen_stamp_[t] != seen_epoch_) {
                        seen_stamp_[t] = seen_epoch_;
                        h_pen_tokens_[pen_unique_count_++] = t;
                    }
                }
                pen_synced_count_ = 0;
                pen_dirty_ = false;
            }
            if (pen_synced_count_ < pen_unique_count_) {
                const size_t diff = (size_t)(pen_unique_count_ - pen_synced_count_);
                if (cudaMemcpyAsync(d_pen_tokens_ + pen_synced_count_,
                                    h_pen_tokens_ + pen_synced_count_,
                                    diff * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return kInvalidToken;
                pen_synced_count_ = pen_unique_count_;
            }
            if (pen_unique_count_ > 0) {
                if (use_cand_sample) {
                    if (K::apply_penalties_candidates(d_bval_, d_bidx_, K::kLmHeadPlanarCands, K::kLmHeadPlanarCands,
                                                      1, d_pen_tokens_, pen_unique_count_, 0, 0, 0,
                                                      p.presence_penalty, p.repetition_penalty, stream_) != cudaSuccess)
                        return kInvalidToken;
                } else {
                    if (K::apply_penalties(d_logits_, V_, d_pen_tokens_, pen_unique_count_,
                                           p.presence_penalty, p.repetition_penalty, stream_) != cudaSuccess)
                        return kInvalidToken;
                }
                penalties_applied = true;
            }
        }
        int* src = d_argmax_;
        if (stochastic) {
            if (p.seed != last_seed_) { last_seed_ = p.seed; sample_counter_ = 0; }
            if (use_cand_sample) {
                if (K::sample_candidates(d_bval_, d_bidx_, K::kLmHeadPlanarCands, K::kLmHeadPlanarCands,
                                         V_, 1, p.temperature, (int)p.top_k, p.top_p,
                                         p.seed, sample_counter_++, d_sample_, stream_) != cudaSuccess)
                    return kInvalidToken;
            } else {
                if (K::sample_logits(d_logits_, V_, p.temperature, (int)p.top_k, p.top_p,
                                     p.seed, sample_counter_++, d_sample_, d_sample_scratch_, stream_) != cudaSuccess)
                    return kInvalidToken;
            }
            src = d_sample_;
        } else if (penalties_applied) {
            if (K::argmax_logits(d_logits_, V_, d_sample_, stream_) != cudaSuccess)
                return kInvalidToken;
            src = d_sample_;
        }
        // the only decode-path D2H transfer: 4 bytes
        if (cudaMemcpyAsync(h_scalar_, src, sizeof(int), cudaMemcpyDeviceToHost, stream_) != cudaSuccess) return kInvalidToken;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return kInvalidToken;
        const int tok = h_scalar_[0];
        if (tok < 0 || tok >= V_) return kInvalidToken;
        return (uint32_t)tok;
    }

    bool copy_logits(float* out, size_t n) const override {
        if (!loaded_ || n != (size_t)V_) return false;
        return cudaMemcpyAsync(out, d_logits_, n * sizeof(float), cudaMemcpyDeviceToHost, stream_) == cudaSuccess &&
               cudaStreamSynchronize(stream_) == cudaSuccess;
    }

    bool supports_verify_batch() const override {
        return loaded_ && can_verify_batch_;
    }

    bool forward_verify_sample(const uint32_t* tokens, int B, int pos,
                               const SamplingParams& sp,
                               const uint32_t* rep_history, int rep_len,
                               uint32_t* out_sampled, std::string* err) override {
        if (!supports_verify_batch()) { set_err(err, "verify batch not supported"); return false; }
        if (!tokens || !out_sampled) { set_err(err, "null tokens/out_sampled"); return false; }
        if (B < 2 || B > 4) { set_err(err, "verify B must be in {2, 3, 4}"); return false; }
        if (pos < 0 || pos + B > max_seq_) { set_err(err, "verify pos out of range"); return false; }
        if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f ||
            !std::isfinite(sp.top_p) || sp.top_p < 0.0f || sp.top_p > 1.0f ||
            !(sp.repetition_penalty > 0.0f) || !std::isfinite(sp.repetition_penalty) ||
            !std::isfinite(sp.presence_penalty)) {
            set_err(err, "invalid sampling parameters"); return false;
        }
        const bool penalties_active = (sp.presence_penalty != 0.0f || sp.repetition_penalty != 1.0f);
        const bool stochastic = (sp.temperature > 0.0f && sp.top_k != 1);
        const bool use_cand_sample = (stochastic && sp.top_k > 0u && sp.top_k <= 64u &&
                                      head_dt_ == MXW_DTYPE_Q8_SP_F16);
        const bool want_argmax = (!stochastic && !penalties_active);
        const bool write_logits = ((penalties_active || stochastic) && !use_cand_sample);

        bool ok = false;
        if (B == 2) ok = forward_verify_batch_impl<2>(tokens, pos, want_argmax, write_logits, /*mark_pending=*/true, err);
        else if (B == 3) ok = forward_verify_batch_impl<3>(tokens, pos, want_argmax, write_logits, /*mark_pending=*/true, err);
        else ok = forward_verify_batch_impl<4>(tokens, pos, want_argmax, write_logits, /*mark_pending=*/true, err);
        if (!ok) return false;

        namespace K = mxw_cuda;
        cudaStream_t st = stream_;

        if (penalties_active) {
            int base_n = 0;
            bool use_external = (rep_history != nullptr);
            if (use_external) {
                if (++seen_epoch_ == 0) {
                    std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0u);
                    seen_epoch_ = 1;
                }
                const int rlen = std::max(0, rep_len);
                for (int i = 0; i < rlen && base_n < max_seq_; ++i) {
                    const uint32_t t = rep_history[i];
                    if (t < (uint32_t)V_ && seen_stamp_[t] != seen_epoch_) {
                        seen_stamp_[t] = seen_epoch_;
                        h_pen_tokens_[base_n++] = t;
                    }
                }
                pen_dirty_ = true;
            } else {
                if (pen_dirty_ || history_len_ != pos) {
                    if (++seen_epoch_ == 0) {
                        std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0u);
                        seen_epoch_ = 1;
                    }
                    pen_unique_count_ = 0;
                    const int hlen = std::min(pos, history_len_);
                    for (int i = 0; i < hlen && pen_unique_count_ < max_seq_; ++i) {
                        const uint32_t t = h_history_[i];
                        if (t < (uint32_t)V_ && seen_stamp_[t] != seen_epoch_) {
                            seen_stamp_[t] = seen_epoch_;
                            h_pen_tokens_[pen_unique_count_++] = t;
                        }
                    }
                    pen_synced_count_ = 0;
                    pen_dirty_ = (history_len_ != pos);
                }
                base_n = pen_unique_count_;
            }

            // Append speculative tokens[0..B-1] without mutating seen_stamp_ so rollback stays clean.
            int total_n = base_n;
            int slot_n[4] = {0, 0, 0, 0};
            for (int b = 0; b < B; ++b) {
                const uint32_t t = tokens[b];
                bool seen = (seen_stamp_[t] == seen_epoch_);
                for (int j = 0; !seen && j < b; ++j) {
                    if (tokens[j] == t) seen = true;
                }
                if (!seen && total_n < max_seq_) {
                    h_pen_tokens_[total_n++] = t;
                }
                slot_n[b] = total_n;
            }

            if (use_external) {
                if (total_n > 0) {
                    CK(cudaMemcpyAsync(d_pen_tokens_, h_pen_tokens_, (size_t)total_n * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, st), "H2D verify pen");
                }
            } else {
                if (pen_synced_count_ < total_n) {
                    const size_t diff = (size_t)(total_n - pen_synced_count_);
                    CK(cudaMemcpyAsync(d_pen_tokens_ + pen_synced_count_,
                                       h_pen_tokens_ + pen_synced_count_,
                                       diff * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, st), "H2D verify pen");
                    pen_synced_count_ = std::min(base_n, total_n);
                }
            }
            if (use_cand_sample) {
                CK(K::apply_penalties_candidates(d_vcand_val_, d_vcand_idx_, K::kLmHeadPlanarCands,
                                                 K::kLmHeadPlanarCands, B, d_pen_tokens_,
                                                 slot_n[0], slot_n[1], slot_n[2], slot_n[3],
                                                 sp.presence_penalty, sp.repetition_penalty, st),
                   "verify apply_penalties_candidates");
            } else {
                for (int b = 0; b < B; ++b) {
                    if (slot_n[b] > 0) {
                        CK(K::apply_penalties(d_vlogits_ + (size_t)b * (size_t)V_, V_, d_pen_tokens_, slot_n[b],
                                              sp.presence_penalty, sp.repetition_penalty, st), "verify apply_penalties");
                    }
                }
            }
        }

        verify_was_stochastic_ = stochastic;
        if (stochastic) {
            if (sp.seed != last_seed_) { last_seed_ = sp.seed; sample_counter_ = 0; }
            verify_base_counter_ = sample_counter_;
            if (use_cand_sample) {
                CK(K::sample_candidates(d_vcand_val_, d_vcand_idx_, K::kLmHeadPlanarCands,
                                        K::kLmHeadPlanarCands, V_, B, sp.temperature, (int)sp.top_k, sp.top_p,
                                        sp.seed, verify_base_counter_, d_vsample_, st), "verify sample_candidates");
                sample_counter_ += (uint64_t)B;
            } else {
                for (int b = 0; b < B; ++b) {
                    CK(K::sample_logits(d_vlogits_ + (size_t)b * (size_t)V_, V_, sp.temperature, (int)sp.top_k, sp.top_p,
                                        sp.seed, sample_counter_++, d_vsample_ + b, d_sample_scratch_, st), "verify sample_logits");
                }
            }
        } else {
            verify_base_counter_ = sample_counter_;
            if (penalties_active) {
                for (int b = 0; b < B; ++b) {
                    CK(K::argmax_logits(d_vlogits_ + (size_t)b * (size_t)V_, V_, d_vsample_ + b, st), "verify argmax_logits");
                }
            }
        }

        // Single 8..16 byte D2H transfer for all B sampled token IDs.
        CK(cudaMemcpyAsync(h_scalar_, d_vsample_, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, st), "D2H verify sample");
        CK(cudaStreamSynchronize(st), "verify sync");
        for (int b = 0; b < B; ++b) {
            const int tok = h_scalar_[b];
            if (tok < 0 || tok >= V_) { set_err(err, "sampled token out of range"); return false; }
            out_sampled[b] = static_cast<uint32_t>(tok);
        }
        return true;
    }

    bool commit_verify(int n_commit, std::string* err, bool commit_sampled = true) override {
        if (!loaded_ || !can_verify_batch_) { set_err(err, "verify batch not supported"); return false; }
        if (!verify_pending_) { set_err(err, "no pending verify batch to commit"); return false; }
        if (n_commit < 1 || n_commit > verify_B_) { set_err(err, "n_commit out of range"); return false; }
        if (num_conv_ > 0) {
            CK(mxw_cuda::shortconv_commit(d_verify_conv_ring_, d_conv_state_,
                                          num_conv_, conv_hist_, conv_hist_ + 4,
                                          n_commit, H_, stream_), "shortconv_commit");
        }
        for (int i = 0; i < n_commit; ++i) {
            record_token(verify_tokens_[i], static_cast<uint32_t>(verify_pos_ + i));
        }
        sample_counter_ = verify_base_counter_ +
                          ((verify_was_stochastic_ && commit_sampled) ? static_cast<uint64_t>(n_commit) : 0ull);
        verify_pending_ = false;
        return true;
    }

    bool forward_verify_logits(const uint32_t* tokens, int B, int pos,
                               float* host_logits_out, std::string* err) override {
        if (!supports_verify_batch()) { set_err(err, "verify batch not supported"); return false; }
        if (!tokens || !host_logits_out) { set_err(err, "null tokens/host_logits_out"); return false; }
        if (B < 2 || B > 4) { set_err(err, "verify B must be in {2, 3, 4}"); return false; }
        if (pos < 0 || pos + B > max_seq_) { set_err(err, "verify pos out of range"); return false; }

        bool ok = false;
        if (B == 2) ok = forward_verify_batch_impl<2>(tokens, pos, false, /*write_logits=*/true, /*mark_pending=*/false, err);
        else if (B == 3) ok = forward_verify_batch_impl<3>(tokens, pos, false, /*write_logits=*/true, /*mark_pending=*/false, err);
        else ok = forward_verify_batch_impl<4>(tokens, pos, false, /*write_logits=*/true, /*mark_pending=*/false, err);
        if (!ok) return false;

        verify_pending_ = false;
        CK(cudaMemcpyAsync(host_logits_out, d_vlogits_, (size_t)B * (size_t)V_ * sizeof(float),
                           cudaMemcpyDeviceToHost, stream_), "D2H verify logits");
        CK(cudaStreamSynchronize(stream_), "verify logits sync");
        return true;
    }

private:
    template <int B>
    bool forward_verify_batch_impl(const uint32_t* tokens, int pos, bool want_argmax, bool write_logits,
                                   bool mark_pending, std::string* err) {
        for (int b = 0; b < B; ++b) {
            if (tokens[b] >= (uint32_t)V_) { set_err(err, "verify token out of range"); return false; }
        }
        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const size_t full_kv_layer_slots = (size_t)nKV_ * (size_t)max_seq_;
        const size_t full_kv_layer       = full_kv_layer_slots * (size_t)D_;
        const size_t swa_kv_layer_slots  = (size_t)nKV_ * (size_t)swa_ring_size_;
        const size_t swa_kv_layer        = swa_kv_layer_slots * (size_t)D_;
        const bool is_i8 = (kv_dtype_ == KvCacheDtype::INT8);

        auto call_gemv_multi = [&](const uint32_t* qs, const void* sc, bool f16,
                                   const float* x, float* y, int M, int K_dim) {
            return f16 ? K::gemv_q4_multi_f32(qs, static_cast<const uint16_t*>(sc), x, y, M, K_dim, B, st)
                       : K::gemv_q4_multi_f32(qs, static_cast<const float*>(sc), x, y, M, K_dim, B, st);
        };
        auto call_gemm_resid = [&](const uint32_t* qs, const void* sc, bool f16,
                                   const float* x, float* y, const float* resid, int M, int K_dim) {
            return f16 ? K::gemm_q4_f32(qs, static_cast<const uint16_t*>(sc), x, y, resid, M, B, K_dim, st)
                       : K::gemm_q4_f32(qs, static_cast<const float*>(sc), x, y, resid, M, B, K_dim, st);
        };

        const uint32_t t0 = tokens[0];
        const uint32_t t1 = (B > 1) ? tokens[1] : 0u;
        const uint32_t t2 = (B > 2) ? tokens[2] : 0u;
        const uint32_t t3 = (B > 3) ? tokens[3] : 0u;
        CK(K::embed_lookup_verify(embed_dt_, embed_qs_, embed_sc_, t0, t1, t2, t3, d_px_, B, H_, st, V_), "verify embed");
        if (num_full_attn_ > 0) {
            CK(K::rope_table_batched(pos, B, d_inv_freq_global_, D_, d_pcs_, st, rotary_pairs_global_), "verify rope_global");
        }
        if (num_swa_attn_ > 0) {
            CK(K::rope_table_batched(pos, B, d_inv_freq_local_, D_, d_pcs_local_, st, rotary_pairs_local_), "verify rope_local");
        }
        if (use_sandwich_) {
            CK(K::rmsnorm_batched(d_px_, layers_[0].in_norm, d_pxn_, B, H_, eps_, st), "verify layer0_in_norm");
        }

        for (int l = 0; l < L_; ++l) {
            const LayerW& w = layers_[l];
            if (!use_sandwich_) {
                CK(K::rmsnorm_batched(d_px_, w.in_norm, d_pxn_, B, H_, eps_, st), "verify in_norm");
            }
            if (w.layer_type == MXW_LAYER_CONV) {
                CK(call_gemv_multi(w.conv_in_qs, w.conv_in_sc, w.conv_in_f16, d_pxn_, d_pbcx_, 3 * H_, H_), "verify conv_in");
                const float* cstate = d_conv_state_ + (size_t)w.conv_idx * (size_t)conv_hist_ * (size_t)H_;
                float* cring = d_verify_conv_ring_ + (size_t)w.conv_idx * (size_t)(conv_hist_ + 4) * (size_t)H_;
                CK(K::shortconv_verify(d_pbcx_, w.conv_w, w.conv_bias, cstate, cring, d_pconvy_, B, H_, st), "verify shortconv");
                if (w.post_operator_norm) {
                    CK(call_gemv_multi(w.conv_out_qs, w.conv_out_sc, w.conv_out_f16, d_pconvy_, d_pop_, H_, H_), "verify conv_out");
                    if (use_sandwich_) {
                        CK(K::sandwich_next_norm_batched(d_px_, d_pop_, w.post_operator_norm, w.post_norm, d_pxn_, B, H_, eps_, st), "verify post_op_next");
                    } else {
                        CK(K::rmsnorm_add_residual(d_px_, d_pop_, w.post_operator_norm, B, H_, eps_, st), "verify post_op");
                    }
                } else {
                    CK(call_gemm_resid(w.conv_out_qs, w.conv_out_sc, w.conv_out_f16, d_pconvy_, d_px_, d_px_, H_, H_), "verify conv_out_resid");
                }
            } else {
                const bool is_swa   = (w.layer_type == MXW_LAYER_SLIDING_ATTENTION);
                const float* pcs    = is_swa ? d_pcs_local_ : d_pcs_;
                const int rot_pairs = is_swa ? rotary_pairs_local_ : rotary_pairs_global_;
                const int swa_win   = is_swa ? swa_window_ : 0;
                const int ring_sz   = is_swa ? swa_ring_size_ : 0;
                const int kv_cap    = is_swa ? swa_ring_size_ : max_seq_;

                const float* gate_w   = w.attn_gate_proj;
                float*       gate_out = gate_w ? d_gate_ : nullptr;
                const int    n_gate   = gate_w ? nH_ : 0;
                const uint32_t* qs3[3] = {w.qs[W_Q], w.qs[W_K], w.qs[W_V]};
                if (w.sc_f16[W_Q]) {
                    const uint16_t* sc3[3] = {static_cast<const uint16_t*>(w.sc[W_Q]),
                                              static_cast<const uint16_t*>(w.sc[W_K]),
                                              static_cast<const uint16_t*>(w.sc[W_V])};
                    CK(K::qkv_fused_q4_multi(qs3, sc3, d_pxn_, d_pq_, d_pk_, d_pv_, nH_ * D_, nKV_ * D_, H_, B, st,
                                             gate_w, gate_out, n_gate), "verify qkv_fused");
                } else {
                    const float* sc3[3] = {static_cast<const float*>(w.sc[W_Q]),
                                           static_cast<const float*>(w.sc[W_K]),
                                           static_cast<const float*>(w.sc[W_V])};
                    CK(K::qkv_fused_q4_multi(qs3, sc3, d_pxn_, d_pq_, d_pk_, d_pv_, nH_ * D_, nKV_ * D_, H_, B, st,
                                             gate_w, gate_out, n_gate), "verify qkv_fused");
                }

                if (is_i8) {
                    int8_t* kc   = is_swa ? (swa_kc_i8_ + w.kv_idx * swa_kv_layer)       : (kc_i8_ + w.kv_idx * full_kv_layer);
                    int8_t* vc   = is_swa ? (swa_vc_i8_ + w.kv_idx * swa_kv_layer)       : (vc_i8_ + w.kv_idx * full_kv_layer);
                    float*  kc_s = is_swa ? (swa_kc_sc_ + w.kv_idx * swa_kv_layer_slots) : (kc_sc_ + w.kv_idx * full_kv_layer_slots);
                    float*  vc_s = is_swa ? (swa_vc_sc_ + w.kv_idx * swa_kv_layer_slots) : (vc_sc_ + w.kv_idx * full_kv_layer_slots);
                    CK(K::qknorm_rope_kv_batched_i8(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm, pcs,
                                                    kc, kc_s, vc, vc_s,
                                                    pos, B, kv_cap, nH_, nKV_, eps_, st,
                                                    rot_pairs, ring_sz), "verify qknorm_kv_i8");
                    const int k_len_eff = (swa_win > 0) ? std::min(pos + B, swa_win + B - 1) : (pos + B);
                    if (nH_ == nKV_ * 4 && k_len_eff >= 96) {
                        CK(K::attention_verify_i8(d_pq_, kc, kc_s, vc, vc_s, d_pattn_,
                                                  d_part_o_, d_part_m_, d_part_l_,
                                                  pos, B, kv_cap, nH_, nKV_, st,
                                                  swa_win, ring_sz, gate_out), "verify attn_splitk_i8");
                    } else {
                        CK(K::attention_prefill_i8(d_pq_, kc, kc_s, vc, vc_s, d_pattn_,
                                                   pos, B, kv_cap, nH_, nKV_, st,
                                                   swa_win, ring_sz, gate_out), "verify attn_i8");
                    }
                } else {
                    float* kc = is_swa ? (swa_kc_f32_ + w.kv_idx * swa_kv_layer) : (kc_f32_ + w.kv_idx * full_kv_layer);
                    float* vc = is_swa ? (swa_vc_f32_ + w.kv_idx * swa_kv_layer) : (vc_f32_ + w.kv_idx * full_kv_layer);
                    CK(K::qknorm_rope_kv_batched(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm, pcs, kc, vc,
                                                 pos, B, kv_cap, nH_, nKV_, eps_, st,
                                                 rot_pairs, ring_sz), "verify qknorm_kv");
                    CK(K::attention_prefill(d_pq_, kc, vc, d_pattn_,
                                            pos, B, kv_cap, nH_, nKV_, st,
                                            swa_win, ring_sz, gate_out), "verify attn");
                }
                if (w.post_operator_norm) {
                    CK(call_gemv_multi(w.qs[W_O], w.sc[W_O], w.sc_f16[W_O], d_pattn_, d_pop_, H_, nH_ * D_), "verify o_proj");
                    if (use_sandwich_) {
                        CK(K::sandwich_next_norm_batched(d_px_, d_pop_, w.post_operator_norm, w.post_norm, d_pxn_, B, H_, eps_, st), "verify post_op_next");
                    } else {
                        CK(K::rmsnorm_add_residual(d_px_, d_pop_, w.post_operator_norm, B, H_, eps_, st), "verify post_op");
                    }
                } else {
                    CK(call_gemm_resid(w.qs[W_O], w.sc[W_O], w.sc_f16[W_O], d_pattn_, d_px_, d_px_, H_, nH_ * D_), "verify o_proj_resid");
                }
            }

            if (!use_sandwich_) {
                CK(K::rmsnorm_batched(d_px_, w.post_norm, d_pxn_, B, H_, eps_, st), "verify post_norm");
            }
            if (w.sc_f16[W_GATE]) {
                CK(K::gateup_swiglu_q4_multi(w.qs[W_GATE], static_cast<const uint16_t*>(w.sc[W_GATE]),
                                             w.qs[W_UP],   static_cast<const uint16_t*>(w.sc[W_UP]),
                                             d_pxn_, d_pgate_, I_, H_, B, st), "verify gateup");
            } else {
                CK(K::gateup_swiglu_q4_multi(w.qs[W_GATE], static_cast<const float*>(w.sc[W_GATE]),
                                             w.qs[W_UP],   static_cast<const float*>(w.sc[W_UP]),
                                             d_pxn_, d_pgate_, I_, H_, B, st), "verify gateup");
            }
            if (w.post_ffn_norm) {
                CK(call_gemv_multi(w.qs[W_DOWN], w.sc[W_DOWN], w.sc_f16[W_DOWN], d_pgate_, d_pop_, H_, I_), "verify down_proj");
                const float* next_norm = (l + 1 < L_) ? layers_[l + 1].in_norm : final_norm_;
                if (use_sandwich_) {
                    CK(K::sandwich_next_norm_batched(d_px_, d_pop_, w.post_ffn_norm, next_norm, d_pxn_, B, H_, eps_, st), "verify post_ffn_next");
                } else {
                    CK(K::rmsnorm_add_residual(d_px_, d_pop_, w.post_ffn_norm, B, H_, eps_, st), "verify post_ffn");
                }
            } else {
                CK(call_gemm_resid(w.qs[W_DOWN], w.sc[W_DOWN], w.sc_f16[W_DOWN], d_pgate_, d_px_, d_px_, H_, I_), "verify down_proj_resid");
            }
        }

        if (!use_sandwich_) {
            CK(K::rmsnorm_batched(d_px_, final_norm_, d_pxn_, B, H_, eps_, st), "verify final_norm");
        }
        const uint16_t* hsc = static_cast<const uint16_t*>(head_sc_);
        float* vlogits_ptr = write_logits ? d_vlogits_ : nullptr;
        CK(K::lmhead_planar_s1_multi(head_qs_, hsc, d_pxn_, vlogits_ptr, d_vcand_val_, d_vcand_idx_,
                                     V_, H_, B, st, d_vdone_cnt_, write_logits), "verify lmhead_s1");
        CK(K::lmhead_planar_s2_multi(head_qs_, hsc, d_pxn_, d_vcand_val_, d_vcand_idx_,
                                     vlogits_ptr, d_vs2_bval_, d_vs2_bidx_, d_vdone_cnt_,
                                     want_argmax ? d_vsample_ : nullptr,
                                     V_, H_, B, st), "verify lmhead_s2");

        if (mark_pending) {
            verify_B_ = B;
            verify_pos_ = pos;
            verify_pending_ = true;
            for (int b = 0; b < B; ++b) verify_tokens_[b] = tokens[b];
        } else {
            verify_pending_ = false;
        }
        return true;
    }

    void record_token(uint32_t token, uint32_t pos) {
        if (pos == (uint32_t)history_len_) {
            h_history_[pos] = token;
            history_len_ = (int)pos + 1;
            if (!pen_dirty_ && seen_stamp_[token] != seen_epoch_) {
                seen_stamp_[token] = seen_epoch_;
                h_pen_tokens_[pen_unique_count_++] = token;
            }
        } else {
            if (pos > (uint32_t)history_len_) {
                std::fill(h_history_.begin() + history_len_, h_history_.begin() + pos, kInvalidToken);
            }
            h_history_[pos] = token;
            history_len_ = (int)pos + 1;
            pen_dirty_ = true;
        }
    }

    MxwHeader hdr_{};
    EngineMemoryUsage mem_{};
    mxw_cuda::DeviceArena arena_;
    cudaStream_t stream_ = nullptr;
    int* h_scalar_ = nullptr;
    uint32_t* h_tokens_ = nullptr;
    uint32_t* h_pen_tokens_ = nullptr;
    bool loaded_ = false;
    bool is_lfm3_ = false;
    bool use_sandwich_ = false, has_attn_gate_ = false, has_qk_norm_ = false, has_conv_bias_ = false;
    bool has_f16_scales_ = false, can_verify_batch_ = false;
    bool verify_pending_ = false;
    int verify_B_ = 0, verify_pos_ = 0;
    uint32_t verify_tokens_[4] = {0, 0, 0, 0};
    KvCacheDtype kv_dtype_ = KvCacheDtype::INT8;
    int L_ = 0, H_ = 0, I_ = 0, nH_ = 0, nKV_ = 0, D_ = 0, V_ = 0, max_seq_ = 0, pos_valid_ = 0;
    int num_full_attn_ = 0, num_swa_attn_ = 0, num_conv_ = 0;
    int conv_k_ = 0, conv_hist_ = 0, swa_window_ = 0, swa_ring_size_ = 0;
    int rotary_pairs_global_ = 64, rotary_pairs_local_ = 64;
    int prefill_chunk_ = 0;
    int embed_dt_ = 0, head_dt_ = 0;
    float eps_ = 1e-6f, theta_global_ = 1e6f, theta_local_ = 1e6f;
    std::vector<LayerW> layers_;
    std::vector<uint32_t> h_history_;
    std::vector<uint32_t> seen_stamp_;
    uint32_t seen_epoch_ = 0;
    int history_len_ = 0;
    int pen_unique_count_ = 0;
    int pen_synced_count_ = 0;
    bool pen_dirty_ = true;
    bool snapshot_valid_ = false;
    int snapshot_history_len_ = 0;
    size_t conv_state_bytes_ = 0;
    size_t state_snapshot_bytes_ = 0;
    const void *embed_qs_ = nullptr, *head_qs_ = nullptr;
    const void *embed_sc_ = nullptr, *head_sc_ = nullptr;
    const float *final_norm_ = nullptr;
    float *kc_f32_ = nullptr, *vc_f32_ = nullptr, *kc_sc_ = nullptr, *vc_sc_ = nullptr;
    int8_t *kc_i8_ = nullptr, *vc_i8_ = nullptr;
    char *d_state_region_ = nullptr, *d_state_snap_ = nullptr;
    float *d_conv_state_ = nullptr;
    float *swa_kc_f32_ = nullptr, *swa_vc_f32_ = nullptr, *swa_kc_sc_ = nullptr, *swa_vc_sc_ = nullptr;
    int8_t *swa_kc_i8_ = nullptr, *swa_vc_i8_ = nullptr;
    float *d_x_ = nullptr, *d_xn_ = nullptr, *d_op_out_ = nullptr, *d_qkv_ = nullptr, *d_attn_ = nullptr,
          *d_gate_ = nullptr, *d_act_ = nullptr, *d_cs_ = nullptr, *d_cs_local_ = nullptr, *d_part_o_ = nullptr,
          *d_part_m_ = nullptr, *d_part_l_ = nullptr, *d_logits_ = nullptr, *d_bval_ = nullptr;
    double *d_inv_freq_global_ = nullptr, *d_inv_freq_local_ = nullptr;
    float *d_px_ = nullptr, *d_pxn_ = nullptr, *d_pop_ = nullptr, *d_pq_ = nullptr, *d_pk_ = nullptr,
          *d_pv_ = nullptr, *d_pattn_ = nullptr, *d_pgate_ = nullptr, *d_pup_ = nullptr,
          *d_pbcx_ = nullptr, *d_pconvy_ = nullptr, *d_pcs_ = nullptr, *d_pcs_local_ = nullptr;
    float *d_verify_conv_ring_ = nullptr, *d_vlogits_ = nullptr, *d_vcand_val_ = nullptr, *d_vs2_bval_ = nullptr;
    uint32_t *d_ptok_ = nullptr, *d_pen_tokens_ = nullptr;
    int *d_bidx_ = nullptr, *d_argmax_ = nullptr, *d_sample_ = nullptr;
    mxw_cuda::SampleScratch* d_sample_scratch_ = nullptr;
    int *d_vcand_idx_ = nullptr, *d_vs2_bidx_ = nullptr, *d_vdone_cnt_ = nullptr, *d_vsample_ = nullptr;
    uint64_t sample_counter_ = 0, last_seed_ = ~0ull;
    uint64_t snapshot_sample_counter_ = 0, snapshot_last_seed_ = ~0ull;
    uint64_t verify_base_counter_ = 0;
    bool verify_was_stochastic_ = false;
};

}  // namespace

std::unique_ptr<InferenceEngine> create_qwen35_cuda_engine();

namespace {

// Transparent proxy: dispatches .mxw v3 (Qwen3.5) to Qwen35CudaEngine without modifying v1/v2 CudaEngine.
class CudaEngineDispatch final : public InferenceEngine {
public:
    bool load(const std::string& mxw_path, const EngineConfig& cfg, std::string* err) override {
        impl_.reset();
        bool is_v3_qwen35 = false;
        if (FILE* f = std::fopen(mxw_path.c_str(), "rb")) {
            MxwHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, f) == 1 &&
                hdr.magic == MXW_MAGIC &&
                hdr.header_size == sizeof(MxwHeader) &&
                (hdr.arch_id == MXW_ARCH_QWEN3_5 || hdr.version == MXW_FORMAT_VERSION_V3)) {
                is_v3_qwen35 = true;
            }
            std::fclose(f);
        }
        impl_ = is_v3_qwen35 ? create_qwen35_cuda_engine() : std::make_unique<CudaEngine>();
        return impl_->load(mxw_path, cfg, err);
    }

    void reset_kv_cache() override { if (impl_) impl_->reset_kv_cache(); }
    bool save_state_snapshot() override { return impl_ ? impl_->save_state_snapshot() : false; }
    bool restore_state_snapshot() override { return impl_ ? impl_->restore_state_snapshot() : false; }
    bool export_session_state(uint32_t seq_len, std::vector<uint8_t>& out_blob, std::string* err) const override {
        return impl_ ? impl_->export_session_state(seq_len, out_blob, err) : false;
    }
    bool import_session_state(uint32_t seq_len, const uint8_t* blob, size_t blob_bytes, std::string* err) override {
        return impl_ ? impl_->import_session_state(seq_len, blob, blob_bytes, err) : false;
    }
    const MxwHeader& model_config() const override {
        static const MxwHeader kEmpty{};
        return impl_ ? impl_->model_config() : kEmpty;
    }
    EngineMemoryUsage memory_usage() const override {
        return impl_ ? impl_->memory_usage() : EngineMemoryUsage{};
    }
    BackendKind backend_kind() const override { return BackendKind::CUDA; }

    bool forward_token(uint32_t token_id, uint32_t pos, bool compute_logits, std::string* err) override {
        if (!impl_) { set_err(err, "engine not loaded"); return false; }
        return impl_->forward_token(token_id, pos, compute_logits, err);
    }
    uint32_t sample_next_token(const SamplingParams& params) override {
        return impl_ ? impl_->sample_next_token(params) : kInvalidToken;
    }
    bool prefill(const uint32_t* tokens, size_t count, uint32_t start_pos, std::string* err) override {
        if (!impl_) { set_err(err, "engine not loaded"); return false; }
        return impl_->prefill(tokens, count, start_pos, err);
    }
    bool copy_logits(float* out_logits, size_t vocab_size) const override {
        return impl_ ? impl_->copy_logits(out_logits, vocab_size) : false;
    }
    bool supports_verify_batch() const override {
        return impl_ ? impl_->supports_verify_batch() : false;
    }
    bool forward_verify_sample(const uint32_t* tokens, int B, int pos, const SamplingParams& sp,
                               const uint32_t* rep_history, int rep_len, uint32_t* out_sampled,
                               std::string* err) override {
        if (!impl_) { set_err(err, "engine not loaded"); return false; }
        return impl_->forward_verify_sample(tokens, B, pos, sp, rep_history, rep_len, out_sampled, err);
    }
    bool commit_verify(int n_commit, std::string* err, bool commit_sampled) override {
        if (!impl_) { set_err(err, "engine not loaded"); return false; }
        return impl_->commit_verify(n_commit, err, commit_sampled);
    }
    bool forward_verify_logits(const uint32_t* tokens, int B, int pos, float* host_logits_out,
                               std::string* err) override {
        if (!impl_) { set_err(err, "engine not loaded"); return false; }
        return impl_->forward_verify_logits(tokens, B, pos, host_logits_out, err);
    }
    int draft_tokens(uint32_t next_tok, int max_draft, int accept_streak,
                     uint32_t* out_drafts) override {
        if (!impl_) return 0;
        return impl_->draft_tokens(next_tok, max_draft, accept_streak, out_drafts);
    }

private:
    std::unique_ptr<InferenceEngine> impl_;
};

}  // namespace

std::unique_ptr<InferenceEngine> create_cuda_engine() { return std::make_unique<CudaEngineDispatch>(); }

}  // namespace mxw
