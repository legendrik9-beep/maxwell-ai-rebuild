// Maxwell-LLM CUDA engine (Phase 5C: Chunked Prefill Q4_S GEMM + FP32/INT8 KV + Split-K GQA 2:1).
// One cudaMalloc (DeviceArena) in load(); no allocation in forward_token()/prefill()/sample_next_token().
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
    const uint32_t* qs[7]  = {};   // q,k,v,o,gate,up,down
    const float*    sc[7]  = {};
    const float*    in_norm = nullptr;
    const float*    post_norm = nullptr;
    const float*    q_norm = nullptr;
    const float*    k_norm = nullptr;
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
        if (hdr_.arch_id == MXW_ARCH_LFM3) {
            set_err(err, "LFM3 CUDA backend not yet implemented"); return false;
        }
        if (hdr_.version != MXW_FORMAT_VERSION ||
            (hdr_.arch_id != MXW_ARCH_QWEN3 && hdr_.arch_id != 0u)) {
            set_err(err, "bad .mxw header"); return false;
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
        V_ = (int)hdr_.vocab_size; eps_ = hdr_.rms_norm_eps; theta_ = hdr_.rope_theta;
        max_seq_ = (int)cfg.max_seq_len;
        if (L_ <= 0 || H_ <= 0 || I_ <= 0 || nH_ <= 0 || nKV_ <= 0 || V_ <= 0 || max_seq_ <= 0 ||
            max_seq_ > (int)hdr_.max_position_embeddings ||
            D_ != 128 || nH_ % nKV_ || H_ % 128 || I_ % 128 || (nH_ * D_) % 128 || (nKV_ * D_) % 2 ||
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
            } else if (d.dtype == MXW_DTYPE_Q4_S) {
                if ((d.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                    set_err(err, "Q4_S tensor cols not divisible by 32"); return false;
                }
                const uint64_t nb = elems / MXW_Q4_BLOCK_SIZE;
                const uint64_t qs_b = mxw_q4s_qs_bytes(nb);
                const uint64_t sc_b = mxw_q4s_scales_bytes(nb);
                if (d.num_blocks != nb || d.scales_offset != qs_b || d.data_bytes != qs_b + sc_b) {
                    set_err(err, "invalid Q4_S tensor metadata"); return false;
                }
            } else if (d.dtype == MXW_DTYPE_Q8_S) {
                if ((d.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                    set_err(err, "Q8_S tensor cols not divisible by 32"); return false;
                }
                const uint64_t nb = elems / MXW_Q4_BLOCK_SIZE;
                const uint64_t qs_b = mxw_q8s_qs_bytes(nb);
                const uint64_t sc_b = mxw_q8s_scales_bytes(nb);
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

        // ---- map tensors ----
        std::vector<LayerW> lw(L_);
        const MxwTensorDesc *embed = nullptr, *lm_head = nullptr, *fnorm = nullptr;
        std::vector<std::vector<const MxwTensorDesc*>> lt(L_, std::vector<const MxwTensorDesc*>(11, nullptr));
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
                case MXW_TENSOR_Q_PROJ: s = 0; break;  case MXW_TENSOR_K_PROJ: s = 1; break;
                case MXW_TENSOR_V_PROJ: s = 2; break;  case MXW_TENSOR_O_PROJ: s = 3; break;
                case MXW_TENSOR_GATE_PROJ: s = 4; break; case MXW_TENSOR_UP_PROJ: s = 5; break;
                case MXW_TENSOR_DOWN_PROJ: s = 6; break;
                case MXW_TENSOR_INPUT_NORM: s = 7; break; case MXW_TENSOR_POST_ATTN_NORM: s = 8; break;
                case MXW_TENSOR_Q_NORM: s = 9; break;   case MXW_TENSOR_K_NORM: s = 10; break;
                default: set_err(err, "unknown layer tensor role"); return false;
            }
            if (lt[d.layer_idx][s]) { set_err(err, "duplicate layer tensor"); return false; }
            lt[d.layer_idx][s] = &d;
        }
        if (!lm_head) lm_head = embed;   // tied
        if (!embed || !fnorm || !lm_head) { set_err(err, "missing global tensors"); return false; }

        auto check_shape = [&](const MxwTensorDesc* d, uint32_t exp_r, uint32_t exp_c, const char* name) -> bool {
            if (d->rows != exp_r || d->cols != exp_c) {
                set_err(err, std::string("shape mismatch for tensor: ") + name); return false;
            }
            return true;
        };
        if (!check_shape(embed, (uint32_t)V_, (uint32_t)H_, "embed_tokens") ||
            !check_shape(lm_head, (uint32_t)V_, (uint32_t)H_, "lm_head") ||
            !check_shape(fnorm, 1u, (uint32_t)H_, "final_norm")) {
            return false;
        }

        const uint32_t exp_r[11] = {
            (uint32_t)(nH_ * D_), (uint32_t)(nKV_ * D_), (uint32_t)(nKV_ * D_), (uint32_t)H_,
            (uint32_t)I_, (uint32_t)I_, (uint32_t)H_,
            1u, 1u, 1u, 1u
        };
        const uint32_t exp_c[11] = {
            (uint32_t)H_, (uint32_t)H_, (uint32_t)H_, (uint32_t)(nH_ * D_),
            (uint32_t)H_, (uint32_t)H_, (uint32_t)I_,
            (uint32_t)H_, (uint32_t)H_, (uint32_t)D_, (uint32_t)D_
        };
        const char* slot_names[11] = {
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            "input_norm", "post_attn_norm", "q_norm", "k_norm"
        };
        for (int l = 0; l < L_; ++l)
            for (int s = 0; s < 11; ++s) {
                const MxwTensorDesc* d = lt[l][s];
                if (!d) { set_err(err, "missing layer tensor"); return false; }
                if (!check_shape(d, exp_r[s], exp_c[s], slot_names[s])) return false;
                if (s < 7 && d->dtype != MXW_DTYPE_Q4_S) { set_err(err, "CUDA engine: layer linears must be Q4_S"); return false; }
                if (s >= 7 && d->dtype != MXW_DTYPE_FP32) { set_err(err, "CUDA engine: norms must be FP32"); return false; }
            }
        for (auto* d : {embed, lm_head})
            if (d->dtype != MXW_DTYPE_Q4_S && d->dtype != MXW_DTYPE_Q8_S) { set_err(err, "embed/lm_head must be Q4_S or Q8_S"); return false; }
        if (fnorm->dtype != MXW_DTYPE_FP32) { set_err(err, "final norm must be FP32"); return false; }
        embed_dt_ = (int)embed->dtype; head_dt_ = (int)lm_head->dtype;

        // ---- arena sizing: weights payload + KV (FP32 or INT8) + activations ----
        const size_t payload = (size_t)(hdr_.total_file_size - hdr_.data_offset);
        auto A = [](size_t n) { return mxw_cuda::DeviceArena::align_up(n); };
        const bool is_i8 = (kv_dtype_ == KvCacheDtype::INT8);
        const size_t kv_slots = (size_t)L_ * nKV_ * max_seq_;
        const size_t kv_q_per = kv_slots * D_ * (is_i8 ? sizeof(int8_t) : sizeof(float));
        const size_t kv_s_per = is_i8 ? (kv_slots * sizeof(float)) : 0;
        const size_t kv_arena = 2 * A(kv_q_per) + (is_i8 ? 2 * A(kv_s_per) : 0);
        const size_t qkv_n = (size_t)(nH_ + 2 * nKV_) * D_;
        const int    nblk  = mxw_cuda::lmhead_num_blocks(V_);
        const size_t part_n = (size_t)nH_ * mxw_cuda::kAttnMaxSplits;
        prefill_chunk_ = (cfg.prefill_chunk_size > 1) ? (int)std::min<uint32_t>(cfg.prefill_chunk_size, (uint32_t)max_seq_) : 0;
        size_t prefill_act = 0;
        size_t p_attn_q = 0, p_attn_k = 0, p_attn_v = 0, p_attn_o = 0, p_mlp_g = 0, p_slab_bytes = 0;
        if (prefill_chunk_ > 0) {
            const size_t C = (size_t)prefill_chunk_;
            p_attn_q = A(C * nH_ * D_ * sizeof(float));
            p_attn_k = A(C * nKV_ * D_ * sizeof(float));
            p_attn_v = A(C * nKV_ * D_ * sizeof(float));
            p_attn_o = A(C * nH_ * D_ * sizeof(float));
            p_mlp_g  = A(C * I_ * sizeof(float));
            p_slab_bytes = std::max(p_attn_q + p_attn_k + p_attn_v + p_attn_o, 2 * p_mlp_g);
            prefill_act = 2 * A(C * H_ * sizeof(float)) + p_slab_bytes +
                          A(C * D_ * sizeof(float)) + A(C * sizeof(uint32_t));
        }
        const size_t act = A(H_ * 4) + A(H_ * 4) + A(qkv_n * 4) + A((size_t)nH_ * D_ * 4) + A((size_t)I_ * 4) + A(D_ * 4) +
                           A(part_n * D_ * 4) + A(part_n * 4) + A(part_n * 4) +
                           A((size_t)V_ * 4) + A(nblk * 4) + A(nblk * 4) + A(256) + A(256) +
                           A((size_t)max_seq_ * sizeof(uint32_t)) + prefill_act;
        const size_t total = A(payload) + kv_arena + act + 4096;
        CK(arena_.init(total), "cudaMalloc(arena)");   // <-- the single cudaMalloc

        char* wbase = static_cast<char*>(arena_.alloc(payload));
        kc_f32_ = vc_f32_ = nullptr;
        kc_i8_ = vc_i8_ = nullptr;
        kc_sc_ = vc_sc_ = nullptr;
        if (is_i8) {
            kc_i8_ = static_cast<int8_t*>(arena_.alloc(kv_q_per));
            vc_i8_ = static_cast<int8_t*>(arena_.alloc(kv_q_per));
            kc_sc_ = static_cast<float*>(arena_.alloc(kv_s_per));
            vc_sc_ = static_cast<float*>(arena_.alloc(kv_s_per));
        } else {
            kc_f32_ = static_cast<float*>(arena_.alloc(kv_q_per));
            vc_f32_ = static_cast<float*>(arena_.alloc(kv_q_per));
        }
        const size_t before_act = arena_.used();
        d_x_ = arena_.alloc_n<float>(H_);
        d_xn_ = arena_.alloc_n<float>(H_);
        d_qkv_ = arena_.alloc_n<float>(qkv_n);
        d_attn_ = arena_.alloc_n<float>((size_t)nH_ * D_);
        d_act_ = arena_.alloc_n<float>(I_);
        d_cs_ = arena_.alloc_n<float>(D_);
        d_part_o_ = arena_.alloc_n<float>(part_n * D_);
        d_part_m_ = arena_.alloc_n<float>(part_n);
        d_part_l_ = arena_.alloc_n<float>(part_n);
        d_logits_ = arena_.alloc_n<float>(V_);
        d_bval_ = arena_.alloc_n<float>(nblk);
        d_bidx_ = arena_.alloc_n<int>(nblk);
        d_argmax_ = arena_.alloc_n<int>(4);
        d_sample_ = arena_.alloc_n<int>(4);
        d_pen_tokens_ = arena_.alloc_n<uint32_t>(max_seq_);
        d_px_ = d_pxn_ = d_pq_ = d_pk_ = d_pv_ = d_pattn_ = d_pgate_ = d_pup_ = d_pcs_ = nullptr;
        d_ptok_ = nullptr;
        bool prefill_ok = true;
        if (prefill_chunk_ > 0) {
            const size_t C = (size_t)prefill_chunk_;
            d_px_  = arena_.alloc_n<float>(C * H_);
            d_pxn_ = arena_.alloc_n<float>(C * H_);
            char* p_slab = static_cast<char*>(arena_.alloc(p_slab_bytes));
            d_pcs_ = arena_.alloc_n<float>(C * D_);
            d_ptok_ = arena_.alloc_n<uint32_t>(C);
            if (!d_px_ || !d_pxn_ || !p_slab || !d_pcs_ || !d_ptok_) {
                prefill_ok = false;
            } else {
                d_pq_    = reinterpret_cast<float*>(p_slab);
                d_pk_    = reinterpret_cast<float*>(p_slab + p_attn_q);
                d_pv_    = reinterpret_cast<float*>(p_slab + p_attn_q + p_attn_k);
                d_pattn_ = reinterpret_cast<float*>(p_slab + p_attn_q + p_attn_k + p_attn_v);
                d_pgate_ = reinterpret_cast<float*>(p_slab);
                d_pup_   = reinterpret_cast<float*>(p_slab + p_mlp_g);
            }
        }
        const bool kv_ok = is_i8 ? (kc_i8_ && vc_i8_ && kc_sc_ && vc_sc_) : (kc_f32_ && vc_f32_);
        if (!wbase || !kv_ok || !prefill_ok || !d_x_ || !d_xn_ || !d_qkv_ || !d_attn_ || !d_act_ || !d_cs_ ||
            !d_part_o_ || !d_part_m_ || !d_part_l_ || !d_logits_ || !d_bval_ ||
            !d_bidx_ || !d_argmax_ || !d_sample_ || !d_pen_tokens_) { set_err(err, "arena overflow"); return false; }
        mem_.weights_bytes = payload;
        mem_.kv_cache_bytes = 2 * (kv_q_per + kv_s_per);
        mem_.activations_bytes = arena_.used() - before_act;

        CK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        const size_t h_prefill_bytes = (prefill_chunk_ > 0) ? A((size_t)prefill_chunk_ * sizeof(uint32_t)) : 0;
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
        auto scl  = [&](const MxwTensorDesc* d) { return reinterpret_cast<const float*>(base(d) + d->scales_offset); };
        for (int l = 0; l < L_; ++l) {
            for (int s = 0; s < 7; ++s) { lw[l].qs[s] = reinterpret_cast<const uint32_t*>(base(lt[l][s])); lw[l].sc[s] = scl(lt[l][s]); }
            lw[l].in_norm = reinterpret_cast<const float*>(base(lt[l][7]));
            lw[l].post_norm = reinterpret_cast<const float*>(base(lt[l][8]));
            lw[l].q_norm = reinterpret_cast<const float*>(base(lt[l][9]));
            lw[l].k_norm = reinterpret_cast<const float*>(base(lt[l][10]));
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
        sample_counter_ = 0;
        history_len_ = 0;
        pen_unique_count_ = 0;
        pen_synced_count_ = 0;
        pen_dirty_ = true;
    }   // KV is position-indexed; nothing to clear

    const MxwHeader& model_config() const override { return hdr_; }
    EngineMemoryUsage memory_usage() const override { return mem_; }
    BackendKind backend_kind() const override { return BackendKind::CUDA; }

    bool forward_token(uint32_t token, uint32_t pos, bool compute_logits, std::string* err) override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (token >= (uint32_t)V_ || pos >= (uint32_t)max_seq_) { set_err(err, "token/pos out of range"); return false; }
        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const int len = (int)pos + 1;
        CK(K::embed_lookup(embed_dt_, embed_qs_, embed_sc_, (int)token, d_x_, H_, st), "embed");
        CK(K::rope_table((int)pos, theta_, D_, d_cs_, st), "rope_table");
        const size_t kv_layer_slots = (size_t)nKV_ * max_seq_;
        const size_t kv_layer = kv_layer_slots * D_;
        const bool is_i8 = (kv_dtype_ == KvCacheDtype::INT8);
        for (int l = 0; l < L_; ++l) {
            const LayerW& w = layers_[l];
            const uint32_t* qs3[3] = {w.qs[W_Q], w.qs[W_K], w.qs[W_V]};
            const float* sc3[3] = {w.sc[W_Q], w.sc[W_K], w.sc[W_V]};
            CK(K::qkv_fused_q4(qs3, sc3, d_x_, w.in_norm, d_qkv_, nH_ * D_, nKV_ * D_, H_, eps_, st), "qkv_fused");
            if (is_i8) {
                CK(K::qknorm_rope_kv_i8(d_qkv_, w.q_norm, w.k_norm, d_cs_,
                                        kc_i8_ + l * kv_layer, kc_sc_ + l * kv_layer_slots,
                                        vc_i8_ + l * kv_layer, vc_sc_ + l * kv_layer_slots,
                                        (int)pos, max_seq_, nH_, nKV_, eps_, st), "qknorm_rope_kv_i8");
                CK(K::attention_decode_i8(d_qkv_, kc_i8_ + l * kv_layer, kc_sc_ + l * kv_layer_slots,
                                          vc_i8_ + l * kv_layer, vc_sc_ + l * kv_layer_slots,
                                          d_attn_, d_part_o_, d_part_m_, d_part_l_, len, max_seq_, nH_, nKV_, st), "attention_i8");
            } else {
                CK(K::qknorm_rope_kv(d_qkv_, w.q_norm, w.k_norm, d_cs_, kc_f32_ + l * kv_layer, vc_f32_ + l * kv_layer,
                                     (int)pos, max_seq_, nH_, nKV_, eps_, st), "qknorm_rope_kv");
                CK(K::attention_decode(d_qkv_, kc_f32_ + l * kv_layer, vc_f32_ + l * kv_layer,
                                       d_attn_, d_part_o_, d_part_m_, d_part_l_, len, max_seq_, nH_, nKV_, st), "attention");
            }
            CK(K::gemv_q4_resid(w.qs[W_O], w.sc[W_O], d_attn_, d_x_, d_x_, H_, nH_ * D_, st), "o_proj");
            CK(K::gateup_swiglu_q4(w.qs[W_GATE], w.sc[W_GATE], w.qs[W_UP], w.sc[W_UP], d_x_, w.post_norm, d_act_, I_, H_, eps_, st), "gateup");
            CK(K::gemv_q4_resid(w.qs[W_DOWN], w.sc[W_DOWN], d_act_, d_x_, d_x_, H_, I_, st), "down_proj");
        }
        if (compute_logits) {
            CK(K::final_rms_norm(d_x_, final_norm_, d_xn_, H_, eps_, st), "final_rms_norm");
            CK(K::lmhead_fused(head_dt_, head_qs_, head_sc_, d_xn_, d_logits_, d_bval_, d_bidx_, V_, H_, st), "lm_head(F6)");
            CK(K::argmax_final(d_bval_, d_bidx_, K::lmhead_num_blocks(V_), d_argmax_, st), "argmax");
        }
        record_token(token, pos);
        return true;
    }

    // Chunked Prefill (Phase 5C): batched Q4_S GEMM + Causal GQA-2:1 Attention; only last token runs lm_head.
    bool prefill(const uint32_t* tokens, size_t count, uint32_t start_pos, std::string* err) override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (count == 0) return true;
        if (!tokens) { set_err(err, "null tokens"); return false; }
        if ((size_t)start_pos + count > (size_t)max_seq_) { set_err(err, "pos out of range"); return false; }
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] >= (uint32_t)V_) { set_err(err, "token out of range"); return false; }
        }
        static constexpr int kPrefillMinChunk = 8;
        if (prefill_chunk_ < kPrefillMinChunk || count < (size_t)kPrefillMinChunk) {
            for (size_t i = 0; i < count; ++i)
                if (!forward_token(tokens[i], start_pos + (uint32_t)i, /*compute_logits=*/i + 1 == count, err)) return false;
            return true;
        }

        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const size_t kv_layer_slots = (size_t)nKV_ * max_seq_;
        const size_t kv_layer = kv_layer_slots * D_;
        const bool is_i8 = (kv_dtype_ == KvCacheDtype::INT8);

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
            if (off > 0) CK(cudaStreamSynchronize(st), "prefill chunk sync");
            std::memcpy(h_tokens_, tokens + off, (size_t)C * sizeof(uint32_t));
            CK(cudaMemcpyAsync(d_ptok_, h_tokens_, (size_t)C * sizeof(uint32_t), cudaMemcpyHostToDevice, st), "H2D tokens");
            CK(K::embed_lookup_batched(embed_dt_, embed_qs_, embed_sc_, d_ptok_, d_px_, C, H_, st), "embed_batched");
            CK(K::rope_table_batched((int)chunk_pos, C, theta_, D_, d_pcs_, st), "rope_batched");

            for (int l = 0; l < L_; ++l) {
                const LayerW& w = layers_[l];
                CK(K::rmsnorm_batched(d_px_, w.in_norm, d_pxn_, C, H_, eps_, st), "in_norm");
                CK(K::gemm_q4_f32(w.qs[W_Q], w.sc[W_Q], d_pxn_, d_pq_, nullptr, nH_ * D_, C, H_, st), "q_proj");
                CK(K::gemm_q4_f32(w.qs[W_K], w.sc[W_K], d_pxn_, d_pk_, nullptr, nKV_ * D_, C, H_, st), "k_proj");
                CK(K::gemm_q4_f32(w.qs[W_V], w.sc[W_V], d_pxn_, d_pv_, nullptr, nKV_ * D_, C, H_, st), "v_proj");
                if (is_i8) {
                    CK(K::qknorm_rope_kv_batched_i8(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm, d_pcs_,
                                                    kc_i8_ + l * kv_layer, kc_sc_ + l * kv_layer_slots,
                                                    vc_i8_ + l * kv_layer, vc_sc_ + l * kv_layer_slots,
                                                    (int)chunk_pos, C, max_seq_, nH_, nKV_, eps_, st), "qknorm_kv_batched_i8");
                    CK(K::attention_prefill_i8(d_pq_, kc_i8_ + l * kv_layer, kc_sc_ + l * kv_layer_slots,
                                               vc_i8_ + l * kv_layer, vc_sc_ + l * kv_layer_slots,
                                               d_pattn_, (int)chunk_pos, C, max_seq_, nH_, nKV_, st), "attn_prefill_i8");
                } else {
                    CK(K::qknorm_rope_kv_batched(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm, d_pcs_,
                                                 kc_f32_ + l * kv_layer, vc_f32_ + l * kv_layer,
                                                 (int)chunk_pos, C, max_seq_, nH_, nKV_, eps_, st), "qknorm_kv_batched");
                    CK(K::attention_prefill(d_pq_, kc_f32_ + l * kv_layer, vc_f32_ + l * kv_layer,
                                            d_pattn_, (int)chunk_pos, C, max_seq_, nH_, nKV_, st), "attn_prefill");
                }
                CK(K::gemm_q4_f32(w.qs[W_O], w.sc[W_O], d_pattn_, d_px_, d_px_, H_, C, nH_ * D_, st), "o_proj");
                CK(K::rmsnorm_batched(d_px_, w.post_norm, d_pxn_, C, H_, eps_, st), "post_norm");
                CK(K::gemm_q4_f32(w.qs[W_GATE], w.sc[W_GATE], d_pxn_, d_pgate_, nullptr, I_, C, H_, st), "gate_proj");
                CK(K::gemm_q4_f32(w.qs[W_UP], w.sc[W_UP], d_pxn_, d_pup_, nullptr, I_, C, H_, st), "up_proj");
                CK(K::swiglu_batched(d_pgate_, d_pup_, C * I_, st), "swiglu");
                CK(K::gemm_q4_f32(w.qs[W_DOWN], w.sc[W_DOWN], d_pgate_, d_px_, d_px_, H_, C, I_, st), "down_proj");
            }
            if (is_last) {
                const float* last_x = d_px_ + (size_t)(C - 1) * H_;
                CK(K::final_rms_norm(last_x, final_norm_, d_xn_, H_, eps_, st), "final_rms_norm");
                CK(K::lmhead_fused(head_dt_, head_qs_, head_sc_, d_xn_, d_logits_, d_bval_, d_bidx_, V_, H_, st), "lm_head(F6)");
                CK(K::argmax_final(d_bval_, d_bidx_, K::lmhead_num_blocks(V_), d_argmax_, st), "argmax");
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
        if (!(p.repetition_penalty > 0.0f) || !std::isfinite(p.repetition_penalty) || !std::isfinite(p.presence_penalty))
            return kInvalidToken;
        namespace K = mxw_cuda;
        const bool penalties_active = (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f);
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
                if (K::apply_penalties(d_logits_, V_, d_pen_tokens_, pen_unique_count_,
                                       p.presence_penalty, p.repetition_penalty, stream_) != cudaSuccess)
                    return kInvalidToken;
                penalties_applied = true;
            }
        }
        int* src = d_argmax_;
        if (p.temperature > 0.f && p.top_k != 1) {
            if (p.seed != last_seed_) { last_seed_ = p.seed; sample_counter_ = 0; }
            if (K::sample_logits(d_logits_, V_, p.temperature, (int)p.top_k, p.top_p, p.seed, sample_counter_++, d_sample_, stream_) != cudaSuccess)
                return kInvalidToken;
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

private:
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
    KvCacheDtype kv_dtype_ = KvCacheDtype::INT8;
    int L_ = 0, H_ = 0, I_ = 0, nH_ = 0, nKV_ = 0, D_ = 0, V_ = 0, max_seq_ = 0, pos_valid_ = 0;
    int prefill_chunk_ = 0;
    int embed_dt_ = 0, head_dt_ = 0;
    float eps_ = 1e-6f, theta_ = 1e6f;
    std::vector<LayerW> layers_;
    std::vector<uint32_t> h_history_;
    std::vector<uint32_t> seen_stamp_;
    uint32_t seen_epoch_ = 0;
    int history_len_ = 0;
    int pen_unique_count_ = 0;
    int pen_synced_count_ = 0;
    bool pen_dirty_ = true;
    const void *embed_qs_ = nullptr, *head_qs_ = nullptr;
    const float *embed_sc_ = nullptr, *head_sc_ = nullptr, *final_norm_ = nullptr;
    float *kc_f32_ = nullptr, *vc_f32_ = nullptr, *kc_sc_ = nullptr, *vc_sc_ = nullptr;
    int8_t *kc_i8_ = nullptr, *vc_i8_ = nullptr;
    float *d_x_ = nullptr, *d_xn_ = nullptr, *d_qkv_ = nullptr, *d_attn_ = nullptr, *d_act_ = nullptr,
          *d_cs_ = nullptr, *d_part_o_ = nullptr, *d_part_m_ = nullptr, *d_part_l_ = nullptr,
          *d_logits_ = nullptr, *d_bval_ = nullptr;
    float *d_px_ = nullptr, *d_pxn_ = nullptr, *d_pq_ = nullptr, *d_pk_ = nullptr, *d_pv_ = nullptr,
          *d_pattn_ = nullptr, *d_pgate_ = nullptr, *d_pup_ = nullptr, *d_pcs_ = nullptr;
    uint32_t *d_ptok_ = nullptr, *d_pen_tokens_ = nullptr;
    int *d_bidx_ = nullptr, *d_argmax_ = nullptr, *d_sample_ = nullptr;
    uint64_t sample_counter_ = 0, last_seed_ = ~0ull;
};

}  // namespace

std::unique_ptr<InferenceEngine> create_cuda_engine() { return std::make_unique<CudaEngine>(); }

}  // namespace mxw
