// Maxwell-LLM Qwen3.5-4B (.mxw v3) CUDA Engine (sm_50 / GM107).
// Single-Arena VRAM design:
//   - Exactly ONE cudaMalloc (DeviceArena) in load(), 0 dynamic GPU allocations at runtime.
//   - Active recurrent DeltaNet + Conv1d state (50.25 MiB) in one contiguous arena region;
//     save/restore_state_snapshot() uses a 50.25 MiB Pinned-Host buffer (0 B extra VRAM).
//   - Union-Slab (d_pslab_) for chunked prefill (C <= 128) keeps total arena <= 1868.00 MiB @ 8k HYBRID.
#define MXW_ENABLE_CUDA 1
#include "engine.h"
#include "arena.cuh"
#include "kernels.cuh"
#include "kernels_v3.cuh"
#include "kernels_qwen35.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mxw {
namespace {

using mxw_cuda::V3WeightView;
using mxw_cuda::HybridKvPointers;

struct Qwen35LayerW {
    uint8_t layer_type = MXW_LAYER_GATED_DELTANET;
    int     kv_idx     = -1; // index into Full-Attention KV pool
    int     ssm_idx    = -1; // index into DeltaNet + Conv1d state pool

    const float* in_norm   = nullptr;
    const float* post_norm = nullptr;

    // Gated DeltaNet weights
    V3WeightView ssm_in_qkv{};
    V3WeightView ssm_in_z{};
    V3WeightView ssm_in_ba{};
    V3WeightView ssm_out_proj{};
    const float* ssm_conv1d    = nullptr;
    const float* ssm_conv_bias = nullptr;
    const float* ssm_a_log     = nullptr;
    const float* ssm_dt_bias   = nullptr;
    const float* ssm_norm      = nullptr;
    bool         ssm_norm_per_head = false;

    // Gated Full-Attention weights
    V3WeightView q_proj{};
    V3WeightView attn_gate_proj{};
    V3WeightView k_proj{};
    V3WeightView v_proj{};
    V3WeightView o_proj{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;

    // SwiGLU FFN weights
    V3WeightView gate_proj{};
    V3WeightView up_proj{};
    V3WeightView down_proj{};
    V3WeightView down_proj_hi{};
    int          down_hi_k = 0;
};

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

#define CK35(call, msg)                                                                           \
    do {                                                                                          \
        cudaError_t e__ = (call);                                                                 \
        if (e__ != cudaSuccess) {                                                                 \
            set_err(err, std::string(msg) + ": " + cudaGetErrorString(e__));                      \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

class Qwen35CudaEngine final : public InferenceEngine {
public:
    ~Qwen35CudaEngine() override { release_resources(); }

    bool load(const std::string& path, const EngineConfig& cfg, std::string* err) override {
        release_resources();
        loaded_ = false;

        if (cfg.kv_dtype == KvCacheDtype::INT8) {
            set_err(err, "INT8 KV cache is not supported for Qwen3.5 (D=256); use HYBRID or FP32 (max_seq<=1024)");
            return false;
        }
        if (cfg.kv_dtype != KvCacheDtype::HYBRID && cfg.kv_dtype != KvCacheDtype::FP32) {
            set_err(err, "unsupported kv_dtype for Qwen3.5 CUDA engine");
            return false;
        }
        if (cfg.kv_dtype == KvCacheDtype::FP32 && cfg.max_seq_len > 1024u) {
            set_err(err, "FP32 KV cache for Qwen3.5 is limited to max_seq_len <= 1024 on 2 GiB GPU; use HYBRID");
            return false;
        }
        kv_dtype_ = cfg.kv_dtype;

        CK35(cudaSetDevice(cfg.device_id), "cudaSetDevice");

        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { set_err(err, "cannot open " + path); return false; }
        struct FileCloser { FILE* f; ~FileCloser() { if (f) std::fclose(f); } } closer{f};

        if (fseeko(f, 0, SEEK_END) != 0) { set_err(err, "cannot seek .mxw file"); return false; }
        const off_t fsize_off = ftello(f);
        if (fsize_off < static_cast<off_t>(sizeof(MxwHeader)) || fseeko(f, 0, SEEK_SET) != 0) {
            set_err(err, "invalid .mxw file size");
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(fsize_off);

        if (std::fread(&hdr_, sizeof(hdr_), 1, f) != 1 ||
            hdr_.magic != MXW_MAGIC ||
            hdr_.header_size != sizeof(MxwHeader)) {
            set_err(err, "bad .mxw header");
            return false;
        }
        if (hdr_.version != MXW_FORMAT_VERSION_V3 || hdr_.arch_id != MXW_ARCH_QWEN3_5) {
            set_err(err, "expected .mxw v3 Qwen3.5 model");
            return false;
        }
        if (hdr_.total_file_size != file_size) {
            set_err(err, "file size mismatch against header.total_file_size");
            return false;
        }
        if ((hdr_.data_offset % MXW_ALIGNMENT) != 0 ||
            hdr_.data_offset < sizeof(MxwHeader) ||
            hdr_.data_offset > file_size) {
            set_err(err, "header.data_offset invalid or not 256-byte aligned");
            return false;
        }
        if (hdr_.tensor_table_offset < sizeof(MxwHeader) ||
            hdr_.tensor_table_offset > hdr_.data_offset) {
            set_err(err, "header.tensor_table_offset out of bounds");
            return false;
        }
        const uint64_t avail_table = hdr_.data_offset - hdr_.tensor_table_offset;
        if (hdr_.num_tensors == 0 ||
            static_cast<uint64_t>(hdr_.num_tensors) > avail_table / sizeof(MxwTensorDesc)) {
            set_err(err, "corrupted num_tensors or tensor table size");
            return false;
        }

        std::vector<MxwTensorDesc> td(hdr_.num_tensors);
        if (fseeko(f, static_cast<off_t>(hdr_.tensor_table_offset), SEEK_SET) != 0 ||
            std::fread(td.data(), sizeof(MxwTensorDesc), td.size(), f) != td.size()) {
            set_err(err, "cannot read tensor table");
            return false;
        }

        L_   = static_cast<int>(hdr_.num_hidden_layers);
        H_   = static_cast<int>(hdr_.hidden_size);
        I_   = static_cast<int>(hdr_.intermediate_size);
        nH_  = static_cast<int>(hdr_.num_attention_heads);
        nKV_ = static_cast<int>(hdr_.num_key_value_heads);
        D_   = static_cast<int>(hdr_.head_dim);
        V_   = static_cast<int>(hdr_.vocab_size);
        eps_ = hdr_.rms_norm_eps;
        theta_ = (hdr_.rope_theta_global > 0.0f) ? hdr_.rope_theta_global : hdr_.rope_theta;
        max_seq_ = static_cast<int>(cfg.max_seq_len);

        lin_nk_   = static_cast<int>(hdr_.linear_num_key_heads);
        lin_nv_   = static_cast<int>(hdr_.linear_num_value_heads);
        lin_dk_   = static_cast<int>(hdr_.linear_key_head_dim);
        lin_dv_   = static_cast<int>(hdr_.linear_value_head_dim);
        lin_k_    = static_cast<int>(hdr_.linear_conv_kernel_dim);
        lin_hist_ = (lin_k_ > 0) ? (lin_k_ - 1) : 0;
        lin_key_dim_  = lin_nk_ * lin_dk_;
        lin_val_dim_  = lin_nv_ * lin_dv_;
        lin_conv_dim_ = 2 * lin_key_dim_ + lin_val_dim_;

        if (L_ <= 0 || L_ > static_cast<int>(MXW_MAX_LAYERS) ||
            H_ <= 0 || I_ <= 0 || nH_ <= 0 || nKV_ <= 0 || V_ <= 0 ||
            D_ != mxw_cuda::kQwen35AttnD || (nH_ % nKV_) != 0 ||
            (H_ % 128) != 0 || (I_ % 128) != 0 || ((nH_ * D_) % 128) != 0 ||
            max_seq_ <= 0 || max_seq_ > static_cast<int>(hdr_.max_position_embeddings)) {
            set_err(err, "unsupported Qwen3.5 model shape or max_seq_len");
            return false;
        }

        // Count layer types
        num_full_attn_ = 0;
        num_ssm_       = 0;
        layers_.assign(L_, Qwen35LayerW{});
        for (int l = 0; l < L_; ++l) {
            const uint8_t lt = hdr_.layer_types[l];
            layers_[l].layer_type = lt;
            if (lt == MXW_LAYER_GATED_DELTANET) {
                layers_[l].ssm_idx = num_ssm_++;
            } else if (lt == MXW_LAYER_FULL_ATTENTION) {
                layers_[l].kv_idx = num_full_attn_++;
            } else {
                set_err(err, "unsupported layer_type in Qwen3.5 model");
                return false;
            }
        }
        if (num_ssm_ > 0) {
            if (lin_k_ != mxw_cuda::kQwen35ConvK || lin_nk_ <= 0 || lin_nv_ <= 0 ||
                (lin_nv_ % lin_nk_) != 0 || lin_dk_ <= 0 || lin_dk_ > 128 || lin_dv_ <= 0 ||
                (lin_val_dim_ % 128) != 0) {
                set_err(err, "unsupported Gated DeltaNet shape");
                return false;
            }
        }

        // Validate tensor descriptors
        for (const auto& d : td) {
            if ((d.data_offset % MXW_ALIGNMENT) != 0 || (d.data_bytes % MXW_ALIGNMENT) != 0) {
                set_err(err, "tensor descriptor not 256-byte aligned");
                return false;
            }
            if (d.data_offset < hdr_.data_offset || d.data_offset > file_size ||
                d.data_bytes > file_size - d.data_offset) {
                set_err(err, "tensor payload exceeds file bounds");
                return false;
            }
            if ((d.scales_offset % MXW_ALIGNMENT) != 0 || d.scales_offset > d.data_bytes ||
                (d.reserved % MXW_ALIGNMENT) != 0 || d.reserved > d.data_bytes) {
                set_err(err, "tensor plane offset misaligned or out of bounds");
                return false;
            }
            if (d.rows == 0 || d.cols == 0) {
                set_err(err, "tensor has zero dimension");
                return false;
            }
        }

        // Cap chunked prefill at C <= 128 (and <= max_seq_) so Union-Slab stays <= 9.00 MiB
        if (cfg.prefill_chunk_size == 0) {
            prefill_chunk_ = 0;
        } else {
            prefill_chunk_ = std::min<int>({static_cast<int>(cfg.prefill_chunk_size), 128, max_seq_});
        }

        can_verify_batch_ = (num_ssm_ == 0 || (lin_nk_ == 16 && lin_nv_ == 32 && lin_dk_ == 128 && lin_dv_ == 128)) &&
                            (num_full_attn_ == 0 || (nH_ == nKV_ * 4));

        // ---- Compute exact single-arena byte budget ----
        auto au = [](size_t n) { return mxw_cuda::DeviceArena::align_up(n); };

        const size_t weights_bytes = au(static_cast<size_t>(file_size - hdr_.data_offset));

        // KV cache bytes
        const size_t total_kv_slots = static_cast<size_t>(num_full_attn_) *
                                      static_cast<size_t>(nKV_) *
                                      static_cast<size_t>(max_seq_);
        size_t kv_bytes = 0;
        if (kv_dtype_ == KvCacheDtype::HYBRID) {
            kv_bytes += au(total_kv_slots * 64u);                   // k_rot
            kv_bytes += au(total_kv_slots * 96u);                   // k_pass
            kv_bytes += au(total_kv_slots * 8u * sizeof(uint16_t)); // k_scales
            kv_bytes += au(total_kv_slots * 128u);                  // v_data
            kv_bytes += au(total_kv_slots * 8u * sizeof(uint16_t)); // v_scales
        } else {
            kv_bytes += au(total_kv_slots * static_cast<size_t>(D_) * sizeof(float)); // kc
            kv_bytes += au(total_kv_slots * static_cast<size_t>(D_) * sizeof(float)); // vc
        }

        // Contiguous active recurrent state region (FP16 DeltaNet S + FP32 alpha_head + Conv1d state)
        const size_t ssm_state_elems = static_cast<size_t>(num_ssm_) *
                                       static_cast<size_t>(lin_nv_) *
                                       static_cast<size_t>(lin_dk_) *
                                       static_cast<size_t>(lin_dv_);
        const size_t ssm_alpha_elems = static_cast<size_t>(num_ssm_) *
                                       static_cast<size_t>(lin_nv_);
        const size_t ssm_conv_elems  = static_cast<size_t>(num_ssm_) *
                                       static_cast<size_t>(lin_hist_) *
                                       static_cast<size_t>(lin_conv_dim_);
        ssm_state_bytes_    = au(ssm_state_elems * sizeof(uint16_t));
        ssm_alpha_bytes_    = au(ssm_alpha_elems * sizeof(float));
        ssm_conv_bytes_     = au(ssm_conv_elems * sizeof(float));
        state_region_bytes_ = ssm_state_bytes_ + ssm_alpha_bytes_ + ssm_conv_bytes_;

        // Activation scratchpads
        const size_t q_dim  = static_cast<size_t>(nH_) * static_cast<size_t>(D_);
        const size_t kv_dim = static_cast<size_t>(nKV_) * static_cast<size_t>(D_);
        const size_t max_splits = static_cast<size_t>(mxw_cuda::kQwen35AttnMaxSplits);

        size_t act_bytes = 0;
        // B=1 decode vectors
        act_bytes += au(static_cast<size_t>(H_) * sizeof(float));            // d_x_
        act_bytes += au(static_cast<size_t>(H_) * sizeof(float));            // d_xn_
        if (num_ssm_ > 0) {
            act_bytes += au(static_cast<size_t>(lin_conv_dim_) * sizeof(float)); // d_qkv_
            act_bytes += au(static_cast<size_t>(lin_val_dim_)  * sizeof(float)); // d_z_
            act_bytes += au(static_cast<size_t>(2 * lin_nv_)   * sizeof(float)); // d_ba_
            act_bytes += au(static_cast<size_t>(lin_val_dim_)  * sizeof(float)); // d_ssm_out_
        }
        if (num_full_attn_ > 0) {
            act_bytes += au(q_dim  * sizeof(float));                         // d_q_
            act_bytes += au(q_dim  * sizeof(float));                         // d_attn_gate_
            act_bytes += au(kv_dim * sizeof(float));                         // d_k_
            act_bytes += au(kv_dim * sizeof(float));                         // d_v_
            act_bytes += au(q_dim  * sizeof(float));                         // d_attn_
            act_bytes += au(static_cast<size_t>(nH_) * max_splits * D_ * sizeof(float)); // d_part_o_
            act_bytes += au(static_cast<size_t>(nH_) * max_splits * sizeof(float));      // d_part_m_
            act_bytes += au(static_cast<size_t>(nH_) * max_splits * sizeof(float));      // d_part_l_
            act_bytes += au(static_cast<size_t>(mxw_cuda::kQwen35AttnRotPairs) * sizeof(double)); // d_inv_freq_
            const size_t cs_rows = static_cast<size_t>(std::max({4, prefill_chunk_}));
            act_bytes += au(cs_rows * static_cast<size_t>(mxw_cuda::kQwen35AttnRotDim) * sizeof(float)); // d_cs_
        }
        act_bytes += au(static_cast<size_t>(I_) * sizeof(float));            // d_ffn_
        act_bytes += au(static_cast<size_t>(V_) * sizeof(float));            // d_logits_
        act_bytes += au(static_cast<size_t>(max_seq_) * sizeof(uint32_t));   // d_ptok_
        act_bytes += au(static_cast<size_t>(max_seq_) * sizeof(uint32_t));   // d_pen_tokens_
        act_bytes += au(sizeof(int));                                        // d_argmax_
        act_bytes += au(sizeof(int));                                        // d_sample_
        act_bytes += au(4u * sizeof(int));                                   // d_vsample_
        act_bytes += au(sizeof(mxw_cuda::LmHeadArgmaxScratch));              // d_lmhead_scratch_
        act_bytes += au(sizeof(mxw_cuda::SampleScratch));                    // d_sample_scratch_

        // Dedicated persistent SpecDec Verify Rollback-Log buffers (must survive verify -> commit!)
        if (can_verify_batch_ && num_ssm_ > 0) {
            act_bytes += au(static_cast<size_t>(num_ssm_) * mxw_cuda::kQwen35ConvRingRows *
                            static_cast<size_t>(lin_conv_dim_) * sizeof(float)); // d_verify_conv_ring_
            act_bytes += au(static_cast<size_t>(num_ssm_) * 4u *
                            static_cast<size_t>(lin_conv_dim_) * sizeof(float)); // d_verify_replay_qkv_
            act_bytes += au(static_cast<size_t>(num_ssm_) * 4u *
                            static_cast<size_t>(2 * lin_nv_) * sizeof(float));   // d_verify_replay_ba_
            act_bytes += au(static_cast<size_t>(num_ssm_) * static_cast<size_t>(lin_nv_) * sizeof(float)); // d_ssm_a_log_all_
            act_bytes += au(static_cast<size_t>(num_ssm_) * static_cast<size_t>(lin_nv_) * sizeof(float)); // d_ssm_dt_bias_all_
        }

        // Prefill + Verify shared persistent & Union-Slab (d_px_, d_pxn_, d_pslab_)
        size_t pslab_bytes = 0;
        const size_t px_rows = static_cast<size_t>(std::max(prefill_chunk_ >= 8 ? prefill_chunk_ : 0,
                                                            can_verify_batch_ ? 4 : 0));
        if (px_rows > 0) {
            act_bytes += au(px_rows * static_cast<size_t>(H_) * sizeof(float)); // d_px_ (also d_vx_)
            act_bytes += au(px_rows * static_cast<size_t>(H_) * sizeof(float)); // d_pxn_ (also d_vxn_)

            if (prefill_chunk_ >= 8) {
                const size_t C = static_cast<size_t>(prefill_chunk_);
                size_t slab_deltanet = 0;
                if (num_ssm_ > 0) {
                    slab_deltanet += au(C * static_cast<size_t>(lin_conv_dim_) * sizeof(float));
                    slab_deltanet += au(C * static_cast<size_t>(lin_val_dim_)  * sizeof(float));
                    slab_deltanet += au(C * static_cast<size_t>(2 * lin_nv_)   * sizeof(float));
                    slab_deltanet += au(C * static_cast<size_t>(lin_val_dim_)  * sizeof(float));
                }
                size_t slab_attn = 0;
                if (num_full_attn_ > 0) {
                    slab_attn += au(C * q_dim  * sizeof(float));
                    slab_attn += au(C * q_dim  * sizeof(float));
                    slab_attn += au(C * kv_dim * sizeof(float));
                    slab_attn += au(C * kv_dim * sizeof(float));
                    slab_attn += au(C * q_dim  * sizeof(float));
                }
                const size_t slab_ffn = au(C * static_cast<size_t>(I_) * sizeof(float)) +
                                        au(C * static_cast<size_t>(I_) * sizeof(float));
                pslab_bytes = std::max({pslab_bytes, slab_deltanet, slab_attn, slab_ffn});
            }
            if (can_verify_batch_) {
                size_t v_ssm = (num_ssm_ > 0) ? (2u * au(4u * static_cast<size_t>(lin_val_dim_) * sizeof(float))) : 0u;
                size_t v_attn = 0u;
                if (num_full_attn_ > 0) {
                    v_attn += 3u * au(4u * q_dim * sizeof(float));
                    v_attn += 2u * au(4u * kv_dim * sizeof(float));
                    v_attn += au(4u * static_cast<size_t>(nH_) * max_splits * D_ * sizeof(float));
                    v_attn += 2u * au(4u * static_cast<size_t>(nH_) * max_splits * sizeof(float));
                }
                const size_t v_ffn = au(4u * static_cast<size_t>(I_) * sizeof(float));
                const size_t v_log = au(4u * static_cast<size_t>(V_) * sizeof(float));
                pslab_bytes = std::max({pslab_bytes, v_ssm, v_attn, v_ffn, v_log});
            }
            act_bytes += pslab_bytes;
        }

        // GPU-resident hybrid drafter (history ring + optional 4.00 MiB MXNG table)
        std::string ngram_path;
        mxw_cuda::MxngHeader ng_hdr{};
        bool has_ngram_table = false;
        if (V_ >= 248000) {
            const char* env_ng = std::getenv("MXW_NGRAM_PATH");
            std::vector<std::string> candidates;
            if (env_ng != nullptr) {
                if (env_ng[0] != '\0' && std::strcmp(env_ng, "0") != 0 && std::strcmp(env_ng, "off") != 0) {
                    candidates.emplace_back(env_ng);
                }
            } else {
                const size_t slash = path.find_last_of("/\\");
                if (slash != std::string::npos) {
                    candidates.push_back(path.substr(0, slash + 1) + "qwen35-4b-ngram.mxng");
                }
                candidates.emplace_back("artifacts/qwen35-4b-ngram.mxng");
            }
            for (const std::string& cand : candidates) {
                FILE* nf = std::fopen(cand.c_str(), "rb");
                if (!nf) continue;
                bool ok_ng = false;
                if (fseeko(nf, 0, SEEK_END) == 0) {
                    const off_t nsz = ftello(nf);
                    if (nsz == static_cast<off_t>(mxw_cuda::kMxngFileBytes) && fseeko(nf, 0, SEEK_SET) == 0) {
                        if (std::fread(&ng_hdr, 1, sizeof(ng_hdr), nf) == sizeof(ng_hdr) &&
                            ng_hdr.magic == mxw_cuda::kMxngMagic &&
                            ng_hdr.version == mxw_cuda::kMxngVersion &&
                            ng_hdr.num_buckets == mxw_cuda::kMxngNumBuckets &&
                            ng_hdr.ways == mxw_cuda::kMxngWays) {
                            ok_ng = true;
                        }
                    }
                }
                std::fclose(nf);
                if (ok_ng) {
                    ngram_path = cand;
                    has_ngram_table = true;
                    break;
                }
            }
        }
        act_bytes += au((static_cast<size_t>(max_seq_) + 8u) * sizeof(uint32_t)); // d_draft_hist_
        act_bytes += au(4u * sizeof(uint32_t));                                  // d_draft_out_
        if (has_ngram_table) {
            act_bytes += au(mxw_cuda::kMxngTableBytes);                          // d_ngram_buckets_ (4.00 MiB)
        }

        const size_t total_arena_bytes = weights_bytes + kv_bytes + state_region_bytes_ + act_bytes;

        // ---- Single cudaMalloc for the entire engine ----
        CK35(arena_.init(total_arena_bytes), "DeviceArena cudaMalloc");
        CK35(cudaStreamCreate(&stream_), "cudaStreamCreate");

        // Allocate pinned host buffers (0 B VRAM)
        const size_t host_small_bytes = 4u * sizeof(int) + 2u * static_cast<size_t>(max_seq_) * sizeof(uint32_t);
        CK35(cudaMallocHost(&h_scalar_, host_small_bytes), "cudaMallocHost(h_scalar)");
        h_tokens_     = reinterpret_cast<uint32_t*>(h_scalar_ + 4);
        h_pen_tokens_ = h_tokens_ + max_seq_;
        if (state_region_bytes_ > 0) {
            CK35(cudaMallocHost(&h_state_snap_, state_region_bytes_), "cudaMallocHost(h_state_snap)");
        }

        // ---- Sub-allocate weights region and upload via double-buffered 16 MiB PinnedStaging ----
        char* d_weights_base = static_cast<char*>(arena_.alloc(weights_bytes));
        if (!d_weights_base) { set_err(err, "arena overflow (weights)"); return false; }

        {
            mxw_cuda::PinnedStaging stage;
            CK35(stage.init(), "PinnedStaging init");
            cudaEvent_t ev[2] = {nullptr, nullptr};
            CK35(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming), "cudaEventCreate 0");
            CK35(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming), "cudaEventCreate 1");
            struct EvGuard {
                cudaEvent_t e[2];
                ~EvGuard() { if (e[0]) cudaEventDestroy(e[0]); if (e[1]) cudaEventDestroy(e[1]); }
            } evg{{ev[0], ev[1]}};

            if (fseeko(f, static_cast<off_t>(hdr_.data_offset), SEEK_SET) != 0) {
                set_err(err, "cannot seek to weight payload");
                return false;
            }
            const size_t payload_bytes = static_cast<size_t>(file_size - hdr_.data_offset);
            size_t done = 0;
            int half = 0;
            bool started[2] = {false, false};
            while (done < payload_bytes) {
                if (started[half]) CK35(cudaEventSynchronize(ev[half]), "upload stage sync");
                const size_t chunk = std::min<size_t>(payload_bytes - done, mxw_cuda::PinnedStaging::kHalf);
                if (std::fread(stage.half(half), 1, chunk, f) != chunk) {
                    set_err(err, "short read on weight payload");
                    return false;
                }
                CK35(cudaMemcpyAsync(d_weights_base + done, stage.half(half), chunk,
                                     cudaMemcpyHostToDevice, stream_), "H2D weights");
                CK35(cudaEventRecord(ev[half], stream_), "upload event record");
                started[half] = true;
                done += chunk;
                half ^= 1;
            }
            CK35(cudaStreamSynchronize(stream_), "weight upload sync");

            // ---- Upload-time meta16 repacking (0 B extra VRAM) ----
            // Packs Plane 1 (scales, 4B/sb) + Plane 2 (aux/signs, 12B/sb) into contiguous
            // 16B-aligned uint4 meta16[num_sb] = {aux0, aux1, aux2, scale} for IQ3_300,
            // CF3_300, and Tier-L of TIERED_VOCAB_V4.
            auto upload_repack_meta16 = [&](uint64_t file_p1_off, uint64_t file_p2_off,
                                            char* dst_dev_meta16, uint64_t num_sb) -> bool {
                constexpr uint64_t kChunkSb = mxw_cuda::PinnedStaging::kHalf / 16u;
                std::vector<uint32_t> h_p1(static_cast<size_t>(std::min(num_sb, kChunkSb)));
                std::vector<uint32_t> h_p2(static_cast<size_t>(std::min(num_sb, kChunkSb)) * 3u);
                uint64_t sb_done = 0;
                int h_idx = 0;
                bool h_started[2] = {false, false};
                while (sb_done < num_sb) {
                    if (h_started[h_idx]) {
                        if (cudaEventSynchronize(ev[h_idx]) != cudaSuccess) return false;
                    }
                    const uint64_t n = std::min(num_sb - sb_done, kChunkSb);
                    if (fseeko(f, static_cast<off_t>(file_p1_off + sb_done * 4u), SEEK_SET) != 0) return false;
                    if (std::fread(h_p1.data(), 4, static_cast<size_t>(n), f) != static_cast<size_t>(n)) return false;
                    if (fseeko(f, static_cast<off_t>(file_p2_off + sb_done * 12u), SEEK_SET) != 0) return false;
                    if (std::fread(h_p2.data(), 4, static_cast<size_t>(n * 3u), f) != static_cast<size_t>(n * 3u)) return false;
                    uint32_t* dst_stage = reinterpret_cast<uint32_t*>(stage.half(h_idx));
                    mxw_cuda::repack_meta16_host(h_p1.data(), h_p2.data(), dst_stage, static_cast<size_t>(n));
                    if (cudaMemcpyAsync(dst_dev_meta16 + sb_done * 16u, dst_stage, static_cast<size_t>(n * 16u),
                                        cudaMemcpyHostToDevice, stream_) != cudaSuccess) return false;
                    if (cudaEventRecord(ev[h_idx], stream_) != cudaSuccess) return false;
                    h_started[h_idx] = true;
                    sb_done += n;
                    h_idx ^= 1;
                }
                return cudaStreamSynchronize(stream_) == cudaSuccess;
            };

            for (const auto& d : td) {
                char* tbase = d_weights_base + (d.data_offset - hdr_.data_offset);
                if (d.dtype == MXW_DTYPE_IQ3_300) {
                    const uint64_t num_sb = static_cast<uint64_t>(d.rows) * (static_cast<uint64_t>(d.cols) / MXW_SUPERBLOCK_SIZE);
                    // Copy 512B LUT to scales_offset (256B-aligned), then meta16[num_sb] at scales_offset + 512.
                    uint8_t lut_buf[512];
                    if (fseeko(f, static_cast<off_t>(d.data_offset + d.reserved), SEEK_SET) != 0 ||
                        std::fread(lut_buf, 1, 512, f) != 512) {
                        set_err(err, "short read on IQ3_300 LUT for meta16 repack");
                        return false;
                    }
                    CK35(cudaMemcpyAsync(tbase + d.scales_offset, lut_buf, 512, cudaMemcpyHostToDevice, stream_), "H2D IQ3 LUT");
                    if (!upload_repack_meta16(d.data_offset + d.scales_offset,
                                              d.data_offset + d.reserved + 512u,
                                              tbase + d.scales_offset + 512u, num_sb)) {
                        set_err(err, "failed meta16 repack for IQ3_300");
                        return false;
                    }
                } else if (d.dtype == MXW_DTYPE_CF3_300) {
                    const uint64_t num_sb = static_cast<uint64_t>(d.rows) * (static_cast<uint64_t>(d.cols) / MXW_SUPERBLOCK_SIZE);
                    if (!upload_repack_meta16(d.data_offset + d.scales_offset,
                                              d.data_offset + d.reserved,
                                              tbase + d.scales_offset, num_sb)) {
                        set_err(err, "failed meta16 repack for CF3_300");
                        return false;
                    }
                } else if (d.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
                    const uint64_t tier_h = static_cast<uint64_t>(d.num_blocks);
                    const uint64_t tier_m = static_cast<uint64_t>(hdr_.vocab_tier_m_rows);
                    const uint64_t tier_l = static_cast<uint64_t>(d.rows) - tier_h - tier_m;
                    const uint64_t sb_l   = tier_l * (static_cast<uint64_t>(d.cols) / MXW_SUPERBLOCK_SIZE);
                    const MxwTieredVocabV4Layout L4 = mxw_tiered_vocab_v4_layout(d.rows, d.cols, tier_h, tier_m);
                    if (sb_l > 0) {
                        if (!upload_repack_meta16(d.data_offset + L4.tier_l_uf_kscale_off,
                                                  d.data_offset + L4.tier_l_p2_off,
                                                  tbase + L4.tier_l_uf_kscale_off, sb_l)) {
                            set_err(err, "failed meta16 repack for TIERED_VOCAB_V4 Tier-L");
                            return false;
                        }
                    }
                }
            }
        } // PinnedStaging freed here

        // ---- Bind all device tensor views ----
        auto make_view = [&](const MxwTensorDesc& d) -> V3WeightView {
            const char* base = d_weights_base + (d.data_offset - hdr_.data_offset);
            V3WeightView v{};
            v.dtype = static_cast<int>(d.dtype);
            v.p0    = base;
            v.p1    = (d.scales_offset > 0) ? (base + d.scales_offset) : nullptr;
            v.p2    = (d.reserved > 0) ? (base + d.reserved) : nullptr;
            v.tier_h_rows = (d.dtype == MXW_DTYPE_TIERED_VOCAB || d.dtype == MXW_DTYPE_TIERED_VOCAB_V4)
                                ? static_cast<int>(d.num_blocks)
                                : 0;
            v.tier_m_rows = (d.dtype == MXW_DTYPE_TIERED_VOCAB_V4)
                                ? static_cast<int>(hdr_.vocab_tier_m_rows)
                                : 0;
            if (d.dtype == MXW_DTYPE_IQ3_300) {
                v.p2 = base + d.scales_offset;        // LUT[512]
                v.p1 = base + d.scales_offset + 512u; // uint4 meta16[num_sb]
                v.meta16_packed = true;
            } else if (d.dtype == MXW_DTYPE_CF3_300) {
                v.p1 = base + d.scales_offset;        // uint4 meta16[num_sb]
                v.p2 = base + d.scales_offset;
                v.meta16_packed = true;
            } else if (d.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
                v.meta16_packed = true;
            }
            return v;
        };
        auto as_f32 = [&](const MxwTensorDesc& d) -> const float* {
            return reinterpret_cast<const float*>(d_weights_base + (d.data_offset - hdr_.data_offset));
        };

        embed_      = V3WeightView{};
        lm_head_    = V3WeightView{};
        final_norm_ = nullptr;
        bool has_embed = false, has_lm_head = false;
        const MxwTensorDesc* embed_desc = nullptr;
        const MxwTensorDesc* lm_desc    = nullptr;

        for (const auto& d : td) {
            if (d.layer_idx == -1) {
                if (d.role == MXW_TENSOR_EMBED_TOKENS) {
                    embed_ = make_view(d);
                    embed_desc = &d;
                    has_embed = true;
                } else if (d.role == MXW_TENSOR_LM_HEAD) {
                    lm_head_ = make_view(d);
                    lm_desc = &d;
                    has_lm_head = true;
                } else if (d.role == MXW_TENSOR_FINAL_NORM) {
                    final_norm_ = as_f32(d);
                }
                continue;
            }
            if (d.layer_idx < 0 || d.layer_idx >= L_) {
                set_err(err, "tensor layer_idx out of range");
                return false;
            }
            Qwen35LayerW& w = layers_[d.layer_idx];
            switch (d.role) {
                case MXW_TENSOR_INPUT_NORM:     w.in_norm        = as_f32(d); break;
                case MXW_TENSOR_POST_ATTN_NORM: w.post_norm      = as_f32(d); break;
                case MXW_TENSOR_Q_NORM:         w.q_norm         = as_f32(d); break;
                case MXW_TENSOR_K_NORM:         w.k_norm         = as_f32(d); break;
                case MXW_TENSOR_Q_PROJ:         w.q_proj         = make_view(d); break;
                case MXW_TENSOR_ATTN_GATE_PROJ: w.attn_gate_proj = make_view(d); break;
                case MXW_TENSOR_K_PROJ:         w.k_proj         = make_view(d); break;
                case MXW_TENSOR_V_PROJ:         w.v_proj         = make_view(d); break;
                case MXW_TENSOR_O_PROJ:         w.o_proj         = make_view(d); break;
                case MXW_TENSOR_GATE_PROJ:      w.gate_proj      = make_view(d); break;
                case MXW_TENSOR_UP_PROJ:        w.up_proj        = make_view(d); break;
                case MXW_TENSOR_DOWN_PROJ:      w.down_proj      = make_view(d); break;
                case MXW_TENSOR_DOWN_PROJ_HI:   w.down_proj_hi   = make_view(d); w.down_hi_k = static_cast<int>(d.cols); break;
                case MXW_TENSOR_SSM_IN_QKV:     w.ssm_in_qkv     = make_view(d); break;
                case MXW_TENSOR_SSM_IN_Z:       w.ssm_in_z       = make_view(d); break;
                case MXW_TENSOR_SSM_IN_BA:      w.ssm_in_ba      = make_view(d); break;
                case MXW_TENSOR_SSM_CONV1D:     w.ssm_conv1d     = as_f32(d); break;
                case MXW_TENSOR_SSM_CONV_BIAS:  w.ssm_conv_bias  = as_f32(d); break;
                case MXW_TENSOR_SSM_A_LOG:      w.ssm_a_log      = as_f32(d); break;
                case MXW_TENSOR_SSM_DT_BIAS:    w.ssm_dt_bias    = as_f32(d); break;
                case MXW_TENSOR_SSM_NORM:       w.ssm_norm       = as_f32(d); w.ssm_norm_per_head = (static_cast<int>(d.cols) == lin_val_dim_); break;
                case MXW_TENSOR_SSM_OUT_PROJ:   w.ssm_out_proj   = make_view(d); break;
                default: break;
            }
        }
        if ((hdr_.flags & MXW_FLAG_TIE_WORD_EMBEDDINGS) != 0) {
            lm_head_ = embed_;
            lm_desc = embed_desc;
            has_lm_head = has_embed;
        }
        if (!has_embed || !has_lm_head || !final_norm_) {
            set_err(err, "missing global tensor(s) in Qwen3.5 .mxw file");
            return false;
        }

        // Determine valid_vocab_ (mask trailing zero-padding rows such as 248070..248319 in Qwen3.5-4B)
        valid_vocab_ = V_;
        if (cfg.active_vocab_size > 0 && cfg.active_vocab_size <= static_cast<uint32_t>(V_)) {
            valid_vocab_ = static_cast<int>(cfg.active_vocab_size);
        } else if (hdr_.active_vocab_size > 0 && hdr_.active_vocab_size <= static_cast<uint32_t>(V_)) {
            valid_vocab_ = static_cast<int>(hdr_.active_vocab_size);
        } else if (lm_desc && lm_desc->dtype == MXW_DTYPE_TIERED_VOCAB) {
            const int min_valid = static_cast<int>(std::max(hdr_.think_end_token_id, hdr_.im_end_token_id)) + 1;
            const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(
                static_cast<uint64_t>(V_), static_cast<uint64_t>(H_), static_cast<uint64_t>(lm_desc->num_blocks));
            const uint64_t sb_per_row = static_cast<uint64_t>(H_) / MXW_SUPERBLOCK_SIZE;
            std::vector<uint32_t> row_map(static_cast<size_t>(V_));
            if (fseeko(f, static_cast<off_t>(lm_desc->data_offset + L.row_map_off), SEEK_SET) == 0 &&
                std::fread(row_map.data(), sizeof(uint32_t), row_map.size(), f) == row_map.size()) {
                auto read_row_ksc = [&](int row_idx, std::vector<uint32_t>& dst) -> bool {
                    const uint32_t rm = row_map[static_cast<size_t>(row_idx)];
                    const bool is_l = (rm & 0x80000000u) != 0u;
                    const uint64_t pr = static_cast<uint64_t>(rm & 0x7FFFFFFFu);
                    const uint64_t base_off = lm_desc->data_offset +
                                              (is_l ? L.tier_l_kscale_off : L.tier_h_kscale_off) +
                                              pr * sb_per_row * sizeof(uint32_t);
                    return fseeko(f, static_cast<off_t>(base_off), SEEK_SET) == 0 &&
                           std::fread(dst.data(), sizeof(uint32_t), dst.size(), f) == dst.size();
                };
                std::vector<uint32_t> last_ksc(static_cast<size_t>(sb_per_row));
                std::vector<uint32_t> ksc(static_cast<size_t>(sb_per_row));
                if (V_ > min_valid && read_row_ksc(V_ - 1, last_ksc)) {
                    bool last_all_zero = true;
                    for (uint32_t ks : last_ksc) {
                        if ((ks & 0x7FFFu) != 0u) { last_all_zero = false; break; }
                    }
                    int v_end = V_ - 1;
                    while (v_end > min_valid && read_row_ksc(v_end - 1, ksc)) {
                        if (last_all_zero) {
                            bool all_zero = true;
                            for (uint32_t ks : ksc) {
                                if ((ks & 0x7FFFu) != 0u) { all_zero = false; break; }
                            }
                            if (!all_zero) break;
                        } else {
                            if (ksc != last_ksc) break;
                        }
                        --v_end;
                    }
                    // Strip trailing zero rows, or Qwen3.5 Tier-L alignment padding tail after think_end/im_end.
                    if (last_all_zero) {
                        valid_vocab_ = v_end;
                    } else if (hdr_.arch_id == MXW_ARCH_QWEN3_5 && min_valid > 0 &&
                               min_valid < V_ && (V_ - min_valid) <= 512 &&
                               (row_map[static_cast<size_t>(min_valid - 1)] & 0x80000000u) == 0u) {
                        bool tail_all_tier_l = true;
                        for (int r = min_valid; r < V_; ++r) {
                            if ((row_map[static_cast<size_t>(r)] & 0x80000000u) == 0u) {
                                tail_all_tier_l = false;
                                break;
                            }
                        }
                        if (tail_all_tier_l) valid_vocab_ = min_valid;
                    }
                }
            }
        } else if (lm_desc && lm_desc->dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
            const int min_valid = static_cast<int>(std::max(hdr_.think_end_token_id, hdr_.im_end_token_id)) + 1;
            const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(
                static_cast<uint64_t>(V_), static_cast<uint64_t>(H_),
                static_cast<uint64_t>(lm_desc->num_blocks), static_cast<uint64_t>(hdr_.vocab_tier_m_rows));
            const uint64_t sb_per_row = static_cast<uint64_t>(H_) / MXW_SUPERBLOCK_SIZE;
            std::vector<uint32_t> row_map(static_cast<size_t>(V_));
            if (fseeko(f, static_cast<off_t>(lm_desc->data_offset + L.row_map_off), SEEK_SET) == 0 &&
                std::fread(row_map.data(), sizeof(uint32_t), row_map.size(), f) == row_map.size()) {
                std::vector<uint32_t> ksc(static_cast<size_t>(sb_per_row));
                auto row_is_zero = [&](int row_idx) -> bool {
                    const uint32_t rm = row_map[static_cast<size_t>(row_idx)];
                    const uint32_t tier = rm >> 30;
                    const uint64_t pr = static_cast<uint64_t>(rm & 0x3FFFFFFFu);
                    const uint64_t plane_off = (tier == 0u) ? L.tier_h_kscale_off
                                             : (tier == 1u) ? L.tier_m_kscale_off
                                                            : L.tier_l_uf_kscale_off;
                    const uint64_t base_off = lm_desc->data_offset + plane_off + pr * sb_per_row * sizeof(uint32_t);
                    if (fseeko(f, static_cast<off_t>(base_off), SEEK_SET) != 0 ||
                        std::fread(ksc.data(), sizeof(uint32_t), ksc.size(), f) != ksc.size()) {
                        return false;
                    }
                    const uint32_t mask = (tier == 2u) ? 0x0FFFu : 0x7FFFu;
                    for (uint32_t ks : ksc) {
                        if ((ks & mask) != 0u) return false;
                    }
                    return true;
                };
                if (V_ > min_valid && row_is_zero(V_ - 1)) {
                    int v_end = V_ - 1;
                    while (v_end > min_valid && row_is_zero(v_end - 1)) --v_end;
                    valid_vocab_ = v_end;
                }
            }
        }
        for (int l = 0; l < L_; ++l) {
            const auto& w = layers_[l];
            if (!w.in_norm || !w.post_norm || !w.gate_proj.p0 || !w.up_proj.p0 || !w.down_proj.p0) {
                set_err(err, "missing norm or FFN tensor in layer " + std::to_string(l));
                return false;
            }
            if (w.layer_type == MXW_LAYER_GATED_DELTANET) {
                if (!w.ssm_in_qkv.p0 || !w.ssm_in_z.p0 || !w.ssm_in_ba.p0 || !w.ssm_out_proj.p0 ||
                    !w.ssm_conv1d || !w.ssm_a_log || !w.ssm_dt_bias || !w.ssm_norm) {
                    set_err(err, "missing DeltaNet tensor in layer " + std::to_string(l));
                    return false;
                }
            } else {
                if (!w.q_proj.p0 || !w.attn_gate_proj.p0 || !w.k_proj.p0 || !w.v_proj.p0 || !w.o_proj.p0) {
                    set_err(err, "missing Full-Attention tensor in layer " + std::to_string(l));
                    return false;
                }
            }
        }

        // ---- Sub-allocate KV Cache ----
        kv_hyb_ = HybridKvPointers{};
        kc_f32_ = nullptr;
        vc_f32_ = nullptr;
        if (kv_dtype_ == KvCacheDtype::HYBRID) {
            kv_hyb_.k_rot    = arena_.alloc_n<int8_t>(total_kv_slots * 64u);
            kv_hyb_.k_pass   = arena_.alloc_n<uint8_t>(total_kv_slots * 96u);
            kv_hyb_.k_scales = arena_.alloc_n<uint16_t>(total_kv_slots * 8u);
            kv_hyb_.v_data   = arena_.alloc_n<uint8_t>(total_kv_slots * 128u);
            kv_hyb_.v_scales = arena_.alloc_n<uint16_t>(total_kv_slots * 8u);
            if (!kv_hyb_.k_rot || !kv_hyb_.k_pass || !kv_hyb_.k_scales ||
                !kv_hyb_.v_data || !kv_hyb_.v_scales) {
                set_err(err, "arena overflow (HYBRID KV)");
                return false;
            }
        } else {
            kc_f32_ = arena_.alloc_n<float>(total_kv_slots * static_cast<size_t>(D_));
            vc_f32_ = arena_.alloc_n<float>(total_kv_slots * static_cast<size_t>(D_));
            if (!kc_f32_ || !vc_f32_) { set_err(err, "arena overflow (FP32 KV)"); return false; }
        }

        // ---- Sub-allocate contiguous active recurrent state region ----
        d_state_region_   = nullptr;
        d_ssm_state_      = nullptr;
        d_ssm_alpha_      = nullptr;
        d_ssm_conv_state_ = nullptr;
        if (state_region_bytes_ > 0) {
            d_state_region_ = static_cast<char*>(arena_.alloc(state_region_bytes_));
            if (!d_state_region_) { set_err(err, "arena overflow (SSM state)"); return false; }
            d_ssm_state_      = reinterpret_cast<uint16_t*>(d_state_region_);
            d_ssm_alpha_      = reinterpret_cast<float*>(d_state_region_ + ssm_state_bytes_);
            d_ssm_conv_state_ = reinterpret_cast<float*>(d_state_region_ + ssm_state_bytes_ + ssm_alpha_bytes_);
        }

        // ---- Sub-allocate activation scratchpads ----
        d_x_  = arena_.alloc_n<float>(H_);
        d_xn_ = arena_.alloc_n<float>(H_);
        if (num_ssm_ > 0) {
            d_qkv_     = arena_.alloc_n<float>(lin_conv_dim_);
            d_z_       = arena_.alloc_n<float>(lin_val_dim_);
            d_ba_      = arena_.alloc_n<float>(2 * lin_nv_);
            d_ssm_out_ = arena_.alloc_n<float>(lin_val_dim_);
        }
        if (num_full_attn_ > 0) {
            d_q_         = arena_.alloc_n<float>(q_dim);
            d_attn_gate_ = arena_.alloc_n<float>(q_dim);
            d_k_         = arena_.alloc_n<float>(kv_dim);
            d_v_         = arena_.alloc_n<float>(kv_dim);
            d_attn_      = arena_.alloc_n<float>(q_dim);
            d_part_o_    = arena_.alloc_n<float>(static_cast<size_t>(nH_) * max_splits * D_);
            d_part_m_    = arena_.alloc_n<float>(static_cast<size_t>(nH_) * max_splits);
            d_part_l_    = arena_.alloc_n<float>(static_cast<size_t>(nH_) * max_splits);
            d_inv_freq_  = arena_.alloc_n<double>(mxw_cuda::kQwen35AttnRotPairs);
            const size_t cs_rows = static_cast<size_t>(std::max({4, prefill_chunk_}));
            d_cs_        = arena_.alloc_n<float>(cs_rows * mxw_cuda::kQwen35AttnRotDim);
        }
        d_ffn_            = arena_.alloc_n<float>(I_);
        d_logits_         = arena_.alloc_n<float>(V_);
        d_ptok_           = arena_.alloc_n<uint32_t>(max_seq_);
        d_pen_tokens_     = arena_.alloc_n<uint32_t>(max_seq_);
        d_argmax_         = arena_.alloc_n<int>(1);
        d_sample_         = arena_.alloc_n<int>(1);
        d_vsample_        = arena_.alloc_n<int>(4);
        d_lmhead_scratch_ = static_cast<mxw_cuda::LmHeadArgmaxScratch*>(
            arena_.alloc(sizeof(mxw_cuda::LmHeadArgmaxScratch)));
        d_sample_scratch_ = static_cast<mxw_cuda::SampleScratch*>(arena_.alloc(sizeof(mxw_cuda::SampleScratch)));

        if (!d_x_ || !d_xn_ || !d_ffn_ || !d_logits_ || !d_ptok_ || !d_pen_tokens_ ||
            !d_argmax_ || !d_sample_ || !d_vsample_ || !d_lmhead_scratch_ || !d_sample_scratch_) {
            set_err(err, "arena overflow (decode activations)");
            return false;
        }
        if (num_ssm_ > 0 && (!d_qkv_ || !d_z_ || !d_ba_ || !d_ssm_out_)) {
            set_err(err, "arena overflow (DeltaNet activations)");
            return false;
        }
        if (num_full_attn_ > 0 && (!d_q_ || !d_attn_gate_ || !d_k_ || !d_v_ || !d_attn_ ||
                                   !d_part_o_ || !d_part_m_ || !d_part_l_ || !d_inv_freq_ || !d_cs_)) {
            set_err(err, "arena overflow (Attention activations)");
            return false;
        }

        // Dedicated persistent SpecDec Verify Rollback-Log buffers
        if (can_verify_batch_ && num_ssm_ > 0) {
            d_verify_conv_ring_  = arena_.alloc_n<float>(static_cast<size_t>(num_ssm_) * mxw_cuda::kQwen35ConvRingRows * lin_conv_dim_);
            d_verify_replay_qkv_ = arena_.alloc_n<float>(static_cast<size_t>(num_ssm_) * 4u * lin_conv_dim_);
            d_verify_replay_ba_  = arena_.alloc_n<float>(static_cast<size_t>(num_ssm_) * 4u * (2 * lin_nv_));
            d_ssm_a_log_all_     = arena_.alloc_n<float>(static_cast<size_t>(num_ssm_) * lin_nv_);
            d_ssm_dt_bias_all_   = arena_.alloc_n<float>(static_cast<size_t>(num_ssm_) * lin_nv_);
            if (!d_verify_conv_ring_ || !d_verify_replay_qkv_ || !d_verify_replay_ba_ ||
                !d_ssm_a_log_all_ || !d_ssm_dt_bias_all_) {
                set_err(err, "arena overflow (verify rollback buffers)");
                return false;
            }
            // Pack contiguous A_log_all & dt_bias_all for single-launch deltanet_commit_verify_f32
            for (int l = 0; l < L_; ++l) {
                const auto& w = layers_[l];
                if (w.layer_type == MXW_LAYER_GATED_DELTANET) {
                    const size_t off_p = static_cast<size_t>(w.ssm_idx) * static_cast<size_t>(lin_nv_);
                    CK35(cudaMemcpyAsync(d_ssm_a_log_all_ + off_p, w.ssm_a_log,
                                         static_cast<size_t>(lin_nv_) * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream_), "D2D ssm_a_log_all");
                    CK35(cudaMemcpyAsync(d_ssm_dt_bias_all_ + off_p, w.ssm_dt_bias,
                                         static_cast<size_t>(lin_nv_) * sizeof(float),
                                         cudaMemcpyDeviceToDevice, stream_), "D2D ssm_dt_bias_all");
                }
            }
        }

        // Prefill + Verify shared persistent & Union-Slab views (all 256-byte aligned)
        if (px_rows > 0) {
            d_px_    = arena_.alloc_n<float>(px_rows * H_);
            d_pxn_   = arena_.alloc_n<float>(px_rows * H_);
            d_pslab_ = static_cast<char*>(arena_.alloc(pslab_bytes));
            if (!d_px_ || !d_pxn_ || !d_pslab_) {
                set_err(err, "arena overflow (prefill/verify slab)");
                return false;
            }
            if (prefill_chunk_ >= 8) {
                const size_t C = static_cast<size_t>(prefill_chunk_);
                if (num_ssm_ > 0) {
                    size_t off = 0;
                    d_pqkv_     = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * lin_conv_dim_ * sizeof(float));
                    d_pz_       = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * lin_val_dim_  * sizeof(float));
                    d_pba_      = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * (2 * lin_nv_) * sizeof(float));
                    d_pssm_out_ = reinterpret_cast<float*>(d_pslab_ + off);
                }
                if (num_full_attn_ > 0) {
                    size_t off = 0;
                    d_pq_    = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * q_dim  * sizeof(float));
                    d_pgate_ = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * q_dim  * sizeof(float));
                    d_pk_    = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * kv_dim * sizeof(float));
                    d_pv_    = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * kv_dim * sizeof(float));
                    d_pattn_ = reinterpret_cast<float*>(d_pslab_ + off);
                }
                {
                    size_t off = 0;
                    d_pffn_gate_ = reinterpret_cast<float*>(d_pslab_ + off); off += au(C * I_ * sizeof(float));
                    d_pffn_up_   = reinterpret_cast<float*>(d_pslab_ + off);
                }
            }
            if (can_verify_batch_) {
                d_vx_  = d_px_;
                d_vxn_ = d_pxn_;
                if (num_ssm_ > 0) {
                    size_t off = 0;
                    d_vz_       = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * lin_val_dim_ * sizeof(float));
                    d_vssm_out_ = reinterpret_cast<float*>(d_pslab_ + off);
                }
                if (num_full_attn_ > 0) {
                    size_t off = 0;
                    d_vq_      = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * q_dim  * sizeof(float));
                    d_vgate_   = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * q_dim  * sizeof(float));
                    d_vk_      = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * kv_dim * sizeof(float));
                    d_vv_      = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * kv_dim * sizeof(float));
                    d_vattn_   = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * q_dim  * sizeof(float));
                    d_vpart_o_ = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * static_cast<size_t>(nH_) * max_splits * D_ * sizeof(float));
                    d_vpart_m_ = reinterpret_cast<float*>(d_pslab_ + off); off += au(4u * static_cast<size_t>(nH_) * max_splits * sizeof(float));
                    d_vpart_l_ = reinterpret_cast<float*>(d_pslab_ + off);
                }
                d_vffn_    = reinterpret_cast<float*>(d_pslab_);
                d_vlogits_ = reinterpret_cast<float*>(d_pslab_); // written ONLY after Layer L-1!
            }
        }

        // Precompute Partial-RoPE inverse frequencies on host and upload once
        if (num_full_attn_ > 0) {
            double h_inv[mxw_cuda::kQwen35AttnRotPairs];
            const double base = static_cast<double>(theta_);
            for (int j = 0; j < mxw_cuda::kQwen35AttnRotPairs; ++j) {
                h_inv[j] = 1.0 / std::pow(base, static_cast<double>(2 * j) /
                                                static_cast<double>(mxw_cuda::kQwen35AttnRotDim));
            }
            CK35(cudaMemcpyAsync(d_inv_freq_, h_inv, sizeof(h_inv), cudaMemcpyHostToDevice, stream_),
                 "H2D inv_freq");
        }

        // Host penalty tracking arrays
        h_history_.assign(max_seq_, kInvalidToken);
        seen_stamp_.assign(V_, 0u);
        seen_epoch_ = 1u;

        // GPU-resident hybrid drafter buffers (inside Single-Arena)
        d_draft_hist_ = static_cast<uint32_t*>(arena_.alloc((static_cast<size_t>(max_seq_) + 8u) * sizeof(uint32_t)));
        d_draft_out_  = static_cast<uint32_t*>(arena_.alloc(4u * sizeof(uint32_t)));
        if (!d_draft_hist_ || !d_draft_out_) { set_err(err, "arena overflow (drafter)"); return false; }
        d_ngram_buckets_    = nullptr;
        ngram_buckets_mask_ = 0u;
        ngram_active_vocab_ = static_cast<uint32_t>(valid_vocab_ > 0 ? valid_vocab_ : V_);
        if (has_ngram_table) {
            d_ngram_buckets_ = static_cast<uint2*>(arena_.alloc(mxw_cuda::kMxngTableBytes));
            if (!d_ngram_buckets_) { set_err(err, "arena overflow (ngram table)"); return false; }
            mxw_cuda::PinnedStaging ng_stage;
            CK35(ng_stage.init(), "PinnedStaging init (mxng)");
            FILE* nf = std::fopen(ngram_path.c_str(), "rb");
            if (!nf || fseeko(nf, static_cast<off_t>(mxw_cuda::kMxngHeaderBytes), SEEK_SET) != 0 ||
                std::fread(ng_stage.half(0), 1, mxw_cuda::kMxngTableBytes, nf) != mxw_cuda::kMxngTableBytes) {
                if (nf) std::fclose(nf);
                set_err(err, "failed to read MXNG table payload");
                return false;
            }
            std::fclose(nf);
            CK35(cudaMemcpyAsync(d_ngram_buckets_, ng_stage.half(0), mxw_cuda::kMxngTableBytes,
                                 cudaMemcpyHostToDevice, stream_), "H2D MXNG table");
            CK35(cudaStreamSynchronize(stream_), "H2D MXNG sync");
            ngram_buckets_mask_ = ng_hdr.num_buckets - 1u;
            if (ng_hdr.active_vocab > 0u && ng_hdr.active_vocab <= static_cast<uint32_t>(V_)) {
                ngram_active_vocab_ = ng_hdr.active_vocab;
            }
        }

        // Memory breakdown (kv_cache_bytes includes KV cache + 50.25 MiB active SSM state)
        mem_.weights_bytes     = weights_bytes;
        mem_.kv_cache_bytes    = kv_bytes + state_region_bytes_;
        mem_.activations_bytes = arena_.capacity() - mem_.weights_bytes - mem_.kv_cache_bytes;

        loaded_ = true;
        reset_kv_cache();
        // Warm up CUDA module cubin pages during load() so lazy driver mapping does not
        // appear as a runtime allocation after load().
        if (can_verify_batch_) {
            const uint32_t dummy_toks[4] = {0u, 0u, 0u, 0u};
            const SamplingParams dummy_sp{};
            uint32_t dummy_out[4] = {0u, 0u, 0u, 0u};
            forward_token(0u, 0, true, nullptr);
            reset_kv_cache();
            for (int b = 2; b <= 4; ++b) {
                forward_verify_sample(dummy_toks, b, 0, dummy_sp, nullptr, 0, dummy_out, nullptr);
                reset_kv_cache();
            }
            if (prefill_chunk_ >= 33 && max_seq_ >= 33) {
                std::vector<uint32_t> ptoks(33, 0u);
                prefill(ptoks.data(), 33, 0, nullptr);
                reset_kv_cache();
            }
            uint32_t dummy_drafts[3] = {0u, 0u, 0u};
            (void)draft_tokens(0u, 3, 0, dummy_drafts);
        }
        CK35(cudaStreamSynchronize(stream_), "load sync");
        return true;
    }

    void reset_kv_cache() override {
        if (!loaded_) return;
        if (state_region_bytes_ > 0 && d_state_region_) {
            cudaMemsetAsync(d_state_region_, 0, state_region_bytes_, stream_);
            if (num_ssm_ > 0 && d_ssm_alpha_) {
                mxw_cuda::deltanet_alpha_init_f32(d_ssm_alpha_, num_ssm_ * lin_nv_, stream_);
            }
        }
        if (d_sample_scratch_) {
            cudaMemsetAsync(d_sample_scratch_, 0, sizeof(mxw_cuda::SampleScratch), stream_);
        }
        history_len_ = 0;
        draft_hist_start_ = 0u;
        draft_hist_len_   = 0u;
        pen_unique_count_ = 0;
        pen_synced_count_ = 0;
        pen_dirty_ = true;
        snapshot_valid_ = false;
        snapshot_history_len_ = 0;
        sample_counter_ = 0;
        last_seed_ = ~0ull;
        verify_pending_ = false;
        logits_valid_ = false;
    }

    bool save_state_snapshot() override {
        if (!loaded_ || verify_pending_) return false;
        if (state_region_bytes_ > 0) {
            if (cudaMemcpyAsync(h_state_snap_, d_state_region_, state_region_bytes_,
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                return false;
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        }
        snapshot_valid_          = true;
        snapshot_history_len_    = history_len_;
        snapshot_sample_counter_ = sample_counter_;
        snapshot_last_seed_      = last_seed_;
        return true;
    }

    bool restore_state_snapshot() override {
        if (!loaded_ || !snapshot_valid_) return false;
        if (state_region_bytes_ > 0) {
            if (cudaMemcpyAsync(d_state_region_, h_state_snap_, state_region_bytes_,
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                return false;
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        }
        history_len_    = snapshot_history_len_;
        sample_counter_ = snapshot_sample_counter_;
        last_seed_      = snapshot_last_seed_;
        pen_dirty_      = true;
        verify_pending_ = false;
        logits_valid_   = false;
        return true;
    }

    struct SessionBlobHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t seq_len;
        uint32_t kv_dtype;
        uint32_t num_full_attn;
        uint32_t n_kv;
        uint32_t head_dim;
        uint32_t vocab_size;
        uint32_t num_ssm;
        uint32_t lin_nv;
        uint32_t lin_dk;
        uint32_t lin_dv;
        uint32_t lin_k;
        uint32_t reserved;
        uint64_t state_region_bytes;
        uint64_t kv_payload_bytes;
        uint64_t history_bytes;
    };
    static constexpr uint32_t kSessionBlobMagic   = 0x3553584Du; // "MXS5"
    static constexpr uint32_t kSessionBlobVersion = 3u; // v3: FP16 DeltaNet state + FP32 alpha_head

    bool export_session_state(uint32_t seq_len,
                              std::vector<uint8_t>& out_blob,
                              std::string* err = nullptr) const override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (verify_pending_) { set_err(err, "cannot export session state while verify is pending"); return false; }
        if (seq_len == 0 || seq_len > static_cast<uint32_t>(max_seq_)) {
            set_err(err, "export_session_state: seq_len out of range");
            return false;
        }
        if (seq_len != static_cast<uint32_t>(history_len_)) {
            set_err(err, "export_session_state: seq_len != history_len");
            return false;
        }
        if (kv_dtype_ != KvCacheDtype::HYBRID && kv_dtype_ != KvCacheDtype::FP32) {
            set_err(err, "export_session_state: unsupported kv_dtype");
            return false;
        }

        const size_t kv_heads = static_cast<size_t>(num_full_attn_) * static_cast<size_t>(nKV_);
        const size_t sl       = static_cast<size_t>(seq_len);
        size_t kv_payload_bytes = 0;
        if (kv_dtype_ == KvCacheDtype::HYBRID) {
            kv_payload_bytes = kv_heads * sl * (64u + 96u + 16u + 128u + 16u);
        } else {
            kv_payload_bytes = 2u * kv_heads * sl * static_cast<size_t>(D_) * sizeof(float);
        }
        const size_t history_bytes = sl * sizeof(uint32_t);
        const size_t total_bytes   = sizeof(SessionBlobHeader) + state_region_bytes_ + kv_payload_bytes + history_bytes;

        out_blob.resize(total_bytes);
        SessionBlobHeader sh{};
        sh.magic              = kSessionBlobMagic;
        sh.version            = kSessionBlobVersion;
        sh.seq_len            = seq_len;
        sh.kv_dtype           = static_cast<uint32_t>(kv_dtype_);
        sh.num_full_attn      = static_cast<uint32_t>(num_full_attn_);
        sh.n_kv               = static_cast<uint32_t>(nKV_);
        sh.head_dim           = static_cast<uint32_t>(D_);
        sh.vocab_size         = static_cast<uint32_t>(V_);
        sh.num_ssm            = static_cast<uint32_t>(num_ssm_);
        sh.lin_nv             = static_cast<uint32_t>(lin_nv_);
        sh.lin_dk             = static_cast<uint32_t>(lin_dk_);
        sh.lin_dv             = static_cast<uint32_t>(lin_dv_);
        sh.lin_k              = static_cast<uint32_t>(lin_k_);
        sh.reserved           = 0u;
        sh.state_region_bytes = static_cast<uint64_t>(state_region_bytes_);
        sh.kv_payload_bytes   = static_cast<uint64_t>(kv_payload_bytes);
        sh.history_bytes      = static_cast<uint64_t>(history_bytes);
        std::memcpy(out_blob.data(), &sh, sizeof(sh));

        uint8_t* dst = out_blob.data() + sizeof(sh);
        if (state_region_bytes_ > 0) {
            CK35(cudaMemcpyAsync(dst, d_state_region_, state_region_bytes_,
                                 cudaMemcpyDeviceToHost, stream_), "export D2H SSM state");
            dst += state_region_bytes_;
        }

        if (kv_heads > 0) {
            const size_t ms = static_cast<size_t>(max_seq_);
            auto copy_plane_d2h = [&](const void* src_dev, size_t slot_bytes, const char* label) -> bool {
                const size_t width  = sl * slot_bytes;
                const size_t spitch = ms * slot_bytes;
                CK35(cudaMemcpy2DAsync(dst, width, src_dev, spitch, width, kv_heads,
                                       cudaMemcpyDeviceToHost, stream_), label);
                dst += width * kv_heads;
                return true;
            };
            if (kv_dtype_ == KvCacheDtype::HYBRID) {
                if (!copy_plane_d2h(kv_hyb_.k_rot,    64u,  "export D2H k_rot"))    return false;
                if (!copy_plane_d2h(kv_hyb_.k_pass,   96u,  "export D2H k_pass"))   return false;
                if (!copy_plane_d2h(kv_hyb_.k_scales, 16u,  "export D2H k_scales")) return false;
                if (!copy_plane_d2h(kv_hyb_.v_data,   128u, "export D2H v_data"))   return false;
                if (!copy_plane_d2h(kv_hyb_.v_scales, 16u,  "export D2H v_scales")) return false;
            } else {
                const size_t f32_slot = static_cast<size_t>(D_) * sizeof(float);
                if (!copy_plane_d2h(kc_f32_, f32_slot, "export D2H kc_f32")) return false;
                if (!copy_plane_d2h(vc_f32_, f32_slot, "export D2H vc_f32")) return false;
            }
        }

        CK35(cudaStreamSynchronize(stream_), "export_session_state sync");

        // Copy token history for exact presence/repetition penalty parity after restore.
        uint32_t* h_dst = reinterpret_cast<uint32_t*>(dst);
        const size_t avail_hist = (history_len_ > 0) ? static_cast<size_t>(history_len_) : 0u;
        const size_t copy_hist  = std::min(sl, avail_hist);
        if (copy_hist > 0) {
            std::memcpy(h_dst, h_history_.data(), copy_hist * sizeof(uint32_t));
        }
        if (copy_hist < sl) {
            std::fill(h_dst + copy_hist, h_dst + sl, kInvalidToken);
        }
        return true;
    }

    bool import_session_state(uint32_t seq_len,
                              const uint8_t* blob,
                              size_t blob_bytes,
                              std::string* err = nullptr) override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (!blob || blob_bytes < sizeof(SessionBlobHeader)) {
            set_err(err, "import_session_state: blob too small");
            return false;
        }
        SessionBlobHeader sh{};
        std::memcpy(&sh, blob, sizeof(sh));
        if (sh.magic != kSessionBlobMagic || sh.version != kSessionBlobVersion) {
            set_err(err, "import_session_state: invalid blob magic or version");
            return false;
        }
        if (sh.seq_len != seq_len || seq_len == 0 || seq_len > static_cast<uint32_t>(max_seq_)) {
            set_err(err, "import_session_state: seq_len mismatch or out of range");
            return false;
        }
        if (sh.kv_dtype != static_cast<uint32_t>(kv_dtype_) ||
            sh.num_full_attn != static_cast<uint32_t>(num_full_attn_) ||
            sh.n_kv != static_cast<uint32_t>(nKV_) ||
            sh.head_dim != static_cast<uint32_t>(D_) ||
            sh.vocab_size != static_cast<uint32_t>(V_) ||
            sh.num_ssm != static_cast<uint32_t>(num_ssm_) ||
            sh.lin_nv != static_cast<uint32_t>(lin_nv_) ||
            sh.lin_dk != static_cast<uint32_t>(lin_dk_) ||
            sh.lin_dv != static_cast<uint32_t>(lin_dv_) ||
            sh.lin_k != static_cast<uint32_t>(lin_k_)) {
            set_err(err, "import_session_state: engine geometry, SSM dims, or kv_dtype mismatch");
            return false;
        }

        const size_t kv_heads = static_cast<size_t>(num_full_attn_) * static_cast<size_t>(nKV_);
        const size_t sl       = static_cast<size_t>(seq_len);
        const size_t expected_kv_bytes =
            (kv_dtype_ == KvCacheDtype::HYBRID)
                ? (kv_heads * sl * (64u + 96u + 16u + 128u + 16u))
                : (2u * kv_heads * sl * static_cast<size_t>(D_) * sizeof(float));
        const size_t expected_hist_bytes = sl * sizeof(uint32_t);
        const size_t expected_total =
            sizeof(SessionBlobHeader) + state_region_bytes_ + expected_kv_bytes + expected_hist_bytes;
        if (sh.state_region_bytes != static_cast<uint64_t>(state_region_bytes_) ||
            sh.kv_payload_bytes != static_cast<uint64_t>(expected_kv_bytes) ||
            sh.history_bytes != static_cast<uint64_t>(expected_hist_bytes) ||
            blob_bytes != expected_total) {
            set_err(err, "import_session_state: blob payload size mismatch");
            return false;
        }

        // Validate all imported history token IDs BEFORE mutating live engine state.
        const uint32_t* h_check = reinterpret_cast<const uint32_t*>(
            blob + sizeof(SessionBlobHeader) + state_region_bytes_ + expected_kv_bytes);
        for (size_t i = 0; i < sl; ++i) {
            if (h_check[i] >= static_cast<uint32_t>(V_)) {
                set_err(err, "import_session_state: history token ID out of range");
                return false;
            }
        }

        reset_kv_cache();

        const uint8_t* src = blob + sizeof(SessionBlobHeader);
        if (state_region_bytes_ > 0) {
            CK35(cudaMemcpyAsync(d_state_region_, src, state_region_bytes_,
                                 cudaMemcpyHostToDevice, stream_), "import H2D SSM state");
            src += state_region_bytes_;
        }

        if (kv_heads > 0) {
            const size_t ms = static_cast<size_t>(max_seq_);
            auto copy_plane_h2d = [&](void* dst_dev, size_t slot_bytes, const char* label) -> bool {
                const size_t width  = sl * slot_bytes;
                const size_t dpitch = ms * slot_bytes;
                CK35(cudaMemcpy2DAsync(dst_dev, dpitch, src, width, width, kv_heads,
                                       cudaMemcpyHostToDevice, stream_), label);
                src += width * kv_heads;
                return true;
            };
            if (kv_dtype_ == KvCacheDtype::HYBRID) {
                if (!copy_plane_h2d(kv_hyb_.k_rot,    64u,  "import H2D k_rot"))    return false;
                if (!copy_plane_h2d(kv_hyb_.k_pass,   96u,  "import H2D k_pass"))   return false;
                if (!copy_plane_h2d(kv_hyb_.k_scales, 16u,  "import H2D k_scales")) return false;
                if (!copy_plane_h2d(kv_hyb_.v_data,   128u, "import H2D v_data"))   return false;
                if (!copy_plane_h2d(kv_hyb_.v_scales, 16u,  "import H2D v_scales")) return false;
            } else {
                const size_t f32_slot = static_cast<size_t>(D_) * sizeof(float);
                if (!copy_plane_h2d(kc_f32_, f32_slot, "import H2D kc_f32")) return false;
                if (!copy_plane_h2d(vc_f32_, f32_slot, "import H2D vc_f32")) return false;
            }
        }

        CK35(cudaStreamSynchronize(stream_), "import_session_state sync");

        const uint32_t* h_src = reinterpret_cast<const uint32_t*>(src);
        std::memcpy(h_history_.data(), h_src, expected_hist_bytes);
        history_len_      = static_cast<int>(seq_len);
        draft_hist_start_ = seq_len;
        draft_hist_len_   = seq_len;
        pen_dirty_        = true;
        return true;
    }

    const MxwHeader&  model_config() const override { return hdr_; }
    EngineMemoryUsage memory_usage() const override { return mem_; }
    BackendKind       backend_kind() const override { return BackendKind::CUDA; }

    bool forward_token(uint32_t token, uint32_t pos, bool compute_logits, std::string* err) override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (token >= static_cast<uint32_t>(V_)) { set_err(err, "token out of range"); return false; }
        if (pos >= static_cast<uint32_t>(max_seq_)) { set_err(err, "pos out of range"); return false; }
        discard_pending_verify();

        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const int q_dim  = nH_ * D_;
        const int kv_dim = nKV_ * D_;
        const size_t ssm_layer_elems  = static_cast<size_t>(lin_nv_) * lin_dk_ * lin_dv_;
        const size_t conv_layer_elems = static_cast<size_t>(lin_hist_) * lin_conv_dim_;
        const size_t kv_f32_layer     = static_cast<size_t>(nKV_) * max_seq_ * D_;

        CK35(K::embed_lookup_v3(embed_, static_cast<int>(token), d_x_, V_, H_, st), "embed_lookup_v3");
        if (num_full_attn_ > 0) {
            CK35(K::rope_table_qwen35(static_cast<int>(pos), d_inv_freq_, d_cs_, st), "rope_table_qwen35");
        }

        for (int l = 0; l < L_; ++l) {
            const Qwen35LayerW& w = layers_[l];
            CK35(K::rmsnorm_zc_f32(d_x_, w.in_norm, d_xn_, H_, eps_, st), "in_norm");

            if (w.layer_type == MXW_LAYER_GATED_DELTANET) {
                float* cstate    = d_ssm_conv_state_ + static_cast<size_t>(w.ssm_idx) * conv_layer_elems;
                uint16_t* sstate = d_ssm_state_      + static_cast<size_t>(w.ssm_idx) * ssm_layer_elems;
                float* salpha    = d_ssm_alpha_      + static_cast<size_t>(w.ssm_idx) * static_cast<size_t>(lin_nv_);
                if (w.ssm_in_qkv.dtype == MXW_DTYPE_Q4_K32) {
                    CK35(K::gemv_q4_conv1d_silu_k4_v3_f32(w.ssm_in_qkv, d_xn_, w.ssm_conv1d, w.ssm_conv_bias,
                                                          cstate, d_qkv_, lin_conv_dim_, H_, st), "ssm_qkv_conv1d");
                    CK35(K::gemv_pair_v3_f32(w.ssm_in_z, w.ssm_in_ba, d_xn_, d_z_, d_ba_,
                                             lin_val_dim_, 2 * lin_nv_, H_, st), "ssm_in_z_ba");
                } else {
                    CK35(K::gemv_pair_v3_f32(w.ssm_in_qkv, w.ssm_in_z, d_xn_, d_qkv_, d_z_,
                                             lin_conv_dim_, lin_val_dim_, H_, st), "ssm_in_qkv_z");
                    CK35(K::gemv_v3_f32(w.ssm_in_ba,  d_xn_, nullptr, nullptr, d_ba_,  2 * lin_nv_,   H_, eps_, st), "ssm_in_ba");
                    CK35(K::conv1d_silu_k4_decode_f32(d_qkv_, w.ssm_conv1d, w.ssm_conv_bias,
                                                      cstate, d_qkv_, lin_conv_dim_, st), "conv1d_decode");
                }
                CK35(K::deltanet_recurrence_f32(d_qkv_, d_ba_, w.ssm_a_log, w.ssm_dt_bias,
                                                sstate, salpha, d_ssm_out_, 1, true, 1e-6f, st,
                                                lin_nk_, lin_nv_, lin_dk_, lin_dv_), "deltanet_rec");
                CK35(K::deltanet_rmsnorm_gated_silu_f32(d_ssm_out_, d_z_, w.ssm_norm, d_ssm_out_,
                                                        1, eps_, st, lin_nv_, lin_dv_, w.ssm_norm_per_head), "deltanet_norm");
                CK35(K::gemv_v3_f32(w.ssm_out_proj, d_ssm_out_, nullptr, d_x_, d_x_,
                                    H_, lin_val_dim_, eps_, st), "ssm_out_proj");
            } else {
                CK35(K::gemv_pair_v3_f32(w.q_proj, w.attn_gate_proj, d_xn_, d_q_, d_attn_gate_,
                                         q_dim, q_dim, H_, st), "q_gate_proj");
                CK35(K::gemv_pair_v3_f32(w.k_proj, w.v_proj, d_xn_, d_k_, d_v_,
                                         kv_dim, kv_dim, H_, st), "kv_proj");

                if (kv_dtype_ == KvCacheDtype::HYBRID) {
                    const HybridKvPointers kv_l = kv_hyb_.layer_view(w.kv_idx, nKV_, max_seq_);
                    CK35(K::qknorm_partial_rope_kv_hybrid_v3(d_q_, d_k_, d_v_, w.q_norm, w.k_norm,
                                                             d_cs_, kv_l, static_cast<int>(pos), 1,
                                                             max_seq_, nH_, nKV_, eps_, st), "qknorm_kv_hyb");
                    CK35(K::attention_decode_d256_hybrid_v3(d_q_, kv_l, d_attn_gate_, d_attn_,
                                                            d_part_o_, d_part_m_, d_part_l_,
                                                            static_cast<int>(pos) + 1, max_seq_,
                                                            nH_, nKV_, st), "attn_dec_hyb");
                } else {
                    float* kc_l = kc_f32_ + static_cast<size_t>(w.kv_idx) * kv_f32_layer;
                    float* vc_l = vc_f32_ + static_cast<size_t>(w.kv_idx) * kv_f32_layer;
                    CK35(K::qknorm_partial_rope_kv_f32_v3(d_q_, d_k_, d_v_, w.q_norm, w.k_norm,
                                                          d_cs_, kc_l, vc_l, static_cast<int>(pos), 1,
                                                          max_seq_, nH_, nKV_, eps_, st), "qknorm_kv_f32");
                    CK35(K::attention_decode_d256_f32_v3(d_q_, kc_l, vc_l, d_attn_gate_, d_attn_,
                                                         d_part_o_, d_part_m_, d_part_l_,
                                                         static_cast<int>(pos) + 1, max_seq_,
                                                         nH_, nKV_, st), "attn_dec_f32");
                }
                CK35(K::gemv_v3_f32(w.o_proj, d_attn_, nullptr, d_x_, d_x_, H_, q_dim, eps_, st), "o_proj");
            }

            // SwiGLU FFN with fused (1+w) post_attn_norm prolog + fused residual epilog
            CK35(K::gateup_swiglu_v3_f32(w.gate_proj, w.up_proj, d_x_, w.post_norm, d_ffn_,
                                         I_, H_, eps_, st), "gateup_swiglu");
            if (w.down_hi_k > 0) {
                if (w.down_proj_hi.dtype == MXW_DTYPE_Q4_K32 && w.down_proj.dtype == MXW_DTYPE_CF3_300) {
                    CK35(K::gemv_split_down_v3_f32(w.down_proj_hi, w.down_proj, d_ffn_, d_x_, d_x_,
                                                   H_, w.down_hi_k, I_ - w.down_hi_k, st), "down_proj_split");
                } else {
                    CK35(K::gemv_v3_f32(w.down_proj_hi, d_ffn_, nullptr, d_x_, d_x_, H_, w.down_hi_k, eps_, st), "down_proj_hi");
                    CK35(K::gemv_v3_f32(w.down_proj, d_ffn_ + w.down_hi_k, nullptr, d_x_, d_x_, H_, I_ - w.down_hi_k, eps_, st), "down_proj");
                }
            } else {
                CK35(K::gemv_v3_f32(w.down_proj, d_ffn_, nullptr, d_x_, d_x_, H_, I_, eps_, st), "down_proj");
            }
        }

        if (compute_logits) {
            CK35(K::rmsnorm_zc_f32(d_x_, final_norm_, d_xn_, H_, eps_, st), "final_norm");
            CK35(K::lmhead_tiered_v3_f32(lm_head_, d_xn_, d_logits_, V_, H_, st,
                                         d_argmax_, d_lmhead_scratch_, true, valid_vocab_), "lmhead_v3");
            logits_valid_ = true;
        } else {
            logits_valid_ = false;
        }
        record_token(token, pos);
        if (d_draft_hist_ && h_tokens_) {
            h_tokens_[pos] = token;
            CK35(cudaMemcpyAsync(d_draft_hist_ + pos, h_tokens_ + pos, sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, st), "H2D draft_hist token");
            if (pos == 0u) draft_hist_start_ = 0u;
            draft_hist_len_ = pos + 1u;
        }
        return true;
    }

    bool prefill(const uint32_t* tokens, size_t count, uint32_t start_pos, std::string* err) override {
        if (!loaded_) { set_err(err, "engine not loaded"); return false; }
        if (count == 0) return true;
        if (!tokens) { set_err(err, "null tokens"); return false; }
        if (static_cast<size_t>(start_pos) + count > static_cast<size_t>(max_seq_)) {
            set_err(err, "pos out of range");
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] >= static_cast<uint32_t>(V_)) { set_err(err, "token out of range"); return false; }
        }
        discard_pending_verify();

        static constexpr int kMinChunk = 8;
        if (prefill_chunk_ < kMinChunk || count < static_cast<size_t>(kMinChunk)) {
            for (size_t i = 0; i < count; ++i) {
                if (!forward_token(tokens[i], start_pos + static_cast<uint32_t>(i),
                                   /*compute_logits=*/(i + 1 == count), err)) {
                    return false;
                }
            }
            CK35(cudaStreamSynchronize(stream_), "prefill fallback sync");
            return true;
        }

        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const int q_dim  = nH_ * D_;
        const int kv_dim = nKV_ * D_;
        const size_t ssm_layer_elems  = static_cast<size_t>(lin_nv_) * lin_dk_ * lin_dv_;
        const size_t conv_layer_elems = static_cast<size_t>(lin_hist_) * lin_conv_dim_;
        const size_t kv_f32_layer     = static_cast<size_t>(nKV_) * max_seq_ * D_;

        // Single H2D copy of all prompt tokens before chunk loop (zero stalls between chunks)
        std::memcpy(h_tokens_, tokens, count * sizeof(uint32_t));
        CK35(cudaMemcpyAsync(d_ptok_, h_tokens_, count * sizeof(uint32_t),
                             cudaMemcpyHostToDevice, st), "H2D prefill tokens");
        if (d_draft_hist_) {
            CK35(cudaMemcpyAsync(d_draft_hist_ + start_pos, h_tokens_, count * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, st), "H2D draft_hist prefill");
            if (start_pos == 0u) draft_hist_start_ = 0u;
            draft_hist_len_ = start_pos + static_cast<uint32_t>(count);
        }

        for (size_t off = 0; off < count; ) {
            const int C = static_cast<int>(std::min<size_t>(count - off, static_cast<size_t>(prefill_chunk_)));
            const uint32_t chunk_pos = start_pos + static_cast<uint32_t>(off);
            const bool is_last = (off + static_cast<size_t>(C) == count);

            if (C < kMinChunk) {
                for (int i = 0; i < C; ++i) {
                    const bool compute_logits = is_last && (i + 1 == C);
                    if (!forward_token(tokens[off + static_cast<size_t>(i)],
                                       chunk_pos + static_cast<uint32_t>(i), compute_logits, err)) {
                        return false;
                    }
                }
                off += static_cast<size_t>(C);
                continue;
            }

            CK35(K::embed_lookup_batched_v3(embed_, d_ptok_ + off, d_px_, C, V_, H_, st), "embed_batched_v3");
            if (num_full_attn_ > 0) {
                CK35(K::rope_table_qwen35_batched(static_cast<int>(chunk_pos), C, d_inv_freq_, d_cs_, st),
                     "rope_batched_qwen35");
            }

            for (int l = 0; l < L_; ++l) {
                const Qwen35LayerW& w = layers_[l];
                CK35(K::rmsnorm_zc_batched_f32(d_px_, w.in_norm, d_pxn_, C, H_, eps_, st), "in_norm_b");

                if (w.layer_type == MXW_LAYER_GATED_DELTANET) {
                    CK35(K::gemm_v3_f32(w.ssm_in_qkv, d_pxn_, d_pqkv_, nullptr, lin_conv_dim_, C, H_, st), "p_ssm_qkv");
                    CK35(K::gemm_v3_f32(w.ssm_in_z,   d_pxn_, d_pz_,   nullptr, lin_val_dim_,  C, H_, st), "p_ssm_z");
                    CK35(K::gemm_v3_f32(w.ssm_in_ba,  d_pxn_, d_pba_,  nullptr, 2 * lin_nv_,   C, H_, st), "p_ssm_ba");

                    float* cstate    = d_ssm_conv_state_ + static_cast<size_t>(w.ssm_idx) * conv_layer_elems;
                    uint16_t* sstate = d_ssm_state_      + static_cast<size_t>(w.ssm_idx) * ssm_layer_elems;
                    float* salpha    = d_ssm_alpha_      + static_cast<size_t>(w.ssm_idx) * static_cast<size_t>(lin_nv_);
                    CK35(K::conv1d_silu_k4_prefill_f32(d_pqkv_, w.ssm_conv1d, w.ssm_conv_bias,
                                                       cstate, d_pqkv_, C, lin_conv_dim_, st), "p_conv1d");
                    CK35(K::deltanet_recurrence_f32(d_pqkv_, d_pba_, w.ssm_a_log, w.ssm_dt_bias,
                                                    sstate, salpha, d_pssm_out_, C, true, 1e-6f, st,
                                                    lin_nk_, lin_nv_, lin_dk_, lin_dv_), "p_deltanet_rec");
                    CK35(K::deltanet_rmsnorm_gated_silu_f32(d_pssm_out_, d_pz_, w.ssm_norm, d_pssm_out_,
                                                            C, eps_, st, lin_nv_, lin_dv_, w.ssm_norm_per_head), "p_deltanet_norm");
                    CK35(K::gemm_v3_f32(w.ssm_out_proj, d_pssm_out_, d_px_, d_px_,
                                        H_, C, lin_val_dim_, st), "p_ssm_out");
                } else {
                    CK35(K::gemm_v3_f32(w.q_proj,         d_pxn_, d_pq_,    nullptr, q_dim,  C, H_, st), "p_q_proj");
                    CK35(K::gemm_v3_f32(w.attn_gate_proj, d_pxn_, d_pgate_, nullptr, q_dim,  C, H_, st), "p_attn_gate");
                    CK35(K::gemm_v3_f32(w.k_proj,         d_pxn_, d_pk_,    nullptr, kv_dim, C, H_, st), "p_k_proj");
                    CK35(K::gemm_v3_f32(w.v_proj,         d_pxn_, d_pv_,    nullptr, kv_dim, C, H_, st), "p_v_proj");

                    if (kv_dtype_ == KvCacheDtype::HYBRID) {
                        const HybridKvPointers kv_l = kv_hyb_.layer_view(w.kv_idx, nKV_, max_seq_);
                        CK35(K::qknorm_partial_rope_kv_hybrid_v3(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm,
                                                                 d_cs_, kv_l, static_cast<int>(chunk_pos), C,
                                                                 max_seq_, nH_, nKV_, eps_, st), "p_qknorm_hyb");
                        CK35(K::attention_prefill_d256_hybrid_v3(d_pq_, kv_l, d_pgate_, d_pattn_,
                                                                 static_cast<int>(chunk_pos), C,
                                                                 max_seq_, nH_, nKV_, st), "p_attn_hyb");
                    } else {
                        float* kc_l = kc_f32_ + static_cast<size_t>(w.kv_idx) * kv_f32_layer;
                        float* vc_l = vc_f32_ + static_cast<size_t>(w.kv_idx) * kv_f32_layer;
                        CK35(K::qknorm_partial_rope_kv_f32_v3(d_pq_, d_pk_, d_pv_, w.q_norm, w.k_norm,
                                                              d_cs_, kc_l, vc_l, static_cast<int>(chunk_pos), C,
                                                              max_seq_, nH_, nKV_, eps_, st), "p_qknorm_f32");
                        CK35(K::attention_prefill_d256_f32_v3(d_pq_, kc_l, vc_l, d_pgate_, d_pattn_,
                                                              static_cast<int>(chunk_pos), C,
                                                              max_seq_, nH_, nKV_, st), "p_attn_f32");
                    }
                    CK35(K::gemm_v3_f32(w.o_proj, d_pattn_, d_px_, d_px_, H_, C, q_dim, st), "p_o_proj");
                }

                // SwiGLU FFN (fused 128x64 gateup_swiglu for C > 32 on IQ3_300/CF3_300/CF3_K32/Q4_K32)
                CK35(K::rmsnorm_zc_batched_f32(d_px_, w.post_norm, d_pxn_, C, H_, eps_, st), "p_post_norm");
                if (C > 32 && w.gate_proj.dtype == w.up_proj.dtype &&
                    (w.gate_proj.dtype == MXW_DTYPE_IQ3_300 || w.gate_proj.dtype == MXW_DTYPE_Q4_K32 ||
                     w.gate_proj.dtype == MXW_DTYPE_CF3_300 || w.gate_proj.dtype == MXW_DTYPE_CF3_K32)) {
                    CK35(K::gemm_gateup_swiglu_v3_f32(w.gate_proj, w.up_proj, d_pxn_, d_pffn_gate_,
                                                      I_, C, H_, st), "p_gateup_swiglu");
                } else {
                    CK35(K::gemm_v3_f32(w.gate_proj, d_pxn_, d_pffn_gate_, nullptr, I_, C, H_, st), "p_gate");
                    CK35(K::gemm_v3_f32(w.up_proj,   d_pxn_, d_pffn_up_,   nullptr, I_, C, H_, st), "p_up");
                    CK35(K::swiglu_batched(d_pffn_gate_, d_pffn_up_, C * I_, st), "p_swiglu");
                }
                if (w.down_hi_k > 0) {
                    CK35(K::gemm_v3_f32(w.down_proj_hi, d_pffn_gate_, d_px_, d_px_, H_, C, w.down_hi_k, st, I_), "p_down_hi");
                    CK35(K::gemm_v3_f32(w.down_proj, d_pffn_gate_ + w.down_hi_k, d_px_, d_px_, H_, C, I_ - w.down_hi_k, st, I_), "p_down");
                } else {
                    CK35(K::gemm_v3_f32(w.down_proj, d_pffn_gate_, d_px_, d_px_, H_, C, I_, st), "p_down");
                }
            }

            if (is_last) {
                const float* last_x = d_px_ + static_cast<size_t>(C - 1) * static_cast<size_t>(H_);
                CK35(K::rmsnorm_zc_f32(last_x, final_norm_, d_xn_, H_, eps_, st), "p_final_norm");
                CK35(K::lmhead_tiered_v3_f32(lm_head_, d_xn_, d_logits_, V_, H_, st,
                                             d_argmax_, d_lmhead_scratch_, true, valid_vocab_), "p_lmhead_v3");
            }
            off += static_cast<size_t>(C);
        }

        CK35(cudaStreamSynchronize(st), "prefill sync");
        if (start_pos > static_cast<uint32_t>(history_len_)) {
            std::fill(h_history_.begin() + history_len_, h_history_.begin() + start_pos, kInvalidToken);
        }
        std::memcpy(h_history_.data() + start_pos, tokens, count * sizeof(uint32_t));
        history_len_ = static_cast<int>(start_pos + count);
        pen_dirty_ = true;
        logits_valid_ = true;
        return true;
    }

    uint32_t sample_next_token(const SamplingParams& p) override {
        if (!loaded_ || !logits_valid_) return kInvalidToken;
        if (!std::isfinite(p.temperature) || p.temperature < 0.0f ||
            !std::isfinite(p.top_p) || p.top_p < 0.0f || p.top_p > 1.0f ||
            !(p.repetition_penalty > 0.0f) || !std::isfinite(p.repetition_penalty) ||
            !std::isfinite(p.presence_penalty)) {
            return kInvalidToken;
        }

        namespace K = mxw_cuda;
        const bool penalties_active = (p.presence_penalty != 0.0f || p.repetition_penalty != 1.0f);
        const bool stochastic       = (p.temperature > 0.0f && p.top_k != 1u);
        bool penalties_applied      = false;

        if (penalties_active && history_len_ > 0) {
            if (pen_dirty_) {
                if (++seen_epoch_ == 0u) {
                    std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0u);
                    seen_epoch_ = 1u;
                }
                pen_unique_count_ = 0;
                for (int i = 0; i < history_len_; ++i) {
                    const uint32_t t = h_history_[i];
                    if (t < static_cast<uint32_t>(V_) && seen_stamp_[t] != seen_epoch_) {
                        seen_stamp_[t] = seen_epoch_;
                        h_pen_tokens_[pen_unique_count_++] = t;
                    }
                }
                pen_synced_count_ = 0;
                pen_dirty_ = false;
            }
            if (pen_synced_count_ < pen_unique_count_) {
                const size_t diff = static_cast<size_t>(pen_unique_count_ - pen_synced_count_);
                if (cudaMemcpyAsync(d_pen_tokens_ + pen_synced_count_,
                                    h_pen_tokens_ + pen_synced_count_,
                                    diff * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    return kInvalidToken;
                }
                pen_synced_count_ = pen_unique_count_;
            }
            if (pen_unique_count_ > 0) {
                if (K::apply_penalties(d_logits_, V_, d_pen_tokens_, pen_unique_count_,
                                       p.presence_penalty, p.repetition_penalty, stream_) != cudaSuccess) {
                    return kInvalidToken;
                }
                penalties_applied = true;
            }
        }

        int* src = d_argmax_;
        if (stochastic) {
            if (p.seed != last_seed_) { last_seed_ = p.seed; sample_counter_ = 0; }
            if (K::sample_logits(d_logits_, V_, p.temperature, static_cast<int>(p.top_k), p.top_p,
                                 p.seed, sample_counter_++, d_sample_, d_sample_scratch_, stream_) != cudaSuccess) {
                return kInvalidToken;
            }
            src = d_sample_;
        } else if (penalties_applied) {
            if (K::argmax_logits(d_logits_, V_, d_sample_, stream_) != cudaSuccess) {
                return kInvalidToken;
            }
            src = d_sample_;
        }

        // Only decode-path D2H transfer: 4 bytes
        if (cudaMemcpyAsync(h_scalar_, src, sizeof(int), cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            return kInvalidToken;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return kInvalidToken;
        const int tok = h_scalar_[0];
        if (tok < 0 || tok >= V_) return kInvalidToken;
        return static_cast<uint32_t>(tok);
    }

    bool copy_logits(float* out, size_t n) const override {
        if (!loaded_ || !logits_valid_ || !out || n != static_cast<size_t>(V_)) return false;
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
            set_err(err, "invalid sampling parameters");
            return false;
        }
        discard_pending_verify();
        const bool penalties_active = (sp.presence_penalty != 0.0f || sp.repetition_penalty != 1.0f);
        const bool stochastic       = (sp.temperature > 0.0f && sp.top_k != 1u);
        const bool want_argmax      = (!stochastic && !penalties_active);
        const bool write_logits     = (penalties_active || stochastic);

        bool ok = false;
        if (B == 2)      ok = forward_verify_batch_impl<2>(tokens, pos, want_argmax, write_logits, true, err);
        else if (B == 3) ok = forward_verify_batch_impl<3>(tokens, pos, want_argmax, write_logits, true, err);
        else             ok = forward_verify_batch_impl<4>(tokens, pos, want_argmax, write_logits, true, err);
        if (!ok) return false;

        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        if (d_draft_hist_ && h_tokens_) {
            std::memcpy(h_tokens_ + pos, tokens, static_cast<size_t>(B) * sizeof(uint32_t));
            CK35(cudaMemcpyAsync(d_draft_hist_ + pos, h_tokens_ + pos,
                                 static_cast<size_t>(B) * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, st), "H2D draft_hist verify");
        }

        if (penalties_active) {
            int base_n = 0;
            const bool use_external = (rep_history != nullptr);
            if (use_external) {
                if (++seen_epoch_ == 0u) {
                    std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0u);
                    seen_epoch_ = 1u;
                }
                const int rlen = std::max(0, rep_len);
                for (int i = 0; i < rlen && base_n < max_seq_; ++i) {
                    const uint32_t t = rep_history[i];
                    if (t < static_cast<uint32_t>(V_) && seen_stamp_[t] != seen_epoch_) {
                        seen_stamp_[t] = seen_epoch_;
                        h_pen_tokens_[base_n++] = t;
                    }
                }
                pen_dirty_ = true;
            } else {
                if (pen_dirty_ || history_len_ != pos) {
                    if (++seen_epoch_ == 0u) {
                        std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0u);
                        seen_epoch_ = 1u;
                    }
                    pen_unique_count_ = 0;
                    const int hlen = std::min(pos, history_len_);
                    for (int i = 0; i < hlen && pen_unique_count_ < max_seq_; ++i) {
                        const uint32_t t = h_history_[i];
                        if (t < static_cast<uint32_t>(V_) && seen_stamp_[t] != seen_epoch_) {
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
                    CK35(cudaMemcpyAsync(d_pen_tokens_, h_pen_tokens_,
                                         static_cast<size_t>(total_n) * sizeof(uint32_t),
                                         cudaMemcpyHostToDevice, st), "H2D verify pen");
                }
            } else {
                if (pen_synced_count_ < total_n) {
                    const size_t diff = static_cast<size_t>(total_n - pen_synced_count_);
                    CK35(cudaMemcpyAsync(d_pen_tokens_ + pen_synced_count_,
                                         h_pen_tokens_ + pen_synced_count_,
                                         diff * sizeof(uint32_t),
                                         cudaMemcpyHostToDevice, st), "H2D verify pen");
                    pen_synced_count_ = std::min(base_n, total_n);
                }
            }
            for (int b = 0; b < B; ++b) {
                if (slot_n[b] > 0) {
                    CK35(K::apply_penalties(d_vlogits_ + static_cast<size_t>(b) * static_cast<size_t>(V_),
                                            V_, d_pen_tokens_, slot_n[b],
                                            sp.presence_penalty, sp.repetition_penalty, st),
                         "verify apply_penalties");
                }
            }
        }

        verify_was_stochastic_ = stochastic;
        if (stochastic) {
            if (sp.seed != last_seed_) { last_seed_ = sp.seed; sample_counter_ = 0; }
            verify_base_counter_ = sample_counter_;
            for (int b = 0; b < B; ++b) {
                CK35(K::sample_logits(d_vlogits_ + static_cast<size_t>(b) * static_cast<size_t>(V_),
                                      V_, sp.temperature, static_cast<int>(sp.top_k), sp.top_p,
                                      sp.seed, sample_counter_++, d_vsample_ + b, d_sample_scratch_, st),
                     "verify sample_logits");
            }
        } else {
            verify_base_counter_ = sample_counter_;
            if (penalties_active) {
                for (int b = 0; b < B; ++b) {
                    CK35(K::argmax_logits(d_vlogits_ + static_cast<size_t>(b) * static_cast<size_t>(V_),
                                          V_, d_vsample_ + b, st), "verify argmax_logits");
                }
            }
        }

        // Single 8..16 byte D2H transfer for all B sampled token IDs.
        CK35(cudaMemcpyAsync(h_scalar_, d_vsample_, static_cast<size_t>(B) * sizeof(int),
                             cudaMemcpyDeviceToHost, st), "D2H verify sample");
        CK35(cudaStreamSynchronize(st), "verify sync");
        for (int b = 0; b < B; ++b) {
            const int tok = h_scalar_[b];
            if (tok < 0 || tok >= V_) { set_err(err, "sampled token out of range"); return false; }
            out_sampled[b] = static_cast<uint32_t>(tok);
        }
        return true;
    }

    bool commit_verify(int n_commit, std::string* err, bool commit_sampled = true) override {
        if (!supports_verify_batch()) { set_err(err, "verify batch not supported"); return false; }
        if (!verify_pending_) { set_err(err, "no pending verify batch to commit"); return false; }
        if (n_commit < 1 || n_commit > verify_B_) { set_err(err, "n_commit out of range"); return false; }

        if (num_ssm_ > 0) {
            CK35(mxw_cuda::conv1d_k4_commit_f32(d_verify_conv_ring_, d_ssm_conv_state_,
                                                num_ssm_, n_commit, lin_conv_dim_, stream_),
                 "conv1d_k4_commit");
            CK35(mxw_cuda::deltanet_commit_verify_f32(d_verify_replay_qkv_, d_verify_replay_ba_,
                                                      d_ssm_a_log_all_, d_ssm_dt_bias_all_,
                                                      d_ssm_state_, d_ssm_alpha_, num_ssm_, 4, n_commit,
                                                      1e-6f, stream_),
                 "deltanet_commit_verify");
        }
        for (int i = 0; i < n_commit; ++i) {
            record_token(verify_tokens_[i], static_cast<uint32_t>(verify_pos_ + i));
        }
        if (verify_pos_ == 0) draft_hist_start_ = 0u;
        draft_hist_len_ = static_cast<uint32_t>(verify_pos_ + n_commit);
        sample_counter_ = verify_base_counter_ +
                          ((verify_was_stochastic_ && commit_sampled) ? static_cast<uint64_t>(n_commit) : 0ull);
        verify_pending_ = false;
        logits_valid_ = false;
        return true;
    }

    bool forward_verify_logits(const uint32_t* tokens, int B, int pos,
                               float* host_logits_out, std::string* err) override {
        if (!supports_verify_batch()) { set_err(err, "verify batch not supported"); return false; }
        if (!tokens || !host_logits_out) { set_err(err, "null tokens/host_logits_out"); return false; }
        if (B < 2 || B > 4) { set_err(err, "verify B must be in {2, 3, 4}"); return false; }
        if (pos < 0 || pos + B > max_seq_) { set_err(err, "verify pos out of range"); return false; }
        discard_pending_verify();

        bool ok = false;
        if (B == 2)      ok = forward_verify_batch_impl<2>(tokens, pos, false, true, false, err);
        else if (B == 3) ok = forward_verify_batch_impl<3>(tokens, pos, false, true, false, err);
        else             ok = forward_verify_batch_impl<4>(tokens, pos, false, true, false, err);
        if (!ok) return false;

        verify_pending_ = false;
        CK35(cudaMemcpyAsync(host_logits_out, d_vlogits_,
                             static_cast<size_t>(B) * static_cast<size_t>(V_) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_), "D2H verify logits");
        CK35(cudaStreamSynchronize(stream_), "verify logits sync");
        return true;
    }

    int draft_tokens(uint32_t next_tok,
                     int max_draft,
                     int accept_streak,
                     uint32_t* out_drafts) override {
        if (!loaded_ || !out_drafts || max_draft < 1 || !d_draft_hist_ || !d_draft_out_ || !h_scalar_) {
            return 0;
        }
        if (max_draft > 3) max_draft = 3;
        const cudaError_t e1 = mxw_cuda::specdec_draft_gpu_v3(
            d_draft_hist_, draft_hist_start_, draft_hist_len_, next_tok,
            d_ngram_buckets_, ngram_buckets_mask_, ngram_active_vocab_,
            max_draft, accept_streak, d_draft_out_, stream_);
        if (e1 != cudaSuccess) return 0;
        if (cudaMemcpyAsync(h_scalar_, d_draft_out_, 4u * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            return 0;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return 0;
        const uint32_t* h_out = reinterpret_cast<const uint32_t*>(h_scalar_);
        int nd = static_cast<int>(h_out[0]);
        if (nd < 0) nd = 0;
        if (nd > max_draft) nd = max_draft;
        for (int i = 0; i < nd; ++i) {
            out_drafts[i] = h_out[1 + i];
        }
        return nd;
    }

private:
    template <int B>
    bool forward_verify_batch_impl(const uint32_t* tokens, int pos,
                                   bool want_argmax, bool write_logits,
                                   bool mark_pending, std::string* err) {
        for (int b = 0; b < B; ++b) {
            if (tokens[b] >= static_cast<uint32_t>(V_)) {
                set_err(err, "verify token out of range");
                return false;
            }
        }
        namespace K = mxw_cuda;
        cudaStream_t st = stream_;
        const int q_dim  = nH_ * D_;
        const int kv_dim = nKV_ * D_;
        const size_t ssm_layer_elems  = static_cast<size_t>(lin_nv_) * lin_dk_ * lin_dv_;
        const size_t conv_layer_elems = static_cast<size_t>(lin_hist_) * lin_conv_dim_;
        const size_t ring_layer_elems = static_cast<size_t>(K::kQwen35ConvRingRows) * lin_conv_dim_;
        const size_t rqkv_layer_elems = 4u * static_cast<size_t>(lin_conv_dim_);
        const size_t rba_layer_elems  = 4u * static_cast<size_t>(2 * lin_nv_);
        const size_t kv_f32_layer     = static_cast<size_t>(nKV_) * max_seq_ * D_;

        const uint32_t t0 = tokens[0];
        const uint32_t t1 = (B > 1) ? tokens[1] : 0u;
        const uint32_t t2 = (B > 2) ? tokens[2] : 0u;
        const uint32_t t3 = (B > 3) ? tokens[3] : 0u;
        CK35(K::embed_lookup_verify_v3(embed_, t0, t1, t2, t3, d_vx_, B, V_, H_, st), "v_embed");
        if (num_full_attn_ > 0) {
            CK35(K::rope_table_qwen35_batched(pos, B, d_inv_freq_, d_cs_, st), "v_rope");
        }

        for (int l = 0; l < L_; ++l) {
            const Qwen35LayerW& w = layers_[l];
            CK35(K::rmsnorm_zc_batched_f32(d_vx_, w.in_norm, d_vxn_, B, H_, eps_, st), "v_in_norm");

            if (w.layer_type == MXW_LAYER_GATED_DELTANET) {
                float* qkv_dst = d_verify_replay_qkv_ + static_cast<size_t>(w.ssm_idx) * rqkv_layer_elems;
                float* ba_dst  = d_verify_replay_ba_  + static_cast<size_t>(w.ssm_idx) * rba_layer_elems;
                float* cring   = d_verify_conv_ring_  + static_cast<size_t>(w.ssm_idx) * ring_layer_elems;
                float* cstate    = d_ssm_conv_state_    + static_cast<size_t>(w.ssm_idx) * conv_layer_elems;
                uint16_t* sstate = d_ssm_state_         + static_cast<size_t>(w.ssm_idx) * ssm_layer_elems;
                float* salpha    = d_ssm_alpha_         + static_cast<size_t>(w.ssm_idx) * static_cast<size_t>(lin_nv_);

                CK35(K::gemv_v3_multi_f32(w.ssm_in_qkv, d_vxn_, nullptr, qkv_dst, lin_conv_dim_, H_, B, st), "v_ssm_qkv");
                CK35(K::gemv_v3_multi_f32(w.ssm_in_z,   d_vxn_, nullptr, d_vz_,   lin_val_dim_,  H_, B, st), "v_ssm_z");
                CK35(K::gemv_v3_multi_f32(w.ssm_in_ba,  d_vxn_, nullptr, ba_dst,  2 * lin_nv_,   H_, B, st), "v_ssm_ba");

                CK35(K::conv1d_silu_k4_verify_f32(qkv_dst, w.ssm_conv1d, w.ssm_conv_bias,
                                                  cstate, cring, qkv_dst, B, lin_conv_dim_, st), "v_conv1d");
                CK35(K::deltanet_recurrence_f32(qkv_dst, ba_dst, w.ssm_a_log, w.ssm_dt_bias,
                                                sstate, salpha, d_vssm_out_, B, /*write_state=*/false, 1e-6f, st,
                                                lin_nk_, lin_nv_, lin_dk_, lin_dv_), "v_deltanet_rec");
                CK35(K::deltanet_rmsnorm_gated_silu_f32(d_vssm_out_, d_vz_, w.ssm_norm, d_vssm_out_,
                                                        B, eps_, st, lin_nv_, lin_dv_, w.ssm_norm_per_head), "v_deltanet_norm");
                CK35(K::gemv_v3_multi_f32(w.ssm_out_proj, d_vssm_out_, d_vx_, d_vx_,
                                          H_, lin_val_dim_, B, st), "v_ssm_out");
            } else {
                CK35(K::gemv_v3_multi_f32(w.q_proj,         d_vxn_, nullptr, d_vq_,    q_dim,  H_, B, st), "v_q_proj");
                CK35(K::gemv_v3_multi_f32(w.attn_gate_proj, d_vxn_, nullptr, d_vgate_, q_dim,  H_, B, st), "v_attn_gate");
                CK35(K::gemv_v3_multi_f32(w.k_proj,         d_vxn_, nullptr, d_vk_,    kv_dim, H_, B, st), "v_k_proj");
                CK35(K::gemv_v3_multi_f32(w.v_proj,         d_vxn_, nullptr, d_vv_,    kv_dim, H_, B, st), "v_v_proj");

                if (kv_dtype_ == KvCacheDtype::HYBRID) {
                    const HybridKvPointers kv_l = kv_hyb_.layer_view(w.kv_idx, nKV_, max_seq_);
                    CK35(K::qknorm_partial_rope_kv_hybrid_v3(d_vq_, d_vk_, d_vv_, w.q_norm, w.k_norm,
                                                             d_cs_, kv_l, pos, B, max_seq_, nH_, nKV_, eps_, st),
                         "v_qknorm_hyb");
                    CK35(K::attention_verify_d256_hybrid_v3(d_vq_, kv_l, d_vgate_, d_vattn_,
                                                            d_vpart_o_, d_vpart_m_, d_vpart_l_,
                                                            pos, B, max_seq_, nH_, nKV_, st),
                         "v_attn_hyb");
                } else {
                    float* kc_l = kc_f32_ + static_cast<size_t>(w.kv_idx) * kv_f32_layer;
                    float* vc_l = vc_f32_ + static_cast<size_t>(w.kv_idx) * kv_f32_layer;
                    CK35(K::qknorm_partial_rope_kv_f32_v3(d_vq_, d_vk_, d_vv_, w.q_norm, w.k_norm,
                                                          d_cs_, kc_l, vc_l, pos, B, max_seq_, nH_, nKV_, eps_, st),
                         "v_qknorm_f32");
                    CK35(K::attention_verify_d256_f32_v3(d_vq_, kc_l, vc_l, d_vgate_, d_vattn_,
                                                         d_vpart_o_, d_vpart_m_, d_vpart_l_,
                                                         pos, B, max_seq_, nH_, nKV_, st),
                         "v_attn_f32");
                }
                CK35(K::gemv_v3_multi_f32(w.o_proj, d_vattn_, d_vx_, d_vx_, H_, q_dim, B, st), "v_o_proj");
            }

            // SwiGLU FFN
            CK35(K::rmsnorm_zc_batched_f32(d_vx_, w.post_norm, d_vxn_, B, H_, eps_, st), "v_post_norm");
            CK35(K::gateup_swiglu_v3_multi_f32(w.gate_proj, w.up_proj, d_vxn_, d_vffn_, I_, H_, B, st), "v_gateup");
            if (w.down_hi_k > 0) {
                CK35(K::gemv_v3_multi_f32(w.down_proj_hi, d_vffn_, d_vx_, d_vx_, H_, w.down_hi_k, B, st, I_), "v_down_hi");
                CK35(K::gemv_v3_multi_f32(w.down_proj, d_vffn_ + w.down_hi_k, d_vx_, d_vx_, H_, I_ - w.down_hi_k, B, st, I_), "v_down");
            } else {
                CK35(K::gemv_v3_multi_f32(w.down_proj, d_vffn_, d_vx_, d_vx_, H_, I_, B, st), "v_down");
            }
        }

        // Final norm + LM-Head (writes into d_vlogits_ inside d_pslab_ only after Layer L-1)
        CK35(K::rmsnorm_zc_batched_f32(d_vx_, final_norm_, d_vxn_, B, H_, eps_, st), "v_final_norm");
        const bool need_vlogits = write_logits ||
            (lm_head_.dtype != MXW_DTYPE_TIERED_VOCAB && lm_head_.dtype != MXW_DTYPE_TIERED_VOCAB_V4);
        CK35(K::lmhead_tiered_v3_multi_f32(lm_head_, d_vxn_, need_vlogits ? d_vlogits_ : nullptr,
                                           V_, H_, B, st,
                                           want_argmax ? d_vsample_ : nullptr,
                                           d_lmhead_scratch_, need_vlogits, valid_vocab_), "v_lmhead_v3");

        if (mark_pending) {
            verify_pending_ = true;
            verify_B_       = B;
            verify_pos_     = pos;
            for (int b = 0; b < B; ++b) verify_tokens_[b] = tokens[b];
        } else {
            verify_pending_ = false;
        }
        return true;
    }

    void release_resources() {
        if (stream_) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        if (h_scalar_) {
            cudaFreeHost(h_scalar_);
            h_scalar_ = nullptr;
            h_tokens_ = nullptr;
            h_pen_tokens_ = nullptr;
        }
        if (h_state_snap_) {
            cudaFreeHost(h_state_snap_);
            h_state_snap_ = nullptr;
        }
        arena_.release();
        loaded_ = false;
    }

    void discard_pending_verify() {
        if (verify_pending_) {
            sample_counter_ = verify_base_counter_;
            verify_pending_ = false;
        }
    }

    void record_token(uint32_t token, uint32_t pos) {
        if (pos == static_cast<uint32_t>(history_len_)) {
            h_history_[pos] = token;
            history_len_ = static_cast<int>(pos) + 1;
            if (!pen_dirty_ && seen_stamp_[token] != seen_epoch_) {
                seen_stamp_[token] = seen_epoch_;
                h_pen_tokens_[pen_unique_count_++] = token;
            }
        } else {
            if (pos > static_cast<uint32_t>(history_len_)) {
                std::fill(h_history_.begin() + history_len_, h_history_.begin() + pos, kInvalidToken);
            }
            h_history_[pos] = token;
            history_len_ = static_cast<int>(pos) + 1;
            pen_dirty_ = true;
        }
    }

    MxwHeader             hdr_{};
    EngineMemoryUsage     mem_{};
    mxw_cuda::DeviceArena arena_;
    cudaStream_t          stream_ = nullptr;
    bool                  loaded_ = false;
    KvCacheDtype          kv_dtype_ = KvCacheDtype::HYBRID;

    int   L_ = 0, H_ = 0, I_ = 0, nH_ = 0, nKV_ = 0, D_ = 0, V_ = 0, valid_vocab_ = 0, max_seq_ = 0;
    int   num_full_attn_ = 0, num_ssm_ = 0;
    int   lin_nk_ = 0, lin_nv_ = 0, lin_dk_ = 0, lin_dv_ = 0, lin_k_ = 0, lin_hist_ = 0;
    int   lin_key_dim_ = 0, lin_val_dim_ = 0, lin_conv_dim_ = 0;
    int   prefill_chunk_ = 0;
    float eps_ = 1e-6f, theta_ = 1e7f;

    std::vector<Qwen35LayerW> layers_;
    V3WeightView embed_{};
    V3WeightView lm_head_{};
    const float* final_norm_ = nullptr;

    // KV cache (either HYBRID or FP32)
    HybridKvPointers kv_hyb_{};
    float* kc_f32_ = nullptr;
    float* vc_f32_ = nullptr;

    // Contiguous active recurrent state region + pinned host snapshot buffer
    char*     d_state_region_   = nullptr;
    uint16_t* d_ssm_state_      = nullptr;
    float*    d_ssm_alpha_      = nullptr;
    float*    d_ssm_conv_state_ = nullptr;
    void*     h_state_snap_     = nullptr;
    size_t ssm_state_bytes_    = 0;
    size_t ssm_alpha_bytes_    = 0;
    size_t ssm_conv_bytes_     = 0;
    size_t state_region_bytes_ = 0;

    // Decode B=1 activations
    float*  d_x_ = nullptr, *d_xn_ = nullptr;
    float*  d_qkv_ = nullptr, *d_z_ = nullptr, *d_ba_ = nullptr, *d_ssm_out_ = nullptr;
    float*  d_q_ = nullptr, *d_attn_gate_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_attn_ = nullptr;
    float*  d_ffn_ = nullptr;
    float*  d_part_o_ = nullptr, *d_part_m_ = nullptr, *d_part_l_ = nullptr;
    double* d_inv_freq_ = nullptr;
    float*  d_cs_ = nullptr;
    float*  d_logits_ = nullptr;

    // Prefill persistent + Union-Slab views
    float* d_px_ = nullptr, *d_pxn_ = nullptr;
    char*  d_pslab_ = nullptr;
    float* d_pqkv_ = nullptr, *d_pz_ = nullptr, *d_pba_ = nullptr, *d_pssm_out_ = nullptr;
    float* d_pq_ = nullptr, *d_pgate_ = nullptr, *d_pk_ = nullptr, *d_pv_ = nullptr, *d_pattn_ = nullptr;
    float* d_pffn_gate_ = nullptr, *d_pffn_up_ = nullptr;

    // SpecDec Verify dedicated rollback-log buffers + Union-Slab aliases
    bool   can_verify_batch_ = false;
    bool   verify_pending_   = false;
    bool   verify_was_stochastic_ = false;
    bool   logits_valid_     = false;
    int    verify_B_ = 0, verify_pos_ = 0;
    uint32_t verify_tokens_[4] = {0, 0, 0, 0};
    uint64_t verify_base_counter_ = 0;

    float* d_verify_conv_ring_  = nullptr;
    float* d_verify_replay_qkv_ = nullptr;
    float* d_verify_replay_ba_  = nullptr;
    float* d_ssm_a_log_all_     = nullptr;
    float* d_ssm_dt_bias_all_   = nullptr;

    float* d_vx_ = nullptr, *d_vxn_ = nullptr;
    float* d_vz_ = nullptr, *d_vssm_out_ = nullptr;
    float* d_vq_ = nullptr, *d_vgate_ = nullptr, *d_vk_ = nullptr, *d_vv_ = nullptr, *d_vattn_ = nullptr;
    float* d_vpart_o_ = nullptr, *d_vpart_m_ = nullptr, *d_vpart_l_ = nullptr;
    float* d_vffn_ = nullptr, *d_vlogits_ = nullptr;

    // GPU-resident hybrid drafter (Single-Arena)
    uint32_t* d_draft_hist_       = nullptr;
    uint32_t* d_draft_out_        = nullptr;
    uint2*    d_ngram_buckets_    = nullptr;
    uint32_t  ngram_buckets_mask_ = 0u;
    uint32_t  ngram_active_vocab_ = 0u;
    uint32_t  draft_hist_start_   = 0u;
    uint32_t  draft_hist_len_     = 0u;

    // Tokens, penalties, sampling
    uint32_t* d_ptok_ = nullptr, *d_pen_tokens_ = nullptr;
    int*      d_argmax_ = nullptr, *d_sample_ = nullptr, *d_vsample_ = nullptr;
    mxw_cuda::LmHeadArgmaxScratch* d_lmhead_scratch_ = nullptr;
    mxw_cuda::SampleScratch* d_sample_scratch_ = nullptr;

    int*      h_scalar_ = nullptr;
    uint32_t* h_tokens_ = nullptr;
    uint32_t* h_pen_tokens_ = nullptr;
    std::vector<uint32_t> h_history_;
    std::vector<uint32_t> seen_stamp_;
    uint32_t seen_epoch_ = 0;
    int      history_len_ = 0;
    int      pen_unique_count_ = 0;
    int      pen_synced_count_ = 0;
    bool     pen_dirty_ = true;

    bool     snapshot_valid_ = false;
    int      snapshot_history_len_ = 0;
    uint64_t sample_counter_ = 0, last_seed_ = ~0ull;
    uint64_t snapshot_sample_counter_ = 0, snapshot_last_seed_ = ~0ull;
};

} // namespace

std::unique_ptr<InferenceEngine> create_qwen35_cuda_engine() {
    return std::make_unique<Qwen35CudaEngine>();
}

} // namespace mxw
