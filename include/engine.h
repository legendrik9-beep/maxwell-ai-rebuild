#pragma once

#include "mxw_format.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mxw {

/* Sentinel token ID returned by sample_next_token() on backend/runtime error. */
inline constexpr uint32_t kInvalidToken = UINT32_MAX;

/* KV-cache storage precision.
 * On Quadro K620 (2 GiB DDR3), INT8 per-head-per-token symmetric KV with FP32 scale
 * keeps Qwen3-1.7B @ 4k context comfortably below 1.85 GiB VRAM. */
enum class KvCacheDtype : uint32_t {
    FP32   = 0,
    INT8   = 1,
    HYBRID = 2 /* Option A: K_rot[0..rot_dim-1] INT8 (FP16 scale/32), K_pass & V INT4 sym [-8..7] (FP16 scale/32) */
};

enum class BackendKind : uint32_t {
    CPU  = 0,
    CUDA = 1
};

struct EngineConfig {
    uint32_t     max_seq_len        = 4096;
    uint32_t     prefill_chunk_size = 192; /* Static arena reservation for chunked prefill */
    KvCacheDtype kv_dtype           = KvCacheDtype::INT8;
    uint32_t     num_threads        = 0;    /* 0 = auto (CPU backend) */
    int32_t      device_id          = 0;    /* CUDA device index */
    uint32_t     active_vocab_size  = 0;    /* 0 = use header active_vocab_size or auto-detect */
};

struct SamplingParams {
    float    temperature        = 0.0f;    /* 0.0 = greedy argmax */
    float    top_p              = 1.0f;    /* (0, 1]; 1.0 disables nucleus filtering */
    uint32_t top_k              = 0;       /* 0 disables top-k filtering */
    uint64_t seed               = 42;
    float    presence_penalty   = 0.0f;    /* 0.0 = disabled; subtracts penalty from logits of seen tokens */
    float    repetition_penalty = 1.0f;    /* 1.0 = disabled; >0, divides positive / multiplies negative logits */
};

struct EngineMemoryUsage {
    uint64_t weights_bytes     = 0;
    uint64_t kv_cache_bytes    = 0;
    uint64_t activations_bytes = 0;

    uint64_t total_bytes() const {
        return weights_bytes + kv_cache_bytes + activations_bytes;
    }
};

/* Backend-agnostic inference contract for CPU reference and CUDA (sm_50).
 *
 * Hot-path invariants:
 * - Zero dynamic memory allocation inside forward_token() / sample_next_token().
 * - Zero PCIe bulk traffic during decode: only the 4-byte token ID crosses
 *   between host and device (use copy_logits() only for verification/golden tests).
 */
class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;

    /* Load .mxw weights and pre-allocate static arenas (KV cache + scratchpad). */
    virtual bool load(const std::string& mxw_path,
                      const EngineConfig& cfg,
                      std::string* err = nullptr) = 0;

    /* Reset KV cache state for a new sequence without freeing arenas. */
    virtual void reset_kv_cache() = 0;

    /* Save / restore recurrent hybrid state (ShortConv rolling state + SWA KV ring buffer)
     * for lossless rewind (e.g., <think> stripping) without re-prefilling.
     * Default no-op (returns true) for models without recurrent/ring state (e.g., Qwen3). */
    virtual bool save_state_snapshot() { return true; }
    virtual bool restore_state_snapshot() { return true; }

    /* Optional host-RAM session state export/import (0 B extra GPU VRAM) for fast
     * multi-session prefix switching at turn/reset boundaries. Default fallback returns false. */
    virtual bool export_session_state(uint32_t seq_len,
                                      std::vector<uint8_t>& out_blob,
                                      std::string* err = nullptr) const {
        (void)seq_len; (void)out_blob; (void)err;
        return false;
    }
    virtual bool import_session_state(uint32_t seq_len,
                                      const uint8_t* blob,
                                      size_t blob_bytes,
                                      std::string* err = nullptr) {
        (void)seq_len; (void)blob; (void)blob_bytes; (void)err;
        return false;
    }

    virtual const MxwHeader&  model_config() const = 0;
    virtual EngineMemoryUsage memory_usage() const = 0;
    virtual BackendKind       backend_kind() const = 0;

    /* Run one transformer forward step for token_id at sequence position pos.
     * When compute_logits is true, leaves output logits inside the engine's internal buffer.
     * When false, skips final norm + lm_head (useful for intermediate prefill tokens). */
    virtual bool forward_token(uint32_t token_id,
                               uint32_t pos,
                               bool compute_logits = true,
                               std::string* err = nullptr) = 0;

    /* Sample the next token ID from the internal logits buffer. */
    virtual uint32_t sample_next_token(const SamplingParams& params) = 0;

    /* Prefill a sequence of tokens starting at start_pos.
     * Backends (e.g., CUDA) may override this with batched matrix-matrix kernels. */
    virtual bool prefill(const uint32_t* tokens,
                         size_t count,
                         uint32_t start_pos,
                         std::string* err = nullptr) {
        for (size_t i = 0; i < count; ++i) {
            const bool compute_logits = (i + 1 == count);
            if (!forward_token(tokens[i], start_pos + static_cast<uint32_t>(i), compute_logits, err)) {
                return false;
            }
        }
        return true;
    }

    /* Verification hook: copy the current logits vector (length == vocab_size) to host memory.
     * Must NOT be called on the decode hot path. */
    virtual bool copy_logits(float* out_logits, size_t vocab_size) const = 0;

    /* Speculative decoding multi-token verification (B in {2, 3, 4}, lossless).
     * Default fallbacks return false so backends/models without verify support continue working. */
    virtual bool supports_verify_batch() const { return false; }

    /* Verify B tokens at positions pos..pos+B-1 (tokens[0] is the accepted token at pos,
     * tokens[1..B-1] are B-1 draft tokens) and sample out_sampled[0..B-1] using sp.
     * Does NOT commit ShortConv state until commit_verify(n_commit) is called. */
    virtual bool forward_verify_sample(const uint32_t* tokens,
                                       int B,
                                       int pos,
                                       const SamplingParams& sp,
                                       const uint32_t* rep_history,
                                       int rep_len,
                                       uint32_t* out_sampled,
                                       std::string* err = nullptr) {
        (void)tokens; (void)B; (void)pos; (void)sp; (void)rep_history; (void)rep_len; (void)out_sampled;
        if (err) *err = "forward_verify_sample not supported";
        return false;
    }

    /* Commit the first n_commit (1 <= n_commit <= B) tokens from the preceding verify batch
     * into persistent ShortConv state and token history.
     * Set commit_sampled = false when aborting after verify and discarding sampled[0]
     * so sample_counter_ stays at verify_base_counter_ (no RNG drift). */
    virtual bool commit_verify(int n_commit, std::string* err = nullptr, bool commit_sampled = true) {
        (void)n_commit; (void)commit_sampled;
        if (err) *err = "commit_verify not supported";
        return false;
    }

    /* Verification/test hook: run forward_verify_batch for B tokens and copy all B*vocab_size
     * FP32 logits to host_logits_out. Does NOT commit ShortConv state. */
    virtual bool forward_verify_logits(const uint32_t* tokens,
                                       int B,
                                       int pos,
                                       float* host_logits_out,
                                       std::string* err = nullptr) {
        (void)tokens; (void)B; (void)pos; (void)host_logits_out;
        if (err) *err = "forward_verify_logits not supported";
        return false;
    }

    /* GPU-resident hybrid speculative drafter (Stage 1 history suffix-scan + Stage 2 VRAM MXNG).
     * Returns number of drafted tokens (0..max_draft) written to out_drafts[0..nd-1]. */
    virtual int draft_tokens(uint32_t next_tok,
                             int max_draft,
                             int accept_streak,
                             uint32_t* out_drafts) {
        (void)next_tok; (void)max_draft; (void)accept_streak; (void)out_drafts;
        return 0;
    }
};

/* Backend factory functions. */
std::unique_ptr<InferenceEngine> create_cpu_engine();

#ifdef MXW_ENABLE_CUDA
std::unique_ptr<InferenceEngine> create_cuda_engine();
#endif

} /* namespace mxw */
