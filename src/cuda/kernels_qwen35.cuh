#pragma once
// Maxwell-LLM Qwen3.5-4B CUDA sequence kernels (sm_50 / GM107).
// Separate translation unit from src/cuda/kernels.cu (v1/v2) and src/cuda/kernels_v3.cu (GEMV/GEMM).
// Hard guarantees:
//   - 0 B register spill (STACK:0, LOCAL:0) across every kernel
//   - <= 32 KiB total Smem per CTA (>= 2 CTAs/SMM occupancy on GM107)
//   - Exact mathematical parity with src/cpu/cpu_engine.cpp & tools/qwen35_common.py
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mxw_cuda {

// ============================================================================
// Part A: Gated DeltaNet (24 layers: C_conv=8192, k=4, H_k=16, H_v=32, D_k=128, D_v=128)
// ============================================================================

static constexpr int kQwen35ConvK        = 4;
static constexpr int kQwen35ConvHist     = 3;
static constexpr int kQwen35ConvRingRows = 7; // [s0, s1, s2, x0, x1, x2, x3] for B <= 4

// 1. Causal Depthwise Conv1d (k = 4) + SiLU
//    conv_w:           [D_conv, 4] FP32 (contiguous per channel -> float4 load)
//    conv_bias:        [D_conv] FP32 or nullptr
//    conv_state_layer: [3, D_conv] FP32 (D_conv contiguous -> coalesced 128B transactions)
//    qkv_in / qkv_out: [T, D_conv] FP32 (in-place allowed: qkv_out == qkv_in)
cudaError_t conv1d_silu_k4_decode_f32(const float* qkv_in,
                                      const float* conv_w,
                                      const float* conv_bias,
                                      float* conv_state_layer,
                                      float* qkv_out,
                                      int D_conv,
                                      cudaStream_t st = 0);

cudaError_t conv1d_silu_k4_prefill_f32(const float* qkv_in,
                                       const float* conv_w,
                                       const float* conv_bias,
                                       float* conv_state_layer,
                                       float* qkv_out,
                                       int T,
                                       int D_conv,
                                       cudaStream_t st = 0);

// Non-mutating SpecDec Verify (B in {2, 3, 4}):
//   - Leaves conv_state_layer untouched.
//   - Writes [s0, s1, s2, x_0 .. x_{B-1}] into conv_ring_layer ([kQwen35ConvRingRows, D_conv]).
//   - Outputs silu(u_t) for t = 0..B-1 into qkv_out ([B, D_conv], may alias qkv_in).
cudaError_t conv1d_silu_k4_verify_f32(const float* qkv_in,
                                      const float* conv_w,
                                      const float* conv_bias,
                                      const float* conv_state_layer,
                                      float* conv_ring_layer,
                                      float* qkv_out,
                                      int B,
                                      int D_conv,
                                      cudaStream_t st = 0);

// Single-launch SpecDec Conv1d Commit across all num_ssm_layers:
//   - Copies conv_ring[layer, n_commit + 0..2, :] -> conv_state[layer, 0..2, :] via float4.
//   - 1 <= n_commit <= 4.
cudaError_t conv1d_k4_commit_f32(const float* conv_ring,
                                 float* conv_state,
                                 int num_ssm_layers,
                                 int n_commit,
                                 int D_conv,
                                 cudaStream_t st = 0);

// 2. Register-Resident FP32 Delta-Rule Recurrence with FP16 persistent state + FP32 alpha_head
//    S_layer:   [H_v, D_k, D_v] = [32, 128, 128] IEEE-754 FP16 (uint16_t, d_v contiguous!)
//    ssm_alpha: [H_v] = [32] FP32 per-head deferred decay factor (init to 1.0f on reset)
//    qkv:       [T, 8192] FP32 (post-conv-SiLU: Q[2048] | K[2048] | V[4096])
//    ba:        [T, 64]   FP32 (b[32] | a[32])
//    A_log:     [32]      FP32
//    dt_bias:   [32]      FP32
//    o_raw:     [T, 4096] FP32 (unnormalized per-head recurrence output [T, 32, 128])
//    write_state == true  -> Decode (T=1) / Prefill (T>=1): updates S_layer/ssm_alpha once at end.
//    write_state == false -> SpecDec Verify (B=2..4): S_layer/ssm_alpha strictly read-only!
cudaError_t deltanet_alpha_init_f32(float* ssm_alpha,
                                    int num_heads_total,
                                    cudaStream_t st = 0);

cudaError_t deltanet_recurrence_f32(const float* qkv,
                                    const float* ba,
                                    const float* A_log,
                                    const float* dt_bias,
                                    uint16_t* S_layer,
                                    float* ssm_alpha,
                                    float* o_raw,
                                    int T,
                                    bool write_state = true,
                                    float eps_l2 = 1e-6f,
                                    cudaStream_t st = 0,
                                    int H_k = 16,
                                    int H_v = 32,
                                    int D_k = 128,
                                    int D_v = 128);

// Single-launch SpecDec DeltaNet Replay-Commit across 1..num_ssm_layers:
//   - Replays exactly n_commit (1 <= n_commit <= 4) accepted steps from replay_qkv / replay_ba
//     into S_all ([num_ssm_layers, 32, 128, 128] FP16) + ssm_alpha_all ([num_ssm_layers, 32] FP32)
//     without touching o_raw or Q.
//   - replay_qkv: [num_ssm_layers, max_B, 8192] FP32
//   - replay_ba:  [num_ssm_layers, max_B, 64]   FP32
//   - A_log_all:  [num_ssm_layers, 32]          FP32 (or stride_params = 32)
//   - dt_bias_all:[num_ssm_layers, 32]          FP32
cudaError_t deltanet_commit_verify_f32(const float* replay_qkv,
                                       const float* replay_ba,
                                       const float* A_log_all,
                                       const float* dt_bias_all,
                                       uint16_t* S_all,
                                       float* ssm_alpha_all,
                                       int num_ssm_layers,
                                       int max_B,
                                       int n_commit,
                                       float eps_l2 = 1e-6f,
                                       cudaStream_t st = 0);

// 3. Fused Qwen3_5RMSNormGated (NO +1.0f!) * SiLU(z):
//    o_raw:  [T, 32, 128] FP32
//    z:      [T, 32, 128] FP32
//    norm_w: [128] (shared) or [H_v * D_v] (per_head_norm = true) FP32
//    out:    [T, 4096]    FP32 (may alias o_raw)
cudaError_t deltanet_rmsnorm_gated_silu_f32(const float* o_raw,
                                            const float* z,
                                            const float* norm_w,
                                            float* out,
                                            int T,
                                            float eps = 1e-6f,
                                            cudaStream_t st = 0,
                                            int H_v = 32,
                                            int D_v = 128,
                                            bool per_head_norm = false);

// ============================================================================
// Part B: D = 256 Split-Half Partial-RoPE & HYBRID-KV Gated Full Attention (8 layers)
// ============================================================================

static constexpr int kQwen35AttnD          = 256;
static constexpr int kQwen35AttnRotDim     = 64;
static constexpr int kQwen35AttnRotPairs   = 32;
static constexpr int kQwen35AttnMaxSplits  = 16;

// SoA HYBRID KV-Cache pointers (80.00 MiB @ L_attn=8, nKV=4, max_seq=8192, D=256):
//   slot = (layer_kv_idx * nKV + kvh) * max_seq + pos
struct HybridKvPointers {
    int8_t*   k_rot;    // [total_slots, 64]  INT8 symmetric [-127..127], 16.00 MiB @ 8k
    uint8_t*  k_pass;   // [total_slots, 96]  INT4 nibbles (q-8)*sc,      24.00 MiB @ 8k
    uint16_t* k_scales; // [total_slots, 8]   FP16 scales per 32 dims,     4.00 MiB @ 8k
    uint8_t*  v_data;   // [total_slots, 128] INT4 nibbles (q-8)*sc,      32.00 MiB @ 8k
    uint16_t* v_scales; // [total_slots, 8]   FP16 scales per 32 dims,     4.00 MiB @ 8k

    // Offset all 5 plane pointers to a single attention layer (layer_kv_idx * nKV * max_seq slots).
    HybridKvPointers layer_view(int layer_kv_idx, int nKV, int max_seq) const {
        const size_t base = static_cast<size_t>(layer_kv_idx) * static_cast<size_t>(nKV) *
                            static_cast<size_t>(max_seq);
        return HybridKvPointers{
            k_rot    + base * 64u,
            k_pass   + base * 96u,
            k_scales + base * 8u,
            v_data   + base * 128u,
            v_scales + base * 8u
        };
    }
};

// 1. Partial-RoPE Cos/Sin Table (Cody-Waite FP64 -> 0 B spill, bit-identical to CPU)
//    inv_freq: [32] double (1.0 / pow(1e7, 2*j / 64.0))
//    cs:       [64] float (decode: cos[0..31], sin[0..31]) or [C, 64] float (batched)
cudaError_t rope_table_qwen35(int pos, const double* inv_freq, float* cs, cudaStream_t st = 0);
cudaError_t rope_table_qwen35_batched(int start_pos, int C, const double* inv_freq, float* cs,
                                      cudaStream_t st = 0);

// 2. Per-Head Zero-Centered (1+w) QK-RMSNorm + Split-Half Partial-RoPE [0..63] + KV Write
//    q:      [C, nH * 256]  FP32 (updated in-place)
//    k, v:   [C, nKV * 256] FP32 (k is read-only; norm+RoPE applied in registers before KV write)
//    q_norm, k_norm: [256]  FP32 (or nullptr to skip norm)
//    cs:     [C, 64]        FP32 (cos[0..31], sin[0..31] per token)
cudaError_t qknorm_partial_rope_kv_hybrid_v3(float* q, const float* k, const float* v,
                                             const float* q_norm, const float* k_norm,
                                             const float* cs,
                                             const HybridKvPointers& kv_layer,
                                             int start_pos, int C, int max_seq,
                                             int nH, int nKV, float eps = 1e-6f,
                                             cudaStream_t st = 0);

cudaError_t qknorm_partial_rope_kv_f32_v3(float* q, const float* k, const float* v,
                                          const float* q_norm, const float* k_norm,
                                          const float* cs,
                                          float* kc_layer, float* vc_layer,
                                          int start_pos, int C, int max_seq,
                                          int nH, int nKV, float eps = 1e-6f,
                                          cudaStream_t st = 0);

// 3. GQA-4:1 Cooperative-Smem Flash-Decode (B = 1, D = 256, Split-K Online-Softmax + Elementwise Gate)
//    part_o: [nH * kQwen35AttnMaxSplits * 256] FP32
//    part_m, part_l: [nH * kQwen35AttnMaxSplits] FP32
//    attn_gate: [nH * 256] FP32 (pre-sigmoid raw gate; nullptr disables gating)
cudaError_t attention_decode_d256_hybrid_v3(const float* q,
                                            const HybridKvPointers& kv_layer,
                                            const float* attn_gate,
                                            float* out,
                                            float* part_o, float* part_m, float* part_l,
                                            int len, int max_seq, int nH, int nKV,
                                            cudaStream_t st = 0);

cudaError_t attention_decode_d256_f32_v3(const float* q,
                                         const float* kc_layer, const float* vc_layer,
                                         const float* attn_gate,
                                         float* out,
                                         float* part_o, float* part_m, float* part_l,
                                         int len, int max_seq, int nH, int nKV,
                                         cudaStream_t st = 0);

// 4. GQA-4:1 SpecDec Verify Attention (B in {2, 3, 4}, D = 256, 1x KV read across all B tokens)
//    part_o: [B * nH * kQwen35AttnMaxSplits * 256] FP32
//    part_m, part_l: [B * nH * kQwen35AttnMaxSplits] FP32
//    attn_gate: [B, nH * 256] FP32 (pre-sigmoid raw gate; nullptr disables gating)
cudaError_t attention_verify_d256_hybrid_v3(const float* q,
                                            const HybridKvPointers& kv_layer,
                                            const float* attn_gate,
                                            float* out,
                                            float* part_o, float* part_m, float* part_l,
                                            int start_pos, int B, int max_seq, int nH, int nKV,
                                            cudaStream_t st = 0);

cudaError_t attention_verify_d256_f32_v3(const float* q,
                                         const float* kc_layer, const float* vc_layer,
                                         const float* attn_gate,
                                         float* out,
                                         float* part_o, float* part_m, float* part_l,
                                         int start_pos, int B, int max_seq, int nH, int nKV,
                                         cudaStream_t st = 0);

// 5. GQA-4:1 Causal Online-Softmax Flash-Prefill (C queries starting at start_pos, D = 256)
//    attn_gate: [C, nH * 256] FP32 (pre-sigmoid raw gate; nullptr disables gating)
cudaError_t attention_prefill_d256_hybrid_v3(const float* q,
                                             const HybridKvPointers& kv_layer,
                                             const float* attn_gate,
                                             float* out,
                                             int start_pos, int C, int max_seq, int nH, int nKV,
                                             cudaStream_t st = 0);

cudaError_t attention_prefill_d256_f32_v3(const float* q,
                                          const float* kc_layer, const float* vc_layer,
                                          const float* attn_gate,
                                          float* out,
                                          int start_pos, int C, int max_seq, int nH, int nKV,
                                          cudaStream_t st = 0);

// ============================================================================
// Part B.5: GPU-Resident Hybrid SpecDec Drafter (Suffix-Scan + 4-Way MXNG)
// ============================================================================
static constexpr uint32_t kMxngMagic       = 0x474E584Du; // "MXNG"
static constexpr uint32_t kMxngVersion     = 1u;
static constexpr uint32_t kMxngNumBuckets  = 131072u;     // 2^17
static constexpr uint32_t kMxngWays        = 4u;
static constexpr size_t   kMxngHeaderBytes = 64u;
static constexpr size_t   kMxngTableBytes  = static_cast<size_t>(kMxngNumBuckets) * kMxngWays * sizeof(uint2); // 4,194,304 B
static constexpr size_t   kMxngFileBytes   = kMxngHeaderBytes + kMxngTableBytes;                               // 4,194,368 B

struct MxngHeader {
    uint32_t magic;        // kMxngMagic ("MXNG")
    uint32_t version;      // 1
    uint32_t vocab_size;   // 248320
    uint32_t active_vocab; // 248070
    uint32_t num_buckets;  // 131072
    uint32_t ways;         // 4
    uint32_t min_order;    // 2
    uint32_t max_order;    // 5
    uint32_t reserved[8];  // 0
};
static_assert(sizeof(MxngHeader) == kMxngHeaderBytes, "MxngHeader must be 64 bytes");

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
                                 cudaStream_t st = 0);

// ============================================================================
// Part C: Kernel Attributes, Spill & Occupancy Verification
// ============================================================================
int qwen35_kernels_check_attrs(bool verbose,
                               size_t* out_max_local_bytes = nullptr,
                               size_t* out_max_total_smem = nullptr,
                               int*    out_min_blocks_per_smm = nullptr);

} // namespace mxw_cuda
