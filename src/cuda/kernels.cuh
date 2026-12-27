#pragma once
// Maxwell-LLM CUDA kernels (sm_50). All accumulators / scales FP32.
#include <cuda_runtime.h>
#include <cstdint>

namespace mxw_cuda {

// y[M] = W[M,K] * x[K].  K must be a multiple of 128 (all Qwen3/LFM3 matrices), x 16B-aligned.
// Q4_S / Q4_S_F16: qs = uint32[M*K/32*4], scales = float / uint16_t (IEEE-754 FP16) [M*K/32]
// Q8_S / Q8_S_F16: qs = int8  [M*K],      scales = float / uint16_t (IEEE-754 FP16) [M*K/32]
// rows_per_warp: 1 or 2.  Dynamic smem = K/32*36*4 bytes (x staged, stride-36 padded).
cudaError_t gemv_q4_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st = 0, int rows_per_warp = 2);
cudaError_t gemv_q4_f32(const uint32_t* qs, const uint16_t* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st = 0, int rows_per_warp = 2);
cudaError_t gemv_q8_f32(const int8_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st = 0, int rows_per_warp = 2);
cudaError_t gemv_q8_f32(const int8_t* qs, const uint16_t* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st = 0, int rows_per_warp = 2);

size_t gemv_smem_bytes(int K);
void   gemv_print_attrs(int rows_per_warp);  // regs / smem / occupancy via CUDA runtime

// ===================== Stage B2: fused layer kernels (decode, B=1, FP32 activations) =====================
// dtype codes: 1 = Q4_S, 2 = Q8_S, 3 = Q4_S_F16, 4 = Q8_S_F16, 5 = Q8_SP_F16 (== MxwDtype).
// Embedding lookup: x[H] = dequant_row(embed, token). For dtype == 5 (planar hi/lo), pass V = total rows in embed.
cudaError_t embed_lookup(int dtype, const void* qs, const void* scales, int token, float* x, int H, cudaStream_t st,
                         int V = 0);
// cs[0..D/2) = cos, cs[D/2..D) = sin of pos * inv_freq[j] (computed in double; inv_freq precomputed on host via pow(theta, -2j/D)).
// Zero-Tail Partial RoPE: rotary_pairs < 0 defaults to D/2 (full); j >= rotary_pairs gets cos=1, sin=0.
cudaError_t rope_table(int pos, const double* inv_freq, int D, float* cs, cudaStream_t st, int rotary_pairs = -1);
// F1+F2: RMSNorm prolog + fused Q/K/V projection (Q4_S or Q4_S_F16). out = [q(Mq) | k(Mk) | v(Mk)]
cudaError_t qkv_fused_q4(const uint32_t* const qs[3], const float* const sc[3], const float* x, const float* norm_w,
                         float* out, int Mq, int Mk, int K, float eps, cudaStream_t st,
                         const float* gate_proj = nullptr, float* gate_out = nullptr, int n_gate = 0);
cudaError_t qkv_fused_q4(const uint32_t* const qs[3], const uint16_t* const sc[3], const float* x, const float* norm_w,
                         float* out, int Mq, int Mk, int K, float eps, cudaStream_t st,
                         const float* gate_proj = nullptr, float* gate_out = nullptr, int n_gate = 0);
// F3: per-head QK-RMSNorm + RoPE (in place on q/k inside qkv) + KV write at `pos`.
// kc/vc layout: [nKV][kv_stride][D], scales layout [nKV][kv_stride], where kv_stride = (kv_ring_size > 0 ? kv_ring_size : max_seq).
// Supports generic GQA (nH/nKV), Zero-Tail Partial RoPE (rotary_pairs, default 64), and ring-buffer KV write (kv_ring_size > 0).
cudaError_t qknorm_rope_kv(float* qkv, const float* q_norm, const float* k_norm, const float* cs, float* kc, float* vc,
                           int pos, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                           int rotary_pairs = 64, int kv_ring_size = 0);
cudaError_t qknorm_rope_kv_i8(float* qkv, const float* q_norm, const float* k_norm, const float* cs,
                              int8_t* kc, float* kc_sc, int8_t* vc, float* vc_sc,
                              int pos, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                              int rotary_pairs = 64, int kv_ring_size = 0);
// GQA decode attention over positions [k_start..len-1] (D == 128), Split-K Flash-Decoding with Online-Softmax.
// Supports arbitrary GQA ratio (nH/nKV), optional sliding_window (>0 -> k_start = max(0, len - sliding_window)),
// and optional ring buffer (kv_ring_size > 0 -> kv_stride = kv_ring_size, kv_slot = k_pos % kv_ring_size).
static constexpr int kAttnMaxSplits = 16;
cudaError_t attention_decode(const float* q, const float* kc, const float* vc, float* out,
                             float* part_o, float* part_m, float* part_l,
                             int len, int max_seq, int nH, int nKV, cudaStream_t st,
                             int sliding_window = 0, int kv_ring_size = 0,
                             const float* d_gate = nullptr);
cudaError_t attention_decode_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                const int8_t* vc, const float* vc_sc, float* out,
                                float* part_o, float* part_m, float* part_l,
                                int len, int max_seq, int nH, int nKV, cudaStream_t st,
                                int sliding_window = 0, int kv_ring_size = 0,
                                const float* d_gate = nullptr);
// F5: out[row] = resid[row] + W[row,:] * x   (Q4_S / Q4_S_F16; resid may alias out)
cudaError_t gemv_q4_resid(const uint32_t* qs, const float* scales, const float* x, const float* resid, float* out,
                          int M, int K, cudaStream_t st);
cudaError_t gemv_q4_resid(const uint32_t* qs, const uint16_t* scales, const float* x, const float* resid, float* out,
                          int M, int K, cudaStream_t st);
// F4: Optional RMSNorm prolog (norm_w != nullptr; norm_w == nullptr reads pre-normed x) + gate/up + SwiGLU:
//     out[i] = silu(gate_i . xn) * (up_i . xn)   (Q4_S / Q4_S_F16)
cudaError_t gateup_swiglu_q4(const uint32_t* gq, const float* gs, const uint32_t* uq, const float* us,
                             const float* x, const float* norm_w, float* out, int M, int K, float eps, cudaStream_t st);
cudaError_t gateup_swiglu_q4(const uint32_t* gq, const uint16_t* gs, const uint32_t* uq, const uint16_t* us,
                             const float* x, const float* norm_w, float* out, int M, int K, float eps, cudaStream_t st);
// F6: final RMSNorm (1 block, xn -> scratch, K <= 4096) then LM head (Q4_S/Q8_S/Q4_S_F16/Q8_S_F16/Q8_SP_F16)
//     reading xn + logit write + per-block argmax partials (or direct out_argmax[0] in Stage 2 for Q8_SP_F16).
static constexpr int kLmHeadPlanarBlocks     = 132;
static constexpr int kLmHeadPlanarTopM       = 16;
static constexpr int kLmHeadPlanarCands      = kLmHeadPlanarBlocks * kLmHeadPlanarTopM; // 2112 (16B-aligned)
static constexpr int kLmHeadStage2Blocks     = 24;

cudaError_t final_rms_norm(const float* x, const float* norm_w, float* xn, int K, float eps, cudaStream_t st);
int         lmhead_num_blocks(int M);
int         lmhead_scratch_elems(int M);
cudaError_t lmhead_fused(int dtype, const void* qs, const void* scales, const float* xn,
                         float* logits, float* blk_val, int* blk_idx, int M, int K, cudaStream_t st,
                         int* out_argmax = nullptr);
cudaError_t argmax_final(const float* blk_val, const int* blk_idx, int n, int* out_idx, cudaStream_t st);
// In-place presence & repetition penalties on deduplicated token IDs.
cudaError_t apply_penalties(float* logits, int V, const uint32_t* unique_tokens, int n_tokens,
                            float presence_penalty, float repetition_penalty, cudaStream_t st);
// In-place presence & repetition penalties on Stage-2 refined candidates (B=1..4, 0 B spill).
cudaError_t apply_penalties_candidates(float* cand_val, const int* cand_idx, int n_cands, int cand_stride,
                                       int B, const uint32_t* unique_tokens,
                                       int n0, int n1, int n2, int n3,
                                       float presence_penalty, float repetition_penalty, cudaStream_t st);
// Direct argmax over logits[0..V) (used for greedy decode when penalties invalidate F6 argmax).
cudaError_t argmax_logits(const float* logits, int V, int* out_idx, cudaStream_t st);
// Per-engine device scratch for sample_logits (zeroed on load / reset_kv_cache).
static constexpr int kSampleBlocks = 24;
static constexpr int kSampleTopK   = 64;
struct SampleScratch {
    float m[kSampleBlocks];
    float z[kSampleBlocks];
    float val[kSampleBlocks][kSampleTopK];
    int   idx[kSampleBlocks][kSampleTopK];
    int   done;
    int   need_fb;
};
// GPU sampling (temperature / top-k / top-p), 24 blocks + conditional fallback; result token written to out[0].
cudaError_t sample_logits(const float* logits, int V, float temperature, int top_k, float top_p,
                          uint64_t seed, uint64_t counter, int* out, SampleScratch* scratch, cudaStream_t st);
// Stage-2-only candidate GPU sampler (gridDim.x = B, 1 block x 256 threads per slot, 0 B spill):
// Samples directly over exact Stage-2 refined candidates (cand_val, cand_idx) for B=1 and B=2..4.
// Slot b uses RNG counter (base_counter + b) and writes sampled token ID to out[b].
cudaError_t sample_candidates(const float* cand_val, const int* cand_idx, int n_cands, int cand_stride,
                              int V, int B, float temperature, int top_k, float top_p,
                              uint64_t seed, uint64_t base_counter, int* out, cudaStream_t st);
void fused_print_attrs();
int  planar_lmhead_max_spill_bytes();

// ===================== Phase 5C: Chunked Prefill (Q4_S GEMM + batched helpers) =====================
// C[N, M] = X[N, K] * W[M, K]^T   (or += resid[N, M] when resid != nullptr; resid may alias C).
// W is Q4_S (SoA: qs = uint32[M*K/32*4], scales = float[M*K/32]); X, C, resid are FP32 row-major.
// K must be a multiple of 32 (all Qwen3 matrices are multiples of 128).
cudaError_t gemm_q4_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                        const float* resid, int M, int N, int K, cudaStream_t st = 0);
cudaError_t gemm_q4_f32(const uint32_t* qs, const uint16_t* scales, const float* x, float* y,
                        const float* resid, int M, int N, int K, cudaStream_t st = 0);
void gemm_print_attrs();

// Fused 64(gate) + 64(up) SwiGLU-GEMM for prefill (N > 32):
// out[N, M] = silu(X[N, K] * W_gate[M, K]^T) * (X[N, K] * W_up[M, K]^T).
cudaError_t gemm_q4_gateup_swiglu_f32(const uint32_t* gate_qs, const float* gate_sc,
                                      const uint32_t* up_qs, const float* up_sc,
                                      const float* x, float* out,
                                      int M, int N, int K, cudaStream_t st = 0);
cudaError_t gemm_q4_gateup_swiglu_f32(const uint32_t* gate_qs, const uint16_t* gate_sc,
                                      const uint32_t* up_qs, const uint16_t* up_sc,
                                      const float* x, float* out,
                                      int M, int N, int K, cudaStream_t st = 0);

// Fused Q/K/V GEMM for prefill (N > 32), eliminating K/V wave tails:
// y_q[N, Mq] = X[N, K] * W_q[Mq, K]^T, y_k[N, Mk] = X * W_k^T, y_v[N, Mv] = X * W_v^T.
cudaError_t gemm_q4_qkv_f32(const uint32_t* q_qs, const float* q_sc,
                            const uint32_t* k_qs, const float* k_sc,
                            const uint32_t* v_qs, const float* v_sc,
                            const float* x, float* y_q, float* y_k, float* y_v,
                            int Mq, int Mk, int Mv, int N, int K, cudaStream_t st = 0);
cudaError_t gemm_q4_qkv_f32(const uint32_t* q_qs, const uint16_t* q_sc,
                            const uint32_t* k_qs, const uint16_t* k_sc,
                            const uint32_t* v_qs, const uint16_t* v_sc,
                            const float* x, float* y_q, float* y_k, float* y_v,
                            int Mq, int Mk, int Mv, int N, int K, cudaStream_t st = 0);

int gemm_prefill_max_spill_bytes();
int gemm_prefill_min_blocks_per_smm();

// Batched embedding lookup: x[c, 0..H) = dequant_row(embed, tokens[c]) for c in 0..C-1.
// For dtype == 5 (planar Q8_SP_F16), pass V = total rows in embed.
cudaError_t embed_lookup_batched(int dtype, const void* qs, const void* scales,
                                 const uint32_t* tokens, float* x, int C, int H, cudaStream_t st, int V = 0);
// By-value verify embedding lookup for B <= 4 (eliminates H2D token memcpy).
cudaError_t embed_lookup_verify(int dtype, const void* qs, const void* scales,
                                uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                float* x, int B, int H, cudaStream_t st, int V = 0);
// Batched RoPE cos/sin table for positions start_pos .. start_pos+C-1 (computed in double using host-precomputed inv_freq).
// cs layout: [C, D] where [c, 0..D/2) = cos, [c, D/2..D) = sin. rotary_pairs < 0 defaults to D/2.
cudaError_t rope_table_batched(int start_pos, int C, const double* inv_freq, int D, float* cs, cudaStream_t st,
                               int rotary_pairs = -1);
// Batched RMSNorm: out[c, :] = rms_norm(x[c, :], norm_w, eps) for c in 0..C-1.
cudaError_t rmsnorm_batched(const float* x, const float* norm_w, float* out, int C, int H, float eps, cudaStream_t st);
// Batched per-head QK-RMSNorm + RoPE (in-place on q[C, nH*D]) + KV write at start_pos+c (FP32 or INT8).
// Supports Zero-Tail Partial RoPE (rotary_pairs, default 64) and ring-buffer KV write (kv_ring_size > 0).
cudaError_t qknorm_rope_kv_batched(float* q, const float* k, const float* v,
                                   const float* q_norm, const float* k_norm, const float* cs,
                                   float* kc, float* vc,
                                   int start_pos, int C, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                                   int rotary_pairs = 64, int kv_ring_size = 0);
cudaError_t qknorm_rope_kv_batched_i8(float* q, const float* k, const float* v,
                                      const float* q_norm, const float* k_norm, const float* cs,
                                      int8_t* kc, float* kc_sc, int8_t* vc, float* vc_sc,
                                      int start_pos, int C, int max_seq, int nH, int nKV, float eps, cudaStream_t st,
                                      int rotary_pairs = 64, int kv_ring_size = 0);
// Batched Causal GQA Prefill Attention (Online-Softmax, D == 128, arbitrary nH/nKV):
// query c attends to [max(0, start_pos+c-sliding_window+1) .. start_pos+c]; supports ring buffer kv_ring_size > 0.
cudaError_t attention_prefill(const float* q, const float* kc, const float* vc, float* out,
                              int start_pos, int C, int max_seq, int nH, int nKV, cudaStream_t st,
                              int sliding_window = 0, int kv_ring_size = 0, const float* attn_gate = nullptr);
cudaError_t attention_prefill_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                 const int8_t* vc, const float* vc_sc, float* out,
                                 int start_pos, int C, int max_seq, int nH, int nKV, cudaStream_t st,
                                 int sliding_window = 0, int kv_ring_size = 0, const float* attn_gate = nullptr);
// Split-K GQA-4:1 Verify Attention for SpecDec B=2..4 (D == 128, INT8 KV, 1x KV-cache read across all B tokens).
// part_o: [B * nH * kAttnMaxSplits * D], part_m/part_l: [B * nH * kAttnMaxSplits]; attn_gate: pre-sigmoided [B, nH].
cudaError_t attention_verify_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                const int8_t* vc, const float* vc_sc, float* out,
                                float* part_o, float* part_m, float* part_l,
                                int start_pos, int B, int max_seq, int nH, int nKV, cudaStream_t st,
                                int sliding_window = 0, int kv_ring_size = 0, const float* attn_gate = nullptr);
// Batched in-place SwiGLU: gate[i] = silu(gate[i]) * up[i] for i in 0..n_elems-1.
cudaError_t swiglu_batched(float* gate, const float* up, int n_elems, cudaStream_t st);

// ===================== v2.0 Phase 2A: LFM3 Hybrid Kernels (sm_50, 0-spill) =====================
// Gated Short Convolution (k = 7, rolling state [6, D], FP32):
// bcx layout: [B(D) | C(D) | x(D)] (decode) or [T, 3*D] (prefill); conv_w: [D, 7]; conv_bias optional (nullptr).
// Computes u = B * x, 7-tap causal depthwise conv with conv_state[0..5, d] + u, shifts conv_state, writes y = C * conv_out.
cudaError_t short_conv1d_decode(const float* bcx, const float* conv_w, const float* conv_bias,
                                float* conv_state, float* out, int D, cudaStream_t st = 0);
cudaError_t short_conv1d_prefill(const float* bcx, const float* conv_w, const float* conv_bias,
                                 float* conv_state, float* out, int T, int D, cudaStream_t st = 0);

// Fused Sandwich-Norm + Residual: x[t, :] += rms_norm(op_out[t, :], norm_w, eps) for t in 0..T-1 (T=1 decode, T=C prefill).
cudaError_t rmsnorm_add_residual(float* x, const float* op_out, const float* norm_w,
                                 int T, int H, float eps, cudaStream_t st = 0);

// Fused Sandwich-Norm + Residual + Next-RMSNorm (1 block, 256 threads, H <= 4096):
// x[:] += rms_norm(op_out[:], post_norm, eps);  xn[:] = rms_norm(x[:], next_norm, eps);
cudaError_t sandwich_next_norm(float* x, const float* op_out, const float* post_norm,
                               const float* next_norm, float* xn, int H, float eps, cudaStream_t st = 0);

// Per-Head Sigmoid Attention Output Gate (gate_proj is [nH, H] FP32):
// g[t, h] = sigmoid(dot(gate_proj[h, :], x_normed[t, :])); attn_out[t, h, 0..head_dim) *= g[t, h] in-place.
cudaError_t attn_gate_mul_decode(const float* gate_proj, const float* x_normed, float* attn_out,
                                 int nH, int head_dim, int H, cudaStream_t st = 0);
cudaError_t attn_gate_mul_prefill(const float* gate_proj, const float* x_normed, float* attn_out,
                                  int T, int nH, int head_dim, int H, cudaStream_t st = 0);

void lfm3_print_attrs();
int  attn_qkv_max_spill_bytes();

// ===================== v3.0 Step 0: Multi-Vector SpecDec Verification Gate (B = 2, 3, 4) =====================
// X layout: [B, K] row-major FP32 (16B-aligned); Y/out layout: [B, M] row-major FP32.
// k_seg_override == 0 selects the tuned default K-segment size; non-zero overrides (multiple of 32) for A/B testing.
cudaError_t gemv_q4_multi_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                              int M, int K, int B, cudaStream_t st = 0, int k_seg_override = 0);
cudaError_t gemv_q4_multi_f32(const uint32_t* qs, const uint16_t* scales, const float* x, float* y,
                              int M, int K, int B, cudaStream_t st = 0, int k_seg_override = 0);

// Fused multi-vector gate/up + SwiGLU (pre-normed X[B, K], 1-segment K <= 32768/(4*B)):
cudaError_t gateup_swiglu_q4_multi(const uint32_t* gq, const float* gs, const uint32_t* uq, const float* us,
                                   const float* x, float* out, int M, int K, int B, cudaStream_t st = 0);
cudaError_t gateup_swiglu_q4_multi(const uint32_t* gq, const uint16_t* gs, const uint32_t* uq, const uint16_t* us,
                                   const float* x, float* out, int M, int K, int B, cudaStream_t st = 0);

// Fused multi-vector Q/K/V (+ optional pre-sigmoided attention gate) for SpecDec verify (B = 2, 3, 4):
cudaError_t qkv_fused_q4_multi(const uint32_t* const qs[3], const float* const sc[3],
                               const float* x, float* y_q, float* y_k, float* y_v,
                               int Mq, int Mk, int K, int B, cudaStream_t st = 0,
                               const float* gate_proj = nullptr, float* gate_out = nullptr, int n_gate = 0);
cudaError_t qkv_fused_q4_multi(const uint32_t* const qs[3], const uint16_t* const sc[3],
                               const float* x, float* y_q, float* y_k, float* y_v,
                               int Mq, int Mk, int K, int B, cudaStream_t st = 0,
                               const float* gate_proj = nullptr, float* gate_out = nullptr, int n_gate = 0);

// Planar Q8_SP_F16 Stage-1 coarse scan:
// B == 1 dispatches v2.3 k_lmhead_planar_s1 (cand_idx must have >= lmhead_scratch_elems(M) ints).
// B == 2, 3, 4 dispatches k_lmhead_planar_s1_multi<B, WRITE_COARSE> (cand_val/cand_idx: [B, kLmHeadPlanarCands]).
cudaError_t lmhead_planar_s1_multi(const void* hi_qs, const uint16_t* scales, const float* xn,
                                   float* logits, float* cand_val, int* cand_idx,
                                   int M, int K, int B, cudaStream_t st = 0, int* done_cnt = nullptr,
                                   bool write_coarse = true);

// Planar Q8_SP_F16 Stage-2 exact FP32 refinement for a single slot (2112 candidates + optional argmax):
cudaError_t lmhead_planar_s2(const void* qs, const uint16_t* scales, const float* xn,
                             float* cand_val, const int* cand_idx,
                             float* logits, float* s2_bval, int* s2_bidx,
                             int* done_cnt, int* out_argmax,
                             int M, int K, cudaStream_t st = 0);

// Batched Planar Q8_SP_F16 Stage-2 exact FP32 refinement across all B slots in 1 launch (gridDim.y = B),
// with optional logits write (logits == nullptr skips global scatter).
// Updates cand_val[b * kLmHeadPlanarCands + c] in-place with exact Q8 logits for k_sample_candidates.
cudaError_t lmhead_planar_s2_multi(const void* qs, const uint16_t* scales, const float* xn,
                                   float* cand_val, const int* cand_idx,
                                   float* logits, float* s2_bval, int* s2_bidx,
                                   int* done_cnt, int* out_argmax,
                                   int M, int K, int B,
                                   cudaStream_t st = 0);

// SpecDec ShortConv verify (non-mutating on conv_state; writes [conv_hist + B, D] to conv_ring):
cudaError_t shortconv_verify(const float* bcx, const float* conv_w, const float* conv_bias,
                             const float* conv_state, float* conv_ring, float* out,
                             int B, int D, cudaStream_t st = 0);

// SpecDec ShortConv commit (single launch over all num_conv_layers):
// Copies rows [n_commit .. n_commit + conv_hist - 1] from conv_ring[layer] to conv_state[layer].
cudaError_t shortconv_commit(const float* conv_ring, float* conv_state,
                             int num_conv_layers, int conv_hist, int ring_rows,
                             int n_commit, int D, cudaStream_t st = 0);

// Batched Sandwich-Norm + Residual + Next-RMSNorm (grid.x = B, 256 threads/block, H <= 4096):
cudaError_t sandwich_next_norm_batched(float* x, const float* op_out, const float* post_norm,
                                       const float* next_norm, float* xn,
                                       int B, int H, float eps, cudaStream_t st = 0);

struct SpecDecKernelAttrs {
    const char* name;
    int B;
    int num_regs;
    size_t static_smem;
    size_t dyn_smem;
    size_t local_bytes;
    int blocks_per_smm;
};
// kind: 0 = gemv_q4_multi (fp16), 1 = gateup_swiglu_multi (fp16), 2 = lmhead_planar_s1_multi
bool specdec_multi_kernel_attrs(int kind, int B, int K, SpecDecKernelAttrs* out, int k_seg_override = 0);
int  specdec_multi_max_spill_bytes();

} // namespace mxw_cuda
