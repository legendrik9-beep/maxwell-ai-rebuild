#pragma once
// Maxwell-LLM CUDA kernels (sm_50). All accumulators / scales FP32.
#include <cuda_runtime.h>
#include <cstdint>

namespace mxw_cuda {

// y[M] = W[M,K] * x[K].  K must be a multiple of 128 (all Qwen3 matrices), x 16B-aligned.
// Q4_S: qs = uint32[M*K/32*4], scales = float[M*K/32]   (SoA, see mxw_format.h)
// Q8_S: qs = int8  [M*K],      scales = float[M*K/32]
// rows_per_warp: 1 or 2.  Dynamic smem = K/32*36*4 bytes (x staged, stride-36 padded).
cudaError_t gemv_q4_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st = 0, int rows_per_warp = 2);
cudaError_t gemv_q8_f32(const int8_t* qs, const float* scales, const float* x, float* y,
                        int M, int K, cudaStream_t st = 0, int rows_per_warp = 2);

size_t gemv_smem_bytes(int K);
void   gemv_print_attrs(int rows_per_warp);  // regs / smem / occupancy via CUDA runtime

// ===================== Stage B2: fused layer kernels (decode, B=1, FP32 activations) =====================
// dtype codes: 1 = Q4_S, 2 = Q8_S (== MxwDtype).
// Embedding lookup: x[H] = dequant_row(embed, token)
cudaError_t embed_lookup(int dtype, const void* qs, const float* scales, int token, float* x, int H, cudaStream_t st);
// cs[0..D/2) = cos, cs[D/2..D) = sin of pos * theta^(-2j/D) (computed in double)
cudaError_t rope_table(int pos, float theta, int D, float* cs, cudaStream_t st);
// F1+F2: RMSNorm prolog + fused Q/K/V projection (all Q4_S). out = [q(Mq) | k(Mk) | v(Mk)]
cudaError_t qkv_fused_q4(const uint32_t* const qs[3], const float* const sc[3], const float* x, const float* norm_w,
                         float* out, int Mq, int Mk, int K, float eps, cudaStream_t st);
// F3: per-head QK-RMSNorm + RoPE (in place on q/k inside qkv) + KV write at `pos`.
// kc/vc are the per-layer bases, layout [nKV][max_seq][D]; scales layout [nKV][max_seq].
cudaError_t qknorm_rope_kv(float* qkv, const float* q_norm, const float* k_norm, const float* cs, float* kc, float* vc,
                           int pos, int max_seq, int nH, int nKV, float eps, cudaStream_t st);
cudaError_t qknorm_rope_kv_i8(float* qkv, const float* q_norm, const float* k_norm, const float* cs,
                              int8_t* kc, float* kc_sc, int8_t* vc, float* vc_sc,
                              int pos, int max_seq, int nH, int nKV, float eps, cudaStream_t st);
// GQA decode attention over positions 0..len-1 (D == 128), Split-K Flash-Decoding with Online-Softmax.
static constexpr int kAttnMaxSplits = 16;
cudaError_t attention_decode(const float* q, const float* kc, const float* vc, float* out,
                             float* part_o, float* part_m, float* part_l,
                             int len, int max_seq, int nH, int nKV, cudaStream_t st);
cudaError_t attention_decode_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                const int8_t* vc, const float* vc_sc, float* out,
                                float* part_o, float* part_m, float* part_l,
                                int len, int max_seq, int nH, int nKV, cudaStream_t st);
// F5: out[row] = resid[row] + W[row,:] * x   (Q4_S; resid may alias out)
cudaError_t gemv_q4_resid(const uint32_t* qs, const float* scales, const float* x, const float* resid, float* out,
                          int M, int K, cudaStream_t st);
// F4: RMSNorm prolog + gate/up + SwiGLU:  out[i] = silu(gate_i . xn) * (up_i . xn)   (Q4_S)
cudaError_t gateup_swiglu_q4(const uint32_t* gq, const float* gs, const uint32_t* uq, const float* us,
                             const float* x, const float* norm_w, float* out, int M, int K, float eps, cudaStream_t st);
// F6: final RMSNorm (1 block, xn -> scratch, K <= 4096) then LM head (Q4_S/Q8_S) reading xn
//     + logit write + per-block argmax partials.
cudaError_t final_rms_norm(const float* x, const float* norm_w, float* xn, int K, float eps, cudaStream_t st);
int         lmhead_num_blocks(int M);
cudaError_t lmhead_fused(int dtype, const void* qs, const float* scales, const float* xn,
                         float* logits, float* blk_val, int* blk_idx, int M, int K, cudaStream_t st);
cudaError_t argmax_final(const float* blk_val, const int* blk_idx, int n, int* out_idx, cudaStream_t st);
// In-place presence & repetition penalties on deduplicated token IDs.
cudaError_t apply_penalties(float* logits, int V, const uint32_t* unique_tokens, int n_tokens,
                            float presence_penalty, float repetition_penalty, cudaStream_t st);
// Direct argmax over logits[0..V) (used for greedy decode when penalties invalidate F6 argmax).
cudaError_t argmax_logits(const float* logits, int V, int* out_idx, cudaStream_t st);
// GPU sampling (temperature / top-k / top-p), single block; result token written to out[0].
cudaError_t sample_logits(const float* logits, int V, float temperature, int top_k, float top_p,
                          uint64_t seed, uint64_t counter, int* out, cudaStream_t st);
void fused_print_attrs();

// ===================== Phase 5C: Chunked Prefill (Q4_S GEMM + batched helpers) =====================
// C[N, M] = X[N, K] * W[M, K]^T   (or += resid[N, M] when resid != nullptr; resid may alias C).
// W is Q4_S (SoA: qs = uint32[M*K/32*4], scales = float[M*K/32]); X, C, resid are FP32 row-major.
// K must be a multiple of 32 (all Qwen3 matrices are multiples of 128).
cudaError_t gemm_q4_f32(const uint32_t* qs, const float* scales, const float* x, float* y,
                        const float* resid, int M, int N, int K, cudaStream_t st = 0);
void gemm_print_attrs();

// Batched embedding lookup: x[c, 0..H) = dequant_row(embed, tokens[c]) for c in 0..C-1.
cudaError_t embed_lookup_batched(int dtype, const void* qs, const float* scales,
                                 const uint32_t* tokens, float* x, int C, int H, cudaStream_t st);
// Batched RoPE cos/sin table for positions start_pos .. start_pos+C-1 (computed in double).
// cs layout: [C, D] where [c, 0..D/2) = cos, [c, D/2..D) = sin.
cudaError_t rope_table_batched(int start_pos, int C, float theta, int D, float* cs, cudaStream_t st);
// Batched RMSNorm: out[c, :] = rms_norm(x[c, :], norm_w, eps) for c in 0..C-1.
cudaError_t rmsnorm_batched(const float* x, const float* norm_w, float* out, int C, int H, float eps, cudaStream_t st);
// Batched per-head QK-RMSNorm + RoPE (in-place on q[C, nH*D]) + KV write at start_pos+c (FP32 or INT8).
cudaError_t qknorm_rope_kv_batched(float* q, const float* k, const float* v,
                                   const float* q_norm, const float* k_norm, const float* cs,
                                   float* kc, float* vc,
                                   int start_pos, int C, int max_seq, int nH, int nKV, float eps, cudaStream_t st);
cudaError_t qknorm_rope_kv_batched_i8(float* q, const float* k, const float* v,
                                      const float* q_norm, const float* k_norm, const float* cs,
                                      int8_t* kc, float* kc_sc, int8_t* vc, float* vc_sc,
                                      int start_pos, int C, int max_seq, int nH, int nKV, float eps, cudaStream_t st);
// Batched Causal GQA-2:1 Attention (Online-Softmax, D == 128):
// query c attends to KV cache positions 0 .. start_pos + c.
cudaError_t attention_prefill(const float* q, const float* kc, const float* vc, float* out,
                              int start_pos, int C, int max_seq, int nH, int nKV, cudaStream_t st);
cudaError_t attention_prefill_i8(const float* q, const int8_t* kc, const float* kc_sc,
                                 const int8_t* vc, const float* vc_sc, float* out,
                                 int start_pos, int C, int max_seq, int nH, int nKV, cudaStream_t st);
// Batched in-place SwiGLU: gate[i] = silu(gate[i]) * up[i] for i in 0..n_elems-1.
cudaError_t swiglu_batched(float* gate, const float* up, int n_elems, cudaStream_t st);

} // namespace mxw_cuda
