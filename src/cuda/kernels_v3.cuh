#pragma once
// Maxwell-LLM .mxw v3 CUDA kernels (sm_50 / GM107).
// Separate translation unit from src/cuda/kernels.cu (v1/v2).
// Hard constraints: 0 B register spill (STACK:0, LOCAL:0), <= 32 KiB Smem/CTA (>= 2 CTAs/SMM).
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mxw_cuda {

// Lightweight non-owning device view of a v3/v4.1 weight tensor (planes match MxwTensorDesc).
struct V3WeightView {
    int         dtype;       // MxwDtype (FP32, FP16, IQ3_300, NF3_K32, Q4_K32, Q5_K32, Q5_S32_F16, TIERED_VOCAB, CF3_300, CF3_K32, TIERED_VOCAB_V4)
    const void* p0;          // Plane 0: data / qs / lo4 / lo2 / idx_sign0 / base for TIERED_VOCAB*
    const void* p1;          // Plane 1: scales / kscales / uf_kscales (or meta16[num_sb] when meta16_packed)
    const void* p2;          // Plane 2: aux (hi1 / W2 / p2 / lut[512]+signs123; lut[512]+meta16 when IQ3_300 meta16_packed)
    int         tier_h_rows; // Tier-H row count (used for TIERED_VOCAB / TIERED_VOCAB_V4)
    int         tier_m_rows; // Tier-M row count (used only for TIERED_VOCAB_V4)
    bool        meta16_packed = false; // True when IQ3_300 / CF3_300 / TIERED_VOCAB_V4 Tier-L metadata is packed as uint4{aux0, aux1, aux2, ksc}
};

// Host helper: repacks SoA metadata (p1_scales[num_sb], p2_aux3[num_sb*3]) into
// contiguous 16-byte-aligned uint4 meta16[num_sb] = {aux0, aux1, aux2, scale}.
inline void repack_meta16_host(const uint32_t* p1_scales, const uint32_t* p2_aux3,
                               uint32_t* out_meta16, size_t num_sb) {
    for (size_t sb = 0; sb < num_sb; ++sb) {
        out_meta16[sb * 4 + 0] = p2_aux3[sb * 3 + 0];
        out_meta16[sb * 4 + 1] = p2_aux3[sb * 3 + 1];
        out_meta16[sb * 4 + 2] = p2_aux3[sb * 3 + 2];
        out_meta16[sb * 4 + 3] = p1_scales[sb];
    }
}

// ============================================================================
// 1. Zero-Centered RMSNorm ((1.0f + w[i])) & Residual Helpers
// ============================================================================
cudaError_t rmsnorm_zc_f32(const float* x, const float* norm_w, float* out,
                           int H, float eps, cudaStream_t st = 0);
cudaError_t rmsnorm_zc_batched_f32(const float* x, const float* norm_w, float* out,
                                   int C, int H, float eps, cudaStream_t st = 0);
cudaError_t residual_add_f32(float* y, const float* x, int n, cudaStream_t st = 0);

// ============================================================================
// 2. Embedding Lookup (TIERED_VOCAB + FP32 / FP16 / Q4_K32 / Q5_K32 / NF3_K32 / Q5_S32_F16 / IQ3_300)
// ============================================================================
cudaError_t embed_lookup_v3(const V3WeightView& w, int token, float* x,
                            int V, int H, cudaStream_t st = 0);
cudaError_t embed_lookup_batched_v3(const V3WeightView& w, const uint32_t* tokens, float* x,
                                    int C, int V, int H, cudaStream_t st = 0);
cudaError_t embed_lookup_verify_v3(const V3WeightView& w,
                                   uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                   float* x, int B, int V, int H, cudaStream_t st = 0);

// ============================================================================
// 3. Single-Token Decode GEMV (B = 1) & Fused SwiGLU
//    - Supports FP32, FP16, IQ3_300, NF3_K32, Q4_K32, Q5_K32, Q5_S32_F16.
//    - Optional fused (1.0f + norm_w) RMSNorm prolog when norm_w != nullptr.
//    - Optional fused residual epilog y[row] = resid[row] + acc (resid may alias y).
//    - Register-resident K-segmentation for K > 4096 (<= 32 KiB Smem, >= 2 CTAs/SMM, 0 global RMW).
// ============================================================================
cudaError_t gemv_v3_f32(const V3WeightView& w, const float* x,
                        const float* norm_w, const float* resid, float* y,
                        int M, int K, float eps = 1e-6f, cudaStream_t st = 0);

cudaError_t gemv_pair_v3_f32(const V3WeightView& w0, const V3WeightView& w1,
                             const float* x, float* y0, float* y1,
                             int M0, int M1, int K, cudaStream_t st = 0);

cudaError_t gateup_swiglu_v3_f32(const V3WeightView& gate_w, const V3WeightView& up_w,
                                 const float* x, const float* norm_w, float* out,
                                 int M, int K, float eps = 1e-6f, cudaStream_t st = 0);

// Fused Split-Down GEMV (B = 1): y[row] = resid[row] + (W_hi[Q4_K32] * x[0..K_hi) + W_lo[CF3_300] * x[K_hi..K_hi+K_lo))
cudaError_t gemv_split_down_v3_f32(const V3WeightView& w_hi, const V3WeightView& w_lo,
                                   const float* x, const float* resid, float* y,
                                   int M, int K_hi, int K_lo, cudaStream_t st = 0);

// Fused SSM in_qkv (Q4_K32) + Causal Conv1d (k=4) + SiLU for B = 1 decode.
cudaError_t gemv_q4_conv1d_silu_k4_v3_f32(const V3WeightView& w_qkv, const float* x,
                                          const float* conv_w, const float* conv_bias,
                                          float* conv_state, float* out_qkv,
                                          int M, int K, cudaStream_t st = 0);

// ============================================================================
// 4. Multi-Vector SpecDec GEMV (B in {2, 3, 4}) for K in {2560, 4096, 9216, ...}
//    - No H <= 2048 limit; register-resident K-segmentation with <= 32 KiB Smem.
//    - Optional residual epilog y[b, row] = resid[b, row] + acc (resid may alias y).
// ============================================================================
cudaError_t gemv_v3_multi_f32(const V3WeightView& w, const float* x,
                              const float* resid, float* y,
                              int M, int K, int B, cudaStream_t st = 0,
                              int x_stride = 0);

cudaError_t gateup_swiglu_v3_multi_f32(const V3WeightView& gate_w, const V3WeightView& up_w,
                                       const float* x, float* out,
                                       int M, int K, int B, cudaStream_t st = 0);

// ============================================================================
// 5. Chunked-Prefill Tiled GEMM: C[N, M] = X[N, K] * W[M, K]^T [+ resid[N, M]]
//    - Supports FP32, FP16, IQ3_300, NF3_K32, Q4_K32, Q5_K32, Q5_S32_F16.
//    - N <= 32: BM=64, BN=32, BK=32, 128 threads, <= 14 KiB Smem.
//    - N > 32 (IQ3_300, Q4_K32): BM=128, BN=64, BK=32, 256 threads, <= 28 KiB Smem.
//    - Fused gemm_gateup_swiglu_v3_f32 for IQ3_300 & Q4_K32 (64 gate + 64 up in As).
// ============================================================================
cudaError_t gemm_v3_f32(const V3WeightView& w, const float* x, float* y,
                        const float* resid, int M, int N, int K, cudaStream_t st = 0,
                        int x_stride = 0);

cudaError_t gemm_gateup_swiglu_v3_f32(const V3WeightView& gate_w, const V3WeightView& up_w,
                                      const float* x, float* out,
                                      int M, int N, int K, cudaStream_t st = 0);

// ============================================================================
// 6. TIERED_VOCAB LM Head (B = 1 and B = 2..4 SpecDec)
//    - Persistent CTA Tier-H (Q5_K32) + Tier-L (NF3_K32) with inv_map scatter.
//    - Optional fused argmax (out_argmax != nullptr, argmax_scratch != nullptr)
//      and optional write_logits = false to skip DRAM logit writes in greedy mode.
// ============================================================================
static constexpr int kLmHeadMaxPartials = 64;
struct LmHeadArgmaxScratch {
    float val[4][kLmHeadMaxPartials];
    int   idx[4][kLmHeadMaxPartials];
};

cudaError_t lmhead_tiered_v3_f32(const V3WeightView& w, const float* xn,
                                 float* logits, int V, int K, cudaStream_t st = 0,
                                 int* out_argmax = nullptr,
                                 LmHeadArgmaxScratch* argmax_scratch = nullptr,
                                 bool write_logits = true,
                                 int valid_vocab = 0);

cudaError_t lmhead_tiered_v3_multi_f32(const V3WeightView& w, const float* xn,
                                       float* logits, int V, int K, int B, cudaStream_t st = 0,
                                       int* out_argmax = nullptr,
                                       LmHeadArgmaxScratch* argmax_scratch = nullptr,
                                       bool write_logits = true,
                                       int valid_vocab = 0);

// ============================================================================
// 7. Kernel Attributes, Spill & Occupancy Verification
// ============================================================================
struct V3KernelAttrReport {
    const char* name;
    int         threads;
    int         num_regs;
    size_t      static_smem;
    size_t      dyn_smem;
    size_t      local_bytes;
    int         blocks_per_smm;
};

// Inspects all v3 kernels at worst-case Qwen3.5-4B shapes (K=2560/4096/9216, B=1..4).
// Returns total kernel count; fills summary out-params if non-null.
int v3_kernels_check_attrs(bool verbose,
                           size_t* out_max_local_bytes = nullptr,
                           size_t* out_max_total_smem = nullptr,
                           int*    out_min_blocks_per_smm = nullptr);

} // namespace mxw_cuda
