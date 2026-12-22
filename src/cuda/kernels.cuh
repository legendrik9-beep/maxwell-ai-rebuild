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

} // namespace mxw_cuda
