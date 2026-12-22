#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err));                   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

__global__ void copy_kernel_float4(const float4* __restrict__ src,
                                   float4* __restrict__ dst,
                                   size_t n_vec) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

static void run_bench(size_t size_mb, int iters) {
    const size_t bytes = size_mb * 1024ULL * 1024ULL;
    const size_t n_vec = bytes / sizeof(float4);

    float4* d_src = nullptr;
    float4* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMemset(d_src, 0xA5, bytes));
    CUDA_CHECK(cudaMemset(d_dst, 0x00, bytes));

    const int block_size = 256;
    const int grid_size = 256;

    // Warmup
    for (int i = 0; i < 5; ++i) {
        copy_kernel_float4<<<grid_size, block_size>>>(d_src, d_dst, n_vec);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        copy_kernel_float4<<<grid_size, block_size>>>(d_src, d_dst, n_vec);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    const double avg_s = (static_cast<double>(ms) / iters) / 1000.0;
    // D2D copy reads `bytes` and writes `bytes` => 2 * bytes total DRAM traffic
    const double total_gb = (2.0 * static_cast<double>(bytes)) / 1e9;
    const double bw_gbs = total_gb / avg_s;
    const double eff_pct = (bw_gbs / 28.8) * 100.0;

    std::printf("Size: %3zu MB | Avg: %7.3f ms | D2D Kernel BW: %6.2f GB/s | Eff vs 28.8 GB/s: %5.1f%%\n",
                size_mb, ms / iters, bw_gbs, eff_pct);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, VRAM: %zu MB)\n",
                prop.name, prop.major, prop.minor,
                static_cast<size_t>(prop.totalGlobalMem / (1024ULL * 1024ULL)));

    const std::vector<size_t> sizes_mb = {64, 128, 256};
    for (size_t s : sizes_mb) {
        run_bench(s, 50);
    }
    return 0;
}
