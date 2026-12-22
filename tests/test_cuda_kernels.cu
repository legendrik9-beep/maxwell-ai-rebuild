// Stage B1: gemv_q4_f32 / gemv_q8_f32 vs CPU reference (double) + effective DDR3 bandwidth.
// Build: nvcc -O3 -arch=sm_50 (see CMake target test_cuda_kernels).
#include "../src/cuda/kernels.cuh"
#include "mxw_format.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

static const double BASELINE_GBS = 26.0;   // docs/BENCHMARKS.md (net DDR3)
static const double GATE_GBS     = 19.5;   // 75 %
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return (uint32_t)(rng_s >> 16); }
static float rndf() { return (float)(rnd() & 0xFFFFFF) / 8388608.0f - 1.0f; }   // [-1,1)

struct Shape { const char* name; int M, K; bool q8; };

struct Result { double err_abs, err_rel, gbs; };

static Result run(const Shape& s, int R) {
    const size_t nb = (size_t)s.M * (s.K / 32);
    const size_t qbytes = s.q8 ? nb * 32 : nb * 16;
    std::vector<uint8_t> hq(qbytes);
    std::vector<float> hs(nb), hx(s.K), hy(s.M);
    for (size_t i = 0; i < qbytes; i += 4) { uint32_t v = rnd() ^ (rnd() << 16); memcpy(&hq[i], &v, 4); }
    for (auto& v : hs) v = (0.002f + 0.01f * (rnd() & 0xFFFF) / 65536.0f);
    for (auto& v : hx) v = rndf();
    if (s.q8) for (size_t i = 0; i < qbytes; ++i) if ((int8_t)hq[i] == -128) hq[i] = 0x81;  // symmetric [-127,127]

    // CPU reference (double), exactly the format semantics of mxw_format.h
    std::vector<double> ref(s.M);
    const int bpr = s.K / 32;
    for (int r = 0; r < s.M; ++r) {
        double acc = 0;
        for (int b = 0; b < bpr; ++b) {
            const size_t bi = (size_t)r * bpr + b;
            double d = 0;
            if (s.q8) {
                const int8_t* q = (const int8_t*)&hq[bi * 32];
                for (int i = 0; i < 32; ++i) d += (double)q[i] * hx[b * 32 + i];
            } else {
                const uint32_t* q = (const uint32_t*)&hq[bi * 16];
                for (int i = 0; i < 32; ++i) d += (double)((int)((q[i >> 3] >> ((i & 7) << 2)) & 0xF) - 8) * hx[b * 32 + i];
                // identical to mxw_q4s_dequant_elem(q, 1.0f, i)
            }
            acc += d * hs[bi];
        }
        ref[r] = acc;
    }

    // Rotate through copies so the working set exceeds L2 (2 MB) by far -> DRAM bandwidth.
    const size_t wbytes = qbytes + nb * 4;
    int copies = (int)std::min<size_t>(32, std::max<size_t>(1, (size_t)(96u << 20) / wbytes + 1));
    std::vector<void*> dq(copies); std::vector<float*> ds(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&dq[c], qbytes)); CK(cudaMalloc(&ds[c], nb * 4));
        CK(cudaMemcpy(dq[c], hq.data(), qbytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ds[c], hs.data(), nb * 4, cudaMemcpyHostToDevice));
    }
    float *dx, *dy;
    CK(cudaMalloc(&dx, s.K * 4)); CK(cudaMalloc(&dy, s.M * 4));
    CK(cudaMemcpy(dx, hx.data(), s.K * 4, cudaMemcpyHostToDevice));
    auto launch = [&](int c) {
        cudaError_t e = s.q8 ? mxw_cuda::gemv_q8_f32((const int8_t*)dq[c], ds[c], dx, dy, s.M, s.K, 0, R)
                             : mxw_cuda::gemv_q4_f32((const uint32_t*)dq[c], ds[c], dx, dy, s.M, s.K, 0, R);
        CK(e);
    };
    CK(cudaMemset(dy, 0xFF, s.M * 4));
    launch(0); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy.data(), dy, s.M * 4, cudaMemcpyDeviceToHost));
    double maxabs = 0, maxref = 1.0;
    for (int r = 0; r < s.M; ++r) {
        double d = std::fabs((double)hy[r] - ref[r]);
        if (!(d == d)) d = 1e30;
        maxabs = std::max(maxabs, d); maxref = std::max(maxref, std::fabs(ref[r]));
    }

    const int WARM = std::max(10, copies), ITERS = std::max(20, copies * 2);
    for (int i = 0; i < WARM; ++i) launch(i % copies);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < ITERS; ++i) launch(i % copies);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    const double bytes = (double)wbytes + s.K * 4.0 + s.M * 4.0;
    const double gbs = bytes / ((ms / ITERS) * 1e-3) / 1e9;
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    for (int c = 0; c < copies; ++c) { cudaFree(dq[c]); cudaFree(ds[c]); }
    cudaFree(dx); cudaFree(dy);
    return {maxabs, maxabs / maxref, gbs};
}

struct GemmShape { const char* name; int M, N, K; bool resid; };
struct GemmResult { double err_abs, err_rel, gflops; };

static GemmResult run_gemm(const GemmShape& s) {
    const int bpr = s.K / 32;
    const size_t nb = (size_t)s.M * bpr;
    const size_t qbytes = nb * 16;
    std::vector<uint8_t> hq(qbytes);
    std::vector<float> hs(nb), hx((size_t)s.N * s.K), hres((size_t)s.N * s.M), hy((size_t)s.N * s.M);
    for (size_t i = 0; i < qbytes; i += 4) { uint32_t v = rnd() ^ (rnd() << 16); memcpy(&hq[i], &v, 4); }
    for (auto& v : hs) v = (0.002f + 0.01f * (rnd() & 0xFFFF) / 65536.0f);
    for (auto& v : hx) v = rndf();
    for (auto& v : hres) v = s.resid ? rndf() : 0.f;

    // CPU reference (double) on a sample of rows (all rows for small shapes, up to 256 rows for large)
    std::vector<double> ref((size_t)s.N * s.M, 0.0);
    // Dequantize W once into double [M, K] only for checked rows to keep test fast
    const int check_n = s.N;
    const int step_m = (s.M > 512 && s.N > 32) ? 7 : 1;
    std::vector<float> wrow(s.K);
    for (int m = 0; m < s.M; m += step_m) {
        for (int b = 0; b < bpr; ++b) {
            const size_t bi = (size_t)m * bpr + b;
            const uint32_t* q = (const uint32_t*)&hq[bi * 16];
            const float sc = hs[bi];
            for (int i = 0; i < 32; ++i)
                wrow[b * 32 + i] = (float)((int)((q[i >> 3] >> ((i & 7) << 2)) & 0xF) - 8) * sc;
        }
        for (int n = 0; n < check_n; ++n) {
            double acc = s.resid ? (double)hres[(size_t)n * s.M + m] : 0.0;
            const float* xn = &hx[(size_t)n * s.K];
            for (int k = 0; k < s.K; ++k) acc += (double)wrow[k] * (double)xn[k];
            ref[(size_t)n * s.M + m] = acc;
        }
    }

    uint32_t* dq; float *ds, *dx, *dy;
    CK(cudaMalloc(&dq, qbytes)); CK(cudaMalloc(&ds, nb * 4));
    CK(cudaMalloc(&dx, hx.size() * 4)); CK(cudaMalloc(&dy, hy.size() * 4));
    CK(cudaMemcpy(dq, hq.data(), qbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, hs.data(), nb * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    if (s.resid) CK(cudaMemcpy(dy, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
    else         CK(cudaMemset(dy, 0xFF, hy.size() * 4));

    // Verify in-place residual aliasing (y == resid) when s.resid == true
    CK(mxw_cuda::gemm_q4_f32(dq, ds, dx, dy, s.resid ? dy : nullptr, s.M, s.N, s.K, 0));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));

    double maxabs = 0, maxref = 1.0;
    for (int m = 0; m < s.M; m += step_m) {
        for (int n = 0; n < check_n; ++n) {
            const size_t idx = (size_t)n * s.M + m;
            double d = std::fabs((double)hy[idx] - ref[idx]);
            if (!(d == d)) d = 1e30;
            maxabs = std::max(maxabs, d);
            maxref = std::max(maxref, std::fabs(ref[idx]));
        }
    }

    // Benchmark GFLOP/s
    const int WARM = 5, ITERS = (s.N >= 64 && s.K >= 2048) ? 20 : 40;
    for (int i = 0; i < WARM; ++i)
        CK(mxw_cuda::gemm_q4_f32(dq, ds, dx, dy, s.resid ? dy : nullptr, s.M, s.N, s.K, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < ITERS; ++i)
        CK(mxw_cuda::gemm_q4_f32(dq, ds, dx, dy, s.resid ? dy : nullptr, s.M, s.N, s.K, 0));
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    const double flops = 2.0 * (double)s.M * (double)s.N * (double)s.K;
    const double gflops = flops / ((ms / ITERS) * 1e-3) / 1e9;
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(dy);
    return {maxabs, maxabs / maxref, gflops};
}

int main(int argc, char** argv) {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("Device: %s sm_%d%d, %d SMM, %.0f MiB\n", p.name, p.major, p.minor, p.multiProcessorCount, p.totalGlobalMem / 1048576.0);
    // One-time GPU warmup (~40 ms) so clocks boost to P0 before measuring small shapes.
    {
        void* dw = nullptr;
        CK(cudaMalloc(&dw, 16u << 20));
        for (int i = 0; i < 60; ++i) CK(cudaMemsetAsync(dw, i, 16u << 20));
        CK(cudaDeviceSynchronize());
        CK(cudaFree(dw));
    }
    const Shape shapes[] = {
        {"0.6B k_proj/v_proj  Q4", 1024, 1024, false},
        {"0.6B q_proj         Q4", 2048, 1024, false},
        {"0.6B o_proj         Q4", 1024, 2048, false},
        {"0.6B gate/up        Q4", 3072, 1024, false},
        {"0.6B down_proj      Q4", 1024, 3072, false},
        {"1.7B q_proj/o_proj  Q4", 2048, 2048, false},
        {"1.7B gate/up        Q4", 6144, 2048, false},
        {"1.7B down_proj      Q4", 2048, 6144, false},
        {"odd-blocks K=128    Q4", 777, 128, false},
        {"odd-blocks K=2176   Q4", 1000, 2176, false},
        {"0.6B lm_head        Q8", 151936, 1024, true},
        {"1.7B lm_head        Q8", 151936, 2048, true},
        {"small K=1024        Q8", 2048, 1024, true},
        {"odd-blocks K=128    Q8", 777, 128, true},
        {"odd-blocks K=2176   Q8", 1000, 2176, true},
    };
    int fails = 0;
    for (int R = 2; R >= 1; --R) {
        printf("\n=== rows_per_warp = %d ===\n", R);
        mxw_cuda::gemv_print_attrs(R);
        printf("%-24s %7s %5s | %-10s %-10s | %8s %7s | gate\n", "shape", "M", "K", "abs_err", "rel_err", "GB/s", "%base");
        for (const Shape& s : shapes) {
            Result r = run(s, R);
            bool big = (size_t)s.M * s.K >= 2000000;  // gate only for model-sized shapes (>= 2M weights)
            bool err_ok = r.err_rel < 1e-4;
            bool bw_ok = !big || r.gbs >= GATE_GBS;
            bool is_odd = s.name[0] == 'o';
            if (is_odd) bw_ok = true;
            printf("%-24s %7d %5d | %-10.3e %-10.3e | %8.2f %6.1f%% | err:%s bw:%s\n", s.name, s.M, s.K, r.err_abs, r.err_rel,
                   r.gbs, 100.0 * r.gbs / BASELINE_GBS, err_ok ? "OK" : "FAIL", is_odd ? "n/a" : (bw_ok ? "OK" : "FAIL"));
            if (!err_ok || (R == 2 && !bw_ok)) ++fails;  // R=2 is the production variant; R=1 only informational for BW
        }
    }

    printf("\n=== Phase 5C: gemm_q4_f32 (sm_50 custom tiled GEMM) ===\n");
    mxw_cuda::gemm_print_attrs();
    const GemmShape gshapes[] = {
        {"odd N=1  K=1024",        1024,   1, 1024, false},
        {"odd N=7  K=1024",        2048,   7, 1024, false},
        {"odd M=777 N=29 K=128",    777,  29,  128, false},
        {"odd M=777 N=29 rs",       777,  29,  128, true},
        {"odd N=29 K=2048",        2048,  29, 2048, false},
        {"odd M=777 N=67 K=128",    777,  67,  128, false},
        {"odd M=777 N=67 rs",       777,  67,  128, true},
        {"0.6B q_proj  N=64",      2048,  64, 1024, false},
        {"0.6B q_proj  N=128",     2048, 128, 1024, false},
        {"0.6B gate/up N=128",     3072, 128, 1024, false},
        {"1.7B q/o     N=64",      2048,  64, 2048, false},
        {"1.7B q/o     N=128",     2048, 128, 2048, false},
        {"1.7B o+resid N=128",     2048, 128, 2048, true},
        {"1.7B gate/up N=128",     6144, 128, 2048, false},
        {"1.7B down    N=128",     2048, 128, 6144, false},
        {"1.7B down+rs N=128",     2048, 128, 6144, true},
    };
    printf("%-24s %6s %4s %5s %5s | %-10s %-10s | %9s | status\n",
           "shape", "M", "N", "K", "resid", "abs_err", "rel_err", "GFLOP/s");
    for (const GemmShape& gs : gshapes) {
        GemmResult r = run_gemm(gs);
        bool err_ok = r.err_rel < 1e-4;
        printf("%-24s %6d %4d %5d %5s | %-10.3e %-10.3e | %9.2f | %s\n",
               gs.name, gs.M, gs.N, gs.K, gs.resid ? "yes" : "no", r.err_abs, r.err_rel, r.gflops,
               err_ok ? "OK" : "FAIL");
        if (!err_ok) ++fails;
    }

    printf("\nTolerance: max|d| / max(1, max|ref|) < 1e-4 ; gate >= %.1f GB/s (%.0f%% of %.1f)\n", GATE_GBS, 100 * GATE_GBS / BASELINE_GBS, BASELINE_GBS);
    printf("RESULT: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
