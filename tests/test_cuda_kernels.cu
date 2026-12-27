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
#include <unordered_set>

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

// Isolated INT8 KV attention equivalence: attention_decode_i8(pos=t) vs attention_prefill_i8(query at pos=t)
// on the exact same INT8 KV cache content (including Split-K boundary at len=900).
static int run_attention_i8_equivalence() {
    printf("\n=== Isolated INT8 Attention: attention_decode_i8 vs attention_prefill_i8 ===\n");
    const int nH = 16, nKV = 8, D = 128, max_seq = 1024;
    const size_t kv_slots = (size_t)nKV * max_seq;
    const size_t kv_elems = kv_slots * D;
    std::vector<int8_t> hki(kv_elems), hvi(kv_elems);
    std::vector<float> hks(kv_slots), hvs(kv_slots);

    for (size_t s = 0; s < kv_slots; ++s) {
        hks[s] = 0.005f + 0.02f * (float)(rnd() & 0xFFFF) / 65536.0f;
        hvs[s] = 0.005f + 0.02f * (float)(rnd() & 0xFFFF) / 65536.0f;
        for (int d = 0; d < D; ++d) {
            int kv = (int)(rnd() % 255) - 127;  // symmetric [-127, 127]
            int vv = (int)(rnd() % 255) - 127;
            hki[s * D + d] = (int8_t)kv;
            hvi[s * D + d] = (int8_t)vv;
        }
    }

    struct Case { int len; int C; };
    const Case cases[] = {
        {37,  9},
        {150, 17},
        {900, 23},
    };
    const int maxC = 23;
    const size_t part_n = (size_t)nH * mxw_cuda::kAttnMaxSplits;

    int8_t *dki = nullptr, *dvi = nullptr;
    float *dks = nullptr, *dvs = nullptr;
    float *dq = nullptr, *dout_pre = nullptr, *dout_dec = nullptr;
    float *dpo = nullptr, *dpm = nullptr, *dpl = nullptr;

    CK(cudaMalloc(&dki, kv_elems));
    CK(cudaMalloc(&dvi, kv_elems));
    CK(cudaMalloc(&dks, kv_slots * sizeof(float)));
    CK(cudaMalloc(&dvs, kv_slots * sizeof(float)));
    CK(cudaMalloc(&dq, (size_t)maxC * nH * D * sizeof(float)));
    CK(cudaMalloc(&dout_pre, (size_t)maxC * nH * D * sizeof(float)));
    CK(cudaMalloc(&dout_dec, (size_t)nH * D * sizeof(float)));
    CK(cudaMalloc(&dpo, part_n * D * sizeof(float)));
    CK(cudaMalloc(&dpm, part_n * sizeof(float)));
    CK(cudaMalloc(&dpl, part_n * sizeof(float)));

    CK(cudaMemcpy(dki, hki.data(), kv_elems, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dvi, hvi.data(), kv_elems, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dks, hks.data(), kv_slots * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dvs, hvs.data(), kv_slots * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> hq((size_t)maxC * nH * D);
    std::vector<float> hpre((size_t)maxC * nH * D);
    std::vector<float> hdec((size_t)nH * D);

    int local_fails = 0;
    printf("%-12s %5s %5s %5s | %-10s %-10s | status\n",
           "case", "len", "C", "pos", "abs_err", "rel_err");

    for (const Case& tc : cases) {
        const int start_pos = tc.len - tc.C;
        const size_t q_elems = (size_t)tc.C * nH * D;
        for (size_t i = 0; i < q_elems; ++i) hq[i] = rndf();
        CK(cudaMemcpy(dq, hq.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(dout_pre, 0xFF, q_elems * sizeof(float)));

        CK(mxw_cuda::attention_prefill_i8(dq, dki, dks, dvi, dvs, dout_pre,
                                          start_pos, tc.C, max_seq, nH, nKV, 0));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hpre.data(), dout_pre, q_elems * sizeof(float), cudaMemcpyDeviceToHost));

        const int check_cs[] = {0, tc.C - 2, tc.C - 1};
        for (int c : check_cs) {
            const int pos = start_pos + c;
            const int dec_len = pos + 1;
            CK(cudaMemset(dout_dec, 0xFF, (size_t)nH * D * sizeof(float)));
            CK(mxw_cuda::attention_decode_i8(dq + (size_t)c * nH * D,
                                             dki, dks, dvi, dvs, dout_dec,
                                             dpo, dpm, dpl,
                                             dec_len, max_seq, nH, nKV, 0));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hdec.data(), dout_dec, (size_t)nH * D * sizeof(float), cudaMemcpyDeviceToHost));

            double max_abs = 0.0, max_ref = 1.0;
            bool finite_ok = true;
            const float* pre_row = hpre.data() + (size_t)c * nH * D;
            for (int i = 0; i < nH * D; ++i) {
                if (!std::isfinite(hdec[i]) || !std::isfinite(pre_row[i])) {
                    finite_ok = false;
                    max_abs = 1e30;
                    break;
                }
                const double d = std::fabs((double)hdec[i] - (double)pre_row[i]);
                max_abs = std::max(max_abs, d);
                max_ref = std::max(max_ref, std::fabs((double)hdec[i]));
            }
            const double max_rel = max_abs / max_ref;
            const bool ok = finite_ok && (max_rel < 1e-4);
            printf("i8_attn_eq   %5d %5d %5d | %-10.3e %-10.3e | %s\n",
                   dec_len, tc.C, pos, max_abs, max_rel, ok ? "OK" : "FAIL");
            if (!ok) ++local_fails;
        }
    }

    cudaFree(dki); cudaFree(dvi); cudaFree(dks); cudaFree(dvs);
    cudaFree(dq); cudaFree(dout_pre); cudaFree(dout_dec);
    cudaFree(dpo); cudaFree(dpm); cudaFree(dpl);
    return local_fails;
}

// Block 3: Presence-/Repetition-Penalty kernel + argmax_logits vs CPU reference
static int run_penalty_tests() {
    printf("\n=== Block 3: apply_penalties + argmax_logits vs CPU ref ===\n");
    const int V = 151936;
    std::vector<float> base_logits(V);
    for (int i = 0; i < V; ++i) base_logits[i] = rndf() * 3.0f;  // [-3, 3)
    base_logits[1000] = 6.0f;   // initial argmax (positive)
    base_logits[2000] = 5.0f;   // second highest (unseen)
    base_logits[3000] = -2.0f;  // negative seen token
    base_logits[42]   = 0.0f;   // zero seen token

    // Raw history with duplicates: each unique token must be penalized exactly once.
    const std::vector<uint32_t> raw_hist = {1000u, 3000u, 1000u, 1000u, 42u, 3000u, 42u, 12345u, 12345u};
    std::vector<uint32_t> uniq_hist;
    {
        std::unordered_set<uint32_t> seen;
        for (uint32_t t : raw_hist) {
            if (seen.insert(t).second) uniq_hist.push_back(t);
        }
    }

    float* d_logits = nullptr;
    uint32_t* d_toks = nullptr;
    int* d_arg = nullptr;
    CK(cudaMalloc(&d_logits, (size_t)V * sizeof(float)));
    CK(cudaMalloc(&d_toks, uniq_hist.size() * sizeof(uint32_t)));
    CK(cudaMalloc(&d_arg, sizeof(int)));
    CK(cudaMemcpy(d_toks, uniq_hist.data(), uniq_hist.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    struct PenCase { const char* name; float pres; float rep; int exp_argmax; };
    const PenCase cases[] = {
        {"presence=1.5 only",     1.5f, 1.0f, 2000},
        {"rep=1.5 only",          0.0f, 1.5f, 2000},
        {"pres=1.5 + rep=1.2",    1.5f, 1.2f, 2000},
        {"neutral (0.0 / 1.0)",   0.0f, 1.0f, 1000},
    };

    int local_fails = 0;
    std::vector<float> ref(V), got(V);
    for (const PenCase& tc : cases) {
        ref = base_logits;
        if (tc.pres != 0.0f || tc.rep != 1.0f) {
            std::unordered_set<uint32_t> seen;
            for (uint32_t t : raw_hist) {
                if (t < (uint32_t)V && seen.insert(t).second) {
                    float l = ref[t];
                    if (tc.rep != 1.0f) l = (l > 0.0f) ? (l / tc.rep) : (l * tc.rep);
                    if (tc.pres != 0.0f) l -= tc.pres;
                    ref[t] = l;
                }
            }
        }
        CK(cudaMemcpy(d_logits, base_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));
        CK(mxw_cuda::apply_penalties(d_logits, V, d_toks, (int)uniq_hist.size(), tc.pres, tc.rep, 0));
        CK(mxw_cuda::argmax_logits(d_logits, V, d_arg, 0));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
        int got_arg = -1;
        CK(cudaMemcpy(&got_arg, d_arg, sizeof(int), cudaMemcpyDeviceToHost));

        double max_abs = 0.0;
        for (int i = 0; i < V; ++i) max_abs = std::max(max_abs, std::fabs((double)got[i] - (double)ref[i]));
        const bool ok = (max_abs < 1e-6) && (got_arg == tc.exp_argmax);
        printf("  %-22s | max_abs=%.3e | argmax=%d (exp %d) | %s\n",
               tc.name, max_abs, got_arg, tc.exp_argmax, ok ? "OK" : "FAIL");
        if (!ok) ++local_fails;
    }

    // Invalid repetition_penalty <= 0 must return cudaErrorInvalidValue
    const cudaError_t bad_rep = mxw_cuda::apply_penalties(d_logits, V, d_toks, (int)uniq_hist.size(), 0.0f, 0.0f, 0);
    const bool bad_rep_ok = (bad_rep == cudaErrorInvalidValue);
    printf("  %-22s | err=%d (exp %d) | %s\n", "invalid rep=0.0", (int)bad_rep, (int)cudaErrorInvalidValue,
           bad_rep_ok ? "OK" : "FAIL");
    if (!bad_rep_ok) ++local_fails;

    cudaFree(d_logits); cudaFree(d_toks); cudaFree(d_arg);
    return local_fails;
}

// Block 3: Fast Top-K / Top-P GPU sampler correctness + latency benchmark
static int run_sampler_tests() {
    printf("\n=== Block 3: Fast Top-K / Top-P GPU sampler ===\n");
    const int V = 151936;
    int local_fails = 0;
    float* d_logits = nullptr;
    int* d_out = nullptr;
    mxw_cuda::SampleScratch* d_scratch = nullptr;
    mxw_cuda::SampleScratch* d_scratch2 = nullptr;
    CK(cudaMalloc(&d_logits, (size_t)V * sizeof(float)));
    CK(cudaMalloc(&d_out, sizeof(int)));
    CK(cudaMalloc(&d_scratch, sizeof(mxw_cuda::SampleScratch)));
    CK(cudaMalloc(&d_scratch2, sizeof(mxw_cuda::SampleScratch)));
    CK(cudaMemset(d_scratch, 0, sizeof(mxw_cuda::SampleScratch)));
    CK(cudaMemset(d_scratch2, 0, sizeof(mxw_cuda::SampleScratch)));

    // 1) Top-K boundary + determinism + SampleScratch isolation
    std::vector<float> h_logits(V);
    for (int i = 0; i < V; ++i) h_logits[i] = -5.0f + rndf() * 4.0f;  // [-9, -1)
    std::unordered_set<int> top20_set;
    for (int k = 0; k < 20; ++k) {
        const int idx = k * 7000 + 13;
        h_logits[idx] = 10.0f - 0.1f * (float)k;
        top20_set.insert(idx);
    }
    CK(cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));

    bool topk_ok = true;
    std::vector<int> first_run(16);
    for (int c = 0; c < 200; ++c) {
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 20, 1.0f, 12345ull, (uint64_t)c, d_out, d_scratch, 0));
        int tok = -1;
        CK(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (top20_set.find(tok) == top20_set.end()) topk_ok = false;
        if (c < 16) first_run[c] = tok;
    }
    bool det_ok = true;
    for (int c = 0; c < 16; ++c) {
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 20, 1.0f, 12345ull, (uint64_t)c, d_out, d_scratch2, 0));
        int tok = -1;
        CK(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (tok != first_run[c]) det_ok = false;
    }
    const cudaError_t null_sc_err = mxw_cuda::sample_logits(d_logits, V, 1.0f, 20, 1.0f, 12345ull, 0ull, d_out, nullptr, 0);
    if (null_sc_err != cudaErrorInvalidValue) det_ok = false;
    printf("  %-26s | %s\n", "top-k=20 bounds", topk_ok ? "OK" : "FAIL");
    printf("  %-26s | %s\n", "seed det + SampleScratch", det_ok ? "OK" : "FAIL");
    if (!topk_ok) ++local_fails;
    if (!det_ok) ++local_fails;

    // 2) Top-P nucleus distribution (probs 0.50, 0.30, 0.15, 0.05; top_p=0.75 keeps only first 2)
    std::fill(h_logits.begin(), h_logits.end(), -50.0f);
    h_logits[10]     = std::log(0.50f);
    h_logits[50000]  = std::log(0.30f);
    h_logits[100000] = std::log(0.15f);
    h_logits[150000] = std::log(0.05f);
    CK(cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));

    int cnt_10 = 0, cnt_50k = 0, cnt_other = 0;
    const int N_DRAWS = 500;
    for (int c = 0; c < N_DRAWS; ++c) {
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 20, 0.75f, 999ull, (uint64_t)c, d_out, d_scratch, 0));
        int tok = -1;
        CK(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (tok == 10) ++cnt_10;
        else if (tok == 50000) ++cnt_50k;
        else ++cnt_other;
    }
    const double p10 = (double)cnt_10 / (double)N_DRAWS;  // expected 0.50 / 0.80 = 0.625
    const bool topp_ok = (cnt_other == 0) && (p10 > 0.52 && p10 < 0.73);
    printf("  %-26s | p(10)=%.3f (exp 0.625), other=%d | %s\n",
           "top-k=20 top-p=0.75", p10, cnt_other, topp_ok ? "OK" : "FAIL");
    if (!topp_ok) ++local_fails;

    // 3) top_k=0 fallback with top_p=0.75
    int fb_other = 0;
    for (int c = 0; c < 64; ++c) {
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 0, 0.75f, 777ull, (uint64_t)c, d_out, d_scratch, 0));
        int tok = -1;
        CK(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (tok != 10 && tok != 50000) ++fb_other;
    }
    const bool fb_ok = (fb_other == 0);
    printf("  %-26s | other=%d | %s\n", "top-k=0 top-p=0.75 fb", fb_other, fb_ok ? "OK" : "FAIL");
    if (!fb_ok) ++local_fails;

    // 4) temp=0 invalid guard in sample_logits + greedy argmax_logits
    const cudaError_t t0_err = mxw_cuda::sample_logits(d_logits, V, 0.0f, 20, 0.95f, 42ull, 0ull, d_out, d_scratch, 0);
    CK(mxw_cuda::argmax_logits(d_logits, V, d_out, 0));
    int greedy_tok = -1;
    CK(cudaMemcpy(&greedy_tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    const bool greedy_ok = (t0_err == cudaErrorInvalidValue) && (greedy_tok == 10);
    printf("  %-26s | t0_err=%d greedy=%d (exp 10) | %s\n",
           "temp=0 guard + argmax", (int)t0_err, greedy_tok, greedy_ok ? "OK" : "FAIL");
    if (!greedy_ok) ++local_fails;

    // 5) Micro-benchmark: sample_logits latency on realistic V=151936 distribution
    for (int i = 0; i < V; ++i) h_logits[i] = rndf() * 8.0f;
    for (int k = 0; k < 32; ++k) h_logits[k * 4000 + 7] = 16.0f - 0.15f * (float)k;
    CK(cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < 10; ++i)
        CK(mxw_cuda::sample_logits(d_logits, V, 0.6f, 20, 0.95f, 42ull, (uint64_t)i, d_out, d_scratch, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int ITERS = 100;
    CK(cudaEventRecord(e0));
    for (int i = 0; i < ITERS; ++i)
        CK(mxw_cuda::sample_logits(d_logits, V, 0.6f, 20, 0.95f, 42ull, (uint64_t)i, d_out, d_scratch, 0));
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("  %-26s | %.3f ms/call (V=%d, top_k=20, top_p=0.95)\n",
           "sample_logits latency", ms / ITERS, V);
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));

    cudaFree(d_logits); cudaFree(d_out); cudaFree(d_scratch); cudaFree(d_scratch2);
    return local_fails;
}

// ===========================================================================================
// v2.0 Phase 2A: Isolated LFM3 CUDA Kernel Unit Tests
// ===========================================================================================

// 1. Gated Short Convolution (k = 7, D = 2048): decode (16 steps) + prefill (T=1,7,13,128) + equiv
static int run_lfm3_short_conv_tests() {
    printf("\n=== Phase 2A.1: short_conv1d_decode & short_conv1d_prefill (k=7, D=2048) ===\n");
    const int D = 2048;
    const int maxT = 128;
    std::vector<float> h_w((size_t)D * 7), h_bias(D), h_init_state((size_t)6 * D);
    std::vector<float> h_bcx((size_t)maxT * 3 * D);
    for (auto& v : h_w) v = rndf() * 0.5f;
    for (auto& v : h_bias) v = rndf() * 0.25f;
    for (auto& v : h_init_state) v = rndf();
    for (auto& v : h_bcx) v = rndf();

    auto cpu_short_conv = [&](const float* bcx, const float* w, const float* bias,
                              std::vector<float>& state, std::vector<float>& out, int T) {
        out.assign((size_t)T * D, 0.f);
        for (int t = 0; t < T; ++t) {
            const float* row = bcx + (size_t)t * 3 * D;
            const float* B = row;
            const float* C = row + D;
            const float* X = row + 2 * D;
            for (int d = 0; d < D; ++d) {
                const double u = (double)B[d] * (double)X[d];
                double acc = bias ? (double)bias[d] : 0.0;
                const float* cw = w + (size_t)d * 7;
                for (int k = 0; k < 6; ++k) acc += (double)cw[k] * (double)state[(size_t)k * D + d];
                acc += (double)cw[6] * u;
                out[(size_t)t * D + d] = (float)((double)C[d] * acc);
                for (int k = 0; k < 5; ++k) state[(size_t)k * D + d] = state[(size_t)(k + 1) * D + d];
                state[(size_t)5 * D + d] = (float)u;
            }
        }
    };

    float *d_bcx = nullptr, *d_w = nullptr, *d_bias = nullptr;
    float *d_st_dec = nullptr, *d_st_pre = nullptr, *d_out_dec = nullptr, *d_out_pre = nullptr;
    CK(cudaMalloc(&d_bcx, h_bcx.size() * sizeof(float)));
    CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CK(cudaMalloc(&d_st_dec, h_init_state.size() * sizeof(float)));
    CK(cudaMalloc(&d_st_pre, h_init_state.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_dec, (size_t)maxT * D * sizeof(float)));
    CK(cudaMalloc(&d_out_pre, (size_t)maxT * D * sizeof(float)));
    CK(cudaMemcpy(d_bcx, h_bcx.data(), h_bcx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));

    int local_fails = 0;
    struct Case { const char* name; int T; bool zero_init; bool with_bias; };
    const Case cases[] = {
        {"decode 16 steps (zero st)", 16,  true,  false},
        {"prefill T=1   (non0 st)",    1,  false, false},
        {"prefill T=7   (non0 st)",    7,  false, false},
        {"prefill T=13  (non0 st)",   13,  false, false},
        {"prefill T=128 (non0 st)",  128,  false, false},
        {"prefill T=128 (zero st)",  128,  true,  false},
        {"prefill T=13  (+bias)",     13,  false, true},
    };

    printf("  %-26s | %-10s %-10s | %-10s %-10s | status\n",
           "case", "out_vs_cpu", "st_vs_cpu", "dec_vs_pre", "st_d_vs_p");
    for (const Case& tc : cases) {
        std::vector<float> st_init = tc.zero_init ? std::vector<float>((size_t)6 * D, 0.f) : h_init_state;
        std::vector<float> ref_st = st_init, ref_out;
        cpu_short_conv(h_bcx.data(), h_w.data(), tc.with_bias ? h_bias.data() : nullptr, ref_st, ref_out, tc.T);

        // Run T sequential decode steps
        CK(cudaMemcpy(d_st_dec, st_init.data(), st_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out_dec, 0xFF, (size_t)tc.T * D * sizeof(float)));
        for (int t = 0; t < tc.T; ++t) {
            CK(mxw_cuda::short_conv1d_decode(d_bcx + (size_t)t * 3 * D, d_w,
                                             tc.with_bias ? d_bias : nullptr,
                                             d_st_dec, d_out_dec + (size_t)t * D, D, 0));
        }
        // Run single prefill call
        CK(cudaMemcpy(d_st_pre, st_init.data(), st_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out_pre, 0xFF, (size_t)tc.T * D * sizeof(float)));
        CK(mxw_cuda::short_conv1d_prefill(d_bcx, d_w, tc.with_bias ? d_bias : nullptr,
                                          d_st_pre, d_out_pre, tc.T, D, 0));
        CK(cudaDeviceSynchronize());

        std::vector<float> g_out_dec((size_t)tc.T * D), g_out_pre((size_t)tc.T * D);
        std::vector<float> g_st_dec((size_t)6 * D), g_st_pre((size_t)6 * D);
        CK(cudaMemcpy(g_out_dec.data(), d_out_dec, g_out_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_out_pre.data(), d_out_pre, g_out_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_st_dec.data(), d_st_dec, g_st_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_st_pre.data(), d_st_pre, g_st_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double err_out = 0.0, err_st = 0.0, eq_out = 0.0, eq_st = 0.0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            err_out = std::max(err_out, std::max(std::fabs((double)g_out_dec[i] - (double)ref_out[i]),
                                                 std::fabs((double)g_out_pre[i] - (double)ref_out[i])));
            eq_out  = std::max(eq_out, std::fabs((double)g_out_dec[i] - (double)g_out_pre[i]));
        }
        for (size_t i = 0; i < ref_st.size(); ++i) {
            err_st = std::max(err_st, std::max(std::fabs((double)g_st_dec[i] - (double)ref_st[i]),
                                               std::fabs((double)g_st_pre[i] - (double)ref_st[i])));
            eq_st  = std::max(eq_st, std::fabs((double)g_st_dec[i] - (double)g_st_pre[i]));
        }
        const bool ok = (err_out < 1e-5) && (err_st < 1e-5) && (eq_out < 1e-5) && (eq_st < 1e-5);
        printf("  %-26s | %-10.3e %-10.3e | %-10.3e %-10.3e | %s\n",
               tc.name, err_out, err_st, eq_out, eq_st, ok ? "OK" : "FAIL");
        if (!ok) ++local_fails;
    }

    cudaFree(d_bcx); cudaFree(d_w); cudaFree(d_bias);
    cudaFree(d_st_dec); cudaFree(d_st_pre); cudaFree(d_out_dec); cudaFree(d_out_pre);
    return local_fails;
}

// 2. Sandwich-Norm-Residual: rmsnorm_add_residual (T=1 & T=37) vs CPU ref
static int run_lfm3_rmsnorm_add_residual_tests() {
    printf("\n=== Phase 2A.2: rmsnorm_add_residual (T=1, T=37, H=2048) ===\n");
    const int H = 2048;
    const float eps = 1e-5f;
    const int Ts[] = {1, 37};
    const int maxT = 37;
    std::vector<float> h_x0((size_t)maxT * H), h_op((size_t)maxT * H), h_w(H);
    for (auto& v : h_x0) v = rndf() * 2.0f;
    for (auto& v : h_op) v = rndf() * 2.0f;
    for (auto& v : h_w)  v = 0.5f + rndf() * 0.5f;

    float *d_x = nullptr, *d_op = nullptr, *d_w = nullptr;
    CK(cudaMalloc(&d_x, h_x0.size() * sizeof(float)));
    CK(cudaMalloc(&d_op, h_op.size() * sizeof(float)));
    CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CK(cudaMemcpy(d_op, h_op.data(), h_op.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    int local_fails = 0;
    for (int T : Ts) {
        std::vector<double> ref((size_t)T * H);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < H; ++d) {
                const double v = (double)h_op[(size_t)t * H + d];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / (double)H + (double)eps);
            for (int d = 0; d < H; ++d) {
                ref[(size_t)t * H + d] = (double)h_x0[(size_t)t * H + d] +
                                         (double)h_op[(size_t)t * H + d] * inv * (double)h_w[d];
            }
        }
        CK(cudaMemcpy(d_x, h_x0.data(), (size_t)T * H * sizeof(float), cudaMemcpyHostToDevice));
        CK(mxw_cuda::rmsnorm_add_residual(d_x, d_op, d_w, T, H, eps, 0));
        CK(cudaDeviceSynchronize());
        std::vector<float> got((size_t)T * H);
        CK(cudaMemcpy(got.data(), d_x, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs((double)got[i] - ref[i]));
        }
        const bool ok = (max_abs < 1e-5);
        printf("  T=%-3d H=%d eps=%.0e | max_abs=%.3e | %s\n", T, H, eps, max_abs, ok ? "OK" : "FAIL");
        if (!ok) ++local_fails;
    }

    cudaFree(d_x); cudaFree(d_op); cudaFree(d_w);
    return local_fails;
}

// 3. Dual-RoPE + Zero-Tail Partial RoPE + GQA 16:4 + Ring KV-Write (Decode & Prefill, FP32 & INT8)
static int run_lfm3_qk_norm_rope_tests() {
    printf("\n=== Phase 2A.3: Dual-RoPE + Zero-Tail Partial RoPE + GQA 16:4 (Decode & Prefill) ===\n");
    const int nH = 16, nKV = 4, D = 128, D2 = 64;
    const float eps = 1e-5f;
    const int C = 17;
    const int max_seq = 512;

    std::vector<float> h_qn(D), h_kn(D);
    for (int d = 0; d < D; ++d) {
        h_qn[d] = 0.8f + 0.4f * rndf();
        h_kn[d] = 0.8f + 0.4f * rndf();
    }
    std::vector<float> h_q((size_t)C * nH * D), h_k((size_t)C * nKV * D), h_v((size_t)C * nKV * D);
    for (auto& v : h_q) v = rndf() * 2.0f;
    for (auto& v : h_k) v = rndf() * 2.0f;
    for (auto& v : h_v) v = rndf() * 2.0f;

    auto cpu_qk_rope = [&](const float* src, const float* nw, int pos, double theta, int rotary_pairs,
                           std::vector<float>& normed_out, std::vector<float>& rot_out) {
        normed_out.resize(D);
        rot_out.resize(D);
        if (nw != nullptr) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += (double)src[d] * (double)src[d];
            const double inv = 1.0 / std::sqrt(ss / (double)D + (double)eps);
            for (int d = 0; d < D; ++d) normed_out[d] = (float)((double)src[d] * inv * (double)nw[d]);
        } else {
            for (int d = 0; d < D; ++d) normed_out[d] = src[d];
        }
        rot_out = normed_out;
        for (int j = 0; j < rotary_pairs; ++j) {
            const double inv_f = std::pow(theta, -2.0 * (double)j / (double)D);
            const double ang = (double)pos * inv_f;
            const double co = std::cos(ang), si = std::sin(ang);
            const double x0 = (double)normed_out[j], x1 = (double)normed_out[j + D2];
            rot_out[j]      = (float)(x0 * co - x1 * si);
            rot_out[j + D2] = (float)(x1 * co + x0 * si);
        }
    };

    float *d_qn = nullptr, *d_kn = nullptr, *d_cs = nullptr;
    double *d_inv_freq = nullptr;
    float *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_kc = nullptr, *d_vc = nullptr;
    int8_t *d_kci = nullptr, *d_vci = nullptr;
    float *d_kcs = nullptr, *d_vcs = nullptr;
    const size_t kv_slots = (size_t)nKV * max_seq;
    CK(cudaMalloc(&d_qn, D * sizeof(float)));
    CK(cudaMalloc(&d_kn, D * sizeof(float)));
    CK(cudaMalloc(&d_cs, (size_t)C * D * sizeof(float)));
    CK(cudaMalloc(&d_inv_freq, D2 * sizeof(double)));
    CK(cudaMalloc(&d_qkv, (size_t)(nH + 2 * nKV) * D * sizeof(float)));
    CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CK(cudaMalloc(&d_kc, kv_slots * D * sizeof(float)));
    CK(cudaMalloc(&d_vc, kv_slots * D * sizeof(float)));
    CK(cudaMalloc(&d_kci, kv_slots * D));
    CK(cudaMalloc(&d_vci, kv_slots * D));
    CK(cudaMalloc(&d_kcs, kv_slots * sizeof(float)));
    CK(cudaMalloc(&d_vcs, kv_slots * sizeof(float)));
    CK(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    struct RopeCase { const char* name; int rotary_pairs; float theta; int start_pos; int ring_size; bool use_qknorm; };
    const RopeCase cases[] = {
        {"ZeroTail rot=32 th=1e6 lin", 32, 1000000.0f, 137,   0, true},
        {"FullRoPE rot=64 th=1e4 rng", 64,   10000.0f, 505, 512, true},
        {"NoQKNorm rot=32 th=1e6 lin", 32, 1000000.0f,  73,   0, false},
    };

    int local_fails = 0;
    for (const RopeCase& tc : cases) {
        const float* cur_d_qn = tc.use_qknorm ? d_qn : nullptr;
        const float* cur_d_kn = tc.use_qknorm ? d_kn : nullptr;
        const float* cur_h_qn = tc.use_qknorm ? h_qn.data() : nullptr;
        const float* cur_h_kn = tc.use_qknorm ? h_kn.data() : nullptr;
        const int kv_stride = (tc.ring_size > 0) ? tc.ring_size : max_seq;
        std::vector<double> h_inv_freq(D2);
        for (int j = 0; j < D2; ++j)
            h_inv_freq[j] = std::pow((double)tc.theta, -2.0 * (double)j / (double)D);
        CK(cudaMemcpy(d_inv_freq, h_inv_freq.data(), D2 * sizeof(double), cudaMemcpyHostToDevice));

        // ---- Decode test (single token at start_pos) ----
        std::vector<float> h_qkv((size_t)(nH + 2 * nKV) * D);
        std::memcpy(h_qkv.data(), h_q.data(), (size_t)nH * D * sizeof(float));
        std::memcpy(h_qkv.data() + (size_t)nH * D, h_k.data(), (size_t)nKV * D * sizeof(float));
        std::memcpy(h_qkv.data() + (size_t)(nH + nKV) * D, h_v.data(), (size_t)nKV * D * sizeof(float));
        CK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_kc, 0, kv_slots * D * sizeof(float)));
        CK(cudaMemset(d_vc, 0, kv_slots * D * sizeof(float)));

        CK(mxw_cuda::rope_table(tc.start_pos, d_inv_freq, D, d_cs, 0, tc.rotary_pairs));
        CK(mxw_cuda::qknorm_rope_kv(d_qkv, cur_d_qn, cur_d_kn, d_cs, d_kc, d_vc,
                                    tc.start_pos, max_seq, nH, nKV, eps, 0, tc.rotary_pairs, tc.ring_size));
        CK(cudaDeviceSynchronize());

        std::vector<float> g_cs(D), g_qkv(h_qkv.size()), g_kc(kv_slots * D), g_vc(kv_slots * D);
        CK(cudaMemcpy(g_cs.data(), d_cs, D * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_qkv.data(), d_qkv, g_qkv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_kc.data(), d_kc, g_kc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_vc.data(), d_vc, g_vc.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Verify rope_table tail is exact cos=1, sin=0 for j >= rotary_pairs
        double tail_cs_err = 0.0;
        for (int j = tc.rotary_pairs; j < D2; ++j) {
            tail_cs_err = std::max(tail_cs_err, std::fabs((double)g_cs[j] - 1.0));
            tail_cs_err = std::max(tail_cs_err, std::fabs((double)g_cs[D2 + j] - 0.0));
        }

        double max_q_err = 0.0, max_k_err = 0.0, max_v_err = 0.0, max_unrot_err = 0.0;
        const int dec_slot = (tc.ring_size > 0) ? (tc.start_pos % tc.ring_size) : tc.start_pos;
        for (int h = 0; h < nH; ++h) {
            std::vector<float> normed, rot;
            cpu_qk_rope(h_q.data() + (size_t)h * D, cur_h_qn, tc.start_pos, tc.theta, tc.rotary_pairs, normed, rot);
            for (int d = 0; d < D; ++d) {
                const double e = std::fabs((double)g_qkv[(size_t)h * D + d] - (double)rot[d]);
                max_q_err = std::max(max_q_err, e);
            }
            for (int j = tc.rotary_pairs; j < D2; ++j) {
                max_unrot_err = std::max(max_unrot_err, std::fabs((double)g_qkv[(size_t)h * D + j] - (double)normed[j]));
                max_unrot_err = std::max(max_unrot_err, std::fabs((double)g_qkv[(size_t)h * D + j + D2] - (double)normed[j + D2]));
            }
        }
        for (int h = 0; h < nKV; ++h) {
            std::vector<float> normed, rot;
            cpu_qk_rope(h_k.data() + (size_t)h * D, cur_h_kn, tc.start_pos, tc.theta, tc.rotary_pairs, normed, rot);
            const size_t base = ((size_t)h * kv_stride + dec_slot) * D;
            for (int d = 0; d < D; ++d) {
                max_k_err = std::max(max_k_err, std::fabs((double)g_kc[base + d] - (double)rot[d]));
                max_v_err = std::max(max_v_err, std::fabs((double)g_vc[base + d] - (double)h_v[(size_t)h * D + d]));
            }
            for (int j = tc.rotary_pairs; j < D2; ++j) {
                max_unrot_err = std::max(max_unrot_err, std::fabs((double)g_kc[base + j] - (double)normed[j]));
                max_unrot_err = std::max(max_unrot_err, std::fabs((double)g_kc[base + j + D2] - (double)normed[j + D2]));
            }
        }
        // Also check INT8 decode path when !use_qknorm
        double dec_i8_err = 0.0;
        if (!tc.use_qknorm) {
            CK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(mxw_cuda::qknorm_rope_kv_i8(d_qkv, nullptr, nullptr, d_cs, d_kci, d_kcs, d_vci, d_vcs,
                                           tc.start_pos, max_seq, nH, nKV, eps, 0, tc.rotary_pairs, tc.ring_size));
            CK(cudaDeviceSynchronize());
            std::vector<int8_t> g_kci(kv_slots * D);
            std::vector<float> g_kcs(kv_slots);
            CK(cudaMemcpy(g_kci.data(), d_kci, g_kci.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(g_kcs.data(), d_kcs, g_kcs.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int h = 0; h < nKV; ++h) {
                const size_t sidx = (size_t)h * kv_stride + dec_slot;
                const float ks = g_kcs[sidx];
                const float bound_k = ks * 0.5f + 1e-5f;
                for (int d = 0; d < D; ++d) {
                    const double dk = std::fabs((double)g_kci[sidx * D + d] * ks - (double)g_kc[sidx * D + d]);
                    if (dk > bound_k) dec_i8_err = std::max(dec_i8_err, dk);
                }
            }
        }
        const bool ok_dec = (max_q_err < 1e-5) && (max_k_err < 1e-5) && (max_v_err < 1e-6) &&
                            (max_unrot_err < 1e-5) && (tail_cs_err == 0.0) && (dec_i8_err == 0.0);
        printf("  %-26s DEC | q=%.2e k=%.2e v=%.2e tail=%.2e cs=%.1e | %s\n",
               tc.name, max_q_err, max_k_err, max_v_err, max_unrot_err, tail_cs_err, ok_dec ? "OK" : "FAIL");
        if (!ok_dec) ++local_fails;

        // ---- Batched Prefill test (C tokens, FP32 + INT8 KV) ----
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_kc, 0, kv_slots * D * sizeof(float)));
        CK(cudaMemset(d_vc, 0, kv_slots * D * sizeof(float)));

        CK(mxw_cuda::rope_table_batched(tc.start_pos, C, d_inv_freq, D, d_cs, 0, tc.rotary_pairs));
        CK(mxw_cuda::qknorm_rope_kv_batched(d_q, d_k, d_v, cur_d_qn, cur_d_kn, d_cs, d_kc, d_vc,
                                            tc.start_pos, C, max_seq, nH, nKV, eps, 0, tc.rotary_pairs, tc.ring_size));
        CK(cudaDeviceSynchronize());

        std::vector<float> g_q(h_q.size());
        CK(cudaMemcpy(g_q.data(), d_q, g_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_kc.data(), d_kc, g_kc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_vc.data(), d_vc, g_vc.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double pq_err = 0.0, pk_err = 0.0, pv_err = 0.0, punrot_err = 0.0;
        for (int c = 0; c < C; ++c) {
            const int pos = tc.start_pos + c;
            const int slot = (tc.ring_size > 0) ? (pos % tc.ring_size) : pos;
            for (int h = 0; h < nH; ++h) {
                std::vector<float> normed, rot;
                cpu_qk_rope(h_q.data() + ((size_t)c * nH + h) * D, cur_h_qn, pos, tc.theta, tc.rotary_pairs, normed, rot);
                const float* gqh = g_q.data() + ((size_t)c * nH + h) * D;
                for (int d = 0; d < D; ++d) pq_err = std::max(pq_err, std::fabs((double)gqh[d] - (double)rot[d]));
                for (int j = tc.rotary_pairs; j < D2; ++j) {
                    punrot_err = std::max(punrot_err, std::fabs((double)gqh[j] - (double)normed[j]));
                    punrot_err = std::max(punrot_err, std::fabs((double)gqh[j + D2] - (double)normed[j + D2]));
                }
            }
            for (int h = 0; h < nKV; ++h) {
                std::vector<float> normed, rot;
                cpu_qk_rope(h_k.data() + ((size_t)c * nKV + h) * D, cur_h_kn, pos, tc.theta, tc.rotary_pairs, normed, rot);
                const size_t base = ((size_t)h * kv_stride + slot) * D;
                const float* hvh = h_v.data() + ((size_t)c * nKV + h) * D;
                for (int d = 0; d < D; ++d) {
                    pk_err = std::max(pk_err, std::fabs((double)g_kc[base + d] - (double)rot[d]));
                    pv_err = std::max(pv_err, std::fabs((double)g_vc[base + d] - (double)hvh[d]));
                }
                for (int j = tc.rotary_pairs; j < D2; ++j) {
                    punrot_err = std::max(punrot_err, std::fabs((double)g_kc[base + j] - (double)normed[j]));
                    punrot_err = std::max(punrot_err, std::fabs((double)g_kc[base + j + D2] - (double)normed[j + D2]));
                }
            }
        }
        // Also check INT8 batched KV write against FP32 KV dequantization tolerance
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(mxw_cuda::qknorm_rope_kv_batched_i8(d_q, d_k, d_v, cur_d_qn, cur_d_kn, d_cs, d_kci, d_kcs, d_vci, d_vcs,
                                               tc.start_pos, C, max_seq, nH, nKV, eps, 0, tc.rotary_pairs, tc.ring_size));
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> g_kci(kv_slots * D), g_vci(kv_slots * D);
        std::vector<float> g_kcs(kv_slots), g_vcs(kv_slots);
        CK(cudaMemcpy(g_kci.data(), d_kci, g_kci.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_vci.data(), d_vci, g_vci.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_kcs.data(), d_kcs, g_kcs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_vcs.data(), d_vcs, g_vcs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double i8_deq_err = 0.0;
        for (int c = 0; c < C; ++c) {
            const int slot = (tc.ring_size > 0) ? ((tc.start_pos + c) % tc.ring_size) : (tc.start_pos + c);
            for (int h = 0; h < nKV; ++h) {
                const size_t sidx = (size_t)h * kv_stride + slot;
                const float ks = g_kcs[sidx], vs = g_vcs[sidx];
                const float bound_k = ks * 0.5f + 1e-5f;
                const float bound_v = vs * 0.5f + 1e-5f;
                for (int d = 0; d < D; ++d) {
                    const double dk = std::fabs((double)g_kci[sidx * D + d] * ks - (double)g_kc[sidx * D + d]);
                    const double dv = std::fabs((double)g_vci[sidx * D + d] * vs - (double)g_vc[sidx * D + d]);
                    if (dk > bound_k) i8_deq_err = std::max(i8_deq_err, dk);
                    if (dv > bound_v) i8_deq_err = std::max(i8_deq_err, dv);
                }
            }
        }
        const bool ok_pre = (pq_err < 1e-5) && (pk_err < 1e-5) && (pv_err < 1e-6) &&
                            (punrot_err < 1e-5) && (i8_deq_err == 0.0);
        printf("  %-26s PRE | q=%.2e k=%.2e v=%.2e tail=%.2e i8=%.1e | %s\n",
               tc.name, pq_err, pk_err, pv_err, punrot_err, i8_deq_err, ok_pre ? "OK" : "FAIL");
        if (!ok_pre) ++local_fails;
    }

    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_cs); cudaFree(d_inv_freq);
    cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kci); cudaFree(d_vci); cudaFree(d_kcs); cudaFree(d_vcs);
    return local_fails;
}

// 2b. Fused Sandwich-Norm + Residual + Next-RMSNorm vs sequential rmsnorm_add_residual + final_rms_norm
static int run_lfm3_sandwich_next_norm_tests() {
    printf("\n=== v2.3 Task 3B: sandwich_next_norm vs sequential rmsnorm_add_residual + final_rms_norm ===\n");
    const float eps = 1e-5f;
    const int Hs[] = {2048, 4096};
    int local_fails = 0;

    for (int H : Hs) {
        std::vector<float> h_x0(H), h_op(H), h_post(H), h_next(H);
        for (auto& v : h_x0)   v = rndf() * 2.0f;
        for (auto& v : h_op)   v = rndf() * 2.0f;
        for (auto& v : h_post) v = 0.5f + rndf() * 0.5f;
        for (auto& v : h_next) v = 0.5f + rndf() * 0.5f;

        float *d_x = nullptr, *d_xr = nullptr, *d_op = nullptr;
        float *d_post = nullptr, *d_next = nullptr, *d_xn = nullptr, *d_xnr = nullptr;
        CK(cudaMalloc(&d_x, H * sizeof(float)));
        CK(cudaMalloc(&d_xr, H * sizeof(float)));
        CK(cudaMalloc(&d_op, H * sizeof(float)));
        CK(cudaMalloc(&d_post, H * sizeof(float)));
        CK(cudaMalloc(&d_next, H * sizeof(float)));
        CK(cudaMalloc(&d_xn, H * sizeof(float)));
        CK(cudaMalloc(&d_xnr, H * sizeof(float)));

        CK(cudaMemcpy(d_x,    h_x0.data(),   H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xr,   h_x0.data(),   H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_op,   h_op.data(),   H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_post, h_post.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_next, h_next.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_xn,  0xFF, H * sizeof(float)));
        CK(cudaMemset(d_xnr, 0xFF, H * sizeof(float)));

        CK(mxw_cuda::rmsnorm_add_residual(d_xr, d_op, d_post, 1, H, eps, 0));
        CK(mxw_cuda::final_rms_norm(d_xr, d_next, d_xnr, H, eps, 0));
        CK(mxw_cuda::sandwich_next_norm(d_x, d_op, d_post, d_next, d_xn, H, eps, 0));
        CK(cudaDeviceSynchronize());

        std::vector<float> gx(H), gxr(H), gxn(H), gxnr(H);
        CK(cudaMemcpy(gx.data(),   d_x,   H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gxr.data(),  d_xr,  H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gxn.data(),  d_xn,  H * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gxnr.data(), d_xnr, H * sizeof(float), cudaMemcpyDeviceToHost));

        double err_x = 0.0, err_xn = 0.0;
        for (int i = 0; i < H; ++i) {
            err_x  = std::max(err_x,  std::fabs((double)gx[i]  - (double)gxr[i]));
            err_xn = std::max(err_xn, std::fabs((double)gxn[i] - (double)gxnr[i]));
        }
        const bool ok = (err_x < 1e-6) && (err_xn < 1e-6);
        printf("  H=%-4d eps=%.0e | x_abs=%.3e xn_abs=%.3e | %s\n", H, eps, err_x, err_xn, ok ? "OK" : "FAIL");
        if (!ok) ++local_fails;

        cudaFree(d_x); cudaFree(d_xr); cudaFree(d_op);
        cudaFree(d_post); cudaFree(d_next); cudaFree(d_xn); cudaFree(d_xnr);
    }
    return local_fails;
}

// 2c. Fused Q4 decode kernels (qkv_fused_q4, gemv_q4_resid, gateup_swiglu_q4) with FP16 scales
static int run_fused_q4_decode_tests() {
    printf("\n=== v2.3 Task 2: Fused Q4_S_F16 Decode Kernels (correctness + BW) ===\n");
    auto f16_to_f32_host = [](uint16_t h) -> float {
        const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
        const uint32_t exp  = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) bits = sign;
        else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
        else bits = sign | ((exp + 112u) << 23) | (mant << 13);
        float out = 0.f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };
    auto f32_to_f16_host = [](float f) -> uint16_t {
        uint32_t b = 0;
        std::memcpy(&b, &f, sizeof(b));
        const uint32_t sign = (b >> 16) & 0x8000u;
        const int32_t  exp  = (int32_t)((b >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = (b >> 13) & 0x03FFu;
        if (exp <= 0) return (uint16_t)sign;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
    };
    auto fill_q4 = [&](int M, int K, std::vector<uint32_t>& q, std::vector<uint16_t>& sc) {
        const size_t nb = (size_t)M * (K / 32);
        q.resize(nb * 4);
        sc.resize(nb);
        for (auto& v : q) v = rnd() ^ (rnd() << 16);
        for (auto& s : sc) s = f32_to_f16_host(0.002f + 0.01f * (float)(rnd() & 0xFFFFu) / 65536.0f);
    };
    auto cpu_dot_q4 = [&](const uint32_t* q, const uint16_t* sc, const std::vector<double>& x, int row, int K) -> double {
        const int nb = K / 32;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const size_t bi = (size_t)row * nb + b;
            const uint32_t* qb = q + bi * 4;
            double d = 0.0;
            for (int i = 0; i < 32; ++i)
                d += (double)((int)((qb[i >> 3] >> ((i & 7) << 2)) & 0xFu) - 8) * x[b * 32 + i];
            acc += d * (double)f16_to_f32_host(sc[bi]);
        }
        return acc;
    };
    auto make_normed_x = [&](const std::vector<float>& x, const std::vector<float>& nw, float eps) {
        double ss = 0.0;
        for (float v : x) ss += (double)v * (double)v;
        const double inv = 1.0 / std::sqrt(ss / (double)x.size() + (double)eps);
        std::vector<double> xn(x.size());
        for (size_t i = 0; i < x.size(); ++i) xn[i] = (double)x[i] * inv * (double)nw[i];
        return xn;
    };

    int local_fails = 0;
    const float eps = 1e-5f;

    // 1) qkv_fused_q4 (DO_NORM=true & DO_NORM=false) on Mq=2048, Mk=512, K=2048
    {
        const int Mq = 2048, Mk = 512, K = 2048, tot = Mq + 2 * Mk;
        std::vector<uint32_t> qq, kq, vq;
        std::vector<uint16_t> qs, ks, vs;
        fill_q4(Mq, K, qq, qs); fill_q4(Mk, K, kq, ks); fill_q4(Mk, K, vq, vs);
        std::vector<float> hx(K), hnw(K), hy(tot);
        for (auto& v : hx) v = rndf();
        for (auto& v : hnw) v = 0.7f + 0.3f * rndf();
        std::vector<double> x_raw(hx.begin(), hx.end()), x_nrm = make_normed_x(hx, hnw, eps);

        uint32_t *dqq, *dkq, *dvq; uint16_t *dqs, *dks, *dvs; float *dx, *dnw, *dy;
        CK(cudaMalloc(&dqq, qq.size() * 4)); CK(cudaMalloc(&dqs, qs.size() * 2));
        CK(cudaMalloc(&dkq, kq.size() * 4)); CK(cudaMalloc(&dks, ks.size() * 2));
        CK(cudaMalloc(&dvq, vq.size() * 4)); CK(cudaMalloc(&dvs, vs.size() * 2));
        CK(cudaMalloc(&dx, K * 4)); CK(cudaMalloc(&dnw, K * 4)); CK(cudaMalloc(&dy, tot * 4));
        CK(cudaMemcpy(dqq, qq.data(), qq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqs, qs.data(), qs.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkq, kq.data(), kq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvq, vq.data(), vq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dnw, hnw.data(), K * 4, cudaMemcpyHostToDevice));

        const uint32_t* q3[3] = {dqq, dkq, dvq};
        const uint16_t* s3[3] = {dqs, dks, dvs};
        for (bool do_norm : {true, false}) {
            CK(cudaMemset(dy, 0xFF, tot * 4));
            CK(mxw_cuda::qkv_fused_q4(q3, s3, dx, do_norm ? dnw : nullptr, dy, Mq, Mk, K, eps, 0));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hy.data(), dy, tot * 4, cudaMemcpyDeviceToHost));
            const auto& xref = do_norm ? x_nrm : x_raw;
            double maxabs = 0.0, maxref = 1.0;
            for (int r = 0; r < tot; ++r) {
                double ref = (r < Mq) ? cpu_dot_q4(qq.data(), qs.data(), xref, r, K)
                           : (r < Mq + Mk) ? cpu_dot_q4(kq.data(), ks.data(), xref, r - Mq, K)
                                           : cpu_dot_q4(vq.data(), vs.data(), xref, r - Mq - Mk, K);
                maxabs = std::max(maxabs, std::fabs((double)hy[r] - ref));
                maxref = std::max(maxref, std::fabs(ref));
            }
            const bool ok = (maxabs / maxref < 1e-4);
            printf("  qkv_fused_q4  norm=%d %dx%d | rel=%.3e | %s\n", do_norm ? 1 : 0, tot, K, maxabs / maxref, ok ? "OK" : "FAIL");
            if (!ok) ++local_fails;
        }
        cudaFree(dqq); cudaFree(dqs); cudaFree(dkq); cudaFree(dks); cudaFree(dvq); cudaFree(dvs);
        cudaFree(dx); cudaFree(dnw); cudaFree(dy);
    }

    // 2) gemv_q4_resid (K<=4096, K>4096, odd M=777 K=128)
    {
        struct RCase { const char* name; int M, K; };
        const RCase rcases[] = {
            {"gemv_resid 2048x2048", 2048, 2048},
            {"gemv_resid 2048x6144", 2048, 6144},
            {"gemv_resid odd 777x128", 777, 128},
        };
        for (const RCase& rc : rcases) {
            std::vector<uint32_t> q; std::vector<uint16_t> sc;
            fill_q4(rc.M, rc.K, q, sc);
            std::vector<float> hx(rc.K), hr(rc.M), hy(rc.M);
            for (auto& v : hx) v = rndf();
            for (auto& v : hr) v = rndf();
            std::vector<double> x_d(hx.begin(), hx.end());
            uint32_t* dq; uint16_t* ds; float *dx, *dy;
            CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&ds, sc.size() * 2));
            CK(cudaMalloc(&dx, rc.K * 4)); CK(cudaMalloc(&dy, rc.M * 4));
            CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), rc.K * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dy, hr.data(), rc.M * 4, cudaMemcpyHostToDevice));
            CK(mxw_cuda::gemv_q4_resid(dq, ds, dx, dy, dy, rc.M, rc.K, 0));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hy.data(), dy, rc.M * 4, cudaMemcpyDeviceToHost));
            double maxabs = 0.0, maxref = 1.0;
            for (int r = 0; r < rc.M; ++r) {
                double ref = (double)hr[r] + cpu_dot_q4(q.data(), sc.data(), x_d, r, rc.K);
                maxabs = std::max(maxabs, std::fabs((double)hy[r] - ref));
                maxref = std::max(maxref, std::fabs(ref));
            }
            const bool ok = (maxabs / maxref < 1e-4);
            printf("  %-24s | rel=%.3e | %s\n", rc.name, maxabs / maxref, ok ? "OK" : "FAIL");
            if (!ok) ++local_fails;
            cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(dy);
        }
    }

    // 3) gateup_swiglu_q4 (DO_NORM=true/false, M=6144 K=2048 + odd M=777 K=128 + DRAM BW)
    {
        struct GCase { int M, K; bool bench; };
        const GCase gcases[] = {{777, 128, false}, {6144, 2048, true}};
        for (const GCase& gc : gcases) {
            std::vector<uint32_t> gq, uq; std::vector<uint16_t> gs, us;
            fill_q4(gc.M, gc.K, gq, gs); fill_q4(gc.M, gc.K, uq, us);
            std::vector<float> hx(gc.K), hnw(gc.K), hy(gc.M);
            for (auto& v : hx) v = rndf();
            for (auto& v : hnw) v = 0.7f + 0.3f * rndf();
            std::vector<double> x_raw(hx.begin(), hx.end()), x_nrm = make_normed_x(hx, hnw, eps);

            const size_t qbytes = gq.size() * 4, sbytes = gs.size() * 2;
            const size_t wbytes = 2 * (qbytes + sbytes);
            const int copies = gc.bench ? (int)std::min<size_t>(8, std::max<size_t>(1, (size_t)(96u << 20) / wbytes + 1)) : 1;
            std::vector<uint32_t*> dgq(copies), duq(copies);
            std::vector<uint16_t*> dgs(copies), dus(copies);
            for (int c = 0; c < copies; ++c) {
                CK(cudaMalloc(&dgq[c], qbytes)); CK(cudaMalloc(&dgs[c], sbytes));
                CK(cudaMalloc(&duq[c], qbytes)); CK(cudaMalloc(&dus[c], sbytes));
                CK(cudaMemcpy(dgq[c], gq.data(), qbytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dgs[c], gs.data(), sbytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(duq[c], uq.data(), qbytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dus[c], us.data(), sbytes, cudaMemcpyHostToDevice));
            }
            float *dx, *dnw, *dy;
            CK(cudaMalloc(&dx, gc.K * 4)); CK(cudaMalloc(&dnw, gc.K * 4)); CK(cudaMalloc(&dy, gc.M * 4));
            CK(cudaMemcpy(dx, hx.data(), gc.K * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dnw, hnw.data(), gc.K * 4, cudaMemcpyHostToDevice));

            for (bool do_norm : {true, false}) {
                CK(cudaMemset(dy, 0xFF, gc.M * 4));
                CK(mxw_cuda::gateup_swiglu_q4(dgq[0], dgs[0], duq[0], dus[0], dx, do_norm ? dnw : nullptr, dy, gc.M, gc.K, eps, 0));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(hy.data(), dy, gc.M * 4, cudaMemcpyDeviceToHost));
                const auto& xref = do_norm ? x_nrm : x_raw;
                const int step = gc.M > 1024 ? 17 : 1;
                double maxabs = 0.0, maxref = 1.0;
                for (int r = 0; r < gc.M; r += step) {
                    const double gv = cpu_dot_q4(gq.data(), gs.data(), xref, r, gc.K);
                    const double uv = cpu_dot_q4(uq.data(), us.data(), xref, r, gc.K);
                    const double ref = (gv / (1.0 + std::exp(-gv))) * uv;
                    maxabs = std::max(maxabs, std::fabs((double)hy[r] - ref));
                    maxref = std::max(maxref, std::fabs(ref));
                }
                double gbs = 0.0;
                if (gc.bench) {
                    const int WARM = std::max(8, copies), ITERS = std::max(24, copies * 3);
                    for (int i = 0; i < WARM; ++i) {
                        const int c = i % copies;
                        CK(mxw_cuda::gateup_swiglu_q4(dgq[c], dgs[c], duq[c], dus[c], dx, do_norm ? dnw : nullptr, dy, gc.M, gc.K, eps, 0));
                    }
                    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                    CK(cudaEventRecord(e0));
                    for (int i = 0; i < ITERS; ++i) {
                        const int c = i % copies;
                        CK(mxw_cuda::gateup_swiglu_q4(dgq[c], dgs[c], duq[c], dus[c], dx, do_norm ? dnw : nullptr, dy, gc.M, gc.K, eps, 0));
                    }
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
                    const double bytes = (double)wbytes + gc.K * (do_norm ? 8.0 : 4.0) + gc.M * 4.0;
                    gbs = bytes / ((ms / ITERS) * 1e-3) / 1e9;
                    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
                }
                const bool ok = (maxabs / maxref < 1e-4);
                if (gc.bench)
                    printf("  gateup_swiglu norm=%d %dx%d | rel=%.3e | %6.2f GB/s | %s\n",
                           do_norm ? 1 : 0, gc.M, gc.K, maxabs / maxref, gbs, ok ? "OK" : "FAIL");
                else
                    printf("  gateup_swiglu norm=%d %dx%d | rel=%.3e | %s\n",
                           do_norm ? 1 : 0, gc.M, gc.K, maxabs / maxref, ok ? "OK" : "FAIL");
                if (!ok) ++local_fails;
            }
            for (int c = 0; c < copies; ++c) { cudaFree(dgq[c]); cudaFree(dgs[c]); cudaFree(duq[c]); cudaFree(dus[c]); }
            cudaFree(dx); cudaFree(dnw); cudaFree(dy);
        }
    }
    return local_fails;
}

// 4. GQA 16:4 + Sliding-Window-Attention (W=256, R=512) Decode & Prefill (FP32 & INT8 KV),
//    including wraparound pos=0..620 and Chunked Prefill C=128 at start_pos=250 & start_pos=450.
static int run_lfm3_gqa4_swa_attention_tests() {
    printf("\n=== Phase 2A.4: GQA 16:4 + SWA (W=256, R=512) Attention (FP32 & INT8 KV) ===\n");
    const int nH = 16, nKV = 4, D = 128, G = nH / nKV;
    const int W = 256, R = 512;
    const int total_pos = 620;  // covers pos=0..400 AND wraparound past R=512!

    // Ground-truth logical KV history [nKV][total_pos][D] (both FP32 and INT8 quantized)
    const size_t hist_slots = (size_t)nKV * total_pos;
    std::vector<float> hk_hist(hist_slots * D), hv_hist(hist_slots * D);
    std::vector<int8_t> hki_hist(hist_slots * D), hvi_hist(hist_slots * D);
    std::vector<float> hks_hist(hist_slots), hvs_hist(hist_slots);
    for (size_t s = 0; s < hist_slots; ++s) {
        float kmax = 0.f, vmax = 0.f;
        for (int d = 0; d < D; ++d) {
            const float kv = rndf() * 1.5f;
            const float vv = rndf() * 1.5f;
            hk_hist[s * D + d] = kv;
            hv_hist[s * D + d] = vv;
            kmax = std::max(kmax, std::fabs(kv));
            vmax = std::max(vmax, std::fabs(vv));
        }
        const float ks = kmax / 127.0f, vs = vmax / 127.0f;
        hks_hist[s] = ks; hvs_hist[s] = vs;
        const float iks = (ks > 1e-30f) ? (1.0f / ks) : 0.f;
        const float ivs = (vs > 1e-30f) ? (1.0f / vs) : 0.f;
        for (int d = 0; d < D; ++d) {
            hki_hist[s * D + d] = (int8_t)std::max(-127, std::min(127, (int)std::lrint(hk_hist[s * D + d] * iks)));
            hvi_hist[s * D + d] = (int8_t)std::max(-127, std::min(127, (int)std::lrint(hv_hist[s * D + d] * ivs)));
        }
    }

    // Exact CPU SWA reference reading from logical ground-truth history [max(0, q_pos-W+1) .. q_pos]
    auto cpu_swa_attn = [&](const float* q_row, int q_pos, int win, bool use_i8, std::vector<double>& out) {
        out.assign((size_t)nH * D, 0.0);
        const int k_start = (win > 0 && q_pos >= win) ? (q_pos - win + 1) : 0;
        const double inv_sqrt_d = 1.0 / std::sqrt((double)D);
        std::vector<double> scores((size_t)(q_pos - k_start + 1));
        for (int h = 0; h < nH; ++h) {
            const int kvh = h / G;
            const float* qh = q_row + (size_t)h * D;
            double m = -1e300;
            for (int t = k_start; t <= q_pos; ++t) {
                const size_t sidx = (size_t)kvh * total_pos + t;
                double dot = 0.0;
                if (use_i8) {
                    const double ks = (double)hks_hist[sidx];
                    const int8_t* kh = &hki_hist[sidx * D];
                    for (int d = 0; d < D; ++d) dot += (double)qh[d] * (double)kh[d];
                    dot *= ks * inv_sqrt_d;
                } else {
                    const float* kh = &hk_hist[sidx * D];
                    for (int d = 0; d < D; ++d) dot += (double)qh[d] * (double)kh[d];
                    dot *= inv_sqrt_d;
                }
                scores[(size_t)(t - k_start)] = dot;
                if (dot > m) m = dot;
            }
            double l = 0.0;
            for (double& s : scores) { s = std::exp(s - m); l += s; }
            for (int t = k_start; t <= q_pos; ++t) {
                const double p = scores[(size_t)(t - k_start)] / l;
                const size_t sidx = (size_t)kvh * total_pos + t;
                if (use_i8) {
                    const double ps = p * (double)hvs_hist[sidx];
                    const int8_t* vh = &hvi_hist[sidx * D];
                    for (int d = 0; d < D; ++d) out[(size_t)h * D + d] += ps * (double)vh[d];
                } else {
                    const float* vh = &hv_hist[sidx * D];
                    for (int d = 0; d < D; ++d) out[(size_t)h * D + d] += p * (double)vh[d];
                }
            }
        }
    };

    const size_t ring_slots = (size_t)nKV * R;
    const size_t part_n = (size_t)nH * mxw_cuda::kAttnMaxSplits;
    float *d_kc = nullptr, *d_vc = nullptr, *d_kcs = nullptr, *d_vcs = nullptr;
    int8_t *d_kci = nullptr, *d_vci = nullptr;
    float *d_q = nullptr, *d_out_dec = nullptr, *d_out_pre = nullptr;
    float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    CK(cudaMalloc(&d_kc, ring_slots * D * sizeof(float)));
    CK(cudaMalloc(&d_vc, ring_slots * D * sizeof(float)));
    CK(cudaMalloc(&d_kci, ring_slots * D));
    CK(cudaMalloc(&d_vci, ring_slots * D));
    CK(cudaMalloc(&d_kcs, ring_slots * sizeof(float)));
    CK(cudaMalloc(&d_vcs, ring_slots * sizeof(float)));
    CK(cudaMalloc(&d_q, (size_t)128 * nH * D * sizeof(float)));
    CK(cudaMalloc(&d_out_dec, (size_t)nH * D * sizeof(float)));
    CK(cudaMalloc(&d_out_pre, (size_t)128 * nH * D * sizeof(float)));
    CK(cudaMalloc(&d_po, part_n * D * sizeof(float)));
    CK(cudaMalloc(&d_pm, part_n * sizeof(float)));
    CK(cudaMalloc(&d_pl, part_n * sizeof(float)));

    std::vector<float> ring_k(ring_slots * D, 0.f), ring_v(ring_slots * D, 0.f);
    std::vector<int8_t> ring_ki(ring_slots * D, 0), ring_vi(ring_slots * D, 0);
    std::vector<float> ring_ks(ring_slots, 0.f), ring_vs(ring_slots, 0.f);

    auto write_pos_to_ring = [&](int pos) {
        const int slot = pos & (R - 1);
        for (int h = 0; h < nKV; ++h) {
            const size_t src = (size_t)h * total_pos + pos;
            const size_t dst = (size_t)h * R + slot;
            std::memcpy(&ring_k[dst * D], &hk_hist[src * D], D * sizeof(float));
            std::memcpy(&ring_v[dst * D], &hv_hist[src * D], D * sizeof(float));
            std::memcpy(&ring_ki[dst * D], &hki_hist[src * D], D);
            std::memcpy(&ring_vi[dst * D], &hvi_hist[src * D], D);
            ring_ks[dst] = hks_hist[src];
            ring_vs[dst] = hvs_hist[src];
        }
    };
    auto upload_ring = [&]() {
        CK(cudaMemcpy(d_kc, ring_k.data(), ring_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc, ring_v.data(), ring_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kci, ring_ki.data(), ring_ki.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vci, ring_vi.data(), ring_vi.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kcs, ring_ks.data(), ring_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vcs, ring_vs.data(), ring_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
    };

    int local_fails = 0;

    // 4a. Sequential Decode walk across pos = 0..619 (checks pos=0..400 + wraparound > 512)
    const int dec_checks[] = {0, 127, 255, 256, 300, 400, 511, 512, 600, 619};
    int next_chk = 0;
    std::vector<float> h_q1((size_t)nH * D), g_dec((size_t)nH * D);
    double dec_f32_max = 0.0, dec_i8_max = 0.0;
    for (int pos = 0; pos < total_pos; ++pos) {
        write_pos_to_ring(pos);
        if (next_chk < (int)(sizeof(dec_checks) / sizeof(dec_checks[0])) && pos == dec_checks[next_chk]) {
            ++next_chk;
            upload_ring();
            for (auto& v : h_q1) v = rndf();
            CK(cudaMemcpy(d_q, h_q1.data(), h_q1.size() * sizeof(float), cudaMemcpyHostToDevice));

            // FP32 decode
            std::vector<double> ref_f32, ref_i8;
            cpu_swa_attn(h_q1.data(), pos, W, false, ref_f32);
            CK(mxw_cuda::attention_decode(d_q, d_kc, d_vc, d_out_dec, d_po, d_pm, d_pl,
                                          pos + 1, total_pos, nH, nKV, 0, W, R));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(g_dec.data(), d_out_dec, g_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < g_dec.size(); ++i)
                dec_f32_max = std::max(dec_f32_max, std::fabs((double)g_dec[i] - ref_f32[i]));

            // INT8 decode
            cpu_swa_attn(h_q1.data(), pos, W, true, ref_i8);
            CK(mxw_cuda::attention_decode_i8(d_q, d_kci, d_kcs, d_vci, d_vcs, d_out_dec, d_po, d_pm, d_pl,
                                             pos + 1, total_pos, nH, nKV, 0, W, R));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(g_dec.data(), d_out_dec, g_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < g_dec.size(); ++i)
                dec_i8_max = std::max(dec_i8_max, std::fabs((double)g_dec[i] - ref_i8[i]));
        }
    }
    const bool ok_dec_walk = (dec_f32_max < 1e-5) && (dec_i8_max < 1e-5);
    printf("  SWA decode pos=0..619 (wrap>512) | f32_vs_cpu=%.3e i8_vs_cpu=%.3e | %s\n",
           dec_f32_max, dec_i8_max, ok_dec_walk ? "OK" : "FAIL");
    if (!ok_dec_walk) ++local_fails;

    // 4b. Chunked Prefill C=128 at start_pos=250 (no overwrite!) AND start_pos=450 (wraps 511->0..65!)
    struct ChunkCase { const char* name; int start_pos; int C; };
    const ChunkCase ccases[] = {
        {"Chunked C=128 @ pos=250", 250, 128},
        {"Chunked C=128 @ pos=450", 450, 128},
    };
    for (const ChunkCase& cc : ccases) {
        std::fill(ring_k.begin(), ring_k.end(), 0.f);
        std::fill(ring_v.begin(), ring_v.end(), 0.f);
        std::fill(ring_ki.begin(), ring_ki.end(), (int8_t)0);
        std::fill(ring_vi.begin(), ring_vi.end(), (int8_t)0);
        std::fill(ring_ks.begin(), ring_ks.end(), 0.f);
        std::fill(ring_vs.begin(), ring_vs.end(), 0.f);

        // Populate prefix [0 .. start_pos-1] AND THEN write entire chunk [start_pos .. start_pos+C-1]
        // BEFORE running attention_prefill -> proves R=512 never overwrites needed keys in [start_pos-255..start_pos]!
        for (int pos = 0; pos < cc.start_pos + cc.C; ++pos) write_pos_to_ring(pos);
        upload_ring();

        std::vector<float> h_qc((size_t)cc.C * nH * D);
        for (auto& v : h_qc) v = rndf();
        CK(cudaMemcpy(d_q, h_qc.data(), h_qc.size() * sizeof(float), cudaMemcpyHostToDevice));

        CK(cudaMemset(d_out_pre, 0xFF, h_qc.size() * sizeof(float)));
        CK(mxw_cuda::attention_prefill(d_q, d_kc, d_vc, d_out_pre,
                                       cc.start_pos, cc.C, total_pos, nH, nKV, 0, W, R));
        CK(cudaDeviceSynchronize());
        std::vector<float> g_pre_f32(h_qc.size());
        CK(cudaMemcpy(g_pre_f32.data(), d_out_pre, g_pre_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CK(cudaMemset(d_out_pre, 0xFF, h_qc.size() * sizeof(float)));
        CK(mxw_cuda::attention_prefill_i8(d_q, d_kci, d_kcs, d_vci, d_vcs, d_out_pre,
                                          cc.start_pos, cc.C, total_pos, nH, nKV, 0, W, R));
        CK(cudaDeviceSynchronize());
        std::vector<float> g_pre_i8(h_qc.size());
        CK(cudaMemcpy(g_pre_i8.data(), d_out_pre, g_pre_i8.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const int check_cs[] = {0, 1, 5, 6, 63, 64, 126, 127};
        double f32_cpu = 0.0, i8_cpu = 0.0, f32_eq = 0.0, i8_eq = 0.0;
        for (int c : check_cs) {
            const int q_pos = cc.start_pos + c;
            const float* qc = h_qc.data() + (size_t)c * nH * D;
            const float* pf32 = g_pre_f32.data() + (size_t)c * nH * D;
            const float* pi8  = g_pre_i8.data()  + (size_t)c * nH * D;

            std::vector<double> ref_f32, ref_i8;
            cpu_swa_attn(qc, q_pos, W, false, ref_f32);
            cpu_swa_attn(qc, q_pos, W, true,  ref_i8);

            // Decode on the exact same ring buffer at len = q_pos + 1
            CK(mxw_cuda::attention_decode(d_q + (size_t)c * nH * D, d_kc, d_vc, d_out_dec, d_po, d_pm, d_pl,
                                          q_pos + 1, total_pos, nH, nKV, 0, W, R));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(g_dec.data(), d_out_dec, g_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < g_dec.size(); ++i) {
                f32_cpu = std::max(f32_cpu, std::fabs((double)pf32[i] - ref_f32[i]));
                f32_eq  = std::max(f32_eq,  std::fabs((double)pf32[i] - (double)g_dec[i]));
            }

            CK(mxw_cuda::attention_decode_i8(d_q + (size_t)c * nH * D, d_kci, d_kcs, d_vci, d_vcs, d_out_dec,
                                             d_po, d_pm, d_pl, q_pos + 1, total_pos, nH, nKV, 0, W, R));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(g_dec.data(), d_out_dec, g_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < g_dec.size(); ++i) {
                i8_cpu = std::max(i8_cpu, std::fabs((double)pi8[i] - ref_i8[i]));
                i8_eq  = std::max(i8_eq,  std::fabs((double)pi8[i] - (double)g_dec[i]));
            }
        }
        const bool ok_cc = (f32_cpu < 1e-4) && (i8_cpu < 1e-4) && (f32_eq < 1e-4) && (i8_eq < 1e-4);
        printf("  %-26s     | f32(cpu=%.2e eq=%.2e) i8(cpu=%.2e eq=%.2e) | %s\n",
               cc.name, f32_cpu, f32_eq, i8_cpu, i8_eq, ok_cc ? "OK" : "FAIL");
        if (!ok_cc) ++local_fails;
    }

    // 4c. Guard check: sliding_window + C - 1 > kv_ring_size must return cudaErrorInvalidValue
    const cudaError_t guard_e = mxw_cuda::attention_prefill(d_q, d_kc, d_vc, d_out_pre,
                                                            250, 128, total_pos, nH, nKV, 0, 256, 256);
    const bool ok_guard = (guard_e == cudaErrorInvalidValue);
    printf("  %-26s     | err=%d (exp %d) | %s\n", "SWA overwrite guard R=256",
           (int)guard_e, (int)cudaErrorInvalidValue, ok_guard ? "OK" : "FAIL");
    if (!ok_guard) ++local_fails;

    // 4d. Full Attention GQA 16:4 Split-K (len=500, sliding_window=0, kv_ring_size=0)
    {
        const int full_len = 500;
        const size_t full_slots = (size_t)nKV * full_len;
        float *dkf = nullptr, *dvf = nullptr;
        CK(cudaMalloc(&dkf, full_slots * D * sizeof(float)));
        CK(cudaMalloc(&dvf, full_slots * D * sizeof(float)));
        std::vector<float> fk(full_slots * D), fv(full_slots * D);
        for (int h = 0; h < nKV; ++h) {
            std::memcpy(&fk[(size_t)h * full_len * D], &hk_hist[(size_t)h * total_pos * D], (size_t)full_len * D * sizeof(float));
            std::memcpy(&fv[(size_t)h * full_len * D], &hv_hist[(size_t)h * total_pos * D], (size_t)full_len * D * sizeof(float));
        }
        CK(cudaMemcpy(dkf, fk.data(), fk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvf, fv.data(), fv.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (auto& v : h_q1) v = rndf();
        CK(cudaMemcpy(d_q, h_q1.data(), h_q1.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<double> ref_full;
        cpu_swa_attn(h_q1.data(), full_len - 1, 0, false, ref_full);
        CK(mxw_cuda::attention_decode(d_q, dkf, dvf, d_out_dec, d_po, d_pm, d_pl,
                                      full_len, full_len, nH, nKV, 0, 0, 0));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(g_dec.data(), d_out_dec, g_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double full_err = 0.0;
        for (size_t i = 0; i < g_dec.size(); ++i)
            full_err = std::max(full_err, std::fabs((double)g_dec[i] - ref_full[i]));
        const bool ok_full = (full_err < 1e-5);
        printf("  %-26s     | full_splitk_err=%.3e | %s\n", "Full GQA 16:4 len=500",
               full_err, ok_full ? "OK" : "FAIL");
        if (!ok_full) ++local_fails;
        cudaFree(dkf); cudaFree(dvf);
    }

    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kci); cudaFree(d_vci); cudaFree(d_kcs); cudaFree(d_vcs);
    cudaFree(d_q); cudaFree(d_out_dec); cudaFree(d_out_pre);
    cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
    return local_fails;
}

// 5. Per-Head Sigmoid Attention Output Gate: attn_gate_mul_decode & attn_gate_mul_prefill
static int run_lfm3_attn_gate_mul_tests() {
    printf("\n=== Phase 2A.5: attn_gate_mul (T=1, T=37, T=128; nH=16, head_dim=128, H=2048) ===\n");
    const int nH = 16, head_dim = 128, H = 2048;
    const int maxT = 128;
    std::vector<float> h_gp((size_t)nH * H), h_xn((size_t)maxT * H), h_ao0((size_t)maxT * nH * head_dim);
    for (auto& v : h_gp)  v = rndf() * 0.1f;
    for (auto& v : h_xn)  v = rndf();
    for (auto& v : h_ao0) v = rndf() * 2.0f;

    float *d_gp = nullptr, *d_xn = nullptr, *d_ao = nullptr;
    CK(cudaMalloc(&d_gp, h_gp.size() * sizeof(float)));
    CK(cudaMalloc(&d_xn, h_xn.size() * sizeof(float)));
    CK(cudaMalloc(&d_ao, h_ao0.size() * sizeof(float)));
    CK(cudaMemcpy(d_gp, h_gp.data(), h_gp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice));

    int local_fails = 0;
    struct GateCase { const char* name; int T; bool use_decode; };
    const GateCase cases[] = {
        {"decode  T=1",   1, true},
        {"prefill T=37", 37, false},
        {"prefill T=128", 128, false},
    };
    for (const GateCase& tc : cases) {
        const size_t n_ao = (size_t)tc.T * nH * head_dim;
        std::vector<double> ref(n_ao);
        for (int t = 0; t < tc.T; ++t) {
            const float* xt = h_xn.data() + (size_t)t * H;
            for (int h = 0; h < nH; ++h) {
                const float* wh = h_gp.data() + (size_t)h * H;
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += (double)wh[i] * (double)xt[i];
                const double g = 1.0 / (1.0 + std::exp(-dot));
                const size_t base = ((size_t)t * nH + h) * head_dim;
                for (int d = 0; d < head_dim; ++d) ref[base + d] = (double)h_ao0[base + d] * g;
            }
        }
        CK(cudaMemcpy(d_ao, h_ao0.data(), n_ao * sizeof(float), cudaMemcpyHostToDevice));
        if (tc.use_decode) {
            CK(mxw_cuda::attn_gate_mul_decode(d_gp, d_xn, d_ao, nH, head_dim, H, 0));
        } else {
            CK(mxw_cuda::attn_gate_mul_prefill(d_gp, d_xn, d_ao, tc.T, nH, head_dim, H, 0));
        }
        CK(cudaDeviceSynchronize());
        std::vector<float> got(n_ao);
        CK(cudaMemcpy(got.data(), d_ao, n_ao * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0.0;
        for (size_t i = 0; i < n_ao; ++i) max_abs = std::max(max_abs, std::fabs((double)got[i] - ref[i]));
        const bool ok = (max_abs < 1e-5);
        printf("  %-16s | max_abs=%.3e | %s\n", tc.name, max_abs, ok ? "OK" : "FAIL");
        if (!ok) ++local_fails;
    }

    cudaFree(d_gp); cudaFree(d_xn); cudaFree(d_ao);
    return local_fails;
}

// ===========================================================================================
// v2.2 Part 2: Planar Q8_SP_F16 Embedding + 2-Stage lm_head Unit Tests (0-spill + exact Top-K)
// ===========================================================================================
static uint16_t f32_to_f16_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    const uint32_t sign = (b >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void pack_q8_planar_host(const std::vector<int8_t>& q_i8, size_t num_blocks,
                                std::vector<uint8_t>& out_planar) {
    const size_t plane_bytes = num_blocks * 16;
    out_planar.assign(plane_bytes * 2, 0u);
    uint32_t* hi_w = reinterpret_cast<uint32_t*>(out_planar.data());
    uint32_t* lo_w = reinterpret_cast<uint32_t*>(out_planar.data() + plane_bytes);
    const size_t n_words = num_blocks * 4;
    for (size_t w = 0; w < n_words; ++w) {
        uint32_t hw = 0u, lw = 0u;
        for (int k = 0; k < 8; ++k) {
            const uint8_t u = (uint8_t)((int)q_i8[w * 8 + k] + 128);
            hw |= ((uint32_t)(u >> 4) & 0xFu) << (k * 4);
            lw |= ((uint32_t)(u & 0xFu)) << (k * 4);
        }
        hi_w[w] = hw;
        lo_w[w] = lw;
    }
}

static int run_q8_planar_lmhead_tests() {
    printf("\n=== v2.2 Part 2: Q8_SP_F16 Planar Embedding + 2-Stage lm_head ===\n");
    mxw_cuda::fused_print_attrs();
    int local_fails = 0;

    const int max_spill = mxw_cuda::planar_lmhead_max_spill_bytes();
    const bool spill_ok = (max_spill == 0);
    printf("  %-30s | max_spill=%d B | %s\n", "Q8_SP_F16 0-spill check", max_spill, spill_ok ? "OK" : "FAIL");
    if (!spill_ok) ++local_fails;

    // 1) Small odd-row shape (M=777 < K_CAND=2048 -> 100% of rows refined to exact Q8!) + Embedding lookup
    {
        const int M = 777, K = 128, nb_row = K / 32;
        const size_t nb = (size_t)M * nb_row;
        std::vector<int8_t> hq((size_t)M * K);
        std::vector<uint16_t> hs(nb);
        std::vector<float> hx(K);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = (int8_t)((int)(rnd() & 0xFFu) - 128); // full [-128, 127] incl. -128!
        hq[0] = -128; hq[1] = 127; hq[31] = -128;
        for (size_t i = 0; i < nb; ++i) hs[i] = f32_to_f16_bits(0.002f + 0.01f * (float)(rnd() & 0xFFFFu) / 65536.0f);
        for (int i = 0; i < K; ++i) hx[i] = rndf();

        std::vector<uint8_t> h_planar;
        pack_q8_planar_host(hq, nb, h_planar);

        int8_t* dq8 = nullptr;
        uint8_t* dqp = nullptr;
        uint16_t* dsc = nullptr;
        float *dx = nullptr, *dlog_ref = nullptr, *dlog_p2 = nullptr, *dbval = nullptr;
        float *demb_ref = nullptr, *demb_p2 = nullptr;
        int *dbidx = nullptr, *darg_ref = nullptr, *darg_p2 = nullptr;
        uint32_t* dtoks = nullptr;
        const int C = 13;
        const int scratch_n = mxw_cuda::lmhead_scratch_elems(M);

        CK(cudaMalloc(&dq8, hq.size()));
        CK(cudaMalloc(&dqp, h_planar.size()));
        CK(cudaMalloc(&dsc, nb * sizeof(uint16_t)));
        CK(cudaMalloc(&dx, K * sizeof(float)));
        CK(cudaMalloc(&dlog_ref, M * sizeof(float)));
        CK(cudaMalloc(&dlog_p2,  M * sizeof(float)));
        CK(cudaMalloc(&dbval, scratch_n * sizeof(float)));
        CK(cudaMalloc(&dbidx, scratch_n * sizeof(int)));
        CK(cudaMalloc(&darg_ref, sizeof(int)));
        CK(cudaMalloc(&darg_p2,  sizeof(int)));
        CK(cudaMalloc(&demb_ref, (size_t)C * K * sizeof(float)));
        CK(cudaMalloc(&demb_p2,  (size_t)C * K * sizeof(float)));
        CK(cudaMalloc(&dtoks, C * sizeof(uint32_t)));

        CK(cudaMemcpy(dq8, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqp, h_planar.data(), h_planar.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, hs.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx,  hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        // Single-token & batched embed_lookup exactness
        std::vector<uint32_t> htoks(C);
        for (int c = 0; c < C; ++c) htoks[c] = (uint32_t)((c * 59) % M);
        CK(cudaMemcpy(dtoks, htoks.data(), C * sizeof(uint32_t), cudaMemcpyHostToDevice));

        CK(mxw_cuda::embed_lookup(MXW_DTYPE_Q8_S_F16,  dq8, dsc, 0, demb_ref, K, 0));
        CK(mxw_cuda::embed_lookup(MXW_DTYPE_Q8_SP_F16, dqp, dsc, 0, demb_p2,  K, 0, M));
        CK(cudaDeviceSynchronize());
        std::vector<float> er(K), ep(K);
        CK(cudaMemcpy(er.data(), demb_ref, K * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ep.data(), demb_p2,  K * sizeof(float), cudaMemcpyDeviceToHost));
        double emb1_err = 0.0;
        for (int i = 0; i < K; ++i) emb1_err = std::max(emb1_err, std::fabs((double)er[i] - (double)ep[i]));

        CK(mxw_cuda::embed_lookup_batched(MXW_DTYPE_Q8_S_F16,  dq8, dsc, dtoks, demb_ref, C, K, 0));
        CK(mxw_cuda::embed_lookup_batched(MXW_DTYPE_Q8_SP_F16, dqp, dsc, dtoks, demb_p2,  C, K, 0, M));
        CK(cudaDeviceSynchronize());
        er.resize((size_t)C * K); ep.resize((size_t)C * K);
        CK(cudaMemcpy(er.data(), demb_ref, er.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ep.data(), demb_p2,  ep.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double embb_err = 0.0;
        for (size_t i = 0; i < er.size(); ++i) embb_err = std::max(embb_err, std::fabs((double)er[i] - (double)ep[i]));

        const bool emb_ok = (emb1_err == 0.0) && (embb_err == 0.0);
        printf("  %-30s | single_err=%.1e batched_err=%.1e | %s\n",
               "embed_lookup Q8_SP_F16", emb1_err, embb_err, emb_ok ? "OK" : "FAIL");
        if (!emb_ok) ++local_fails;

        // Small-M lmhead_fused (all 777 rows refined)
        CK(cudaMemset(dbidx, 0xFF, scratch_n * sizeof(int))); // poison done_cnt to verify Stage-1 reset!
        CK(mxw_cuda::lmhead_fused(MXW_DTYPE_Q8_S_F16,  dq8, dsc, dx, dlog_ref, dbval, dbidx, M, K, 0, darg_ref));
        CK(mxw_cuda::lmhead_fused(MXW_DTYPE_Q8_SP_F16, dqp, dsc, dx, dlog_p2,  dbval, dbidx, M, K, 0, darg_p2));
        CK(cudaDeviceSynchronize());
        std::vector<float> lr(M), lp(M);
        int ar = -1, ap = -2;
        CK(cudaMemcpy(lr.data(), dlog_ref, M * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lp.data(), dlog_p2,  M * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&ar, darg_ref, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&ap, darg_p2,  sizeof(int), cudaMemcpyDeviceToHost));
        double max_abs = 0.0, max_ref = 1.0;
        for (int i = 0; i < M; ++i) {
            max_abs = std::max(max_abs, std::fabs((double)lp[i] - (double)lr[i]));
            max_ref = std::max(max_ref, std::fabs((double)lr[i]));
        }
        const bool sm_ok = (ar == ap) && (max_abs / max_ref < 1e-5);
        printf("  %-30s | max_rel=%.3e argmax=%d/%d | %s\n",
               "lmhead M=777 K=128 (all ref)", max_abs / max_ref, ap, ar, sm_ok ? "OK" : "FAIL");
        if (!sm_ok) ++local_fails;

        cudaFree(dq8); cudaFree(dqp); cudaFree(dsc); cudaFree(dx);
        cudaFree(dlog_ref); cudaFree(dlog_p2); cudaFree(dbval); cudaFree(dbidx);
        cudaFree(darg_ref); cudaFree(darg_p2); cudaFree(demb_ref); cudaFree(demb_p2); cudaFree(dtoks);
    }

    // 2) Full LFM3-1.7B shape (M=128000, K=2048): Top-K exactness, sampler cleanliness & latency speedup
    {
        const int M = 128000, K = 2048, nb_row = K / 32;
        const size_t nb = (size_t)M * nb_row;
        std::vector<int8_t> hq((size_t)M * K);
        std::vector<uint16_t> hs(nb);
        std::vector<float> hx(K);
        for (int i = 0; i < K; ++i) hx[i] = rndf();
        for (size_t i = 0; i < hq.size(); i += 4) {
            uint32_t v = rnd() ^ (rnd() << 16);
            std::memcpy(&hq[i], &v, 4);
        }
        for (size_t i = 0; i < nb; ++i) hs[i] = f32_to_f16_bits(0.003f + 0.008f * (float)(rnd() & 0xFFFFu) / 65536.0f);
        // Inject realistic LLM sharp/peaked top-64 vocabulary rows aligned with hx so top logits sit at +12..+24
        for (int k = 0; k < 64; ++k) {
            const int row = (k * 1999 + 37) % M;
            const float gain = 0.018f - 0.00018f * (float)k;
            const uint16_t sc_bits = f32_to_f16_bits(gain);
            for (int b = 0; b < nb_row; ++b) hs[(size_t)row * nb_row + b] = sc_bits;
            for (int j = 0; j < K; ++j) {
                int qv = (int)std::lrint(hx[j] * 90.0f) + (((k * 17 + j) & 7) - 4);
                hq[(size_t)row * K + j] = (int8_t)std::max(-128, std::min(127, qv));
            }
        }

        std::vector<uint8_t> h_planar;
        pack_q8_planar_host(hq, nb, h_planar);

        void* dw = nullptr;
        uint16_t* dsc = nullptr;
        float *dx = nullptr, *dlog_ref = nullptr, *dlog_p2 = nullptr, *dbval = nullptr;
        int *dbidx = nullptr, *darg_ref = nullptr, *darg_p2 = nullptr, *dsamp = nullptr;
        const int scratch_n = mxw_cuda::lmhead_scratch_elems(M);

        CK(cudaMalloc(&dw, hq.size()));
        CK(cudaMalloc(&dsc, nb * sizeof(uint16_t)));
        CK(cudaMalloc(&dx, K * sizeof(float)));
        CK(cudaMalloc(&dlog_ref, M * sizeof(float)));
        CK(cudaMalloc(&dlog_p2,  M * sizeof(float)));
        CK(cudaMalloc(&dbval, scratch_n * sizeof(float)));
        CK(cudaMalloc(&dbidx, scratch_n * sizeof(int)));
        CK(cudaMalloc(&darg_ref, sizeof(int)));
        CK(cudaMalloc(&darg_p2,  sizeof(int)));
        CK(cudaMalloc(&dsamp, sizeof(int)));

        CK(cudaMemcpy(dsc, hs.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx,  hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        const int WARM = 10, ITERS = 40;

        CK(cudaMemcpy(dw, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        for (int i = 0; i < WARM; ++i)
            CK(mxw_cuda::lmhead_fused(MXW_DTYPE_Q8_S_F16, dw, dsc, dx, dlog_ref, dbval, dbidx, M, K, 0, darg_ref));
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < ITERS; ++i)
            CK(mxw_cuda::lmhead_fused(MXW_DTYPE_Q8_S_F16, dw, dsc, dx, dlog_ref, dbval, dbidx, M, K, 0, darg_ref));
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms_q8 = 0.f; CK(cudaEventElapsedTime(&ms_q8, e0, e1)); ms_q8 /= ITERS;

        CK(cudaMemcpy(dw, h_planar.data(), h_planar.size(), cudaMemcpyHostToDevice));
        for (int i = 0; i < WARM; ++i)
            CK(mxw_cuda::lmhead_fused(MXW_DTYPE_Q8_SP_F16, dw, dsc, dx, dlog_p2, dbval, dbidx, M, K, 0, darg_p2));
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < ITERS; ++i)
            CK(mxw_cuda::lmhead_fused(MXW_DTYPE_Q8_SP_F16, dw, dsc, dx, dlog_p2, dbval, dbidx, M, K, 0, darg_p2));
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms_p2 = 0.f; CK(cudaEventElapsedTime(&ms_p2, e0, e1)); ms_p2 /= ITERS;

        std::vector<float> lr(M), lp(M);
        int ar = -1, ap = -2;
        CK(cudaMemcpy(lr.data(), dlog_ref, M * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lp.data(), dlog_p2,  M * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&ar, darg_ref, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&ap, darg_p2,  sizeof(int), cudaMemcpyDeviceToHost));

        std::vector<int> ord(M);
        for (int i = 0; i < M; ++i) ord[i] = i;
        std::partial_sort(ord.begin(), ord.begin() + 256, ord.end(),
                          [&](int a, int b) { return lr[a] > lr[b]; });
        double top64_abs = 0.0, max_ref = std::max(1.0, std::fabs((double)lr[ord[0]]));
        for (int k = 0; k < 64; ++k) {
            top64_abs = std::max(top64_abs, std::fabs((double)lp[ord[k]] - (double)lr[ord[k]]));
        }
        const float top64_cutoff = lr[ord[63]];
        std::unordered_set<int> top64_set(ord.begin(), ord.begin() + 64);
        int false_peaks = 0;
        for (int i = 0; i < M; ++i) {
            if (top64_set.find(i) == top64_set.end() && lp[i] >= top64_cutoff) ++false_peaks;
        }

        // Verify GPU sampling (T=0.6, top_k=20, top_p=0.9 & top_k=0, top_p=0.9) matches exact Q8 draws
        mxw_cuda::SampleScratch* d_sscratch = nullptr;
        CK(cudaMalloc(&d_sscratch, sizeof(mxw_cuda::SampleScratch)));
        CK(cudaMemset(d_sscratch, 0, sizeof(mxw_cuda::SampleScratch)));
        int samp_mismatch = 0;
        for (int tk : {20, 0}) {
            for (int c = 0; c < 32; ++c) {
                int tr = -1, tp = -2;
                CK(mxw_cuda::sample_logits(dlog_ref, M, 0.6f, tk, 0.9f, 42ull, (uint64_t)c, dsamp, d_sscratch, 0));
                CK(cudaMemcpy(&tr, dsamp, sizeof(int), cudaMemcpyDeviceToHost));
                CK(mxw_cuda::sample_logits(dlog_p2,  M, 0.6f, tk, 0.9f, 42ull, (uint64_t)c, dsamp, d_sscratch, 0));
                CK(cudaMemcpy(&tp, dsamp, sizeof(int), cudaMemcpyDeviceToHost));
                if (tr != tp) ++samp_mismatch;
            }
        }
        cudaFree(d_sscratch);

        const bool big_ok = (ar == ap) && (top64_abs / max_ref < 1e-5) && (false_peaks == 0) &&
                            (samp_mismatch == 0) && (ms_p2 < ms_q8);
        printf("  %-30s | top64_rel=%.3e argmax=%d/%d false_peaks=%d samp_diff=%d/64 | %s\n",
               "lmhead 128000x2048 exactness", top64_abs / max_ref, ap, ar, false_peaks, samp_mismatch,
               big_ok ? "OK" : "FAIL");
        printf("  %-30s | Q8_S_F16=%.3f ms -> Q8_SP_F16=%.3f ms (%.2fx)\n",
               "lmhead 128000x2048 timing", ms_q8, ms_p2, ms_q8 / ms_p2);
        if (!big_ok) ++local_fails;

        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        cudaFree(dw); cudaFree(dsc); cudaFree(dx); cudaFree(dlog_ref); cudaFree(dlog_p2);
        cudaFree(dbval); cudaFree(dbidx); cudaFree(darg_ref); cudaFree(darg_p2); cudaFree(dsamp);
    }

    return local_fails;
}

// ===========================================================================================
// v2.3 Lauf 2: GQA-4:1 Decode Attention + SFU-Skip + Attention-Gate-Fusion Unit Tests
// ===========================================================================================
static int run_v23_gqa4_gate_fusion_tests() {
    printf("\n=== v2.3 Lauf 2: GQA-4:1 Decode + SFU-Skip + Attention-Gate-Fusion ===\n");
    int local_fails = 0;

    // 1) 0-spill check across all QKV + Attention kernels
    const int max_spill = mxw_cuda::attn_qkv_max_spill_bytes();
    const bool spill_ok = (max_spill == 0);
    printf("  %-34s | max_spill=%d B | %s\n", "QKV+Attn 0-spill check", max_spill, spill_ok ? "OK" : "FAIL");
    if (!spill_ok) ++local_fails;

    auto f16_to_f32_host = [](uint16_t h) -> float {
        const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
        const uint32_t exp  = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) bits = sign;
        else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
        else bits = sign | ((exp + 112u) << 23) | (mant << 13);
        float out = 0.f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };

    // 2) Fused qkv_fused_q4 + gate_proj (Mq=2048, Mk=512, K=2048, nH=16, F16 & F32, norm=0 & norm=1)
    const int Mq = 2048, Mk = 512, K = 2048, nH_gate = 16, tot_qkv = Mq + 2 * Mk;
    const float eps = 1e-5f;
    std::vector<float> h_gate_proj((size_t)nH_gate * K), h_xg(K), h_nwg(K), h_gate_out(nH_gate);
    std::vector<double> h_gate_ref_nonorm(nH_gate), h_gate_ref_norm(nH_gate);
    for (auto& v : h_gate_proj) v = rndf() * 0.1f;
    for (auto& v : h_xg)  v = rndf();
    for (auto& v : h_nwg) v = 0.7f + 0.3f * rndf();

    {
        double ss = 0.0;
        for (int i = 0; i < K; ++i) ss += (double)h_xg[i] * (double)h_xg[i];
        const double inv = 1.0 / std::sqrt(ss / (double)K + (double)eps);
        std::vector<double> x_raw(K), x_nrm(K);
        for (int i = 0; i < K; ++i) {
            x_raw[i] = (double)h_xg[i];
            x_nrm[i] = (double)h_xg[i] * inv * (double)h_nwg[i];
        }
        for (int h = 0; h < nH_gate; ++h) {
            double d_raw = 0.0, d_nrm = 0.0;
            const float* wr = h_gate_proj.data() + (size_t)h * K;
            for (int i = 0; i < K; ++i) {
                d_raw += (double)wr[i] * x_raw[i];
                d_nrm += (double)wr[i] * x_nrm[i];
            }
            h_gate_ref_nonorm[h] = 1.0 / (1.0 + std::exp(-d_raw));
            h_gate_ref_norm[h]   = 1.0 / (1.0 + std::exp(-d_nrm));
        }
    }

    auto fill_q4_f32_f16 = [&](int M, int Kdim, std::vector<uint32_t>& q, std::vector<float>& sf, std::vector<uint16_t>& sh) {
        const size_t nb = (size_t)M * (Kdim / 32);
        q.resize(nb * 4);
        sf.resize(nb);
        sh.resize(nb);
        for (auto& v : q) v = rnd() ^ (rnd() << 16);
        for (size_t i = 0; i < nb; ++i) {
            const float sv = 0.002f + 0.01f * (float)(rnd() & 0xFFFFu) / 65536.0f;
            sh[i] = f32_to_f16_bits(sv);
            sf[i] = f16_to_f32_host(sh[i]); // exact same scale value so both overloads compare identically
        }
    };
    auto cpu_dot_q4_f32 = [&](const uint32_t* q, const float* sc, const std::vector<double>& x, int row, int Kdim) -> double {
        const int nb = Kdim / 32;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const size_t bi = (size_t)row * nb + b;
            const uint32_t* qb = q + bi * 4;
            double d = 0.0;
            for (int i = 0; i < 32; ++i)
                d += (double)((int)((qb[i >> 3] >> ((i & 7) << 2)) & 0xFu) - 8) * x[b * 32 + i];
            acc += d * (double)sc[bi];
        }
        return acc;
    };

    float* d_gate_buf = nullptr;
    {
        std::vector<uint32_t> qq, kq, vq;
        std::vector<float> qsf, ksf, vsf;
        std::vector<uint16_t> qsh, ksh, vsh;
        fill_q4_f32_f16(Mq, K, qq, qsf, qsh);
        fill_q4_f32_f16(Mk, K, kq, ksf, ksh);
        fill_q4_f32_f16(Mk, K, vq, vsf, vsh);

        uint32_t *dqq, *dkq, *dvq;
        float *dqsf, *dksf, *dvsf, *dx, *dnw, *dy, *dgp;
        uint16_t *dqsh, *dksh, *dvsh;
        CK(cudaMalloc(&dqq, qq.size() * 4));  CK(cudaMalloc(&dkq, kq.size() * 4));  CK(cudaMalloc(&dvq, vq.size() * 4));
        CK(cudaMalloc(&dqsf, qsf.size() * 4)); CK(cudaMalloc(&dksf, ksf.size() * 4)); CK(cudaMalloc(&dvsf, vsf.size() * 4));
        CK(cudaMalloc(&dqsh, qsh.size() * 2)); CK(cudaMalloc(&dksh, ksh.size() * 2)); CK(cudaMalloc(&dvsh, vsh.size() * 2));
        CK(cudaMalloc(&dx, K * 4)); CK(cudaMalloc(&dnw, K * 4)); CK(cudaMalloc(&dy, tot_qkv * 4));
        CK(cudaMalloc(&dgp, h_gate_proj.size() * 4));
        CK(cudaMalloc(&d_gate_buf, nH_gate * 4));

        CK(cudaMemcpy(dqq, qq.data(), qq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkq, kq.data(), kq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvq, vq.data(), vq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqsf, qsf.data(), qsf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dksf, ksf.data(), ksf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvsf, vsf.data(), vsf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqsh, qsh.data(), qsh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dksh, ksh.data(), ksh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvsh, vsh.data(), vsh.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, h_xg.data(), K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dnw, h_nwg.data(), K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dgp, h_gate_proj.data(), h_gate_proj.size() * 4, cudaMemcpyHostToDevice));

        const uint32_t* q3[3] = {dqq, dkq, dvq};
        const float* sf3[3] = {dqsf, dksf, dvsf};
        const uint16_t* sh3[3] = {dqsh, dksh, dvsh};

        double ss = 0.0;
        for (int i = 0; i < K; ++i) ss += (double)h_xg[i] * (double)h_xg[i];
        const double inv = 1.0 / std::sqrt(ss / (double)K + (double)eps);
        std::vector<double> x_raw(K), x_nrm(K);
        for (int i = 0; i < K; ++i) {
            x_raw[i] = (double)h_xg[i];
            x_nrm[i] = (double)h_xg[i] * inv * (double)h_nwg[i];
        }

        std::vector<float> hy(tot_qkv);
        for (bool use_f16 : {true, false}) {
            for (bool do_norm : {false, true}) {
                CK(cudaMemset(dy, 0xFF, tot_qkv * 4));
                CK(cudaMemset(d_gate_buf, 0xFF, nH_gate * 4));
                if (use_f16)
                    CK(mxw_cuda::qkv_fused_q4(q3, sh3, dx, do_norm ? dnw : nullptr, dy, Mq, Mk, K, eps, 0,
                                              dgp, d_gate_buf, nH_gate));
                else
                    CK(mxw_cuda::qkv_fused_q4(q3, sf3, dx, do_norm ? dnw : nullptr, dy, Mq, Mk, K, eps, 0,
                                              dgp, d_gate_buf, nH_gate));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(hy.data(), dy, tot_qkv * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_gate_out.data(), d_gate_buf, nH_gate * 4, cudaMemcpyDeviceToHost));

                const auto& xref = do_norm ? x_nrm : x_raw;
                const auto& gref = do_norm ? h_gate_ref_norm : h_gate_ref_nonorm;
                double qkv_abs = 0.0, qkv_ref = 1.0;
                for (int r = 0; r < tot_qkv; ++r) {
                    const double ref = (r < Mq) ? cpu_dot_q4_f32(qq.data(), qsf.data(), xref, r, K)
                                     : (r < Mq + Mk) ? cpu_dot_q4_f32(kq.data(), ksf.data(), xref, r - Mq, K)
                                                     : cpu_dot_q4_f32(vq.data(), vsf.data(), xref, r - Mq - Mk, K);
                    qkv_abs = std::max(qkv_abs, std::fabs((double)hy[r] - ref));
                    qkv_ref = std::max(qkv_ref, std::fabs(ref));
                }
                double g_abs = 0.0;
                for (int h = 0; h < nH_gate; ++h)
                    g_abs = std::max(g_abs, std::fabs((double)h_gate_out[h] - gref[h]));
                const bool ok = (qkv_abs / qkv_ref < 1e-4) && (g_abs < 1e-5);
                printf("  qkv+gate %-3s norm=%d                | qkv_rel=%.3e gate_abs=%.3e | %s\n",
                       use_f16 ? "f16" : "f32", do_norm ? 1 : 0, qkv_abs / qkv_ref, g_abs, ok ? "OK" : "FAIL");
                if (!ok) ++local_fails;
            }
        }

        // Leave h_gate_out / d_gate_buf populated with the DO_NORM=false gate values for attention tests
        CK(mxw_cuda::qkv_fused_q4(q3, sh3, dx, nullptr, dy, Mq, Mk, K, eps, 0, dgp, d_gate_buf, nH_gate));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_gate_out.data(), d_gate_buf, nH_gate * 4, cudaMemcpyDeviceToHost));

        cudaFree(dqq); cudaFree(dkq); cudaFree(dvq);
        cudaFree(dqsf); cudaFree(dksf); cudaFree(dvsf);
        cudaFree(dqsh); cudaFree(dksh); cudaFree(dvsh);
        cudaFree(dx); cudaFree(dnw); cudaFree(dy); cudaFree(dgp);
    }

    // Helper: CPU reference for Decode Attention (arbitrary GQA, optional SWA window, optional per-head gate)
    auto cpu_attn_dec = [](const float* q, const float* kf, const float* vf,
                           const int8_t* ki, const float* ks_arr, const int8_t* vi, const float* vs_arr,
                           const float* gate, int nH, int nKV, int D, int len, int stride, int win, int ring,
                           bool use_i8, std::vector<double>& out) {
        out.assign((size_t)nH * D, 0.0);
        const int G = nH / nKV;
        const int k_start = (win > 0 && len > win) ? (len - win) : 0;
        const double inv_sqrt_d = 1.0 / std::sqrt((double)D);
        std::vector<double> scores((size_t)(len - k_start));
        for (int h = 0; h < nH; ++h) {
            const int kvh = h / G;
            const float* qh = q + (size_t)h * D;
            double m = -1e300;
            for (int t = k_start; t < len; ++t) {
                const int slot = (ring > 0) ? (t % ring) : t;
                const size_t sidx = (size_t)kvh * stride + slot;
                double dot = 0.0;
                if (use_i8) {
                    const int8_t* kh = ki + sidx * D;
                    for (int d = 0; d < D; ++d) dot += (double)qh[d] * (double)kh[d];
                    dot *= (double)ks_arr[sidx] * inv_sqrt_d;
                } else {
                    const float* kh = kf + sidx * D;
                    for (int d = 0; d < D; ++d) dot += (double)qh[d] * (double)kh[d];
                    dot *= inv_sqrt_d;
                }
                scores[(size_t)(t - k_start)] = dot;
                if (dot > m) m = dot;
            }
            double l = 0.0;
            for (double& s : scores) { s = std::exp(s - m); l += s; }
            const double gv = gate ? (double)gate[h] : 1.0;
            for (int t = k_start; t < len; ++t) {
                const int slot = (ring > 0) ? (t % ring) : t;
                const size_t sidx = (size_t)kvh * stride + slot;
                const double p = scores[(size_t)(t - k_start)] / l;
                if (use_i8) {
                    const double ps = p * (double)vs_arr[sidx] * gv;
                    const int8_t* vh = vi + sidx * D;
                    for (int d = 0; d < D; ++d) out[(size_t)h * D + d] += ps * (double)vh[d];
                } else {
                    const double ps = p * gv;
                    const float* vh = vf + sidx * D;
                    for (int d = 0; d < D; ++d) out[(size_t)h * D + d] += ps * (double)vh[d];
                }
            }
        }
    };

    const int D = 128;
    const size_t part_n = (size_t)16 * mxw_cuda::kAttnMaxSplits;
    float *dq = nullptr, *dout = nullptr, *dpo = nullptr, *dpm = nullptr, *dpl = nullptr;
    CK(cudaMalloc(&dq, (size_t)16 * D * sizeof(float)));
    CK(cudaMalloc(&dout, (size_t)16 * D * sizeof(float)));
    CK(cudaMalloc(&dpo, part_n * D * sizeof(float)));
    CK(cudaMalloc(&dpm, part_n * sizeof(float)));
    CK(cudaMalloc(&dpl, part_n * sizeof(float)));

    // 3) GQA-4:1 (nH=16, nKV=4, D=128) for len=64 (1 split), len=300 (3 splits), len=4096 (12 splits)
    {
        const int nH = 16, nKV = 4, max_seq = 4096;
        const size_t kv_slots = (size_t)nKV * max_seq;
        std::vector<float> hkf(kv_slots * D), hvf(kv_slots * D), hks(kv_slots), hvs(kv_slots);
        std::vector<int8_t> hki(kv_slots * D), hvi(kv_slots * D);
        for (size_t s = 0; s < kv_slots; ++s) {
            hks[s] = 0.005f + 0.02f * (float)(rnd() & 0xFFFFu) / 65536.0f;
            hvs[s] = 0.005f + 0.02f * (float)(rnd() & 0xFFFFu) / 65536.0f;
            for (int d = 0; d < D; ++d) {
                const int kv = (int)(rnd() % 255) - 127;
                const int vv = (int)(rnd() % 255) - 127;
                hki[s * D + d] = (int8_t)kv;
                hvi[s * D + d] = (int8_t)vv;
                hkf[s * D + d] = (float)kv * hks[s];
                hvf[s * D + d] = (float)vv * hvs[s];
            }
        }
        float *dkf, *dvf, *dks, *dvs;
        int8_t *dki, *dvi;
        CK(cudaMalloc(&dkf, hkf.size() * 4)); CK(cudaMalloc(&dvf, hvf.size() * 4));
        CK(cudaMalloc(&dki, hki.size()));     CK(cudaMalloc(&dvi, hvi.size()));
        CK(cudaMalloc(&dks, hks.size() * 4)); CK(cudaMalloc(&dvs, hvs.size() * 4));
        CK(cudaMemcpy(dkf, hkf.data(), hkf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvf, hvf.data(), hvf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dki, hki.data(), hki.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvi, hvi.data(), hvi.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvs, hvs.data(), hvs.size() * 4, cudaMemcpyHostToDevice));

        std::vector<float> hq((size_t)nH * D), got((size_t)nH * D);
        const int lens[] = {64, 300, 4096};
        for (int len : lens) {
            for (auto& v : hq) v = rndf();
            CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
            for (bool use_i8 : {false, true}) {
                for (bool use_gate : {false, true}) {
                    std::vector<double> ref;
                    cpu_attn_dec(hq.data(), hkf.data(), hvf.data(), hki.data(), hks.data(), hvi.data(), hvs.data(),
                                 use_gate ? h_gate_out.data() : nullptr,
                                 nH, nKV, D, len, max_seq, 0, 0, use_i8, ref);
                    CK(cudaMemset(dout, 0xFF, got.size() * 4));
                    if (use_i8)
                        CK(mxw_cuda::attention_decode_i8(dq, dki, dks, dvi, dvs, dout, dpo, dpm, dpl,
                                                         len, max_seq, nH, nKV, 0, 0, 0,
                                                         use_gate ? d_gate_buf : nullptr));
                    else
                        CK(mxw_cuda::attention_decode(dq, dkf, dvf, dout, dpo, dpm, dpl,
                                                      len, max_seq, nH, nKV, 0, 0, 0,
                                                      use_gate ? d_gate_buf : nullptr));
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
                    double max_abs = 0.0, max_ref = 1.0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        max_abs = std::max(max_abs, std::fabs((double)got[i] - ref[i]));
                        max_ref = std::max(max_ref, std::fabs(ref[i]));
                    }
                    const double max_rel = max_abs / max_ref;
                    const bool ok = (max_abs < 1e-5) && (max_rel < 1e-4);
                    printf("  gqa4 %-3s len=%-4d gate=%d            | max_abs=%.3e rel=%.3e | %s\n",
                           use_i8 ? "i8" : "f32", len, use_gate ? 1 : 0, max_abs, max_rel, ok ? "OK" : "FAIL");
                    if (!ok) ++local_fails;
                }
            }
        }

        // 4) SWA-Ring Wraparound + Gate (W=256, R=512, pos=600 -> len=601, FP32 & INT8)
        const int W = 256, R = 512, swa_len = 601;
        const size_t rslots = (size_t)nKV * R;
        std::vector<float> rkf(rslots * D), rvf(rslots * D), rks(rslots), rvs(rslots);
        std::vector<int8_t> rki(rslots * D), rvi(rslots * D);
        for (size_t s = 0; s < rslots; ++s) {
            rks[s] = hks[s % kv_slots]; rvs[s] = hvs[s % kv_slots];
            std::memcpy(&rki[s * D], &hki[(s % kv_slots) * D], D);
            std::memcpy(&rvi[s * D], &hvi[(s % kv_slots) * D], D);
            std::memcpy(&rkf[s * D], &hkf[(s % kv_slots) * D], D * 4);
            std::memcpy(&rvf[s * D], &hvf[(s % kv_slots) * D], D * 4);
        }
        CK(cudaMemcpy(dkf, rkf.data(), rkf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvf, rvf.data(), rvf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dki, rki.data(), rki.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvi, rvi.data(), rvi.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dks, rks.data(), rks.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvs, rvs.data(), rvs.size() * 4, cudaMemcpyHostToDevice));
        for (auto& v : hq) v = rndf();
        CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        for (bool use_i8 : {false, true}) {
            std::vector<double> ref;
            cpu_attn_dec(hq.data(), rkf.data(), rvf.data(), rki.data(), rks.data(), rvi.data(), rvs.data(),
                         h_gate_out.data(), nH, nKV, D, swa_len, R, W, R, use_i8, ref);
            CK(cudaMemset(dout, 0xFF, got.size() * 4));
            if (use_i8)
                CK(mxw_cuda::attention_decode_i8(dq, dki, dks, dvi, dvs, dout, dpo, dpm, dpl,
                                                 swa_len, max_seq, nH, nKV, 0, W, R, d_gate_buf));
            else
                CK(mxw_cuda::attention_decode(dq, dkf, dvf, dout, dpo, dpm, dpl,
                                              swa_len, max_seq, nH, nKV, 0, W, R, d_gate_buf));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
            double max_abs = 0.0, max_ref = 1.0;
            for (size_t i = 0; i < got.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs((double)got[i] - ref[i]));
                max_ref = std::max(max_ref, std::fabs(ref[i]));
            }
            const double max_rel = max_abs / max_ref;
            const bool ok = (max_abs < 1e-5) && (max_rel < 1e-4);
            printf("  gqa4 %-3s SWA R=512 pos=600 gate=1  | max_abs=%.3e rel=%.3e | %s\n",
                   use_i8 ? "i8" : "f32", max_abs, max_rel, ok ? "OK" : "FAIL");
            if (!ok) ++local_fails;
        }

        cudaFree(dkf); cudaFree(dvf); cudaFree(dki); cudaFree(dvi); cudaFree(dks); cudaFree(dvs);
    }

    // 5) 2:1 Fallback (G=2, nH=16, nKV=8, D=128) at len=128 (1 split) & len=900 (6 splits)
    {
        const int nH = 16, nKV = 8, max_seq = 1024;
        const size_t kv_slots = (size_t)nKV * max_seq;
        std::vector<float> hkf(kv_slots * D), hvf(kv_slots * D), hks(kv_slots), hvs(kv_slots);
        std::vector<int8_t> hki(kv_slots * D), hvi(kv_slots * D);
        for (size_t s = 0; s < kv_slots; ++s) {
            hks[s] = 0.005f + 0.02f * (float)(rnd() & 0xFFFFu) / 65536.0f;
            hvs[s] = 0.005f + 0.02f * (float)(rnd() & 0xFFFFu) / 65536.0f;
            for (int d = 0; d < D; ++d) {
                const int kv = (int)(rnd() % 255) - 127;
                const int vv = (int)(rnd() % 255) - 127;
                hki[s * D + d] = (int8_t)kv;
                hvi[s * D + d] = (int8_t)vv;
                hkf[s * D + d] = (float)kv * hks[s];
                hvf[s * D + d] = (float)vv * hvs[s];
            }
        }
        float *dkf, *dvf, *dks, *dvs;
        int8_t *dki, *dvi;
        CK(cudaMalloc(&dkf, hkf.size() * 4)); CK(cudaMalloc(&dvf, hvf.size() * 4));
        CK(cudaMalloc(&dki, hki.size()));     CK(cudaMalloc(&dvi, hvi.size()));
        CK(cudaMalloc(&dks, hks.size() * 4)); CK(cudaMalloc(&dvs, hvs.size() * 4));
        CK(cudaMemcpy(dkf, hkf.data(), hkf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvf, hvf.data(), hvf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dki, hki.data(), hki.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvi, hvi.data(), hvi.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvs, hvs.data(), hvs.size() * 4, cudaMemcpyHostToDevice));

        std::vector<float> hq((size_t)nH * D), got((size_t)nH * D);
        const int lens[] = {128, 900};
        for (int len : lens) {
            for (auto& v : hq) v = rndf();
            CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
            for (bool use_i8 : {false, true}) {
                for (bool use_gate : {false, true}) {
                    std::vector<double> ref;
                    cpu_attn_dec(hq.data(), hkf.data(), hvf.data(), hki.data(), hks.data(), hvi.data(), hvs.data(),
                                 use_gate ? h_gate_out.data() : nullptr,
                                 nH, nKV, D, len, max_seq, 0, 0, use_i8, ref);
                    CK(cudaMemset(dout, 0xFF, got.size() * 4));
                    if (use_i8)
                        CK(mxw_cuda::attention_decode_i8(dq, dki, dks, dvi, dvs, dout, dpo, dpm, dpl,
                                                         len, max_seq, nH, nKV, 0, 0, 0,
                                                         use_gate ? d_gate_buf : nullptr));
                    else
                        CK(mxw_cuda::attention_decode(dq, dkf, dvf, dout, dpo, dpm, dpl,
                                                      len, max_seq, nH, nKV, 0, 0, 0,
                                                      use_gate ? d_gate_buf : nullptr));
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
                    double max_abs = 0.0, max_ref = 1.0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        max_abs = std::max(max_abs, std::fabs((double)got[i] - ref[i]));
                        max_ref = std::max(max_ref, std::fabs(ref[i]));
                    }
                    const double max_rel = max_abs / max_ref;
                    const bool ok = (max_abs < 1e-5) && (max_rel < 1e-4);
                    printf("  gqa2 %-3s len=%-4d gate=%d            | max_abs=%.3e rel=%.3e | %s\n",
                           use_i8 ? "i8" : "f32", len, use_gate ? 1 : 0, max_abs, max_rel, ok ? "OK" : "FAIL");
                    if (!ok) ++local_fails;
                }
            }
        }

        cudaFree(dkf); cudaFree(dvf); cudaFree(dki); cudaFree(dvi); cudaFree(dks); cudaFree(dvs);
    }

    cudaFree(d_gate_buf); cudaFree(dq); cudaFree(dout); cudaFree(dpo); cudaFree(dpm); cudaFree(dpl);
    return local_fails;
}

// ===========================================================================================
// v2.3 Teil 2: Prefill-GEMM Tests (Zero-Shift + ALIGNED_MN + Fused GateUp-SwiGLU + Fused QKV)
// ===========================================================================================
static int run_v23_prefill_gemm_tests() {
    printf("\n=== v2.3 Teil 2: Prefill GEMM (Zero-Shift, ALIGNED_MN, Fused GateUp-SwiGLU, Fused QKV) ===\n");
    int local_fails = 0;

    // 0) Spill & Occupancy Gate
    const int max_spill = mxw_cuda::gemm_prefill_max_spill_bytes();
    const int min_blk   = mxw_cuda::gemm_prefill_min_blocks_per_smm();
    const bool gate_ok  = (max_spill == 0) && (min_blk >= 2);
    printf("  %-34s | max_spill=%d B min_blk/SMM=%d | %s\n",
           "Prefill GEMM 0-spill & 2 blk/SMM", max_spill, min_blk, gate_ok ? "OK" : "FAIL");
    if (!gate_ok) ++local_fails;

    auto f16_to_f32_host = [](uint16_t h) -> float {
        const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
        const uint32_t exp  = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) bits = sign;
        else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
        else bits = sign | ((exp + 112u) << 23) | (mant << 13);
        float out = 0.f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };
    auto fill_q4 = [&](int M, int K, std::vector<uint32_t>& q, std::vector<float>& sf, std::vector<uint16_t>& sh) {
        const size_t nb = (size_t)M * (K / 32);
        q.resize(nb * 4); sf.resize(nb); sh.resize(nb);
        for (auto& v : q) v = rnd() ^ (rnd() << 16);
        for (size_t i = 0; i < nb; ++i) {
            const float sv = 0.002f + 0.01f * (float)(rnd() & 0xFFFFu) / 65536.0f;
            sh[i] = f32_to_f16_bits(sv);
            sf[i] = f16_to_f32_host(sh[i]);
        }
    };

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // 1) k_gemm_q4_128x64 (Zero-Shift + ALIGNED_MN, FP32 & FP16 scales)
    {
        struct Case { const char* name; int M, N, K; bool resid; bool check_f32; bool check_f16; };
        const Case cases[] = {
            {"7680x128x2048",    7680, 128, 2048, false, true, true},
            {"2048x128x7680",    2048, 128, 7680, false, true, true},
            {"2048x128x7680+rs", 2048, 128, 7680, true,  true, true},
            {"2048x128x2048",    2048, 128, 2048, false, true, true},
            {"odd 777x67x128",    777,  67,  128, false, false, true},
            {"smallN 2048x25",   2048,  25, 2048, true,  true, true},
            {"smallN 777x8",      777,   8,  128, false, true, true},
        };
        printf("  --- Test 1: k_gemm_q4_128x64 (Zero-Shift + ALIGNED_MN) ---\n");
        for (const Case& c : cases) {
            const int bpr = c.K / 32;
            std::vector<uint32_t> hq; std::vector<float> hsf; std::vector<uint16_t> hsh;
            fill_q4(c.M, c.K, hq, hsf, hsh);
            std::vector<float> hx((size_t)c.N * c.K), hres((size_t)c.N * c.M), hy((size_t)c.N * c.M);
            for (auto& v : hx) v = rndf();
            for (auto& v : hres) v = c.resid ? rndf() : 0.f;

            const int step_m = (c.M > 512 && c.N > 32) ? 13 : 1;
            std::vector<double> ref((size_t)c.N * c.M, 0.0);
            std::vector<float> wrow(c.K);
            for (int m = 0; m < c.M; m += step_m) {
                for (int b = 0; b < bpr; ++b) {
                    const size_t bi = (size_t)m * bpr + b;
                    const uint32_t* q = hq.data() + bi * 4;
                    const float sc = hsf[bi];
                    for (int i = 0; i < 32; ++i)
                        wrow[b * 32 + i] = (float)((int)((q[i >> 3] >> ((i & 7) << 2)) & 0xFu) - 8) * sc;
                }
                for (int n = 0; n < c.N; ++n) {
                    double acc = c.resid ? (double)hres[(size_t)n * c.M + m] : 0.0;
                    const float* xn = hx.data() + (size_t)n * c.K;
                    for (int k = 0; k < c.K; ++k) acc += (double)wrow[k] * (double)xn[k];
                    ref[(size_t)n * c.M + m] = acc;
                }
            }

            uint32_t* dq; float *dsf, *dx, *dy; uint16_t* dsh;
            CK(cudaMalloc(&dq, hq.size() * 4));
            CK(cudaMalloc(&dsf, hsf.size() * 4));
            CK(cudaMalloc(&dsh, hsh.size() * 2));
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dy, hy.size() * 4));
            CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsf, hsf.data(), hsf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

            for (bool f16 : {false, true}) {
                if (!f16 && !c.check_f32) continue;
                if (f16 && !c.check_f16) continue;
                if (c.resid) CK(cudaMemcpy(dy, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
                else         CK(cudaMemset(dy, 0xFF, hy.size() * 4));
                if (f16) CK(mxw_cuda::gemm_q4_f32(dq, dsh, dx, dy, c.resid ? dy : nullptr, c.M, c.N, c.K, 0));
                else     CK(mxw_cuda::gemm_q4_f32(dq, dsf, dx, dy, c.resid ? dy : nullptr, c.M, c.N, c.K, 0));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));

                double max_abs = 0.0, max_ref = 1.0;
                bool finite_ok = true;
                for (int m = 0; m < c.M; m += step_m) {
                    for (int n = 0; n < c.N; ++n) {
                        const size_t idx = (size_t)n * c.M + m;
                        if (!std::isfinite(hy[idx])) { finite_ok = false; break; }
                        max_abs = std::max(max_abs, std::fabs((double)hy[idx] - ref[idx]));
                        max_ref = std::max(max_ref, std::fabs(ref[idx]));
                    }
                    if (!finite_ok) break;
                }
                const int WARM = 5, ITERS = (c.K >= 2048 && c.N >= 128) ? 20 : 40;
                for (int i = 0; i < WARM; ++i) {
                    if (f16) CK(mxw_cuda::gemm_q4_f32(dq, dsh, dx, dy, c.resid ? dy : nullptr, c.M, c.N, c.K, 0));
                    else     CK(mxw_cuda::gemm_q4_f32(dq, dsf, dx, dy, c.resid ? dy : nullptr, c.M, c.N, c.K, 0));
                }
                CK(cudaEventRecord(e0));
                for (int i = 0; i < ITERS; ++i) {
                    if (f16) CK(mxw_cuda::gemm_q4_f32(dq, dsh, dx, dy, c.resid ? dy : nullptr, c.M, c.N, c.K, 0));
                    else     CK(mxw_cuda::gemm_q4_f32(dq, dsf, dx, dy, c.resid ? dy : nullptr, c.M, c.N, c.K, 0));
                }
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
                ms /= (float)ITERS;
                const double gflops = (2.0 * (double)c.M * (double)c.N * (double)c.K) / (ms * 1e-3) / 1e9;
                const double max_rel = max_abs / max_ref;
                const bool ok = finite_ok && (max_rel < 1e-4);
                printf("  gemm %-18s %-3s | rel=%.3e | %6.3f ms %7.2f GFLOP/s | %s\n",
                       c.name, f16 ? "f16" : "f32", max_rel, ms, gflops, ok ? "OK" : "FAIL");
                if (!ok) ++local_fails;
            }
            cudaFree(dq); cudaFree(dsf); cudaFree(dsh); cudaFree(dx); cudaFree(dy);
        }
    }

    // 2) k_gemm_q4_gateup_swiglu_128x64 vs separate gate + up + swiglu_batched
    {
        struct Case { const char* name; int M, N, K; bool bench; };
        const Case cases[] = {
            {"7680x128x2048",  7680, 128, 2048, true},
            {"2048x128x2048",  2048, 128, 2048, true},
            {"odd 777x67x128",  777,  67,  128, false},
            {"smallN 2048x25", 2048,  25, 2048, false},
            {"smallN 777x8",    777,   8,  128, false},
        };
        printf("  --- Test 2: k_gemm_q4_gateup_swiglu_128x64 vs separate ---\n");
        for (const Case& c : cases) {
            std::vector<uint32_t> gq, uq; std::vector<float> gsf, usf; std::vector<uint16_t> gsh, ush;
            fill_q4(c.M, c.K, gq, gsf, gsh);
            fill_q4(c.M, c.K, uq, usf, ush);
            std::vector<float> hx((size_t)c.N * c.K), href((size_t)c.N * c.M), hgot((size_t)c.N * c.M);
            for (auto& v : hx) v = rndf() * 0.5f;

            uint32_t *dgq, *duq; float *dgsf, *dusf, *dx, *dg, *du, *dout; uint16_t *dgsh, *dush;
            CK(cudaMalloc(&dgq, gq.size() * 4));   CK(cudaMalloc(&duq, uq.size() * 4));
            CK(cudaMalloc(&dgsf, gsf.size() * 4)); CK(cudaMalloc(&dusf, usf.size() * 4));
            CK(cudaMalloc(&dgsh, gsh.size() * 2)); CK(cudaMalloc(&dush, ush.size() * 2));
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dg, href.size() * 4));  CK(cudaMalloc(&du, href.size() * 4));
            CK(cudaMalloc(&dout, hgot.size() * 4));
            CK(cudaMemcpy(dgq, gq.data(), gq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(duq, uq.data(), uq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgsf, gsf.data(), gsf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dusf, usf.data(), usf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgsh, gsh.data(), gsh.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dush, ush.data(), ush.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

            for (bool f16 : {false, true}) {
                const int n_elems = c.N * c.M;
                const bool swiglu_aligned = ((n_elems & 3) == 0);
                if (f16) {
                    CK(mxw_cuda::gemm_q4_f32(dgq, dgsh, dx, dg, nullptr, c.M, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_f32(duq, dush, dx, du, nullptr, c.M, c.N, c.K, 0));
                    CK(cudaMemset(dout, 0xFF, hgot.size() * 4));
                    CK(mxw_cuda::gemm_q4_gateup_swiglu_f32(dgq, dgsh, duq, dush, dx, dout, c.M, c.N, c.K, 0));
                } else {
                    CK(mxw_cuda::gemm_q4_f32(dgq, dgsf, dx, dg, nullptr, c.M, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_f32(duq, dusf, dx, du, nullptr, c.M, c.N, c.K, 0));
                    CK(cudaMemset(dout, 0xFF, hgot.size() * 4));
                    CK(mxw_cuda::gemm_q4_gateup_swiglu_f32(dgq, dgsf, duq, dusf, dx, dout, c.M, c.N, c.K, 0));
                }
                if (swiglu_aligned) {
                    CK(mxw_cuda::swiglu_batched(dg, du, n_elems, 0));
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(href.data(), dg, href.size() * 4, cudaMemcpyDeviceToHost));
                } else {
                    std::vector<float> hg(n_elems), hu(n_elems);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(hg.data(), dg, href.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hu.data(), du, href.size() * 4, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < n_elems; ++i)
                        href[i] = (hg[i] / (1.0f + std::exp(-hg[i]))) * hu[i];
                }
                CK(cudaMemcpy(hgot.data(), dout, hgot.size() * 4, cudaMemcpyDeviceToHost));

                double max_abs = 0.0, max_ref = 1.0;
                bool finite_ok = true;
                for (int i = 0; i < n_elems; ++i) {
                    if (!std::isfinite(hgot[i]) || !std::isfinite(href[i])) { finite_ok = false; break; }
                    max_abs = std::max(max_abs, std::fabs((double)hgot[i] - (double)href[i]));
                    max_ref = std::max(max_ref, std::fabs((double)href[i]));
                }
                const double max_rel = max_abs / max_ref;
                const bool ok = finite_ok && (max_rel < 1e-5);
                if (c.bench) {
                    const int WARM = 5, ITERS = 20;
                    for (int i = 0; i < WARM; ++i) {
                        if (f16) {
                            CK(mxw_cuda::gemm_q4_f32(dgq, dgsh, dx, dg, nullptr, c.M, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(duq, dush, dx, du, nullptr, c.M, c.N, c.K, 0));
                        } else {
                            CK(mxw_cuda::gemm_q4_f32(dgq, dgsf, dx, dg, nullptr, c.M, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(duq, dusf, dx, du, nullptr, c.M, c.N, c.K, 0));
                        }
                        CK(mxw_cuda::swiglu_batched(dg, du, n_elems, 0));
                    }
                    CK(cudaEventRecord(e0));
                    for (int i = 0; i < ITERS; ++i) {
                        if (f16) {
                            CK(mxw_cuda::gemm_q4_f32(dgq, dgsh, dx, dg, nullptr, c.M, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(duq, dush, dx, du, nullptr, c.M, c.N, c.K, 0));
                        } else {
                            CK(mxw_cuda::gemm_q4_f32(dgq, dgsf, dx, dg, nullptr, c.M, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(duq, dusf, dx, du, nullptr, c.M, c.N, c.K, 0));
                        }
                        CK(mxw_cuda::swiglu_batched(dg, du, n_elems, 0));
                    }
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms_sep = 0.f; CK(cudaEventElapsedTime(&ms_sep, e0, e1)); ms_sep /= (float)ITERS;

                    for (int i = 0; i < WARM; ++i) {
                        if (f16) CK(mxw_cuda::gemm_q4_gateup_swiglu_f32(dgq, dgsh, duq, dush, dx, dout, c.M, c.N, c.K, 0));
                        else     CK(mxw_cuda::gemm_q4_gateup_swiglu_f32(dgq, dgsf, duq, dusf, dx, dout, c.M, c.N, c.K, 0));
                    }
                    CK(cudaEventRecord(e0));
                    for (int i = 0; i < ITERS; ++i) {
                        if (f16) CK(mxw_cuda::gemm_q4_gateup_swiglu_f32(dgq, dgsh, duq, dush, dx, dout, c.M, c.N, c.K, 0));
                        else     CK(mxw_cuda::gemm_q4_gateup_swiglu_f32(dgq, dgsf, duq, dusf, dx, dout, c.M, c.N, c.K, 0));
                    }
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms_fus = 0.f; CK(cudaEventElapsedTime(&ms_fus, e0, e1)); ms_fus /= (float)ITERS;
                    printf("  gateup %-16s %-3s | rel=%.3e | sep=%.3f ms fus=%.3f ms (%.2fx) | %s\n",
                           c.name, f16 ? "f16" : "f32", max_rel, ms_sep, ms_fus, ms_sep / ms_fus, ok ? "OK" : "FAIL");
                } else {
                    printf("  gateup %-16s %-3s | rel=%.3e | %s\n",
                           c.name, f16 ? "f16" : "f32", max_rel, ok ? "OK" : "FAIL");
                }
                if (!ok) ++local_fails;
            }
            cudaFree(dgq); cudaFree(duq); cudaFree(dgsf); cudaFree(dusf); cudaFree(dgsh); cudaFree(dush);
            cudaFree(dx); cudaFree(dg); cudaFree(du); cudaFree(dout);
        }
    }

    // 3) k_gemm_q4_qkv_128x64 vs 3x separate gemm_q4_f32
    {
        struct Case { const char* name; int Mq, Mk, Mv, N, K; bool bench; };
        const Case cases[] = {
            {"LFM3 2048+512+512",  2048,  512,  512, 128, 2048, true},
            {"1.7B 2048+1024+1k",  2048, 1024, 1024, 128, 2048, true},
            {"odd 777+200+133",     777,  200,  133,  67,  128, false},
            {"smallN 2048+512+512",2048,  512,  512,  25, 2048, false},
            {"smallN 777+200+133",  777,  200,  133,   8,  128, false},
        };
        printf("  --- Test 3: k_gemm_q4_qkv_128x64 vs 3x separate ---\n");
        for (const Case& c : cases) {
            std::vector<uint32_t> qq, kq, vq; std::vector<float> qsf, ksf, vsf; std::vector<uint16_t> qsh, ksh, vsh;
            fill_q4(c.Mq, c.K, qq, qsf, qsh);
            fill_q4(c.Mk, c.K, kq, ksf, ksh);
            fill_q4(c.Mv, c.K, vq, vsf, vsh);
            std::vector<float> hx((size_t)c.N * c.K);
            for (auto& v : hx) v = rndf();

            uint32_t *dqq, *dkq, *dvq;
            float *dqsf, *dksf, *dvsf, *dx;
            uint16_t *dqsh, *dksh, *dvsh;
            float *drq, *drk, *drv, *dfq, *dfk, *dfv;
            CK(cudaMalloc(&dqq, qq.size() * 4));  CK(cudaMalloc(&dkq, kq.size() * 4));  CK(cudaMalloc(&dvq, vq.size() * 4));
            CK(cudaMalloc(&dqsf, qsf.size() * 4)); CK(cudaMalloc(&dksf, ksf.size() * 4)); CK(cudaMalloc(&dvsf, vsf.size() * 4));
            CK(cudaMalloc(&dqsh, qsh.size() * 2)); CK(cudaMalloc(&dksh, ksh.size() * 2)); CK(cudaMalloc(&dvsh, vsh.size() * 2));
            CK(cudaMalloc(&dx, hx.size() * 4));
            const size_t nq = (size_t)c.N * c.Mq, nk = (size_t)c.N * c.Mk, nv = (size_t)c.N * c.Mv;
            CK(cudaMalloc(&drq, nq * 4)); CK(cudaMalloc(&drk, nk * 4)); CK(cudaMalloc(&drv, nv * 4));
            CK(cudaMalloc(&dfq, nq * 4)); CK(cudaMalloc(&dfk, nk * 4)); CK(cudaMalloc(&dfv, nv * 4));
            CK(cudaMemcpy(dqq, qq.data(), qq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dkq, kq.data(), kq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dvq, vq.data(), vq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dqsf, qsf.data(), qsf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dksf, ksf.data(), ksf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dvsf, vsf.data(), vsf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dqsh, qsh.data(), qsh.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dksh, ksh.data(), ksh.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dvsh, vsh.data(), vsh.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

            std::vector<float> hrq(nq), hrk(nk), hrv(nv), hfq(nq), hfk(nk), hfv(nv);
            auto max_rel_pair = [](const std::vector<float>& ref, const std::vector<float>& got, bool& ok_fin) -> double {
                double ma = 0.0, mr = 1.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) { ok_fin = false; return 1e30; }
                    ma = std::max(ma, std::fabs((double)got[i] - (double)ref[i]));
                    mr = std::max(mr, std::fabs((double)ref[i]));
                }
                return ma / mr;
            };

            for (bool f16 : {false, true}) {
                CK(cudaMemset(dfq, 0xFF, nq * 4)); CK(cudaMemset(dfk, 0xFF, nk * 4)); CK(cudaMemset(dfv, 0xFF, nv * 4));
                if (f16) {
                    CK(mxw_cuda::gemm_q4_f32(dqq, dqsh, dx, drq, nullptr, c.Mq, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_f32(dkq, dksh, dx, drk, nullptr, c.Mk, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_f32(dvq, dvsh, dx, drv, nullptr, c.Mv, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_qkv_f32(dqq, dqsh, dkq, dksh, dvq, dvsh, dx, dfq, dfk, dfv, c.Mq, c.Mk, c.Mv, c.N, c.K, 0));
                } else {
                    CK(mxw_cuda::gemm_q4_f32(dqq, dqsf, dx, drq, nullptr, c.Mq, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_f32(dkq, dksf, dx, drk, nullptr, c.Mk, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_f32(dvq, dvsf, dx, drv, nullptr, c.Mv, c.N, c.K, 0));
                    CK(mxw_cuda::gemm_q4_qkv_f32(dqq, dqsf, dkq, dksf, dvq, dvsf, dx, dfq, dfk, dfv, c.Mq, c.Mk, c.Mv, c.N, c.K, 0));
                }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(hrq.data(), drq, nq * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hrk.data(), drk, nk * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hrv.data(), drv, nv * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hfq.data(), dfq, nq * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hfk.data(), dfk, nk * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hfv.data(), dfv, nv * 4, cudaMemcpyDeviceToHost));

                bool ok_fin = true;
                const double rq = max_rel_pair(hrq, hfq, ok_fin);
                const double rk = max_rel_pair(hrk, hfk, ok_fin);
                const double rv = max_rel_pair(hrv, hfv, ok_fin);
                const double max_rel = std::max({rq, rk, rv});
                const bool ok = ok_fin && (max_rel < 1e-5);
                if (c.bench) {
                    const int WARM = 5, ITERS = 20;
                    for (int i = 0; i < WARM; ++i) {
                        if (f16) {
                            CK(mxw_cuda::gemm_q4_f32(dqq, dqsh, dx, drq, nullptr, c.Mq, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dkq, dksh, dx, drk, nullptr, c.Mk, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dvq, dvsh, dx, drv, nullptr, c.Mv, c.N, c.K, 0));
                        } else {
                            CK(mxw_cuda::gemm_q4_f32(dqq, dqsf, dx, drq, nullptr, c.Mq, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dkq, dksf, dx, drk, nullptr, c.Mk, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dvq, dvsf, dx, drv, nullptr, c.Mv, c.N, c.K, 0));
                        }
                    }
                    CK(cudaEventRecord(e0));
                    for (int i = 0; i < ITERS; ++i) {
                        if (f16) {
                            CK(mxw_cuda::gemm_q4_f32(dqq, dqsh, dx, drq, nullptr, c.Mq, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dkq, dksh, dx, drk, nullptr, c.Mk, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dvq, dvsh, dx, drv, nullptr, c.Mv, c.N, c.K, 0));
                        } else {
                            CK(mxw_cuda::gemm_q4_f32(dqq, dqsf, dx, drq, nullptr, c.Mq, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dkq, dksf, dx, drk, nullptr, c.Mk, c.N, c.K, 0));
                            CK(mxw_cuda::gemm_q4_f32(dvq, dvsf, dx, drv, nullptr, c.Mv, c.N, c.K, 0));
                        }
                    }
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms_sep = 0.f; CK(cudaEventElapsedTime(&ms_sep, e0, e1)); ms_sep /= (float)ITERS;

                    for (int i = 0; i < WARM; ++i) {
                        if (f16) CK(mxw_cuda::gemm_q4_qkv_f32(dqq, dqsh, dkq, dksh, dvq, dvsh, dx, dfq, dfk, dfv, c.Mq, c.Mk, c.Mv, c.N, c.K, 0));
                        else     CK(mxw_cuda::gemm_q4_qkv_f32(dqq, dqsf, dkq, dksf, dvq, dvsf, dx, dfq, dfk, dfv, c.Mq, c.Mk, c.Mv, c.N, c.K, 0));
                    }
                    CK(cudaEventRecord(e0));
                    for (int i = 0; i < ITERS; ++i) {
                        if (f16) CK(mxw_cuda::gemm_q4_qkv_f32(dqq, dqsh, dkq, dksh, dvq, dvsh, dx, dfq, dfk, dfv, c.Mq, c.Mk, c.Mv, c.N, c.K, 0));
                        else     CK(mxw_cuda::gemm_q4_qkv_f32(dqq, dqsf, dkq, dksf, dvq, dvsf, dx, dfq, dfk, dfv, c.Mq, c.Mk, c.Mv, c.N, c.K, 0));
                    }
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms_fus = 0.f; CK(cudaEventElapsedTime(&ms_fus, e0, e1)); ms_fus /= (float)ITERS;
                    printf("  qkv    %-18s %-3s | rel=%.3e | sep=%.3f ms fus=%.3f ms (%.2fx) | %s\n",
                           c.name, f16 ? "f16" : "f32", max_rel, ms_sep, ms_fus, ms_sep / ms_fus, ok ? "OK" : "FAIL");
                } else {
                    printf("  qkv    %-18s %-3s | rel=%.3e | %s\n",
                           c.name, f16 ? "f16" : "f32", max_rel, ok ? "OK" : "FAIL");
                }
                if (!ok) ++local_fails;
            }
            cudaFree(dqq); cudaFree(dkq); cudaFree(dvq);
            cudaFree(dqsf); cudaFree(dksf); cudaFree(dvsf);
            cudaFree(dqsh); cudaFree(dksh); cudaFree(dvsh);
            cudaFree(dx); cudaFree(drq); cudaFree(drk); cudaFree(drv);
            cudaFree(dfq); cudaFree(dfk); cudaFree(dfv);
        }
    }

    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return local_fails;
}

// ===========================================================================================
// v3.0 Step 0: Isolated Speculative-Decoding Measurement Gate (B = 1 vs 2, 3, 4 on K620)
// ===========================================================================================
static int run_v30_specdec_gate(bool run_ab = false) {
    printf("\n=== v3.0 Step 0: Multi-Vector SpecDec Verification Gate (B=2,3,4 vs B=1) ===\n");
    int local_fails = 0;

    // 1) Spill & Occupancy Check
    const int max_spill = mxw_cuda::specdec_multi_max_spill_bytes();
    const bool spill_ok = (max_spill == 0);
    printf("  %-34s | max_spill=%d B | %s\n", "v3.0 multi-vec 0-spill check", max_spill, spill_ok ? "OK" : "FAIL");
    if (!spill_ok) ++local_fails;

    printf("\n  [attrs] kernel                B    K  | regs  static   dyn_smem  local  blk/SMM\n");
    struct AttrSpec { int kind; int K; };
    const AttrSpec attr_specs[] = {
        {0, 2048},
        {0, 7680},
        {1, 2048},
        {2, 2048},
    };
    for (const AttrSpec& sp : attr_specs) {
        for (int B = 2; B <= 4; ++B) {
            mxw_cuda::SpecDecKernelAttrs a{};
            if (!mxw_cuda::specdec_multi_kernel_attrs(sp.kind, B, sp.K, &a)) {
                printf("  [attrs] FAILED kind=%d B=%d K=%d\n", sp.kind, B, sp.K);
                ++local_fails;
                continue;
            }
            printf("  [attrs] %-20s %2d %4d  | %4d  %5zu B  %6zu B  %4zu B    %d\n",
                   a.name, a.B, sp.K, a.num_regs, a.static_smem, a.dyn_smem, a.local_bytes, a.blocks_per_smm);
            if (a.local_bytes != 0) ++local_fails;
        }
    }

    auto rel_err_vec = [](const std::vector<float>& got, const std::vector<float>& ref) -> double {
        double max_abs = 0.0, max_ref = 1.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 1e30;
            max_abs = std::max(max_abs, std::fabs((double)got[i] - (double)ref[i]));
            max_ref = std::max(max_ref, std::fabs((double)ref[i]));
        }
        return max_abs / max_ref;
    };

    // 2) Correctness: gemv_q4_multi (FP16 + FP32)
    printf("\n  --- Correctness: gemv_q4_multi & gateup_swiglu_multi (max_rel < 1e-5) ---\n");
    {
        struct GemvCase { const char* name; int M; int K; bool f16; };
        const GemvCase cases[] = {
            {"gemv_q4_m f16 2048x2048", 2048, 2048, true},
            {"gemv_q4_m f16 2048x7680", 2048, 7680, true},
            {"gemv_q4_m f16  777x2176",  777, 2176, true},
            {"gemv_q4_m f32  777x2176",  777, 2176, false},
        };
        for (const GemvCase& tc : cases) {
            const int bpr = tc.K / 32;
            const size_t nb = (size_t)tc.M * bpr;
            const size_t qbytes = nb * 16;
            std::vector<uint8_t> hq(qbytes);
            std::vector<float> hsf(nb), hx((size_t)4 * tc.K);
            std::vector<uint16_t> hsh(nb);
            for (size_t i = 0; i < qbytes; i += 4) {
                uint32_t v = rnd() ^ (rnd() << 16);
                std::memcpy(&hq[i], &v, 4);
            }
            for (size_t i = 0; i < nb; ++i) {
                hsf[i] = 0.002f + 0.01f * (float)(rnd() & 0xFFFFu) / 65536.0f;
                hsh[i] = f32_to_f16_bits(hsf[i]);
            }
            for (auto& v : hx) v = rndf();

            uint32_t* dq = nullptr;
            float *dsf = nullptr, *dx = nullptr, *dy_ref = nullptr, *dy_got = nullptr;
            uint16_t* dsh = nullptr;
            CK(cudaMalloc(&dq, qbytes));
            CK(cudaMalloc(&dsf, nb * sizeof(float)));
            CK(cudaMalloc(&dsh, nb * sizeof(uint16_t)));
            CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
            CK(cudaMalloc(&dy_ref, (size_t)4 * tc.M * sizeof(float)));
            CK(cudaMalloc(&dy_got, (size_t)4 * tc.M * sizeof(float)));
            CK(cudaMemcpy(dq, hq.data(), qbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsf, hsf.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsh, hsh.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

            for (int B = 2; B <= 4; ++B) {
                CK(cudaMemset(dy_ref, 0xFF, (size_t)B * tc.M * sizeof(float)));
                CK(cudaMemset(dy_got, 0xFF, (size_t)B * tc.M * sizeof(float)));
                for (int v = 0; v < B; ++v) {
                    if (tc.f16)
                        CK(mxw_cuda::gemv_q4_f32(dq, dsh, dx + (size_t)v * tc.K, dy_ref + (size_t)v * tc.M, tc.M, tc.K, 0, 2));
                    else
                        CK(mxw_cuda::gemv_q4_f32(dq, dsf, dx + (size_t)v * tc.K, dy_ref + (size_t)v * tc.M, tc.M, tc.K, 0, 2));
                }
                if (tc.f16)
                    CK(mxw_cuda::gemv_q4_multi_f32(dq, dsh, dx, dy_got, tc.M, tc.K, B, 0));
                else
                    CK(mxw_cuda::gemv_q4_multi_f32(dq, dsf, dx, dy_got, tc.M, tc.K, B, 0));
                CK(cudaDeviceSynchronize());

                std::vector<float> href((size_t)B * tc.M), hgot((size_t)B * tc.M);
                CK(cudaMemcpy(href.data(), dy_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hgot.data(), dy_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
                const double rel = rel_err_vec(hgot, href);
                const bool ok = (rel < 1e-5);
                printf("  %-26s B=%d | max_rel=%.3e | %s\n", tc.name, B, rel, ok ? "OK" : "FAIL");
                if (!ok) ++local_fails;
            }
            cudaFree(dq); cudaFree(dsf); cudaFree(dsh); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_got);
        }
    }

    // 2b) Correctness: gateup_swiglu_multi (FP16 + FP32)
    {
        struct GuCase { const char* name; int M; int K; bool f16; };
        const GuCase cases[] = {
            {"gateup_m f16 7680x2048", 7680, 2048, true},
            {"gateup_m f16  777x128",   777,  128, true},
            {"gateup_m f32  777x128",   777,  128, false},
        };
        for (const GuCase& tc : cases) {
            const int bpr = tc.K / 32;
            const size_t nb = (size_t)tc.M * bpr;
            const size_t qbytes = nb * 16;
            std::vector<uint8_t> hgq(qbytes), huq(qbytes);
            std::vector<float> hgsf(nb), husf(nb), hx((size_t)4 * tc.K);
            std::vector<uint16_t> hgsh(nb), hush(nb);
            for (size_t i = 0; i < qbytes; i += 4) {
                uint32_t v0 = rnd() ^ (rnd() << 16);
                uint32_t v1 = rnd() ^ (rnd() << 16);
                std::memcpy(&hgq[i], &v0, 4);
                std::memcpy(&huq[i], &v1, 4);
            }
            for (size_t i = 0; i < nb; ++i) {
                hgsf[i] = 0.002f + 0.008f * (float)(rnd() & 0xFFFFu) / 65536.0f;
                husf[i] = 0.002f + 0.008f * (float)(rnd() & 0xFFFFu) / 65536.0f;
                hgsh[i] = f32_to_f16_bits(hgsf[i]);
                hush[i] = f32_to_f16_bits(husf[i]);
            }
            for (auto& v : hx) v = rndf();

            uint32_t *dgq = nullptr, *duq = nullptr;
            float *dgsf = nullptr, *dusf = nullptr, *dx = nullptr, *do_ref = nullptr, *do_got = nullptr;
            uint16_t *dgsh = nullptr, *dush = nullptr;
            CK(cudaMalloc(&dgq, qbytes)); CK(cudaMalloc(&duq, qbytes));
            CK(cudaMalloc(&dgsf, nb * sizeof(float))); CK(cudaMalloc(&dusf, nb * sizeof(float)));
            CK(cudaMalloc(&dgsh, nb * sizeof(uint16_t))); CK(cudaMalloc(&dush, nb * sizeof(uint16_t)));
            CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
            CK(cudaMalloc(&do_ref, (size_t)4 * tc.M * sizeof(float)));
            CK(cudaMalloc(&do_got, (size_t)4 * tc.M * sizeof(float)));
            CK(cudaMemcpy(dgq, hgq.data(), qbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(duq, huq.data(), qbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgsf, hgsf.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dusf, husf.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgsh, hgsh.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dush, hush.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

            for (int B = 2; B <= 4; ++B) {
                CK(cudaMemset(do_ref, 0xFF, (size_t)B * tc.M * sizeof(float)));
                CK(cudaMemset(do_got, 0xFF, (size_t)B * tc.M * sizeof(float)));
                for (int v = 0; v < B; ++v) {
                    if (tc.f16)
                        CK(mxw_cuda::gateup_swiglu_q4(dgq, dgsh, duq, dush, dx + (size_t)v * tc.K, nullptr,
                                                      do_ref + (size_t)v * tc.M, tc.M, tc.K, 1e-5f, 0));
                    else
                        CK(mxw_cuda::gateup_swiglu_q4(dgq, dgsf, duq, dusf, dx + (size_t)v * tc.K, nullptr,
                                                      do_ref + (size_t)v * tc.M, tc.M, tc.K, 1e-5f, 0));
                }
                if (tc.f16)
                    CK(mxw_cuda::gateup_swiglu_q4_multi(dgq, dgsh, duq, dush, dx, do_got, tc.M, tc.K, B, 0));
                else
                    CK(mxw_cuda::gateup_swiglu_q4_multi(dgq, dgsf, duq, dusf, dx, do_got, tc.M, tc.K, B, 0));
                CK(cudaDeviceSynchronize());

                std::vector<float> href((size_t)B * tc.M), hgot((size_t)B * tc.M);
                CK(cudaMemcpy(href.data(), do_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hgot.data(), do_got, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
                const double rel = rel_err_vec(hgot, href);
                const bool ok = (rel < 1e-5);
                printf("  %-26s B=%d | max_rel=%.3e | %s\n", tc.name, B, rel, ok ? "OK" : "FAIL");
                if (!ok) ++local_fails;
            }
            cudaFree(dgq); cudaFree(duq); cudaFree(dgsf); cudaFree(dusf);
            cudaFree(dgsh); cudaFree(dush); cudaFree(dx); cudaFree(do_ref); cudaFree(do_got);
        }
    }

    // 3) Benchmarks & lm_head Stage-1 correctness (LFM3-1.7B exact shapes)
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    double t_gateup[5]  = {0}; // index 1..4
    double t_down[5]    = {0};
    double t_convin[5]  = {0};
    double t_convout[5] = {0};
    double t_qkv[5]     = {0};
    double t_lmhead[5]  = {0};

    auto bench_gemv_shape = [&](const char* label, int M, int K, int copies, double (&out_ms)[5]) {
        const int bpr = K / 32;
        const size_t nb = (size_t)M * bpr;
        const size_t qbytes = nb * 16;
        std::vector<uint8_t> hq(qbytes);
        std::vector<uint16_t> hsh(nb);
        std::vector<float> hx((size_t)4 * K);
        for (size_t i = 0; i < qbytes; i += 4) { uint32_t v = rnd() ^ (rnd() << 16); std::memcpy(&hq[i], &v, 4); }
        for (size_t i = 0; i < nb; ++i) hsh[i] = f32_to_f16_bits(0.002f + 0.008f * (float)(rnd() & 0xFFFFu) / 65536.0f);
        for (auto& v : hx) v = rndf();

        std::vector<uint32_t*> dq(copies);
        std::vector<uint16_t*> ds(copies);
        for (int c = 0; c < copies; ++c) {
            CK(cudaMalloc(&dq[c], qbytes));
            CK(cudaMalloc(&ds[c], nb * sizeof(uint16_t)));
            CK(cudaMemcpy(dq[c], hq.data(), qbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds[c], hsh.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        float *dx = nullptr, *dy = nullptr;
        CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CK(cudaMalloc(&dy, (size_t)4 * M * sizeof(float)));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int WARM = std::max(6, copies);
        const int ITERS = std::max(20, copies * 2);

        for (int B = 1; B <= 4; ++B) {
            auto run_one = [&](int c) {
                if (B == 1)
                    CK(mxw_cuda::gemv_q4_f32(dq[c], ds[c], dx, dy, M, K, 0, 2));
                else
                    CK(mxw_cuda::gemv_q4_multi_f32(dq[c], ds[c], dx, dy, M, K, B, 0));
            };
            for (int i = 0; i < WARM; ++i) run_one(i % copies);
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int i = 0; i < ITERS; ++i) run_one(i % copies);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
            out_ms[B] = (double)ms / (double)ITERS;
        }

        if (run_ab) {
            printf("  [AB %s %dx%d] ", label, M, K);
            const int ksegs[] = {1024, 1920, 2048};
            for (int B = 3; B <= 4; ++B) {
                for (int ks : ksegs) {
                    if ((size_t)B * (size_t)ks * 4u > 32768u || ks > K) continue;
                    auto run_ks = [&](int c) {
                        CK(mxw_cuda::gemv_q4_multi_f32(dq[c], ds[c], dx, dy, M, K, B, 0, ks));
                    };
                    for (int i = 0; i < WARM; ++i) run_ks(i % copies);
                    CK(cudaDeviceSynchronize());
                    CK(cudaEventRecord(e0));
                    for (int i = 0; i < ITERS; ++i) run_ks(i % copies);
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
                    printf("B%d/k%d=%.3fms ", B, ks, ms / ITERS);
                }
            }
            printf("\n");
        }

        for (int c = 0; c < copies; ++c) { cudaFree(dq[c]); cudaFree(ds[c]); }
        cudaFree(dx); cudaFree(dy);
    };

    auto bench_gateup_shape = [&](int M, int K, int copies, double (&out_ms)[5]) {
        const int bpr = K / 32;
        const size_t nb = (size_t)M * bpr;
        const size_t qbytes = nb * 16;
        std::vector<uint8_t> hgq(qbytes), huq(qbytes);
        std::vector<uint16_t> hgsh(nb), hush(nb);
        std::vector<float> hx((size_t)4 * K);
        for (size_t i = 0; i < qbytes; i += 4) {
            uint32_t v0 = rnd() ^ (rnd() << 16);
            uint32_t v1 = rnd() ^ (rnd() << 16);
            std::memcpy(&hgq[i], &v0, 4);
            std::memcpy(&huq[i], &v1, 4);
        }
        for (size_t i = 0; i < nb; ++i) {
            hgsh[i] = f32_to_f16_bits(0.002f + 0.008f * (float)(rnd() & 0xFFFFu) / 65536.0f);
            hush[i] = f32_to_f16_bits(0.002f + 0.008f * (float)(rnd() & 0xFFFFu) / 65536.0f);
        }
        for (auto& v : hx) v = rndf();

        std::vector<uint32_t*> dgq(copies), duq(copies);
        std::vector<uint16_t*> dgs(copies), dus(copies);
        for (int c = 0; c < copies; ++c) {
            CK(cudaMalloc(&dgq[c], qbytes)); CK(cudaMalloc(&duq[c], qbytes));
            CK(cudaMalloc(&dgs[c], nb * sizeof(uint16_t))); CK(cudaMalloc(&dus[c], nb * sizeof(uint16_t)));
            CK(cudaMemcpy(dgq[c], hgq.data(), qbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(duq[c], huq.data(), qbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgs[c], hgsh.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dus[c], hush.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        float *dx = nullptr, *dout = nullptr;
        CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CK(cudaMalloc(&dout, (size_t)4 * M * sizeof(float)));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int WARM = std::max(6, copies);
        const int ITERS = std::max(20, copies * 2);
        for (int B = 1; B <= 4; ++B) {
            auto run_one = [&](int c) {
                if (B == 1)
                    CK(mxw_cuda::gateup_swiglu_q4(dgq[c], dgs[c], duq[c], dus[c], dx, nullptr, dout, M, K, 1e-5f, 0));
                else
                    CK(mxw_cuda::gateup_swiglu_q4_multi(dgq[c], dgs[c], duq[c], dus[c], dx, dout, M, K, B, 0));
            };
            for (int i = 0; i < WARM; ++i) run_one(i % copies);
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int i = 0; i < ITERS; ++i) run_one(i % copies);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
            out_ms[B] = (double)ms / (double)ITERS;
        }
        for (int c = 0; c < copies; ++c) { cudaFree(dgq[c]); cudaFree(duq[c]); cudaFree(dgs[c]); cudaFree(dus[c]); }
        cudaFree(dx); cudaFree(dout);
    };

    printf("\n  --- Benchmarks: LFM3-1.7B Q4_S_F16 Shapes ---\n");
    bench_gateup_shape(7680, 2048,  3, t_gateup);
    bench_gemv_shape("down_proj", 2048, 7680,  8, t_down);
    bench_gemv_shape("conv_in",   6144, 2048, 10, t_convin);
    bench_gemv_shape("conv_out",  2048, 2048, 16, t_convout);
    bench_gemv_shape("qkv",       3072, 2048, 16, t_qkv);

    // lm_head Stage-1 correctness + benchmark (M=128000, K=2048)
    printf("\n  --- Correctness & Benchmark: lmhead_planar_s1_multi (128000x2048) ---\n");
    {
        const int M = 128000, K = 2048, nb_row = K / 32;
        const size_t nb = (size_t)M * nb_row;
        const size_t plane_bytes = nb * 16;
        std::vector<uint8_t> h_hi(plane_bytes);
        std::vector<uint16_t> h_sc(nb);
        std::vector<float> h_xn((size_t)4 * K);
        for (size_t i = 0; i < plane_bytes; i += 4) {
            uint32_t v = rnd() ^ (rnd() << 16);
            std::memcpy(&h_hi[i], &v, 4);
        }
        for (size_t i = 0; i < nb; ++i) h_sc[i] = f32_to_f16_bits(0.003f + 0.008f * (float)(rnd() & 0xFFFFu) / 65536.0f);
        for (auto& v : h_xn) v = rndf();

        // Inject distinct sharp peaked top-64 vocabulary rows for each of the 4 tokens
        for (int v = 0; v < 4; ++v) {
            const float* xv = &h_xn[(size_t)v * K];
            for (int k = 0; k < 64; ++k) {
                const int row = (v * 31991 + k * 499 + 17) % M;
                const uint16_t sc_bits = f32_to_f16_bits(0.022f - 0.0002f * (float)k);
                for (int b = 0; b < nb_row; ++b) h_sc[(size_t)row * nb_row + b] = sc_bits;
                uint32_t* rw = reinterpret_cast<uint32_t*>(h_hi.data() + (size_t)row * nb_row * 16);
                for (int w = 0; w < nb_row * 4; ++w) {
                    uint32_t hw = 0u;
                    for (int j = 0; j < 8; ++j) {
                        int qv = (int)std::lrint(xv[w * 8 + j] * 90.0f) + 128;
                        qv = std::max(0, std::min(255, qv));
                        hw |= ((uint32_t)(qv >> 4) & 0xFu) << (j * 4);
                    }
                    rw[w] = hw;
                }
            }
        }

        const int scratch_s1 = mxw_cuda::lmhead_scratch_elems(M);
        const int cand_n = mxw_cuda::kLmHeadPlanarCands;
        uint8_t* d_hi = nullptr;
        uint16_t* d_sc = nullptr;
        float *d_xn = nullptr, *d_log_ref = nullptr, *d_log_got = nullptr;
        float *d_cv_ref = nullptr, *d_cv_got = nullptr;
        int *d_ci_ref = nullptr, *d_ci_got = nullptr;
        CK(cudaMalloc(&d_hi, plane_bytes));
        CK(cudaMalloc(&d_sc, nb * sizeof(uint16_t)));
        CK(cudaMalloc(&d_xn, h_xn.size() * sizeof(float)));
        CK(cudaMalloc(&d_log_ref, (size_t)4 * M * sizeof(float)));
        CK(cudaMalloc(&d_log_got, (size_t)4 * M * sizeof(float)));
        CK(cudaMalloc(&d_cv_ref, (size_t)4 * scratch_s1 * sizeof(float)));
        CK(cudaMalloc(&d_ci_ref, (size_t)4 * scratch_s1 * sizeof(int)));
        CK(cudaMalloc(&d_cv_got, (size_t)4 * cand_n * sizeof(float)));
        CK(cudaMalloc(&d_ci_got, (size_t)4 * cand_n * sizeof(int)));
        CK(cudaMemcpy(d_hi, h_hi.data(), plane_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc, h_sc.data(), nb * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Reference B=1 outputs for all 4 tokens
        std::vector<float> ref_log((size_t)4 * M);
        std::vector<int> ref_ci((size_t)4 * scratch_s1);
        for (int v = 0; v < 4; ++v) {
            CK(mxw_cuda::lmhead_planar_s1_multi(d_hi, d_sc, d_xn + (size_t)v * K,
                                                d_log_ref + (size_t)v * M,
                                                d_cv_ref + (size_t)v * scratch_s1,
                                                d_ci_ref + (size_t)v * scratch_s1, M, K, 1, 0));
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(ref_log.data(), d_log_ref, ref_log.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ref_ci.data(), d_ci_ref, ref_ci.size() * sizeof(int), cudaMemcpyDeviceToHost));

        // Precompute global top-16 rows per token from reference logits
        std::vector<std::vector<int>> ref_top16(4, std::vector<int>(16));
        for (int v = 0; v < 4; ++v) {
            const float* lv = ref_log.data() + (size_t)v * M;
            std::vector<int> ord(M);
            for (int i = 0; i < M; ++i) ord[i] = i;
            std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(),
                              [&](int a, int b) { return lv[a] > lv[b]; });
            for (int k = 0; k < 16; ++k) ref_top16[v][k] = ord[k];
        }

        // Verify B=2,3,4
        for (int B = 2; B <= 4; ++B) {
            CK(cudaMemset(d_log_got, 0xFF, (size_t)B * M * sizeof(float)));
            CK(cudaMemset(d_ci_got, 0xFF, (size_t)B * cand_n * sizeof(int)));
            CK(mxw_cuda::lmhead_planar_s1_multi(d_hi, d_sc, d_xn, d_log_got, d_cv_got, d_ci_got, M, K, B, 0));
            CK(cudaDeviceSynchronize());

            std::vector<float> got_log((size_t)B * M);
            std::vector<int> got_ci((size_t)B * cand_n);
            CK(cudaMemcpy(got_log.data(), d_log_got, got_log.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_ci.data(), d_ci_got, got_ci.size() * sizeof(int), cudaMemcpyDeviceToHost));

            double max_rel = 0.0;
            int global_hits = 0, global_total = B * 16;
            size_t blk_hits = 0, blk_total = (size_t)B * cand_n;
            for (int v = 0; v < B; ++v) {
                double mabs = 0.0, mref = 1.0;
                const float* rl = ref_log.data() + (size_t)v * M;
                const float* gl = got_log.data() + (size_t)v * M;
                for (int i = 0; i < M; ++i) {
                    mabs = std::max(mabs, std::fabs((double)gl[i] - (double)rl[i]));
                    mref = std::max(mref, std::fabs((double)rl[i]));
                }
                max_rel = std::max(max_rel, mabs / mref);

                std::unordered_set<int> cand_set(got_ci.data() + (size_t)v * cand_n,
                                                 got_ci.data() + (size_t)(v + 1) * cand_n);
                for (int r : ref_top16[v]) if (cand_set.count(r)) ++global_hits;

                for (int blk = 0; blk < mxw_cuda::kLmHeadPlanarBlocks; ++blk) {
                    std::unordered_set<int> bs;
                    const int* rbi = ref_ci.data() + (size_t)v * scratch_s1 + blk * mxw_cuda::kLmHeadPlanarTopM;
                    const int* gbi = got_ci.data() + (size_t)v * cand_n     + blk * mxw_cuda::kLmHeadPlanarTopM;
                    for (int k = 0; k < mxw_cuda::kLmHeadPlanarTopM; ++k) bs.insert(rbi[k]);
                    for (int k = 0; k < mxw_cuda::kLmHeadPlanarTopM; ++k) if (bs.count(gbi[k])) ++blk_hits;
                }
            }
            const double blk_ovlp = 100.0 * (double)blk_hits / (double)blk_total;
            const bool ok = (max_rel < 1e-2) && (global_hits == global_total);
            printf("  lmhead_s1_multi B=%d | max_rel=%.3e | top16_recall=%d/%d | blk_ovlp=%.2f%% | %s\n",
                   B, max_rel, global_hits, global_total, blk_ovlp, ok ? "OK" : "FAIL");
            if (!ok) ++local_fails;
        }

        // Timing B=1..4 (write_coarse=true and write_coarse=false)
        const int WARM = 6, ITERS = 20;
        double t_lmhead_nc[5] = {0, 0, 0, 0, 0};
        for (int B = 1; B <= 4; ++B) {
            for (int i = 0; i < WARM; ++i)
                CK(mxw_cuda::lmhead_planar_s1_multi(d_hi, d_sc, d_xn, d_log_got, d_cv_got,
                                                    B == 1 ? d_ci_ref : d_ci_got, M, K, B, 0, nullptr, true));
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int i = 0; i < ITERS; ++i)
                CK(mxw_cuda::lmhead_planar_s1_multi(d_hi, d_sc, d_xn, d_log_got, d_cv_got,
                                                    B == 1 ? d_ci_ref : d_ci_got, M, K, B, 0, nullptr, true));
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
            t_lmhead[B] = (double)ms / (double)ITERS;

            if (B >= 2) {
                for (int i = 0; i < WARM; ++i)
                    CK(mxw_cuda::lmhead_planar_s1_multi(d_hi, d_sc, d_xn, nullptr, d_cv_got,
                                                        d_ci_got, M, K, B, 0, nullptr, false));
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0));
                for (int i = 0; i < ITERS; ++i)
                    CK(mxw_cuda::lmhead_planar_s1_multi(d_hi, d_sc, d_xn, nullptr, d_cv_got,
                                                        d_ci_got, M, K, B, 0, nullptr, false));
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
                t_lmhead_nc[B] = (double)ms / (double)ITERS;
            }
        }
        printf("  lmhead_s1_multi WRITE_COARSE=false | B=2: %.3f ms | B=3: %.3f ms | B=4: %.3f ms\n",
               t_lmhead_nc[2], t_lmhead_nc[3], t_lmhead_nc[4]);

        cudaFree(d_hi); cudaFree(d_sc); cudaFree(d_xn);
        cudaFree(d_log_ref); cudaFree(d_log_got);
        cudaFree(d_cv_ref); cudaFree(d_ci_ref); cudaFree(d_cv_got); cudaFree(d_ci_got);
    }

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));

    // 4) Summary Table & Automatic LFM3-1.7B Projection
    auto fmt_b4 = [](int kind, int K, char* buf, size_t n) {
        mxw_cuda::SpecDecKernelAttrs a{};
        if (mxw_cuda::specdec_multi_kernel_attrs(kind, 4, K, &a))
            std::snprintf(buf, n, "%dr / %zuB / %d", a.num_regs, a.local_bytes, a.blocks_per_smm);
        else
            std::snprintf(buf, n, "n/a");
    };
    char b4_gu[32], b4_dn[32], b4_ci[32], b4_co[32], b4_qk[32], b4_lm[32];
    fmt_b4(1, 2048, b4_gu, sizeof(b4_gu));
    fmt_b4(0, 7680, b4_dn, sizeof(b4_dn));
    fmt_b4(0, 2048, b4_ci, sizeof(b4_ci));
    fmt_b4(0, 2048, b4_co, sizeof(b4_co));
    fmt_b4(0, 2048, b4_qk, sizeof(b4_qk));
    fmt_b4(2, 2048, b4_lm, sizeof(b4_lm));

    printf("\n=== v3.0 Step 0 Summary Table (per-call ms, B=4 Regs/Spill/Blk-per-SMM) ===\n");
    printf("  %-22s %4s | %7s | %7s | %7s | %7s | %s\n", "Shape", "xL", "B=1 ms", "B=2 ms", "B=3 ms", "B=4 ms", "B=4 regs/spill/blk");
    printf("  %-22s %4d | %7.3f | %7.3f | %7.3f | %7.3f | %s\n", "gateup 7680x2048",  24, t_gateup[1],  t_gateup[2],  t_gateup[3],  t_gateup[4],  b4_gu);
    printf("  %-22s %4d | %7.3f | %7.3f | %7.3f | %7.3f | %s\n", "down_proj 2048x7680", 24, t_down[1],    t_down[2],    t_down[3],    t_down[4],    b4_dn);
    printf("  %-22s %4d | %7.3f | %7.3f | %7.3f | %7.3f | %s\n", "conv_in 6144x2048",   13, t_convin[1],  t_convin[2],  t_convin[3],  t_convin[4],  b4_ci);
    printf("  %-22s %4d | %7.3f | %7.3f | %7.3f | %7.3f | %s\n", "conv_out/o 2048x2048",24, t_convout[1], t_convout[2], t_convout[3], t_convout[4], b4_co);
    printf("  %-22s %4d | %7.3f | %7.3f | %7.3f | %7.3f | %s\n", "qkv 3072x2048",       11, t_qkv[1],     t_qkv[2],     t_qkv[3],     t_qkv[4],     b4_qk);
    printf("  %-22s %4d | %7.3f | %7.3f | %7.3f | %7.3f | %s\n", "lm_head s1 128kx2048", 1, t_lmhead[1],  t_lmhead[2],  t_lmhead[3],  t_lmhead[4],  b4_lm);

    printf("\n=== v3.0 Step 0 LFM3-1.7B Projection (Overhead = +2.50 ms) ===\n");
    printf("  B | T_weights  | T_verify   | ratio  | BE PromptLookup | BE DSpark (+17ms / 39.78)\n");
    double tv[5] = {0};
    for (int B = 1; B <= 4; ++B) {
        const double tw = 24.0 * t_gateup[B] + 24.0 * t_down[B] + 13.0 * t_convin[B] +
                          24.0 * t_convout[B] + 11.0 * t_qkv[B] + 1.0 * t_lmhead[B];
        tv[B] = tw + 2.5;
        const double ratio = tv[B] / tv[1];
        const double be_dspark = (tv[B] + 17.0) / 39.78;
        printf("  %d | %7.2f ms | %7.2f ms | %.3fx | %6.2f tok/pass | %6.2f tok/pass\n",
               B, tw, tv[B], ratio, ratio, be_dspark);
    }
    const bool go = (tv[4] <= 55.0) && (max_spill == 0);
    printf("\n  GATE (T_verify(4) <= 55.0 ms && 0 B spill): T_verify(4) = %.2f ms -> %s\n",
           tv[4], go ? "GO" : "NO-GO");
    return local_fails;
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
    if (argc > 1 && (std::strcmp(argv[1], "--v30-gate") == 0 || std::strcmp(argv[1], "--v30-ab") == 0)) {
        const bool ab = (std::strcmp(argv[1], "--v30-ab") == 0);
        const int fails = run_v30_specdec_gate(ab);
        printf("RESULT: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
        return fails ? 1 : 0;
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

    fails += run_attention_i8_equivalence();
    fails += run_penalty_tests();
    fails += run_sampler_tests();

    printf("\n=== Phase 2A: LFM3 Kernel Attributes (sm_50 regs / spill) ===\n");
    mxw_cuda::lfm3_print_attrs();
    fails += run_lfm3_short_conv_tests();
    fails += run_lfm3_rmsnorm_add_residual_tests();
    fails += run_lfm3_sandwich_next_norm_tests();
    fails += run_fused_q4_decode_tests();
    fails += run_lfm3_qk_norm_rope_tests();
    fails += run_lfm3_gqa4_swa_attention_tests();
    fails += run_lfm3_attn_gate_mul_tests();
    fails += run_v23_gqa4_gate_fusion_tests();
    fails += run_v23_prefill_gemm_tests();
    fails += run_q8_planar_lmhead_tests();
    fails += run_v30_specdec_gate();

    printf("\nTolerance: max|d| / max(1, max|ref|) < 1e-4 ; gate >= %.1f GB/s (%.0f%% of %.1f)\n", GATE_GBS, 100 * GATE_GBS / BASELINE_GBS, BASELINE_GBS);
    printf("RESULT: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
