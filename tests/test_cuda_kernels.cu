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
    CK(cudaMalloc(&d_logits, (size_t)V * sizeof(float)));
    CK(cudaMalloc(&d_out, sizeof(int)));

    // 1) Top-K boundary + determinism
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
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 20, 1.0f, 12345ull, (uint64_t)c, d_out, 0));
        int tok = -1;
        CK(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (top20_set.find(tok) == top20_set.end()) topk_ok = false;
        if (c < 16) first_run[c] = tok;
    }
    bool det_ok = true;
    for (int c = 0; c < 16; ++c) {
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 20, 1.0f, 12345ull, (uint64_t)c, d_out, 0));
        int tok = -1;
        CK(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (tok != first_run[c]) det_ok = false;
    }
    printf("  %-26s | %s\n", "top-k=20 bounds", topk_ok ? "OK" : "FAIL");
    printf("  %-26s | %s\n", "seed determinism", det_ok ? "OK" : "FAIL");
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
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 20, 0.75f, 999ull, (uint64_t)c, d_out, 0));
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
        CK(mxw_cuda::sample_logits(d_logits, V, 1.0f, 0, 0.75f, 777ull, (uint64_t)c, d_out, 0));
        int tok = -1;
        CK(cudaMemcpy(&tok, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (tok != 10 && tok != 50000) ++fb_other;
    }
    const bool fb_ok = (fb_other == 0);
    printf("  %-26s | other=%d | %s\n", "top-k=0 top-p=0.75 fb", fb_other, fb_ok ? "OK" : "FAIL");
    if (!fb_ok) ++local_fails;

    // 4) temp=0 invalid guard in sample_logits + greedy argmax_logits
    const cudaError_t t0_err = mxw_cuda::sample_logits(d_logits, V, 0.0f, 20, 0.95f, 42ull, 0ull, d_out, 0);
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
        CK(mxw_cuda::sample_logits(d_logits, V, 0.6f, 20, 0.95f, 42ull, (uint64_t)i, d_out, 0));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int ITERS = 100;
    CK(cudaEventRecord(e0));
    for (int i = 0; i < ITERS; ++i)
        CK(mxw_cuda::sample_logits(d_logits, V, 0.6f, 20, 0.95f, 42ull, (uint64_t)i, d_out, 0));
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("  %-26s | %.3f ms/call (V=%d, top_k=20, top_p=0.95)\n",
           "sample_logits latency", ms / ITERS, V);
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));

    cudaFree(d_logits); cudaFree(d_out);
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

    printf("\nTolerance: max|d| / max(1, max|ref|) < 1e-4 ; gate >= %.1f GB/s (%.0f%% of %.1f)\n", GATE_GBS, 100 * GATE_GBS / BASELINE_GBS, BASELINE_GBS);
    printf("RESULT: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
