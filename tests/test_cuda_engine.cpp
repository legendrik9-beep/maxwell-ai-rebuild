// Phase 5A verification: CUDA engine (INT8 KV + FP32 KV regression, Split-K GQA 2:1, 4k stability)
// vs CPU reference on artifacts/qwen3-0.6b.mxw (and optional --no-cpu mode for qwen3-1.7b.mxw).
#include "engine.h"
#include "tokenizer.h"
#include "../src/cuda/kernels.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static size_t vram_used() { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return t - f; }
static long smi_used_mib() {
    FILE* p = popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", "r");
    long v = -1; if (p) { if (fscanf(p, "%ld", &v) != 1) v = -1; pclose(p); } return v;
}
static uint32_t argmax(const std::vector<float>& v) { return (uint32_t)(std::max_element(v.begin(), v.end()) - v.begin()); }

#define TCK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

// ---- F6 isolated bench: lm_head via F6 kernel vs plain gemv_q8 (B1 reference: 25.7 GB/s) ----
static bool bench_f6() {
    using namespace mxw_cuda;
    const int M = 151936, K = 1024, nb = K / 32;
    const size_t qb = (size_t)M * K, sb = (size_t)M * nb * 4;
    std::vector<int8_t> hq(qb); std::vector<float> hs((size_t)M * nb), hx(K), hw(K, 1.f);
    srand(1);
    for (auto& v : hq) v = (int8_t)(rand() % 255 - 127);
    for (auto& v : hs) v = 0.01f * (1 + rand() % 100) / 100.f;
    for (auto& v : hx) v = (rand() % 2000 - 1000) / 500.f;
    int8_t* dq; float *ds, *dx, *dw, *dxn, *dxn2, *dy, *dl, *dbv; int* dbi; int* dam;
    TCK(cudaMalloc(&dq, qb)); TCK(cudaMalloc(&ds, sb)); TCK(cudaMalloc(&dx, K * 4)); TCK(cudaMalloc(&dw, K * 4));
    TCK(cudaMalloc(&dxn, K * 4)); TCK(cudaMalloc(&dxn2, K * 4));
    TCK(cudaMalloc(&dy, (size_t)M * 4)); TCK(cudaMalloc(&dl, (size_t)M * 4));
    const int nblk = lmhead_num_blocks(M);
    TCK(cudaMalloc(&dbv, nblk * 4)); TCK(cudaMalloc(&dbi, nblk * 4)); TCK(cudaMalloc(&dam, 4));
    TCK(cudaMemcpy(dq, hq.data(), qb, cudaMemcpyHostToDevice)); TCK(cudaMemcpy(ds, hs.data(), sb, cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(dx, hx.data(), K * 4, cudaMemcpyHostToDevice)); TCK(cudaMemcpy(dw, hw.data(), K * 4, cudaMemcpyHostToDevice));
    // pre-normalised x for the plain kernel (weight = 1)
    double ss = 0; for (float v : hx) ss += (double)v * v;
    const float inv = 1.f / std::sqrt((float)(ss / K) + 1e-6f);
    for (auto& v : hx) v *= inv;
    TCK(cudaMemcpy(dxn, hx.data(), K * 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b; TCK(cudaEventCreate(&a)); TCK(cudaEventCreate(&b));
    const double bytes = (double)qb + (double)sb;
    auto time = [&](auto fn) {
        for (int i = 0; i < 20; ++i) fn();
        TCK(cudaEventRecord(a)); const int N = 200;
        for (int i = 0; i < N; ++i) fn();
        TCK(cudaEventRecord(b)); TCK(cudaEventSynchronize(b));
        float ms; TCK(cudaEventElapsedTime(&ms, a, b)); return ms / N;
    };
    TCK(final_rms_norm(dx, dw, dxn2, K, 1e-6f, 0));
    float t_plain = time([&] { TCK(gemv_q8_f32(dq, ds, dxn, dy, M, K, 0, 2)); });
    float t_f6 = time([&] { TCK(final_rms_norm(dx, dw, dxn2, K, 1e-6f, 0)); TCK(lmhead_fused(2, dq, ds, dxn2, dl, dbv, dbi, M, K, 0)); TCK(argmax_final(dbv, dbi, nblk, dam, 0)); });
    float t_f6k = time([&] { TCK(lmhead_fused(2, dq, ds, dxn2, dl, dbv, dbi, M, K, 0)); });
    std::vector<float> y(M), l(M); TCK(cudaMemcpy(y.data(), dy, M * 4, cudaMemcpyDeviceToHost)); TCK(cudaMemcpy(l.data(), dl, M * 4, cudaMemcpyDeviceToHost));
    double md = 0; for (int i = 0; i < M; ++i) md = std::max(md, (double)std::fabs(y[i] - l[i]));
    int am = 0; TCK(cudaMemcpy(&am, dam, 4, cudaMemcpyDeviceToHost));
    const int host_am = (int)argmax(l);
    const bool ok = (md < 1e-4) && (am == host_am);
    printf("[F6 bench] lm_head Q8 M=%d K=%d (%.1f MB)\n", M, K, bytes / 1e6);
    printf("  gemv_q8_f32 (B1, pre-normed x):      %.3f ms  %.2f GB/s\n", t_plain, bytes / (t_plain * 1e-3) / 1e9);
    printf("  F6 lm_head kernel only:               %.3f ms  %.2f GB/s\n", t_f6k, bytes / (t_f6k * 1e-3) / 1e9);
    printf("  F6 final_norm+lm_head+argmax:          %.3f ms  %.2f GB/s\n", t_f6, bytes / (t_f6 * 1e-3) / 1e9);
    printf("  F6 vs plain: max|dlogit|=%.3g, argmax=%d (host %d) [%s]\n", md, am, host_am, ok ? "OK" : "FAIL");
    gemv_print_attrs(2); fused_print_attrs();
    TCK(cudaEventDestroy(a)); TCK(cudaEventDestroy(b));
    TCK(cudaFree(dq)); TCK(cudaFree(ds)); TCK(cudaFree(dx)); TCK(cudaFree(dw)); TCK(cudaFree(dxn)); TCK(cudaFree(dxn2));
    TCK(cudaFree(dy)); TCK(cudaFree(dl)); TCK(cudaFree(dbv)); TCK(cudaFree(dbi)); TCK(cudaFree(dam));
    return ok;
}

static bool check_logits_finite(const std::vector<float>& lg) {
    for (float v : lg) if (!std::isfinite(v)) return false;
    return true;
}

// Phase 5C: End-to-end equivalence of chunked prefill() vs token-by-token forward_token()
static bool test_prefill_equivalence(mxw::InferenceEngine* gpu, const char* kv_label,
                                     const std::vector<uint32_t>& base_prompt) {
    const int V = (int)gpu->model_config().vocab_size;
    std::vector<float> l_ref(V), l_pre(V);
    const size_t counts[] = {1, 2, 3, 4, 5, 6, 7, 37, 133, 150};
    const int follow_steps = 16;
    mxw::SamplingParams greedy;
    std::string err;
    bool all_ok = true;

    printf("\n[prefill equiv %s] comparing chunked prefill() vs token-wise forward_token()\n", kv_label);
    for (size_t cnt : counts) {
        std::vector<uint32_t> toks(cnt);
        for (size_t i = 0; i < cnt; ++i) toks[i] = base_prompt[i % base_prompt.size()];

        // 1) Token-wise reference
        gpu->reset_kv_cache();
        for (size_t i = 0; i < cnt; ++i) {
            if (!gpu->forward_token(toks[i], (uint32_t)i, i + 1 == cnt, &err)) {
                fprintf(stderr, "prefill equiv ref forward failed: %s\n", err.c_str());
                return false;
            }
        }
        if (!gpu->copy_logits(l_ref.data(), V)) return false;
        std::vector<uint32_t> ref_follow(follow_steps);
        uint32_t t = gpu->sample_next_token(greedy);
        for (int s = 0; s < follow_steps; ++s) {
            ref_follow[s] = t;
            if (s + 1 < follow_steps) {
                if (!gpu->forward_token(t, (uint32_t)cnt + s, true, &err)) return false;
                t = gpu->sample_next_token(greedy);
            }
        }

        // 2) Chunked prefill
        gpu->reset_kv_cache();
        if (!gpu->prefill(toks.data(), cnt, 0, &err)) {
            fprintf(stderr, "prefill equiv prefill() failed: %s\n", err.c_str());
            return false;
        }
        if (!gpu->copy_logits(l_pre.data(), V)) return false;
        std::vector<uint32_t> pre_follow(follow_steps);
        t = gpu->sample_next_token(greedy);
        for (int s = 0; s < follow_steps; ++s) {
            pre_follow[s] = t;
            if (s + 1 < follow_steps) {
                if (!gpu->forward_token(t, (uint32_t)cnt + s, true, &err)) return false;
                t = gpu->sample_next_token(greedy);
            }
        }

        double ma = 0.0, mref = 1.0;
        for (int k = 0; k < V; ++k) {
            ma = std::max(ma, (double)std::fabs(l_ref[k] - l_pre[k]));
            mref = std::max(mref, (double)std::fabs(l_ref[k]));
        }
        const double rel = ma / mref;
        const bool is_i8 = (std::strstr(kv_label, "INT8") != nullptr);
        const double tol = is_i8 ? 5e-2 : 1e-4;
        const bool top1_ok = (ref_follow[0] == pre_follow[0]);
        int follow_match = 0;
        for (int s = 0; s < follow_steps; ++s) if (ref_follow[s] == pre_follow[s]) ++follow_match;
        const bool ok = top1_ok && (follow_match == follow_steps) && (rel < tol);
        all_ok = all_ok && ok;
        printf("  count=%3zu: max_abs=%.4e max_rel=%.3e top1=%s (%u vs %u) greedy_follow=%d/%d [%s]\n",
               cnt, ma, rel, top1_ok ? "MATCH" : "DIFF", ref_follow[0], pre_follow[0],
               follow_match, follow_steps, ok ? "OK" : "FAIL");
    }

    // Multi-turn case: Turn 1 (13 tokens @ start_pos=0), then Turn 2 (135 tokens @ start_pos=13, chunk 128+7)
    {
        const size_t t1_cnt = 13, t2_cnt = 135;
        std::vector<uint32_t> t1(t1_cnt), t2(t2_cnt);
        for (size_t i = 0; i < t1_cnt; ++i) t1[i] = base_prompt[i % base_prompt.size()];
        for (size_t i = 0; i < t2_cnt; ++i) t2[i] = base_prompt[(i + 2) % base_prompt.size()];

        // 1) Token-wise reference
        gpu->reset_kv_cache();
        for (size_t i = 0; i < t1_cnt; ++i) {
            if (!gpu->forward_token(t1[i], (uint32_t)i, false, &err)) {
                fprintf(stderr, "prefill multi-turn ref t1 failed: %s\n", err.c_str());
                return false;
            }
        }
        for (size_t i = 0; i < t2_cnt; ++i) {
            if (!gpu->forward_token(t2[i], (uint32_t)(t1_cnt + i), i + 1 == t2_cnt, &err)) {
                fprintf(stderr, "prefill multi-turn ref t2 failed: %s\n", err.c_str());
                return false;
            }
        }
        if (!gpu->copy_logits(l_ref.data(), V)) return false;
        std::vector<uint32_t> ref_follow(follow_steps);
        uint32_t t = gpu->sample_next_token(greedy);
        for (int s = 0; s < follow_steps; ++s) {
            ref_follow[s] = t;
            if (s + 1 < follow_steps) {
                if (!gpu->forward_token(t, (uint32_t)(t1_cnt + t2_cnt + s), true, &err)) return false;
                t = gpu->sample_next_token(greedy);
            }
        }

        // 2) Chunked prefill multi-turn
        gpu->reset_kv_cache();
        if (!gpu->prefill(t1.data(), t1_cnt, 0, &err)) {
            fprintf(stderr, "prefill multi-turn t1 failed: %s\n", err.c_str());
            return false;
        }
        if (!gpu->prefill(t2.data(), t2_cnt, (uint32_t)t1_cnt, &err)) {
            fprintf(stderr, "prefill multi-turn t2 failed: %s\n", err.c_str());
            return false;
        }
        if (!gpu->copy_logits(l_pre.data(), V)) return false;
        std::vector<uint32_t> pre_follow(follow_steps);
        t = gpu->sample_next_token(greedy);
        for (int s = 0; s < follow_steps; ++s) {
            pre_follow[s] = t;
            if (s + 1 < follow_steps) {
                if (!gpu->forward_token(t, (uint32_t)(t1_cnt + t2_cnt + s), true, &err)) return false;
                t = gpu->sample_next_token(greedy);
            }
        }

        double ma = 0.0, mref = 1.0;
        for (int k = 0; k < V; ++k) {
            ma = std::max(ma, (double)std::fabs(l_ref[k] - l_pre[k]));
            mref = std::max(mref, (double)std::fabs(l_ref[k]));
        }
        const double rel = ma / mref;
        const bool is_i8 = (std::strstr(kv_label, "INT8") != nullptr);
        const double tol = is_i8 ? 5e-2 : 1e-4;
        const bool top1_ok = (ref_follow[0] == pre_follow[0]);
        int follow_match = 0;
        for (int s = 0; s < follow_steps; ++s) if (ref_follow[s] == pre_follow[s]) ++follow_match;
        const bool ok = top1_ok && (follow_match == follow_steps) && (rel < tol);
        all_ok = all_ok && ok;
        printf("  multi(13+135@13): max_abs=%.4e max_rel=%.3e top1=%s (%u vs %u) greedy_follow=%d/%d [%s]\n",
               ma, rel, top1_ok ? "MATCH" : "DIFF", ref_follow[0], pre_follow[0],
               follow_match, follow_steps, ok ? "OK" : "FAIL");
    }
    return all_ok;
}

// Phase 5C: Prefill benchmark (pp128, pp512) using wallclock after sync
static bool bench_prefill(mxw::InferenceEngine* gpu, const std::vector<uint32_t>& base_prompt) {
    mxw::SamplingParams greedy;
    std::string err;
    const size_t lens[] = {128, 512};
    printf("\n[prefill bench] chunked prefill (pp128, pp512, INT8 KV):\n");
    for (size_t n : lens) {
        std::vector<uint32_t> toks(n);
        for (size_t i = 0; i < n; ++i) toks[i] = base_prompt[i % base_prompt.size()];
        // Warmup
        gpu->reset_kv_cache();
        if (!gpu->prefill(toks.data(), n, 0, &err)) { fprintf(stderr, "bench_prefill warm: %s\n", err.c_str()); return false; }
        (void)gpu->sample_next_token(greedy);

        const int RUNS = (n <= 128) ? 5 : 3;
        double best_sec = 1e30, sum_sec = 0.0;
        for (int r = 0; r < RUNS; ++r) {
            gpu->reset_kv_cache();
            const auto t0 = Clock::now();
            if (!gpu->prefill(toks.data(), n, 0, &err)) { fprintf(stderr, "bench_prefill run: %s\n", err.c_str()); return false; }
            (void)gpu->sample_next_token(greedy);  // syncs stream via 4B D2H
            const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
            best_sec = std::min(best_sec, dt);
            sum_sec += dt;
        }
        const double avg_sec = sum_sec / RUNS;
        printf("  pp%-3zu: avg=%.3f s (%.2f tok/s), best=%.3f s (%.2f tok/s)\n",
               n, avg_sec, (double)n / avg_sec, best_sec, (double)n / best_sec);
    }
    return true;
}

// Isolated Split-K GQA 2:1 attention test (verifies num_splits = 1, 3, 6, 12 + combine against CPU ref)
static bool test_attention_splitk() {
    using namespace mxw_cuda;
    const int nH = 16, nKV = 8, D = 128, max_seq = 4096;
    const int lens[] = {1, 37, 256, 257, 300, 1024, 4096};
    std::vector<float> hq(nH * D), hk((size_t)nKV * max_seq * D), hv((size_t)nKV * max_seq * D);
    std::vector<int8_t> hki((size_t)nKV * max_seq * D), hvi((size_t)nKV * max_seq * D);
    std::vector<float> hks((size_t)nKV * max_seq), hvs((size_t)nKV * max_seq);
    srand(123);
    auto rnd = []() { return (rand() % 2001 - 1000) / 1000.f; };
    for (auto& v : hq) v = rnd();
    for (int kvh = 0; kvh < nKV; ++kvh) {
        for (int t = 0; t < max_seq; ++t) {
            const size_t slot = (size_t)kvh * max_seq + t;
            float kmax = 0.f, vmax = 0.f;
            for (int d = 0; d < D; ++d) {
                const float kf = rnd(), vf = rnd();
                hk[slot * D + d] = kf; hv[slot * D + d] = vf;
                kmax = std::max(kmax, std::fabs(kf)); vmax = std::max(vmax, std::fabs(vf));
            }
            const float ks = kmax / 127.f, vs = vmax / 127.f;
            hks[slot] = ks; hvs[slot] = vs;
            const float iks = ks > 0.f ? 1.f / ks : 0.f, ivs = vs > 0.f ? 1.f / vs : 0.f;
            for (int d = 0; d < D; ++d) {
                hki[slot * D + d] = (int8_t)std::max(-127, std::min(127, (int)std::rint(hk[slot * D + d] * iks)));
                hvi[slot * D + d] = (int8_t)std::max(-127, std::min(127, (int)std::rint(hv[slot * D + d] * ivs)));
            }
        }
    }
    float *dq, *dk, *dv, *dks, *dvs, *dout, *dpo, *dpm, *dpl;
    int8_t *dki, *dvi;
    const size_t part_n = (size_t)nH * kAttnMaxSplits;
    TCK(cudaMalloc(&dq, hq.size() * 4));
    TCK(cudaMalloc(&dk, hk.size() * 4)); TCK(cudaMalloc(&dv, hv.size() * 4));
    TCK(cudaMalloc(&dki, hki.size()));   TCK(cudaMalloc(&dvi, hvi.size()));
    TCK(cudaMalloc(&dks, hks.size() * 4)); TCK(cudaMalloc(&dvs, hvs.size() * 4));
    TCK(cudaMalloc(&dout, nH * D * 4));
    TCK(cudaMalloc(&dpo, part_n * D * 4)); TCK(cudaMalloc(&dpm, part_n * 4)); TCK(cudaMalloc(&dpl, part_n * 4));
    TCK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(dki, hki.data(), hki.size(), cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(dvi, hvi.data(), hvi.size(), cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(dks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice));
    TCK(cudaMemcpy(dvs, hvs.data(), hvs.size() * 4, cudaMemcpyHostToDevice));

    bool all_ok = true;
    const float inv_sd = 1.f / std::sqrt((float)D);
    std::vector<float> got(nH * D), ref(nH * D);
    for (int len : lens) {
        for (int mode = 0; mode < 2; ++mode) {
            const bool is_i8 = (mode == 1);
            if (is_i8) TCK(attention_decode_i8(dq, dki, dks, dvi, dvs, dout, dpo, dpm, dpl, len, max_seq, nH, nKV, 0));
            else       TCK(attention_decode(dq, dk, dv, dout, dpo, dpm, dpl, len, max_seq, nH, nKV, 0));
            TCK(cudaDeviceSynchronize());
            TCK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
            // CPU exact reference
            for (int h = 0; h < nH; ++h) {
                const int kvh = h / (nH / nKV);
                std::vector<double> sc(len);
                double mx = -1e300;
                for (int t = 0; t < len; ++t) {
                    const size_t slot = (size_t)kvh * max_seq + t;
                    double dot = 0.0;
                    if (is_i8) {
                        for (int d = 0; d < D; ++d) dot += (double)hq[h * D + d] * (double)hki[slot * D + d];
                        dot *= (double)hks[slot];
                    } else {
                        for (int d = 0; d < D; ++d) dot += (double)hq[h * D + d] * (double)hk[slot * D + d];
                    }
                    sc[t] = dot * (double)inv_sd;
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0.0;
                for (int t = 0; t < len; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < len; ++t) {
                        const size_t slot = (size_t)kvh * max_seq + t;
                        const double v = is_i8 ? ((double)hvi[slot * D + d] * (double)hvs[slot]) : (double)hv[slot * D + d];
                        acc += sc[t] * v;
                    }
                    ref[h * D + d] = (float)(acc / sum);
                }
            }
            double ma = 0.0, mr = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                ma = std::max(ma, (double)std::fabs(got[i] - ref[i]));
                mr = std::max(mr, (double)std::fabs(ref[i]));
            }
            const double rel = ma / std::max(1.0, mr);
            const bool ok = (rel < 1e-5);
            all_ok = all_ok && ok;
            if (!ok || len == 4096 || len == 300)
                printf("  [attn split-k %s len=%4d] max_abs=%.3e rel=%.3e [%s]\n",
                       is_i8 ? "INT8" : "FP32", len, ma, rel, ok ? "OK" : "FAIL");
        }
    }
    TCK(cudaFree(dq)); TCK(cudaFree(dk)); TCK(cudaFree(dv)); TCK(cudaFree(dki)); TCK(cudaFree(dvi));
    TCK(cudaFree(dks)); TCK(cudaFree(dvs)); TCK(cudaFree(dout)); TCK(cudaFree(dpo)); TCK(cudaFree(dpm)); TCK(cudaFree(dpl));
    return all_ok;
}

int main(int argc, char** argv) {
    std::string mxw = "artifacts/qwen3-0.6b.mxw";
    std::string model_dir = "artifacts/qwen3-0.6b";
    bool no_cpu = false;
    bool skip_f6 = false;
    bool skip_4k = false;
    int gen_tokens = 32;
    int pos_arg = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-cpu") == 0) { no_cpu = true; }
        else if (std::strcmp(argv[i], "--skip-f6") == 0) { skip_f6 = true; }
        else if (std::strcmp(argv[i], "--skip-4k") == 0) { skip_4k = true; }
        else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) { gen_tokens = std::atoi(argv[++i]); }
        else if (pos_arg == 0) { mxw = argv[i]; ++pos_arg; }
        else if (pos_arg == 1) { model_dir = argv[i]; ++pos_arg; }
    }

    const bool f6_ok = skip_f6 ? true : bench_f6();
    const bool attn_ok = skip_f6 ? true : test_attention_splitk();

    mxw::EngineConfig cfg;
    cfg.max_seq_len = 4096;
    cfg.kv_dtype = mxw::KvCacheDtype::INT8;
    std::string err;

    std::unique_ptr<mxw::InferenceEngine> cpu;
    if (!no_cpu) {
        cpu = mxw::create_cpu_engine();
        if (!cpu->load(mxw, cfg, &err)) { std::cerr << "CPU load (INT8 KV): " << err << "\n"; return 1; }
    }

    const size_t v0 = vram_used();
    const long smi0 = smi_used_mib();
    auto gpu = mxw::create_cuda_engine();
    if (!gpu->load(mxw, cfg, &err)) { std::cerr << "CUDA load (INT8 KV): " << err << "\n"; return 1; }
    const size_t v1 = vram_used();
    auto mu = gpu->memory_usage();
    printf("\n[VRAM] INT8 KV after load: cudaMemGetInfo delta=%.1f MiB (arena: weights %.1f + KV %.1f + act %.2f MiB), nvidia-smi=%ld MiB (before %ld)\n",
           (v1 - v0) / 1048576.0, mu.weights_bytes / 1048576.0, mu.kv_cache_bytes / 1048576.0,
           mu.activations_bytes / 1048576.0, smi_used_mib(), smi0);

    mxw::Tokenizer tok;
    std::string terr;
    const bool have_tok = tok.load(model_dir, &terr);
    std::vector<uint32_t> prompt = {785, 6722, 315, 9625, 374};
    if (have_tok) {
        auto e = tok.encode("The capital of France is");
        printf("[tok] encode %s\n", e == prompt ? "MATCH" : "MISMATCH");
        if (e != prompt) prompt = e;
    }

    const int V = (int)gpu->model_config().vocab_size;
    std::vector<float> lc(V), lg(V);
    const int NG = gen_tokens;
    int steps = 0, top1 = 0;
    double max_abs = 0, max_rel = 0, sum_rel = 0;
    std::vector<uint32_t> cpu_gen;
    mxw::SamplingParams greedy;
    bool verify_ok = true;
    int same = NG;

    if (!no_cpu) {
        uint32_t cur = 0;
        const int total = (int)prompt.size() + NG;
        printf("\n[verify INT8 KV] teacher-forced (CPU token fed to both): %zu prompt + %d greedy steps\n", prompt.size(), NG);
        for (int i = 0; i < total; ++i) {
            uint32_t t = i < (int)prompt.size() ? prompt[i] : cur;
            if (!cpu->forward_token(t, i, true, &err) || !gpu->forward_token(t, i, true, &err)) {
                std::cerr << "forward: " << err << "\n"; return 1;
            }
            if (!cpu->copy_logits(lc.data(), V) || !gpu->copy_logits(lg.data(), V)) {
                std::cerr << "copy_logits failed\n"; return 1;
            }
            double ma = 0, mref = 0;
            for (int k = 0; k < V; ++k) {
                ma = std::max(ma, (double)std::fabs(lc[k] - lg[k]));
                mref = std::max(mref, (double)std::fabs(lc[k]));
            }
            const double rel = ma / std::max(1.0, mref);
            const uint32_t ct = cpu->sample_next_token(greedy), gt = gpu->sample_next_token(greedy);
            const bool m = (ct == gt) && (gt == argmax(lg));
            ++steps; top1 += m; max_abs = std::max(max_abs, ma); max_rel = std::max(max_rel, rel); sum_rel += rel;
            if (i < 5 || i % 8 == 0 || !m)
                printf("  pos %2d: max_abs=%.4e rel=%.3e cpu_top1=%u gpu_top1=%u %s\n", i, ma, rel, ct, gt, m ? "OK" : "MISMATCH");
            cur = ct;
            if (i >= (int)prompt.size() - 1) cpu_gen.push_back(ct);
        }
        printf("[verify INT8 KV] max_abs_err=%.4e  max_rel_err(max|d|/max|ref|)=%.3e  mean_rel=%.3e  top1_match=%d/%d\n",
               max_abs, max_rel, sum_rel / steps, top1, steps);
        if (have_tok)
            printf("[text] CPU greedy (INT8 KV): \"The capital of France is%s\"\n",
                   tok.decode(std::vector<uint32_t>(cpu_gen.begin(), cpu_gen.end() - 1)).c_str());
        verify_ok = (top1 == steps) && (max_rel < 5e-2);
    }

    // free-run on CUDA only: prefill() (compute_logits=false for intermediates) + own greedy
    gpu->reset_kv_cache();
    if (!gpu->prefill(prompt.data(), prompt.size(), 0, &err)) { std::cerr << err << "\n"; return 1; }
    std::vector<uint32_t> gen;
    uint32_t t = gpu->sample_next_token(greedy);
    same = 0;
    for (int i = 0; i < NG; ++i) {
        gen.push_back(t);
        if (!no_cpu && i < (int)cpu_gen.size() && t == cpu_gen[i]) ++same;
        if (i + 1 < NG) {
            if (!gpu->forward_token(t, (uint32_t)prompt.size() + i, true, &err)) { std::cerr << err << "\n"; return 1; }
            t = gpu->sample_next_token(greedy);
        }
    }
    if (!no_cpu) printf("[free-run INT8 KV] CUDA own-greedy vs CPU greedy tokens identical: %d/%d\n", same, NG);
    if (have_tok) printf("[text] CUDA greedy (%d tok, INT8 KV): \"The capital of France is%s\"\n", NG, tok.decode(gen).c_str());

    // sampling sanity: top-k=40, top-p=0.9, T=0.8 -> token must lie in top-40 of the logits
    int bad = 0;
    bool counter_ok = true;
    {
        if (!gpu->forward_token(prompt[0], 0, true, &err) || !gpu->copy_logits(lg.data(), V)) {
            std::cerr << "sampling forward/copy: " << err << "\n"; return 1;
        }
        std::vector<int> idx(V); for (int k = 0; k < V; ++k) idx[k] = k;
        std::partial_sort(idx.begin(), idx.begin() + 40, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        std::set<int> top40(idx.begin(), idx.begin() + 40);
        std::set<uint32_t> seen, fixed_seen;
        for (int s = 0; s < 64; ++s) {
            mxw::SamplingParams sp; sp.temperature = 0.8f; sp.top_k = 40; sp.top_p = 0.9f; sp.seed = 1000 + s;
            uint32_t r = gpu->sample_next_token(sp); seen.insert(r); if (!top40.count((int)r)) ++bad;
        }
        for (int s = 0; s < 64; ++s) {
            mxw::SamplingParams sp; sp.temperature = 1.0f; sp.top_k = 40; sp.top_p = 0.95f; sp.seed = 42;
            uint32_t r = gpu->sample_next_token(sp); fixed_seen.insert(r); if (!top40.count((int)r)) ++bad;
        }
        counter_ok = fixed_seen.size() > 1;
        printf("[sampling] 64 draws T=0.8 top_k=40 top_p=0.9: %zu distinct, %d outside top-40; fixed-seed=42: %zu distinct [%s]\n",
               seen.size(), bad, fixed_seen.size(), counter_ok ? "OK" : "FAIL");
    }

    // Phase 5C: prefill equivalence (INT8 KV, incl. --no-cpu / 1.7B) + pp128/pp512 benchmark
    const bool prefill_i8_ok = test_prefill_equivalence(gpu.get(), "INT8 KV", prompt);
    const bool prefill_bench_ok = bench_prefill(gpu.get(), prompt);

    // decode speed: 128 tokens (short context, pos = 5..132, greedy, 4B D2H/token)
    gpu->reset_kv_cache();
    if (!gpu->prefill(prompt.data(), prompt.size(), 0, &err)) { std::cerr << "speed prefill: " << err << "\n"; return 1; }
    t = gpu->sample_next_token(greedy);
    const auto t0 = Clock::now();
    for (int i = 0; i < 128; ++i) {
        if (!gpu->forward_token(t, (uint32_t)prompt.size() + i, true, &err)) { std::cerr << "speed forward: " << err << "\n"; return 1; }
        t = gpu->sample_next_token(greedy);
    }
    const double sec_short = std::chrono::duration<double>(Clock::now() - t0).count();
    printf("[speed short] tg128 (pos 5..132, INT8 KV): %.3f s -> %.2f tok/s (%.2f ms/token)\n",
           sec_short, 128.0 / sec_short, sec_short * 1000.0 / 128.0);

    // 4k stability & long-context speed check (pos = 2048 and pos = 4000, up to pos = 4095)
    bool long_ok = true;
    if (!skip_4k) {
        printf("\n[4k check] filling KV cache to pos=2047 and pos=3999 (INT8 KV)...\n");
        gpu->reset_kv_cache();
        uint32_t pos = 0;
        for (; pos < 2048; ++pos) {
            const uint32_t tok_in = prompt[pos % prompt.size()];
            if (!gpu->forward_token(tok_in, pos, false, &err)) { std::cerr << "4k fill2k: " << err << "\n"; return 1; }
        }
        // Measure 64 decode tokens at pos = 2048..2111
        if (!gpu->forward_token(prompt[0], pos++, true, &err)) { std::cerr << "4k 2k step: " << err << "\n"; return 1; }
        if (!gpu->copy_logits(lg.data(), V) || !check_logits_finite(lg)) {
            std::cerr << "NaN/Inf at pos=2048!\n"; long_ok = false;
        }
        t = gpu->sample_next_token(greedy);
        const auto t2k = Clock::now();
        for (int i = 0; i < 64; ++i) {
            if (!gpu->forward_token(t, pos++, true, &err)) { std::cerr << "4k 2k dec: " << err << "\n"; return 1; }
            t = gpu->sample_next_token(greedy);
        }
        const double sec_2k = std::chrono::duration<double>(Clock::now() - t2k).count();
        printf("[speed 2k]    64 tokens @ pos=2049..2112: %.3f s -> %.2f tok/s (%.2f ms/token)\n",
               sec_2k, 64.0 / sec_2k, sec_2k * 1000.0 / 64.0);

        for (; pos < 4000; ++pos) {
            const uint32_t tok_in = prompt[pos % prompt.size()];
            if (!gpu->forward_token(tok_in, pos, false, &err)) { std::cerr << "4k fill4k: " << err << "\n"; return 1; }
        }
        if (!gpu->forward_token(prompt[0], pos++, true, &err)) { std::cerr << "4k 4k step: " << err << "\n"; return 1; }
        if (!gpu->copy_logits(lg.data(), V) || !check_logits_finite(lg)) {
            std::cerr << "NaN/Inf at pos=4000!\n"; long_ok = false;
        }
        t = gpu->sample_next_token(greedy);
        const auto t4k = Clock::now();
        for (int i = 0; i < 64; ++i) {
            if (!gpu->forward_token(t, pos++, true, &err)) { std::cerr << "4k 4k dec: " << err << "\n"; return 1; }
            t = gpu->sample_next_token(greedy);
        }
        const double sec_4k = std::chrono::duration<double>(Clock::now() - t4k).count();
        // Also touch the very last valid slot pos = 4095
        for (; pos < 4095; ++pos) {
            if (!gpu->forward_token(prompt[pos % prompt.size()], pos, false, &err)) { std::cerr << "4k fill4095: " << err << "\n"; return 1; }
        }
        if (!gpu->forward_token(prompt[0], 4095, true, &err) || !gpu->copy_logits(lg.data(), V) || !check_logits_finite(lg)) {
            std::cerr << "NaN/Inf or error at pos=4095!\n"; long_ok = false;
        }
        printf("[speed 4k]    64 tokens @ pos=4001..4064: %.3f s -> %.2f tok/s (%.2f ms/token), pos=4095 finite=%s\n",
               sec_4k, 64.0 / sec_4k, sec_4k * 1000.0 / 64.0, long_ok ? "OK" : "FAIL");
    }

    printf("[VRAM] peak (INT8 KV): cudaMemGetInfo delta=%.1f MiB, nvidia-smi=%ld MiB (idle before: %ld MiB)\n",
           (vram_used() - v0) / 1048576.0, smi_used_mib(), smi0);

    // Quick FP32 KV regression check (only in full 0.6B verification mode)
    bool fp32_ok = true;
    if (!no_cpu) {
        gpu.reset();
        cpu.reset();
        mxw::EngineConfig fcfg;
        fcfg.max_seq_len = 512;
        fcfg.kv_dtype = mxw::KvCacheDtype::FP32;
        auto cpu_f = mxw::create_cpu_engine();
        auto gpu_f = mxw::create_cuda_engine();
        if (!cpu_f->load(mxw, fcfg, &err) || !gpu_f->load(mxw, fcfg, &err)) {
            std::cerr << "FP32 KV regression load failed: " << err << "\n";
            fp32_ok = false;
        } else {
            double f_mrel = 0.0;
            int f_top1 = 0;
            for (size_t i = 0; i < prompt.size(); ++i) {
                if (!cpu_f->forward_token(prompt[i], (uint32_t)i, true, &err) ||
                    !gpu_f->forward_token(prompt[i], (uint32_t)i, true, &err)) { fp32_ok = false; break; }
                if (!cpu_f->copy_logits(lc.data(), V) || !gpu_f->copy_logits(lg.data(), V)) { fp32_ok = false; break; }
                double ma = 0, mr = 0;
                for (int k = 0; k < V; ++k) { ma = std::max(ma, (double)std::fabs(lc[k] - lg[k])); mr = std::max(mr, (double)std::fabs(lc[k])); }
                f_mrel = std::max(f_mrel, ma / std::max(1.0, mr));
                if (cpu_f->sample_next_token(greedy) == gpu_f->sample_next_token(greedy)) ++f_top1;
            }
            fp32_ok = fp32_ok && (f_top1 == (int)prompt.size()) && (f_mrel < 1e-4);
            printf("[regression FP32 KV] %zu prompt tokens: max_rel=%.3e top1=%d/%zu [%s]\n",
                   prompt.size(), f_mrel, f_top1, prompt.size(), fp32_ok ? "OK" : "FAIL");
            if (fp32_ok) {
                fp32_ok = fp32_ok && test_prefill_equivalence(gpu_f.get(), "FP32 KV", prompt);
            }
            // Block 3: Rewind-penalty check (CPU vs CUDA) — discarded suffix token must NOT be penalized
            if (fp32_ok) {
                cpu_f->reset_kv_cache();
                gpu_f->reset_kv_cache();
                bool rw_ok = cpu_f->prefill(prompt.data(), prompt.size(), 0, &err) &&
                             gpu_f->prefill(prompt.data(), prompt.size(), 0, &err);
                std::vector<float> raw_lg(V);
                rw_ok = rw_ok && gpu_f->copy_logits(raw_lg.data(), V);
                const uint32_t tok_x = gpu_f->sample_next_token(greedy);
                const uint32_t tok_x_cpu = cpu_f->sample_next_token(greedy);
                rw_ok = rw_ok && (tok_x == tok_x_cpu) && (tok_x < (uint32_t)V);

                // Push tok_x into history at pos = prompt.size(), trigger GPU penalty sync with tok_x active
                mxw::SamplingParams pen;
                pen.temperature = 0.0f;
                pen.presence_penalty = 20.0f;
                const uint32_t extra_pos = (uint32_t)prompt.size();
                rw_ok = rw_ok && cpu_f->forward_token(tok_x, extra_pos, true, &err) &&
                                 gpu_f->forward_token(tok_x, extra_pos, true, &err);
                if (rw_ok) {
                    (void)cpu_f->sample_next_token(pen);
                    (void)gpu_f->sample_next_token(pen);
                }

                // Rewind back to pos = prompt.size() - 1 (truncates tok_x at extra_pos, like <think> strip)
                const uint32_t rw_pos = (uint32_t)(prompt.size() - 1);
                const uint32_t last_prompt_tok = prompt[rw_pos];
                rw_ok = rw_ok && cpu_f->prefill(&last_prompt_tok, 1, rw_pos, &err) &&
                                 gpu_f->prefill(&last_prompt_tok, 1, rw_pos, &err);
                const uint32_t after_cpu = rw_ok ? cpu_f->sample_next_token(pen) : mxw::kInvalidToken;
                const uint32_t after_gpu = rw_ok ? gpu_f->sample_next_token(pen) : mxw::kInvalidToken;
                rw_ok = rw_ok && cpu_f->copy_logits(lc.data(), V) && gpu_f->copy_logits(lg.data(), V);

                const uint32_t kept_tok = prompt[0];
                const float err_unpen_gpu = rw_ok ? std::fabs(lg[tok_x] - raw_lg[tok_x]) : 1e30f;
                const float err_unpen_cpu = rw_ok ? std::fabs(lc[tok_x] - lg[tok_x]) : 1e30f;
                const float err_pen_gpu   = rw_ok ? std::fabs((raw_lg[kept_tok] - 20.0f) - lg[kept_tok]) : 1e30f;
                const float err_pen_cpu   = rw_ok ? std::fabs(lc[kept_tok] - lg[kept_tok]) : 1e30f;
                rw_ok = rw_ok && (after_cpu == tok_x) && (after_gpu == tok_x) &&
                        (err_unpen_gpu < 1e-3f) && (err_unpen_cpu < 1e-3f) &&
                        (err_pen_gpu < 1e-3f) && (err_pen_cpu < 1e-3f);
                printf("[rewind penalty] tok_x=%u after=(cpu:%u,gpu:%u) unpen_err=(%.2e,%.2e) pen_err=(%.2e,%.2e) [%s]\n",
                       tok_x, after_cpu, after_gpu, err_unpen_gpu, err_unpen_cpu, err_pen_gpu, err_pen_cpu,
                       rw_ok ? "OK" : "FAIL");
                fp32_ok = fp32_ok && rw_ok;
            }
        }
    }

    const bool pass = f6_ok && attn_ok && verify_ok && prefill_i8_ok && prefill_bench_ok && (no_cpu || same >= NG - 2) && bad == 0 && counter_ok && long_ok && fp32_ok;
    printf("\nRESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 2;
}
