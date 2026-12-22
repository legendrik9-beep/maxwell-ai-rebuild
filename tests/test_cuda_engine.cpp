// Stage B2 verification: CUDA engine (FP32 KV) vs CPU reference on artifacts/qwen3-0.6b.mxw.
#include "engine.h"
#include "tokenizer.h"
#include "../src/cuda/kernels.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

int main(int argc, char** argv) {
    const std::string mxw = argc > 1 ? argv[1] : "artifacts/qwen3-0.6b.mxw";
    const std::string model_dir = argc > 2 ? argv[2] : "artifacts/qwen3-0.6b";
    const bool f6_ok = bench_f6();

    mxw::EngineConfig cfg; cfg.max_seq_len = 4096; cfg.kv_dtype = mxw::KvCacheDtype::FP32;
    std::string err;
    {
        // (a) load() must reject KvCacheDtype::INT8 in Stage B2
        mxw::EngineConfig icfg = cfg; icfg.kv_dtype = mxw::KvCacheDtype::INT8;
        auto tmp = mxw::create_cuda_engine();
        std::string ierr;
        const bool rejected = !tmp->load(mxw, icfg, &ierr);
        printf("[reject] INT8 KV load rejected: %s (%s)\n", rejected ? "OK" : "FAIL", ierr.c_str());
        if (!rejected) return 1;
    }
    auto cpu = mxw::create_cpu_engine();
    if (!cpu->load(mxw, cfg, &err)) { std::cerr << "CPU load: " << err << "\n"; return 1; }
    const size_t v0 = vram_used(); const long smi0 = smi_used_mib();
    auto gpu = mxw::create_cuda_engine();
    if (!gpu->load(mxw, cfg, &err)) { std::cerr << "CUDA load: " << err << "\n"; return 1; }
    const size_t v1 = vram_used();
    auto mu = gpu->memory_usage();
    printf("\n[VRAM] after load: cudaMemGetInfo delta=%.1f MiB (arena: weights %.1f + KV %.1f + act %.2f MiB), nvidia-smi=%ld MiB (before %ld)\n",
           (v1 - v0) / 1048576.0, mu.weights_bytes / 1048576.0, mu.kv_cache_bytes / 1048576.0, mu.activations_bytes / 1048576.0, smi_used_mib(), smi0);

    mxw::Tokenizer tok; std::string terr;
    const bool have_tok = tok.load(model_dir, &terr);
    std::vector<uint32_t> prompt = {785, 6722, 315, 9625, 374};
    if (have_tok) { auto e = tok.encode("The capital of France is"); printf("[tok] encode %s\n", e == prompt ? "MATCH" : "MISMATCH"); if (e != prompt) prompt = e; }

    const int V = (int)gpu->model_config().vocab_size;
    std::vector<float> lc(V), lg(V);
    const int NG = 32;
    int steps = 0, top1 = 0; double max_abs = 0, max_rel = 0, sum_rel = 0;
    std::vector<uint32_t> seq = prompt, cpu_gen;
    mxw::SamplingParams greedy;
    uint32_t cur = 0;
    const int total = (int)prompt.size() + NG;
    printf("\n[verify] teacher-forced (CPU token fed to both): %zu prompt + %d greedy steps\n", prompt.size(), NG);
    for (int i = 0; i < total; ++i) {
        uint32_t t = i < (int)prompt.size() ? prompt[i] : cur;
        if (!cpu->forward_token(t, i, true, &err) || !gpu->forward_token(t, i, true, &err)) { std::cerr << "forward: " << err << "\n"; return 1; }
        if (!cpu->copy_logits(lc.data(), V) || !gpu->copy_logits(lg.data(), V)) { std::cerr << "copy_logits failed\n"; return 1; }
        double ma = 0, mref = 0;
        for (int k = 0; k < V; ++k) { ma = std::max(ma, (double)std::fabs(lc[k] - lg[k])); mref = std::max(mref, (double)std::fabs(lc[k])); }
        const double rel = ma / mref;
        const uint32_t ct = cpu->sample_next_token(greedy), gt = gpu->sample_next_token(greedy);
        const bool m = (ct == gt) && (gt == argmax(lg));
        ++steps; top1 += m; max_abs = std::max(max_abs, ma); max_rel = std::max(max_rel, rel); sum_rel += rel;
        if (i < 5 || i % 8 == 0 || !m) printf("  pos %2d: max_abs=%.4e rel=%.3e cpu_top1=%u gpu_top1=%u %s\n", i, ma, rel, ct, gt, m ? "OK" : "MISMATCH");
        cur = ct; if (i >= (int)prompt.size() - 1) { cpu_gen.push_back(ct); }
    }
    printf("[verify] max_abs_err=%.4e  max_rel_err(max|d|/max|ref|)=%.3e  mean_rel=%.3e  top1_match=%d/%d\n", max_abs, max_rel, sum_rel / steps, top1, steps);
    if (have_tok) printf("[text] CPU greedy: \"The capital of France is%s\"\n", tok.decode(std::vector<uint32_t>(cpu_gen.begin(), cpu_gen.end() - 1)).c_str());

    // free-run on CUDA only: prefill() (compute_logits=false for intermediates) + own greedy
    gpu->reset_kv_cache();
    if (!gpu->prefill(prompt.data(), prompt.size(), 0, &err)) { std::cerr << err << "\n"; return 1; }
    std::vector<uint32_t> gen; uint32_t t = gpu->sample_next_token(greedy);
    int same = 0;
    for (int i = 0; i < NG; ++i) {
        gen.push_back(t); if (t == cpu_gen[i]) ++same;
        if (!gpu->forward_token(t, (uint32_t)prompt.size() + i, true, &err)) return 1;
        t = gpu->sample_next_token(greedy);
    }
    printf("[free-run] CUDA own-greedy vs CPU greedy tokens identical: %d/%d\n", same, NG);
    if (have_tok) printf("[text] CUDA greedy: \"The capital of France is%s\"\n", tok.decode(gen).c_str());

    // sampling sanity: top-k=40, top-p=0.9, T=0.8 -> token must lie in top-40 of the logits
    if (!gpu->forward_token(prompt[0], 0, true, &err) || !gpu->copy_logits(lg.data(), V)) { std::cerr << "sampling forward/copy: " << err << "\n"; return 1; }
    std::vector<int> idx(V); for (int k = 0; k < V; ++k) idx[k] = k;
    std::partial_sort(idx.begin(), idx.begin() + 40, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    std::set<int> top40(idx.begin(), idx.begin() + 40); std::set<uint32_t> seen; int bad = 0;
    for (int s = 0; s < 64; ++s) {
        mxw::SamplingParams sp; sp.temperature = 0.8f; sp.top_k = 40; sp.top_p = 0.9f; sp.seed = 1000 + s;
        uint32_t r = gpu->sample_next_token(sp); seen.insert(r); if (!top40.count((int)r)) ++bad;
    }
    // (b) fixed seed across multiple calls must progress sample_counter_ and yield distinct tokens
    std::set<uint32_t> fixed_seen;
    for (int s = 0; s < 64; ++s) {
        mxw::SamplingParams sp; sp.temperature = 1.0f; sp.top_k = 40; sp.top_p = 0.95f; sp.seed = 42;
        uint32_t r = gpu->sample_next_token(sp); fixed_seen.insert(r); if (!top40.count((int)r)) ++bad;
    }
    const bool counter_ok = fixed_seen.size() > 1;
    printf("[sampling] 64 draws T=0.8 top_k=40 top_p=0.9: %zu distinct, %d outside top-40; fixed-seed=42: %zu distinct [%s]\n",
           seen.size(), bad, fixed_seen.size(), counter_ok ? "OK" : "FAIL");

    // decode speed: 128 tokens (greedy, token id is the only host<->device traffic)
    gpu->reset_kv_cache();
    if (!gpu->prefill(prompt.data(), prompt.size(), 0, &err)) { std::cerr << "speed prefill: " << err << "\n"; return 1; }
    t = gpu->sample_next_token(greedy);
    const auto t0 = Clock::now();
    for (int i = 0; i < 128; ++i) {
        if (!gpu->forward_token(t, (uint32_t)prompt.size() + i, true, &err)) { std::cerr << "speed forward: " << err << "\n"; return 1; }
        t = gpu->sample_next_token(greedy);
    }
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    printf("[speed] decode 128 tokens: %.3f s -> %.2f tok/s (%.2f ms/token)\n", sec, 128 / sec, sec * 1000 / 128);
    printf("[VRAM] peak: cudaMemGetInfo delta=%.1f MiB, nvidia-smi=%ld MiB (idle before: %ld MiB)\n", (vram_used() - v0) / 1048576.0, smi_used_mib(), smi0);

    const bool pass = f6_ok && (top1 == steps) && max_rel < 1e-3 && same >= NG - 2 && bad == 0 && counter_ok;
    printf("\nRESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 2;
}
