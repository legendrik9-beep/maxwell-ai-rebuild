// Maxwell-LLM Qwen3.5-4B (.mxw v3) End-to-End CUDA Verification, VRAM Audit,
// Quadro K620 Speed Baseline & 5-Prompt Quality / 6.5k Passkey Suite.
#define MXW_ENABLE_CUDA 1
#include "engine.h"
#include "mxw_format.h"
#include "tokenizer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kGoldenMagicV2 = 0x32444C47u;

double to_mib(size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? (dot / den) : 0.0;
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

uint32_t argmax_f32(const float* a, size_t n) {
    uint32_t best = 0;
    float best_v = a[0];
    for (size_t i = 1; i < n; ++i) {
        if (a[i] > best_v) { best_v = a[i]; best = static_cast<uint32_t>(i); }
    }
    return best;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

std::string build_chatml_prompt(const std::string& user_msg, bool enable_thinking,
                                const std::string& system_block = "") {
    std::string p;
    if (!system_block.empty()) {
        p += "<|im_start|>system\n" + system_block + "<|im_end|>\n";
    }
    p += "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
    if (enable_thinking) {
        p += "<think>\n";
    } else {
        p += "<think>\n\n</think>\n\n";
    }
    return p;
}

std::string run_greedy_prompt(mxw::InferenceEngine& eng, const mxw::Tokenizer& tok,
                              const std::string& prompt, int max_new_tokens,
                              size_t* out_prompt_tokens = nullptr,
                              int* out_gen_tokens = nullptr,
                              double* out_prefill_ms = nullptr,
                              double* out_decode_ms = nullptr,
                              float presence_penalty = 0.0f,
                              int think_budget = 0) {
    const MxwHeader& hdr = eng.model_config();
    const std::vector<uint32_t> ids = tok.encode(prompt);
    if (out_prompt_tokens) *out_prompt_tokens = ids.size();

    eng.reset_kv_cache();
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!eng.prefill(ids.data(), ids.size(), 0, &err)) {
        std::fprintf(stderr, "  ERROR: prefill failed: %s\n", err.c_str());
        return "";
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    mxw::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.presence_penalty = presence_penalty;

    std::vector<uint32_t> gen;
    gen.reserve(static_cast<size_t>(max_new_tokens));

    bool saw_end_think = false;
    const auto td0 = std::chrono::steady_clock::now();
    uint32_t cur = eng.sample_next_token(sp);
    uint32_t pos = static_cast<uint32_t>(ids.size());
    for (int step = 0; step < max_new_tokens; ++step) {
        if (cur == mxw::kInvalidToken || cur == hdr.im_end_token_id || cur == hdr.eos_token_id) {
            break;
        }
        if (cur == hdr.think_end_token_id) saw_end_think = true;
        gen.push_back(cur);
        if (step + 1 == max_new_tokens || pos >= 8191u) break;
        if (!eng.forward_token(cur, pos++, true, &err)) {
            std::fprintf(stderr, "  ERROR: forward_token failed at pos=%u: %s\n", pos - 1, err.c_str());
            break;
        }
        // Standard Qwen3/3.5 thinking-budget close: if </think> not emitted by think_budget, inject </think>\n\n
        if (think_budget > 0 && !saw_end_think && step + 1 == think_budget && pos + 2 < 8191u) {
            const std::vector<uint32_t> close_ids = tok.encode("\n</think>\n\n");
            for (size_t ci = 0; ci < close_ids.size(); ++ci) {
                gen.push_back(close_ids[ci]);
                const bool is_last_c = (ci + 1 == close_ids.size());
                if (!eng.forward_token(close_ids[ci], pos++, is_last_c, &err)) break;
            }
            saw_end_think = true;
        }
        cur = eng.sample_next_token(sp);
    }
    const auto td1 = std::chrono::steady_clock::now();
    if (out_decode_ms) *out_decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    if (out_gen_tokens) *out_gen_tokens = static_cast<int>(gen.size());
    return tok.decode(gen);
}

// ============================================================================
// Section 1: Synthetic 2-Layer FP32 CPU-vs-CUDA Parity (FP32 & HYBRID KV)
// ============================================================================
bool run_section1_synth_parity() {
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 1] Synthetic 2-Layer Qwen3.5 CPU-vs-CUDA Parity\n");
    std::printf("====================================================================\n");

    const std::string mxw_path = "artifacts/test_qwen35_fixtures/synth_qwen35_fp32.mxw";
    const std::string ref_path = "artifacts/test_qwen35_fixtures/synth_qwen35_ref.bin";

    std::ifstream rf(ref_path, std::ios::binary);
    if (!rf) {
        std::fprintf(stderr, "  FAIL: cannot open %s\n", ref_path.c_str());
        return false;
    }
    uint32_t T = 0, V = 0;
    rf.read(reinterpret_cast<char*>(&T), 4);
    rf.read(reinterpret_cast<char*>(&V), 4);
    std::vector<uint32_t> toks(T);
    std::vector<float> ref_logits(static_cast<size_t>(T) * V);
    rf.read(reinterpret_cast<char*>(toks.data()), T * 4);
    rf.read(reinterpret_cast<char*>(ref_logits.data()), ref_logits.size() * 4);

    for (mxw::KvCacheDtype kv_dt : {mxw::KvCacheDtype::FP32, mxw::KvCacheDtype::HYBRID}) {
        const char* kv_name = (kv_dt == mxw::KvCacheDtype::FP32) ? "FP32" : "HYBRID";
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 32;
        cfg.prefill_chunk_size = 16;
        cfg.kv_dtype = kv_dt;
        cfg.num_threads = 2;

        auto cpu = mxw::create_cpu_engine();
        auto gpu = mxw::create_cuda_engine();
        std::string err;
        if (!cpu->load(mxw_path, cfg, &err)) {
            std::fprintf(stderr, "  FAIL (%s): CpuEngine::load: %s\n", kv_name, err.c_str());
            return false;
        }
        if (!gpu->load(mxw_path, cfg, &err)) {
            std::fprintf(stderr, "  FAIL (%s): CudaEngine::load: %s\n", kv_name, err.c_str());
            return false;
        }

        // 1a. forward_token (T = 6) + snapshot/restore
        float max_err_tok = 0.0f;
        std::vector<float> cpu_l(V), gpu_l(V), snap_ref_step4(V);
        for (uint32_t t = 0; t < T; ++t) {
            if (!cpu->forward_token(toks[t], t, true, &err) ||
                !gpu->forward_token(toks[t], t, true, &err)) {
                std::fprintf(stderr, "  FAIL (%s): forward_token t=%u: %s\n", kv_name, t, err.c_str());
                return false;
            }
            cpu->copy_logits(cpu_l.data(), V);
            gpu->copy_logits(gpu_l.data(), V);
            max_err_tok = std::max(max_err_tok, max_abs_diff(cpu_l.data(), gpu_l.data(), V));
            if (t == 2) {
                if (!gpu->save_state_snapshot()) {
                    std::fprintf(stderr, "  FAIL (%s): save_state_snapshot\n", kv_name);
                    return false;
                }
            }
            if (t == 4) snap_ref_step4 = gpu_l;
        }

        if (!gpu->restore_state_snapshot()) {
            std::fprintf(stderr, "  FAIL (%s): restore_state_snapshot\n", kv_name);
            return false;
        }
        if (!gpu->forward_token(toks[3], 3, false, &err) ||
            !gpu->forward_token(toks[4], 4, true, &err)) {
            std::fprintf(stderr, "  FAIL (%s): snapshot replay: %s\n", kv_name, err.c_str());
            return false;
        }
        gpu->copy_logits(gpu_l.data(), V);
        const float snap_err = max_abs_diff(gpu_l.data(), snap_ref_step4.data(), V);

        // 1b. reset_kv_cache() + prefill(T=6)
        cpu->reset_kv_cache();
        gpu->reset_kv_cache();
        for (uint32_t t = 0; t < T; ++t) cpu->forward_token(toks[t], t, t + 1 == T, &err);
        if (!gpu->prefill(toks.data(), T, 0, &err)) {
            std::fprintf(stderr, "  FAIL (%s): prefill(T=6): %s\n", kv_name, err.c_str());
            return false;
        }
        cpu->copy_logits(cpu_l.data(), V);
        gpu->copy_logits(gpu_l.data(), V);
        const float err_pre6 = max_abs_diff(cpu_l.data(), gpu_l.data(), V);

        // 1c. reset_kv_cache() + prefill(T=19, exercises batched chunk 16 + tail 3)
        std::vector<uint32_t> toks19(19);
        for (size_t i = 0; i < 19; ++i) toks19[i] = toks[i % T];
        cpu->reset_kv_cache();
        gpu->reset_kv_cache();
        for (uint32_t t = 0; t < 19; ++t) cpu->forward_token(toks19[t], t, t + 1 == 19, &err);
        if (!gpu->prefill(toks19.data(), 19, 0, &err)) {
            std::fprintf(stderr, "  FAIL (%s): prefill(T=19): %s\n", kv_name, err.c_str());
            return false;
        }
        cpu->copy_logits(cpu_l.data(), V);
        gpu->copy_logits(gpu_l.data(), V);
        const float err_pre19 = max_abs_diff(cpu_l.data(), gpu_l.data(), V);

        std::printf("  [%s] forward_token(T=%u) max_abs_err=%.3e  prefill(6)=%.3e  prefill(19)=%.3e  snap_err=%.3e\n",
                    kv_name, T, max_err_tok, err_pre6, err_pre19, snap_err);
        if (max_err_tok >= 1e-4f || err_pre6 >= 1e-4f || err_pre19 >= 1e-4f || snap_err >= 1e-6f) {
            std::fprintf(stderr, "  FAIL (%s): parity tolerance (< 1e-4) exceeded!\n", kv_name);
            return false;
        }
    }
    std::printf("  PASS: Synthetic 2-layer FP32 & HYBRID parity (< 1e-4) and snapshot restore verified.\n");
    return true;
}

} // namespace

int main() {
    bool all_ok = true;

    // ------------------------------------------------------------------------
    // Section 1: Synthetic 2-layer parity (freed before 4B VRAM audit)
    // ------------------------------------------------------------------------
    if (!run_section1_synth_parity()) return 1;

    // ------------------------------------------------------------------------
    // Load Golden prompt & Tokenizer
    // ------------------------------------------------------------------------
    const std::string model_path  = "artifacts/qwen35-4b-v3.mxw";
    const std::string golden_path = "artifacts/golden_qwen35-4b.bin";
    const std::string tok_dir     = "artifacts/qwen3.5-4b";

    std::ifstream gf(golden_path, std::ios::binary);
    if (!gf) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", golden_path.c_str());
        return 1;
    }
    uint32_t ghdr[16] = {};
    gf.read(reinterpret_cast<char*>(ghdr), 64);
    if (ghdr[0] != kGoldenMagicV2) {
        std::fprintf(stderr, "FAIL: bad golden magic\n");
        return 1;
    }
    const uint32_t T_gold = ghdr[1], V = ghdr[3], n_taps = ghdr[4];
    std::vector<int32_t> tap_ids(n_taps);
    std::vector<uint32_t> gold_ids(T_gold);
    gf.read(reinterpret_cast<char*>(tap_ids.data()), n_taps * 4);
    gf.read(reinterpret_cast<char*>(gold_ids.data()), T_gold * 4);

    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load(tok_dir, &err)) {
        std::fprintf(stderr, "FAIL: Tokenizer::load: %s\n", err.c_str());
        return 1;
    }

    // ------------------------------------------------------------------------
    // Compute CPU Reference (23-token logits + 16 greedy tokens, HYBRID KV)
    // ------------------------------------------------------------------------
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 2] Real 32-Layer Qwen3.5-4B CPU-vs-CUDA Parity (HYBRID KV)\n");
    std::printf("====================================================================\n");

    std::vector<float> cpu_logits(V, 0.0f);
    std::vector<uint32_t> cpu_greedy(16, 0u);
    {
        auto cpu = mxw::create_cpu_engine();
        mxw::EngineConfig ccfg;
        ccfg.max_seq_len = 256;
        ccfg.kv_dtype = mxw::KvCacheDtype::HYBRID;
        ccfg.num_threads = 4;
        if (!cpu->load(model_path, ccfg, &err)) {
            std::fprintf(stderr, "  FAIL: CpuEngine::load: %s\n", err.c_str());
            return 1;
        }
        for (uint32_t t = 0; t < T_gold; ++t) {
            if (!cpu->forward_token(gold_ids[t], t, t + 1 == T_gold, &err)) {
                std::fprintf(stderr, "  FAIL: CpuEngine::forward_token: %s\n", err.c_str());
                return 1;
            }
        }
        cpu->copy_logits(cpu_logits.data(), V);
        mxw::SamplingParams sp;
        sp.temperature = 0.0f;
        uint32_t cur = cpu->sample_next_token(sp);
        cpu_greedy[0] = cur;
        for (int s = 1; s < 16; ++s) {
            if (!cpu->forward_token(cur, T_gold + static_cast<uint32_t>(s - 1), true, &err)) {
                std::fprintf(stderr, "  FAIL: CpuEngine greedy step %d: %s\n", s, err.c_str());
                return 1;
            }
            cur = cpu->sample_next_token(sp);
            cpu_greedy[s] = cur;
        }
    }

    // 2a. Exact FP32-KV GPU_decode vs GPU_prefill check (max_seq=256, isolates GEMM vs GEMV without INT4 KV boundary flips)
    {
        auto gpu_f32 = mxw::create_cuda_engine();
        mxw::EngineConfig fcfg;
        fcfg.max_seq_len = 256;
        fcfg.prefill_chunk_size = 128;
        fcfg.kv_dtype = mxw::KvCacheDtype::FP32;
        fcfg.device_id = 0;
        if (!gpu_f32->load(model_path, fcfg, &err)) {
            std::fprintf(stderr, "  FAIL: CudaEngine::load(256, FP32): %s\n", err.c_str());
            return 1;
        }
        std::vector<float> fdec(V), fpre(V);
        for (uint32_t t = 0; t < T_gold; ++t) {
            if (!gpu_f32->forward_token(gold_ids[t], t, t + 1 == T_gold, &err)) return 1;
        }
        gpu_f32->copy_logits(fdec.data(), V);
        gpu_f32->reset_kv_cache();
        if (!gpu_f32->prefill(gold_ids.data(), T_gold, 0, &err)) return 1;
        gpu_f32->copy_logits(fpre.data(), V);
        const double cos_f32 = cosine_sim(fdec.data(), fpre.data(), V);
        const float  err_f32 = max_abs_diff(fdec.data(), fpre.data(), V);
        const uint32_t t1_fdec = argmax_f32(fdec.data(), V);
        const uint32_t t1_fpre = argmax_f32(fpre.data(), V);
        std::printf("  23-tok FP32-KV dec vs pre: cosine=%.6f  max_abs_err=%.4e  top1=(dec=%u, pre=%u)\n",
                    cos_f32, err_f32, t1_fdec, t1_fpre);
        if (cos_f32 < 0.99999 || t1_fdec != 90700u || t1_fpre != 90700u) {
            std::fprintf(stderr, "  FAIL: FP32-KV decode vs prefill mismatch!\n");
            all_ok = false;
        }
    }

    // ------------------------------------------------------------------------
    // Section 3 (Part A): Measure VRAM before & right after load() @ 8k HYBRID
    // ------------------------------------------------------------------------
    cudaDeviceSynchronize();
    size_t free_before = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_before, &total_vram) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaMemGetInfo before load\n");
        return 1;
    }

    auto gpu = mxw::create_cuda_engine();
    mxw::EngineConfig gcfg;
    gcfg.max_seq_len = 8192;
    gcfg.prefill_chunk_size = 128;
    gcfg.kv_dtype = mxw::KvCacheDtype::HYBRID;
    gcfg.device_id = 0;

    const auto t_load0 = std::chrono::steady_clock::now();
    if (!gpu->load(model_path, gcfg, &err)) {
        std::fprintf(stderr, "FAIL: CudaEngine::load(8192, HYBRID): %s\n", err.c_str());
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

    size_t free_after_load = 0;
    cudaMemGetInfo(&free_after_load, &total_vram);
    const mxw::EngineMemoryUsage mem = gpu->memory_usage();

    // ------------------------------------------------------------------------
    // Section 2 (GPU side): 23-tok decode, 23-tok prefill, 133-tok prefill, 16 greedy
    // ------------------------------------------------------------------------
    std::vector<float> gpu_dec23(V, 0.0f), gpu_pre23(V, 0.0f);
    for (uint32_t t = 0; t < T_gold; ++t) {
        if (!gpu->forward_token(gold_ids[t], t, t + 1 == T_gold, &err)) {
            std::fprintf(stderr, "  FAIL: GPU forward_token(%u): %s\n", t, err.c_str());
            return 1;
        }
    }
    gpu->copy_logits(gpu_dec23.data(), V);

    // 16 greedy tokens on GPU right from this state
    std::vector<uint32_t> gpu_greedy(16, 0u);
    {
        mxw::SamplingParams sp;
        sp.temperature = 0.0f;
        uint32_t cur = gpu->sample_next_token(sp);
        gpu_greedy[0] = cur;
        for (int s = 1; s < 16; ++s) {
            if (!gpu->forward_token(cur, T_gold + static_cast<uint32_t>(s - 1), true, &err)) {
                std::fprintf(stderr, "  FAIL: GPU greedy step %d: %s\n", s, err.c_str());
                return 1;
            }
            cur = gpu->sample_next_token(sp);
            gpu_greedy[s] = cur;
        }
    }

    // 23-token prefill
    gpu->reset_kv_cache();
    if (!gpu->prefill(gold_ids.data(), T_gold, 0, &err)) {
        std::fprintf(stderr, "  FAIL: GPU prefill(23): %s\n", err.c_str());
        return 1;
    }
    gpu->copy_logits(gpu_pre23.data(), V);

    const double cos_cpu_dec = cosine_sim(cpu_logits.data(), gpu_dec23.data(), V);
    const double cos_dec_pre = cosine_sim(gpu_dec23.data(), gpu_pre23.data(), V);
    const float  err_cpu_dec = max_abs_diff(cpu_logits.data(), gpu_dec23.data(), V);
    const float  err_dec_pre = max_abs_diff(gpu_dec23.data(), gpu_pre23.data(), V);
    const uint32_t top1_cpu  = argmax_f32(cpu_logits.data(), V);
    const uint32_t top1_dec  = argmax_f32(gpu_dec23.data(), V);
    const uint32_t top1_pre  = argmax_f32(gpu_pre23.data(), V);

    int greedy_matches = 0;
    for (int s = 0; s < 16; ++s) {
        if (cpu_greedy[s] == gpu_greedy[s]) ++greedy_matches;
    }

    // 133-token prefill (128 chunk + 5-token tail) vs 133 x forward_token
    std::vector<uint32_t> toks133(133);
    for (size_t i = 0; i < 133; ++i) toks133[i] = gold_ids[i % T_gold];
    std::vector<float> gpu_dec133(V, 0.0f), gpu_pre133(V, 0.0f);
    gpu->reset_kv_cache();
    for (uint32_t t = 0; t < 133; ++t) {
        if (!gpu->forward_token(toks133[t], t, t == 132, &err)) {
            std::fprintf(stderr, "  FAIL: GPU forward_token(133) at %u: %s\n", t, err.c_str());
            return 1;
        }
    }
    gpu->copy_logits(gpu_dec133.data(), V);

    gpu->reset_kv_cache();
    if (!gpu->prefill(toks133.data(), 133, 0, &err)) {
        std::fprintf(stderr, "  FAIL: GPU prefill(133): %s\n", err.c_str());
        return 1;
    }
    gpu->copy_logits(gpu_pre133.data(), V);
    const double cos_133 = cosine_sim(gpu_dec133.data(), gpu_pre133.data(), V);
    const float  err_133 = max_abs_diff(gpu_dec133.data(), gpu_pre133.data(), V);
    const uint32_t top1_dec133 = argmax_f32(gpu_dec133.data(), V);
    const uint32_t top1_pre133 = argmax_f32(gpu_pre133.data(), V);

    std::printf("  23-tok CPU vs GPU_decode : cosine=%.6f  max_abs_err=%.4e  top1=(cpu=%u, gpu=%u)\n",
                cos_cpu_dec, err_cpu_dec, top1_cpu, top1_dec);
    std::printf("  23-tok GPU_dec vs GPU_pre: cosine=%.6f  max_abs_err=%.4e  top1=(dec=%u, pre=%u)\n",
                cos_dec_pre, err_dec_pre, top1_dec, top1_pre);
    std::printf("  133-tok GPU_dec vs pre   : cosine=%.6f  max_abs_err=%.4e  top1=(dec=%u, pre=%u)\n",
                cos_133, err_133, top1_dec133, top1_pre133);
    std::printf("  16 greedy tokens match   : %d/16\n", greedy_matches);
    std::printf("    CPU: \"%s\"\n", tok.decode(cpu_greedy).c_str());
    std::printf("    GPU: \"%s\"\n", tok.decode(gpu_greedy).c_str());

    const bool sec2_ok = (cos_cpu_dec >= 0.9999) && (cos_dec_pre >= 0.999) &&
                         (cos_133 >= 0.998) &&
                         (top1_cpu == 90700u) && (top1_dec == 90700u) && (top1_pre == 90700u) &&
                         (top1_dec133 == top1_pre133) && (greedy_matches == 16);
    std::printf("  Section 2: %s\n", sec2_ok ? "PASS" : "FAIL");
    all_ok = all_ok && sec2_ok;

    // ------------------------------------------------------------------------
    // Section 4: K620 End-to-End Speed Baseline (max_seq = 8192, HYBRID KV)
    // ------------------------------------------------------------------------
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 4] Quadro K620 End-to-End Speed Baseline (8k HYBRID KV)\n");
    std::printf("====================================================================\n");
    {
        std::vector<uint32_t> bench_toks(8192);
        for (size_t i = 0; i < 8192; ++i) bench_toks[i] = gold_ids[i % T_gold];
        mxw::SamplingParams sp;
        sp.temperature = 0.0f;

        // pp128
        gpu->reset_kv_cache();
        auto t0 = std::chrono::steady_clock::now();
        if (!gpu->prefill(bench_toks.data(), 128, 0, &err)) {
            std::fprintf(stderr, "  FAIL: pp128: %s\n", err.c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        const double pp128_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  pp128      : %8.2f ms  (%7.2f tok/s)\n", pp128_ms, 128000.0 / pp128_ms);

        // pp512
        gpu->reset_kv_cache();
        t0 = std::chrono::steady_clock::now();
        if (!gpu->prefill(bench_toks.data(), 512, 0, &err)) {
            std::fprintf(stderr, "  FAIL: pp512: %s\n", err.c_str());
            return 1;
        }
        t1 = std::chrono::steady_clock::now();
        const double pp512_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  pp512      : %8.2f ms  (%7.2f tok/s)\n", pp512_ms, 512000.0 / pp512_ms);

        // tg128 (pos = 16..143)
        gpu->reset_kv_cache();
        if (!gpu->prefill(bench_toks.data(), 16, 0, &err)) return 1;
        uint32_t cur = gpu->sample_next_token(sp);
        t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 128; ++s) {
            if (!gpu->forward_token(cur, 16u + static_cast<uint32_t>(s), true, &err)) return 1;
            cur = gpu->sample_next_token(sp);
            if (cur == mxw::kInvalidToken) return 1;
        }
        t1 = std::chrono::steady_clock::now();
        const double tg128_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  tg128      : %8.2f ms/tok (%6.2f tok/s)  [total=%.1f ms]\n",
                    tg128_ms / 128.0, 128000.0 / tg128_ms, tg128_ms);

        // decode @ 4k (prefill 4096, then 32 steps pos=4096..4127)
        gpu->reset_kv_cache();
        if (!gpu->prefill(bench_toks.data(), 4096, 0, &err)) {
            std::fprintf(stderr, "  FAIL: prefill 4096: %s\n", err.c_str());
            return 1;
        }
        cur = gpu->sample_next_token(sp);
        t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 32; ++s) {
            if (!gpu->forward_token(cur, 4096u + static_cast<uint32_t>(s), true, &err)) return 1;
            cur = gpu->sample_next_token(sp);
            if (cur == mxw::kInvalidToken) return 1;
        }
        t1 = std::chrono::steady_clock::now();
        const double dec4k_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  decode@4k  : %8.2f ms/tok (%6.2f tok/s)  [32 steps]\n",
                    dec4k_ms / 32.0, 32000.0 / dec4k_ms);

        // decode @ 8k (advance 4128..8063, then 32 steps pos=8064..8095)
        if (!gpu->prefill(bench_toks.data() + 4128, 8064 - 4128, 4128, &err)) {
            std::fprintf(stderr, "  FAIL: prefill to 8064: %s\n", err.c_str());
            return 1;
        }
        cur = gpu->sample_next_token(sp);
        t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 32; ++s) {
            if (!gpu->forward_token(cur, 8064u + static_cast<uint32_t>(s), true, &err)) return 1;
            cur = gpu->sample_next_token(sp);
            if (cur == mxw::kInvalidToken) return 1;
        }
        t1 = std::chrono::steady_clock::now();
        const double dec8k_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<float> logits8k(V);
        gpu->copy_logits(logits8k.data(), V);
        const bool fin8k = all_finite(logits8k) && (cudaGetLastError() == cudaSuccess);
        std::printf("  decode@8k  : %8.2f ms/tok (%6.2f tok/s)  [32 steps, finite=%s]\n",
                    dec8k_ms / 32.0, 32000.0 / dec8k_ms, fin8k ? "YES" : "NO");
        if (!fin8k) {
            std::fprintf(stderr, "  FAIL: NaN/Inf or CUDA error at 8k decode!\n");
            all_ok = false;
        }
    }

    // ------------------------------------------------------------------------
    // Section 5: 5-Prompt English Sanity & 6.5k Passkey Retrieval Suite
    // ------------------------------------------------------------------------
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 5] 5-Prompt English Sanity & 6.5k Passkey Retrieval Suite\n");
    std::printf("====================================================================\n");
    {
        // Prompt 1: Factual English, No-Think
        const std::string p1 = build_chatml_prompt(
            "Explain in two concise sentences why Maxwell sm_50 GPUs require FP32 accumulators instead of native FP16.",
            false);
        size_t p1_pt = 0; int p1_gt = 0; double p1_pm = 0, p1_dm = 0;
        const std::string o1 = run_greedy_prompt(*gpu, tok, p1, 128, &p1_pt, &p1_gt, &p1_pm, &p1_dm);
        const bool ok1 = (o1.size() >= 30);
        std::printf("\n--- Prompt 1 (Factual English, No-Think) [prompt=%zu tok, gen=%d tok, %s] ---\n%s\n",
                    p1_pt, p1_gt, ok1 ? "PASS" : "FAIL", o1.c_str());
        all_ok = all_ok && ok1;

        // Prompt 2: Math Reasoning, Think enabled (greedy + standard 384-tok think budget)
        const std::string p2 = build_chatml_prompt(
            "Compute 37 * 43 step by step and state the final integer.", true);
        size_t p2_pt = 0; int p2_gt = 0;
        const std::string o2 = run_greedy_prompt(*gpu, tok, p2, 640, &p2_pt, &p2_gt,
                                                 nullptr, nullptr, /*presence_penalty=*/0.0f,
                                                 /*think_budget=*/384);
        const size_t end_think = o2.find("</think>");
        const std::string o2_after = (end_think != std::string::npos) ? o2.substr(end_think + 8) : "";
        const bool ok2 = (end_think != std::string::npos) && (o2_after.find("1591") != std::string::npos);
        std::printf("\n--- Prompt 2 (Math 37*43, Think enabled) [prompt=%zu tok, gen=%d tok, %s] ---\n%s\n",
                    p2_pt, p2_gt, ok2 ? "PASS" : "FAIL", o2.c_str());
        all_ok = all_ok && ok2;

        // Prompt 3: Python Code, No-Think
        const std::string p3 = build_chatml_prompt(
            "Write a clean Python function binary_search(arr, target) returning the index or -1.", false);
        size_t p3_pt = 0; int p3_gt = 0;
        const std::string o3 = run_greedy_prompt(*gpu, tok, p3, 256, &p3_pt, &p3_gt);
        const bool ok3 = (o3.find("def binary_search") != std::string::npos) &&
                         (o3.find("return") != std::string::npos);
        std::printf("\n--- Prompt 3 (Python binary_search, No-Think) [prompt=%zu tok, gen=%d tok, %s] ---\n%s\n",
                    p3_pt, p3_gt, ok3 ? "PASS" : "FAIL", o3.c_str());
        all_ok = all_ok && ok3;

        // Prompt 4: Tool-Call Formatting, Think enabled
        const std::string tool_sys =
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
            "{\"type\": \"function\", \"function\": {\"name\": \"web_search\", "
            "\"description\": \"Search the web for up-to-date information.\", "
            "\"parameters\": {\"type\": \"object\", \"properties\": {\"query\": "
            "{\"type\": \"string\", \"description\": \"The search query.\"}}, "
            "\"required\": [\"query\"]}}}\n"
            "</tools>\n\n"
            "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
            "value_1\n</parameter>\n<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\nthat can span\nmultiple lines\n"
            "</parameter>\n</function>\n</tool_call>\n\n"
            "<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> "
            "block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE "
            "the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your "
            "current knowledge and do not tell the user about function calls\n"
            "</IMPORTANT>";
        const std::string p4 = build_chatml_prompt(
            "What is the current latest Linux kernel release in 2026?", true, tool_sys);
        size_t p4_pt = 0; int p4_gt = 0;
        const std::string o4 = run_greedy_prompt(*gpu, tok, p4, 512, &p4_pt, &p4_gt);
        const bool ok4 = (o4.find("<tool_call>") != std::string::npos) &&
                         (o4.find("web_search") != std::string::npos) &&
                         (o4.find("</tool_call>") != std::string::npos);
        std::printf("\n--- Prompt 4 (Tool-Call web_search, Think enabled) [prompt=%zu tok, gen=%d tok, %s] ---\n%s\n",
                    p4_pt, p4_gt, ok4 ? "PASS" : "FAIL", o4.c_str());
        all_ok = all_ok && ok4;

        // Prompt 5: 6.5k Long-Context Passkey Retrieval, No-Think
        const char* fillers[] = {
            "The coastal observatory recorded calm winds, clear skies, and steady barometric pressure across the harbor throughout the morning shift.",
            "Engineers inspected the turbine bearings, calibrated the pressure gauges, and logged nominal thermal readings across all four cooling loops.",
            "In the municipal archive, librarians catalogued nineteenth-century shipping ledgers, railway timetables, and regional meteorological charts.",
            "Botanists surveyed the alpine meadow, noting early blossoms along the eastern ridge and documenting soil moisture after the spring thaw.",
            "During the quarterly review, the logistics coordinator compared freight transit times across rail, barge, and highway corridors.",
            "Astronomers aligned the refractor dome before dusk, checking tracking motors and verifying star catalog coordinates for the night run.",
            "Geologists collected basalt core samples along the canyon wall to study mineral veins formed during ancient volcanic episodes.",
            "The conservatory orchestra rehearsed two movements of the symphony while acoustic technicians adjusted microphone placement above the strings."
        };
        std::string doc = "Read the following archive log carefully and answer the question at the end.\n\n";
        int idx = 0;
        bool needle_inserted = false;
        while (true) {
            char line[256];
            std::snprintf(line, sizeof(line), "Entry %04d: %s\n", idx + 1, fillers[idx % 8]);
            doc += line;
            ++idx;
            if (!needle_inserted && (idx % 10 == 0)) {
                const size_t cur_toks = tok.encode(doc).size();
                if (cur_toks >= 1180) {
                    doc += "IMPORTANT RECORD: The secret vault passkey is 73924.\n";
                    needle_inserted = true;
                }
            }
            if (needle_inserted && (idx % 20 == 0)) {
                const size_t cur_toks = tok.encode(doc).size();
                if (cur_toks >= 6450) break;
            }
        }
        doc += "\nWhat is the secret vault passkey? Reply with the 5-digit number.";
        const std::string p5 = build_chatml_prompt(doc, false);
        size_t p5_pt = 0; int p5_gt = 0; double p5_pm = 0, p5_dm = 0;
        const std::string o5 = run_greedy_prompt(*gpu, tok, p5, 64, &p5_pt, &p5_gt, &p5_pm, &p5_dm);
        const bool ok5 = (o5.find("73924") != std::string::npos);
        std::printf("\n--- Prompt 5 (6.5k Passkey Retrieval, No-Think) [prompt=%zu tok, prefill=%.1fms, gen=%d tok, %s] ---\n%s\n",
                    p5_pt, p5_pm, p5_gt, ok5 ? "PASS" : "FAIL", o5.c_str());
        all_ok = all_ok && ok5;
    }

    // ------------------------------------------------------------------------
    // Section 3 (Part B): Final VRAM & Zero-Alloc Audit
    // ------------------------------------------------------------------------
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 3] Single-Arena VRAM & Zero-Alloc Audit (8k HYBRID KV)\n");
    std::printf("====================================================================\n");
    cudaDeviceSynchronize();
    size_t free_after_all = 0;
    cudaMemGetInfo(&free_after_all, &total_vram);

    const double w_mib   = to_mib(mem.weights_bytes);
    const double kv_mib  = to_mib(mem.kv_cache_bytes);
    const double act_mib = to_mib(mem.activations_bytes);
    const double tot_mib = to_mib(mem.total_bytes());
    const double used_mib = to_mib(total_vram - free_after_load);

    std::printf("  load_time         : %.2f s\n", load_s);
    std::printf("  weights_mib       : %.2f MiB\n", w_mib);
    std::printf("  kv_mib (incl SSM) : %.2f MiB\n", kv_mib);
    std::printf("  act_mib           : %.2f MiB\n", act_mib);
    std::printf("  arena_total_mib   : %.2f MiB  [gate <= 1868.00 MiB]\n", tot_mib);
    std::printf("  cudaMemGetInfo    : total=%.2f MiB  free_before=%.2f MiB  free_after_load=%.2f MiB  free_after_all=%.2f MiB  used=%.2f MiB\n",
                to_mib(total_vram), to_mib(free_before), to_mib(free_after_load),
                to_mib(free_after_all), used_mib);
    const bool vram_ok = (tot_mib <= 1868.00) && (free_after_all == free_after_load);
    std::printf("  zero_alloc_check  : %s (delta=%lld B)\n",
                (free_after_all == free_after_load) ? "PASS" : "FAIL",
                static_cast<long long>(free_after_load) - static_cast<long long>(free_after_all));
    std::printf("  Section 3: %s\n", vram_ok ? "PASS" : "FAIL");
    all_ok = all_ok && vram_ok;

    std::printf("\n=== test_qwen35_cuda: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
