// Phase 2B: End-to-End LFM3-1.7B Hybrid CUDA Verification & Quadro K620 Benchmarks.
// Verifies:
//  1. CUDA vs CPU reference (Prompt B, FP32 KV & INT8 KV): logits + top1=597 + 16/16 greedy tokens
//  2. Prefill vs Decode equivalence (count=1..7, 25, 133, multi-turn 13+135@13, SWA wraparound 275>256)
//  3. Recurrent State-Snapshot Rewind (CPU & CUDA): 25 -> save -> +300 overwrite -> restore -> exact match
//  4. K620 Benchmarks (INT8 KV): 4k (pp128, pp512, tg128, 2k, 4k, VRAM) + 16k (8k, 16k, VRAM) + 32k VRAM check
#define MXW_ENABLE_CUDA 1
#include "engine.h"
#include "mxw_loader.h"
#include "tokenizer.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

int query_nvidia_smi_mib() {
    FILE* p = popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!p) return -1;
    int mb = -1;
    if (fscanf(p, "%d", &mb) != 1) mb = -1;
    pclose(p);
    return mb;
}

double cuda_used_mib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1.0;
    return static_cast<double>(total_b - free_b) / 1048576.0;
}

uint32_t argmax_f32(const float* v, size_t n) {
    uint32_t best = 0;
    float bv = v[0];
    for (size_t i = 1; i < n; ++i) {
        if (v[i] > bv) { bv = v[i]; best = static_cast<uint32_t>(i); }
    }
    return best;
}

struct DiffStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double topk_max_abs = 0.0;
    double topk_max_rel = 0.0;
    bool   all_finite = true;
    bool   no_false_peak = true;
};

DiffStats compare_logits(const std::vector<float>& a, const std::vector<float>& b, size_t topk = 128) {
    DiffStats s;
    double max_ref = 1.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            s.all_finite = false;
            s.max_abs = 1e30;
            s.max_rel = 1e30;
            s.topk_max_abs = 1e30;
            s.topk_max_rel = 1e30;
            s.no_false_peak = false;
            return s;
        }
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > s.max_abs) s.max_abs = d;
        const double r = std::fabs(static_cast<double>(b[i]));
        if (r > max_ref) max_ref = r;
    }
    s.max_rel = s.max_abs / max_ref;

    const size_t k = std::min(topk, b.size());
    if (k > 0) {
        std::vector<size_t> ord(b.size());
        for (size_t i = 0; i < b.size(); ++i) ord[i] = i;
        std::partial_sort(ord.begin(), ord.begin() + k, ord.end(),
                          [&](size_t i, size_t j) { return b[i] > b[j]; });
        std::vector<uint8_t> in_top(b.size(), 0);
        for (size_t r = 0; r < k; ++r) {
            const size_t idx = ord[r];
            in_top[idx] = 1;
            const double d = std::fabs(static_cast<double>(a[idx]) - static_cast<double>(b[idx]));
            if (d > s.topk_max_abs) s.topk_max_abs = d;
        }
        s.topk_max_rel = s.topk_max_abs / max_ref;
        const float cutoff = b[ord[k - 1]];
        for (size_t i = 0; i < a.size(); ++i) {
            if (!in_top[i] && a[i] > cutoff + 1e-3f) {
                s.no_false_peak = false;
                break;
            }
        }
    }
    return s;
}

bool generate_greedy(mxw::InferenceEngine& eng,
                     uint32_t start_pos,
                     int n_tokens,
                     std::vector<uint32_t>& out,
                     std::string* err) {
    out.clear();
    mxw::SamplingParams sp;
    sp.temperature = 0.0f;
    uint32_t nxt = eng.sample_next_token(sp);
    if (nxt == mxw::kInvalidToken) { if (err) *err = "sample_next_token failed"; return false; }
    uint32_t pos = start_pos;
    for (int i = 0; i < n_tokens; ++i) {
        out.push_back(nxt);
        if (i + 1 < n_tokens) {
            if (!eng.forward_token(nxt, pos++, true, err)) return false;
            nxt = eng.sample_next_token(sp);
            if (nxt == mxw::kInvalidToken) { if (err) *err = "sample_next_token failed"; return false; }
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = "artifacts/lfm3-1.7b-qad.mxw";
    std::string model_dir  = "artifacts/lfm3-1.7b";
    bool skip_bench = false;
    bool skip_cpu_snap = false;
    bool verify_only = false;
    bool bench_longctx = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--skip-bench") skip_bench = true;
        else if (a == "--skip-cpu-snap") skip_cpu_snap = true;
        else if (a == "--verify-only") verify_only = true;
        else if (a == "--bench-longctx") bench_longctx = true;
    }

    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::fprintf(stderr, "FAIL: tokenizer load: %s\n", err.c_str());
        return 1;
    }

    const std::string prompt_b =
        "<|startoftext|><|im_start|>user\n"
        "\xC3\x9C" "bung 2026: Wie gro" "\xC3\x9F" " ist 3+5?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    const std::vector<uint32_t> prompt_ids = tok.encode(prompt_b);
    const std::string expected_greedy16 = "The user asks: \"\xC3\x9C" "bung 2026: Wie gro\xC3\x9F ist 3";

    std::printf("Model: %s (Prompt B: %zu tokens)\n", model_path.c_str(), prompt_ids.size());
    bool all_ok = true;

    if (bench_longctx) {
        std::printf("\n=== Long-Context A/B Benchmark (Decode 8k/16k + Verify B=1..4 @ pos=25, 8192, 16384) ===\n");
        // 1. Decode 8k / 16k with max_seq_len = 16384 (matching Section 4B)
        {
            auto gpu = mxw::create_cuda_engine();
            mxw::EngineConfig cfg;
            cfg.max_seq_len = 16384;
            cfg.prefill_chunk_size = 192;
            cfg.kv_dtype = mxw::KvCacheDtype::INT8;
            if (!gpu->load(model_path, cfg, &err)) {
                std::fprintf(stderr, "FAIL: 16k load: %s\n", err.c_str());
                return 1;
            }
            const auto m = gpu->memory_usage();
            std::printf("[16k VRAM] arena=%.2f MiB (weights=%.2f + kv+conv+snap=%.2f + act=%.2f)\n",
                        m.total_bytes() / 1048576.0, m.weights_bytes / 1048576.0,
                        m.kv_cache_bytes / 1048576.0, m.activations_bytes / 1048576.0);
            std::vector<uint32_t> long_toks(16384);
            for (size_t i = 0; i < long_toks.size(); ++i) long_toks[i] = prompt_ids[i % prompt_ids.size()];
            if (!gpu->prefill(long_toks.data(), 8192, 0, &err)) {
                std::fprintf(stderr, "FAIL prefill 8k: %s\n", err.c_str());
                return 1;
            }
            mxw::SamplingParams sp;
            sp.temperature = 0.0f;
            uint32_t tok_id = gpu->sample_next_token(sp);
            auto t0 = Clock::now();
            for (int i = 0; i < 64; ++i) {
                if (!gpu->forward_token(tok_id, 8192u + static_cast<uint32_t>(i), true, &err)) {
                    std::fprintf(stderr, "FAIL decode 8k: %s\n", err.c_str());
                    return 1;
                }
                tok_id = gpu->sample_next_token(sp);
            }
            const double dt_8k = elapsed_sec(t0);
            std::printf("  decode 8k  (64 tok @ pos=8192..8255):  %.3f s -> %.2f tok/s (%.2f ms/token)\n",
                        dt_8k, 64.0 / dt_8k, (dt_8k / 64.0) * 1000.0);

            if (!gpu->prefill(long_toks.data() + 8256, 16000 - 8256, 8256, &err)) {
                std::fprintf(stderr, "FAIL prefill 16k: %s\n", err.c_str());
                return 1;
            }
            tok_id = gpu->sample_next_token(sp);
            t0 = Clock::now();
            for (int i = 0; i < 64; ++i) {
                if (!gpu->forward_token(tok_id, 16000u + static_cast<uint32_t>(i), true, &err)) {
                    std::fprintf(stderr, "FAIL decode 16k: %s\n", err.c_str());
                    return 1;
                }
                tok_id = gpu->sample_next_token(sp);
            }
            const double dt_16k = elapsed_sec(t0);
            std::printf("  decode 16k (64 tok @ pos=16000..16063): %.3f s -> %.2f tok/s (%.2f ms/token)\n",
                        dt_16k, 64.0 / dt_16k, (dt_16k / 64.0) * 1000.0);
        }

        // 2. Verify B=1..4 @ pos = 25, 8192, 16384 (max_seq_len = 16448 so pos=16384+4 fits)
        {
            auto gpu = mxw::create_cuda_engine();
            mxw::EngineConfig cfg;
            cfg.max_seq_len = 16448;
            cfg.prefill_chunk_size = 192;
            cfg.kv_dtype = mxw::KvCacheDtype::INT8;
            if (!gpu->load(model_path, cfg, &err)) {
                std::fprintf(stderr, "FAIL: verify-longctx load: %s\n", err.c_str());
                return 1;
            }
            std::vector<uint32_t> long_toks(16384);
            for (size_t i = 0; i < long_toks.size(); ++i) long_toks[i] = prompt_ids[i % prompt_ids.size()];
            mxw::SamplingParams sp_g;
            sp_g.temperature = 0.0f;

            const int positions[3] = {static_cast<int>(prompt_ids.size()), 8192, 16384};
            int filled = 0;
            for (int pi = 0; pi < 3; ++pi) {
                const int target_pos = positions[pi];
                if (pi == 0) {
                    gpu->reset_kv_cache();
                    if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
                        std::fprintf(stderr, "FAIL prefill pos=%d: %s\n", target_pos, err.c_str());
                        return 1;
                    }
                    filled = target_pos;
                } else {
                    if (!gpu->prefill(long_toks.data() + filled, static_cast<size_t>(target_pos - filled),
                                      static_cast<uint32_t>(filled), &err)) {
                        std::fprintf(stderr, "FAIL prefill pos=%d: %s\n", target_pos, err.c_str());
                        return 1;
                    }
                    filled = target_pos;
                }
                uint32_t vtoks[4] = {
                    long_toks[0], long_toks[1], long_toks[2], long_toks[3]
                };
                constexpr int kWarm = 2;
                constexpr int kRuns = 16;
                double ms_b[5] = {};
                for (int r = 0; r < kWarm; ++r) {
                    gpu->forward_token(vtoks[0], static_cast<uint32_t>(target_pos), true, &err);
                    (void)gpu->sample_next_token(sp_g);
                }
                {
                    auto t0 = Clock::now();
                    for (int r = 0; r < kRuns; ++r) {
                        if (!gpu->forward_token(vtoks[0], static_cast<uint32_t>(target_pos), true, &err)) {
                            std::fprintf(stderr, "FAIL timing B=1 pos=%d: %s\n", target_pos, err.c_str());
                            return 1;
                        }
                        (void)gpu->sample_next_token(sp_g);
                    }
                    ms_b[1] = (elapsed_sec(t0) / kRuns) * 1000.0;
                }
                std::printf("  [Verify @ pos=%5d] B=1: %6.2f ms (1.00x)", target_pos, ms_b[1]);
                for (int B = 2; B <= 4; ++B) {
                    uint32_t sampled[4] = {};
                    for (int r = 0; r < kWarm; ++r) {
                        gpu->forward_verify_sample(vtoks, B, target_pos, sp_g, nullptr, 0, sampled, &err);
                        gpu->commit_verify(1, &err);
                    }
                    auto t0 = Clock::now();
                    for (int r = 0; r < kRuns; ++r) {
                        if (!gpu->forward_verify_sample(vtoks, B, target_pos, sp_g, nullptr, 0, sampled, &err) ||
                            !gpu->commit_verify(1, &err)) {
                            std::fprintf(stderr, "FAIL timing B=%d pos=%d: %s\n", B, target_pos, err.c_str());
                            return 1;
                        }
                    }
                    ms_b[B] = (elapsed_sec(t0) / kRuns) * 1000.0;
                    std::printf(" | B=%d: %6.2f ms (%.2fx)", B, ms_b[B], ms_b[B] / ms_b[1]);
                }
                std::printf("\n");
            }
        }
        std::printf("\nRESULT: PASS\n");
        return 0;
    }

    if (verify_only) {
        std::printf("\n=== SpecDec Verify-Only Suite (INT8 KV, B=2..4 Equivalence, Rollback k=0..3 @ pos=25 & 270, 24/24 Seed Identity, Long-Ctx @ 1024, Timing) ===\n");
        auto gpu = mxw::create_cuda_engine();
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 1536;
        cfg.prefill_chunk_size = 192;
        cfg.kv_dtype = mxw::KvCacheDtype::INT8;
        if (!gpu->load(model_path, cfg, &err)) {
            std::fprintf(stderr, "FAIL: CUDA load (verify-only): %s\n", err.c_str());
            return 1;
        }
        const auto m = gpu->memory_usage();
        std::printf("[VRAM max_seq=1536] arena=%.2f MiB (weights=%.2f + kv+conv+snap=%.2f + act=%.2f) supports_verify_batch=%s\n",
                    m.total_bytes() / 1048576.0, m.weights_bytes / 1048576.0,
                    m.kv_cache_bytes / 1048576.0, m.activations_bytes / 1048576.0,
                    gpu->supports_verify_batch() ? "true" : "false");
        if (!gpu->supports_verify_batch()) {
            std::fprintf(stderr, "FAIL: supports_verify_batch() returned false\n");
            return 1;
        }
        const size_t V = gpu->model_config().vocab_size;

        // 1. Exact Logit & Greedy Equivalence (B = 2, 3, 4) after Prompt B (pos = 25)
        std::printf("\n--- 1. Logit & Greedy Equivalence (B = 2, 3, 4 @ pos = %zu) ---\n", prompt_ids.size());
        gpu->reset_kv_cache();
        if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
            std::fprintf(stderr, "FAIL: prefill: %s\n", err.c_str());
            return 1;
        }
        // Build 4 sequential reference tokens + logits starting at pos = prompt_ids.size()
        const uint32_t base_pos = static_cast<uint32_t>(prompt_ids.size());
        mxw::SamplingParams sp_greedy;
        sp_greedy.temperature = 0.0f;
        uint32_t seq_in[4] = {};
        uint32_t seq_out[4] = {};
        std::vector<std::vector<float>> seq_logits(4, std::vector<float>(V));
        seq_in[0] = gpu->sample_next_token(sp_greedy);
        for (int b = 0; b < 4; ++b) {
            if (!gpu->forward_token(seq_in[b], base_pos + static_cast<uint32_t>(b), true, &err)) {
                std::fprintf(stderr, "FAIL: seq forward_token b=%d: %s\n", b, err.c_str());
                return 1;
            }
            if (!gpu->copy_logits(seq_logits[b].data(), V)) {
                std::fprintf(stderr, "FAIL: copy_logits b=%d\n", b);
                return 1;
            }
            seq_out[b] = gpu->sample_next_token(sp_greedy);
            if (b + 1 < 4) seq_in[b + 1] = seq_out[b];
        }

        // Also reference greedy with repetition_penalty + presence_penalty
        mxw::SamplingParams sp_pen;
        sp_pen.temperature = 0.0f;
        sp_pen.repetition_penalty = 1.15f;
        sp_pen.presence_penalty = 0.25f;
        uint32_t seq_pen_out[4] = {};
        gpu->reset_kv_cache();
        if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
            std::fprintf(stderr, "FAIL: prefill pen: %s\n", err.c_str());
            return 1;
        }
        for (int b = 0; b < 4; ++b) {
            if (!gpu->forward_token(seq_in[b], base_pos + static_cast<uint32_t>(b), true, &err)) {
                std::fprintf(stderr, "FAIL: seq pen forward_token b=%d: %s\n", b, err.c_str());
                return 1;
            }
            seq_pen_out[b] = gpu->sample_next_token(sp_pen);
        }

        for (int B = 2; B <= 4; ++B) {
            gpu->reset_kv_cache();
            if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
                std::fprintf(stderr, "FAIL: prefill B=%d: %s\n", B, err.c_str());
                return 1;
            }
            std::vector<float> vlogits(static_cast<size_t>(B) * V);
            if (!gpu->forward_verify_logits(seq_in, B, static_cast<int>(base_pos), vlogits.data(), &err)) {
                std::fprintf(stderr, "FAIL: forward_verify_logits B=%d: %s\n", B, err.c_str());
                return 1;
            }
            uint32_t sampled[4] = {};
            if (!gpu->forward_verify_sample(seq_in, B, static_cast<int>(base_pos), sp_greedy,
                                            nullptr, 0, sampled, &err)) {
                std::fprintf(stderr, "FAIL: forward_verify_sample B=%d: %s\n", B, err.c_str());
                return 1;
            }
            uint32_t sampled_pen[4] = {};
            if (!gpu->forward_verify_sample(seq_in, B, static_cast<int>(base_pos), sp_pen,
                                            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                            sampled_pen, &err)) {
                std::fprintf(stderr, "FAIL: forward_verify_sample(pen) B=%d: %s\n", B, err.c_str());
                return 1;
            }

            double worst_top128_rel = 0.0;
            bool top1_match = true;
            bool pen_match = true;
            bool finite_ok = true;
            for (int b = 0; b < B; ++b) {
                std::vector<float> vb(vlogits.begin() + static_cast<size_t>(b) * V,
                                      vlogits.begin() + static_cast<size_t>(b + 1) * V);
                const DiffStats ds = compare_logits(vb, seq_logits[b], 128);
                if (!ds.all_finite) finite_ok = false;
                if (ds.topk_max_rel > worst_top128_rel) worst_top128_rel = ds.topk_max_rel;
                const uint32_t v_top1 = argmax_f32(vb.data(), V);
                if (v_top1 != seq_out[b] || sampled[b] != seq_out[b]) top1_match = false;
                if (sampled_pen[b] != seq_pen_out[b]) pen_match = false;
            }
            // INT8 KV allows ±1 LSB quantization boundary flips (~1.6e-3); strict < 1e-4 is verified on FP32 KV below.
            const bool ok = finite_ok && top1_match && pen_match && (worst_top128_rel < 5e-3);
            if (!ok) all_ok = false;
            std::printf("  B=%d | top1=%s pen_top1=%s worst_top128_rel=%.4e [%s]\n",
                        B, top1_match ? "MATCH" : "DIFF", pen_match ? "MATCH" : "DIFF",
                        worst_top128_rel, ok ? "PASS" : "FAIL");
        }

        // 2. Rollback Test for ALL acceptance counts k = 0, 1, 2, 3 (n_commit = 1..4) at pos=25 AND pos=270 (SWA wrap)
        std::printf("\n--- 2. ShortConv + SWA Rollback Test (n_commit=1..4 @ pos=25 and pos=270) ---\n");
        std::vector<uint32_t> long_prompt(270);
        for (size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = prompt_ids[i % prompt_ids.size()];

        const int test_positions[2] = {static_cast<int>(prompt_ids.size()), 270};
        for (int p_idx = 0; p_idx < 2; ++p_idx) {
            const int p_len = test_positions[p_idx];
            const std::vector<uint32_t>& pre = (p_idx == 0) ? prompt_ids : long_prompt;

            // Compute ground-truth 4 accepted tokens at p_len
            gpu->reset_kv_cache();
            if (!gpu->prefill(pre.data(), pre.size(), 0, &err)) {
                std::fprintf(stderr, "FAIL: rollback prefill pos=%d: %s\n", p_len, err.c_str());
                return 1;
            }
            uint32_t true_toks[4] = {};
            true_toks[0] = gpu->sample_next_token(sp_greedy);
            for (int i = 0; i < 3; ++i) {
                if (!gpu->forward_token(true_toks[i], static_cast<uint32_t>(p_len + i), true, &err)) {
                    std::fprintf(stderr, "FAIL: rollback truth forward: %s\n", err.c_str());
                    return 1;
                }
                true_toks[i + 1] = gpu->sample_next_token(sp_greedy);
            }

            for (int k = 0; k < 4; ++k) {
                const int n_commit = k + 1;
                // Reference run: prefill(pre) -> forward_token(true_toks[0..k]) -> 16 greedy tokens
                gpu->reset_kv_cache();
                if (!gpu->prefill(pre.data(), pre.size(), 0, &err)) {
                    std::fprintf(stderr, "FAIL: ref prefill: %s\n", err.c_str());
                    return 1;
                }
                for (int i = 0; i < n_commit; ++i) {
                    if (!gpu->forward_token(true_toks[i], static_cast<uint32_t>(p_len + i), i + 1 == n_commit, &err)) {
                        std::fprintf(stderr, "FAIL: ref forward: %s\n", err.c_str());
                        return 1;
                    }
                }
                std::vector<uint32_t> ref_g16;
                if (!generate_greedy(*gpu, static_cast<uint32_t>(p_len + n_commit), 16, ref_g16, &err)) {
                    std::fprintf(stderr, "FAIL: ref greedy16: %s\n", err.c_str());
                    return 1;
                }

                // SpecDec verify + rollback run:
                // tokens[0..k] = true_toks[0..k], tokens[k+1..3] = deliberately wrong draft tokens
                uint32_t batch_toks[4] = {};
                for (int i = 0; i < 4; ++i) {
                    batch_toks[i] = (i <= k) ? true_toks[i] : ((true_toks[i] + 1337u + static_cast<uint32_t>(i)) % static_cast<uint32_t>(V));
                }
                gpu->reset_kv_cache();
                if (!gpu->prefill(pre.data(), pre.size(), 0, &err)) {
                    std::fprintf(stderr, "FAIL: spec prefill: %s\n", err.c_str());
                    return 1;
                }
                uint32_t sampled[4] = {};
                if (!gpu->forward_verify_sample(batch_toks, 4, p_len, sp_greedy, nullptr, 0, sampled, &err)) {
                    std::fprintf(stderr, "FAIL: spec verify: %s\n", err.c_str());
                    return 1;
                }
                if (!gpu->commit_verify(n_commit, &err)) {
                    std::fprintf(stderr, "FAIL: spec commit: %s\n", err.c_str());
                    return 1;
                }
                // Generate 16 tokens starting with sampled[k] (prediction for pos = p_len + n_commit)
                std::vector<uint32_t> spec_g16;
                spec_g16.reserve(16);
                uint32_t nxt = sampled[k];
                uint32_t cur_pos = static_cast<uint32_t>(p_len + n_commit);
                for (int i = 0; i < 16; ++i) {
                    spec_g16.push_back(nxt);
                    if (i + 1 < 16) {
                        if (!gpu->forward_token(nxt, cur_pos++, true, &err)) {
                            std::fprintf(stderr, "FAIL: post-commit forward_token: %s\n", err.c_str());
                            return 1;
                        }
                        nxt = gpu->sample_next_token(sp_greedy);
                    }
                }
                int match16 = 0;
                for (int i = 0; i < 16; ++i) if (spec_g16[i] == ref_g16[i]) ++match16;
                const bool ok = (match16 == 16);
                if (!ok) all_ok = false;
                std::printf("  pos=%3d k=%d (n_commit=%d/4) | post-commit greedy=%d/16 [%s]\n",
                            p_len, k, n_commit, match16, ok ? "PASS" : "FAIL");
            }
        }

        // 3. Real End-to-End Verify Timing (32 rounds each @ pos = 25)
        std::printf("\n--- 3. Real End-to-End Verify Timing (32 rounds @ pos = %zu) ---\n", prompt_ids.size());
        gpu->reset_kv_cache();
        if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
            std::fprintf(stderr, "FAIL: timing prefill: %s\n", err.c_str());
            return 1;
        }
        double ms_b[5] = {};
        constexpr int kWarmup = 4;
        constexpr int kRounds = 32;
        // B = 1 baseline: forward_token + sample_next_token @ pos=25
        for (int r = 0; r < kWarmup; ++r) {
            gpu->forward_token(seq_in[0], base_pos, true, &err);
            (void)gpu->sample_next_token(sp_greedy);
        }
        {
            auto t0 = Clock::now();
            for (int r = 0; r < kRounds; ++r) {
                if (!gpu->forward_token(seq_in[0], base_pos, true, &err)) {
                    std::fprintf(stderr, "FAIL: timing B=1: %s\n", err.c_str());
                    return 1;
                }
                (void)gpu->sample_next_token(sp_greedy);
            }
            ms_b[1] = (elapsed_sec(t0) / kRounds) * 1000.0;
        }
        std::printf("  B=1 (forward_token + sample)       : %6.2f ms/round (1.00x)\n", ms_b[1]);

        for (int B = 2; B <= 4; ++B) {
            uint32_t sampled[4] = {};
            for (int r = 0; r < kWarmup; ++r) {
                gpu->forward_verify_sample(seq_in, B, static_cast<int>(base_pos), sp_greedy, nullptr, 0, sampled, &err);
                gpu->commit_verify(1, &err);
            }
            auto t0 = Clock::now();
            for (int r = 0; r < kRounds; ++r) {
                if (!gpu->forward_verify_sample(seq_in, B, static_cast<int>(base_pos), sp_greedy, nullptr, 0, sampled, &err) ||
                    !gpu->commit_verify(1, &err)) {
                    std::fprintf(stderr, "FAIL: timing B=%d: %s\n", B, err.c_str());
                    return 1;
                }
            }
            ms_b[B] = (elapsed_sec(t0) / kRounds) * 1000.0;
            std::printf("  B=%d (forward_verify_sample+commit) : %6.2f ms/round (%.2fx)\n",
                        B, ms_b[B], ms_b[B] / ms_b[1]);
        }

        // 4. Deterministic 24/24 Seed-Identity Test (T=0.7, top_p=0.9, seed=42, deliberate mismatches / partial commits n_commit=1..B)
        std::printf("\n--- 4. 24/24 Seed-Identity Test (T=0.7, top_p=0.9, seed=42, B=2..4 vs B=1: top_k=40, top_k=0, penalties) ---\n");
        for (int pen_mode = 0; pen_mode < 4; ++pen_mode) {
            mxw::SamplingParams sp_seed;
            sp_seed.temperature = 0.7f;
            sp_seed.top_p = 0.9f;
            sp_seed.top_k = (pen_mode == 0 || pen_mode == 3) ? 40u : 0u;
            sp_seed.seed = 42;
            if (pen_mode == 2 || pen_mode == 3) {
                sp_seed.repetition_penalty = 1.1f;
                sp_seed.presence_penalty = 0.2f;
            }
            const char* mode_lbl = (pen_mode == 0) ? "top_k=40 (k_sample_candidates)"
                                 : (pen_mode == 1) ? "top_k=0  (k_sample)"
                                 : (pen_mode == 2) ? "top_k=0+pen (k_sample)"
                                                   : "top_k=40+pen (cand+pen)";

            // B=1 reference: 24 tokens
            constexpr int kSeedTokens = 24;
            std::vector<uint32_t> ref_toks(kSeedTokens);
            gpu->reset_kv_cache();
            if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
                std::fprintf(stderr, "FAIL: seed ref prefill: %s\n", err.c_str());
                return 1;
            }
            uint32_t cur = gpu->sample_next_token(sp_seed);
            ref_toks[0] = cur;
            for (int i = 1; i < kSeedTokens; ++i) {
                if (!gpu->forward_token(cur, base_pos + static_cast<uint32_t>(i - 1), true, &err)) {
                    std::fprintf(stderr, "FAIL: seed ref forward i=%d: %s\n", i, err.c_str());
                    return 1;
                }
                cur = gpu->sample_next_token(sp_seed);
                ref_toks[i] = cur;
            }

            for (int B = 2; B <= 4; ++B) {
                gpu->reset_kv_cache();
                if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
                    std::fprintf(stderr, "FAIL: seed B=%d prefill: %s\n", B, err.c_str());
                    return 1;
                }
                std::vector<uint32_t> spec_toks;
                spec_toks.reserve(kSeedTokens);
                uint32_t scur = gpu->sample_next_token(sp_seed);
                spec_toks.push_back(scur);
                int round = 0;
                int seen_commit_mask = 0;
                while (static_cast<int>(spec_toks.size()) < kSeedTokens) {
                    const int cur_pos = static_cast<int>(base_pos) + static_cast<int>(spec_toks.size()) - 1;
                    const int want_accept = round % B; // cycles n_commit = 1..B
                    uint32_t batch[4] = {};
                    batch[0] = scur;
                    for (int j = 1; j < B; ++j) {
                        const int idx = static_cast<int>(spec_toks.size()) - 1 + j;
                        const uint32_t truth = ref_toks[static_cast<size_t>(std::min(idx, kSeedTokens - 1))];
                        if (j <= want_accept && idx < kSeedTokens) {
                            batch[j] = truth;
                        } else {
                            batch[j] = (truth + 1337u + static_cast<uint32_t>(j)) % static_cast<uint32_t>(V);
                        }
                    }
                    uint32_t sampled[4] = {};
                    if (!gpu->forward_verify_sample(batch, B, cur_pos, sp_seed, nullptr, 0, sampled, &err)) {
                        std::fprintf(stderr, "FAIL: seed B=%d verify round=%d: %s\n", B, round, err.c_str());
                        return 1;
                    }
                    int n_accept = 0;
                    while (n_accept < B - 1 && sampled[n_accept] == batch[n_accept + 1]) ++n_accept;
                    const int n_commit = n_accept + 1;
                    seen_commit_mask |= (1 << n_commit);
                    if (!gpu->commit_verify(n_commit, &err)) {
                        std::fprintf(stderr, "FAIL: seed B=%d commit round=%d: %s\n", B, round, err.c_str());
                        return 1;
                    }
                    for (int j = 0; j < n_commit && static_cast<int>(spec_toks.size()) < kSeedTokens; ++j) {
                        spec_toks.push_back(sampled[j]);
                    }
                    scur = sampled[n_commit - 1];
                    ++round;
                }
                int match24 = 0;
                for (int i = 0; i < kSeedTokens; ++i) {
                    if (spec_toks[i] == ref_toks[i]) ++match24;
                }
                const bool ok = (match24 == kSeedTokens);
                if (!ok) all_ok = false;
                std::printf("  %-28s | B=%d | %2d/%d match (rounds=%d, commit_mask=0x%x) [%s]\n",
                            mode_lbl, B, match24, kSeedTokens, round, seen_commit_mask, ok ? "PASS" : "FAIL");
            }
        }

        // 5. Long-Context Verify Logit Check @ pos = 1024 (exercises Split-K Verify Attention)
        std::printf("\n--- 5. Long-Context Verify Logit Equivalence (B = 2, 3, 4 @ pos = 1024) ---\n");
        {
            constexpr int kLongPos = 1024;
            std::vector<uint32_t> p1024(kLongPos);
            for (int i = 0; i < kLongPos; ++i) p1024[i] = prompt_ids[static_cast<size_t>(i) % prompt_ids.size()];

            gpu->reset_kv_cache();
            if (!gpu->prefill(p1024.data(), p1024.size(), 0, &err)) {
                std::fprintf(stderr, "FAIL: prefill 1024: %s\n", err.c_str());
                return 1;
            }
            uint32_t lseq_in[4] = {};
            uint32_t lseq_out[4] = {};
            std::vector<std::vector<float>> lseq_logits(4, std::vector<float>(V));
            lseq_in[0] = gpu->sample_next_token(sp_greedy);
            for (int b = 0; b < 4; ++b) {
                if (!gpu->forward_token(lseq_in[b], static_cast<uint32_t>(kLongPos + b), true, &err)) {
                    std::fprintf(stderr, "FAIL: long seq forward b=%d: %s\n", b, err.c_str());
                    return 1;
                }
                if (!gpu->copy_logits(lseq_logits[b].data(), V)) {
                    std::fprintf(stderr, "FAIL: long copy_logits b=%d\n", b);
                    return 1;
                }
                lseq_out[b] = gpu->sample_next_token(sp_greedy);
                if (b + 1 < 4) lseq_in[b + 1] = lseq_out[b];
            }

            for (int B = 2; B <= 4; ++B) {
                gpu->reset_kv_cache();
                if (!gpu->prefill(p1024.data(), p1024.size(), 0, &err)) {
                    std::fprintf(stderr, "FAIL: prefill 1024 B=%d: %s\n", B, err.c_str());
                    return 1;
                }
                std::vector<float> vlogits(static_cast<size_t>(B) * V);
                if (!gpu->forward_verify_logits(lseq_in, B, kLongPos, vlogits.data(), &err)) {
                    std::fprintf(stderr, "FAIL: forward_verify_logits 1024 B=%d: %s\n", B, err.c_str());
                    return 1;
                }
                uint32_t sampled[4] = {};
                if (!gpu->forward_verify_sample(lseq_in, B, kLongPos, sp_greedy, nullptr, 0, sampled, &err)) {
                    std::fprintf(stderr, "FAIL: forward_verify_sample 1024 B=%d: %s\n", B, err.c_str());
                    return 1;
                }
                double worst_rel = 0.0;
                bool top1_ok = true;
                bool fin_ok = true;
                for (int b = 0; b < B; ++b) {
                    std::vector<float> vb(vlogits.begin() + static_cast<size_t>(b) * V,
                                          vlogits.begin() + static_cast<size_t>(b + 1) * V);
                    const DiffStats ds = compare_logits(vb, lseq_logits[b], 128);
                    if (!ds.all_finite) fin_ok = false;
                    if (ds.topk_max_rel > worst_rel) worst_rel = ds.topk_max_rel;
                    if (argmax_f32(vb.data(), V) != lseq_out[b] || sampled[b] != lseq_out[b]) top1_ok = false;
                }
                const bool ok = fin_ok && top1_ok && (worst_rel < 5e-3);
                if (!ok) all_ok = false;
                std::printf("  B=%d @ pos=1024 | top1=%s worst_top128_rel=%.4e [%s]\n",
                            B, top1_ok ? "MATCH" : "DIFF", worst_rel, ok ? "PASS" : "FAIL");
            }
        }

        // 6. Release INT8 engine and verify FP32 KV B=4 exact equivalence (< 1e-4)
        gpu.reset();
        {
            auto gpu_f32 = mxw::create_cuda_engine();
            mxw::EngineConfig cfg_f32 = cfg;
            cfg_f32.kv_dtype = mxw::KvCacheDtype::FP32;
            if (!gpu_f32->load(model_path, cfg_f32, &err)) {
                std::fprintf(stderr, "FAIL: CUDA FP32 load: %s\n", err.c_str());
                return 1;
            }
            gpu_f32->reset_kv_cache();
            gpu_f32->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err);
            std::vector<std::vector<float>> f32_seq(4, std::vector<float>(V));
            for (int b = 0; b < 4; ++b) {
                gpu_f32->forward_token(seq_in[b], base_pos + static_cast<uint32_t>(b), true, &err);
                gpu_f32->copy_logits(f32_seq[b].data(), V);
            }
            gpu_f32->reset_kv_cache();
            gpu_f32->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err);
            std::vector<float> f32_vlog(4 * V);
            gpu_f32->forward_verify_logits(seq_in, 4, static_cast<int>(base_pos), f32_vlog.data(), &err);
            double w_rel = 0.0;
            bool t1_ok = true;
            for (int b = 0; b < 4; ++b) {
                std::vector<float> vb(f32_vlog.begin() + static_cast<size_t>(b) * V,
                                      f32_vlog.begin() + static_cast<size_t>(b + 1) * V);
                const DiffStats ds = compare_logits(vb, f32_seq[b], 128);
                if (ds.topk_max_rel > w_rel) w_rel = ds.topk_max_rel;
                if (argmax_f32(vb.data(), V) != argmax_f32(f32_seq[b].data(), V)) t1_ok = false;
            }
            const bool f32_ok = t1_ok && (w_rel < 1e-4);
            if (!f32_ok) all_ok = false;
            std::printf("\n--- 6. FP32 KV Exact Check (B = 4 @ pos = %zu) ---\n", prompt_ids.size());
            std::printf("  B=4 (FP32 KV) | top1=%s worst_top128_rel=%.4e [%s]\n",
                        t1_ok ? "MATCH" : "DIFF", w_rel, f32_ok ? "PASS" : "FAIL");
        }

        std::printf("\nRESULT: %s\n", all_ok ? "PASS" : "FAIL");
        return all_ok ? 0 : 1;
    }

    // =========================================================================
    // 1. CUDA vs CPU Reference (Prompt B, FP32 KV & INT8 KV)
    // =========================================================================
    std::printf("\n=== 1. CUDA vs CPU Reference (Prompt B, FP32 KV & INT8 KV) ===\n");
    for (int mode = 0; mode < 2; ++mode) {
        const auto kv_dt = (mode == 0) ? mxw::KvCacheDtype::FP32 : mxw::KvCacheDtype::INT8;
        const char* label = (mode == 0) ? "FP32 KV" : "INT8 KV";

        auto cpu = mxw::create_cpu_engine();
        auto gpu = mxw::create_cuda_engine();
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 128;
        cfg.prefill_chunk_size = 192;
        cfg.kv_dtype = kv_dt;
        if (!cpu->load(model_path, cfg, &err)) {
            std::fprintf(stderr, "FAIL: CPU load (%s): %s\n", label, err.c_str());
            return 1;
        }
        if (!gpu->load(model_path, cfg, &err)) {
            std::fprintf(stderr, "FAIL: CUDA load (%s): %s\n", label, err.c_str());
            return 1;
        }
        const size_t V = cpu->model_config().vocab_size;

        // Run prompt token-by-token on both CPU and CUDA
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const bool last = (i + 1 == prompt_ids.size());
            if (!cpu->forward_token(prompt_ids[i], static_cast<uint32_t>(i), last, &err) ||
                !gpu->forward_token(prompt_ids[i], static_cast<uint32_t>(i), last, &err)) {
                std::fprintf(stderr, "FAIL: forward_token (%s): %s\n", label, err.c_str());
                return 1;
            }
        }
        std::vector<float> cpu_logits(V), gpu_logits(V);
        if (!cpu->copy_logits(cpu_logits.data(), V) || !gpu->copy_logits(gpu_logits.data(), V)) {
            std::fprintf(stderr, "FAIL: copy_logits (%s)\n", label);
            return 1;
        }
        const DiffStats st = compare_logits(gpu_logits, cpu_logits);
        const uint32_t cpu_top1 = argmax_f32(cpu_logits.data(), V);
        const uint32_t gpu_top1 = argmax_f32(gpu_logits.data(), V);

        std::vector<uint32_t> cpu_g16, gpu_g16;
        if (!generate_greedy(*cpu, static_cast<uint32_t>(prompt_ids.size()), 16, cpu_g16, &err) ||
            !generate_greedy(*gpu, static_cast<uint32_t>(prompt_ids.size()), 16, gpu_g16, &err)) {
            std::fprintf(stderr, "FAIL: greedy gen (%s): %s\n", label, err.c_str());
            return 1;
        }
        int match16 = 0;
        for (int i = 0; i < 16; ++i) if (cpu_g16[i] == gpu_g16[i]) ++match16;
        const std::string gpu_text = tok.decode(gpu_g16);
        const bool text_ok = (gpu_text == expected_greedy16);
        bool is_planar_lmhead = false;
        {
            mxw::MxwFile mf;
            std::string tmp_err;
            if (mf.open(model_path, &tmp_err)) {
                const MxwTensorDesc* emb = mf.find_tensor(MXW_TENSOR_EMBED_TOKENS, -1);
                const MxwTensorDesc* lmh = mf.find_tensor(MXW_TENSOR_LM_HEAD, -1);
                const MxwTensorDesc* hd  = lmh ? lmh : emb;
                if (hd && hd->dtype == MXW_DTYPE_Q8_SP_F16) is_planar_lmhead = true;
            }
        }
        const bool tol_ok = is_planar_lmhead
                                ? ((mode == 0 ? (st.topk_max_rel < 1e-4) : (st.topk_max_rel < 5e-2)) &&
                                   st.no_false_peak && (st.max_rel < 5e-2))
                                : ((mode == 0) ? (st.max_rel < 1e-4) : (st.max_rel < 5e-2));
        const bool ok = st.all_finite && tol_ok && (cpu_top1 == 597u) && (gpu_top1 == 597u) &&
                        (match16 == 16) && text_ok;
        if (!ok) all_ok = false;
        if (is_planar_lmhead) {
            std::printf("  [%s] top128_abs=%.4e top128_rel=%.4e tail_rel=%.4e no_peak=%s top1=(cpu:%u,gpu:%u,exp:597) greedy=%d/16 text=%s [%s]\n",
                        label, st.topk_max_abs, st.topk_max_rel, st.max_rel,
                        st.no_false_peak ? "OK" : "FAIL",
                        cpu_top1, gpu_top1, match16,
                        text_ok ? "MATCH" : "DIFF", ok ? "PASS" : "FAIL");
        } else {
            std::printf("  [%s] max_abs=%.4e max_rel=%.4e top1=(cpu:%u,gpu:%u,exp:597) greedy=%d/16 text=%s [%s]\n",
                        label, st.max_abs, st.max_rel, cpu_top1, gpu_top1, match16,
                        text_ok ? "MATCH" : "DIFF", ok ? "PASS" : "FAIL");
        }
        std::printf("           CUDA greedy16: \"%s\"\n", gpu_text.c_str());
    }

    // =========================================================================
    // 2. Prefill vs Decode Equivalence (FP32 KV & INT8 KV, incl. SWA Wraparound > 270)
    // =========================================================================
    std::printf("\n=== 2. Prefill vs Decode Equivalence (count=1..7, 25, 133, multi-turn, SWA wrap 275>256) ===\n");
    for (int mode = 0; mode < 2; ++mode) {
        const auto kv_dt = (mode == 0) ? mxw::KvCacheDtype::FP32 : mxw::KvCacheDtype::INT8;
        const char* label = (mode == 0) ? "FP32 KV" : "INT8 KV";

        auto gpu = mxw::create_cuda_engine();
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 512;
        cfg.prefill_chunk_size = 192;
        cfg.kv_dtype = kv_dt;
        if (!gpu->load(model_path, cfg, &err)) {
            std::fprintf(stderr, "FAIL: CUDA load (%s): %s\n", label, err.c_str());
            return 1;
        }
        const size_t V = gpu->model_config().vocab_size;

        // Build 275-token test sequence by repeating Prompt B
        std::vector<uint32_t> long_seq(275);
        for (size_t i = 0; i < long_seq.size(); ++i) long_seq[i] = prompt_ids[i % prompt_ids.size()];

        auto check_case = [&](const char* cname, const std::vector<uint32_t>& seq, int split_pos) {
            // Sequential forward_token reference
            gpu->reset_kv_cache();
            for (size_t i = 0; i < seq.size(); ++i) {
                if (!gpu->forward_token(seq[i], static_cast<uint32_t>(i), i + 1 == seq.size(), &err)) {
                    std::fprintf(stderr, "FAIL: seq %s: %s\n", cname, err.c_str());
                    std::exit(1);
                }
            }
            std::vector<float> seq_logits(V), pre_logits(V);
            gpu->copy_logits(seq_logits.data(), V);
            std::vector<uint32_t> seq_g16, pre_g16;
            generate_greedy(*gpu, static_cast<uint32_t>(seq.size()), 16, seq_g16, &err);

            // Chunked prefill
            gpu->reset_kv_cache();
            if (split_pos > 0) {
                if (!gpu->prefill(seq.data(), static_cast<size_t>(split_pos), 0, &err) ||
                    !gpu->prefill(seq.data() + split_pos, seq.size() - static_cast<size_t>(split_pos),
                                  static_cast<uint32_t>(split_pos), &err)) {
                    std::fprintf(stderr, "FAIL: multi-prefill %s: %s\n", cname, err.c_str());
                    std::exit(1);
                }
            } else {
                if (!gpu->prefill(seq.data(), seq.size(), 0, &err)) {
                    std::fprintf(stderr, "FAIL: prefill %s: %s\n", cname, err.c_str());
                    std::exit(1);
                }
            }
            gpu->copy_logits(pre_logits.data(), V);
            generate_greedy(*gpu, static_cast<uint32_t>(seq.size()), 16, pre_g16, &err);

            const DiffStats ds = compare_logits(pre_logits, seq_logits);
            const uint32_t t_seq = argmax_f32(seq_logits.data(), V);
            const uint32_t t_pre = argmax_f32(pre_logits.data(), V);
            int gm = 0;
            for (int i = 0; i < 16; ++i) if (seq_g16[i] == pre_g16[i]) ++gm;
            const bool tol_ok = (mode == 0) ? (ds.max_rel < 1e-4) : true;
            const bool ok = ds.all_finite && tol_ok && (t_seq == t_pre) && (gm == 16);
            if (!ok) all_ok = false;
            std::printf("  [%s] %-18s | max_abs=%.3e max_rel=%.3e top1=(%u vs %u) greedy=%d/16 [%s]\n",
                        label, cname, ds.max_abs, ds.max_rel, t_pre, t_seq, gm, ok ? "PASS" : "FAIL");
        };

        const int counts[] = {1, 2, 3, 4, 5, 6, 7, 25, 133, 275};
        for (int c : counts) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "count=%d", c);
            std::vector<uint32_t> sub(long_seq.begin(), long_seq.begin() + c);
            check_case(buf, sub, 0);
        }
        {
            std::vector<uint32_t> sub(long_seq.begin(), long_seq.begin() + 148);
            check_case("multi(13+135@13)", sub, 13);
        }
        {
            check_case("swa(270+5@270)", long_seq, 270);
        }
    }

    // =========================================================================
    // 3. Recurrent State-Snapshot Rewind Test (CUDA FP32/INT8 & CPU INT8)
    // =========================================================================
    std::printf("\n=== 3. Recurrent State-Snapshot Rewind Test (25 -> save -> +300 overwrite -> restore) ===\n");
    {
        // Build 300 distractor tokens (overwrites both conv_state[6] and full SWA ring W=256!)
        std::vector<uint32_t> detour(300);
        for (size_t i = 0; i < detour.size(); ++i) detour[i] = 1000u + static_cast<uint32_t>((i * 37u) % 50000u);
        const std::vector<uint32_t> followup = {597u, 1234u, 5678u};

        auto run_snapshot_test = [&](const char* label, std::unique_ptr<mxw::InferenceEngine> eng, mxw::KvCacheDtype kv_dt) {
            mxw::EngineConfig cfg;
            cfg.max_seq_len = 512;
            cfg.prefill_chunk_size = 192;
            cfg.kv_dtype = kv_dt;
            if (!eng->load(model_path, cfg, &err)) {
                std::fprintf(stderr, "FAIL: snapshot load (%s): %s\n", label, err.c_str());
                all_ok = false;
                return;
            }
            const size_t V = eng->model_config().vocab_size;

            // Control run: prefill 25 -> continue directly with followup @ pos 25 + 16 greedy
            if (!eng->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
                std::fprintf(stderr, "FAIL: snapshot control prefill (%s): %s\n", label, err.c_str());
                all_ok = false;
                return;
            }
            uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
            for (size_t i = 0; i < followup.size(); ++i) {
                if (!eng->forward_token(followup[i], pos++, i + 1 == followup.size(), &err)) {
                    std::fprintf(stderr, "FAIL: snapshot control followup (%s): %s\n", label, err.c_str());
                    all_ok = false;
                    return;
                }
            }
            std::vector<float> ctrl_logits(V), rew_logits(V);
            eng->copy_logits(ctrl_logits.data(), V);
            std::vector<uint32_t> ctrl_g16, rew_g16;
            generate_greedy(*eng, pos, 16, ctrl_g16, &err);

            // Rewind run: reset -> prefill 25 -> save -> +300 detour -> restore -> followup @ pos 25 + 16 greedy
            eng->reset_kv_cache();
            if (eng->restore_state_snapshot()) {
                std::fprintf(stderr, "FAIL: restore_state_snapshot should fail before save (%s)\n", label);
                all_ok = false;
                return;
            }
            if (!eng->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
                std::fprintf(stderr, "FAIL: snapshot prefill (%s): %s\n", label, err.c_str());
                all_ok = false;
                return;
            }
            if (!eng->save_state_snapshot()) {
                std::fprintf(stderr, "FAIL: save_state_snapshot (%s)\n", label);
                all_ok = false;
                return;
            }
            // Overwrite conv_state + SWA ring with 300 tokens (prefill on CUDA, compute_logits=false loop on CPU)
            const uint32_t detour_start = static_cast<uint32_t>(prompt_ids.size());
            if (eng->backend_kind() == mxw::BackendKind::CUDA) {
                if (!eng->prefill(detour.data(), detour.size(), detour_start, &err)) {
                    std::fprintf(stderr, "FAIL: snapshot detour prefill (%s): %s\n", label, err.c_str());
                    all_ok = false;
                    return;
                }
            } else {
                for (size_t i = 0; i < detour.size(); ++i) {
                    if (!eng->forward_token(detour[i], detour_start + static_cast<uint32_t>(i), false, &err)) {
                        std::fprintf(stderr, "FAIL: snapshot CPU detour (%s): %s\n", label, err.c_str());
                        all_ok = false;
                        return;
                    }
                }
            }
            if (!eng->restore_state_snapshot()) {
                std::fprintf(stderr, "FAIL: restore_state_snapshot (%s)\n", label);
                all_ok = false;
                return;
            }
            pos = static_cast<uint32_t>(prompt_ids.size());
            for (size_t i = 0; i < followup.size(); ++i) {
                if (!eng->forward_token(followup[i], pos++, i + 1 == followup.size(), &err)) {
                    std::fprintf(stderr, "FAIL: snapshot rewind followup (%s): %s\n", label, err.c_str());
                    all_ok = false;
                    return;
                }
            }
            eng->copy_logits(rew_logits.data(), V);
            generate_greedy(*eng, pos, 16, rew_g16, &err);

            const DiffStats ds = compare_logits(rew_logits, ctrl_logits);
            int gm = 0;
            for (int i = 0; i < 16; ++i) if (ctrl_g16[i] == rew_g16[i]) ++gm;
            const bool ok = ds.all_finite && (ds.max_abs == 0.0) && (gm == 16);
            if (!ok) all_ok = false;
            std::printf("  [%-10s] max_abs=%.3e max_rel=%.3e greedy=%d/16 [%s]\n",
                        label, ds.max_abs, ds.max_rel, gm, ok ? "PASS" : "FAIL");
        };

        run_snapshot_test("CUDA FP32", mxw::create_cuda_engine(), mxw::KvCacheDtype::FP32);
        run_snapshot_test("CUDA INT8", mxw::create_cuda_engine(), mxw::KvCacheDtype::INT8);
        if (!skip_cpu_snap) {
            run_snapshot_test("CPU  INT8", mxw::create_cpu_engine(), mxw::KvCacheDtype::INT8);
        } else {
            std::printf("  [CPU  INT8] SKIP (--skip-cpu-snap)\n");
        }
    }

    // =========================================================================
    // 4. Quadro K620 Benchmarks (INT8 KV): 4k, 16k, 32k VRAM & Speed
    // =========================================================================
    if (!skip_bench) {
        std::printf("\n=== 4. Quadro K620 Benchmarks (LFM3-1.7B-QAD, INT8 KV) ===\n");
        const int smi_idle = query_nvidia_smi_mib();
        const double mem_idle = cuda_used_mib();

        // 4A. max_seq = 4096: VRAM, pp128, pp512, tg128, 2k, 4k
        {
            auto gpu = mxw::create_cuda_engine();
            mxw::EngineConfig cfg;
            cfg.max_seq_len = 4096;
            cfg.prefill_chunk_size = 192;
            cfg.kv_dtype = mxw::KvCacheDtype::INT8;
            if (!gpu->load(model_path, cfg, &err)) {
                std::fprintf(stderr, "FAIL: 4k load: %s\n", err.c_str());
                return 1;
            }
            const auto m = gpu->memory_usage();
            const double delta_mib = cuda_used_mib() - mem_idle;
            const int smi_mib = query_nvidia_smi_mib();
            std::printf("[4k VRAM] arena=%.2f MiB (weights=%.2f + kv+conv+snap=%.2f + act=%.2f) | "
                        "cudaMemGetInfo delta=%.1f MiB | nvidia-smi=%d MiB (idle %d)\n",
                        m.total_bytes() / 1048576.0, m.weights_bytes / 1048576.0,
                        m.kv_cache_bytes / 1048576.0, m.activations_bytes / 1048576.0,
                        delta_mib, smi_mib, smi_idle);
            if (m.total_bytes() / 1048576.0 > 1760.0) all_ok = false;

            // Prepare deterministic prompt tokens
            std::vector<uint32_t> bench_toks(4096);
            for (size_t i = 0; i < bench_toks.size(); ++i) bench_toks[i] = prompt_ids[i % prompt_ids.size()];

            // Warmup + pp128 (3 runs)
            gpu->reset_kv_cache();
            gpu->prefill(bench_toks.data(), 128, 0, &err);
            double pp128_sum = 0.0, pp128_best = 1e9;
            for (int r = 0; r < 3; ++r) {
                gpu->reset_kv_cache();
                auto t0 = Clock::now();
                if (!gpu->prefill(bench_toks.data(), 128, 0, &err)) { std::fprintf(stderr, "FAIL pp128: %s\n", err.c_str()); return 1; }
                const double dt = elapsed_sec(t0);
                pp128_sum += dt;
                pp128_best = std::min(pp128_best, dt);
            }
            std::printf("  pp128: avg=%.3f s (%.2f tok/s), best=%.3f s (%.2f tok/s)\n",
                        pp128_sum / 3.0, 128.0 / (pp128_sum / 3.0), pp128_best, 128.0 / pp128_best);

            // pp512 (3 runs)
            double pp512_sum = 0.0, pp512_best = 1e9;
            for (int r = 0; r < 3; ++r) {
                gpu->reset_kv_cache();
                auto t0 = Clock::now();
                if (!gpu->prefill(bench_toks.data(), 512, 0, &err)) { std::fprintf(stderr, "FAIL pp512: %s\n", err.c_str()); return 1; }
                const double dt = elapsed_sec(t0);
                pp512_sum += dt;
                pp512_best = std::min(pp512_best, dt);
            }
            std::printf("  pp512: avg=%.3f s (%.2f tok/s), best=%.3f s (%.2f tok/s)\n",
                        pp512_sum / 3.0, 512.0 / (pp512_sum / 3.0), pp512_best, 512.0 / pp512_best);

            // tg128 (pos 25..152)
            gpu->reset_kv_cache();
            gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err);
            mxw::SamplingParams sp;
            sp.temperature = 0.0f;
            uint32_t tok_id = gpu->sample_next_token(sp);
            auto t0 = Clock::now();
            for (int i = 0; i < 128; ++i) {
                if (!gpu->forward_token(tok_id, static_cast<uint32_t>(prompt_ids.size() + i), true, &err)) {
                    std::fprintf(stderr, "FAIL tg128: %s\n", err.c_str());
                    return 1;
                }
                tok_id = gpu->sample_next_token(sp);
            }
            const double dt_tg128 = elapsed_sec(t0);
            std::printf("  tg128 (pos 25..152): %.3f s -> %.2f tok/s (%.2f ms/token)\n",
                        dt_tg128, 128.0 / dt_tg128, (dt_tg128 / 128.0) * 1000.0);

            // Fill to 2k via chunked prefill, measure 64 decode tokens @ pos 2048..2111
            gpu->reset_kv_cache();
            if (!gpu->prefill(bench_toks.data(), 2048, 0, &err)) { std::fprintf(stderr, "FAIL prefill 2k: %s\n", err.c_str()); return 1; }
            tok_id = gpu->sample_next_token(sp);
            t0 = Clock::now();
            for (int i = 0; i < 64; ++i) {
                if (!gpu->forward_token(tok_id, 2048u + static_cast<uint32_t>(i), true, &err)) {
                    std::fprintf(stderr, "FAIL decode 2k: %s\n", err.c_str());
                    return 1;
                }
                tok_id = gpu->sample_next_token(sp);
            }
            const double dt_2k = elapsed_sec(t0);
            std::printf("  decode 2k (64 tok @ pos=2048..2111): %.3f s -> %.2f tok/s (%.2f ms/token)\n",
                        dt_2k, 64.0 / dt_2k, (dt_2k / 64.0) * 1000.0);

            // Fill remaining to 4000, measure 64 decode tokens @ pos 4000..4063 + finite check @ 4095
            if (!gpu->prefill(bench_toks.data() + 2112, 4000 - 2112, 2112, &err)) {
                std::fprintf(stderr, "FAIL prefill 4k: %s\n", err.c_str());
                return 1;
            }
            tok_id = gpu->sample_next_token(sp);
            t0 = Clock::now();
            for (int i = 0; i < 64; ++i) {
                if (!gpu->forward_token(tok_id, 4000u + static_cast<uint32_t>(i), true, &err)) {
                    std::fprintf(stderr, "FAIL decode 4k: %s\n", err.c_str());
                    return 1;
                }
                tok_id = gpu->sample_next_token(sp);
            }
            const double dt_4k = elapsed_sec(t0);
            if (!gpu->prefill(bench_toks.data() + 4064, 4096 - 4064, 4064, &err)) {
                std::fprintf(stderr, "FAIL prefill 4095: %s\n", err.c_str());
                return 1;
            }
            std::vector<float> l4k(gpu->model_config().vocab_size);
            gpu->copy_logits(l4k.data(), l4k.size());
            bool fin4k = true;
            for (float v : l4k) if (!std::isfinite(v)) { fin4k = false; break; }
            if (!fin4k) all_ok = false;
            std::printf("  decode 4k (64 tok @ pos=4000..4063): %.3f s -> %.2f tok/s (%.2f ms/token), pos=4095 finite=%s\n",
                        dt_4k, 64.0 / dt_4k, (dt_4k / 64.0) * 1000.0, fin4k ? "OK" : "FAIL");
        }

        // 4B. max_seq = 16384: VRAM check (< 1760 MiB) + 8k & 16k Decode Speed
        {
            auto gpu = mxw::create_cuda_engine();
            mxw::EngineConfig cfg;
            cfg.max_seq_len = 16384;
            cfg.prefill_chunk_size = 192;
            cfg.kv_dtype = mxw::KvCacheDtype::INT8;
            if (!gpu->load(model_path, cfg, &err)) {
                std::fprintf(stderr, "FAIL: 16k load: %s\n", err.c_str());
                return 1;
            }
            const auto m = gpu->memory_usage();
            const double arena_mib = m.total_bytes() / 1048576.0;
            const double delta_mib = cuda_used_mib() - mem_idle;
            const int smi_mib = query_nvidia_smi_mib();
            const bool vram_ok = (arena_mib < 1760.0);
            if (!vram_ok) all_ok = false;
            std::printf("[16k VRAM] arena=%.2f MiB (weights=%.2f + kv+conv+snap=%.2f + act=%.2f) | "
                        "cudaMemGetInfo delta=%.1f MiB | nvidia-smi=%d MiB [%s < 1760 MiB]\n",
                        arena_mib, m.weights_bytes / 1048576.0,
                        m.kv_cache_bytes / 1048576.0, m.activations_bytes / 1048576.0,
                        delta_mib, smi_mib, vram_ok ? "PASS" : "FAIL");

            std::vector<uint32_t> long_toks(16384);
            for (size_t i = 0; i < long_toks.size(); ++i) long_toks[i] = prompt_ids[i % prompt_ids.size()];

            // Prefill to 8192, measure 64 decode tokens @ pos 8192..8255
            if (!gpu->prefill(long_toks.data(), 8192, 0, &err)) {
                std::fprintf(stderr, "FAIL prefill 8k: %s\n", err.c_str());
                return 1;
            }
            mxw::SamplingParams sp;
            sp.temperature = 0.0f;
            uint32_t tok_id = gpu->sample_next_token(sp);
            auto t0 = Clock::now();
            for (int i = 0; i < 64; ++i) {
                if (!gpu->forward_token(tok_id, 8192u + static_cast<uint32_t>(i), true, &err)) {
                    std::fprintf(stderr, "FAIL decode 8k: %s\n", err.c_str());
                    return 1;
                }
                tok_id = gpu->sample_next_token(sp);
            }
            const double dt_8k = elapsed_sec(t0);
            std::printf("  decode 8k  (64 tok @ pos=8192..8255):  %.3f s -> %.2f tok/s (%.2f ms/token)\n",
                        dt_8k, 64.0 / dt_8k, (dt_8k / 64.0) * 1000.0);

            // Prefill to 16000, measure 64 decode tokens @ pos 16000..16063
            if (!gpu->prefill(long_toks.data() + 8256, 16000 - 8256, 8256, &err)) {
                std::fprintf(stderr, "FAIL prefill 16k: %s\n", err.c_str());
                return 1;
            }
            tok_id = gpu->sample_next_token(sp);
            t0 = Clock::now();
            for (int i = 0; i < 64; ++i) {
                if (!gpu->forward_token(tok_id, 16000u + static_cast<uint32_t>(i), true, &err)) {
                    std::fprintf(stderr, "FAIL decode 16k: %s\n", err.c_str());
                    return 1;
                }
                tok_id = gpu->sample_next_token(sp);
            }
            const double dt_16k = elapsed_sec(t0);
            std::vector<float> l16k(gpu->model_config().vocab_size);
            gpu->copy_logits(l16k.data(), l16k.size());
            bool fin16k = true;
            for (float v : l16k) if (!std::isfinite(v)) { fin16k = false; break; }
            if (!fin16k) all_ok = false;
            std::printf("  decode 16k (64 tok @ pos=16000..16063): %.3f s -> %.2f tok/s (%.2f ms/token), finite=%s\n",
                        dt_16k, 64.0 / dt_16k, (dt_16k / 64.0) * 1000.0, fin16k ? "OK" : "FAIL");
        }

        // 4C. max_seq = 32768: VRAM headroom check (< 1760 MiB) + smoke forward
        {
            auto gpu = mxw::create_cuda_engine();
            mxw::EngineConfig cfg;
            cfg.max_seq_len = 32768;
            cfg.prefill_chunk_size = 192;
            cfg.kv_dtype = mxw::KvCacheDtype::INT8;
            if (!gpu->load(model_path, cfg, &err)) {
                std::fprintf(stderr, "FAIL: 32k load: %s\n", err.c_str());
                return 1;
            }
            const auto m = gpu->memory_usage();
            const double arena_mib = m.total_bytes() / 1048576.0;
            const double delta_mib = cuda_used_mib() - mem_idle;
            const int smi_mib = query_nvidia_smi_mib();
            const bool vram_ok = (arena_mib < 1760.0);
            if (!vram_ok) all_ok = false;
            if (!gpu->prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) {
                std::fprintf(stderr, "FAIL: 32k smoke prefill: %s\n", err.c_str());
                return 1;
            }
            mxw::SamplingParams sp;
            sp.temperature = 0.0f;
            const uint32_t t0_id = gpu->sample_next_token(sp);
            const bool smoke_ok = (t0_id == 597u);
            if (!smoke_ok) all_ok = false;
            std::printf("[32k VRAM] arena=%.2f MiB (weights=%.2f + kv+conv+snap=%.2f + act=%.2f) | "
                        "cudaMemGetInfo delta=%.1f MiB | nvidia-smi=%d MiB | smoke_top1=%u [%s < 1760 MiB]\n",
                        arena_mib, m.weights_bytes / 1048576.0,
                        m.kv_cache_bytes / 1048576.0, m.activations_bytes / 1048576.0,
                        delta_mib, smi_mib, t0_id, (vram_ok && smoke_ok) ? "PASS" : "FAIL");
        }
    }

    std::printf("\nRESULT: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
