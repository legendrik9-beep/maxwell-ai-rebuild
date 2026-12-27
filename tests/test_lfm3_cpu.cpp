#include "engine.h"
#include "tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mxw {
void cpu_engine_set_tap_callback(InferenceEngine* eng,
                                 void (*cb)(int32_t layer_idx,
                                            uint32_t pos,
                                            const float* hidden,
                                            uint32_t hidden_size,
                                            void* user_data),
                                 void* user_data);
} /* namespace mxw */

namespace {

constexpr uint32_t GOLDEN_MAGIC_V2 = 0x32444C47u; /* "GLD2" */

struct GoldenLfm3 {
    uint32_t num_tokens = 0;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint32_t num_tap_layers = 0;
    uint32_t num_greedy = 0;
    uint32_t top_k = 0;
    std::vector<int32_t> tap_layer_ids;
    std::vector<uint32_t> input_ids;
    std::vector<float> tap_hidden; /* [num_tap_layers][num_tokens][hidden_size] */
    std::vector<float> last_logits; /* [vocab_size] */
    std::vector<uint32_t> topk_ids;
    std::vector<float> topk_logits;
    std::vector<uint32_t> greedy_ids;
};

bool load_golden_lfm3(const std::string& path, GoldenLfm3& g) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open golden file: " << path << "\n";
        return false;
    }
    uint32_t hdr[16] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != GOLDEN_MAGIC_V2) {
        std::cerr << "Invalid GLD2 header in " << path << "\n";
        return false;
    }
    g.num_tokens = hdr[1];
    g.hidden_size = hdr[2];
    g.vocab_size = hdr[3];
    g.num_tap_layers = hdr[4];
    g.num_greedy = hdr[5];
    g.top_k = hdr[6];

    g.tap_layer_ids.resize(g.num_tap_layers);
    f.read(reinterpret_cast<char*>(g.tap_layer_ids.data()),
           static_cast<std::streamsize>(g.num_tap_layers * sizeof(int32_t)));

    g.input_ids.resize(g.num_tokens);
    f.read(reinterpret_cast<char*>(g.input_ids.data()),
           static_cast<std::streamsize>(g.num_tokens * sizeof(uint32_t)));

    g.tap_hidden.resize(static_cast<size_t>(g.num_tap_layers) * g.num_tokens * g.hidden_size);
    f.read(reinterpret_cast<char*>(g.tap_hidden.data()),
           static_cast<std::streamsize>(g.tap_hidden.size() * sizeof(float)));

    g.last_logits.resize(g.vocab_size);
    f.read(reinterpret_cast<char*>(g.last_logits.data()),
           static_cast<std::streamsize>(g.last_logits.size() * sizeof(float)));

    g.topk_ids.resize(g.top_k);
    f.read(reinterpret_cast<char*>(g.topk_ids.data()),
           static_cast<std::streamsize>(g.top_k * sizeof(uint32_t)));

    g.topk_logits.resize(g.top_k);
    f.read(reinterpret_cast<char*>(g.topk_logits.data()),
           static_cast<std::streamsize>(g.top_k * sizeof(float)));

    g.greedy_ids.resize(g.num_greedy);
    f.read(reinterpret_cast<char*>(g.greedy_ids.data()),
           static_cast<std::streamsize>(g.num_greedy * sizeof(uint32_t)));

    return static_cast<bool>(f);
}

uint32_t argmax(const float* v, size_t n) {
    uint32_t best = 0;
    float bv = v[0];
    for (size_t i = 1; i < n; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = static_cast<uint32_t>(i);
        }
    }
    return best;
}

struct TapTracker {
    const GoldenLfm3* g = nullptr;
    std::map<int32_t, size_t> layer_to_idx;
    std::vector<double> max_abs_err;
    std::vector<double> sum_sq_err;
    std::vector<uint64_t> elem_count;
};

void on_tap(int32_t layer_idx, uint32_t pos, const float* hidden, uint32_t hidden_size, void* user_data) {
    auto* tr = static_cast<TapTracker*>(user_data);
    auto it = tr->layer_to_idx.find(layer_idx);
    if (it == tr->layer_to_idx.end()) return;
    if (pos >= tr->g->num_tokens || hidden_size != tr->g->hidden_size) return;

    const size_t ti = it->second;
    const float* ref = tr->g->tap_hidden.data() +
                       (ti * tr->g->num_tokens + pos) * tr->g->hidden_size;
    for (uint32_t i = 0; i < hidden_size; ++i) {
        const double d = std::fabs(static_cast<double>(hidden[i]) - static_cast<double>(ref[i]));
        if (d > tr->max_abs_err[ti]) tr->max_abs_err[ti] = d;
        tr->sum_sq_err[ti] += d * d;
    }
    tr->elem_count[ti] += hidden_size;
}

int dump_tokens_mode(const std::string& model_dir, const std::string& text_path) {
    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::cerr << "Tokenizer load failed: " << err << "\n";
        return 1;
    }
    std::ifstream tf(text_path, std::ios::binary);
    if (!tf) {
        std::cerr << "Failed to open text file: " << text_path << "\n";
        return 1;
    }
    std::stringstream ss;
    ss << tf.rdbuf();
    const auto ids = tok.encode(ss.str());
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) std::cout << ' ';
        std::cout << ids[i];
    }
    std::cout << '\n';
    return 0;
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--dump-tokens") {
        return dump_tokens_mode(argv[2], argv[3]);
    }

    std::string model_dir  = "artifacts/lfm3-1.7b";
    std::string fp32_mxw   = "artifacts/lfm3-1.7b-fp32.mxw";
    std::string ptq_mxw    = "artifacts/lfm3-1.7b-ptq.mxw";
    std::string golden_bin = "artifacts/golden_lfm3-1.7b.bin";
    bool skip_swa = false;

    int pos_arg = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            ptq_mxw = argv[++i];
        } else if (a == "--fp32" && i + 1 < argc) {
            fp32_mxw = argv[++i];
        } else if (a == "--model-dir" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (a == "--golden" && i + 1 < argc) {
            golden_bin = argv[++i];
        } else if (a == "--skip-swa") {
            skip_swa = true;
        } else {
            if (pos_arg == 0) model_dir = a;
            else if (pos_arg == 1) fp32_mxw = a;
            else if (pos_arg == 2) ptq_mxw = a;
            else if (pos_arg == 3) golden_bin = a;
            ++pos_arg;
        }
    }

    bool all_ok = true;

    // ------------------------------------------------------------------------
    // 1. Tokenizer Parity & Auto-Detection
    // ------------------------------------------------------------------------
    std::cout << "=== 1. Tokenizer Parity & Auto-Detection ===\n";
    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::cerr << "FAIL: Tokenizer load failed: " << err << "\n";
        return 1;
    }
    std::cout << "LFM3 tokenizer loaded: vocab_size=" << tok.vocab_size()
              << " max_number_digits=" << tok.max_number_digits()
              << " use_nfc=" << (tok.use_nfc() ? "true" : "false") << "\n";
    if (tok.max_number_digits() != 3 || tok.use_nfc()) {
        std::cerr << "FAIL: LFM3 tokenizer auto-detection mismatch\n";
        all_ok = false;
    }

    GoldenLfm3 golden;
    if (!load_golden_lfm3(golden_bin, golden)) {
        return 1;
    }

    const std::string prompt_b =
        "<|startoftext|><|im_start|>user\n"
        "\xC3\x9C" "bung 2026: Wie gro" "\xC3\x9F" " ist 3+5?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    const auto enc_b = tok.encode(prompt_b);
    if (enc_b != golden.input_ids) {
        std::cerr << "FAIL: Prompt B tokenization mismatch (got " << enc_b.size()
                  << " vs golden " << golden.input_ids.size() << ")\n";
        all_ok = false;
    } else {
        std::cout << "PASS: Prompt B tokenizer parity: " << enc_b.size() << "/" << golden.input_ids.size()
                  << " exact match\n";
    }

    // Verify <tool_call> added token
    const auto tc_ids = tok.encode("<tool_call>test</tool_call>");
    if (tc_ids.size() != 3 || tc_ids[0] != 125019 || tc_ids[2] != 125020) {
        std::cerr << "FAIL: <tool_call> tokenization mismatch\n";
        all_ok = false;
    } else {
        std::cout << "PASS: <tool_call> added-token check (" << tc_ids[0] << ", " << tc_ids[1] << ", " << tc_ids[2] << ")\n";
    }

    // Check Qwen3 tokenizer auto-detection too (if present)
    {
        mxw::Tokenizer qtok;
        if (qtok.load("artifacts/qwen3-0.6b", &err)) {
            std::cout << "Qwen3 tokenizer loaded: vocab_size=" << qtok.vocab_size()
                      << " max_number_digits=" << qtok.max_number_digits()
                      << " use_nfc=" << (qtok.use_nfc() ? "true" : "false") << "\n";
            if (qtok.max_number_digits() != 1 || !qtok.use_nfc()) {
                std::cerr << "FAIL: Qwen3 tokenizer auto-detection mismatch\n";
                all_ok = false;
            }
        }
    }

#ifdef MXW_ENABLE_CUDA
    // Verify CUDA backend loads LFM3 cleanly (Phase 2B hybrid backend)
    {
        auto cuda_eng = mxw::create_cuda_engine();
        mxw::EngineConfig ccfg;
        ccfg.max_seq_len = 64;
        std::string cerr;
        const bool loaded = cuda_eng->load(ptq_mxw, ccfg, &cerr);
        if (!loaded) {
            std::cerr << "FAIL: CudaEngine::load(LFM3) failed: '" << cerr << "'\n";
            all_ok = false;
        } else {
            std::cout << "PASS: CudaEngine::load(LFM3) succeeded (weights="
                      << (cuda_eng->memory_usage().weights_bytes / 1048576.0) << " MiB)\n";
        }
    }
#endif

    // ------------------------------------------------------------------------
    // 2. FP32 Engine vs Golden (Taps, Logits, 16 Greedy Tokens, Prefill vs Decode)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 2. FP32 CPU Engine vs Golden ===\n";
    {
        std::ifstream probe(fp32_mxw, std::ios::binary);
        if (!probe.good()) {
            std::cout << "  [SKIP] FP32 model not present: " << fp32_mxw << "\n";
        } else {
            probe.close();
            auto eng = mxw::create_cpu_engine();
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 64;
        cfg.kv_dtype = mxw::KvCacheDtype::FP32;
        if (!eng->load(fp32_mxw, cfg, &err)) {
            std::cerr << "FAIL: FP32 load failed: " << err << "\n";
            return 1;
        }
        const auto mem = eng->memory_usage();
        std::printf("Memory (FP32): weights=%.2f MiB, kv+conv=%.2f KiB, act=%.2f KiB\n",
                    mem.weights_bytes / 1048576.0,
                    mem.kv_cache_bytes / 1024.0,
                    mem.activations_bytes / 1024.0);

        TapTracker tracker;
        tracker.g = &golden;
        tracker.max_abs_err.assign(golden.num_tap_layers, 0.0);
        tracker.sum_sq_err.assign(golden.num_tap_layers, 0.0);
        tracker.elem_count.assign(golden.num_tap_layers, 0);
        for (size_t i = 0; i < golden.num_tap_layers; ++i) {
            tracker.layer_to_idx[golden.tap_layer_ids[i]] = i;
        }
        mxw::cpu_engine_set_tap_callback(eng.get(), on_tap, &tracker);

        for (uint32_t pos = 0; pos < golden.num_tokens; ++pos) {
            const bool want_logits = (pos + 1 == golden.num_tokens);
            if (!eng->forward_token(golden.input_ids[pos], pos, want_logits, &err)) {
                std::cerr << "FAIL: forward_token failed at pos " << pos << ": " << err << "\n";
                return 1;
            }
        }
        mxw::cpu_engine_set_tap_callback(eng.get(), nullptr, nullptr);

        for (size_t i = 0; i < golden.num_tap_layers; ++i) {
            const int32_t lid = golden.tap_layer_ids[i];
            const double rmse = std::sqrt(tracker.sum_sq_err[i] / static_cast<double>(tracker.elem_count[i]));
            const bool pass = (tracker.max_abs_err[i] < 1e-4);
            if (!pass) all_ok = false;
            std::printf("  Tap %-10s: max_abs=%.7f rmse=%.7f [%s]\n",
                        (lid >= 0 ? ("layer_" + std::to_string(lid)) : std::string("final_norm")).c_str(),
                        tracker.max_abs_err[i], rmse, pass ? "PASS" : "FAIL");
        }

        std::vector<float> seq_logits(golden.vocab_size);
        if (!eng->copy_logits(seq_logits.data(), golden.vocab_size)) {
            std::cerr << "FAIL: copy_logits failed\n";
            return 1;
        }
        double logit_max_abs = 0.0;
        double logit_sum_sq = 0.0;
        for (size_t i = 0; i < golden.vocab_size; ++i) {
            const double d = std::fabs(static_cast<double>(seq_logits[i]) -
                                       static_cast<double>(golden.last_logits[i]));
            if (d > logit_max_abs) logit_max_abs = d;
            logit_sum_sq += d * d;
        }
        const double logit_rmse = std::sqrt(logit_sum_sq / static_cast<double>(golden.vocab_size));
        const uint32_t got_top1 = argmax(seq_logits.data(), golden.vocab_size);
        const uint32_t ref_top1 = golden.topk_ids[0];
        const bool logit_ok = (logit_max_abs < 1e-3) && (got_top1 == ref_top1);
        if (!logit_ok) all_ok = false;
        std::printf("  Last logits (V=%u): max_abs=%.7f rmse=%.7f | ref_top1=%u got_top1=%u [%s]\n",
                    golden.vocab_size, logit_max_abs, logit_rmse, ref_top1, got_top1,
                    logit_ok ? "PASS" : "FAIL");

        // 16 greedy tokens
        mxw::SamplingParams sp;
        sp.temperature = 0.0f;
        std::vector<uint32_t> greedy_got;
        uint32_t next_tok = eng->sample_next_token(sp);
        std::vector<float> seq_step1_logits(golden.vocab_size);
        uint32_t pos = golden.num_tokens;
        for (uint32_t step = 0; step < golden.num_greedy; ++step) {
            greedy_got.push_back(next_tok);
            if (step + 1 < golden.num_greedy) {
                if (!eng->forward_token(next_tok, pos++, true, &err)) {
                    std::cerr << "FAIL: greedy forward_token failed: " << err << "\n";
                    return 1;
                }
                if (step == 0) {
                    eng->copy_logits(seq_step1_logits.data(), golden.vocab_size);
                }
                next_tok = eng->sample_next_token(sp);
            }
        }
        uint32_t greedy_matches = 0;
        for (uint32_t i = 0; i < golden.num_greedy; ++i) {
            if (greedy_got[i] == golden.greedy_ids[i]) ++greedy_matches;
        }
        const bool greedy_ok = (greedy_matches == golden.num_greedy);
        if (!greedy_ok) all_ok = false;
        std::printf("  Greedy match: %u/%u [%s] -> \"%s\"\n",
                    greedy_matches, golden.num_greedy,
                    greedy_ok ? "PASS" : "FAIL",
                    tok.decode(greedy_got).c_str());

        // Prefill vs sequential forward_token (incl. 1 decode step after prefill)
        eng->reset_kv_cache();
        if (!eng->prefill(golden.input_ids.data(), golden.input_ids.size(), 0, &err)) {
            std::cerr << "FAIL: FP32 prefill failed: " << err << "\n";
            return 1;
        }
        std::vector<float> prefill_logits(golden.vocab_size);
        eng->copy_logits(prefill_logits.data(), golden.vocab_size);
        double pf_max_diff = 0.0;
        for (size_t i = 0; i < golden.vocab_size; ++i) {
            pf_max_diff = std::max(pf_max_diff, std::fabs(static_cast<double>(prefill_logits[i]) -
                                                          static_cast<double>(seq_logits[i])));
        }
        // Step 1 decode after prefill
        if (!eng->forward_token(greedy_got[0], golden.num_tokens, true, &err)) {
            std::cerr << "FAIL: FP32 post-prefill decode failed: " << err << "\n";
            return 1;
        }
        std::vector<float> prefill_step1_logits(golden.vocab_size);
        eng->copy_logits(prefill_step1_logits.data(), golden.vocab_size);
        double pf_step1_diff = 0.0;
        for (size_t i = 0; i < golden.vocab_size; ++i) {
            pf_step1_diff = std::max(pf_step1_diff, std::fabs(static_cast<double>(prefill_step1_logits[i]) -
                                                              static_cast<double>(seq_step1_logits[i])));
        }
        const bool pf_ok = (pf_max_diff < 1e-5) && (pf_step1_diff < 1e-5);
        if (!pf_ok) all_ok = false;
        std::printf("  Prefill vs seq forward_token: prompt_max_diff=%.8f post_decode_max_diff=%.8f [%s]\n",
                    pf_max_diff, pf_step1_diff, pf_ok ? "PASS" : "FAIL");
        }
    }

    // ------------------------------------------------------------------------
    // 3. Quantized Model Engine (FP32 KV & INT8 KV): Sanity, 16-Token Greedy, Prefill Consistency
    // ------------------------------------------------------------------------
    std::cout << "\n=== 3. Quantized CPU Engine (" << ptq_mxw << ") ===\n";
    for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
        const auto kv_dt = (kv_mode == 0) ? mxw::KvCacheDtype::FP32 : mxw::KvCacheDtype::INT8;
        const char* label = (kv_mode == 0) ? "PTQ Q4_S + FP32 KV" : "PTQ Q4_S + INT8 KV";
        auto eng = mxw::create_cpu_engine();
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 64;
        cfg.kv_dtype = kv_dt;
        if (!eng->load(ptq_mxw, cfg, &err)) {
            std::cerr << "FAIL: " << label << " load failed: " << err << "\n";
            return 1;
        }
        const auto mem = eng->memory_usage();
        std::printf("  [%s] Memory: weights=%.2f MiB, kv+conv=%.2f KiB, act=%.2f KiB\n",
                    label, mem.weights_bytes / 1048576.0,
                    mem.kv_cache_bytes / 1024.0, mem.activations_bytes / 1024.0);

        for (uint32_t pos = 0; pos < golden.num_tokens; ++pos) {
            if (!eng->forward_token(golden.input_ids[pos], pos, pos + 1 == golden.num_tokens, &err)) {
                std::cerr << "FAIL: " << label << " forward_token failed: " << err << "\n";
                return 1;
            }
        }
        std::vector<float> seq_logits(golden.vocab_size);
        eng->copy_logits(seq_logits.data(), golden.vocab_size);

        bool all_finite = true;
        double max_abs_vs_fp32 = 0.0;
        for (size_t i = 0; i < golden.vocab_size; ++i) {
            if (!std::isfinite(seq_logits[i])) all_finite = false;
            max_abs_vs_fp32 = std::max(max_abs_vs_fp32,
                                       std::fabs(static_cast<double>(seq_logits[i]) -
                                                 static_cast<double>(golden.last_logits[i])));
        }
        const uint32_t top1 = argmax(seq_logits.data(), golden.vocab_size);

        mxw::SamplingParams sp;
        sp.temperature = 0.0f;
        std::vector<uint32_t> greedy_ptq;
        uint32_t nxt = eng->sample_next_token(sp);
        uint32_t pos = golden.num_tokens;
        for (uint32_t step = 0; step < 16; ++step) {
            greedy_ptq.push_back(nxt);
            if (step + 1 < 16) {
                if (!eng->forward_token(nxt, pos++, true, &err)) {
                    std::cerr << "FAIL: " << label << " greedy decode failed: " << err << "\n";
                    return 1;
                }
                nxt = eng->sample_next_token(sp);
            }
        }

        // Prefill vs sequential consistency
        eng->reset_kv_cache();
        if (!eng->prefill(golden.input_ids.data(), golden.input_ids.size(), 0, &err)) {
            std::cerr << "FAIL: " << label << " prefill failed: " << err << "\n";
            return 1;
        }
        std::vector<float> pf_logits(golden.vocab_size);
        eng->copy_logits(pf_logits.data(), golden.vocab_size);
        double pf_diff = 0.0;
        for (size_t i = 0; i < golden.vocab_size; ++i) {
            pf_diff = std::max(pf_diff, std::fabs(static_cast<double>(pf_logits[i]) -
                                                  static_cast<double>(seq_logits[i])));
        }
        const bool ok = all_finite && (pf_diff < 1e-5);
        if (!ok) all_ok = false;
        std::printf("  [%s] finite=%s top1=%u ('%s') max_abs_vs_fp32=%.4f prefill_diff=%.8f [%s]\n",
                    label, all_finite ? "yes" : "no", top1, tok.decode_token(top1).c_str(),
                    max_abs_vs_fp32, pf_diff, ok ? "PASS" : "FAIL");
        std::printf("  [%s] Greedy 16: \"%s\"\n", label, tok.decode(greedy_ptq).c_str());
    }

    // ------------------------------------------------------------------------
    // 4. Multi-Turn / SWA-Wraparound Check (270 tokens > W=256)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 4. SWA Ring-Buffer Wraparound Check (270 tokens > W=256) ===\n";
    if (skip_swa) {
        std::cout << "  [SKIP] --skip-swa specified\n";
    } else {
        auto eng = mxw::create_cpu_engine();
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 320;
        cfg.kv_dtype = mxw::KvCacheDtype::FP32;
        if (!eng->load(ptq_mxw, cfg, &err)) {
            std::cerr << "FAIL: SWA wraparound load failed: " << err << "\n";
            return 1;
        }

        // Build 270-token sequence by repeating Prompt B tokens
        const uint32_t N_TOK = 270;
        std::vector<uint32_t> long_seq(N_TOK);
        for (uint32_t i = 0; i < N_TOK; ++i) {
            long_seq[i] = golden.input_ids[i % golden.input_ids.size()];
        }

        // Run A: sequential forward_token for all 270 tokens (crosses W=256 at pos=256..269)
        for (uint32_t pos = 0; pos < N_TOK; ++pos) {
            if (!eng->forward_token(long_seq[pos], pos, pos + 1 == N_TOK, &err)) {
                std::cerr << "FAIL: SWA seq failed at pos " << pos << ": " << err << "\n";
                return 1;
            }
        }
        std::vector<float> logits_a(golden.vocab_size);
        eng->copy_logits(logits_a.data(), golden.vocab_size);

        // Run B: reset_kv_cache() + prefill(265) + 5 decode steps (tests reset + wraparound)
        eng->reset_kv_cache();
        if (!eng->prefill(long_seq.data(), 265, 0, &err)) {
            std::cerr << "FAIL: SWA prefill failed: " << err << "\n";
            return 1;
        }
        for (uint32_t pos = 265; pos < N_TOK; ++pos) {
            if (!eng->forward_token(long_seq[pos], pos, pos + 1 == N_TOK, &err)) {
                std::cerr << "FAIL: SWA decode failed at pos " << pos << ": " << err << "\n";
                return 1;
            }
        }
        std::vector<float> logits_b(golden.vocab_size);
        eng->copy_logits(logits_b.data(), golden.vocab_size);

        bool all_finite = true;
        double max_diff = 0.0;
        for (size_t i = 0; i < golden.vocab_size; ++i) {
            if (!std::isfinite(logits_a[i]) || !std::isfinite(logits_b[i])) all_finite = false;
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(logits_a[i]) -
                                                    static_cast<double>(logits_b[i])));
        }
        const uint32_t top1_a = argmax(logits_a.data(), golden.vocab_size);
        const bool swa_ok = all_finite && (max_diff < 1e-5);
        if (!swa_ok) all_ok = false;
        std::printf("  270-tok SWA wraparound (W=256): finite=%s top1=%u ('%s') seq_vs_prefill_max_diff=%.8f [%s]\n",
                    all_finite ? "yes" : "no", top1_a, tok.decode_token(top1_a).c_str(),
                    max_diff, swa_ok ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // 5. CPU Stochastic Sampler Check (advancing sample_counter, top_k, top_p, snapshot)
    // ------------------------------------------------------------------------
    std::cout << "\n=== 5. CPU Stochastic Sampler Check ===\n";
    {
        auto eng = mxw::create_cpu_engine();
        mxw::EngineConfig cfg;
        cfg.max_seq_len = 32;
        cfg.kv_dtype = mxw::KvCacheDtype::FP32;
        if (!eng->load(ptq_mxw, cfg, &err)) {
            std::cerr << "FAIL: sampler test load failed: " << err << "\n";
            return 1;
        }
        if (!eng->forward_token(golden.input_ids[0], 0, true, &err)) {
            std::cerr << "FAIL: sampler test forward_token failed: " << err << "\n";
            return 1;
        }
        std::vector<float> logits(golden.vocab_size);
        eng->copy_logits(logits.data(), golden.vocab_size);
        std::vector<uint32_t> ord(golden.vocab_size);
        for (uint32_t i = 0; i < golden.vocab_size; ++i) ord[i] = i;
        std::partial_sort(ord.begin(), ord.begin() + 5, ord.end(), [&](uint32_t a, uint32_t b) {
            return (logits[a] > logits[b]) || (logits[a] == logits[b] && a < b);
        });
        std::set<uint32_t> top3_set(ord.begin(), ord.begin() + 3);

        // 5a) Advancing sample_counter (not repeating identical RNG draw every step) + top_k=3 bound
        mxw::SamplingParams sp_k3;
        sp_k3.temperature = 2.0f;
        sp_k3.top_k = 3;
        sp_k3.top_p = 1.0f;
        sp_k3.seed = 42;
        std::vector<uint32_t> draws1;
        std::set<uint32_t> unique_draws;
        bool topk_bound_ok = true;
        for (int i = 0; i < 32; ++i) {
            const uint32_t t = eng->sample_next_token(sp_k3);
            draws1.push_back(t);
            unique_draws.insert(t);
            if (top3_set.find(t) == top3_set.end()) topk_bound_ok = false;
        }
        const bool counter_advances = (unique_draws.size() > 1);

        // 5b) Determinism after reset_kv_cache()
        eng->reset_kv_cache();
        eng->forward_token(golden.input_ids[0], 0, true, &err);
        bool reset_det_ok = true;
        for (int i = 0; i < 32; ++i) {
            if (eng->sample_next_token(sp_k3) != draws1[static_cast<size_t>(i)]) reset_det_ok = false;
        }

        // 5c) Snapshot save/restore preserves sample_counter_
        eng->save_state_snapshot();
        const uint32_t snap_a = eng->sample_next_token(sp_k3);
        const uint32_t snap_b = eng->sample_next_token(sp_k3);
        eng->restore_state_snapshot();
        const bool snap_ok = (eng->sample_next_token(sp_k3) == snap_a) &&
                             (eng->sample_next_token(sp_k3) == snap_b);

        // 5d) top_p nucleus truncation (tiny top_p=1e-4 must always select top-1)
        mxw::SamplingParams sp_p;
        sp_p.temperature = 1.0f;
        sp_p.top_k = 40;
        sp_p.top_p = 1e-4f;
        sp_p.seed = 99;
        bool topp_ok = true;
        for (int i = 0; i < 16; ++i) {
            if (eng->sample_next_token(sp_p) != ord[0]) topp_ok = false;
        }

        const bool samp_ok = topk_bound_ok && counter_advances && reset_det_ok && snap_ok && topp_ok;
        if (!samp_ok) all_ok = false;
        std::printf("  CPU sampler: topk_bound=%s counter_div=%zu reset_det=%s snap=%s topp=%s [%s]\n",
                    topk_bound_ok ? "ok" : "FAIL", unique_draws.size(),
                    reset_det_ok ? "ok" : "FAIL", snap_ok ? "ok" : "FAIL",
                    topp_ok ? "ok" : "FAIL", samp_ok ? "PASS" : "FAIL");
    }

    std::cout << "\nOVERALL: " << (all_ok ? "ALL PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}
