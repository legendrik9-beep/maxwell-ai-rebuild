// Reproducible perplexity evaluator for maxwell-llm (.mxw) models.
// Uses InferenceEngine::prefill() / forward_token() + copy_logits() to compute
// exact teacher-forced NLL and perplexity over a tokenized text file.

#include "engine.h"
#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string model_path;
    std::string tokenizer_dir;
    std::string text_path;
    std::string golden_kl_path;
    std::string kv = "int8";
    bool kv_explicit = false;
    std::string backend =
#ifdef MXW_ENABLE_CUDA
        "cuda";
#else
        "cpu";
#endif
    std::string dump_nll_path;
    uint32_t ctx = 512;
    uint32_t max_seq = 0;
    uint32_t stride = 512;
    uint32_t max_tokens = 0;
    uint32_t prefill_chunk = 128;
    uint32_t dump_tokens = 0;
    bool second_half = false;
    bool continuous = false;
    std::string bos = "off";  // off | replace (llama-perplexity style: BOS prepended + replaces 1st token of every window)
    bool quiet = false;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <path.mxw> --tokenizer <dir> [--file <text.txt>] [options]\n"
        "Options:\n"
        "  --kv <int8|fp32|hybrid> KV cache dtype (default: hybrid for Qwen3.5, int8 otherwise)\n"
        "  --backend <cuda|cpu>    Backend (default: cuda if built with CUDA)\n"
        "  --ctx <N>               Context window size (default: 512)\n"
        "  --max-seq <N>           Engine max_seq_len (default: max(ctx, N))\n"
        "  --stride <N>            Stride between windows (default: 512)\n"
        "  --max-tokens <N>        Truncate tokenized input to N tokens (default: 0 = all)\n"
        "  --prefill-chunk <N>     Prefill chunk size (default: 128)\n"
        "  --second-half           Score only [ctx/2 .. ctx-1] per chunk (or pos >= ctx/2 with --continuous)\n"
        "  --continuous            Continuous stream without reset_kv_cache() between chunks (preserves DeltaNet state)\n"
        "  --golden-kl <gld2.bin>  Compute exact FP64 KL-divergence vs FP32 golden logits (0..valid_vocab-1)\n"
        "  --bos <off|replace>     LFM3: 'replace' mimics llama-perplexity (BOS prepended to text and\n"
        "                          written over the first token of every window); default: off\n"
        "  --dump-tokens <N>       Print total token count and first N token IDs\n"
        "  --dump-nll <file>       Write per-token NLL values (one float64 per line)\n"
        "  --quiet                 Suppress per-chunk progress lines\n",
        prog);
}

bool parse_u32(const char* s, uint32_t& out) {
    char* end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (!s || *s == '\0' || (end && *end != '\0') || v > 0xFFFFFFFFul) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) return nullptr;
            return argv[++i];
        };
        if (arg == "--model") {
            const char* v = next(); if (!v) return false; a.model_path = v;
        } else if (arg == "--tokenizer") {
            const char* v = next(); if (!v) return false; a.tokenizer_dir = v;
        } else if (arg == "--file") {
            const char* v = next(); if (!v) return false; a.text_path = v;
        } else if (arg == "--kv") {
            const char* v = next(); if (!v) return false;
            a.kv = v;
            for (char& ch : a.kv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            a.kv_explicit = true;
        } else if (arg == "--backend") {
            const char* v = next(); if (!v) return false; a.backend = v;
        } else if (arg == "--ctx") {
            const char* v = next(); if (!v || !parse_u32(v, a.ctx)) return false;
        } else if (arg == "--max-seq") {
            const char* v = next(); if (!v || !parse_u32(v, a.max_seq)) return false;
        } else if (arg == "--stride") {
            const char* v = next(); if (!v || !parse_u32(v, a.stride)) return false;
        } else if (arg == "--max-tokens") {
            const char* v = next(); if (!v || !parse_u32(v, a.max_tokens)) return false;
        } else if (arg == "--prefill-chunk") {
            const char* v = next(); if (!v || !parse_u32(v, a.prefill_chunk)) return false;
        } else if (arg == "--dump-tokens") {
            const char* v = next(); if (!v || !parse_u32(v, a.dump_tokens)) return false;
        } else if (arg == "--dump-nll") {
            const char* v = next(); if (!v) return false; a.dump_nll_path = v;
        } else if (arg == "--golden-kl") {
            const char* v = next(); if (!v) return false; a.golden_kl_path = v;
        } else if (arg == "--bos") {
            const char* v = next(); if (!v) return false; a.bos = v;
        } else if (arg == "--second-half") {
            a.second_half = true;
        } else if (arg == "--continuous") {
            a.continuous = true;
        } else if (arg == "--quiet") {
            a.quiet = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    if (a.model_path.empty() || a.tokenizer_dir.empty()) return false;
    if (a.text_path.empty() && a.golden_kl_path.empty()) return false;
    if (a.ctx < 2 || a.stride == 0 || a.stride > a.ctx) {
        std::fprintf(stderr, "Invalid ctx/stride (need ctx >= 2 and 1 <= stride <= ctx)\n");
        return false;
    }
    if (a.kv != "int8" && a.kv != "fp32" && a.kv != "hybrid") {
        std::fprintf(stderr, "Invalid --kv value: %s (expected int8, fp32, or hybrid)\n", a.kv.c_str());
        return false;
    }
    if (a.bos != "off" && a.bos != "replace") {
        std::fprintf(stderr, "Invalid --bos value: %s (expected off or replace)\n", a.bos.c_str());
        return false;
    }
    if (a.backend != "cuda" && a.backend != "cpu") {
        std::fprintf(stderr, "Invalid --backend value: %s (expected cuda or cpu)\n", a.backend.c_str());
        return false;
    }
    return true;
}

double target_nll_from_logits(const float* logits, size_t vocab_size, uint32_t target) {
    float max_l = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocab_size; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > max_l) max_l = logits[i];
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        if (std::isfinite(logits[i])) {
            sum_exp += std::exp(static_cast<double>(logits[i]) - static_cast<double>(max_l));
        }
    }
    const double log_z = static_cast<double>(max_l) + std::log(sum_exp);
    return log_z - static_cast<double>(logits[target]);
}

bool run_golden_kl(mxw::InferenceEngine& engine,
                   const std::string& golden_path,
                   size_t valid_vocab) {
    constexpr uint32_t kGoldenMagicV2 = 0x32444C47u; // "GLD2"
    std::ifstream gf(golden_path, std::ios::binary);
    if (!gf) {
        std::fprintf(stderr, "golden-kl: failed to open %s\n", golden_path.c_str());
        return false;
    }
    uint32_t hdr[16] = {};
    gf.read(reinterpret_cast<char*>(hdr), 64);
    if (!gf || hdr[0] != kGoldenMagicV2) {
        std::fprintf(stderr, "golden-kl: invalid GLD2 magic in %s\n", golden_path.c_str());
        return false;
    }
    const uint32_t T = hdr[1], H = hdr[2], V = hdr[3], n_taps = hdr[4];
    const MxwHeader& mhdr = engine.model_config();
    if (V != mhdr.vocab_size) {
        std::fprintf(stderr, "golden-kl: vocab_size mismatch (golden=%u, model=%u)\n", V, mhdr.vocab_size);
        return false;
    }
    std::vector<int32_t> tap_ids(n_taps);
    std::vector<uint32_t> input_ids(T);
    gf.read(reinterpret_cast<char*>(tap_ids.data()), static_cast<std::streamsize>(n_taps) * 4);
    gf.read(reinterpret_cast<char*>(input_ids.data()), static_cast<std::streamsize>(T) * 4);
    for (uint32_t ti = 0; ti < n_taps; ++ti) {
        gf.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(T) * H * 4u), std::ios::cur);
    }
    std::vector<float> ref_logits(V, 0.0f);
    gf.read(reinterpret_cast<char*>(ref_logits.data()), static_cast<std::streamsize>(V) * 4);
    if (!gf) {
        std::fprintf(stderr, "golden-kl: truncated GLD2 file %s\n", golden_path.c_str());
        return false;
    }

    engine.reset_kv_cache();
    std::string err;
    if (!engine.prefill(input_ids.data(), T, 0, &err)) {
        std::fprintf(stderr, "golden-kl: prefill failed: %s\n", err.c_str());
        return false;
    }
    std::vector<float> got_logits(V, 0.0f);
    if (!engine.copy_logits(got_logits.data(), V)) {
        std::fprintf(stderr, "golden-kl: copy_logits failed\n");
        return false;
    }

    const size_t n_valid = (valid_vocab > 0 && valid_vocab <= V) ? valid_vocab : V;

    // FP64 log-softmax over [0 .. n_valid - 1]
    double max_p = -1e300, max_q = -1e300;
    for (size_t i = 0; i < n_valid; ++i) {
        const double rp = static_cast<double>(ref_logits[i]);
        const double rq = static_cast<double>(got_logits[i]);
        if (!std::isfinite(rp) || !std::isfinite(rq)) {
            std::fprintf(stderr, "golden-kl: non-finite logit at valid index %zu\n", i);
            return false;
        }
        if (rp > max_p) max_p = rp;
        if (rq > max_q) max_q = rq;
    }

    double sum_ep = 0.0, sum_eq = 0.0;
    for (size_t i = 0; i < n_valid; ++i) {
        sum_ep += std::exp(static_cast<double>(ref_logits[i]) - max_p);
        sum_eq += std::exp(static_cast<double>(got_logits[i]) - max_q);
    }
    const double log_zp = max_p + std::log(sum_ep);
    const double log_zq = max_q + std::log(sum_eq);

    double kl_nats = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    std::vector<double> p_prob(n_valid), q_prob(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
        const double rp = static_cast<double>(ref_logits[i]);
        const double rq = static_cast<double>(got_logits[i]);
        const double lp = rp - log_zp;
        const double lq = rq - log_zq;
        const double pi = std::exp(lp);
        const double qi = std::exp(lq);
        p_prob[i] = pi;
        q_prob[i] = qi;
        if (pi > 0.0) kl_nats += pi * (lp - lq);
        dot += rp * rq;
        na  += rp * rp;
        nb  += rq * rq;
    }
    const double valid_cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;

    // Top-10 indices for FP32 ref and quantized model
    std::vector<uint32_t> idx_p(n_valid), idx_q(n_valid);
    for (size_t i = 0; i < n_valid; ++i) {
        idx_p[i] = static_cast<uint32_t>(i);
        idx_q[i] = static_cast<uint32_t>(i);
    }
    std::partial_sort(idx_p.begin(), idx_p.begin() + 10, idx_p.end(),
                      [&](uint32_t a, uint32_t b) { return ref_logits[a] > ref_logits[b]; });
    std::partial_sort(idx_q.begin(), idx_q.begin() + 10, idx_q.end(),
                      [&](uint32_t a, uint32_t b) { return got_logits[a] > got_logits[b]; });

    const uint32_t top1_ref = idx_p[0];
    const uint32_t top1_got = idx_q[0];
    const double top1_prob_diff = std::fabs(p_prob[top1_ref] - q_prob[top1_ref]);

    int top10_id_overlap = 0;
    double top10_mass_p = 0.0, top10_mass_overlap = 0.0;
    for (int i = 0; i < 10; ++i) {
        const uint32_t id = idx_p[i];
        top10_mass_p += p_prob[id];
        top10_mass_overlap += std::min(p_prob[id], q_prob[id]);
        for (int j = 0; j < 10; ++j) {
            if (idx_q[j] == id) { ++top10_id_overlap; break; }
        }
    }

    std::printf(
        "GOLDEN_KL: valid_vocab=%zu T=%u kl_div=%.6f nats | "
        "top1=(ref=%u p=%.4f, quant=%u q_at_ref=%.4f, prob_diff=%.4f) | "
        "top10_id_overlap=%d/10 top10_mass_overlap=%.4f (ref_top10_mass=%.4f) | "
        "valid_logit_cos=%.6f\n",
        n_valid, T, kl_nats,
        top1_ref, p_prob[top1_ref], top1_got, q_prob[top1_ref], top1_prob_diff,
        top10_id_overlap, top10_mass_overlap, top10_mass_p,
        valid_cos);
    std::fflush(stdout);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }

    // 1. Load tokenizer (and optional text file)
    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load(args.tokenizer_dir, &err)) {
        std::fprintf(stderr, "Tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<uint32_t> tokens;
    if (!args.text_path.empty()) {
        std::ifstream ifs(args.text_path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "Failed to open text file: %s\n", args.text_path.c_str());
            return 1;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string text = oss.str();

        tokens = tok.encode(text);
        if (args.max_tokens > 0 && tokens.size() > args.max_tokens) {
            tokens.resize(args.max_tokens);
        }
        if (args.dump_tokens > 0) {
            const size_t n = std::min<size_t>(args.dump_tokens, tokens.size());
            std::printf("mxw_tokenizer: total_tokens=%zu first_%zu=[", tokens.size(), n);
            for (size_t i = 0; i < n; ++i) {
                std::printf("%s%u", i ? "," : "", tokens[i]);
            }
            std::printf("]\n");
            std::fflush(stdout);
        }
        if (tokens.size() < 2) {
            std::fprintf(stderr, "Not enough tokens (%zu) to compute perplexity.\n", tokens.size());
            return 1;
        }
    }

    // 3. Create & load engine
    std::unique_ptr<mxw::InferenceEngine> engine;
    if (args.backend == "cuda") {
#ifdef MXW_ENABLE_CUDA
        engine = mxw::create_cuda_engine();
#else
        std::fprintf(stderr, "CUDA backend not compiled in.\n");
        return 1;
#endif
    } else {
        engine = mxw::create_cpu_engine();
    }

    // Auto-select HYBRID KV for Qwen3.5 (and auto-switch with warning if --kv int8 was requested).
    if (FILE* mf = std::fopen(args.model_path.c_str(), "rb")) {
        MxwHeader peek{};
        if (std::fread(&peek, sizeof(peek), 1, mf) == 1 &&
            peek.magic == MXW_MAGIC &&
            peek.arch_id == MXW_ARCH_QWEN3_5) {
            if (!args.kv_explicit) {
                args.kv = "hybrid";
            } else if (args.kv == "int8") {
                std::fprintf(stderr,
                             "[eval_ppl] Warning: --kv int8 is not supported for Qwen3.5; "
                             "auto-switching to --kv hybrid\n");
                args.kv = "hybrid";
            }
        }
        std::fclose(mf);
    }

    mxw::EngineConfig cfg;
    cfg.max_seq_len = std::max(args.ctx, args.max_seq);
    cfg.prefill_chunk_size = args.prefill_chunk;
    cfg.active_vocab_size = static_cast<uint32_t>(tok.vocab_size());
    if (args.kv == "fp32") {
        cfg.kv_dtype = mxw::KvCacheDtype::FP32;
    } else if (args.kv == "hybrid") {
        cfg.kv_dtype = mxw::KvCacheDtype::HYBRID;
    } else {
        cfg.kv_dtype = mxw::KvCacheDtype::INT8;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    if (!engine->load(args.model_path, cfg, &err)) {
        std::fprintf(stderr, "Engine load failed: %s\n", err.c_str());
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

    const MxwHeader& hdr = engine->model_config();
    const size_t V = hdr.vocab_size;
    const bool use_bos = (args.bos == "replace");
    uint32_t bos_id = hdr.bos_token_id;
    if (use_bos) {
        const std::vector<uint32_t> b = tok.encode("<|startoftext|>");
        if (b.size() == 1 && b[0] < V) bos_id = b[0];
        tokens.insert(tokens.begin(), bos_id);  // llama-perplexity tokenizes with add_bos=true
    }
    std::vector<float> logits(V, 0.0f);

    const mxw::EngineMemoryUsage mem = engine->memory_usage();
    std::printf(
        "eval_ppl: model=%s backend=%s kv=%s ctx=%u stride=%u bos=%s tokens=%zu load=%.2fs "
        "vram_arena=%.2fMiB (weights=%.2f kv=%.2f act=%.2f)\n",
        args.model_path.c_str(), args.backend.c_str(), args.kv.c_str(),
        args.ctx, args.stride, args.bos.c_str(), tokens.size(), load_s,
        static_cast<double>(mem.total_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(mem.weights_bytes) / (1024.0 * 1024.0),
        static_cast<double>(mem.kv_cache_bytes) / (1024.0 * 1024.0),
        static_cast<double>(mem.activations_bytes) / (1024.0 * 1024.0));
    std::fflush(stdout);

    if (!args.golden_kl_path.empty()) {
        if (!run_golden_kl(*engine, args.golden_kl_path, tok.vocab_size())) {
            return 1;
        }
        if (args.text_path.empty()) {
            return 0;
        }
    }

    // 4. Sliding-window / chunked OR continuous perplexity evaluation
    double total_nll = 0.0;
    double total_nll_sq = 0.0;
    size_t scored_tokens = 0;
    size_t window_idx = 0;
    std::ofstream nll_ofs;
    if (!args.dump_nll_path.empty()) {
        nll_ofs.open(args.dump_nll_path);
        if (!nll_ofs) {
            std::fprintf(stderr, "Failed to open --dump-nll output: %s\n", args.dump_nll_path.c_str());
            return 1;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();

    if (args.continuous) {
        if (tokens.size() > cfg.max_seq_len) {
            std::fprintf(stderr,
                         "--continuous requires tokens.size() (%zu) <= max_seq (%u); increase --max-seq\n",
                         tokens.size(), cfg.max_seq_len);
            return 1;
        }
        const size_t first_target = args.second_half ? static_cast<size_t>(args.ctx / 2) : 1u;
        if (first_target >= tokens.size()) {
            std::fprintf(stderr, "Not enough tokens (%zu) for --continuous first_target=%zu\n",
                         tokens.size(), first_target);
            return 1;
        }
        engine->reset_kv_cache();
        if (first_target > 1) {
            if (!engine->prefill(tokens.data(), first_target, 0, &err)) {
                std::fprintf(stderr, "continuous prefill failed: %s\n", err.c_str());
                return 1;
            }
        }
        double block_nll = 0.0;
        size_t block_scored = 0;
        for (size_t target_idx = first_target; target_idx < tokens.size(); ++target_idx) {
            const uint32_t input_pos = static_cast<uint32_t>(target_idx - 1);
            if (!(first_target > 1 && target_idx == first_target)) {
                if (!engine->prefill(tokens.data() + input_pos, 1, input_pos, &err)) {
                    std::fprintf(stderr, "continuous step failed at pos=%u: %s\n", input_pos, err.c_str());
                    return 1;
                }
            }
            if (!engine->copy_logits(logits.data(), V)) {
                std::fprintf(stderr, "copy_logits failed at pos=%u\n", input_pos);
                return 1;
            }
            const double nll = target_nll_from_logits(logits.data(), V, tokens[target_idx]);
            if (!std::isfinite(nll)) {
                std::fprintf(stderr, "Non-finite NLL at token index %zu (id=%u)\n",
                             target_idx, tokens[target_idx]);
                return 1;
            }
            block_nll += nll;
            total_nll += nll;
            total_nll_sq += nll * nll;
            if (nll_ofs) nll_ofs << nll << '\n';
            ++block_scored;
            ++scored_tokens;
            if ((target_idx + 1) % args.ctx == 0 || target_idx + 1 == tokens.size()) {
                ++window_idx;
                if (!args.quiet) {
                    const double cum_ppl = std::exp(total_nll / static_cast<double>(scored_tokens));
                    const double blk_ppl = std::exp(block_nll / static_cast<double>(block_scored));
                    std::printf("  cont-block %zu [..%zu) scored=%zu block_ppl=%.4f cum_ppl=%.4f\n",
                                window_idx, target_idx + 1, block_scored, blk_ppl, cum_ppl);
                    std::fflush(stdout);
                }
                block_nll = 0.0;
                block_scored = 0;
            }
        }
    } else
    for (size_t win_start = 0; win_start + 1 < tokens.size(); win_start += args.stride) {
        const size_t win_end = std::min(tokens.size(), win_start + static_cast<size_t>(args.ctx));
        const size_t win_len = win_end - win_start;
        if (win_len < 2) break;

        const size_t overlap = args.second_half
            ? static_cast<size_t>(args.ctx / 2)
            : ((win_start == 0) ? 0 : (static_cast<size_t>(args.ctx) - static_cast<size_t>(args.stride)));
        if (args.second_half && win_len < static_cast<size_t>(args.ctx)) break;
        const size_t first_target = std::max<size_t>(1, overlap);
        if (first_target >= win_len) continue;

        engine->reset_kv_cache();
        const uint32_t saved_first = tokens[win_start];
        if (use_bos) tokens[win_start] = bos_id;  // llama-perplexity: tokens[batch_start] = BOS per chunk

        // If we have an unscored context prefix, batch it through prefill().
        // prefill() computes logits for the last token of the prefix (index first_target - 1).
        size_t pos = 0;
        if (first_target > 1) {
            if (!engine->prefill(tokens.data() + win_start, first_target, 0, &err)) {
                std::fprintf(stderr, "prefill failed at win_start=%zu: %s\n", win_start, err.c_str());
                return 1;
            }
            pos = first_target - 1;
        }

        double win_nll = 0.0;
        size_t win_scored = 0;

        for (size_t target_idx = first_target; target_idx < win_len; ++target_idx) {
            const uint32_t input_pos = static_cast<uint32_t>(target_idx - 1);
            if (!(first_target > 1 && target_idx == first_target)) {
                // Use prefill() with count=1 (dispatches directly to forward_token)
                // so the entire eval path goes through prefill() + copy_logits().
                if (!engine->prefill(tokens.data() + win_start + input_pos, 1, input_pos, &err)) {
                    std::fprintf(stderr, "step failed at win_start=%zu pos=%u: %s\n",
                                 win_start, input_pos, err.c_str());
                    return 1;
                }
            }
            if (!engine->copy_logits(logits.data(), V)) {
                std::fprintf(stderr, "copy_logits failed at win_start=%zu pos=%u\n", win_start, input_pos);
                return 1;
            }
            const double nll = target_nll_from_logits(logits.data(), V, tokens[win_start + target_idx]);
            if (!std::isfinite(nll)) {
                std::fprintf(stderr, "Non-finite NLL at token index %zu (id=%u)\n",
                             win_start + target_idx, tokens[win_start + target_idx]);
                return 1;
            }
            win_nll += nll;
            total_nll += nll;
            total_nll_sq += nll * nll;
            if (nll_ofs) nll_ofs << nll << '\n';
            win_scored++;
            scored_tokens++;
            pos = target_idx;
        }
        (void)pos;
        if (use_bos) tokens[win_start] = saved_first;

        ++window_idx;
        if (!args.quiet) {
            const double cum_nll = total_nll / static_cast<double>(scored_tokens);
            const double win_ppl = std::exp(win_nll / static_cast<double>(win_scored));
            const double cum_ppl = std::exp(cum_nll);
            std::printf("  chunk %zu [%zu..%zu) scored=%zu chunk_ppl=%.4f cum_ppl=%.4f\n",
                        window_idx, win_start, win_end, win_scored, win_ppl, cum_ppl);
            std::fflush(stdout);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double mean_nll = total_nll / static_cast<double>(scored_tokens);
    const double ppl = std::exp(mean_nll);
    const double var = std::max(0.0, (total_nll_sq / static_cast<double>(scored_tokens)) - mean_nll * mean_nll);
    const double se_nll = std::sqrt(var / static_cast<double>(scored_tokens));
    const double ppl_se = ppl * se_nll;

    std::printf(
        "RESULT: scored=%zu chunks=%zu nll=%.6f ppl=%.4f +/- %.4f elapsed=%.2fs (%.2f tok/s)\n",
        scored_tokens, window_idx, mean_nll, ppl, ppl_se, elapsed_s,
        static_cast<double>(scored_tokens) / std::max(elapsed_s, 1e-9));
    return 0;
}
