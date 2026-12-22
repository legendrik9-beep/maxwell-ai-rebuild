#include "engine.h"
#include "mxw_format.h"
#include "tokenizer.h"

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct CliOptions {
    std::string model_path;
    std::string tokenizer_dir;
    std::string prompt;
    bool has_prompt = false;
    std::string system_prompt;
    bool no_think = false;
    uint32_t max_seq = 4096;
    mxw::KvCacheDtype kv_dtype = mxw::KvCacheDtype::INT8;
    bool use_cpu = false;
    uint32_t max_tokens = 512;
    float temperature = 0.6f;
    uint32_t top_k = 20;
    float top_p = 0.95f;
    uint64_t seed = 42;
    bool show_stats = false;
};

struct TurnStats {
    bool valid = false;
    size_t prefill_tokens = 0;
    double prefill_ms = 0.0;
    size_t generated_tokens = 0;
    size_t decode_steps = 0;
    double decode_ms = 0.0;
};

// Buffers decoded token bytes so multi-byte UTF-8 sequences split across BPE tokens
// (e.g. German umlauts, emojis) are emitted only once complete.
class Utf8StreamPrinter {
public:
    void push(const std::string& bytes) {
        buf_.append(bytes);
        flush_complete();
    }

    void flush_all() {
        if (!buf_.empty()) {
            std::fwrite(buf_.data(), 1, buf_.size(), stdout);
            std::fflush(stdout);
            buf_.clear();
        }
    }

private:
    static size_t utf8_expected_len(unsigned char lead) {
        if ((lead & 0x80u) == 0x00u) return 1;
        if ((lead & 0xE0u) == 0xC0u) return 2;
        if ((lead & 0xF0u) == 0xE0u) return 3;
        if ((lead & 0xF8u) == 0xF0u) return 4;
        return 0; // Invalid lead byte / stray continuation byte
    }

    static bool is_continuation(unsigned char b) {
        return (b & 0xC0u) == 0x80u;
    }

    void flush_complete() {
        size_t i = 0;
        const size_t n = buf_.size();
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(buf_[i]);
            const size_t expected = utf8_expected_len(c);
            if (expected == 0) {
                // Emit invalid byte immediately instead of stalling.
                ++i;
                continue;
            }
            if (expected == 1) {
                ++i;
                continue;
            }
            if (i + expected > n) {
                // Check whether the bytes seen so far are valid continuation bytes.
                bool valid_prefix = true;
                for (size_t j = i + 1; j < n; ++j) {
                    if (!is_continuation(static_cast<unsigned char>(buf_[j]))) {
                        valid_prefix = false;
                        break;
                    }
                }
                if (valid_prefix) {
                    break; // Wait for the remaining bytes of this codepoint.
                }
                // Malformed prefix: emit lead byte and continue.
                ++i;
                continue;
            }
            bool valid = true;
            for (size_t j = 1; j < expected; ++j) {
                if (!is_continuation(static_cast<unsigned char>(buf_[i + j]))) {
                    valid = false;
                    break;
                }
            }
            i += valid ? expected : 1;
        }
        if (i > 0) {
            std::fwrite(buf_.data(), 1, i, stdout);
            std::fflush(stdout);
            buf_.erase(0, i);
        }
    }

    std::string buf_;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <path.mxw> --tokenizer <dir> [options]\n"
                 "\n"
                 "Required:\n"
                 "  --model <path.mxw>     Path to .mxw model file\n"
                 "  --tokenizer <dir>      Directory containing vocab.json / merges.txt / tokenizer.json\n"
                 "\n"
                 "Options:\n"
                 "  --prompt \"...\"         Single-shot prompt mode (omit for interactive REPL)\n"
                 "  --system \"...\"         Optional system prompt\n"
                 "  --no-think             Insert empty <think>\\n\\n</think>\\n\\n block (Qwen3 non-thinking mode)\n"
                 "  --max-seq <N>          Max KV cache sequence length (default: 4096)\n"
                 "  --kv <int8|fp32>       KV cache precision (default: int8)\n"
                 "  --cpu                  Use CPU fallback engine instead of CUDA\n"
                 "  --max-tokens <N>       Max generated tokens per turn (default: 512)\n"
                 "  --temp <f>             Sampling temperature, 0 = greedy (default: 0.6)\n"
                 "  --top-k <N>            Top-k sampling, 0 = disabled (default: 20)\n"
                 "  --top-p <f>            Top-p nucleus sampling (default: 0.95)\n"
                 "  --seed <u64>           RNG seed (default: 42)\n"
                 "  --stats                Print timing, context, and memory stats after each reply\n"
                 "  -h, --help             Show this help message\n"
                 "\n"
                 "REPL commands:\n"
                 "  /reset                 Reset KV cache and context position\n"
                 "  /stats                 Print current stats and arena memory usage\n"
                 "  /quit, /exit           Exit the chat REPL\n",
                 prog);
}

bool parse_u32(const char* s, uint32_t& out) {
    char* end = nullptr;
    unsigned long val = std::strtoul(s, &end, 10);
    if (!s[0] || !end || *end != '\0') return false;
    out = static_cast<uint32_t>(val);
    return true;
}

bool parse_u64(const char* s, uint64_t& out) {
    char* end = nullptr;
    unsigned long long val = std::strtoull(s, &end, 10);
    if (!s[0] || !end || *end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

bool parse_f32(const char* s, float& out) {
    char* end = nullptr;
    float val = std::strtof(s, &end);
    if (!s[0] || !end || *end != '\0') return false;
    out = val;
    return true;
}

bool parse_args(int argc, char** argv, CliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: %s requires a value\n", flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--model") {
            const char* v = need_val("--model");
            if (!v) return false;
            opts.model_path = v;
        } else if (arg == "--tokenizer") {
            const char* v = need_val("--tokenizer");
            if (!v) return false;
            opts.tokenizer_dir = v;
        } else if (arg == "--prompt") {
            const char* v = need_val("--prompt");
            if (!v) return false;
            opts.prompt = v;
            opts.has_prompt = true;
        } else if (arg == "--system") {
            const char* v = need_val("--system");
            if (!v) return false;
            opts.system_prompt = v;
        } else if (arg == "--no-think") {
            opts.no_think = true;
        } else if (arg == "--max-seq") {
            const char* v = need_val("--max-seq");
            if (!v || !parse_u32(v, opts.max_seq) || opts.max_seq < 2) {
                std::fprintf(stderr, "Error: invalid --max-seq value\n");
                return false;
            }
        } else if (arg == "--kv") {
            const char* v = need_val("--kv");
            if (!v) return false;
            const std::string kv = v;
            if (kv == "int8" || kv == "INT8") {
                opts.kv_dtype = mxw::KvCacheDtype::INT8;
            } else if (kv == "fp32" || kv == "FP32") {
                opts.kv_dtype = mxw::KvCacheDtype::FP32;
            } else {
                std::fprintf(stderr, "Error: --kv must be 'int8' or 'fp32'\n");
                return false;
            }
        } else if (arg == "--cpu") {
            opts.use_cpu = true;
        } else if (arg == "--max-tokens") {
            const char* v = need_val("--max-tokens");
            if (!v || !parse_u32(v, opts.max_tokens) || opts.max_tokens == 0) {
                std::fprintf(stderr, "Error: invalid --max-tokens value\n");
                return false;
            }
        } else if (arg == "--temp") {
            const char* v = need_val("--temp");
            if (!v || !parse_f32(v, opts.temperature) || opts.temperature < 0.0f) {
                std::fprintf(stderr, "Error: invalid --temp value\n");
                return false;
            }
        } else if (arg == "--top-k") {
            const char* v = need_val("--top-k");
            if (!v || !parse_u32(v, opts.top_k)) {
                std::fprintf(stderr, "Error: invalid --top-k value\n");
                return false;
            }
        } else if (arg == "--top-p") {
            const char* v = need_val("--top-p");
            if (!v || !parse_f32(v, opts.top_p) || opts.top_p <= 0.0f || opts.top_p > 1.0f) {
                std::fprintf(stderr, "Error: invalid --top-p value (must be in (0, 1])\n");
                return false;
            }
        } else if (arg == "--seed") {
            const char* v = need_val("--seed");
            if (!v || !parse_u64(v, opts.seed)) {
                std::fprintf(stderr, "Error: invalid --seed value\n");
                return false;
            }
        } else if (arg == "--stats") {
            opts.show_stats = true;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            return false;
        }
    }

    if (opts.model_path.empty() || opts.tokenizer_dir.empty()) {
        std::fprintf(stderr, "Error: --model and --tokenizer are required\n");
        return false;
    }
    return true;
}

void append_encoded(const mxw::Tokenizer& tok,
                    const std::string& text,
                    std::vector<uint32_t>& out) {
    if (text.empty()) return;
    const std::vector<uint32_t> ids = tok.encode(text);
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<uint32_t> build_turn_delta_tokens(const MxwHeader& hdr,
                                              const mxw::Tokenizer& tok,
                                              const CliOptions& opts,
                                              const std::string& user_msg,
                                              uint32_t current_pos,
                                              bool close_prev_assistant_turn) {
    std::vector<uint32_t> tokens;

    if (close_prev_assistant_turn) {
        // Close the previous assistant turn before appending the next user message.
        tokens.push_back(hdr.im_end_token_id);
        append_encoded(tok, "\n", tokens);
    }

    if (current_pos == 0 && !opts.system_prompt.empty()) {
        tokens.push_back(hdr.im_start_token_id);
        append_encoded(tok, "system\n" + opts.system_prompt, tokens);
        tokens.push_back(hdr.im_end_token_id);
        append_encoded(tok, "\n", tokens);
    }

    tokens.push_back(hdr.im_start_token_id);
    append_encoded(tok, "user\n" + user_msg, tokens);
    tokens.push_back(hdr.im_end_token_id);
    append_encoded(tok, "\n", tokens);

    tokens.push_back(hdr.im_start_token_id);
    append_encoded(tok, "assistant\n", tokens);

    if (opts.no_think) {
        tokens.push_back(hdr.think_start_token_id);
        append_encoded(tok, "\n\n", tokens);
        tokens.push_back(hdr.think_end_token_id);
        append_encoded(tok, "\n\n", tokens);
    }

    return tokens;
}

double bytes_to_mib(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void print_stats(const mxw::InferenceEngine& engine,
                 uint32_t current_pos,
                 uint32_t max_seq,
                 const TurnStats& st) {
    const mxw::EngineMemoryUsage mem = engine.memory_usage();
    const double prefill_tps = (st.valid && st.prefill_ms > 0.0)
                                   ? (static_cast<double>(st.prefill_tokens) * 1000.0 / st.prefill_ms)
                                   : 0.0;
    const double decode_tps = (st.valid && st.decode_steps > 0 && st.decode_ms > 0.0)
                                  ? (static_cast<double>(st.decode_steps) * 1000.0 / st.decode_ms)
                                  : 0.0;

    std::printf("\n[stats] prefill: %zu tok (%.2f ms, %.2f tok/s) | "
                "decode: %zu tok (%.2f ms / %zu steps, %.2f tok/s) | "
                "ctx: %u/%u | "
                "arena: %.2f MiB (w=%.2f, kv=%.2f, act=%.2f MiB)\n",
                st.prefill_tokens, st.prefill_ms, prefill_tps,
                st.generated_tokens, st.decode_ms, st.decode_steps, decode_tps,
                current_pos, max_seq,
                bytes_to_mib(mem.total_bytes()),
                bytes_to_mib(mem.weights_bytes),
                bytes_to_mib(mem.kv_cache_bytes),
                bytes_to_mib(mem.activations_bytes));
    std::fflush(stdout);
}

bool run_turn(mxw::InferenceEngine& engine,
              const mxw::Tokenizer& tok,
              const CliOptions& opts,
              const std::string& user_msg,
              uint32_t& current_pos,
              bool& has_assistant_turn,
              TurnStats& out_stats) {
    const MxwHeader& hdr = engine.model_config();

    const std::vector<uint32_t> delta =
        build_turn_delta_tokens(hdr, tok, opts, user_msg, current_pos, has_assistant_turn);

    if (delta.empty()) {
        std::fprintf(stderr, "Error: empty prompt token sequence\n");
        return false;
    }

    if (current_pos + delta.size() >= opts.max_seq) {
        std::printf("[Kontext-Limit erreicht: pos=%u, benötigt=%zu, max_seq=%u. Bitte /reset ausführen.]\n",
                    current_pos, delta.size(), opts.max_seq);
        std::fflush(stdout);
        return true;
    }

    std::string err;
    const auto t_prefill_start = Clock::now();
    if (!engine.prefill(delta.data(), delta.size(), current_pos, &err)) {
        std::fprintf(stderr, "Error during prefill: %s\n", err.c_str());
        return false;
    }
    const auto t_prefill_end = Clock::now();

    current_pos += static_cast<uint32_t>(delta.size());
    has_assistant_turn = true;

    TurnStats st;
    st.valid = true;
    st.prefill_tokens = delta.size();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    mxw::SamplingParams sampling;
    sampling.temperature = opts.temperature;
    sampling.top_k = opts.top_k;
    sampling.top_p = opts.top_p;
    sampling.seed = opts.seed;

    Utf8StreamPrinter printer;
    bool hit_ctx_limit = false;
    bool hit_eos = false;
    uint32_t pending_tok = 0;
    bool has_pending = false;

    for (uint32_t step = 0; step < opts.max_tokens; ++step) {
        uint32_t next_tok = 0;
        if (!has_pending) {
            // First token is sampled directly from the prefill logits.
            next_tok = engine.sample_next_token(sampling);
        } else {
            if (current_pos >= opts.max_seq - 1) {
                hit_ctx_limit = true;
                break;
            }
            const auto t0 = Clock::now();
            if (!engine.forward_token(pending_tok, current_pos, true, &err)) {
                printer.flush_all();
                std::fprintf(stderr, "\nError during decode at pos %u: %s\n", current_pos, err.c_str());
                return false;
            }
            ++current_pos;
            next_tok = engine.sample_next_token(sampling);
            const auto t1 = Clock::now();
            st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++st.decode_steps;
        }

        if (next_tok == hdr.im_end_token_id || next_tok == hdr.eos_token_id) {
            hit_eos = true;
            break;
        }

        printer.push(tok.decode_token(next_tok));
        ++st.generated_tokens;

        pending_tok = next_tok;
        has_pending = true;

        if (current_pos >= opts.max_seq - 1) {
            hit_ctx_limit = true;
            break;
        }
    }

    // In REPL mode, if generation ended on max_tokens (not EOS and not context limit),
    // keep the KV cache aligned with the last emitted token.
    if (!opts.has_prompt && !hit_eos && !hit_ctx_limit && has_pending && current_pos < opts.max_seq - 1) {
        const auto t0 = Clock::now();
        if (!engine.forward_token(pending_tok, current_pos, false, &err)) {
            printer.flush_all();
            std::fprintf(stderr, "\nError flushing last token to KV cache: %s\n", err.c_str());
            return false;
        }
        const auto t1 = Clock::now();
        ++current_pos;
        st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++st.decode_steps;
    }

    printer.flush_all();
    std::putchar('\n');
    if (hit_ctx_limit) {
        std::printf("[Kontext-Limit erreicht: pos=%u/%u. Bitte /reset ausführen.]\n",
                    current_pos, opts.max_seq);
    }
    std::fflush(stdout);

    out_stats = st;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load(opts.tokenizer_dir, &err)) {
        std::fprintf(stderr, "Error loading tokenizer from '%s': %s\n",
                     opts.tokenizer_dir.c_str(), err.c_str());
        return 1;
    }

    std::unique_ptr<mxw::InferenceEngine> engine;
    if (opts.use_cpu) {
        engine = mxw::create_cpu_engine();
    } else {
#ifdef MXW_ENABLE_CUDA
        engine = mxw::create_cuda_engine();
#else
        std::fprintf(stderr, "Warning: CUDA backend not compiled in; falling back to CPU engine.\n");
        engine = mxw::create_cpu_engine();
#endif
    }

    if (!engine) {
        std::fprintf(stderr, "Error: failed to create inference engine\n");
        return 1;
    }

    mxw::EngineConfig cfg;
    cfg.max_seq_len = opts.max_seq;
    cfg.kv_dtype = opts.kv_dtype;

    if (!engine->load(opts.model_path, cfg, &err)) {
        std::fprintf(stderr, "Error loading model '%s': %s\n",
                     opts.model_path.c_str(), err.c_str());
        return 1;
    }

    const MxwHeader& hdr = engine->model_config();
    const mxw::EngineMemoryUsage mem = engine->memory_usage();
    const char* backend_name = (engine->backend_kind() == mxw::BackendKind::CUDA) ? "CUDA" : "CPU";
    const char* kv_name = (opts.kv_dtype == mxw::KvCacheDtype::INT8) ? "int8" : "fp32";

    std::fprintf(stderr,
                 "[mxw_chat] backend=%s kv=%s max_seq=%u mode=%s arena=%.2f MiB "
                 "(w=%.2f, kv=%.2f, act=%.2f) | special=[im_start=%u, im_end=%u, eos=%u, think=%u/%u]\n",
                 backend_name, kv_name, opts.max_seq,
                 opts.no_think ? "no-think" : "think",
                 bytes_to_mib(mem.total_bytes()),
                 bytes_to_mib(mem.weights_bytes),
                 bytes_to_mib(mem.kv_cache_bytes),
                 bytes_to_mib(mem.activations_bytes),
                 hdr.im_start_token_id, hdr.im_end_token_id, hdr.eos_token_id,
                 hdr.think_start_token_id, hdr.think_end_token_id);

    uint32_t current_pos = 0;
    bool has_assistant_turn = false;
    TurnStats last_stats;

    if (opts.has_prompt) {
        if (!run_turn(*engine, tok, opts, opts.prompt, current_pos, has_assistant_turn, last_stats)) {
            return 1;
        }
        if (opts.show_stats) {
            print_stats(*engine, current_pos, opts.max_seq, last_stats);
        }
        return 0;
    }

    // Interactive / piped multi-turn ChatML REPL.
    std::fprintf(stderr, "[mxw_chat] REPL ready. Commands: /reset, /stats, /quit, /exit\n");
    std::string line;
    for (;;) {
        std::printf("\n> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) {
            std::putchar('\n');
            std::fflush(stdout);
            break;
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line == "/quit" || line == "/exit") {
            break;
        }
        if (line == "/reset") {
            engine->reset_kv_cache();
            current_pos = 0;
            has_assistant_turn = false;
            last_stats = TurnStats{};
            std::printf("[KV-Cache zurückgesetzt: pos=0/%u]\n", opts.max_seq);
            std::fflush(stdout);
            continue;
        }
        if (line == "/stats") {
            print_stats(*engine, current_pos, opts.max_seq, last_stats);
            continue;
        }

        if (!run_turn(*engine, tok, opts, line, current_pos, has_assistant_turn, last_stats)) {
            return 1;
        }
        if (opts.show_stats) {
            print_stats(*engine, current_pos, opts.max_seq, last_stats);
        }
    }

    return 0;
}
