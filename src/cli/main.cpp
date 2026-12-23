#include "engine.h"
#include "mxw_format.h"
#include "tokenizer.h"

#include <chrono>
#include <cinttypes>
#include <cmath>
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
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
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

struct ReplState {
    uint32_t current_pos = 0;
    bool has_assistant_turn = false;
    bool bos_sent = false;  // LFM3: <|startoftext|> emitted exactly once per session (reset by /reset)
    bool has_pending_think_strip = false;
    uint32_t pending_strip_pos = 0;
    std::vector<uint32_t> pending_visible_tokens;
};

// Dynamically resolved special tokens (LFM3: from tokenizer; Qwen3: legacy behaviour).
struct SpecialIds {
    uint32_t bos = 0;
    uint32_t im_start = 0;
    uint32_t im_end = 0;
    uint32_t eot = 0;
    uint32_t think_start = 0;
    uint32_t think_end = 0;
};

uint32_t resolve_special_token(const mxw::Tokenizer& tok, const char* text, uint32_t fallback, uint32_t vocab_size) {
    const std::vector<uint32_t> ids = tok.encode(text);
    if (ids.size() == 1 && ids[0] < vocab_size) return ids[0];
    return fallback;
}

// Strips trailing whitespace from a visible-answer token sequence (chat_template.jinja: `| trim`).
void trim_trailing_whitespace(std::vector<uint32_t>& ids, const mxw::Tokenizer& tok) {
    while (!ids.empty()) {
        std::string piece = tok.decode_token(ids.back());
        size_t end = piece.size();
        while (end > 0 && (piece[end - 1] == '\n' || piece[end - 1] == '\r' ||
                           piece[end - 1] == ' '  || piece[end - 1] == '\t')) {
            --end;
        }
        if (end == piece.size()) return;
        ids.pop_back();
        if (end > 0) {
            const std::vector<uint32_t> t = tok.encode(piece.substr(0, end));
            ids.insert(ids.end(), t.begin(), t.end());
            return;
        }
    }
}

uint32_t resolve_endoftext_token_id(const mxw::Tokenizer& tok, const MxwHeader& hdr) {
    const std::vector<uint32_t> ids = tok.encode("<|endoftext|>");
    if (ids.size() == 1 && ids[0] < hdr.vocab_size) {
        return ids[0];
    }
    if (hdr.vocab_size > 151643u) {
        return 151643u;
    }
    return hdr.eos_token_id;
}

std::vector<uint32_t> extract_visible_after_think(const std::vector<uint32_t>& generated_ids,
                                                  size_t think_end_idx,
                                                  const mxw::Tokenizer& tok) {
    size_t start = think_end_idx + 1;
    std::vector<uint32_t> out;
    while (start < generated_ids.size()) {
        const std::string piece = tok.decode_token(generated_ids[start]);
        size_t first_non_nl = 0;
        while (first_non_nl < piece.size() &&
               (piece[first_non_nl] == '\n' || piece[first_non_nl] == '\r')) {
            ++first_non_nl;
        }
        if (first_non_nl == piece.size()) {
            ++start;
            continue;
        }
        if (first_non_nl > 0) {
            const std::vector<uint32_t> trimmed = tok.encode(piece.substr(first_non_nl));
            out.insert(out.end(), trimmed.begin(), trimmed.end());
            ++start;
        }
        break;
    }
    if (start < generated_ids.size()) {
        out.insert(out.end(),
                   generated_ids.begin() + static_cast<std::ptrdiff_t>(start),
                   generated_ids.end());
    }
    return out;
}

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
                 "  --no-think             Empty think block: Qwen3 <think>\\n\\n</think>\\n\\n, LFM3 <think></think>\n"
                 "  --max-seq <N>          Max KV cache sequence length (default: 4096; LFM3 e.g. 8192/16384/32768)\n"
                 "  --kv <int8|fp32>       KV cache precision (default: int8)\n"
                 "  --cpu                  Use CPU fallback engine instead of CUDA\n"
                 "  --max-tokens <N>       Max generated tokens per turn (default: 512)\n"
                 "  --temp <f>             Sampling temperature, 0 = greedy (default: 0.6)\n"
                 "  --top-k <N>            Top-k sampling, 0 = disabled (default: 20)\n"
                 "  --top-p <f>            Top-p nucleus sampling (default: 0.95)\n"
                 "  --presence-penalty <f> Presence penalty for seen tokens (default: 0.0; Qwen3 --no-think: 1.5)\n"
                 "  --rep-penalty <f>      Repetition penalty, > 0 (default: 1.0 = disabled)\n"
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
        } else if (arg == "--presence-penalty") {
            const char* v = need_val("--presence-penalty");
            if (!v || !parse_f32(v, opts.presence_penalty) || !std::isfinite(opts.presence_penalty)) {
                std::fprintf(stderr, "Error: invalid --presence-penalty value\n");
                return false;
            }
        } else if (arg == "--rep-penalty") {
            const char* v = need_val("--rep-penalty");
            if (!v || !parse_f32(v, opts.repetition_penalty) || !std::isfinite(opts.repetition_penalty) ||
                opts.repetition_penalty <= 0.0f) {
                std::fprintf(stderr, "Error: invalid --rep-penalty value (must be > 0)\n");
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

// LFM3 delta, 1:1 with chat_template.jinja:
//   [<|startoftext|>] (once) [<|im_start|>system\n..<|im_end|>\n] <|im_start|>user\n..<|im_end|>\n
//   <|im_start|>assistant\n   (+ "<think></think>" in --no-think; "<think>" in think mode is
//   forwarded separately by run_turn() AFTER the state snapshot).
// `rewind_prefix` (non-empty only when applying think-strip) = <think></think> + trimmed visible answer.
std::vector<uint32_t> build_lfm3_turn_delta(const SpecialIds& ids,
                                            const mxw::Tokenizer& tok,
                                            const CliOptions& opts,
                                            const std::string& user_msg,
                                            const ReplState& state,
                                            bool close_prev_assistant_turn,
                                            const std::vector<uint32_t>& rewind_prefix) {
    std::vector<uint32_t> tokens = rewind_prefix;
    if (close_prev_assistant_turn) {
        tokens.push_back(ids.im_end);
        append_encoded(tok, "\n", tokens);
    }
    if (!state.bos_sent) {
        tokens.push_back(ids.bos);
        if (!opts.system_prompt.empty()) {
            tokens.push_back(ids.im_start);
            append_encoded(tok, "system\n" + opts.system_prompt, tokens);
            tokens.push_back(ids.im_end);
            append_encoded(tok, "\n", tokens);
        }
    }
    tokens.push_back(ids.im_start);
    append_encoded(tok, "user\n" + user_msg, tokens);
    tokens.push_back(ids.im_end);
    append_encoded(tok, "\n", tokens);
    tokens.push_back(ids.im_start);
    append_encoded(tok, "assistant\n", tokens);
    if (opts.no_think) {
        tokens.push_back(ids.think_start);
        tokens.push_back(ids.think_end);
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
              const SpecialIds& sid,
              const std::string& user_msg,
              ReplState& state,
              TurnStats& out_stats) {
    const MxwHeader& hdr = engine.model_config();
    const bool is_lfm3 = (hdr.arch_id == MXW_ARCH_LFM3);
    const uint32_t endoftext_token_id = sid.eot;

    uint32_t prefill_start = state.current_pos;
    std::vector<uint32_t> delta;
    const bool applying_think_strip = state.has_pending_think_strip;
    const uint32_t prev_pos_before_strip = state.current_pos;
    const size_t stripped_visible_count = state.pending_visible_tokens.size();

    if (is_lfm3) {
        std::vector<uint32_t> rewind_prefix;
        if (applying_think_strip) {
            // Lossless rewind: conv_state + swa_kv back to assistant_content_start (before <think>),
            // then re-prefill "<think></think>" + trimmed visible answer (template: past turns).
            if (!engine.restore_state_snapshot()) {
                std::fprintf(stderr, "Error: restore_state_snapshot() failed\n");
                return false;
            }
            prefill_start = state.pending_strip_pos;
            rewind_prefix.push_back(sid.think_start);
            rewind_prefix.push_back(sid.think_end);
            rewind_prefix.insert(rewind_prefix.end(), state.pending_visible_tokens.begin(),
                                 state.pending_visible_tokens.end());
        }
        delta = build_lfm3_turn_delta(sid, tok, opts, user_msg, state,
                                      applying_think_strip || state.has_assistant_turn, rewind_prefix);
    } else if (applying_think_strip) {
        prefill_start = state.pending_strip_pos;
        delta = state.pending_visible_tokens;
        const std::vector<uint32_t> turn_delta =
            build_turn_delta_tokens(hdr, tok, opts, user_msg, prefill_start, /*close_prev_assistant_turn=*/true);
        delta.insert(delta.end(), turn_delta.begin(), turn_delta.end());
    } else {
        delta = build_turn_delta_tokens(hdr, tok, opts, user_msg, prefill_start, state.has_assistant_turn);
    }

    if (delta.empty()) {
        std::fprintf(stderr, "Error: empty prompt token sequence\n");
        return false;
    }

    if (prefill_start + delta.size() + (is_lfm3 && !opts.no_think ? 1 : 0) >= opts.max_seq) {
        std::printf("[Kontext-Limit erreicht: pos=%u, benötigt=%zu, max_seq=%u. Bitte /reset ausführen.]\n",
                    prefill_start, delta.size(), opts.max_seq);
        std::fflush(stdout);
        return true;
    }

    std::string err;
    const auto t_prefill_start = Clock::now();
    if (!engine.prefill(delta.data(), delta.size(), prefill_start, &err)) {
        std::fprintf(stderr, "Error during prefill: %s\n", err.c_str());
        return false;
    }

    uint32_t extra_prefill = 0;
    if (is_lfm3 && !opts.no_think) {
        // Snapshot exactly at assistant_content_start (after "<|im_start|>assistant\n", before "<think>").
        if (!engine.save_state_snapshot()) {
            std::fprintf(stderr, "Error: save_state_snapshot() failed\n");
            return false;
        }
        // Template generation prompt in thinking mode: "<|im_start|>assistant\n<think>" (no newline).
        if (!engine.forward_token(sid.think_start, prefill_start + static_cast<uint32_t>(delta.size()),
                                  true, &err)) {
            std::fprintf(stderr, "Error during <think> prefill: %s\n", err.c_str());
            return false;
        }
        extra_prefill = 1;
    }
    const auto t_prefill_end = Clock::now();

    if (applying_think_strip) {
        state.has_pending_think_strip = false;
        state.pending_visible_tokens.clear();
        std::fprintf(stderr,
                     "[mxw_chat] stripped <think> from previous turn: rewound pos %u -> %u (+%zu visible tok)\n",
                     prev_pos_before_strip, prefill_start, stripped_visible_count);
    }

    const uint32_t assistant_content_start = prefill_start + static_cast<uint32_t>(delta.size());
    state.current_pos = assistant_content_start + extra_prefill;
    state.has_assistant_turn = true;
    if (is_lfm3) state.bos_sent = true;

    TurnStats st;
    st.valid = true;
    st.prefill_tokens = delta.size() + extra_prefill;
    st.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    mxw::SamplingParams sampling;
    sampling.temperature = opts.temperature;
    sampling.top_k = opts.top_k;
    sampling.top_p = opts.top_p;
    sampling.presence_penalty = opts.presence_penalty;
    sampling.repetition_penalty = opts.repetition_penalty;
    sampling.seed = opts.seed;

    Utf8StreamPrinter printer;
    bool hit_ctx_limit = false;
    bool hit_eos = false;
    uint32_t pending_tok = 0;
    bool has_pending = false;
    std::vector<uint32_t> generated_ids;
    if (!opts.no_think) {
        generated_ids.reserve(opts.max_tokens);
    }

    auto validate_sampled = [&](uint32_t tok_id) -> bool {
        if (tok_id == mxw::kInvalidToken || tok_id >= hdr.vocab_size) {
            printer.flush_all();
            std::fprintf(stderr,
                         "\nError during sampling at pos %u: invalid token id %u (vocab_size=%u)\n",
                         state.current_pos, tok_id, hdr.vocab_size);
            return false;
        }
        return true;
    };

    for (uint32_t step = 0; step < opts.max_tokens; ++step) {
        uint32_t next_tok = mxw::kInvalidToken;
        if (!has_pending) {
            // First token is sampled directly from the prefill logits.
            next_tok = engine.sample_next_token(sampling);
            if (!validate_sampled(next_tok)) return false;
        } else {
            if (state.current_pos >= opts.max_seq - 1) {
                hit_ctx_limit = true;
                break;
            }
            const auto t0 = Clock::now();
            if (!engine.forward_token(pending_tok, state.current_pos, true, &err)) {
                printer.flush_all();
                std::fprintf(stderr, "\nError during decode at pos %u: %s\n", state.current_pos, err.c_str());
                return false;
            }
            ++state.current_pos;
            next_tok = engine.sample_next_token(sampling);
            const auto t1 = Clock::now();
            st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++st.decode_steps;
            if (!validate_sampled(next_tok)) return false;
        }

        if (next_tok == sid.im_end ||
            (!is_lfm3 && next_tok == hdr.eos_token_id) ||
            next_tok == endoftext_token_id) {
            hit_eos = true;
            break;
        }

        if (!opts.no_think) {
            generated_ids.push_back(next_tok);
        }

        printer.push(tok.decode_token(next_tok));
        ++st.generated_tokens;

        pending_tok = next_tok;
        has_pending = true;

        if (state.current_pos >= opts.max_seq - 1) {
            hit_ctx_limit = true;
            break;
        }
    }

    // In REPL mode, if generation ended on max_tokens (not EOS and not context limit),
    // keep the KV cache aligned with the last emitted token.
    if (!opts.has_prompt && !hit_eos && !hit_ctx_limit && has_pending && state.current_pos < opts.max_seq - 1) {
        const auto t0 = Clock::now();
        if (!engine.forward_token(pending_tok, state.current_pos, false, &err)) {
            printer.flush_all();
            std::fprintf(stderr, "\nError flushing last token to KV cache: %s\n", err.c_str());
            return false;
        }
        const auto t1 = Clock::now();
        ++state.current_pos;
        st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++st.decode_steps;
    }

    printer.flush_all();
    std::putchar('\n');
    if (hit_ctx_limit) {
        std::printf("[Kontext-Limit erreicht: pos=%u/%u. Bitte /reset ausführen.]\n",
                    state.current_pos, opts.max_seq);
    }
    std::fflush(stdout);

    // Multi-turn <think>...</think> stripping (thinking mode only).
    if (!opts.no_think) {
        size_t think_end_idx = generated_ids.size();
        bool saw_think_start = false;
        // LFM3: <think> is part of the prompt (not generated) -> raw think is always "open".
        if (is_lfm3) saw_think_start = true;
        for (size_t i = 0; i < generated_ids.size(); ++i) {
            if (generated_ids[i] == hdr.think_start_token_id) saw_think_start = true;
            if (generated_ids[i] == hdr.think_end_token_id) think_end_idx = i;
        }
        const bool saw_think_end = (think_end_idx < generated_ids.size());

        if (hit_eos && saw_think_end) {
            state.has_pending_think_strip = true;
            state.pending_strip_pos = assistant_content_start;
            state.pending_visible_tokens = extract_visible_after_think(generated_ids, think_end_idx, tok);
            if (is_lfm3) trim_trailing_whitespace(state.pending_visible_tokens, tok);
        } else if (!hit_eos && !hit_ctx_limit && saw_think_start && !saw_think_end) {
            state.has_pending_think_strip = false;
            state.pending_visible_tokens.clear();
            std::fprintf(stderr, "[mxw_chat] max-tokens reached inside <think>; keeping raw turn in KV\n");
        } else {
            state.has_pending_think_strip = false;
            state.pending_visible_tokens.clear();
        }
    }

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
    const bool is_lfm3 = (hdr.arch_id == MXW_ARCH_LFM3);
    SpecialIds sid;
    if (is_lfm3) {
        const uint32_t V = hdr.vocab_size;
        sid.bos         = resolve_special_token(tok, "<|startoftext|>", hdr.bos_token_id, V);
        sid.im_start    = resolve_special_token(tok, "<|im_start|>", hdr.im_start_token_id, V);
        sid.im_end      = resolve_special_token(tok, "<|im_end|>", hdr.im_end_token_id, V);
        sid.eot         = resolve_special_token(tok, "<|endoftext|>", hdr.eos_token_id, V);
        sid.think_start = resolve_special_token(tok, "<think>", hdr.think_start_token_id, V);
        sid.think_end   = resolve_special_token(tok, "</think>", hdr.think_end_token_id, V);
    } else {
        sid.bos         = hdr.bos_token_id;
        sid.im_start    = hdr.im_start_token_id;
        sid.im_end      = hdr.im_end_token_id;
        sid.eot         = resolve_endoftext_token_id(tok, hdr);
        sid.think_start = hdr.think_start_token_id;
        sid.think_end   = hdr.think_end_token_id;
    }
    const uint32_t endoftext_token_id = sid.eot;
    const mxw::EngineMemoryUsage mem = engine->memory_usage();
    const char* backend_name = (engine->backend_kind() == mxw::BackendKind::CUDA) ? "CUDA" : "CPU";
    const char* kv_name = (opts.kv_dtype == mxw::KvCacheDtype::INT8) ? "int8" : "fp32";

    if (is_lfm3) {
        std::fprintf(stderr,
                     "[mxw_chat] arch=LFM3 backend=%s kv=%s max_seq=%u mode=%s arena=%.2f MiB "
                     "(w=%.2f, kv=%.2f, act=%.2f) | special=[bos=%u, im_start=%u, im_end=%u, eot=%u, think=%u/%u]\n",
                     backend_name, kv_name, opts.max_seq, opts.no_think ? "no-think" : "think",
                     bytes_to_mib(mem.total_bytes()), bytes_to_mib(mem.weights_bytes),
                     bytes_to_mib(mem.kv_cache_bytes), bytes_to_mib(mem.activations_bytes),
                     sid.bos, sid.im_start, sid.im_end, sid.eot, sid.think_start, sid.think_end);
    } else
    std::fprintf(stderr,
                 "[mxw_chat] arch=Qwen3 backend=%s kv=%s max_seq=%u mode=%s arena=%.2f MiB "
                 "(w=%.2f, kv=%.2f, act=%.2f) | special=[im_start=%u, im_end=%u, eos=%u, eot=%u, think=%u/%u]\n",
                 backend_name, kv_name, opts.max_seq,
                 opts.no_think ? "no-think" : "think",
                 bytes_to_mib(mem.total_bytes()),
                 bytes_to_mib(mem.weights_bytes),
                 bytes_to_mib(mem.kv_cache_bytes),
                 bytes_to_mib(mem.activations_bytes),
                 hdr.im_start_token_id, hdr.im_end_token_id, hdr.eos_token_id,
                 endoftext_token_id,
                 hdr.think_start_token_id, hdr.think_end_token_id);

    ReplState state;
    TurnStats last_stats;

    if (opts.has_prompt) {
        if (!run_turn(*engine, tok, opts, sid, opts.prompt, state, last_stats)) {
            return 1;
        }
        if (opts.show_stats) {
            print_stats(*engine, state.current_pos, opts.max_seq, last_stats);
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
            state = ReplState{};
            last_stats = TurnStats{};
            std::printf("[KV-Cache zurückgesetzt: pos=0/%u]\n", opts.max_seq);
            std::fflush(stdout);
            continue;
        }
        if (line == "/stats") {
            print_stats(*engine, state.current_pos, opts.max_seq, last_stats);
            continue;
        }

        if (!run_turn(*engine, tok, opts, sid, line, state, last_stats)) {
            return 1;
        }
        if (opts.show_stats) {
            print_stats(*engine, state.current_pos, opts.max_seq, last_stats);
        }
    }

    return 0;
}
