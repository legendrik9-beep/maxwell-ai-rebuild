#include "engine.h"
#include "mxw_format.h"
#include "prompt_lookup.h"
#include "tokenizer.h"

#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct CliOptions {
    std::string model_path;
    std::string tokenizer_dir;
    std::string prompt;
    bool has_prompt = false;
    std::string system_prompt;
    std::string system_file;
    bool stdio_json = false;
    bool no_think = false;
    bool no_specdec = false;
    uint32_t max_seq = 4096;
    mxw::KvCacheDtype kv_dtype = mxw::KvCacheDtype::INT8;
    bool kv_explicit = false;
    bool use_cpu = false;
    uint32_t max_tokens = 512;
    uint32_t think_budget = 0;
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
    size_t spec_rounds = 0;
    size_t spec_drafted = 0;
    size_t spec_accepted = 0;
};

struct ReplState {
    uint32_t current_pos = 0;
    bool has_assistant_turn = false;
    bool bos_sent = false;  // LFM3: <|startoftext|> emitted exactly once per session (reset by /reset)
    bool has_pending_think_strip = false;
    uint32_t pending_strip_pos = 0;
    bool snapshot_valid = false;
    uint32_t snapshot_pos = 0;
    std::vector<uint32_t> pending_visible_tokens;
    std::vector<uint32_t> token_history;
};

// Dynamically resolved special tokens (LFM3: from tokenizer; Qwen3: legacy behaviour).
struct SpecialIds {
    uint32_t bos = 0;
    uint32_t im_start = 0;
    uint32_t im_end = 0;
    uint32_t eot = 0;
    uint32_t think_start = 0;
    uint32_t think_end = 0;
    uint32_t tool_call_start = mxw::kInvalidToken;
    uint32_t tool_call_end = mxw::kInvalidToken;
};

mxw::PromptLookupDrafter::StopTokens make_stop_tokens(const SpecialIds& sid,
                                                      const MxwHeader& hdr,
                                                      bool is_lfm3,
                                                      uint32_t valid_vocab) {
    mxw::PromptLookupDrafter::StopTokens st;
    st.im_end = sid.im_end;
    st.eot = sid.eot;
    st.pad = hdr.pad_token_id;
    st.im_start = sid.im_start;
    st.bos = sid.bos;
    st.think_start = sid.think_start;
    st.think_end = sid.think_end;
    st.tool_call_start = sid.tool_call_start;
    st.tool_call_end = sid.tool_call_end;
    st.valid_vocab = (valid_vocab > 0 && valid_vocab <= hdr.vocab_size) ? valid_vocab : hdr.vocab_size;
    if (!is_lfm3) st.eos = hdr.eos_token_id;
    return st;
}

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
                 "  --system-file <path>   Load optional system prompt from UTF-8 file\n"
                 "  --stdio-json           Stateful NDJSON worker mode on stdin/stdout\n"
                 "  --no-think             Empty think block: Qwen3/Qwen3.5 <think>\\n\\n</think>\\n\\n, LFM3 <think></think>\n"
                 "  --think-budget <N>     Max thinking tokens before force-closing </think> (default: 0 = unlimited)\n"
                 "  --no-specdec           Disable speculative decoding (CPU N-gram prompt lookup)\n"
                 "  --max-seq <N>          Max KV cache sequence length (default: 4096; Qwen3.5 e.g. 8192)\n"
                 "  --kv <int8|fp32|hybrid> KV cache precision (default: hybrid for Qwen3.5, int8 otherwise)\n"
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
        } else if (arg == "--system-file") {
            const char* v = need_val("--system-file");
            if (!v) return false;
            opts.system_file = v;
        } else if (arg == "--stdio-json") {
            opts.stdio_json = true;
        } else if (arg == "--no-think") {
            opts.no_think = true;
        } else if (arg == "--think-budget") {
            const char* v = need_val("--think-budget");
            if (!v || !parse_u32(v, opts.think_budget)) {
                std::fprintf(stderr, "Error: invalid --think-budget value\n");
                return false;
            }
        } else if (arg == "--no-specdec") {
            opts.no_specdec = true;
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
                opts.kv_explicit = true;
            } else if (kv == "fp32" || kv == "FP32") {
                opts.kv_dtype = mxw::KvCacheDtype::FP32;
                opts.kv_explicit = true;
            } else if (kv == "hybrid" || kv == "HYBRID") {
                opts.kv_dtype = mxw::KvCacheDtype::HYBRID;
                opts.kv_explicit = true;
            } else {
                std::fprintf(stderr, "Error: --kv must be 'int8', 'fp32', or 'hybrid'\n");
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
    const double decode_tps = (st.valid && st.generated_tokens > 0 && st.decode_ms > 0.0)
                                  ? (static_cast<double>(st.generated_tokens) * 1000.0 / st.decode_ms)
                                  : 0.0;

    std::printf("\n[stats] prefill: %zu tok (%.2f ms, %.2f tok/s) | "
                "decode: %zu tok (%.2f ms / %zu steps, %.2f tok/s) | "
                "ctx: %u/%u | "
                "arena: %.2f MiB (w=%.2f, kv=%.2f, act=%.2f MiB)",
                st.prefill_tokens, st.prefill_ms, prefill_tps,
                st.generated_tokens, st.decode_ms, st.decode_steps, decode_tps,
                current_pos, max_seq,
                bytes_to_mib(mem.total_bytes()),
                bytes_to_mib(mem.weights_bytes),
                bytes_to_mib(mem.kv_cache_bytes),
                bytes_to_mib(mem.activations_bytes));
    if (st.spec_drafted > 0) {
        std::printf(" | drafts: %zu/%zu", st.spec_accepted, st.spec_drafted);
    }
    std::printf("\n");
    std::fflush(stdout);
}

bool run_turn(mxw::InferenceEngine& engine,
              const mxw::Tokenizer& tok,
              const CliOptions& opts,
              const SpecialIds& sid,
              mxw::PromptLookupDrafter& drafter,
              const std::string& user_msg,
              ReplState& state,
              TurnStats& out_stats) {
    const MxwHeader& hdr = engine.model_config();
    const bool is_lfm3 = (hdr.arch_id == MXW_ARCH_LFM3);
    const bool is_qwen35 = (hdr.arch_id == MXW_ARCH_QWEN3_5);
    const uint32_t endoftext_token_id = sid.eot;

    uint32_t prefill_start = state.current_pos;
    std::vector<uint32_t> delta;
    const bool applying_think_strip = state.has_pending_think_strip;
    const uint32_t prev_pos_before_strip = state.current_pos;
    const size_t stripped_visible_count = state.pending_visible_tokens.size();

    if (is_lfm3) {
        std::vector<uint32_t> rewind_prefix;
        if (applying_think_strip) {
            if (!state.snapshot_valid || state.snapshot_pos != state.pending_strip_pos) {
                std::fprintf(stderr, "Error: stale or missing state snapshot for think-strip\n");
                return false;
            }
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
        if (is_qwen35 && (!state.snapshot_valid || state.snapshot_pos != state.pending_strip_pos)) {
            std::fprintf(stderr, "Error: stale or missing state snapshot for think-strip\n");
            return false;
        }
        if (state.snapshot_valid && state.snapshot_pos == state.pending_strip_pos) {
            if (!engine.restore_state_snapshot()) {
                std::fprintf(stderr, "Error: restore_state_snapshot() failed\n");
                return false;
            }
        }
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

    std::vector<uint32_t> think_open_tokens;
    if (!opts.no_think) {
        if (is_lfm3) {
            think_open_tokens.push_back(sid.think_start);
        } else if (is_qwen35) {
            think_open_tokens.push_back(sid.think_start);
            append_encoded(tok, "\n", think_open_tokens);
        }
    }

    if (prefill_start + delta.size() + think_open_tokens.size() >= opts.max_seq) {
        std::printf("[Kontext-Limit erreicht: pos=%u, benötigt=%zu, max_seq=%u. Bitte /reset ausführen.]\n",
                    prefill_start, delta.size() + think_open_tokens.size(), opts.max_seq);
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
    const uint32_t assistant_content_start = prefill_start + static_cast<uint32_t>(delta.size());
    state.snapshot_valid = false;
    state.snapshot_pos = 0;
    if (!opts.no_think) {
        // Snapshot exactly at assistant_content_start (after "<|im_start|>assistant\n", before "<think>").
        if (!engine.save_state_snapshot()) {
            std::fprintf(stderr, "Error: save_state_snapshot() failed\n");
            return false;
        }
        state.snapshot_valid = true;
        state.snapshot_pos = assistant_content_start;
        if (!think_open_tokens.empty()) {
            // LFM3: "<think>"; Qwen3.5: "<think>\n".
            if (!engine.prefill(think_open_tokens.data(), think_open_tokens.size(), assistant_content_start, &err)) {
                std::fprintf(stderr, "Error during <think> prefill: %s\n", err.c_str());
                return false;
            }
            extra_prefill = static_cast<uint32_t>(think_open_tokens.size());
        }
    }
    const auto t_prefill_end = Clock::now();

    if (applying_think_strip) {
        state.has_pending_think_strip = false;
        state.pending_visible_tokens.clear();
        std::fprintf(stderr,
                     "[mxw_chat] stripped <think> from previous turn: rewound pos %u -> %u (+%zu visible tok)\n",
                     prev_pos_before_strip, prefill_start, stripped_visible_count);
    }

    if (state.token_history.size() > prefill_start) {
        state.token_history.resize(prefill_start);
    }
    state.token_history.insert(state.token_history.end(), delta.begin(), delta.end());
    if (!think_open_tokens.empty()) {
        state.token_history.insert(state.token_history.end(), think_open_tokens.begin(), think_open_tokens.end());
    }
    drafter.sync_history(state.token_history);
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

    const bool specdec_active = !opts.no_specdec && engine.supports_verify_batch();
    const mxw::PromptLookupDrafter::StopTokens stop_tokens =
        make_stop_tokens(sid, hdr, is_lfm3, static_cast<uint32_t>(tok.vocab_size()));
    const bool greedy_like = (sampling.temperature <= 0.2f);
    int accept_streak = 0;

    Utf8StreamPrinter printer;
    bool in_think = (!opts.no_think && (is_lfm3 || is_qwen35));
    if (is_qwen35 && !opts.no_think) {
        printer.push("<think>\n");
    }
    const bool use_think_budget = (!opts.no_think && opts.think_budget > 0);
    const std::vector<uint32_t> force_close_nl_tokens = tok.encode(is_qwen35 ? "\n\n" : "\n");
    const uint32_t close_overhead = static_cast<uint32_t>(force_close_nl_tokens.size()) + 4u;
    uint32_t effective_think_limit = opts.think_budget;
    if (use_think_budget) {
        constexpr uint32_t kMinAnswerReserve = 256u;
        const uint32_t remaining_ctx =
            (opts.max_seq > state.current_pos + 1u) ? (opts.max_seq - state.current_pos - 1u) : 0u;
        const uint32_t answer_reserve =
            (opts.max_tokens < kMinAnswerReserve ? opts.max_tokens : kMinAnswerReserve) + close_overhead;
        const uint32_t max_safe_think =
            (remaining_ctx > answer_reserve) ? (remaining_ctx - answer_reserve) : 0u;
        if (effective_think_limit > max_safe_think) {
            effective_think_limit = max_safe_think;
        }
    }
    const size_t total_gen_limit = use_think_budget
        ? (static_cast<size_t>(opts.max_tokens) + static_cast<size_t>(effective_think_limit) +
           force_close_nl_tokens.size() + 4u)
        : static_cast<size_t>(opts.max_tokens);

    bool hit_ctx_limit = false;
    bool hit_eos = false;
    uint32_t pending_tok = 0;
    bool has_pending = false;
    uint32_t think_tokens = 0;
    uint32_t visible_tokens = 0;
    std::vector<uint32_t> generated_ids;
    if (!opts.no_think) {
        generated_ids.reserve(total_gen_limit);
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

    auto is_stop_tok = [&](uint32_t tok_id) -> bool {
        return tok_id == sid.im_end ||
               (!is_lfm3 && tok_id == hdr.eos_token_id) ||
               tok_id == endoftext_token_id;
    };

    auto emit_turn_token = [&](uint32_t tok_id) {
        if (!opts.no_think) {
            generated_ids.push_back(tok_id);
        }
        if (!opts.no_think && tok_id == sid.think_start) {
            in_think = true;
        } else if (!opts.no_think && tok_id == sid.think_end) {
            in_think = false;
        } else if (in_think) {
            ++think_tokens;
        } else {
            ++visible_tokens;
        }
        printer.push(tok.decode_token(tok_id));
        ++st.generated_tokens;
        pending_tok = tok_id;
        has_pending = true;
    };

    while (true) {
        if (use_think_budget) {
            if (!in_think && visible_tokens >= opts.max_tokens) break;
            if (st.generated_tokens >= total_gen_limit) break;
        } else {
            if (st.generated_tokens >= opts.max_tokens) break;
        }

        const bool force_think_end = (use_think_budget && in_think && think_tokens >= effective_think_limit);

        if (force_think_end) {
            if (has_pending) {
                if (state.current_pos >= opts.max_seq - 1) {
                    hit_ctx_limit = true;
                    break;
                }
                const auto t0 = Clock::now();
                if (!engine.forward_token(pending_tok, state.current_pos, false, &err)) {
                    printer.flush_all();
                    std::fprintf(stderr, "\nError during decode at pos %u: %s\n", state.current_pos, err.c_str());
                    return false;
                }
                state.token_history.push_back(pending_tok);
                drafter.push(pending_tok);
                ++state.current_pos;
                has_pending = false;
                const auto t1 = Clock::now();
                st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++st.decode_steps;
            }
            if (state.current_pos >= opts.max_seq - 1) {
                hit_ctx_limit = true;
                break;
            }
            in_think = false;
            std::vector<uint32_t> close_seq;
            if (sid.think_end != mxw::kInvalidToken) {
                close_seq.push_back(sid.think_end);
            } else {
                close_seq = tok.encode("</think>");
            }
            close_seq.insert(close_seq.end(), force_close_nl_tokens.begin(), force_close_nl_tokens.end());

            const auto t0 = Clock::now();
            for (size_t i = 0; i < close_seq.size(); ++i) {
                if (state.current_pos >= opts.max_seq - 1) {
                    hit_ctx_limit = true;
                    break;
                }
                const bool compute_logits = (i + 1 == close_seq.size());
                if (!engine.forward_token(close_seq[i], state.current_pos, compute_logits, &err)) {
                    printer.flush_all();
                    std::fprintf(stderr, "\nError during force </think> at pos %u: %s\n",
                                 state.current_pos, err.c_str());
                    return false;
                }
                generated_ids.push_back(close_seq[i]);
                printer.push(tok.decode_token(close_seq[i]));
                state.token_history.push_back(close_seq[i]);
                drafter.push(close_seq[i]);
                ++state.current_pos;
                ++st.decode_steps;
                ++st.generated_tokens;
            }
            const auto t1 = Clock::now();
            st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (hit_ctx_limit) break;

            has_pending = false;
            accept_streak = 0;
            const uint32_t next_tok = engine.sample_next_token(sampling);
            if (!validate_sampled(next_tok)) return false;
            if (is_stop_tok(next_tok)) {
                hit_eos = true;
                break;
            }
            emit_turn_token(next_tok);
            if (state.current_pos >= opts.max_seq - 1) {
                hit_ctx_limit = true;
                break;
            }
            continue;
        }

        if (!has_pending) {
            // First token is sampled directly from the prefill logits.
            const uint32_t next_tok = engine.sample_next_token(sampling);
            if (!validate_sampled(next_tok)) return false;
            if (is_stop_tok(next_tok)) {
                hit_eos = true;
                break;
            }
            emit_turn_token(next_tok);
            if (state.current_pos >= opts.max_seq - 1) {
                hit_ctx_limit = true;
                break;
            }
            continue;
        }

        if (state.current_pos >= opts.max_seq - 1) {
            hit_ctx_limit = true;
            break;
        }

        const size_t total_rem = (total_gen_limit > st.generated_tokens)
                                     ? (total_gen_limit - st.generated_tokens)
                                     : 0u;
        size_t remaining = total_rem;
        if (use_think_budget) {
            const size_t mode_rem = in_think
                                        ? ((effective_think_limit > think_tokens)
                                               ? static_cast<size_t>(effective_think_limit - think_tokens)
                                               : 0u)
                                        : ((opts.max_tokens > visible_tokens)
                                               ? static_cast<size_t>(opts.max_tokens - visible_tokens)
                                               : 0u);
            if (mode_rem < remaining) remaining = mode_rem;
        }

        uint32_t drafts[mxw::PromptLookupDrafter::kMaxDrafts];
        int n_draft = 0;
        if (specdec_active && state.current_pos + 4u < opts.max_seq && remaining >= 2u) {
            const int max_d = static_cast<int>((remaining - 1u < 3u) ? (remaining - 1u) : 3u);
            if (is_qwen35 && engine.backend_kind() == mxw::BackendKind::CUDA) {
                n_draft = engine.draft_tokens(pending_tok, max_d, accept_streak, drafts);
            } else {
                n_draft = drafter.draft_next(pending_tok, stop_tokens, max_d, accept_streak, greedy_like, drafts,
                                             /*high_verify_cost=*/is_qwen35);
            }
        }

        if (n_draft >= 1) {
            const int B = n_draft + 1;
            uint32_t batch_tokens[4] = {pending_tok, 0, 0, 0};
            for (int i = 0; i < n_draft; ++i) batch_tokens[i + 1] = drafts[i];
            uint32_t sampled[4] = {0, 0, 0, 0};

            const auto t0 = Clock::now();
            if (!engine.forward_verify_sample(batch_tokens, B, static_cast<int>(state.current_pos),
                                              sampling, nullptr, 0, sampled, &err)) {
                printer.flush_all();
                std::fprintf(stderr, "\nError during verify decode at pos %u: %s\n", state.current_pos, err.c_str());
                return false;
            }

            int accepted = 0;
            bool stop_after_batch = false;
            for (int k = 0; k <= n_draft; ++k) {
                const uint32_t s_tok = sampled[k];
                if (!validate_sampled(s_tok)) return false;
                if (is_stop_tok(s_tok)) {
                    hit_eos = true;
                    stop_after_batch = true;
                    break;
                }
                emit_turn_token(s_tok);
                if (state.current_pos + static_cast<uint32_t>(k) + 1u >= opts.max_seq - 1u) {
                    hit_ctx_limit = true;
                    stop_after_batch = true;
                    break;
                }
                if (use_think_budget) {
                    if ((!in_think && visible_tokens >= opts.max_tokens) ||
                        st.generated_tokens >= total_gen_limit ||
                        (in_think && think_tokens >= effective_think_limit)) {
                        stop_after_batch = true;
                        break;
                    }
                } else if (st.generated_tokens >= opts.max_tokens) {
                    stop_after_batch = true;
                    break;
                }
                if (k == n_draft || s_tok != batch_tokens[k + 1]) {
                    break;
                }
                ++accepted;
            }

            const int n_commit = accepted + 1;
            if (!engine.commit_verify(n_commit, &err)) {
                printer.flush_all();
                std::fprintf(stderr, "\nError during commit_verify(%d) at pos %u: %s\n",
                             n_commit, state.current_pos, err.c_str());
                return false;
            }
            const auto t1 = Clock::now();

            for (int i = 0; i < n_commit; ++i) {
                state.token_history.push_back(batch_tokens[i]);
                drafter.push(batch_tokens[i]);
            }
            if (accepted == n_draft) {
                ++accept_streak;
            } else {
                accept_streak = 0;
            }
            state.current_pos += static_cast<uint32_t>(n_commit);
            st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++st.decode_steps;
            ++st.spec_rounds;
            st.spec_drafted += static_cast<size_t>(n_draft);
            st.spec_accepted += static_cast<size_t>(accepted);

            if (stop_after_batch) {
                if (hit_eos || hit_ctx_limit) break;
                continue;
            }
            continue;
        }

        // B = 1 fallback (miss, disabled, or near sequence/token limit).
        const auto t0 = Clock::now();
        if (!engine.forward_token(pending_tok, state.current_pos, true, &err)) {
            printer.flush_all();
            std::fprintf(stderr, "\nError during decode at pos %u: %s\n", state.current_pos, err.c_str());
            return false;
        }
        state.token_history.push_back(pending_tok);
        drafter.push(pending_tok);
        accept_streak = 0;
        ++state.current_pos;
        const uint32_t next_tok = engine.sample_next_token(sampling);
        const auto t1 = Clock::now();
        st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++st.decode_steps;
        if (!validate_sampled(next_tok)) return false;

        if (is_stop_tok(next_tok)) {
            hit_eos = true;
            break;
        }

        emit_turn_token(next_tok);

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
        state.token_history.push_back(pending_tok);
        drafter.push(pending_tok);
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
        bool saw_think_start = (is_lfm3 || is_qwen35);
        for (size_t i = 0; i < generated_ids.size(); ++i) {
            if (generated_ids[i] == sid.think_start) saw_think_start = true;
            if (generated_ids[i] == sid.think_end) think_end_idx = i;
        }
        const bool saw_think_end = (think_end_idx < generated_ids.size());

        const bool can_strip = (!(is_lfm3 || is_qwen35) ||
                                (state.snapshot_valid && state.snapshot_pos == assistant_content_start));
        if (saw_think_end && can_strip) {
            state.has_pending_think_strip = true;
            state.pending_strip_pos = assistant_content_start;
            state.pending_visible_tokens = extract_visible_after_think(generated_ids, think_end_idx, tok);
            if (is_lfm3 || is_qwen35) trim_trailing_whitespace(state.pending_visible_tokens, tok);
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

// ---------------------------------------------------------------------------
// Stateful NDJSON worker mode (--stdio-json): 0 external dependencies
// ---------------------------------------------------------------------------

volatile std::sig_atomic_t g_stdio_abort = 0;

void stdio_sigusr1_handler(int) {
    g_stdio_abort = 1;
}

void install_stdio_abort_handler() {
#ifndef _WIN32
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = stdio_sigusr1_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, nullptr);
#endif
}

struct HistoryMessage {
    std::string role;
    std::string content;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void emit_json_line(const std::string& line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

void emit_json_error(const std::string& msg) {
    emit_json_line(std::string("{\"type\":\"error\",\"message\":\"") + json_escape(msg) + "\"}");
}

class Utf8JsonEmitter {
public:
    void set_channel(const char* ch) {
        if (channel_ != ch) {
            flush_all();
            channel_ = ch;
        }
    }

    void push(const std::string& bytes) {
        buf_.append(bytes);
        flush_complete();
    }

    void flush_all() {
        if (!buf_.empty()) {
            std::string out;
            out.reserve(buf_.size());
            size_t i = 0;
            const size_t n = buf_.size();
            while (i < n) {
                const unsigned char c = static_cast<unsigned char>(buf_[i]);
                const size_t expected = utf8_expected_len(c);
                if (expected == 1) {
                    out.push_back(static_cast<char>(c));
                    ++i;
                    continue;
                }
                if (expected == 0 || i + expected > n) {
                    out.append("\xEF\xBF\xBD", 3);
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
                if (valid) {
                    out.append(buf_, i, expected);
                    i += expected;
                } else {
                    out.append("\xEF\xBF\xBD", 3);
                    ++i;
                }
            }
            emit_chunk(out);
            buf_.clear();
        }
    }

private:
    static size_t utf8_expected_len(unsigned char lead) {
        if ((lead & 0x80u) == 0x00u) return 1;
        if ((lead & 0xE0u) == 0xC0u) return 2;
        if ((lead & 0xF0u) == 0xE0u) return 3;
        if ((lead & 0xF8u) == 0xF0u) return 4;
        return 0;
    }

    static bool is_continuation(unsigned char b) {
        return (b & 0xC0u) == 0x80u;
    }

    void emit_chunk(const std::string& chunk) {
        if (chunk.empty()) return;
        std::string line;
        line.reserve(chunk.size() + 48);
        line += "{\"type\":\"token\",\"channel\":\"";
        line += channel_;
        line += "\",\"text\":\"";
        line += json_escape(chunk);
        line += "\"}";
        emit_json_line(line);
    }

    void flush_complete() {
        std::string out;
        out.reserve(buf_.size());
        size_t i = 0;
        const size_t n = buf_.size();
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(buf_[i]);
            const size_t expected = utf8_expected_len(c);
            if (expected == 1) {
                out.push_back(static_cast<char>(c));
                ++i;
                continue;
            }
            if (expected == 0) {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            if (i + expected > n) {
                bool valid_prefix = true;
                for (size_t j = i + 1; j < n; ++j) {
                    if (!is_continuation(static_cast<unsigned char>(buf_[j]))) {
                        valid_prefix = false;
                        break;
                    }
                }
                if (valid_prefix) {
                    break;
                }
                out.append("\xEF\xBF\xBD", 3);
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
            if (valid) {
                out.append(buf_, i, expected);
                i += expected;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            }
        }
        if (!out.empty()) {
            emit_chunk(out);
        }
        if (i > 0) {
            buf_.erase(0, i);
        }
    }

    const char* channel_ = "content";
    std::string buf_;
};

struct JsonVal {
    enum class Kind { Null, Bool, Number, String, HistoryArray, Other };
    Kind kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<HistoryMessage> history;
};

void json_append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool json_parse_hex4(const std::string& s, size_t pos, uint32_t& val) {
    if (pos + 4 > s.size()) return false;
    val = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char c = s[pos + i];
        val <<= 4;
        if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    return true;
}

void json_skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

bool json_parse_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            const char esc = s[pos++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!json_parse_hex4(s, pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return false; // Unpaired low surrogate
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos + 6 > s.size() || s[pos] != '\\' || s[pos + 1] != 'u') {
                            return false; // Unpaired high surrogate
                        }
                        uint32_t low = 0;
                        if (!json_parse_hex4(s, pos + 2, low) || low < 0xDC00u || low > 0xDFFFu) {
                            return false; // Invalid low surrogate
                        }
                        pos += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    }
                    json_append_utf8(cp, out);
                    break;
                }
                default: return false;
            }
        } else {
            if (static_cast<unsigned char>(c) < 0x20u) return false; // Raw unescaped control char
            out.push_back(c);
        }
    }
    return false;
}

bool json_skip_value(const std::string& s, size_t& pos);
bool parse_json_object(const std::string& line, std::unordered_map<std::string, JsonVal>& out, std::string& err);

bool json_parse_history_array(const std::string& s, size_t& pos, std::vector<HistoryMessage>& out, std::string& err) {
    out.clear();
    json_skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        err = "Expected '[' for history array";
        return false;
    }
    ++pos;
    json_skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return true;
    }
    while (pos < s.size()) {
        json_skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '{') {
            err = "Expected object in history array";
            return false;
        }
        const size_t obj_start = pos;
        if (!json_skip_value(s, pos)) {
            err = "Unterminated object in history array";
            return false;
        }
        std::unordered_map<std::string, JsonVal> item_obj;
        if (!parse_json_object(s.substr(obj_start, pos - obj_start), item_obj, err)) {
            return false;
        }
        auto role_it = item_obj.find("role");
        auto content_it = item_obj.find("content");
        if (role_it == item_obj.end() || role_it->second.kind != JsonVal::Kind::String ||
            content_it == item_obj.end() || content_it->second.kind != JsonVal::Kind::String) {
            err = "Each history item must have string 'role' and 'content'";
            return false;
        }
        out.push_back(HistoryMessage{role_it->second.str, content_it->second.str});
        json_skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        err = "Expected ',' or ']' in history array";
        return false;
    }
    err = "Unterminated history array";
    return false;
}

bool json_parse_value(const std::string& s, size_t& pos, JsonVal& out) {
    json_skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '"') {
        out.kind = JsonVal::Kind::String;
        return json_parse_string(s, pos, out.str);
    }
    if (c == 't' && s.compare(pos, 4, "true") == 0) {
        out.kind = JsonVal::Kind::Bool;
        out.b = true;
        pos += 4;
        return true;
    }
    if (c == 'f' && s.compare(pos, 5, "false") == 0) {
        out.kind = JsonVal::Kind::Bool;
        out.b = false;
        pos += 5;
        return true;
    }
    if (c == 'n' && s.compare(pos, 4, "null") == 0) {
        out.kind = JsonVal::Kind::Null;
        pos += 4;
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const char* first = s.data() + pos;
        const char* last  = s.data() + s.size();
        double val = 0.0;
        const auto res = std::from_chars(first, last, val);
        if (res.ec != std::errc{} || res.ptr == first || !std::isfinite(val)) return false;
        out.kind = JsonVal::Kind::Number;
        out.num = val;
        pos = static_cast<size_t>(res.ptr - s.data());
        return true;
    }
    if (c == '{' || c == '[') {
        out.kind = JsonVal::Kind::Other;
        return json_skip_value(s, pos);
    }
    return false;
}

bool json_skip_value(const std::string& s, size_t& pos) {
    json_skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const char open = s[pos];
    if (open != '{' && open != '[') {
        JsonVal dummy;
        return json_parse_value(s, pos, dummy);
    }
    const char close = (open == '{') ? '}' : ']';
    ++pos;
    int depth = 1;
    while (pos < s.size() && depth > 0) {
        const char c = s[pos];
        if (c == '"') {
            std::string tmp;
            if (!json_parse_string(s, pos, tmp)) return false;
            continue;
        }
        if (c == open) ++depth;
        else if (c == close) --depth;
        ++pos;
    }
    return depth == 0;
}

bool parse_json_object(const std::string& line, std::unordered_map<std::string, JsonVal>& out, std::string& err) {
    out.clear();
    size_t pos = 0;
    json_skip_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') {
        err = "Expected JSON object";
        return false;
    }
    ++pos;
    json_skip_ws(line, pos);
    if (pos < line.size() && line[pos] == '}') {
        ++pos;
        json_skip_ws(line, pos);
        if (pos != line.size()) {
            err = "Trailing characters after JSON object";
            return false;
        }
        return true;
    }
    while (pos < line.size()) {
        json_skip_ws(line, pos);
        std::string key;
        if (!json_parse_string(line, pos, key)) {
            err = "Expected string key in JSON object";
            return false;
        }
        json_skip_ws(line, pos);
        if (pos >= line.size() || line[pos] != ':') {
            err = "Expected ':' after key '" + key + "'";
            return false;
        }
        ++pos;
        JsonVal val;
        if (key == "history") {
            json_skip_ws(line, pos);
            if (pos < line.size() && line[pos] == '[') {
                val.kind = JsonVal::Kind::HistoryArray;
                if (!json_parse_history_array(line, pos, val.history, err)) {
                    return false;
                }
            } else if (!json_parse_value(line, pos, val)) {
                err = "Invalid value for key 'history'";
                return false;
            }
        } else if (!json_parse_value(line, pos, val)) {
            err = "Invalid value for key '" + key + "'";
            return false;
        }
        out[key] = std::move(val);
        json_skip_ws(line, pos);
        if (pos < line.size() && line[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < line.size() && line[pos] == '}') {
            ++pos;
            json_skip_ws(line, pos);
            if (pos != line.size()) {
                err = "Trailing characters after JSON object";
                return false;
            }
            return true;
        }
        err = "Expected ',' or '}' in JSON object";
        return false;
    }
    err = "Unterminated JSON object";
    return false;
}

std::string trim_whitespace_str(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

bool build_history_replay_tokens(const SpecialIds& ids,
                                 const mxw::Tokenizer& tok,
                                 const std::string& system_prompt,
                                 const std::vector<HistoryMessage>& history,
                                 bool is_lfm3,
                                 bool is_qwen35,
                                 std::vector<uint32_t>& out,
                                 std::string& err) {
    out.clear();
    if (is_lfm3) {
        out.push_back(ids.bos);
    }
    if (!system_prompt.empty()) {
        out.push_back(ids.im_start);
        append_encoded(tok, "system\n" + system_prompt, out);
        out.push_back(ids.im_end);
        append_encoded(tok, "\n", out);
    }
    for (size_t i = 0; i < history.size(); ++i) {
        const auto& msg = history[i];
        if (msg.role == "user") {
            out.push_back(ids.im_start);
            append_encoded(tok, "user\n" + msg.content, out);
            out.push_back(ids.im_end);
            append_encoded(tok, "\n", out);
        } else if (msg.role == "assistant") {
            out.push_back(ids.im_start);
            append_encoded(tok, "assistant\n", out);
            std::string visible = msg.content;
            size_t start_ws = 0;
            while (start_ws < visible.size() &&
                   (visible[start_ws] == ' ' || visible[start_ws] == '\t' ||
                    visible[start_ws] == '\r' || visible[start_ws] == '\n')) {
                ++start_ws;
            }
            if (visible.compare(start_ws, 7, "<think>") == 0) {
                const size_t think_end = visible.find("</think>", start_ws + 7);
                if (think_end != std::string::npos) {
                    visible = visible.substr(think_end + 8);
                }
            }
            if (is_lfm3) {
                out.push_back(ids.think_start);
                out.push_back(ids.think_end);
                append_encoded(tok, trim_whitespace_str(visible), out);
            } else {
                append_encoded(tok, trim_whitespace_str(visible), out);
            }
            out.push_back(ids.im_end);
            append_encoded(tok, "\n", out);
        } else if (msg.role == "tool") {
            if (is_qwen35) {
                // Qwen3.5 chat_template.jinja: consecutive tool messages are wrapped inside a single
                // <|im_start|>user\n<tool_response>\n...\n</tool_response><|im_end|>\n block.
                const bool prev_is_tool = (i > 0 && history[i - 1].role == "tool");
                const bool next_is_tool = (i + 1 < history.size() && history[i + 1].role == "tool");
                if (!prev_is_tool) {
                    out.push_back(ids.im_start);
                    append_encoded(tok, "user", out);
                }
                if (msg.content.find("<tool_response>") != std::string::npos) {
                    append_encoded(tok, "\n" + trim_whitespace_str(msg.content), out);
                } else {
                    append_encoded(tok, "\n<tool_response>\n" + trim_whitespace_str(msg.content) + "\n</tool_response>", out);
                }
                if (!next_is_tool) {
                    out.push_back(ids.im_end);
                    append_encoded(tok, "\n", out);
                }
            } else {
                out.push_back(ids.im_start);
                append_encoded(tok, "tool\n", out);
                if (msg.content.find("<tool_response>") != std::string::npos) {
                    append_encoded(tok, msg.content, out);
                } else {
                    append_encoded(tok, "<tool_response>\n" + msg.content + "\n</tool_response>", out);
                }
                out.push_back(ids.im_end);
                append_encoded(tok, "\n", out);
            }
        } else {
            err = "Unsupported role in history: '" + msg.role + "' (expected 'user', 'assistant', or 'tool')";
            return false;
        }
    }
    return true;
}

std::vector<uint32_t> build_tool_response_delta(const SpecialIds& ids,
                                                const mxw::Tokenizer& tok,
                                                const std::string& system_prompt,
                                                const std::string& tool_content,
                                                const ReplState& state,
                                                bool is_lfm3,
                                                bool is_qwen35,
                                                bool think_enabled) {
    std::vector<uint32_t> tokens;
    if (state.has_assistant_turn) {
        tokens.push_back(ids.im_end);
        append_encoded(tok, "\n", tokens);
    }
    if (is_lfm3 && !state.bos_sent) {
        tokens.push_back(ids.bos);
        if (!system_prompt.empty()) {
            tokens.push_back(ids.im_start);
            append_encoded(tok, "system\n" + system_prompt, tokens);
            tokens.push_back(ids.im_end);
            append_encoded(tok, "\n", tokens);
        }
    } else if (!is_lfm3 && state.current_pos == 0 && !system_prompt.empty()) {
        tokens.push_back(ids.im_start);
        append_encoded(tok, "system\n" + system_prompt, tokens);
        tokens.push_back(ids.im_end);
        append_encoded(tok, "\n", tokens);
    }

    // Qwen3.5 chat_template.jinja uses <|im_start|>user\n<tool_response>\n...\n</tool_response><|im_end|>\n;
    // LFM3 / Qwen3 use <|im_start|>tool\n<tool_response>\n...\n</tool_response><|im_end|>\n.
    tokens.push_back(ids.im_start);
    append_encoded(tok, is_qwen35 ? "user\n" : "tool\n", tokens);
    if (tool_content.find("<tool_response>") != std::string::npos) {
        append_encoded(tok, is_qwen35 ? trim_whitespace_str(tool_content) : tool_content, tokens);
    } else {
        append_encoded(tok, "<tool_response>\n" + (is_qwen35 ? trim_whitespace_str(tool_content) : tool_content) + "\n</tool_response>", tokens);
    }
    tokens.push_back(ids.im_end);
    append_encoded(tok, "\n", tokens);
    tokens.push_back(ids.im_start);
    append_encoded(tok, "assistant\n", tokens);

    if (!think_enabled) {
        if (is_lfm3) {
            tokens.push_back(ids.think_start);
            tokens.push_back(ids.think_end);
        } else {
            tokens.push_back(ids.think_start);
            append_encoded(tok, "\n\n", tokens);
            tokens.push_back(ids.think_end);
            append_encoded(tok, "\n\n", tokens);
        }
    }
    return tokens;
}

void run_stdio_json_turn(mxw::InferenceEngine& engine,
                         const mxw::Tokenizer& tok,
                         const CliOptions& base_opts,
                         const SpecialIds& sid,
                         mxw::PromptLookupDrafter& drafter,
                         const std::string& active_system_prompt,
                         bool is_tool_response,
                         const std::string& content,
                         bool think_enabled,
                         uint32_t max_tokens,
                         uint32_t think_budget,
                         const mxw::SamplingParams& sampling,
                         ReplState& state) {
    const MxwHeader& hdr = engine.model_config();
    const bool is_lfm3 = (hdr.arch_id == MXW_ARCH_LFM3);
    const bool is_qwen35 = (hdr.arch_id == MXW_ARCH_QWEN3_5);
    const uint32_t endoftext_token_id = sid.eot;
    g_stdio_abort = 0;

    CliOptions turn_opts = base_opts;
    turn_opts.system_prompt = active_system_prompt;
    turn_opts.no_think = !think_enabled;
    turn_opts.max_tokens = max_tokens;

    uint32_t prefill_start = state.current_pos;
    std::vector<uint32_t> delta;
    // Never rewind/strip <think> during a tool_response; keep multi-step thinking intact in KV/Conv/SWA.
    const bool applying_think_strip = (!is_tool_response && state.has_pending_think_strip);
    const uint32_t prev_pos_before_strip = state.current_pos;
    const size_t stripped_visible_count = state.pending_visible_tokens.size();

    if (is_tool_response) {
        state.has_pending_think_strip = false;
        state.pending_visible_tokens.clear();
        delta = build_tool_response_delta(sid, tok, active_system_prompt, content, state, is_lfm3, is_qwen35, think_enabled);
    } else if (is_lfm3) {
        std::vector<uint32_t> rewind_prefix;
        if (applying_think_strip) {
            if (!state.snapshot_valid || state.snapshot_pos != state.pending_strip_pos) {
                emit_json_error("stale or missing state snapshot for think-strip");
                return;
            }
            if (!engine.restore_state_snapshot()) {
                emit_json_error("restore_state_snapshot() failed");
                return;
            }
            prefill_start = state.pending_strip_pos;
            rewind_prefix.push_back(sid.think_start);
            rewind_prefix.push_back(sid.think_end);
            rewind_prefix.insert(rewind_prefix.end(), state.pending_visible_tokens.begin(),
                                 state.pending_visible_tokens.end());
        }
        delta = build_lfm3_turn_delta(sid, tok, turn_opts, content, state,
                                      applying_think_strip || state.has_assistant_turn, rewind_prefix);
    } else if (applying_think_strip) {
        if (is_qwen35 && (!state.snapshot_valid || state.snapshot_pos != state.pending_strip_pos)) {
            emit_json_error("stale or missing state snapshot for think-strip");
            return;
        }
        if (state.snapshot_valid && state.snapshot_pos == state.pending_strip_pos) {
            if (!engine.restore_state_snapshot()) {
                emit_json_error("restore_state_snapshot() failed");
                return;
            }
        }
        prefill_start = state.pending_strip_pos;
        delta = state.pending_visible_tokens;
        const std::vector<uint32_t> turn_delta =
            build_turn_delta_tokens(hdr, tok, turn_opts, content, prefill_start, /*close_prev_assistant_turn=*/true);
        delta.insert(delta.end(), turn_delta.begin(), turn_delta.end());
    } else {
        delta = build_turn_delta_tokens(hdr, tok, turn_opts, content, prefill_start, state.has_assistant_turn);
    }

    if (delta.empty()) {
        emit_json_error("empty prompt token sequence");
        return;
    }

    std::vector<uint32_t> think_open_tokens;
    if (think_enabled) {
        if (is_lfm3) {
            think_open_tokens.push_back(sid.think_start);
        } else if (is_qwen35) {
            think_open_tokens.push_back(sid.think_start);
            append_encoded(tok, "\n", think_open_tokens);
        }
    }

    const uint32_t extra_think_tok = static_cast<uint32_t>(think_open_tokens.size());
    if (prefill_start + delta.size() + extra_think_tok >= base_opts.max_seq) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "context limit reached: pos=%u, need=%zu, max_seq=%u",
                      prefill_start, delta.size() + extra_think_tok, base_opts.max_seq);
        emit_json_error(buf);
        return;
    }

    std::string err;
    const auto t_prefill_start = Clock::now();
    constexpr size_t kAbortPrefillChunk = 128;
    bool prefill_aborted = false;
    for (size_t off = 0; off < delta.size(); off += kAbortPrefillChunk) {
        if (g_stdio_abort != 0) {
            prefill_aborted = true;
            break;
        }
        const size_t n_chunk = std::min(kAbortPrefillChunk, delta.size() - off);
        if (!engine.prefill(delta.data() + off, n_chunk,
                            prefill_start + static_cast<uint32_t>(off), &err)) {
            emit_json_error("prefill failed: " + err);
            return;
        }
    }
    if (!prefill_aborted && g_stdio_abort != 0) {
        prefill_aborted = true;
    }
    if (prefill_aborted) {
        engine.reset_kv_cache();
        state = ReplState{};
        drafter.reset();
        g_stdio_abort = 0;
        char done_buf[320];
        std::snprintf(done_buf, sizeof(done_buf),
                      "{\"type\":\"done\",\"finish_reason\":\"aborted\",\"tool_call_raw\":\"\","
                      "\"ctx\":0,\"max_seq\":%u,\"prefill_tok\":0,\"prefill_tps\":0.00,"
                      "\"decode_tok\":0,\"decode_tps\":0.00,\"think_tok\":0,\"think_forced\":false,"
                      "\"spec_rounds\":0,\"spec_drafted\":0,\"spec_accepted\":0}",
                      base_opts.max_seq);
        emit_json_line(done_buf);
        return;
    }

    uint32_t extra_prefill = 0;
    const uint32_t assistant_content_start = prefill_start + static_cast<uint32_t>(delta.size());
    state.snapshot_valid = false;
    state.snapshot_pos = 0;
    if (think_enabled) {
        if (!engine.save_state_snapshot()) {
            emit_json_error("save_state_snapshot() failed");
            return;
        }
        state.snapshot_valid = true;
        state.snapshot_pos = assistant_content_start;
        if (!think_open_tokens.empty()) {
            if (!engine.prefill(think_open_tokens.data(), think_open_tokens.size(), assistant_content_start, &err)) {
                emit_json_error("<think> prefill failed: " + err);
                return;
            }
            extra_prefill = static_cast<uint32_t>(think_open_tokens.size());
        }
    }
    const auto t_prefill_end = Clock::now();

    if (applying_think_strip) {
        state.has_pending_think_strip = false;
        state.pending_visible_tokens.clear();
        std::fprintf(stderr,
                     "[mxw_chat] stripped <think> from previous turn: rewound pos %u -> %u (+%zu visible tok)\n",
                     prev_pos_before_strip, prefill_start, stripped_visible_count);
    }

    if (state.token_history.size() > prefill_start) {
        state.token_history.resize(prefill_start);
    }
    state.token_history.insert(state.token_history.end(), delta.begin(), delta.end());
    if (!think_open_tokens.empty()) {
        state.token_history.insert(state.token_history.end(), think_open_tokens.begin(), think_open_tokens.end());
    }
    drafter.sync_history(state.token_history);
    state.current_pos = assistant_content_start + extra_prefill;
    state.has_assistant_turn = true;
    if (is_lfm3) state.bos_sent = true;

    TurnStats st;
    st.valid = true;
    st.prefill_tokens = delta.size() + extra_prefill;
    st.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    const bool specdec_active = !base_opts.no_specdec && engine.supports_verify_batch();
    const mxw::PromptLookupDrafter::StopTokens stop_tokens =
        make_stop_tokens(sid, hdr, is_lfm3, static_cast<uint32_t>(tok.vocab_size()));
    const bool greedy_like = (sampling.temperature <= 0.2f);
    int accept_streak = 0;

    Utf8JsonEmitter emitter;
    bool in_think = ((is_lfm3 || is_qwen35) && think_enabled);
    bool think_guard_done = false;
    bool in_tool_call = false;
    bool completed_tool_call = false;
    std::string tool_call_raw;
    emitter.set_channel(in_think ? "think" : "content");

    bool hit_ctx_limit = false;
    bool hit_eos = false;
    bool aborted = false;
    uint32_t pending_tok = 0;
    bool has_pending = false;
    uint32_t think_tokens = 0;
    uint32_t visible_tokens = 0;
    bool think_forced = false;
    constexpr uint32_t kDefaultThinkSafetyLimit = 1024u;
    constexpr uint32_t kNoThinkSafetyLimit = 128u;
    constexpr uint32_t kMinAnswerReserve = 256u;
    const std::vector<uint32_t> force_close_nl_tokens = tok.encode(is_qwen35 ? "\n\n" : "\n");
    const uint32_t close_overhead = static_cast<uint32_t>(force_close_nl_tokens.size()) + 4u;
    const uint32_t requested_think_limit =
        !think_enabled ? kNoThinkSafetyLimit
                       : ((think_budget > 0) ? think_budget : kDefaultThinkSafetyLimit);
    uint32_t effective_think_limit = requested_think_limit;
    if (think_enabled) {
        const uint32_t remaining_ctx =
            (base_opts.max_seq > state.current_pos + 1u)
                ? (base_opts.max_seq - state.current_pos - 1u)
                : 0u;
        const uint32_t answer_reserve =
            (max_tokens < kMinAnswerReserve ? max_tokens : kMinAnswerReserve) + close_overhead;
        const uint32_t max_safe_think =
            (remaining_ctx > answer_reserve) ? (remaining_ctx - answer_reserve) : 0u;
        if (effective_think_limit > max_safe_think) {
            effective_think_limit = max_safe_think;
        }
    }
    const size_t total_gen_limit =
        static_cast<size_t>(max_tokens) + static_cast<size_t>(effective_think_limit) +
        force_close_nl_tokens.size() + 4u;
    std::string tag_buf;
    std::vector<uint32_t> generated_ids;
    if (think_enabled) {
        const size_t reserve_n = static_cast<size_t>(max_tokens) +
                                 static_cast<size_t>(effective_think_limit) + 2u;
        generated_ids.reserve(reserve_n);
    }

    auto is_stop_tok = [&](uint32_t tok_id) -> bool {
        return tok_id == sid.im_end ||
               (!is_lfm3 && tok_id == hdr.eos_token_id) ||
               tok_id == endoftext_token_id;
    };

    auto count_emitted_unit = [&](size_t len) {
        if (len == 0) return;
        if (in_think) {
            ++think_tokens;
        } else {
            ++visible_tokens;
        }
    };

    auto flush_tag_buf_raw = [&](bool count_tok) {
        if (!tag_buf.empty()) {
            emitter.set_channel(in_think ? "think" : "content");
            emitter.push(tag_buf);
            if (count_tok) count_emitted_unit(tag_buf.size());
            tag_buf.clear();
        }
    };

    auto emit_text_with_think_guard = [&](const std::string& piece) {
        static constexpr const char* kThinkStart = "<think>";
        static constexpr const char* kThinkEnd = "</think>";
        static constexpr size_t kThinkStartLen = 7;
        static constexpr size_t kThinkEndLen = 8;

        auto has_non_ws = [](const std::string& s, size_t len) -> bool {
            for (size_t i = 0; i < len; ++i) {
                const char c = s[i];
                if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return true;
            }
            return false;
        };

        // Once a <think>...</think> block has closed OR the first non-whitespace
        // content character outside a <think> prefix has been emitted, pass content
        // straight through so literal "<think>" in explanations/code is preserved.
        if (!in_think && think_guard_done) {
            if (!piece.empty()) {
                emitter.set_channel("content");
                emitter.push(piece);
                count_emitted_unit(piece.size());
            }
            return;
        }

        tag_buf.append(piece);
        bool counted = false;
        while (!tag_buf.empty()) {
            const size_t start_pos = (!think_guard_done || in_think) ? tag_buf.find(kThinkStart) : std::string::npos;
            const size_t end_pos = in_think ? tag_buf.find(kThinkEnd) : std::string::npos;

            size_t hit_pos = std::string::npos;
            size_t hit_len = 0;
            bool is_start = false;
            if (start_pos != std::string::npos && (end_pos == std::string::npos || start_pos < end_pos)) {
                hit_pos = start_pos;
                hit_len = kThinkStartLen;
                is_start = true;
            } else if (end_pos != std::string::npos) {
                hit_pos = end_pos;
                hit_len = kThinkEndLen;
                is_start = false;
            }

            if (hit_pos != std::string::npos) {
                if (hit_pos > 0) {
                    const std::string prefix = tag_buf.substr(0, hit_pos);
                    emitter.set_channel(in_think ? "think" : "content");
                    emitter.push(prefix);
                    if (!in_think && has_non_ws(prefix, prefix.size())) {
                        think_guard_done = true;
                    }
                    if (!counted) {
                        count_emitted_unit(hit_pos);
                        counted = true;
                    }
                }
                if (is_start) {
                    if (!in_think && !think_guard_done) {
                        tag_buf.erase(0, hit_pos + hit_len);
                        emitter.flush_all();
                        in_think = true;
                        emitter.set_channel("think");
                    } else {
                        // Already inside content after think_guard_done: emit literal tag.
                        emitter.set_channel(in_think ? "think" : "content");
                        emitter.push(tag_buf.substr(hit_pos, hit_len));
                        tag_buf.erase(0, hit_pos + hit_len);
                        if (!counted) {
                            count_emitted_unit(hit_len);
                            counted = true;
                        }
                    }
                } else {
                    tag_buf.erase(0, hit_pos + hit_len);
                    if (in_think) {
                        emitter.flush_all();
                        in_think = false;
                        think_guard_done = true;
                        emitter.set_channel("content");
                    }
                }
                if (!in_think && think_guard_done && !tag_buf.empty()) {
                    emitter.set_channel("content");
                    emitter.push(tag_buf);
                    if (!counted) {
                        count_emitted_unit(tag_buf.size());
                        counted = true;
                    }
                    tag_buf.clear();
                    break;
                }
                continue;
            }

            // Hold back a trailing partial prefix of "<think>" (in content before guard done)
            // or "</think>" (in think) so split tags are caught.
            size_t hold = 0;
            const size_t max_check = std::min(tag_buf.size(), in_think ? (kThinkEndLen - 1) : (kThinkStartLen - 1));
            for (size_t k = max_check; k >= 1; --k) {
                const bool match_start = !in_think && !think_guard_done &&
                                         (k < kThinkStartLen) &&
                                         (tag_buf.compare(tag_buf.size() - k, k, kThinkStart, k) == 0);
                const bool match_end = in_think &&
                                       (tag_buf.compare(tag_buf.size() - k, k, kThinkEnd, k) == 0);
                if (match_start || match_end) {
                    hold = k;
                    break;
                }
            }

            const size_t emit_len = tag_buf.size() - hold;
            if (emit_len > 0) {
                const std::string chunk = tag_buf.substr(0, emit_len);
                emitter.set_channel(in_think ? "think" : "content");
                emitter.push(chunk);
                tag_buf.erase(0, emit_len);
                if (!counted) {
                    count_emitted_unit(emit_len);
                    counted = true;
                }
                if (!in_think && has_non_ws(chunk, chunk.size())) {
                    think_guard_done = true;
                    if (!tag_buf.empty()) {
                        emitter.push(tag_buf);
                        tag_buf.clear();
                    }
                }
            }
            break;
        }
        // If the entire token was a partial prefix held in tag_buf, still account for the step.
        if (!counted && !tag_buf.empty()) {
            count_emitted_unit(1);
        }
    };

    auto process_json_token = [&](uint32_t tok_id) {
        if (think_enabled) {
            generated_ids.push_back(tok_id);
        }

        if (!in_tool_call && tok_id == sid.think_start && (in_think || !think_guard_done)) {
            flush_tag_buf_raw(/*count_tok=*/false);
            if (!in_think) {
                emitter.flush_all();
                in_think = true;
                emitter.set_channel("think");
            }
        } else if (!in_tool_call && tok_id == sid.think_end && (in_think || think_forced)) {
            flush_tag_buf_raw(/*count_tok=*/false);
            emitter.flush_all();
            if (in_think) {
                in_think = false;
                think_guard_done = true;
                emitter.set_channel("content");
            }
            // Swallow at most one stray </think> special token if think_budget force-closed early.
            think_forced = false;
        } else if (!in_think && sid.tool_call_start != mxw::kInvalidToken && tok_id == sid.tool_call_start) {
            flush_tag_buf_raw(/*count_tok=*/false);
            emitter.set_channel("tool");
            in_tool_call = true;
            think_guard_done = true;
            const std::string piece = tok.decode_token(tok_id);
            if (!tool_call_raw.empty()) tool_call_raw += "\n\n";
            tool_call_raw += piece;
            emitter.push(piece);
            ++visible_tokens;
        } else if (in_tool_call) {
            const std::string piece = tok.decode_token(tok_id);
            tool_call_raw += piece;
            emitter.push(piece);
            ++visible_tokens;
            const bool close_by_id = (sid.tool_call_end != mxw::kInvalidToken && tok_id == sid.tool_call_end);
            const bool close_by_str = (sid.tool_call_start == mxw::kInvalidToken &&
                                       tool_call_raw.find("</tool_call>") != std::string::npos);
            if (close_by_id || close_by_str) {
                emitter.flush_all();
                in_tool_call = false;
                completed_tool_call = true;
                emitter.set_channel("content");
            }
        } else {
            const std::string piece = tok.decode_token(tok_id);
            if (!in_think && sid.tool_call_start == mxw::kInvalidToken &&
                piece.find("<tool_call>") != std::string::npos) {
                flush_tag_buf_raw(/*count_tok=*/false);
                emitter.set_channel("tool");
                in_tool_call = true;
                think_guard_done = true;
                if (!tool_call_raw.empty()) tool_call_raw += "\n\n";
                tool_call_raw += piece;
                emitter.push(piece);
                ++visible_tokens;
                if (piece.find("</tool_call>") != std::string::npos) {
                    emitter.flush_all();
                    in_tool_call = false;
                    completed_tool_call = true;
                    emitter.set_channel("content");
                }
            } else {
                emit_text_with_think_guard(piece);
            }
        }

        ++st.generated_tokens;
        pending_tok = tok_id;
        has_pending = true;
    };

    while (true) {
        if (!in_think && visible_tokens >= max_tokens) break;
        if (st.generated_tokens >= total_gen_limit) {
            break;
        }
        if (g_stdio_abort != 0) {
            aborted = true;
            break;
        }
        const bool force_think_end = (in_think && think_tokens >= effective_think_limit);

        if (!force_think_end && has_pending && specdec_active && state.current_pos + 4u < base_opts.max_seq) {
            const size_t total_rem = (total_gen_limit > st.generated_tokens)
                                         ? (total_gen_limit - st.generated_tokens)
                                         : 0u;
            const size_t mode_rem = in_think
                                        ? ((effective_think_limit > think_tokens)
                                               ? static_cast<size_t>(effective_think_limit - think_tokens)
                                               : 0u)
                                        : ((max_tokens > visible_tokens)
                                               ? static_cast<size_t>(max_tokens - visible_tokens)
                                               : 0u);
            const size_t rem = (mode_rem < total_rem) ? mode_rem : total_rem;
            if (rem >= 2u) {
                const int max_d = static_cast<int>((rem - 1u < 3u) ? (rem - 1u) : 3u);
                uint32_t drafts[mxw::PromptLookupDrafter::kMaxDrafts];
                const int n_draft = (is_qwen35 && engine.backend_kind() == mxw::BackendKind::CUDA)
                                        ? engine.draft_tokens(pending_tok, max_d, accept_streak, drafts)
                                        : drafter.draft_next(
                                              pending_tok, stop_tokens, max_d, accept_streak, greedy_like, drafts,
                                              /*high_verify_cost=*/is_qwen35);

                if (n_draft >= 1) {
                    const int B = n_draft + 1;
                    uint32_t batch_tokens[4] = {pending_tok, 0, 0, 0};
                    for (int i = 0; i < n_draft; ++i) batch_tokens[i + 1] = drafts[i];
                    uint32_t sampled[4] = {0, 0, 0, 0};

                    const auto t0 = Clock::now();
                    if (!engine.forward_verify_sample(batch_tokens, B, static_cast<int>(state.current_pos),
                                                      sampling, nullptr, 0, sampled, &err)) {
                        emitter.flush_all();
                        emit_json_error("verify decode failed: " + err);
                        return;
                    }

                    if (g_stdio_abort != 0) {
                        if (!engine.commit_verify(1, &err, /*commit_sampled=*/false)) {
                            emitter.flush_all();
                            emit_json_error("commit_verify failed on abort: " + err);
                            return;
                        }
                        state.token_history.push_back(batch_tokens[0]);
                        drafter.push(batch_tokens[0]);
                        ++state.current_pos;
                        ++st.decode_steps;
                        has_pending = false;
                        aborted = true;
                        break;
                    }

                    int accepted = 0;
                    bool stop_after_batch = false;
                    for (int k = 0; k <= n_draft; ++k) {
                        const uint32_t s_tok = sampled[k];
                        if (s_tok == mxw::kInvalidToken || s_tok >= hdr.vocab_size) {
                            emitter.flush_all();
                            emit_json_error("invalid sampled token id");
                            return;
                        }
                        if (is_stop_tok(s_tok)) {
                            hit_eos = true;
                            stop_after_batch = true;
                            break;
                        }
                        process_json_token(s_tok);

                        if (state.current_pos + static_cast<uint32_t>(k) + 1u >= base_opts.max_seq - 1u) {
                            hit_ctx_limit = true;
                            stop_after_batch = true;
                            break;
                        }
                        if ((!in_think && visible_tokens >= max_tokens) ||
                            st.generated_tokens >= total_gen_limit ||
                            (in_think && think_tokens >= effective_think_limit)) {
                            stop_after_batch = true;
                            break;
                        }
                        if (k == n_draft || s_tok != batch_tokens[k + 1]) {
                            break;
                        }
                        ++accepted;
                    }

                    const int n_commit = accepted + 1;
                    if (!engine.commit_verify(n_commit, &err)) {
                        emitter.flush_all();
                        emit_json_error("commit_verify failed: " + err);
                        return;
                    }
                    const auto t1 = Clock::now();
                    for (int i = 0; i < n_commit; ++i) {
                        state.token_history.push_back(batch_tokens[i]);
                        drafter.push(batch_tokens[i]);
                    }
                    if (accepted == n_draft) {
                        ++accept_streak;
                    } else {
                        accept_streak = 0;
                    }
                    state.current_pos += static_cast<uint32_t>(n_commit);
                    st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    ++st.decode_steps;
                    ++st.spec_rounds;
                    st.spec_drafted += static_cast<size_t>(n_draft);
                    st.spec_accepted += static_cast<size_t>(accepted);

                    if (stop_after_batch) {
                        if (hit_eos || hit_ctx_limit) break;
                        continue;
                    }
                    continue;
                }
            }
        }

        uint32_t next_tok = mxw::kInvalidToken;
        if (force_think_end) {
            if (has_pending) {
                if (state.current_pos >= base_opts.max_seq - 1) {
                    hit_ctx_limit = true;
                    break;
                }
                const auto t0 = Clock::now();
                if (!engine.forward_token(pending_tok, state.current_pos, false, &err)) {
                    emitter.flush_all();
                    emit_json_error("decode failed: " + err);
                    return;
                }
                state.token_history.push_back(pending_tok);
                drafter.push(pending_tok);
                ++state.current_pos;
                has_pending = false;
                const auto t1 = Clock::now();
                st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++st.decode_steps;
            }
            if (state.current_pos >= base_opts.max_seq - 1) {
                hit_ctx_limit = true;
                break;
            }
            // Flush any buffered think-channel text before closing the think block.
            flush_tag_buf_raw(/*count_tok=*/false);
            emitter.flush_all();
            in_think = false;
            think_guard_done = true;
            emitter.set_channel("content");
            think_forced = true;

            std::vector<uint32_t> close_seq;
            if (sid.think_end != mxw::kInvalidToken) {
                close_seq.push_back(sid.think_end);
            } else {
                close_seq = tok.encode("</think>");
            }
            close_seq.insert(close_seq.end(), force_close_nl_tokens.begin(), force_close_nl_tokens.end());

            const auto t0 = Clock::now();
            for (size_t i = 0; i < close_seq.size(); ++i) {
                if (g_stdio_abort != 0) {
                    aborted = true;
                    break;
                }
                if (state.current_pos >= base_opts.max_seq - 1) {
                    hit_ctx_limit = true;
                    break;
                }
                const bool compute_logits = (i + 1 == close_seq.size());
                if (!engine.forward_token(close_seq[i], state.current_pos, compute_logits, &err)) {
                    emitter.flush_all();
                    emit_json_error("force think_end failed: " + err);
                    return;
                }
                if (think_enabled) {
                    generated_ids.push_back(close_seq[i]);
                }
                state.token_history.push_back(close_seq[i]);
                drafter.push(close_seq[i]);
                ++state.current_pos;
                ++st.decode_steps;
                ++st.generated_tokens;
            }
            const auto t1 = Clock::now();
            st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            if (aborted || hit_ctx_limit) {
                break;
            }
            has_pending = false;
            accept_streak = 0;
            next_tok = engine.sample_next_token(sampling);
        } else if (!has_pending) {
            next_tok = engine.sample_next_token(sampling);
        } else {
            if (state.current_pos >= base_opts.max_seq - 1) {
                hit_ctx_limit = true;
                break;
            }
            const auto t0 = Clock::now();
            if (!engine.forward_token(pending_tok, state.current_pos, true, &err)) {
                emitter.flush_all();
                emit_json_error("decode failed: " + err);
                return;
            }
            state.token_history.push_back(pending_tok);
            drafter.push(pending_tok);
            ++state.current_pos;
            has_pending = false;
            accept_streak = 0;
            next_tok = engine.sample_next_token(sampling);
            const auto t1 = Clock::now();
            st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++st.decode_steps;
        }

        if (g_stdio_abort != 0) {
            aborted = true;
            break;
        }

        if (next_tok == mxw::kInvalidToken || next_tok >= hdr.vocab_size) {
            emitter.flush_all();
            emit_json_error("invalid sampled token id");
            return;
        }

        if (is_stop_tok(next_tok)) {
            hit_eos = true;
            break;
        }

        process_json_token(next_tok);

        if (state.current_pos >= base_opts.max_seq - 1) {
            hit_ctx_limit = true;
            break;
        }
    }

    if (!tag_buf.empty() && tag_buf != "<think>" && tag_buf != "</think>") {
        emitter.set_channel(in_think ? "think" : "content");
        emitter.push(tag_buf);
    }
    tag_buf.clear();
    emitter.flush_all();

    const bool aborted_in_think =
        (aborted && (in_think || (think_forced && visible_tokens == 0)) && !completed_tool_call && !in_tool_call);

    if (aborted_in_think) {
        // Aborted before any visible content/tool call: rewind state to assistant_content_start
        // ONLY if we hold a valid snapshot at assistant_content_start.
        const bool can_restore = (state.snapshot_valid && state.snapshot_pos == assistant_content_start);
        if (can_restore) {
            if (!engine.restore_state_snapshot()) {
                emit_json_error("restore_state_snapshot() failed on abort");
                return;
            }
            if (state.token_history.size() > assistant_content_start) {
                state.token_history.resize(assistant_content_start);
            }
            drafter.truncate(assistant_content_start);
            state.current_pos = assistant_content_start;
            state.has_pending_think_strip = true;
            state.pending_strip_pos = assistant_content_start;
            state.pending_visible_tokens = tok.encode("[Aborted]");
            std::fprintf(stderr, "[mxw_chat] aborted inside <think>; rewound pos to %u (next turn closes with [Aborted])\n",
                         state.current_pos);
        } else {
            if (has_pending && state.current_pos < base_opts.max_seq - 1) {
                const auto t0 = Clock::now();
                if (!engine.forward_token(pending_tok, state.current_pos, false, &err)) {
                    emit_json_error("flush last token failed on abort: " + err);
                    return;
                }
                const auto t1 = Clock::now();
                state.token_history.push_back(pending_tok);
                drafter.push(pending_tok);
                ++state.current_pos;
                has_pending = false;
                st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++st.decode_steps;
            }
            std::vector<uint32_t> close_toks;
            if (sid.think_end != mxw::kInvalidToken) {
                close_toks.push_back(sid.think_end);
            } else {
                close_toks = tok.encode("</think>");
            }
            for (uint32_t ct : close_toks) {
                if (state.current_pos >= base_opts.max_seq - 1) break;
                const auto t0 = Clock::now();
                if (!engine.forward_token(ct, state.current_pos, false, &err)) {
                    emit_json_error("close </think> failed on abort: " + err);
                    return;
                }
                const auto t1 = Clock::now();
                state.token_history.push_back(ct);
                drafter.push(ct);
                ++state.current_pos;
                st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ++st.decode_steps;
            }
            state.has_pending_think_strip = false;
            state.pending_visible_tokens.clear();
            std::fprintf(stderr, "[mxw_chat] aborted inside <think> without valid snapshot at %u; closed </think> at pos=%u\n",
                         assistant_content_start, state.current_pos);
        }
    } else {
        // Keep KV cache aligned with the last emitted token if generation ended on max_tokens or abort after </think>.
        if (!hit_eos && !hit_ctx_limit && has_pending && state.current_pos < base_opts.max_seq - 1) {
            const auto t0 = Clock::now();
            if (!engine.forward_token(pending_tok, state.current_pos, false, &err)) {
                emit_json_error("flush last token failed: " + err);
                return;
            }
            const auto t1 = Clock::now();
            state.token_history.push_back(pending_tok);
            drafter.push(pending_tok);
            ++state.current_pos;
            st.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ++st.decode_steps;
        }

        // Update pending <think> strip state for the next `user` turn (skipped if next cmd is `tool_response`).
        if (think_enabled && !completed_tool_call) {
            size_t think_end_idx = generated_ids.size();
            bool saw_think_start = (is_lfm3 || is_qwen35);
            for (size_t i = 0; i < generated_ids.size(); ++i) {
                if (generated_ids[i] == sid.think_start) saw_think_start = true;
                if (generated_ids[i] == sid.think_end) think_end_idx = i;
            }
            const bool saw_think_end = (think_end_idx < generated_ids.size());
            const bool can_strip = (!(is_lfm3 || is_qwen35) ||
                                    (state.snapshot_valid && state.snapshot_pos == assistant_content_start));
            if (saw_think_end && can_strip) {
                state.has_pending_think_strip = true;
                state.pending_strip_pos = assistant_content_start;
                state.pending_visible_tokens = extract_visible_after_think(generated_ids, think_end_idx, tok);
                if (is_lfm3 || is_qwen35) trim_trailing_whitespace(state.pending_visible_tokens, tok);
            } else {
                state.has_pending_think_strip = false;
                state.pending_visible_tokens.clear();
                if (!hit_eos && !hit_ctx_limit && !aborted && saw_think_start && !saw_think_end) {
                    std::fprintf(stderr, "[mxw_chat] max-tokens reached inside <think>; keeping raw turn in KV\n");
                }
            }
        } else {
            state.has_pending_think_strip = false;
            state.pending_visible_tokens.clear();
        }
    }

    g_stdio_abort = 0;

    const char* finish_reason = "length";
    if (aborted) {
        finish_reason = "aborted";
    } else if (hit_eos) {
        finish_reason = completed_tool_call ? "tool_call" : "stop";
    }
    const double prefill_tps = (st.prefill_ms > 0.0)
                                   ? (static_cast<double>(st.prefill_tokens) * 1000.0 / st.prefill_ms)
                                   : 0.0;
    const double decode_tps = (st.generated_tokens > 0 && st.decode_ms > 0.0)
                                  ? (static_cast<double>(st.generated_tokens) * 1000.0 / st.decode_ms)
                                  : 0.0;

    char tail[448];
    std::snprintf(tail, sizeof(tail),
                  "\",\"ctx\":%u,\"max_seq\":%u,\"prefill_tok\":%zu,\"prefill_tps\":%.2f,"
                  "\"decode_tok\":%zu,\"decode_tps\":%.2f,\"think_tok\":%u,\"think_forced\":%s,"
                  "\"spec_rounds\":%zu,\"spec_drafted\":%zu,\"spec_accepted\":%zu}",
                  state.current_pos, base_opts.max_seq,
                  st.prefill_tokens, std::isfinite(prefill_tps) ? prefill_tps : 0.0,
                  st.generated_tokens, std::isfinite(decode_tps) ? decode_tps : 0.0,
                  think_tokens, think_forced ? "true" : "false",
                  st.spec_rounds, st.spec_drafted, st.spec_accepted);

    std::string done_line;
    done_line.reserve(tool_call_raw.size() + 320);
    done_line += "{\"type\":\"done\",\"finish_reason\":\"";
    done_line += finish_reason;
    done_line += "\",\"tool_call_raw\":\"";
    done_line += json_escape(tool_call_raw);
    done_line += tail;
    emit_json_line(done_line);
}

struct CachedSessionSlot {
    std::vector<uint32_t> tokens;
    std::vector<uint8_t>  blob;
    uint64_t              last_used = 0;
};

void run_stdio_json_loop(mxw::InferenceEngine& engine,
                         const mxw::Tokenizer& tok,
                         const CliOptions& opts,
                         const SpecialIds& sid,
                         mxw::PromptLookupDrafter& drafter) {
    install_stdio_abort_handler();
    const MxwHeader& hdr = engine.model_config();
    const bool is_lfm3 = (hdr.arch_id == MXW_ARCH_LFM3);
    const bool is_qwen35 = (hdr.arch_id == MXW_ARCH_QWEN3_5);
    const char* arch_name = is_qwen35 ? "Qwen3.5" : (is_lfm3 ? "LFM3" : "Qwen3");
    const mxw::EngineMemoryUsage mem = engine.memory_usage();

    char ready_buf[256];
    std::snprintf(ready_buf, sizeof(ready_buf),
                  "{\"type\":\"ready\",\"arch\":\"%s\",\"max_seq\":%u,"
                  "\"arena_mib\":%.2f,\"weights_mib\":%.2f,\"kv_mib\":%.2f}",
                  arch_name,
                  opts.max_seq,
                  bytes_to_mib(mem.total_bytes()),
                  bytes_to_mib(mem.weights_bytes),
                  bytes_to_mib(mem.kv_cache_bytes));
    emit_json_line(ready_buf);

    constexpr size_t kMaxSessionCacheSlots = 4;
    constexpr size_t kMinCacheMatchTokens  = 32;
    std::vector<CachedSessionSlot> session_cache;
    uint64_t cache_clock = 0;

    auto save_active_session_to_cache = [&](ReplState& st) {
        if (st.current_pos == 0) return;
        uint32_t export_len = 0;
        if (st.has_pending_think_strip && st.snapshot_valid &&
            st.snapshot_pos > 0 && st.snapshot_pos <= st.token_history.size()) {
            if (!engine.restore_state_snapshot()) {
                return;
            }
            export_len = st.snapshot_pos;
        } else if (!st.has_pending_think_strip && st.current_pos <= st.token_history.size()) {
            export_len = st.current_pos;
        } else {
            return;
        }
        if (export_len < kMinCacheMatchTokens) return;

        // If an identical prefix is already cached, just refresh LRU timestamp (no D2H copy needed).
        for (auto& slot : session_cache) {
            if (slot.tokens.size() == export_len &&
                std::equal(slot.tokens.begin(), slot.tokens.end(), st.token_history.begin())) {
                slot.last_used = ++cache_clock;
                return;
            }
        }

        std::vector<uint8_t> blob;
        std::string exp_err;
        if (!engine.export_session_state(export_len, blob, &exp_err)) {
            return; // Default fallback for engines without host session export
        }

        CachedSessionSlot entry;
        entry.tokens.assign(st.token_history.begin(), st.token_history.begin() + export_len);
        entry.blob = std::move(blob);
        entry.last_used = ++cache_clock;

        if (session_cache.size() < kMaxSessionCacheSlots) {
            session_cache.push_back(std::move(entry));
        } else {
            size_t lru_idx = 0;
            for (size_t i = 1; i < session_cache.size(); ++i) {
                if (session_cache[i].last_used < session_cache[lru_idx].last_used) {
                    lru_idx = i;
                }
            }
            session_cache[lru_idx] = std::move(entry);
        }
    };

    ReplState state;
    std::string active_system_prompt = opts.system_prompt;
    std::string line;

    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        size_t first_non_ws = 0;
        while (first_non_ws < line.size() && (line[first_non_ws] == ' ' || line[first_non_ws] == '\t')) {
            ++first_non_ws;
        }
        if (first_non_ws == line.size()) continue;

        std::unordered_map<std::string, JsonVal> obj;
        std::string parse_err;
        if (!parse_json_object(line, obj, parse_err)) {
            emit_json_error("JSON parse error: " + parse_err);
            continue;
        }

        auto cmd_it = obj.find("cmd");
        if (cmd_it == obj.end() || cmd_it->second.kind != JsonVal::Kind::String) {
            emit_json_error("Missing or invalid 'cmd' string");
            continue;
        }
        const std::string& cmd = cmd_it->second.str;

        if (cmd == "quit") {
            break;
        }

        if (cmd == "reset") {
            std::string next_system_prompt = active_system_prompt;
            auto sys_it = obj.find("system");
            if (sys_it != obj.end()) {
                if (sys_it->second.kind == JsonVal::Kind::String) {
                    next_system_prompt = sys_it->second.str;
                } else if (sys_it->second.kind == JsonVal::Kind::Null) {
                    next_system_prompt.clear();
                } else {
                    emit_json_error("'system' must be a string or null");
                    continue;
                }
            }
            std::vector<HistoryMessage> replay_history;
            auto hist_it = obj.find("history");
            if (hist_it != obj.end() && hist_it->second.kind != JsonVal::Kind::Null) {
                if (hist_it->second.kind != JsonVal::Kind::HistoryArray) {
                    emit_json_error("'history' must be an array of {role, content} objects");
                    continue;
                }
                replay_history = hist_it->second.history;
            }

            std::vector<uint32_t> replay_tokens;
            if (!replay_history.empty() || !next_system_prompt.empty()) {
                std::string hist_err;
                if (!build_history_replay_tokens(sid, tok, next_system_prompt,
                                                 replay_history, is_lfm3, is_qwen35,
                                                 replay_tokens, hist_err)) {
                    emit_json_error(hist_err);
                    continue;
                }
                if (replay_tokens.size() >= opts.max_seq - 1) {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf),
                                  "history exceeds max_seq: need=%zu, max_seq=%u",
                                  replay_tokens.size(), opts.max_seq);
                    emit_json_error(buf);
                    continue;
                }
            }

            // Snapshot active session into Host-RAM LRU cache before resetting GPU state.
            save_active_session_to_cache(state);
            active_system_prompt = std::move(next_system_prompt);

            if (!replay_tokens.empty()) {
                // Find longest complete-prefix match in the Host-RAM LRU cache.
                // (For recurrent DeltaNet/Conv1d models, the cached state is exact at slot.tokens.size(),
                //  so only slots whose full token sequence is a prefix of replay_tokens can be reused.)
                size_t best_idx = session_cache.size();
                size_t match_len = 0;
                for (size_t i = 0; i < session_cache.size(); ++i) {
                    const auto& slot = session_cache[i];
                    if (slot.tokens.size() >= kMinCacheMatchTokens &&
                        slot.tokens.size() <= replay_tokens.size() &&
                        slot.tokens.size() > match_len &&
                        std::equal(slot.tokens.begin(), slot.tokens.end(), replay_tokens.begin())) {
                        best_idx = i;
                        match_len = slot.tokens.size();
                    }
                }

                const auto t0 = Clock::now();
                bool restored_from_cache = false;
                if (best_idx < session_cache.size()) {
                    std::string imp_err;
                    if (engine.import_session_state(static_cast<uint32_t>(match_len),
                                                    session_cache[best_idx].blob.data(),
                                                    session_cache[best_idx].blob.size(),
                                                    &imp_err)) {
                        session_cache[best_idx].last_used = ++cache_clock;
                        restored_from_cache = true;
                    } else {
                        std::fprintf(stderr, "[mxw_chat] session cache import fallback: %s\n", imp_err.c_str());
                        match_len = 0;
                    }
                }

                if (!restored_from_cache) {
                    engine.reset_kv_cache();
                    match_len = 0;
                }
                state = ReplState{};
                drafter.reset();

                const size_t delta_tok = replay_tokens.size() - match_len;
                if (delta_tok > 0) {
                    std::string prefill_err;
                    if (!engine.prefill(replay_tokens.data() + match_len, delta_tok,
                                        static_cast<uint32_t>(match_len), &prefill_err)) {
                        emit_json_error("history prefill failed: " + prefill_err);
                        continue;
                    }
                }
                const auto t1 = Clock::now();
                const double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const double prefill_tps = (delta_tok > 0 && prefill_ms > 0.0)
                                               ? (static_cast<double>(delta_tok) * 1000.0 / prefill_ms)
                                               : 0.0;
                state.current_pos = static_cast<uint32_t>(replay_tokens.size());
                state.token_history = replay_tokens;
                drafter.sync_history(state.token_history);
                state.bos_sent = is_lfm3;
                state.has_assistant_turn = false;
                char ok_buf[224];
                std::snprintf(ok_buf, sizeof(ok_buf),
                              "{\"type\":\"reset_ok\",\"ctx\":%u,\"prefill_tok\":%zu,\"prefill_tps\":%.2f,\"cached_tok\":%zu}",
                              state.current_pos, delta_tok,
                              std::isfinite(prefill_tps) ? prefill_tps : 0.0,
                              match_len);
                emit_json_line(ok_buf);
                continue;
            }

            engine.reset_kv_cache();
            state = ReplState{};
            drafter.reset();
            emit_json_line("{\"type\":\"reset_ok\",\"ctx\":0,\"prefill_tok\":0,\"prefill_tps\":0.00,\"cached_tok\":0}");
            continue;
        }

        if (cmd == "user" || cmd == "tool_response") {
            auto content_it = obj.find("content");
            if (content_it == obj.end() || content_it->second.kind != JsonVal::Kind::String) {
                emit_json_error("Missing or invalid 'content' string");
                continue;
            }
            bool think_enabled = !opts.no_think;
            auto think_it = obj.find("think");
            if (think_it != obj.end() && think_it->second.kind == JsonVal::Kind::Bool) {
                think_enabled = think_it->second.b;
            }
            uint32_t max_tokens = opts.max_tokens;
            auto mt_it = obj.find("max_tokens");
            if (mt_it != obj.end() && mt_it->second.kind == JsonVal::Kind::Number && mt_it->second.num >= 1.0) {
                max_tokens = static_cast<uint32_t>(mt_it->second.num);
            }
            uint32_t think_budget = 0;
            auto tb_it = obj.find("think_budget");
            if (tb_it != obj.end() && tb_it->second.kind == JsonVal::Kind::Number && tb_it->second.num >= 0.0) {
                think_budget = static_cast<uint32_t>(tb_it->second.num);
            }

            mxw::SamplingParams sampling;
            sampling.temperature = opts.temperature;
            sampling.top_k = opts.top_k;
            sampling.top_p = opts.top_p;
            sampling.presence_penalty = opts.presence_penalty;
            sampling.repetition_penalty = opts.repetition_penalty;
            sampling.seed = opts.seed;

            auto temp_it = obj.find("temp");
            if (temp_it != obj.end() && temp_it->second.kind == JsonVal::Kind::Number && temp_it->second.num >= 0.0) {
                sampling.temperature = static_cast<float>(temp_it->second.num);
            }
            auto topk_it = obj.find("top_k");
            if (topk_it != obj.end() && topk_it->second.kind == JsonVal::Kind::Number && topk_it->second.num >= 0.0) {
                sampling.top_k = static_cast<uint32_t>(topk_it->second.num);
            }
            auto topp_it = obj.find("top_p");
            if (topp_it != obj.end() && topp_it->second.kind == JsonVal::Kind::Number &&
                topp_it->second.num > 0.0 && topp_it->second.num <= 1.0) {
                sampling.top_p = static_cast<float>(topp_it->second.num);
            }
            auto pp_it = obj.find("presence_penalty");
            if (pp_it != obj.end() && pp_it->second.kind == JsonVal::Kind::Number && std::isfinite(pp_it->second.num)) {
                sampling.presence_penalty = static_cast<float>(pp_it->second.num);
            }
            auto rp_it = obj.find("repetition_penalty");
            if (rp_it != obj.end() && rp_it->second.kind == JsonVal::Kind::Number &&
                std::isfinite(rp_it->second.num) && rp_it->second.num > 0.0) {
                sampling.repetition_penalty = static_cast<float>(rp_it->second.num);
            }
            auto seed_it = obj.find("seed");
            if (seed_it != obj.end() && seed_it->second.kind == JsonVal::Kind::Number && seed_it->second.num >= 0.0) {
                sampling.seed = static_cast<uint64_t>(seed_it->second.num);
            }

            run_stdio_json_turn(engine, tok, opts, sid, drafter, active_system_prompt,
                                /*is_tool_response=*/(cmd == "tool_response"),
                                content_it->second.str, think_enabled, max_tokens, think_budget, sampling, state);
            continue;
        }

        emit_json_error("Unknown cmd: " + cmd);
    }
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    if (!opts.system_file.empty()) {
        std::ifstream sf(opts.system_file, std::ios::binary);
        if (!sf) {
            std::fprintf(stderr, "Error: cannot open --system-file '%s'\n", opts.system_file.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << sf.rdbuf();
        opts.system_prompt = ss.str();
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

    // Peek .mxw header before load() so Qwen3.5 auto-selects --kv hybrid (and falls back from --kv int8).
    {
        FILE* mf = std::fopen(opts.model_path.c_str(), "rb");
        if (mf) {
            MxwHeader peek_hdr{};
            if (std::fread(&peek_hdr, sizeof(peek_hdr), 1, mf) == 1 &&
                peek_hdr.magic == MXW_MAGIC &&
                peek_hdr.arch_id == MXW_ARCH_QWEN3_5) {
                if (!opts.kv_explicit) {
                    opts.kv_dtype = mxw::KvCacheDtype::HYBRID;
                } else if (opts.kv_dtype == mxw::KvCacheDtype::INT8) {
                    std::fprintf(stderr,
                                 "[mxw_chat] Warning: --kv int8 is not supported for Qwen3.5; "
                                 "falling back to --kv hybrid\n");
                    opts.kv_dtype = mxw::KvCacheDtype::HYBRID;
                }
            }
            std::fclose(mf);
        }
    }

    mxw::EngineConfig cfg;
    cfg.max_seq_len = opts.max_seq;
    cfg.kv_dtype = opts.kv_dtype;
    cfg.active_vocab_size = static_cast<uint32_t>(tok.vocab_size());

    if (!engine->load(opts.model_path, cfg, &err)) {
        std::fprintf(stderr, "Error loading model '%s': %s\n",
                     opts.model_path.c_str(), err.c_str());
        return 1;
    }

    const MxwHeader& hdr = engine->model_config();
    const bool is_lfm3 = (hdr.arch_id == MXW_ARCH_LFM3);
    const bool is_qwen35 = (hdr.arch_id == MXW_ARCH_QWEN3_5);
    SpecialIds sid;
    if (is_lfm3) {
        const uint32_t V = hdr.vocab_size;
        sid.bos             = resolve_special_token(tok, "<|startoftext|>", hdr.bos_token_id, V);
        sid.im_start        = resolve_special_token(tok, "<|im_start|>", hdr.im_start_token_id, V);
        sid.im_end          = resolve_special_token(tok, "<|im_end|>", hdr.im_end_token_id, V);
        sid.eot             = resolve_special_token(tok, "<|endoftext|>", hdr.eos_token_id, V);
        sid.think_start     = resolve_special_token(tok, "<think>", hdr.think_start_token_id, V);
        sid.think_end       = resolve_special_token(tok, "</think>", hdr.think_end_token_id, V);
        sid.tool_call_start = resolve_special_token(tok, "<tool_call>", mxw::kInvalidToken, V);
        sid.tool_call_end   = resolve_special_token(tok, "</tool_call>", mxw::kInvalidToken, V);
    } else if (is_qwen35) {
        const uint32_t V = hdr.vocab_size;
        sid.bos             = mxw::kInvalidToken; // Qwen3.5 has no BOS token (bos_token_id=0 is '!')
        sid.im_start        = resolve_special_token(tok, "<|im_start|>", hdr.im_start_token_id, V);
        sid.im_end          = resolve_special_token(tok, "<|im_end|>", hdr.im_end_token_id, V);
        sid.eot             = resolve_special_token(tok, "<|endoftext|>", hdr.pad_token_id, V);
        sid.think_start     = resolve_special_token(tok, "<think>", hdr.think_start_token_id, V);
        sid.think_end       = resolve_special_token(tok, "</think>", hdr.think_end_token_id, V);
        sid.tool_call_start = resolve_special_token(tok, "<tool_call>", mxw::kInvalidToken, V);
        sid.tool_call_end   = resolve_special_token(tok, "</tool_call>", mxw::kInvalidToken, V);
    } else {
        const uint32_t V = hdr.vocab_size;
        sid.bos             = hdr.bos_token_id;
        sid.im_start        = hdr.im_start_token_id;
        sid.im_end          = hdr.im_end_token_id;
        sid.eot             = resolve_endoftext_token_id(tok, hdr);
        sid.think_start     = hdr.think_start_token_id;
        sid.think_end       = hdr.think_end_token_id;
        sid.tool_call_start = resolve_special_token(tok, "<tool_call>", mxw::kInvalidToken, V);
        sid.tool_call_end   = resolve_special_token(tok, "</tool_call>", mxw::kInvalidToken, V);
    }
    const uint32_t endoftext_token_id = sid.eot;
    const mxw::EngineMemoryUsage mem = engine->memory_usage();
    const char* backend_name = (engine->backend_kind() == mxw::BackendKind::CUDA) ? "CUDA" : "CPU";
    const char* kv_name = (opts.kv_dtype == mxw::KvCacheDtype::HYBRID)
                              ? "hybrid"
                              : ((opts.kv_dtype == mxw::KvCacheDtype::INT8) ? "int8" : "fp32");

    if (is_qwen35) {
        std::fprintf(stderr,
                     "[mxw_chat] arch=Qwen3.5 backend=%s kv=%s max_seq=%u mode=%s specdec=%s arena=%.2f MiB "
                     "(w=%.2f, kv=%.2f, act=%.2f) | special=[im_start=%u, im_end=%u, eot=%u, think=%u/%u, tool=%u/%u]\n",
                     backend_name, kv_name, opts.max_seq, opts.no_think ? "no-think" : "think",
                     (!opts.no_specdec && engine->supports_verify_batch()) ? "on" : "off",
                     bytes_to_mib(mem.total_bytes()), bytes_to_mib(mem.weights_bytes),
                     bytes_to_mib(mem.kv_cache_bytes), bytes_to_mib(mem.activations_bytes),
                     sid.im_start, sid.im_end, sid.eot, sid.think_start, sid.think_end,
                     sid.tool_call_start, sid.tool_call_end);
    } else if (is_lfm3) {
        std::fprintf(stderr,
                     "[mxw_chat] arch=LFM3 backend=%s kv=%s max_seq=%u mode=%s specdec=%s arena=%.2f MiB "
                     "(w=%.2f, kv=%.2f, act=%.2f) | special=[bos=%u, im_start=%u, im_end=%u, eot=%u, think=%u/%u]\n",
                     backend_name, kv_name, opts.max_seq, opts.no_think ? "no-think" : "think",
                     (!opts.no_specdec && engine->supports_verify_batch()) ? "on" : "off",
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
    mxw::PromptLookupDrafter drafter;
    drafter.reserve(opts.max_seq);
    if (!opts.no_specdec && engine->supports_verify_batch()) {
        drafter.init_ambiguous_tokens(hdr.vocab_size, [&](uint32_t id) { return tok.decode_token(id); });
    }

    if (opts.stdio_json) {
        run_stdio_json_loop(*engine, tok, opts, sid, drafter);
        return 0;
    }

    if (opts.has_prompt) {
        if (!run_turn(*engine, tok, opts, sid, drafter, opts.prompt, state, last_stats)) {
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
            drafter.reset();
            last_stats = TurnStats{};
            std::printf("[KV-Cache zurückgesetzt: pos=0/%u]\n", opts.max_seq);
            std::fflush(stdout);
            continue;
        }
        if (line == "/stats") {
            print_stats(*engine, state.current_pos, opts.max_seq, last_stats);
            continue;
        }

        if (!run_turn(*engine, tok, opts, sid, drafter, line, state, last_stats)) {
            return 1;
        }
        if (opts.show_stats) {
            print_stats(*engine, state.current_pos, opts.max_seq, last_stats);
        }
    }

    return 0;
}
