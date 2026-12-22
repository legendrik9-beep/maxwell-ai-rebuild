#include "engine.h"
#include "tokenizer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t GOLDEN_MAGIC = 0x31444C47u; /* "GLD1" */

struct GoldenData {
    uint32_t num_tokens = 0;
    uint32_t vocab_size = 0;
    std::vector<uint32_t> token_ids;
    std::vector<float> logits; /* [num_tokens * vocab_size] */
};

bool load_golden(const std::string& path, GoldenData& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open golden file: " << path << "\n";
        return false;
    }
    uint32_t hdr[3] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != GOLDEN_MAGIC) {
        std::cerr << "Invalid golden file header: " << path << "\n";
        return false;
    }
    out.num_tokens = hdr[1];
    out.vocab_size = hdr[2];
    out.token_ids.resize(out.num_tokens);
    f.read(reinterpret_cast<char*>(out.token_ids.data()),
           static_cast<std::streamsize>(out.num_tokens * sizeof(uint32_t)));
    out.logits.resize(static_cast<size_t>(out.num_tokens) * out.vocab_size);
    f.read(reinterpret_cast<char*>(out.logits.data()),
           static_cast<std::streamsize>(out.logits.size() * sizeof(float)));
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

bool run_check(const std::string& label,
               const std::string& mxw_path,
               mxw::KvCacheDtype kv_dtype,
               const GoldenData& g,
               const mxw::Tokenizer& tok,
               uint32_t gen_tokens = 0) {
    std::cout << "\n=== " << label << " ===\n";
    auto engine = mxw::create_cpu_engine();
    mxw::EngineConfig cfg;
    cfg.max_seq_len = 64;
    cfg.kv_dtype = kv_dtype;

    std::string err;
    if (!engine->load(mxw_path, cfg, &err)) {
        std::cerr << "Engine load failed: " << err << "\n";
        return false;
    }
    const auto mem = engine->memory_usage();
    std::cout << "Memory: weights=" << (mem.weights_bytes / 1048576.0)
              << " MiB, kv=" << (mem.kv_cache_bytes / 1024.0)
              << " KiB, act=" << (mem.activations_bytes / 1024.0) << " KiB\n";

    std::vector<float> got(g.vocab_size);
    double global_max_err = 0.0;
    uint32_t top1_matches = 0;

    for (uint32_t pos = 0; pos < g.num_tokens; ++pos) {
        if (!engine->forward_token(g.token_ids[pos], pos, true, &err)) {
            std::cerr << "forward_token failed at pos " << pos << ": " << err << "\n";
            return false;
        }
        if (!engine->copy_logits(got.data(), g.vocab_size)) {
            std::cerr << "copy_logits failed\n";
            return false;
        }
        const float* ref = g.logits.data() + static_cast<size_t>(pos) * g.vocab_size;

        double max_abs_err = 0.0;
        double sum_sq = 0.0;
        for (size_t i = 0; i < g.vocab_size; ++i) {
            const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            if (d > max_abs_err) max_abs_err = d;
            sum_sq += d * d;
        }
        if (max_abs_err > global_max_err) global_max_err = max_abs_err;
        const double rmse = std::sqrt(sum_sq / static_cast<double>(g.vocab_size));
        const uint32_t ref_top1 = argmax(ref, g.vocab_size);
        const uint32_t got_top1 = argmax(got.data(), g.vocab_size);
        const bool match = (ref_top1 == got_top1);
        if (match) ++top1_matches;

        std::printf("  pos %u (tok %u '%s'): max_abs_err=%.6f rmse=%.6f | ref_top1=%u ('%s') got_top1=%u ('%s') [%s]\n",
                    pos, g.token_ids[pos], tok.decode_token(g.token_ids[pos]).c_str(),
                    max_abs_err, rmse,
                    ref_top1, tok.decode_token(ref_top1).c_str(),
                    got_top1, tok.decode_token(got_top1).c_str(),
                    match ? "MATCH" : "DIFF");
    }

    std::printf("Summary [%s]: global_max_abs_err=%.6f | top1_match=%u/%u\n",
                label.c_str(), global_max_err, top1_matches, g.num_tokens);

    if (gen_tokens > 0) {
        mxw::SamplingParams sp;
        sp.temperature = 0.0f;
        std::vector<uint32_t> generated;
        uint32_t next_tok = engine->sample_next_token(sp);
        uint32_t pos = g.num_tokens;
        for (uint32_t step = 0; step < gen_tokens; ++step) {
            generated.push_back(next_tok);
            if (step + 1 < gen_tokens) {
                if (!engine->forward_token(next_tok, pos++, true, &err)) {
                    std::cerr << "gen forward_token failed at pos " << (pos - 1) << ": " << err << "\n";
                    return false;
                }
                next_tok = engine->sample_next_token(sp);
            }
        }
        std::cout << "  Greedy " << gen_tokens << " tok: \"The capital of France is"
                  << tok.decode(generated) << "\"\n";
    }
    return true;
}

} /* namespace */

int main(int argc, char** argv) {
    const std::string model_dir   = (argc > 1) ? argv[1] : "artifacts/qwen3-0.6b";
    const std::string fp32_mxw    = (argc > 2) ? argv[2] : "artifacts/qwen3-0.6b-fp32.mxw";
    const std::string q4_mxw      = (argc > 3) ? argv[3] : "artifacts/qwen3-0.6b.mxw";
    const std::string golden_bin  = (argc > 4) ? argv[4] : "artifacts/golden_qwen3-0.6b.bin";
    const std::string embq8_mxw   = (argc > 5) ? argv[5] : "artifacts/qwen3-0.6b-embq8.mxw";

    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::cerr << "Tokenizer load failed: " << err << "\n";
        return 1;
    }

    GoldenData golden;
    if (!load_golden(golden_bin, golden)) {
        return 1;
    }

    // Verify C++ tokenizer matches golden token IDs
    const std::string prompt = "The capital of France is";
    const auto enc = tok.encode(prompt);
    bool tok_ok = (enc == golden.token_ids);
    std::cout << "Tokenizer check for \"" << prompt << "\": " << (tok_ok ? "MATCH" : "MISMATCH") << " (ids:";
    for (uint32_t id : enc) std::cout << " " << id;
    std::cout << ")\n";
    if (!tok_ok) {
        std::cerr << "Golden ids:";
        for (uint32_t id : golden.token_ids) std::cerr << " " << id;
        std::cerr << "\n";
        return 1;
    }

    bool ok = true;
    ok = ok && run_check("FP32 weights + FP32 KV", fp32_mxw, mxw::KvCacheDtype::FP32, golden, tok);
    ok = ok && run_check("FP32 weights + INT8 KV", fp32_mxw, mxw::KvCacheDtype::INT8, golden, tok);
    ok = ok && run_check("Q4_S weights + FP32 KV", q4_mxw,   mxw::KvCacheDtype::FP32, golden, tok);
    ok = ok && run_check("Q4_S weights + INT8 KV", q4_mxw,   mxw::KvCacheDtype::INT8, golden, tok, 16);
    {
        std::ifstream probe(embq8_mxw, std::ios::binary);
        if (probe.good()) {
            ok = ok && run_check("Q4_S (embed=Q8_S) + FP32 KV", embq8_mxw, mxw::KvCacheDtype::FP32, golden, tok);
            ok = ok && run_check("Q4_S (embed=Q8_S) + INT8 KV", embq8_mxw, mxw::KvCacheDtype::INT8, golden, tok, 16);
        }
    }

    return ok ? 0 : 1;
}
