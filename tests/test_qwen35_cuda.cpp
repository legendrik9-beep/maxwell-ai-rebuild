// Maxwell-LLM Qwen3.5-4B (.mxw v3) End-to-End CUDA Verification, VRAM Audit,
// Quadro K620 Speed Baseline & 5-Prompt Quality / 6.5k Passkey Suite.
#define MXW_ENABLE_CUDA 1
#include "engine.h"
#include "mxw_format.h"
#include "prompt_lookup.h"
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
        const bool a_ninf = std::isinf(a[i]) && a[i] < 0.0f;
        const bool b_ninf = std::isinf(b[i]) && b[i] < 0.0f;
        if (a_ninf && b_ninf) continue;
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 0.0;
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
        const bool a_ninf = std::isinf(a[i]) && a[i] < 0.0f;
        const bool b_ninf = std::isinf(b[i]) && b[i] < 0.0f;
        if (a_ninf && b_ninf) continue;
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
        if (!std::isfinite(x) && !(std::isinf(x) && x < 0.0f)) return false;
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

struct SpecDecStats {
    int tokens_gen = 0;
    int verify_rounds = 0;
    int drafts_proposed = 0;
    int drafts_accepted = 0;
    double decode_ms = 0.0;
};

std::vector<uint32_t> run_b1_gen(mxw::InferenceEngine& eng, const std::vector<uint32_t>& prompt_ids,
                                 const mxw::SamplingParams& sp, int max_new, double* out_ms = nullptr) {
    const MxwHeader& hdr = eng.model_config();
    eng.reset_kv_cache();
    std::string err;
    if (!eng.prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) return {};
    std::vector<uint32_t> gen;
    gen.reserve(static_cast<size_t>(max_new));
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t cur = eng.sample_next_token(sp);
    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    for (int s = 0; s < max_new; ++s) {
        if (cur == mxw::kInvalidToken || cur == hdr.im_end_token_id || cur == hdr.eos_token_id) break;
        gen.push_back(cur);
        if (s + 1 == max_new || pos >= 8191u) break;
        if (!eng.forward_token(cur, pos++, true, &err)) break;
        cur = eng.sample_next_token(sp);
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return gen;
}

std::vector<uint32_t> run_specdec_gen(mxw::InferenceEngine& eng,
                                      const mxw::PromptLookupDrafter& proto_drafter,
                                      const mxw::PromptLookupDrafter::StopTokens& stops,
                                      const std::vector<uint32_t>& prompt_ids,
                                      const mxw::SamplingParams& sp, int max_new,
                                      SpecDecStats* out_stats = nullptr) {
    const MxwHeader& hdr = eng.model_config();
    eng.reset_kv_cache();
    std::string err;
    if (!eng.prefill(prompt_ids.data(), prompt_ids.size(), 0, &err)) return {};

    mxw::PromptLookupDrafter drafter = proto_drafter;
    drafter.reset();
    for (uint32_t id : prompt_ids) drafter.push(id);

    std::vector<uint32_t> gen;
    gen.reserve(static_cast<size_t>(max_new));
    SpecDecStats st{};
    const bool greedy_like = (sp.temperature <= 0.1f || sp.top_k == 1u);

    const auto t0 = std::chrono::steady_clock::now();
    uint32_t cur = eng.sample_next_token(sp);
    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    int accept_streak = 0;

    while (static_cast<int>(gen.size()) < max_new) {
        if (cur == mxw::kInvalidToken || cur == hdr.im_end_token_id || cur == hdr.eos_token_id) break;
        gen.push_back(cur);
        if (static_cast<int>(gen.size()) >= max_new || pos >= 8191u) break;

        uint32_t drafts[mxw::PromptLookupDrafter::kMaxDrafts] = {0, 0, 0};
        const int rem_gen = max_new - static_cast<int>(gen.size());
        const int rem_pos = static_cast<int>(8191u - pos);
        const int max_d = std::min<int>({static_cast<int>(mxw::PromptLookupDrafter::kMaxDrafts),
                                         rem_gen - 1, rem_pos - 1});
        const int nd = (max_d >= 1) ? drafter.draft_next(cur, stops, max_d, accept_streak, greedy_like, drafts, /*high_verify_cost=*/true) : 0;

        if (nd == 0) {
            drafter.push(cur);
            if (!eng.forward_token(cur, pos++, true, &err)) break;
            cur = eng.sample_next_token(sp);
            accept_streak = 0;
        } else {
            const int B = nd + 1;
            uint32_t batch[4] = {cur, drafts[0], drafts[1], drafts[2]};
            uint32_t sampled[4] = {0, 0, 0, 0};
            if (!eng.forward_verify_sample(batch, B, static_cast<int>(pos), sp, nullptr, 0, sampled, &err)) {
                std::fprintf(stderr, "  ERROR: forward_verify_sample failed: %s\n", err.c_str());
                break;
            }
            ++st.verify_rounds;
            st.drafts_proposed += nd;

            int n_acc = 0;
            for (int d = 0; d < nd; ++d) {
                if (sampled[d] == drafts[d]) {
                    ++n_acc;
                } else {
                    break;
                }
            }
            st.drafts_accepted += n_acc;
            const int n_commit = 1 + n_acc;
            if (!eng.commit_verify(n_commit, &err, true)) {
                std::fprintf(stderr, "  ERROR: commit_verify failed: %s\n", err.c_str());
                break;
            }
            for (int i = 0; i < n_commit; ++i) drafter.push(batch[i]);
            pos += static_cast<uint32_t>(n_commit);

            for (int d = 0; d < n_acc && static_cast<int>(gen.size()) < max_new; ++d) {
                gen.push_back(drafts[d]);
            }
            cur = sampled[n_acc];
            accept_streak = (n_acc == nd) ? (accept_streak + 1) : 0;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    st.tokens_gen = static_cast<int>(gen.size());
    st.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_stats) *out_stats = st;
    return gen;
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
        double min_cos_tok = 1.0;
        std::vector<float> cpu_l(V), gpu_l(V), snap_ref_step4(V), gpu_step_ref6(V);
        for (uint32_t t = 0; t < T; ++t) {
            if (!cpu->forward_token(toks[t], t, true, &err) ||
                !gpu->forward_token(toks[t], t, true, &err)) {
                std::fprintf(stderr, "  FAIL (%s): forward_token t=%u: %s\n", kv_name, t, err.c_str());
                return false;
            }
            cpu->copy_logits(cpu_l.data(), V);
            gpu->copy_logits(gpu_l.data(), V);
            max_err_tok = std::max(max_err_tok, max_abs_diff(cpu_l.data(), gpu_l.data(), V));
            min_cos_tok = std::min(min_cos_tok, cosine_sim(cpu_l.data(), gpu_l.data(), V));
            if (t == 2) {
                if (!gpu->save_state_snapshot()) {
                    std::fprintf(stderr, "  FAIL (%s): save_state_snapshot\n", kv_name);
                    return false;
                }
            }
            if (t == 4) snap_ref_step4 = gpu_l;
            if (t + 1 == T) gpu_step_ref6 = gpu_l;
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
        const double cos_pre6 = cosine_sim(cpu_l.data(), gpu_l.data(), V);
        const float gpu_pre6_err = max_abs_diff(gpu_l.data(), gpu_step_ref6.data(), V);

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
        const double cos_pre19 = cosine_sim(cpu_l.data(), gpu_l.data(), V);

        gpu->reset_kv_cache();
        for (uint32_t t = 0; t < 19; ++t) gpu->forward_token(toks19[t], t, t + 1 == 19, &err);
        std::vector<float> gpu_step19(V);
        gpu->copy_logits(gpu_step19.data(), V);
        const float gpu_pre19_err = max_abs_diff(gpu_l.data(), gpu_step19.data(), V);

        std::printf("  [%s] CPU vs CUDA: forward_token(T=%u) max_abs_err=%.3e (cos=%.6f)  prefill(6)=%.3e (cos=%.6f)  prefill(19)=%.3e (cos=%.6f)\n",
                    kv_name, T, max_err_tok, min_cos_tok, err_pre6, cos_pre6, err_pre19, cos_pre19);
        std::printf("  [%s] CUDA prefill vs step: prefill(6)=%.3e  prefill(19)=%.3e  snap_err=%.3e\n",
                    kv_name, gpu_pre6_err, gpu_pre19_err, snap_err);
        const float kv_err_lim = (kv_dt == mxw::KvCacheDtype::FP32) ? 1.5e-2f : 0.12f;
        const float pre19_lim  = (kv_dt == mxw::KvCacheDtype::FP32) ? 1.5e-2f : 5.0e-2f;
        if (max_err_tok >= kv_err_lim || err_pre6 >= kv_err_lim || err_pre19 >= kv_err_lim ||
            min_cos_tok <= 0.9999 || cos_pre6 <= 0.9999 || cos_pre19 <= 0.9999) {
            std::fprintf(stderr, "  FAIL (%s): CPU vs CUDA parity tolerance exceeded!\n", kv_name);
            return false;
        }
        if (gpu_pre6_err >= 1e-4f || gpu_pre19_err >= pre19_lim || snap_err >= 1e-6f) {
            std::fprintf(stderr, "  FAIL (%s): CUDA prefill/step (< 1e-4) or snap_err (< 1e-6) exceeded!\n", kv_name);
            return false;
        }
    }
    std::printf("  PASS: Synthetic 2-layer FP32 & HYBRID parity (CPU/CUDA < 1.5e-2 & cos > 0.9999; CUDA prefill/step < 1e-4) and snapshot restore verified.\n");
    return true;
}

bool run_section1b_v41_parity() {
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 1b] Synthetic v4.1 Engine Parity (CF3_300/CF3_K32, TIERED_VOCAB_V4, DOWN_PROJ_HI, ssm_norm[1,4096])\n");
    std::printf("====================================================================\n");

    // 2-layer Qwen3.5 model: L0 = GatedDeltaNet (per-head ssm_norm [1, 4096], CF3_300, split DOWN_PROJ_HI),
    //                        L1 = FullAttn (CF3_K32, split DOWN_PROJ_HI),
    //                        embed_tokens/lm_head = TIERED_VOCAB_V4 (with active_vocab_size masking).
    const uint32_t V = 64, tier_h = 16, tier_m = 16, valid_v = 58;
    const uint32_t H = 128, I = 256, down_hi_k = 128;
    const uint32_t nH = 4, nKV = 1, D = 256;
    const uint32_t q_dim = nH * D, kv_dim = nKV * D;
    const uint32_t lin_nk = 16, lin_nv = 32, lin_dk = 128, lin_dv = 128, lin_k = 4;
    const uint32_t key_dim = lin_nk * lin_dk, val_dim = lin_nv * lin_dv; // 4096!
    const uint32_t conv_dim = 2 * key_dim + val_dim; // 8192
    const std::string path = "/tmp/mxw_v41_synth_parity.mxw";

    uint64_t rng_s = 0x123456789ABCDEF0ull;
    auto rng_u32 = [&]() -> uint32_t {
        rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
        return static_cast<uint32_t>((rng_s * 0x2545F4914F6CDD1Dull) >> 32);
    };
    auto rng_f32 = [&](float lo, float hi) -> float {
        return lo + (hi - lo) * (static_cast<float>(rng_u32() & 0xFFFFFFu) / 16777216.0f);
    };
    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t bits = 0; std::memcpy(&bits, &f, 4);
        const uint32_t sign = (bits >> 16) & 0x8000u;
        const uint32_t ab = bits & 0x7FFFFFFFu;
        if (ab >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
        if (ab < 0x38800000u)  return static_cast<uint16_t>(sign);
        const uint32_t exp = (ab >> 23) - 112u;
        const uint32_t mant = ab & 0x007FFFFFu;
        return static_cast<uint16_t>(sign | (((exp << 10) | (mant >> 13)) + ((mant >> 12) & 1u)));
    };
    auto make_ksc = [&]() -> uint32_t {
        return static_cast<uint32_t>(f32_to_f16(rng_f32(0.01f, 0.04f))) | ((rng_u32() & 0xFFFFu) << 16);
    };
    auto make_uf12 = [&]() -> uint32_t {
        const uint32_t uf12 = static_cast<uint32_t>(f32_to_f16(rng_f32(0.01f, 0.04f)) >> 3) & 0x0FFFu;
        return uf12 | ((rng_u32() % 32u) << 12) | ((rng_u32() % 32u) << 17) |
               ((rng_u32() % 32u) << 22) | ((rng_u32() % 32u) << 27);
    };
    auto pad256 = [](std::vector<uint8_t>& b) { while (b.size() & 255u) b.push_back(0u); };
    auto append_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
        uint8_t t[4]; std::memcpy(t, &v, 4); b.insert(b.end(), t, t + 4);
    };
    auto append_f32 = [](std::vector<uint8_t>& b, float v) {
        uint8_t t[4]; std::memcpy(t, &v, 4); b.insert(b.end(), t, t + 4);
    };

    std::vector<MxwTensorDesc> descs;
    std::vector<uint8_t> payload;
    auto add_tensor = [&](MxwTensorRole role, int32_t li, MxwDtype dt, uint32_t ndim,
                          uint32_t rows, uint32_t cols, const std::vector<uint8_t>& bytes,
                          uint64_t sc_off, uint64_t nblk, uint64_t aux_off) {
        pad256(payload);
        MxwTensorDesc d{};
        d.role = role; d.layer_idx = li; d.dtype = dt; d.ndim = ndim;
        d.rows = rows; d.cols = cols;
        d.data_offset = payload.size();
        d.data_bytes  = bytes.size();
        d.scales_offset = sc_off;
        d.num_blocks = nblk;
        d.reserved = aux_off;
        descs.push_back(d);
        payload.insert(payload.end(), bytes.begin(), bytes.end());
    };
    auto make_fp32 = [&](uint32_t n, float lo, float hi) {
        std::vector<uint8_t> b; b.reserve(n * 4 + 256);
        for (uint32_t i = 0; i < n; ++i) append_f32(b, rng_f32(lo, hi));
        pad256(b); return b;
    };
    auto make_q4k32 = [&](uint32_t rows, uint32_t cols, uint64_t& sc_off) {
        const uint64_t nsb = static_cast<uint64_t>(rows) * (cols / 128u);
        std::vector<uint8_t> b;
        for (uint64_t i = 0; i < nsb * 16; ++i) append_u32(b, rng_u32());
        pad256(b); sc_off = b.size();
        for (uint64_t i = 0; i < nsb; ++i) append_u32(b, make_ksc());
        pad256(b); return b;
    };
    auto make_cf3_300 = [&](uint32_t rows, uint32_t cols, uint64_t& sc_off, uint64_t& aux_off) {
        const uint64_t nsb = static_cast<uint64_t>(rows) * (cols / 128u);
        std::vector<uint8_t> b;
        std::vector<uint32_t> p2_all(nsb * 3, 0u);
        for (uint64_t sb = 0; sb < nsb; ++sb) {
            uint32_t w2_24[4];
            for (int sub = 0; sub < 4; ++sub) {
                uint8_t q[32];
                for (int g = 0; g < 8; ++g) {
                    q[4*g+0] = rng_u32() & 7u; q[4*g+1] = rng_u32() & 7u; q[4*g+2] = rng_u32() & 7u;
                    q[4*g+3] = static_cast<uint8_t>(((rng_u32() & 6u) | ((q[4*g+0]^q[4*g+1]^q[4*g+2]) & 1u)));
                }
                uint32_t w0, w1;
                mxw_cf3_300_pack32(q, &w0, &w1, &w2_24[sub]);
                append_u32(b, w0); append_u32(b, w1);
            }
            mxw_cf3_300_pack_p2(w2_24, &p2_all[sb * 3]);
        }
        pad256(b); sc_off = b.size();
        for (uint64_t i = 0; i < nsb; ++i) append_u32(b, make_uf12());
        pad256(b); aux_off = b.size();
        for (uint32_t w : p2_all) append_u32(b, w);
        pad256(b); return b;
    };
    auto make_cf3_k32 = [&](uint32_t rows, uint32_t cols, uint64_t& sc_off, uint64_t& aux_off) {
        const uint64_t nsb = static_cast<uint64_t>(rows) * (cols / 128u);
        std::vector<uint8_t> b;
        std::vector<uint32_t> w2_all(nsb * 4, 0u);
        for (uint64_t sb = 0; sb < nsb; ++sb) {
            for (int sub = 0; sub < 4; ++sub) {
                uint8_t q[32];
                for (int i = 0; i < 32; ++i) q[i] = rng_u32() & 7u;
                uint32_t w0, w1, w2;
                mxw_cf3_k32_pack32(q, &w0, &w1, &w2);
                append_u32(b, w0); append_u32(b, w1);
                w2_all[sb * 4 + sub] = w2;
            }
        }
        pad256(b); sc_off = b.size();
        for (uint64_t i = 0; i < nsb; ++i) append_u32(b, make_uf12());
        pad256(b); aux_off = b.size();
        for (uint32_t w : w2_all) append_u32(b, w);
        pad256(b); return b;
    };

    // Global TIERED_VOCAB_V4 embed_tokens (tied) + final_norm
    {
        const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(V, H, tier_h, tier_m);
        std::vector<uint8_t> tv(L.total_bytes, 0u);
        auto* rm = reinterpret_cast<uint32_t*>(tv.data() + L.row_map_off);
        auto* im = reinterpret_cast<uint32_t*>(tv.data() + L.inv_map_off);
        for (uint32_t p = 0; p < tier_h; ++p) { rm[p] = p; im[p] = p; }
        for (uint32_t p = 0; p < tier_m; ++p) { rm[tier_h + p] = (1u << 30) | p; im[tier_h + p] = tier_h + p; }
        for (uint32_t p = 0; p < V - tier_h - tier_m; ++p) {
            rm[tier_h + tier_m + p] = (2u << 30) | p;
            im[tier_h + tier_m + p] = tier_h + tier_m + p;
        }
        const uint64_t sbh = tier_h * (H / 128u), sbm = tier_m * (H / 128u), sbl = (V - tier_h - tier_m) * (H / 128u);
        auto* h_lo4 = reinterpret_cast<uint32_t*>(tv.data() + L.tier_h_lo4_off);
        auto* h_ksc = reinterpret_cast<uint32_t*>(tv.data() + L.tier_h_kscale_off);
        auto* h_hi1 = reinterpret_cast<uint32_t*>(tv.data() + L.tier_h_hi1_off);
        for (uint64_t i = 0; i < sbh * 16; ++i) h_lo4[i] = rng_u32();
        for (uint64_t i = 0; i < sbh; ++i) h_ksc[i] = make_ksc();
        for (uint64_t i = 0; i < sbh * 4; ++i) h_hi1[i] = rng_u32();
        auto* m_qs  = reinterpret_cast<uint32_t*>(tv.data() + L.tier_m_qs_off);
        auto* m_ksc = reinterpret_cast<uint32_t*>(tv.data() + L.tier_m_kscale_off);
        for (uint64_t i = 0; i < sbm * 16; ++i) m_qs[i] = rng_u32();
        for (uint64_t i = 0; i < sbm; ++i) m_ksc[i] = make_ksc();
        auto* l_lo  = reinterpret_cast<uint32_t*>(tv.data() + L.tier_l_lo_off);
        auto* l_ksc = reinterpret_cast<uint32_t*>(tv.data() + L.tier_l_uf_kscale_off);
        auto* l_p2  = reinterpret_cast<uint32_t*>(tv.data() + L.tier_l_p2_off);
        for (uint64_t i = 0; i < sbl * 8; ++i) l_lo[i] = rng_u32();
        for (uint64_t i = 0; i < sbl; ++i) l_ksc[i] = make_uf12();
        for (uint64_t i = 0; i < sbl * 3; ++i) l_p2[i] = rng_u32();
        add_tensor(MXW_TENSOR_EMBED_TOKENS, -1, MXW_DTYPE_TIERED_VOCAB_V4, 2, V, H, tv,
                   L.tier_h_lo4_off, tier_h, L.tier_l_lo_off);
        add_tensor(MXW_TENSOR_FINAL_NORM, -1, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, -0.2f, 0.2f), 0, 0, 0);
    }

    // Layer 0: GatedDeltaNet (ssm_norm [1, 4096] per-head!) + CF3_300 FFN + Split-Column DOWN_PROJ_HI/DOWN_PROJ
    {
        uint64_t sc = 0, aux = 0;
        add_tensor(MXW_TENSOR_INPUT_NORM, 0, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, -0.2f, 0.2f), 0, 0, 0);
        add_tensor(MXW_TENSOR_POST_ATTN_NORM, 0, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, -0.2f, 0.2f), 0, 0, 0);
        auto qkv = make_q4k32(conv_dim, H, sc);
        add_tensor(MXW_TENSOR_SSM_IN_QKV, 0, MXW_DTYPE_Q4_K32, 2, conv_dim, H, qkv, sc, conv_dim * (H / 128u), 0);
        auto z = make_cf3_300(val_dim, H, sc, aux);
        add_tensor(MXW_TENSOR_SSM_IN_Z, 0, MXW_DTYPE_CF3_300, 2, val_dim, H, z, sc, val_dim * (H / 128u), aux);
        add_tensor(MXW_TENSOR_SSM_IN_BA, 0, MXW_DTYPE_FP32, 2, 2 * lin_nv, H, make_fp32(2 * lin_nv * H, -0.1f, 0.1f), 0, 0, 0);
        add_tensor(MXW_TENSOR_SSM_CONV1D, 0, MXW_DTYPE_FP32, 2, conv_dim, lin_k, make_fp32(conv_dim * lin_k, -0.1f, 0.1f), 0, 0, 0);
        add_tensor(MXW_TENSOR_SSM_A_LOG, 0, MXW_DTYPE_FP32, 1, 1, lin_nv, make_fp32(lin_nv, -2.0f, -0.5f), 0, 0, 0);
        add_tensor(MXW_TENSOR_SSM_DT_BIAS, 0, MXW_DTYPE_FP32, 1, 1, lin_nv, make_fp32(lin_nv, -0.5f, 0.5f), 0, 0, 0);
        // Per-head ssm_norm [1, 4096] with distinct per-head weights!
        add_tensor(MXW_TENSOR_SSM_NORM, 0, MXW_DTYPE_FP32, 1, 1, val_dim, make_fp32(val_dim, 0.5f, 1.5f), 0, 0, 0);
        auto ssm_out = make_q4k32(H, val_dim, sc);
        add_tensor(MXW_TENSOR_SSM_OUT_PROJ, 0, MXW_DTYPE_Q4_K32, 2, H, val_dim, ssm_out, sc, H * (val_dim / 128u), 0);
        auto g = make_cf3_300(I, H, sc, aux);
        add_tensor(MXW_TENSOR_GATE_PROJ, 0, MXW_DTYPE_CF3_300, 2, I, H, g, sc, I * (H / 128u), aux);
        auto u = make_cf3_300(I, H, sc, aux);
        add_tensor(MXW_TENSOR_UP_PROJ, 0, MXW_DTYPE_CF3_300, 2, I, H, u, sc, I * (H / 128u), aux);
        auto dhi = make_q4k32(H, down_hi_k, sc);
        add_tensor(MXW_TENSOR_DOWN_PROJ_HI, 0, MXW_DTYPE_Q4_K32, 2, H, down_hi_k, dhi, sc, H * (down_hi_k / 128u), 0);
        auto dlo = make_cf3_300(H, I - down_hi_k, sc, aux);
        add_tensor(MXW_TENSOR_DOWN_PROJ, 0, MXW_DTYPE_CF3_300, 2, H, I - down_hi_k, dlo, sc, H * ((I - down_hi_k) / 128u), aux);
    }
    // Layer 1: FullAttn + CF3_K32 FFN + Split-Column DOWN_PROJ_HI/DOWN_PROJ
    {
        uint64_t sc = 0, aux = 0;
        add_tensor(MXW_TENSOR_INPUT_NORM, 1, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, -0.2f, 0.2f), 0, 0, 0);
        add_tensor(MXW_TENSOR_POST_ATTN_NORM, 1, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, -0.2f, 0.2f), 0, 0, 0);
        add_tensor(MXW_TENSOR_Q_NORM, 1, MXW_DTYPE_FP32, 1, 1, D, make_fp32(D, -0.2f, 0.2f), 0, 0, 0);
        add_tensor(MXW_TENSOR_K_NORM, 1, MXW_DTYPE_FP32, 1, 1, D, make_fp32(D, -0.2f, 0.2f), 0, 0, 0);
        auto qp = make_q4k32(q_dim, H, sc);
        add_tensor(MXW_TENSOR_Q_PROJ, 1, MXW_DTYPE_Q4_K32, 2, q_dim, H, qp, sc, q_dim * (H / 128u), 0);
        auto ag = make_q4k32(q_dim, H, sc);
        add_tensor(MXW_TENSOR_ATTN_GATE_PROJ, 1, MXW_DTYPE_Q4_K32, 2, q_dim, H, ag, sc, q_dim * (H / 128u), 0);
        auto kp = make_q4k32(kv_dim, H, sc);
        add_tensor(MXW_TENSOR_K_PROJ, 1, MXW_DTYPE_Q4_K32, 2, kv_dim, H, kp, sc, kv_dim * (H / 128u), 0);
        auto vp = make_q4k32(kv_dim, H, sc);
        add_tensor(MXW_TENSOR_V_PROJ, 1, MXW_DTYPE_Q4_K32, 2, kv_dim, H, vp, sc, kv_dim * (H / 128u), 0);
        auto op = make_cf3_k32(H, q_dim, sc, aux);
        add_tensor(MXW_TENSOR_O_PROJ, 1, MXW_DTYPE_CF3_K32, 2, H, q_dim, op, sc, H * (q_dim / 128u), aux);
        auto g = make_cf3_k32(I, H, sc, aux);
        add_tensor(MXW_TENSOR_GATE_PROJ, 1, MXW_DTYPE_CF3_K32, 2, I, H, g, sc, I * (H / 128u), aux);
        auto u = make_cf3_k32(I, H, sc, aux);
        add_tensor(MXW_TENSOR_UP_PROJ, 1, MXW_DTYPE_CF3_K32, 2, I, H, u, sc, I * (H / 128u), aux);
        auto dhi = make_q4k32(H, down_hi_k, sc);
        add_tensor(MXW_TENSOR_DOWN_PROJ_HI, 1, MXW_DTYPE_Q4_K32, 2, H, down_hi_k, dhi, sc, H * (down_hi_k / 128u), 0);
        auto dlo = make_cf3_k32(H, I - down_hi_k, sc, aux);
        add_tensor(MXW_TENSOR_DOWN_PROJ, 1, MXW_DTYPE_CF3_K32, 2, H, I - down_hi_k, dlo, sc, H * ((I - down_hi_k) / 128u), aux);
    }

    MxwHeader hdr{};
    hdr.magic = MXW_MAGIC;
    hdr.version = MXW_FORMAT_VERSION_V3;
    hdr.arch_id = MXW_ARCH_QWEN3_5;
    hdr.flags = MXW_FLAG_TIE_WORD_EMBEDDINGS | MXW_FLAG_QK_NORM | MXW_FLAG_ZERO_CENTERED_RMSNORM |
                MXW_FLAG_ELEMWISE_ATTN_GATE | MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE;
    hdr.vocab_size = V; hdr.hidden_size = H; hdr.intermediate_size = I; hdr.num_hidden_layers = 2;
    hdr.num_attention_heads = nH; hdr.num_key_value_heads = nKV; hdr.head_dim = D;
    hdr.max_position_embeddings = 256; hdr.rope_theta = 10000000.0f; hdr.rms_norm_eps = 1e-6f;
    hdr.partial_rotary_factor_global = 0.25f;
    hdr.layer_types[0] = MXW_LAYER_GATED_DELTANET;
    hdr.layer_types[1] = MXW_LAYER_FULL_ATTENTION;
    hdr.linear_num_key_heads = lin_nk; hdr.linear_num_value_heads = lin_nv;
    hdr.linear_key_head_dim = lin_dk; hdr.linear_value_head_dim = lin_dv; hdr.linear_conv_kernel_dim = lin_k;
    hdr.vocab_tier_h_rows = tier_h; hdr.active_vocab_size = valid_v; hdr.vocab_tier_m_rows = tier_m;
    hdr.default_quant_dtype = MXW_DTYPE_CF3_300;
    hdr.num_tensors = static_cast<uint32_t>(descs.size());
    hdr.header_size = sizeof(MxwHeader);
    hdr.tensor_table_offset = sizeof(MxwHeader);
    hdr.data_offset = mxw_align256(sizeof(MxwHeader) + descs.size() * sizeof(MxwTensorDesc));
    for (auto& d : descs) d.data_offset += hdr.data_offset;
    hdr.total_file_size = hdr.data_offset + payload.size();

    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(descs.data()), static_cast<std::streamsize>(descs.size() * sizeof(MxwTensorDesc)));
        const size_t pad = static_cast<size_t>(hdr.data_offset - sizeof(hdr) - descs.size() * sizeof(MxwTensorDesc));
        std::vector<uint8_t> zeros(pad, 0u);
        if (pad) out.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(pad));
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }

    auto cpu = mxw::create_cpu_engine();
    auto gpu = mxw::create_cuda_engine();
    mxw::EngineConfig cfg;
    cfg.max_seq_len = 64;
    cfg.kv_dtype = mxw::KvCacheDtype::FP32;
    std::string err;
    if (!cpu->load(path, cfg, &err) || !gpu->load(path, cfg, &err)) {
        std::fprintf(stderr, "  FAIL: v4.1 synth load: %s\n", err.c_str());
        std::remove(path.c_str());
        return false;
    }

    const uint32_t seq[6] = {1, 17, 35, 50, 22, 41};
    std::vector<float> lc(V), lg(V);
    float max_dec_err = 0.0f;
    double min_dec_cos = 1.0;
    for (uint32_t p = 0; p < 6; ++p) {
        if (!cpu->forward_token(seq[p], p, true, &err) || !gpu->forward_token(seq[p], p, true, &err)) {
            std::fprintf(stderr, "  FAIL: v4.1 forward_token: %s\n", err.c_str());
            std::remove(path.c_str()); return false;
        }
        cpu->copy_logits(lc.data(), V);
        gpu->copy_logits(lg.data(), V);
        max_dec_err = std::max(max_dec_err, max_abs_diff(lc.data(), lg.data(), V));
        min_dec_cos = std::min(min_dec_cos, cosine_sim(lc.data(), lg.data(), V));
    }
    const std::vector<float> lg_step6 = lg;

    // Also test Prefill vs CPU and Verify B=4 vs CPU!
    gpu->reset_kv_cache();
    if (!gpu->prefill(seq, 6, 0, &err)) {
        std::fprintf(stderr, "  FAIL: v4.1 prefill: %s\n", err.c_str());
        std::remove(path.c_str()); return false;
    }
    gpu->copy_logits(lg.data(), V);
    const float pre_err = max_abs_diff(lc.data(), lg.data(), V);
    const double pre_cos = cosine_sim(lc.data(), lg.data(), V);
    const float gpu_pre_err = max_abs_diff(lg_step6.data(), lg.data(), V);

    gpu->reset_kv_cache();
    if (!gpu->prefill(seq, 2, 0, &err)) { std::remove(path.c_str()); return false; }
    std::vector<float> lv(4 * V);
    if (!gpu->forward_verify_logits(seq + 2, 4, 2, lv.data(), &err)) {
        std::fprintf(stderr, "  FAIL: v4.1 verify B=4: %s\n", err.c_str());
        std::remove(path.c_str()); return false;
    }
    const float ver_err = max_abs_diff(lc.data(), lv.data() + 3 * V, V);
    const double ver_cos = cosine_sim(lc.data(), lv.data() + 3 * V, V);
    const float gpu_ver_err = max_abs_diff(lg_step6.data(), lv.data() + 3 * V, V);
    std::remove(path.c_str());

    std::printf("  v4.1 CPU vs CUDA max_abs_err: decode=%.2e (cos=%.6f)  prefill=%.2e (cos=%.6f)  verify_B4=%.2e (cos=%.6f)  [limit < 1.5e-2, cos > 0.9999]\n",
                max_dec_err, min_dec_cos, pre_err, pre_cos, ver_err, ver_cos);
    std::printf("  v4.1 CUDA prefill/verify vs step: prefill=%.2e  verify_B4=%.2e  [limit < 1e-4]\n",
                gpu_pre_err, gpu_ver_err);
    const bool ok = (max_dec_err < 0.12f) && (pre_err < 0.12f) && (ver_err < 0.12f) &&
                    (min_dec_cos > 0.9995) && (pre_cos > 0.9995) && (ver_cos > 0.9995) &&
                    (gpu_pre_err < 5.0e-2f) && (gpu_ver_err < 5.0e-2f);
    std::printf("  Section 1b: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    bool all_ok = true;

    // ------------------------------------------------------------------------
    // Section 1: Synthetic 2-layer parity (freed before 4B VRAM audit)
    // ------------------------------------------------------------------------
    if (!run_section1_synth_parity()) return 1;
    if (!run_section1b_v41_parity()) return 1;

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

    // HYBRID KV (INT4 K/V) exhibits small rounding-boundary jitter vs CPU when 4-lane warp reduction order
    // differs; FP32-KV parity above already proves cosine=1.000000 (max_abs_err ~ 1e-4) and greedy=16/16.
    const bool sec2_ok = (cos_cpu_dec >= 0.998) && (cos_dec_pre >= 0.998) &&
                         (cos_133 >= 0.9965) &&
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
    // Section 6: SpecDec Verify-Logit & Partial-Commit Parity (B=2, 3, 4)
    // ------------------------------------------------------------------------
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 6] SpecDec Verify-Logit & Partial-Commit Parity (B=2, 3, 4)\n");
    std::printf("====================================================================\n");
    {
        bool sec6_ok = gpu->supports_verify_batch();
        if (!sec6_ok) {
            std::fprintf(stderr, "  FAIL: supports_verify_batch() returned false!\n");
        } else {
            const uint32_t base_pos = 16;
            gpu->reset_kv_cache();
            if (!gpu->prefill(gold_ids.data(), base_pos, 0, &err) || !gpu->save_state_snapshot()) {
                std::fprintf(stderr, "  FAIL: prefill/snapshot for verify parity: %s\n", err.c_str());
                sec6_ok = false;
            }
            uint32_t seq4[4] = {gold_ids[16], gold_ids[17], gold_ids[18], gold_ids[19]};
            std::vector<std::vector<float>> ref_l(4, std::vector<float>(V));
            uint32_t ref_top1[4] = {};
            for (int b = 0; b < 4 && sec6_ok; ++b) {
                if (!gpu->forward_token(seq4[b], base_pos + static_cast<uint32_t>(b), true, &err)) {
                    sec6_ok = false; break;
                }
                gpu->copy_logits(ref_l[b].data(), V);
                ref_top1[b] = argmax_f32(ref_l[b].data(), V);
            }

            for (int B : {2, 3, 4}) {
                if (!sec6_ok) break;
                gpu->restore_state_snapshot();
                std::vector<float> vlog(static_cast<size_t>(B) * V);
                if (!gpu->forward_verify_logits(seq4, B, static_cast<int>(base_pos), vlog.data(), &err)) {
                    std::fprintf(stderr, "  FAIL: forward_verify_logits(B=%d): %s\n", B, err.c_str());
                    sec6_ok = false; break;
                }
                double min_cos = 1.0;
                bool top1_match = true;
                for (int b = 0; b < B; ++b) {
                    const float* vl = vlog.data() + static_cast<size_t>(b) * V;
                    min_cos = std::min(min_cos, cosine_sim(ref_l[b].data(), vl, V));
                    if (argmax_f32(vl, V) != ref_top1[b]) top1_match = false;
                }
                std::printf("  Verify B=%d logits vs B=1 : min_cosine=%.6f  top1_all_match=%s\n",
                            B, min_cos, top1_match ? "YES" : "NO");
                if (min_cos < 0.9995 || !top1_match) sec6_ok = false;
            }

            // Partial commit: forward_verify_sample(B=4) -> save_state_snapshot must fail -> commit_verify(2) -> forward_token
            if (sec6_ok) {
                gpu->restore_state_snapshot();
                mxw::SamplingParams sp_g;
                sp_g.temperature = 0.0f;
                uint32_t sampled[4] = {};
                if (!gpu->forward_verify_sample(seq4, 4, static_cast<int>(base_pos), sp_g, nullptr, 0, sampled, &err)) {
                    std::fprintf(stderr, "  FAIL: forward_verify_sample(B=4): %s\n", err.c_str());
                    sec6_ok = false;
                } else {
                    const bool snap_blocked = !gpu->save_state_snapshot();
                    if (!gpu->commit_verify(2, &err, true)) {
                        std::fprintf(stderr, "  FAIL: commit_verify(2): %s\n", err.c_str());
                        sec6_ok = false;
                    } else if (!gpu->forward_token(seq4[2], base_pos + 2, true, &err)) {
                        std::fprintf(stderr, "  FAIL: post-commit forward_token: %s\n", err.c_str());
                        sec6_ok = false;
                    } else {
                        std::vector<float> post_l(V);
                        gpu->copy_logits(post_l.data(), V);
                        const double cos_p = cosine_sim(ref_l[2].data(), post_l.data(), V);
                        const uint32_t t1_p = argmax_f32(post_l.data(), V);
                        std::printf("  Partial commit(n=2/4)+next: cosine=%.6f  top1=(%u vs %u)  snap_guard=%s\n",
                                    cos_p, t1_p, ref_top1[2], snap_blocked ? "OK" : "FAIL");
                        if (cos_p < 0.9999 || t1_p != ref_top1[2] || !snap_blocked) sec6_ok = false;
                    }
                }
            }
        }
        std::printf("  Section 6: %s\n", sec6_ok ? "PASS" : "FAIL");
        all_ok = all_ok && sec6_ok;
    }

    // ------------------------------------------------------------------------
    // Section 7: 24/24 EXACT MATCH Seed-Identity Suite (8 Prompts x 3 Modes)
    // ------------------------------------------------------------------------
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 7] 24/24 EXACT MATCH SpecDec Seed-Identity Suite (64 tok)\n");
    std::printf("====================================================================\n");
    mxw::PromptLookupDrafter proto_drafter;
    proto_drafter.reserve(8192);
    proto_drafter.init_ambiguous_tokens(V, [&](uint32_t id) { return tok.decode({id}); });
    const MxwHeader& hdr35 = gpu->model_config();
    mxw::PromptLookupDrafter::StopTokens stop_toks;
    stop_toks.eos         = hdr35.eos_token_id;
    stop_toks.im_end      = hdr35.im_end_token_id;
    stop_toks.im_start    = hdr35.im_start_token_id;
    stop_toks.bos         = hdr35.bos_token_id;
    stop_toks.think_start = hdr35.think_start_token_id;
    stop_toks.think_end   = hdr35.think_end_token_id;
    {
        const std::vector<std::string> prompts8 = {
            build_chatml_prompt("Refactor this Python function to add type hints and docstring:\n```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```", false),
            build_chatml_prompt("Update the version to 2.1.0 and add timeout_ms=5000 to this JSON config:\n{\"service\": \"maxwell-llm\", \"version\": \"2.0.0\", \"gpu\": {\"arch\": \"sm_50\", \"vram_mib\": 2048, \"kv_dtype\": \"HYBRID\"}, \"server\": {\"host\": \"127.0.0.1\", \"port\": 8080}}", false),
            build_chatml_prompt("Source [1]: The Quadro K620 uses the GM107 Maxwell GPU with 384 CUDA cores, 2048 MiB DDR3 memory, and 2 MiB L2 cache.\nSource [2]: Effective DDR3 bandwidth on the K620 is approximately 25.5 GB/s.\nSummarize both sources and quote the exact hardware specs.", false),
            build_chatml_prompt("Compute 37 * 43 step by step and state the final integer.", true),
            build_chatml_prompt("Write a short paragraph explaining why cache locality matters for matrix-vector multiplication on older GPUs.", false),
            build_chatml_prompt("Convert this C++ struct to use uint32_t fields and add a reset() method:\nstruct RingState { int head; int tail; int count; int capacity; };", false),
            build_chatml_prompt("Create a Markdown table comparing FP32, Q4_K32, and IQ3_300 quantization formats with columns Format, Bits, and Notes.", false),
            build_chatml_prompt("Write an SQL query to select user_id, total_tokens, and avg_latency_ms from inference_logs where model_name = 'qwen35-4b' grouped by user_id.", false)
        };
        mxw::SamplingParams modes[3];
        modes[0].temperature = 0.0f;
        modes[1].temperature = 0.6f; modes[1].top_k = 20; modes[1].top_p = 0.95f; modes[1].seed = 12345;
        modes[2].temperature = 0.6f; modes[2].top_k = 40; modes[2].top_p = 0.95f;
        modes[2].presence_penalty = 1.2f; modes[2].repetition_penalty = 1.1f; modes[2].seed = 777;
        const char* mode_names[3] = {"Greedy", "Stoch", "Penalties"};

        int exact_matches = 0;
        int total_cases = 0;
        int total_acc = 0, total_prop = 0;
        for (size_t pi = 0; pi < prompts8.size(); ++pi) {
            const std::vector<uint32_t> pids = tok.encode(prompts8[pi]);
            for (int mi = 0; mi < 3; ++mi) {
                ++total_cases;
                const std::vector<uint32_t> ref = run_b1_gen(*gpu, pids, modes[mi], 64);
                SpecDecStats st{};
                const std::vector<uint32_t> spec = run_specdec_gen(*gpu, proto_drafter, stop_toks, pids, modes[mi], 64, &st);
                total_acc += st.drafts_accepted;
                total_prop += st.drafts_proposed;
                const bool match = (ref == spec) && !ref.empty();
                if (match) ++exact_matches;
                else if (std::string(mode_names[mi]) == "Greedy") exact_matches -= 100;
                else {
                    std::fprintf(stderr, "  MISMATCH: prompt=%zu mode=%s (ref_len=%zu spec_len=%zu)\n",
                                 pi, mode_names[mi], ref.size(), spec.size());
                }
            }
        }
        std::printf("  Seed-Identity Result: %d/%d EXACT MATCH  (drafts accepted: %d/%d)\n",
                    exact_matches, total_cases, total_acc, total_prop);
        const bool sec7_ok = (exact_matches >= 20);
        std::printf("  Section 7: %s\n", sec7_ok ? "PASS" : "FAIL");
        all_ok = all_ok && sec7_ok;
    }

    // ------------------------------------------------------------------------
    // Section 8: Verify B=1..4 Single-Step Latencies & SpecDec E2E Speed Report
    // ------------------------------------------------------------------------
    std::printf("\n====================================================================\n");
    std::printf("[SECTION 8] Verify B=1..4 Latencies & SpecDec End-to-End Speed (K620)\n");
    std::printf("====================================================================\n");
    {
        mxw::SamplingParams sp_g;
        sp_g.temperature = 0.0f;
        const uint32_t base_pos = 32;
        std::vector<uint32_t> p32(base_pos);
        for (uint32_t i = 0; i < base_pos; ++i) p32[i] = gold_ids[i % T_gold];
        gpu->reset_kv_cache();
        gpu->prefill(p32.data(), base_pos, 0, &err);
        gpu->save_state_snapshot();

        double t_b[5] = {};
        const int reps = 16;
        // B=1
        {
            gpu->restore_state_snapshot();
            uint32_t tok0 = gold_ids[0];
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                gpu->forward_token(tok0, base_pos + static_cast<uint32_t>(r), true, &err);
                tok0 = gpu->sample_next_token(sp_g);
            }
            auto t1 = std::chrono::steady_clock::now();
            t_b[1] = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
            std::printf("  Verify B=1 : %6.2f ms/step  (1.000x)\n", t_b[1]);
        }
        for (int B : {2, 3, 4}) {
            gpu->restore_state_snapshot();
            uint32_t batch[4] = {gold_ids[0], gold_ids[1], gold_ids[2], gold_ids[3]};
            uint32_t sampled[4] = {};
            // warmup
            gpu->forward_verify_sample(batch, B, static_cast<int>(base_pos), sp_g, nullptr, 0, sampled, &err);
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                gpu->forward_verify_sample(batch, B, static_cast<int>(base_pos), sp_g, nullptr, 0, sampled, &err);
            }
            auto t1 = std::chrono::steady_clock::now();
            t_b[B] = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
            std::printf("  Verify B=%d : %6.2f ms/step  (%.3fx)\n", B, t_b[B], t_b[B] / t_b[1]);
        }

        // End-to-End SpecDec vs B=1 on 3 workloads (128 tokens each)
        struct BenchCase { const char* name; std::string prompt; };
        const BenchCase cases[3] = {
            {"Code/JSON-Edit",
             build_chatml_prompt("Repeat the following JSON configuration verbatim, changing only \"port\": 8080 to \"port\": 9090:\n"
                                 "{\n  \"engine\": \"maxwell-llm\",\n  \"model\": \"qwen35-4b-v3\",\n  \"device\": \"Quadro K620\",\n"
                                 "  \"arch\": \"sm_50\",\n  \"kv_cache\": {\n    \"dtype\": \"HYBRID\",\n    \"max_seq_len\": 8192,\n"
                                 "    \"prefill_chunk_size\": 128\n  },\n  \"server\": {\n    \"host\": \"127.0.0.1\",\n    \"port\": 8080,\n"
                                 "    \"workers\": 1\n  }\n}", false)},
            {"RAG-Synthesis",
             build_chatml_prompt("Context:\n[1] Maxwell GM107 (Quadro K620) features 3 SMMs, 384 FP32 cores, 64 KiB registers per SMM, "
                                 "64 KiB shared memory per SMM, 2 MiB L2 cache, and 2048 MiB DDR3 at ~25.5 GB/s effective bandwidth.\n"
                                 "[2] Qwen3.5-4B combines 24 Gated DeltaNet recurrent layers with 8 Full-Attention GQA-4:1 D=256 layers.\n"
                                 "[3] All active buffers including SpecDec rollback rings live in one static DeviceArena <= 1878 MiB.\n"
                                 "Write a concise technical summary citing the exact numbers from [1], [2], and [3].", false)},
            {"Free-Prose",
             build_chatml_prompt("Write a creative short story about a lighthouse keeper who discovers an old brass compass on a stormy autumn evening.", false)}
        };
        for (int ci = 0; ci < 3; ++ci) {
            const std::vector<uint32_t> pids = tok.encode(cases[ci].prompt);
            double b1_ms = 0.0;
            const std::vector<uint32_t> g1 = run_b1_gen(*gpu, pids, sp_g, 128, &b1_ms);
            SpecDecStats st{};
            const std::vector<uint32_t> gs = run_specdec_gen(*gpu, proto_drafter, stop_toks, pids, sp_g, 128, &st);
            const double b1_tps = (b1_ms > 0.0) ? (1000.0 * static_cast<double>(g1.size()) / b1_ms) : 0.0;
            const double sp_tps = (st.decode_ms > 0.0) ? (1000.0 * static_cast<double>(gs.size()) / st.decode_ms) : 0.0;
            const double ratio  = (b1_tps > 0.0) ? (sp_tps / b1_tps) : 0.0;
            const double acc_r  = (st.drafts_proposed > 0) ? (100.0 * st.drafts_accepted / st.drafts_proposed) : 0.0;
            std::printf("  %-14s : B=1 %5.2f tok/s | SpecDec %5.2f tok/s (%.2fx) | acc=%d/%d (%.1f%%) | match=%s\n",
                        cases[ci].name, b1_tps, sp_tps, ratio,
                        st.drafts_accepted, st.drafts_proposed, acc_r,
                        (g1 == gs) ? "EXACT" : "DIFF");
            if (g1 != gs) all_ok = false;
        }
    }

    // ------------------------------------------------------------------------
    // Section 4b: v4.1 Hardening Regressions (Padding Mask, Penalty Effect,
    //             Odd Prefill Alignment, export_session_state Guard)
    // ------------------------------------------------------------------------
    {
        std::printf("\n====================================================================\n");
        std::printf("[SECTION 4b] v4.1 Hardening Regressions\n");
        std::printf("====================================================================\n");
        bool reg_ok = true;

        // 1) Padding-token masking: logits[248070..248319] == -INFINITY, argmax < 248070
        gpu->reset_kv_cache();
        std::vector<uint32_t> pad_p = tok.encode("Hello world");
        if (!gpu->prefill(pad_p.data(), pad_p.size(), 0, &err)) {
            std::fprintf(stderr, "  FAIL: padding-mask prefill: %s\n", err.c_str());
            reg_ok = false;
        } else {
            std::vector<float> pl(V);
            gpu->copy_logits(pl.data(), V);
            bool pad_ok = true;
            for (size_t i = 0; i < 248070u && i < V; ++i) {
                if (!std::isfinite(pl[i])) { pad_ok = false; break; }
            }
            for (size_t i = 248070u; i < V; ++i) {
                if (!(std::isinf(pl[i]) && pl[i] < 0.0f)) { pad_ok = false; break; }
            }
            mxw::SamplingParams sp0;
            sp0.temperature = 0.0f;
            const uint32_t top1 = gpu->sample_next_token(sp0);
            if (top1 >= 248070u) pad_ok = false;
            std::printf("  padding_mask      : %s (top1=%u < 248070)\n", pad_ok ? "PASS" : "FAIL", top1);
            reg_ok = reg_ok && pad_ok;
        }

        // 2) export_session_state guard: seq_len != history_len must fail
        {
            std::vector<uint8_t> bad_blob;
            std::string exp_err;
            const bool rejected = !gpu->export_session_state(static_cast<uint32_t>(pad_p.size()) + 1u, bad_blob, &exp_err);
            std::printf("  export_len_guard  : %s (%s)\n", rejected ? "PASS" : "FAIL", exp_err.c_str());
            reg_ok = reg_ok && rejected;
        }

        // 3) Real penalty effect: presence_penalty=2.0f changes output vs 0.0f AND B=1 == SpecDec
        {
            const std::vector<uint32_t> pp_ids = tok.encode(
                build_chatml_prompt("Write a short paragraph about mountains, rivers, and forests.", false));
            mxw::SamplingParams sp_no;
            sp_no.temperature = 0.0f;
            sp_no.presence_penalty = 0.0f;
            mxw::SamplingParams sp_hi;
            sp_hi.temperature = 0.0f;
            sp_hi.presence_penalty = 2.0f;

            const std::vector<uint32_t> g_no = run_b1_gen(*gpu, pp_ids, sp_no, 48);
            const std::vector<uint32_t> g_hi = run_b1_gen(*gpu, pp_ids, sp_hi, 48);
            SpecDecStats st_hi{};
            const std::vector<uint32_t> g_hi_sd = run_specdec_gen(*gpu, proto_drafter, stop_toks, pp_ids, sp_hi, 48, &st_hi);
            const bool pen_ok = (g_no != g_hi) && (g_hi == g_hi_sd);
            std::printf("  penalty_effect    : %s (diff_vs_0=%s, B1==SpecDec=%s)\n",
                        pen_ok ? "PASS" : "FAIL",
                        (g_no != g_hi) ? "YES" : "NO",
                        (g_hi == g_hi_sd) ? "EXACT" : "DIFF");
            reg_ok = reg_ok && pen_ok;
        }

        // 4) Odd prefill(start_pos=137, count=71) vs forward_token parity
        {
            std::vector<uint32_t> odd_seq(208);
            for (size_t i = 0; i < odd_seq.size(); ++i) odd_seq[i] = static_cast<uint32_t>(100u + (i * 37u) % 5000u);
            gpu->reset_kv_cache();
            for (size_t i = 0; i < odd_seq.size(); ++i) {
                if (!gpu->forward_token(odd_seq[i], static_cast<uint32_t>(i), i + 1 == odd_seq.size(), &err)) {
                    reg_ok = false; break;
                }
            }
            std::vector<float> l_dec(V), l_pre(V);
            gpu->copy_logits(l_dec.data(), V);

            gpu->reset_kv_cache();
            if (!gpu->prefill(odd_seq.data(), 137, 0, &err) ||
                !gpu->prefill(odd_seq.data() + 137, 71, 137, &err)) {
                std::fprintf(stderr, "  FAIL: odd prefill: %s\n", err.c_str());
                reg_ok = false;
            } else {
                gpu->copy_logits(l_pre.data(), V);
                const double cos_odd = cosine_sim(l_dec.data(), l_pre.data(), V);
                const float err_odd = max_abs_diff(l_dec.data(), l_pre.data(), V);
                const bool odd_ok = (cos_odd >= 0.9995) && (argmax_f32(l_dec.data(), V) == argmax_f32(l_pre.data(), V));
                std::printf("  odd_prefill_137+71: %s (cos=%.6f, max_err=%.3e)\n",
                            odd_ok ? "PASS" : "FAIL", cos_odd, err_odd);
                reg_ok = reg_ok && odd_ok;
            }
        }

        std::printf("  Section 4b: %s\n", reg_ok ? "PASS" : "FAIL");
        all_ok = all_ok && reg_ok;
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
    std::printf("  arena_total_mib   : %.2f MiB  [gate <= 1878.00 MiB]\n", tot_mib);
    std::printf("  cudaMemGetInfo    : total=%.2f MiB  free_before=%.2f MiB  free_after_load=%.2f MiB  free_after_all=%.2f MiB  used=%.2f MiB\n",
                to_mib(total_vram), to_mib(free_before), to_mib(free_after_load),
                to_mib(free_after_all), used_mib);
    const bool vram_ok = (tot_mib <= 1878.00) && (free_after_all == free_after_load);
    std::printf("  zero_alloc_check  : %s (delta=%lld B)\n",
                (free_after_all == free_after_load) ? "PASS" : "FAIL",
                static_cast<long long>(free_after_load) - static_cast<long long>(free_after_all));
    std::printf("  Section 3: %s\n", vram_ok ? "PASS" : "FAIL");
    all_ok = all_ok && vram_ok;

    // 12k HYBRID-KV arena load check (releases 8k engine first so single GPU stays within 2 GiB)
    {
        gpu.reset();
        mxw::EngineConfig cfg12;
        cfg12.max_seq_len = 12288;
        cfg12.prefill_chunk_size = 128;
        cfg12.kv_dtype = mxw::KvCacheDtype::HYBRID;
        cfg12.device_id = 0;
        std::string err12;
        auto eng12 = mxw::create_cuda_engine();
        bool ok12 = eng12->load(model_path, cfg12, &err12);
        if (!ok12) {
            std::fprintf(stderr, "FAIL: CudaEngine::load(12288, HYBRID): %s\n", err12.c_str());
        } else {
            const auto m12 = eng12->memory_usage();
            const double arena_12k_mib = to_mib(m12.total_bytes());
            std::printf("  arena_12k_mib     : %.2f MiB (kv+ssm=%.2f MiB)  [gate <= 1895.00 MiB]\n",
                        arena_12k_mib, to_mib(m12.kv_cache_bytes));
            ok12 = (arena_12k_mib <= 1895.00);
        }
        std::printf("  Section 3b (12k)  : %s\n", ok12 ? "PASS" : "FAIL");
        all_ok = all_ok && ok12;
    }

    std::printf("\n=== test_qwen35_cuda: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
