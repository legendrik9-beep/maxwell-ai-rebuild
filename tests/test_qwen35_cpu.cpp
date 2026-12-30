#include "engine.h"
#include "mxw_format.h"
#include "mxw_loader.h"
#include "tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace mxw {
void cpu_engine_set_tap_callback(InferenceEngine* eng,
                                 void (*cb)(int32_t layer_idx,
                                            uint32_t pos,
                                            const float* hidden,
                                            uint32_t hidden_size,
                                            void* user_data),
                                 void* user_data);
}

namespace {

constexpr uint32_t kGoldenMagicV2 = 0x32444C47u;

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? (dot / den) : 0.0;
}

uint16_t f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_bits < 0x38800000u) return static_cast<uint16_t>(sign);
    const uint32_t exp = (abs_bits >> 23) - 112u;
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    return static_cast<uint16_t>(sign | (((exp << 10) | (mant >> 13)) + ((mant >> 12) & 1u)));
}

/* ============================================================================
 * Test 1: Tokenizer 100% parity against Python tokenizer.json BPE (14 strings)
 * ============================================================================ */
bool test_tokenizer_parity() {
    std::cout << "\n[TEST 1] Qwen3.5-4B Tokenizer Parity (C++ vs Python tokenizer.json)\n";
    mxw::Tokenizer tok;
    std::string err;
    if (!tok.load("artifacts/qwen3.5-4b", &err)) {
        std::cerr << "  FAIL: Tokenizer::load: " << err << "\n";
        return false;
    }
    std::cout << "  vocab_size=" << tok.vocab_size()
              << " max_number_digits=" << tok.max_number_digits()
              << " use_nfc=" << (tok.use_nfc() ? "true" : "false") << "\n";

    std::ifstream f("artifacts/test_qwen35_fixtures/tokenizer_parity.bin", std::ios::binary);
    if (!f) {
        std::cerr << "  FAIL: missing artifacts/test_qwen35_fixtures/tokenizer_parity.bin\n";
        return false;
    }
    uint32_t n_cases = 0;
    f.read(reinterpret_cast<char*>(&n_cases), 4);
    uint32_t passed = 0;
    for (uint32_t c = 0; c < n_cases; ++c) {
        uint32_t slen = 0, idlen = 0;
        f.read(reinterpret_cast<char*>(&slen), 4);
        f.read(reinterpret_cast<char*>(&idlen), 4);
        std::string text(slen, '\0');
        f.read(&text[0], slen);
        std::vector<uint32_t> ref_ids(idlen);
        f.read(reinterpret_cast<char*>(ref_ids.data()), idlen * sizeof(uint32_t));

        std::vector<uint32_t> got_ids = tok.encode(text);
        if (got_ids != ref_ids) {
            std::cerr << "  FAIL case " << c << ": text=" << text << "\n";
            std::cerr << "    ref (" << ref_ids.size() << "):";
            for (auto id : ref_ids) std::cerr << " " << id;
            std::cerr << "\n    got (" << got_ids.size() << "):";
            for (auto id : got_ids) std::cerr << " " << id;
            std::cerr << "\n";
            return false;
        }
        ++passed;
    }
    // NFC normalization parity: decomposed combining marks must match precomposed characters
    {
        const std::vector<uint32_t> nfd_ae = tok.encode("a\xCC\x88");
        const std::vector<uint32_t> nfc_ae = tok.encode("\xC3\xA4");
        const std::vector<uint32_t> nfd_ea = tok.encode("e\xCC\x81");
        const std::vector<uint32_t> nfc_ea = tok.encode("\xC3\xA9");
        if (nfd_ae != nfc_ae || nfd_ea != nfc_ea) {
            std::cerr << "  FAIL: NFC tokenization parity (a+U+0308 vs ä / e+U+0301 vs é)\n";
            return false;
        }
    }
    std::cout << "  PASS: " << passed << "/" << n_cases << " test strings (+ NFC parity) 100% identical.\n";
    return true;
}

/* ============================================================================
 * Test 2: Dtype Roundtrip & Matvec Verification for all 7 new v3 dtypes
 * ============================================================================ */
bool test_v3_dtype_roundtrip() {
    std::cout << "\n[TEST 2] v3 SoA Dtype Roundtrip (FP16, IQ3_300, NF3_K32, Q4_K32, Q5_K32, Q5_S32_F16, TIERED_VOCAB)\n";

    // Build a tiny synthetic 1-layer Qwen3.5 .mxw v3 file in /tmp using all 7 v3 dtypes,
    // load it through MxwFile::open() + CpuEngine::load() + forward_token(), and verify exact matvec!
    const uint32_t V = 8;
    const uint32_t tier_h = 4;
    const uint32_t H = 128;
    const uint32_t I = 128;
    const uint32_t nH = 1, nKV = 1, D = 128;
    const uint32_t q_dim = nH * D;
    const uint32_t kv_dim = nKV * D;
    const std::string path = "/tmp/mxw_v3_dtype_roundtrip.mxw";

    auto pad256 = [](std::vector<uint8_t>& buf) {
        while ((buf.size() & 255u) != 0u) buf.push_back(0u);
    };
    auto append_u32 = [](std::vector<uint8_t>& buf, uint32_t v) {
        uint8_t b[4]; std::memcpy(b, &v, 4); buf.insert(buf.end(), b, b + 4);
    };
    auto append_u16 = [](std::vector<uint8_t>& buf, uint16_t v) {
        uint8_t b[2]; std::memcpy(b, &v, 2); buf.insert(buf.end(), b, b + 2);
    };
    auto append_f32 = [](std::vector<uint8_t>& buf, float v) {
        uint8_t b[4]; std::memcpy(b, &v, 4); buf.insert(buf.end(), b, b + 4);
    };

    // Pack kscale word with d_super = 1.0f, m_b = 15 (so effective scale = 1.0f for all 4 sub-blocks)
    const uint32_t ksc_one = static_cast<uint32_t>(f32_to_f16(1.0f)) | (0xFFFFu << 16);
    const uint16_t f16_one = f32_to_f16(1.0f);

    // Helper: constant-weight payloads for each dtype (every weight = +1.0f or known exact value)
    auto make_fp32 = [&](uint32_t n, float val) {
        std::vector<uint8_t> b;
        for (uint32_t i = 0; i < n; ++i) append_f32(b, val);
        pad256(b);
        return b;
    };
    auto make_fp16 = [&](uint32_t rows, uint32_t cols, float val) {
        std::vector<uint8_t> b;
        uint16_t h = f32_to_f16(val);
        for (uint32_t i = 0; i < rows * cols; ++i) append_u16(b, h);
        pad256(b);
        return b;
    };
    auto make_q4_k32 = [&](uint32_t rows, uint32_t cols, int32_t qval, uint64_t& sc_off) {
        // qval in [-8..7] -> nibble = qval + 8
        uint32_t nib = static_cast<uint32_t>(qval + 8) & 0xFu;
        uint32_t word = 0;
        for (int k = 0; k < 8; ++k) word |= (nib << (4 * k));
        uint64_t nsb = static_cast<uint64_t>(rows) * (cols / 128u);
        std::vector<uint8_t> b;
        for (uint64_t i = 0; i < nsb * 16u; ++i) append_u32(b, word);
        pad256(b);
        sc_off = b.size();
        for (uint64_t i = 0; i < nsb; ++i) append_u32(b, ksc_one);
        pad256(b);
        return b;
    };
    auto make_q5_k32 = [&](uint32_t rows, uint32_t cols, int32_t qval, uint64_t& sc_off, uint64_t& aux_off) {
        uint32_t u = static_cast<uint32_t>(qval + 16) & 0x1Fu;
        uint32_t lo = u & 0xFu;
        uint32_t hi = (u >> 4) & 1u;
        uint32_t word = 0;
        for (int k = 0; k < 8; ++k) word |= (lo << (4 * k));
        uint32_t hiw = hi ? 0xFFFFFFFFu : 0u;
        uint64_t nsb = static_cast<uint64_t>(rows) * (cols / 128u);
        std::vector<uint8_t> b;
        for (uint64_t i = 0; i < nsb * 16u; ++i) append_u32(b, word);
        pad256(b);
        sc_off = b.size();
        for (uint64_t i = 0; i < nsb; ++i) append_u32(b, ksc_one);
        pad256(b);
        aux_off = b.size();
        for (uint64_t i = 0; i < nsb * 4u; ++i) append_u32(b, hiw);
        pad256(b);
        return b;
    };
    auto make_q5_s32_f16 = [&](uint32_t rows, uint32_t cols, int32_t qval, uint64_t& sc_off, uint64_t& aux_off) {
        uint32_t u = static_cast<uint32_t>(qval + 16) & 0x1Fu;
        uint32_t lo = u & 0xFu;
        uint32_t hi = (u >> 4) & 1u;
        uint32_t word = 0;
        for (int k = 0; k < 8; ++k) word |= (lo << (4 * k));
        uint32_t hiw = hi ? 0xFFFFFFFFu : 0u;
        uint64_t nb = static_cast<uint64_t>(rows) * (cols / 32u);
        std::vector<uint8_t> b;
        for (uint64_t i = 0; i < nb * 4u; ++i) append_u32(b, word);
        pad256(b);
        sc_off = b.size();
        for (uint64_t i = 0; i < nb; ++i) append_u16(b, f16_one);
        pad256(b);
        aux_off = b.size();
        for (uint64_t i = 0; i < nb; ++i) append_u32(b, hiw);
        pad256(b);
        return b;
    };
    auto make_nf3_k32 = [&](uint32_t rows, uint32_t cols, uint32_t code, uint64_t& sc_off, uint64_t& aux_off) {
        uint32_t lo2 = code & 3u;
        uint32_t hi1 = (code >> 2) & 1u;
        uint32_t lw = 0;
        for (int k = 0; k < 16; ++k) lw |= (lo2 << (2 * k));
        uint32_t hiw = hi1 ? 0xFFFFFFFFu : 0u;
        uint64_t nsb = static_cast<uint64_t>(rows) * (cols / 128u);
        std::vector<uint8_t> b;
        for (uint64_t i = 0; i < nsb * 8u; ++i) append_u32(b, lw);
        pad256(b);
        sc_off = b.size();
        for (uint64_t i = 0; i < nsb; ++i) append_u32(b, ksc_one);
        pad256(b);
        aux_off = b.size();
        for (uint64_t i = 0; i < nsb * 4u; ++i) append_u32(b, hiw);
        pad256(b);
        return b;
    };
    auto make_iq3_300 = [&](uint32_t rows, uint32_t cols, uint64_t& sc_off, uint64_t& aux_off) {
        // LUT[1] = [127, 127, 127, 127], all signs = 0 (+1) -> every weight == +1.0f!
        uint64_t nsb = static_cast<uint64_t>(rows) * (cols / 128u);
        std::vector<uint8_t> b(mxw_iq3_300_p0_bytes(nsb), 0u);
        for (uint64_t i = 0; i < nsb * 32u; ++i) b[i] = 1u; // idx=1, sign0=0
        sc_off = b.size();
        for (uint64_t i = 0; i < nsb; ++i) append_u32(b, ksc_one);
        pad256(b);
        aux_off = b.size();
        std::vector<uint8_t> lut(512, 0u);
        lut[4] = 127; lut[5] = 127; lut[6] = 127; lut[7] = 127;
        b.insert(b.end(), lut.begin(), lut.end());
        for (uint64_t i = 0; i < nsb * 3u; ++i) append_u32(b, 0u); // signs123 = all +
        pad256(b);
        return b;
    };
    auto make_tiered_vocab = [&](uint64_t& th_off, uint64_t& tl_off) {
        // Logical rows 0..3 -> Tier-H (Q5_K32, weight=+1.0f), rows 4..7 -> Tier-L (NF3_K32, code=7 -> +1.0f)
        // Swap order in row_map to test non-identity mapping: even rows in Tier-H, odd rows in Tier-L!
        std::vector<uint32_t> row_map(V), inv_map(V);
        uint32_t ph = 0, pl = 0;
        for (uint32_t r = 0; r < V; ++r) {
            if ((r & 1u) == 0u) {
                row_map[r] = ph;
                inv_map[ph] = r;
                ++ph;
            } else {
                row_map[r] = (1u << 31) | pl;
                inv_map[tier_h + pl] = r;
                ++pl;
            }
        }
        std::vector<uint8_t> b;
        for (uint32_t v : row_map) append_u32(b, v);
        pad256(b);
        for (uint32_t v : inv_map) append_u32(b, v);
        pad256(b);
        th_off = b.size();
        uint64_t dummy1 = 0, dummy2 = 0;
        auto h_pl = make_q5_k32(tier_h, H, 1, dummy1, dummy2); // weight = +1.0f
        b.insert(b.end(), h_pl.begin(), h_pl.end());
        tl_off = b.size();
        auto l_pl = make_nf3_k32(V - tier_h, H, 7u, dummy1, dummy2); // NF3[7] = +1.0f
        b.insert(b.end(), l_pl.begin(), l_pl.end());
        return b;
    };

    // Assemble a 1-layer Full-Attention model exercising ALL 7 v3 dtypes:
    // embed: TIERED_VOCAB, q_proj: Q4_K32, k_proj: Q5_S32_F16, v_proj: Q5_K32,
    // o_proj: FP16, attn_gate: IQ3_300, gate_proj: NF3_K32, up_proj: IQ3_300, down_proj: Q4_K32
    struct Entry { MxwTensorDesc desc; std::vector<uint8_t> pl; };
    std::vector<Entry> entries;
    auto add_entry = [&](MxwTensorRole role, int32_t li, MxwDtype dt, uint32_t ndim,
                         uint32_t rows, uint32_t cols, std::vector<uint8_t> pl,
                         uint64_t sc_off, uint64_t nb, uint64_t aux_off) {
        MxwTensorDesc d{};
        d.role = role; d.layer_idx = li; d.dtype = dt; d.ndim = ndim;
        d.rows = rows; d.cols = cols; d.data_bytes = pl.size();
        d.scales_offset = sc_off; d.num_blocks = nb; d.reserved = aux_off;
        entries.push_back({d, std::move(pl)});
    };

    uint64_t so = 0, ao = 0;
    { auto pl = make_tiered_vocab(so, ao); add_entry(MXW_TENSOR_EMBED_TOKENS, -1, MXW_DTYPE_TIERED_VOCAB, 2, V, H, std::move(pl), so, tier_h, ao); }
    add_entry(MXW_TENSOR_FINAL_NORM, -1, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, 0.0f), 0, 0, 0);
    add_entry(MXW_TENSOR_INPUT_NORM, 0, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, 0.0f), 0, 0, 0);
    add_entry(MXW_TENSOR_POST_ATTN_NORM, 0, MXW_DTYPE_FP32, 1, 1, H, make_fp32(H, 0.0f), 0, 0, 0);
    add_entry(MXW_TENSOR_Q_NORM, 0, MXW_DTYPE_FP32, 1, 1, D, make_fp32(D, 0.0f), 0, 0, 0);
    add_entry(MXW_TENSOR_K_NORM, 0, MXW_DTYPE_FP32, 1, 1, D, make_fp32(D, 0.0f), 0, 0, 0);
    { auto pl = make_q4_k32(q_dim, H, 1, so); add_entry(MXW_TENSOR_Q_PROJ, 0, MXW_DTYPE_Q4_K32, 2, q_dim, H, std::move(pl), so, q_dim * (H / 128u), 0); }
    { auto pl = make_q5_s32_f16(kv_dim, H, 1, so, ao); add_entry(MXW_TENSOR_K_PROJ, 0, MXW_DTYPE_Q5_S32_F16, 2, kv_dim, H, std::move(pl), so, kv_dim * (H / 32u), ao); }
    { auto pl = make_q5_k32(kv_dim, H, 1, so, ao); add_entry(MXW_TENSOR_V_PROJ, 0, MXW_DTYPE_Q5_K32, 2, kv_dim, H, std::move(pl), so, kv_dim * (H / 128u), ao); }
    add_entry(MXW_TENSOR_O_PROJ, 0, MXW_DTYPE_FP16, 2, H, q_dim, make_fp16(H, q_dim, 0.01f), 0, 0, 0);
    { auto pl = make_iq3_300(q_dim, H, so, ao); add_entry(MXW_TENSOR_ATTN_GATE_PROJ, 0, MXW_DTYPE_IQ3_300, 2, q_dim, H, std::move(pl), so, q_dim * (H / 128u), ao); }
    { auto pl = make_nf3_k32(I, H, 7u, so, ao); add_entry(MXW_TENSOR_GATE_PROJ, 0, MXW_DTYPE_NF3_K32, 2, I, H, std::move(pl), so, I * (H / 128u), ao); }
    { auto pl = make_iq3_300(I, H, so, ao); add_entry(MXW_TENSOR_UP_PROJ, 0, MXW_DTYPE_IQ3_300, 2, I, H, std::move(pl), so, I * (H / 128u), ao); }
    { auto pl = make_q4_k32(H, I, 0, so); add_entry(MXW_TENSOR_DOWN_PROJ, 0, MXW_DTYPE_Q4_K32, 2, H, I, std::move(pl), so, H * (I / 128u), 0); }

    const uint64_t data_off = mxw_align256(sizeof(MxwHeader) + entries.size() * sizeof(MxwTensorDesc));
    uint64_t cur = data_off;
    for (auto& e : entries) {
        e.desc.data_offset = cur;
        cur += e.desc.data_bytes;
    }

    MxwHeader hdr{};
    hdr.magic = MXW_MAGIC;
    hdr.version = MXW_FORMAT_VERSION_V3;
    hdr.arch_id = MXW_ARCH_QWEN3_5;
    hdr.flags = MXW_FLAG_TIE_WORD_EMBEDDINGS | MXW_FLAG_QK_NORM | MXW_FLAG_ZERO_CENTERED_RMSNORM |
                MXW_FLAG_ELEMWISE_ATTN_GATE | MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE;
    hdr.vocab_size = V; hdr.hidden_size = H; hdr.intermediate_size = I; hdr.num_hidden_layers = 1;
    hdr.num_attention_heads = nH; hdr.num_key_value_heads = nKV; hdr.head_dim = D;
    hdr.max_position_embeddings = 16; hdr.rope_theta = 10000000.0f; hdr.rms_norm_eps = 1e-6f;
    hdr.num_tensors = static_cast<uint32_t>(entries.size());
    hdr.header_size = sizeof(MxwHeader);
    hdr.tensor_table_offset = sizeof(MxwHeader);
    hdr.data_offset = data_off;
    hdr.total_file_size = cur;
    hdr.rope_theta_global = 10000000.0f;
    hdr.partial_rotary_factor_global = 0.25f;
    hdr.layer_types[0] = MXW_LAYER_FULL_ATTENTION;
    hdr.vocab_tier_h_rows = tier_h;

    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        for (const auto& e : entries) out.write(reinterpret_cast<const char*>(&e.desc), sizeof(e.desc));
        std::vector<uint8_t> pad(data_off - sizeof(hdr) - entries.size() * sizeof(MxwTensorDesc), 0u);
        if (!pad.empty()) out.write(reinterpret_cast<const char*>(pad.data()), pad.size());
        for (const auto& e : entries) out.write(reinterpret_cast<const char*>(e.pl.data()), e.pl.size());
    }

    auto eng = mxw::create_cpu_engine();
    mxw::EngineConfig cfg;
    cfg.max_seq_len = 16;
    cfg.kv_dtype = mxw::KvCacheDtype::HYBRID;
    std::string err;
    if (!eng->load(path, cfg, &err)) {
        std::cerr << "  FAIL: load roundtrip model: " << err << "\n";
        return false;
    }

    // Test both a Tier-H token (0) and a Tier-L token (1)
    for (uint32_t tid : {0u, 1u}) {
        eng->reset_kv_cache();
        if (!eng->forward_token(tid, 0, true, &err)) {
            std::cerr << "  FAIL: forward_token(" << tid << "): " << err << "\n";
            return false;
        }
        std::vector<float> logits(V);
        eng->copy_logits(logits.data(), V);
        // Every vocab row has all +1.0f weights, and final_norm(constant positive vector) has all elements == +1.0f!
        // Therefore every logit must be exact H * 1.0f = 128.0f!
        for (uint32_t r = 0; r < V; ++r) {
            if (std::fabs(logits[r] - static_cast<float>(H)) > 1e-2f) {
                std::cerr << "  FAIL: tid=" << tid << " logit[" << r << "]=" << logits[r]
                          << " expected " << H << "\n";
                return false;
            }
        }
    }
    std::remove(path.c_str());
    std::cout << "  PASS: All 7 v3 dtypes + HYBRID KV roundtripped with exact logits == 128.00.\n";
    return true;
}

/* ============================================================================
 * Test 3: Synthetic 2-Layer FP32 Parity (GatedDeltaNet + Gated FullAttn + Snapshot/Restore)
 * ============================================================================ */
bool test_synth_fp32_parity() {
    std::cout << "\n[TEST 3] Synthetic 2-Layer FP32 Parity (T=6 + save/restore snapshot)\n";
    std::ifstream rf("artifacts/test_qwen35_fixtures/synth_qwen35_ref.bin", std::ios::binary);
    if (!rf) {
        std::cerr << "  FAIL: missing synth_qwen35_ref.bin\n";
        return false;
    }
    uint32_t T = 0, V = 0;
    rf.read(reinterpret_cast<char*>(&T), 4);
    rf.read(reinterpret_cast<char*>(&V), 4);
    std::vector<uint32_t> toks(T);
    std::vector<float> ref_logits(static_cast<size_t>(T) * V);
    rf.read(reinterpret_cast<char*>(toks.data()), T * 4);
    rf.read(reinterpret_cast<char*>(ref_logits.data()), ref_logits.size() * 4);

    auto eng = mxw::create_cpu_engine();
    mxw::EngineConfig cfg;
    cfg.max_seq_len = 32;
    cfg.kv_dtype = mxw::KvCacheDtype::FP32;
    std::string err;
    if (!eng->load("artifacts/test_qwen35_fixtures/synth_qwen35_fp32.mxw", cfg, &err)) {
        std::cerr << "  FAIL: load synth model: " << err << "\n";
        return false;
    }

    float max_abs_err = 0.0f;
    std::vector<float> got(V);
    std::vector<float> snap_ref_step4(V);
    for (uint32_t t = 0; t < T; ++t) {
        if (!eng->forward_token(toks[t], t, true, &err)) {
            std::cerr << "  FAIL: forward_token t=" << t << ": " << err << "\n";
            return false;
        }
        eng->copy_logits(got.data(), V);
        for (uint32_t i = 0; i < V; ++i) {
            const float diff = std::fabs(got[i] - ref_logits[static_cast<size_t>(t) * V + i]);
            if (diff > max_abs_err) max_abs_err = diff;
        }
        if (t == 2) {
            if (!eng->save_state_snapshot()) {
                std::cerr << "  FAIL: save_state_snapshot\n";
                return false;
            }
        }
        if (t == 4) snap_ref_step4 = got;
    }

    // Rewind to snapshot after t=2 and replay t=3, t=4; verify bit-identical logits!
    if (!eng->restore_state_snapshot()) {
        std::cerr << "  FAIL: restore_state_snapshot\n";
        return false;
    }
    eng->forward_token(toks[3], 3, false, &err);
    eng->forward_token(toks[4], 4, true, &err);
    eng->copy_logits(got.data(), V);
    float snap_diff = 0.0f;
    for (uint32_t i = 0; i < V; ++i) {
        snap_diff = std::max(snap_diff, std::fabs(got[i] - snap_ref_step4[i]));
    }

    std::printf("  max_abs_err (T=%u) = %.6e  snapshot_restore_diff = %.6e\n", T, max_abs_err, snap_diff);
    if (max_abs_err >= 1e-4f || snap_diff > 0.0f) {
        std::cerr << "  FAIL: FP32 parity or snapshot restore exceeded tolerance!\n";
        return false;
    }
    std::cout << "  PASS: Synthetic 2-layer FP32 parity < 1e-4 and snapshot restore bit-exact.\n";
    return true;
}

/* ============================================================================
 * Test 4: Real Qwen3.5-4B Golden & Sanity Test (FP32 KV + HYBRID KV)
 * ============================================================================ */
struct TapCapture {
    uint32_t target_pos = 0;
    std::unordered_map<int32_t, std::vector<float>> captured;
};

void tap_cb(int32_t layer_idx, uint32_t pos, const float* hidden, uint32_t hidden_size, void* ud) {
    auto* cap = static_cast<TapCapture*>(ud);
    if (pos == cap->target_pos) {
        cap->captured[layer_idx].assign(hidden, hidden + hidden_size);
    }
}

struct GoldenResult {
    bool ok = false;
    double tap0_cos = 0.0;
    double tap3_cos = 0.0;
    double final_norm_cos = 0.0;
    double logit_cos = 0.0;
    bool top1_match = false;
    int top5_overlap = 0;
};

GoldenResult run_real_golden(const std::string& mxw_path, const std::string& golden_path,
                             mxw::KvCacheDtype kv_dt, const char* kv_name, bool do_greedy) {
    GoldenResult res{};
    std::cout << "\n[TEST 4-" << kv_name << "] Real Qwen3.5-4B Golden Test (kv=" << kv_name << ")\n";

    std::ifstream gf(golden_path, std::ios::binary);
    if (!gf) {
        std::cerr << "  FAIL: cannot open " << golden_path << "\n";
        return res;
    }
    uint32_t hdr[16] = {};
    gf.read(reinterpret_cast<char*>(hdr), 64);
    if (hdr[0] != kGoldenMagicV2) {
        std::cerr << "  FAIL: bad golden magic\n";
        return res;
    }
    const uint32_t T = hdr[1], H = hdr[2], V = hdr[3], n_taps = hdr[4], n_greedy = hdr[5], top_k = hdr[6];
    std::vector<int32_t> tap_ids(n_taps);
    std::vector<uint32_t> input_ids(T);
    gf.read(reinterpret_cast<char*>(tap_ids.data()), n_taps * 4);
    gf.read(reinterpret_cast<char*>(input_ids.data()), T * 4);

    std::vector<std::vector<float>> tap_last_ref(n_taps, std::vector<float>(H));
    for (uint32_t ti = 0; ti < n_taps; ++ti) {
        std::vector<float> buf(static_cast<size_t>(T) * H);
        gf.read(reinterpret_cast<char*>(buf.data()), buf.size() * 4);
        std::memcpy(tap_last_ref[ti].data(), buf.data() + static_cast<size_t>(T - 1) * H, H * 4);
    }
    std::vector<float> ref_logits(V);
    gf.read(reinterpret_cast<char*>(ref_logits.data()), V * 4);
    std::vector<uint32_t> ref_topk_ids(top_k);
    std::vector<float> ref_topk_vals(top_k);
    std::vector<uint32_t> ref_greedy(n_greedy);
    gf.read(reinterpret_cast<char*>(ref_topk_ids.data()), top_k * 4);
    gf.read(reinterpret_cast<char*>(ref_topk_vals.data()), top_k * 4);
    gf.read(reinterpret_cast<char*>(ref_greedy.data()), n_greedy * 4);

    // Check file size
    mxw::MxwFile mf;
    std::string err;
    if (!mf.open(mxw_path, &err)) {
        std::cerr << "  FAIL: MxwFile::open: " << err << "\n";
        return res;
    }
    const double mib = static_cast<double>(mf.file_size()) / (1024.0 * 1024.0);
    std::printf("  File size: %llu bytes (%.2f MiB) [budget <= 1721.00 MiB]\n",
                static_cast<unsigned long long>(mf.file_size()), mib);
    if (mib > 1721.0) {
        std::cerr << "  FAIL: file exceeds 1721.00 MiB budget!\n";
        return res;
    }
    mf.close();

    auto eng = mxw::create_cpu_engine();
    mxw::EngineConfig cfg;
    cfg.max_seq_len = 256;
    cfg.kv_dtype = kv_dt;
    cfg.num_threads = 4;
    if (!eng->load(mxw_path, cfg, &err)) {
        std::cerr << "  FAIL: CpuEngine::load: " << err << "\n";
        return res;
    }

    TapCapture cap;
    cap.target_pos = T - 1;
    mxw::cpu_engine_set_tap_callback(eng.get(), tap_cb, &cap);

    for (uint32_t t = 0; t < T; ++t) {
        if (!eng->forward_token(input_ids[t], t, (t + 1 == T), &err)) {
            std::cerr << "  FAIL: forward_token t=" << t << ": " << err << "\n";
            return res;
        }
    }

    bool has_tap0 = false, has_tap3 = false;
    for (uint32_t ti = 0; ti < n_taps; ++ti) {
        const int32_t lid = tap_ids[ti];
        const double cos = cosine_sim(cap.captured[lid].data(), tap_last_ref[ti].data(), H);
        std::printf("  tap layer %2d cosine = %.6f\n", lid, cos);
        if (lid == 0)  { res.tap0_cos = cos; has_tap0 = true; }
        if (lid == 3)  { res.tap3_cos = cos; has_tap3 = true; }
        if (lid == -1) { res.final_norm_cos = cos; }
    }

    std::vector<float> got_logits(V);
    eng->copy_logits(got_logits.data(), V);
    const size_t valid_v = (V >= 248070u) ? 248070u : V;
    for (size_t i = 0; i < valid_v; ++i) {
        if (!std::isfinite(got_logits[i])) {
            std::cerr << "  FAIL: NaN/Inf in valid logit " << i << "!\n";
            return res;
        }
    }
    for (size_t i = valid_v; i < V; ++i) {
        if (!(std::isinf(got_logits[i]) && got_logits[i] < 0.0f)) {
            std::cerr << "  FAIL: Padding token " << i << " not masked to -INFINITY (got=" << got_logits[i] << ")!\n";
            return res;
        }
    }
    res.logit_cos = cosine_sim(got_logits.data(), ref_logits.data(), valid_v);

    // Top-5 overlap (over valid_v; padding tokens are -INFINITY)
    std::vector<uint32_t> idx(valid_v);
    std::iota(idx.begin(), idx.end(), 0u);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](uint32_t a, uint32_t b) { return got_logits[a] > got_logits[b]; });
    int top5_overlap = 0;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            if (idx[i] == ref_topk_ids[j]) ++top5_overlap;
        }
    }
    res.top1_match = (idx[0] == ref_topk_ids[0]);
    res.top5_overlap = top5_overlap;
    std::printf("  logits cosine = %.6f  top1_match = %s (got=%u ref=%u)  top5_overlap = %d/5\n",
                res.logit_cos, res.top1_match ? "YES" : "NO", idx[0], ref_topk_ids[0], res.top5_overlap);

    if (do_greedy) {
        mxw::cpu_engine_set_tap_callback(eng.get(), nullptr, nullptr);
        mxw::Tokenizer tok;
        tok.load("artifacts/qwen3.5-4b");
        mxw::SamplingParams sp;
        sp.temperature = 0.0f;
        std::vector<uint32_t> gen;
        uint32_t cur = eng->sample_next_token(sp);
        gen.push_back(cur);
        for (int step = 1; step < 16; ++step) {
            if (!eng->forward_token(cur, T + static_cast<uint32_t>(step - 1), true, &err)) {
                std::cerr << "  FAIL: greedy step " << step << ": " << err << "\n";
                return res;
            }
            cur = eng->sample_next_token(sp);
            gen.push_back(cur);
        }
        std::cout << "  Greedy 16 tokens (" << kv_name << "): \"" << tok.decode(gen) << "\"\n";
    }

    if ((has_tap0 && res.tap0_cos < 0.990) ||
        (has_tap3 && res.tap3_cos < 0.975) ||
        res.final_norm_cos < 0.700 ||
        res.logit_cos < 0.725 ||
        !res.top1_match ||
        res.top5_overlap < 4) {
        std::cerr << "  FAIL: PTQ gate below threshold "
                  << "(tap0>=0.990, tap3>=0.975, final_norm>=0.700, logits>=0.725, top1_match, top5>=4)\n";
        return res;
    }
    res.ok = true;
    std::cout << "  PASS (" << kv_name << ")\n";
    return res;
}

} /* namespace */

int main() {
    bool ok = true;
    ok = test_tokenizer_parity() && ok;
    ok = test_v3_dtype_roundtrip() && ok;
    ok = test_synth_fp32_parity() && ok;
    GoldenResult r_fp32 = run_real_golden("artifacts/qwen35-4b-v3.mxw", "artifacts/golden_qwen35-4b.bin",
                                          mxw::KvCacheDtype::FP32, "FP32", true);
    GoldenResult r_hyb  = run_real_golden("artifacts/qwen35-4b-v3.mxw", "artifacts/golden_qwen35-4b.bin",
                                          mxw::KvCacheDtype::HYBRID, "HYBRID", true);
    const double kv_delta = std::fabs(r_fp32.final_norm_cos - r_hyb.final_norm_cos);
    std::printf("\n[TEST 4-KV-DELTA] |final_norm_cos(FP32) - final_norm_cos(HYBRID)| = %.6f [limit <= 0.015]\n",
                kv_delta);
    const bool kv_ok = (kv_delta <= 0.015);
    if (!kv_ok) {
        std::cerr << "  FAIL: FP32 vs HYBRID final_norm_cos delta exceeds 0.015!\n";
    }
    ok = ok && r_fp32.ok && r_hyb.ok && kv_ok;
    std::cout << "\n=== test_qwen35_cpu: " << (ok ? "ALL PASS" : "FAILED") << " ===\n";
    return ok ? 0 : 1;
}
