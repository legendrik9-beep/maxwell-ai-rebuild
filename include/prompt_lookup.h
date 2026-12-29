#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mxw {

/* K620-calibrated, static hash-chain N-gram prompt-lookup drafter for lossless
 * speculative decoding on Quadro K620 (sm_50).
 *
 * Measured K620 verify costs:
 *   B=1: 39.61 ms (1.000x)
 *   B=2: 42.53 ms (1.074x, +2.92 ms -> break-even at ~7.4% accept rate)
 *   B=3: 54.48 ms (1.375x, +11.95 ms cliff)
 *   B=4: 64.23 ms (1.622x, +9.75 ms)
 *
 * Design:
 * - O(1) incremental push & exact LIFO truncate over the full context (up to max_seq).
 * - Static hash tables (head1/head2, 16384 buckets) + pre-reserved prev1/prev2 chains:
 *   zero heap allocations on the decode hot path.
 * - Top-K (K=8) most recent match voting with backward LCP depth up to 12.
 * - Poison-suffix fix: stops at stop/special tokens and continues walking older
 *   chain entries instead of aborting on the first blocked suffix.
 * - Unigram consensus fallback (lcp=1 -> B=2 when c0 >= 0.50f and last token is
 *   not ambiguous whitespace/single punctuation).
 * - K620-calibrated batch sizing with accept_streak escalation.
 */
class PromptLookupDrafter {
public:
    static constexpr size_t kMaxDrafts = 3;
    static constexpr size_t kHashSize = 16384;
    static constexpr size_t kHashMask = kHashSize - 1;
    static constexpr int kMaxCandidates = 8;
    static constexpr int kMaxProbeSteps = 64;
    static constexpr size_t kMaxLcp = 12;

    struct StopTokens {
        uint32_t eos             = UINT32_MAX;
        uint32_t eot             = UINT32_MAX;
        uint32_t pad             = UINT32_MAX;
        uint32_t im_end          = UINT32_MAX;
        uint32_t im_start        = UINT32_MAX;
        uint32_t bos             = UINT32_MAX;
        uint32_t think_start     = UINT32_MAX;
        uint32_t think_end       = UINT32_MAX;
        uint32_t tool_call_start = UINT32_MAX;
        uint32_t tool_call_end   = UINT32_MAX;
        uint32_t valid_vocab     = UINT32_MAX;

        bool is_stop(uint32_t tok) const {
            return tok >= valid_vocab || tok == pad ||
                   tok == eos || tok == eot || tok == im_end ||
                   tok == im_start || tok == bos ||
                   tok == think_start || tok == think_end ||
                   tok == tool_call_start || tok == tool_call_end;
        }
    };

    PromptLookupDrafter() {
        head1_.fill(-1);
        head2_.fill(-1);
    }

    /* Pre-allocate internal chains up to max_seq (zero allocs during decode). */
    void reserve(size_t max_seq) {
        if (tokens_.capacity() < max_seq) tokens_.reserve(max_seq);
        if (prev1_.capacity() < max_seq) prev1_.reserve(max_seq);
        if (prev2_.capacity() < max_seq) prev2_.reserve(max_seq);
    }

    /* Precompute per-token ambiguity flags once at startup (pure whitespace or
     * single common punctuation char) so the unigram fallback avoids noisy tokens. */
    template <typename DecodeFn>
    void init_ambiguous_tokens(uint32_t vocab_size, DecodeFn&& decode_token) {
        ambiguous_.assign(vocab_size, 0);
        for (uint32_t id = 0; id < vocab_size; ++id) {
            const std::string piece = decode_token(id);
            if (is_ambiguous_piece(piece)) {
                ambiguous_[id] = 1;
            }
        }
    }

    void reset() {
        head1_.fill(-1);
        head2_.fill(-1);
        tokens_.clear();
        prev1_.clear();
        prev2_.clear();
        indexed_len_ = 0;
    }

    size_t indexed_len() const { return indexed_len_; }

    /* O(1) append of a committed token into both unigram and bigram hash chains. */
    void push(uint32_t tok) {
        const size_t p = indexed_len_;
        tokens_.push_back(tok);

        const uint32_t h1 = hash1(tok);
        prev1_.push_back(head1_[h1]);
        head1_[h1] = static_cast<int32_t>(p);

        if (p >= 1) {
            const uint32_t h2 = hash2(tokens_[p - 1], tok);
            prev2_.push_back(head2_[h2]);
            head2_[h2] = static_cast<int32_t>(p);
        } else {
            prev2_.push_back(-1);
        }

        ++indexed_len_;
    }

    /* Exact LIFO rollback to new_len so head1_/head2_ never contain stale indices. */
    void truncate(size_t new_len) {
        if (new_len >= indexed_len_) return;
        while (indexed_len_ > new_len) {
            const size_t p = indexed_len_ - 1;
            const uint32_t h1 = hash1(tokens_[p]);
            if (head1_[h1] == static_cast<int32_t>(p)) {
                head1_[h1] = prev1_[p];
            }
            if (p >= 1) {
                const uint32_t h2 = hash2(tokens_[p - 1], tokens_[p]);
                if (head2_[h2] == static_cast<int32_t>(p)) {
                    head2_[h2] = prev2_[p];
                }
            }
            --indexed_len_;
        }
        tokens_.resize(new_len);
        prev1_.resize(new_len);
        prev2_.resize(new_len);
    }

    /* Synchronize internal hash chains with an external token history vector.
     * Fast path is O(delta) for normal decode appends; handles rewinds, resets,
     * think-stripping, and history replay cleanly without stale pointers. */
    void sync_history(const std::vector<uint32_t>& history) {
        const size_t hlen = history.size();
        if (hlen >= indexed_len_) {
            const bool prefix_ok = (indexed_len_ == 0) ||
                                   (std::memcmp(tokens_.data(), history.data(),
                                                indexed_len_ * sizeof(uint32_t)) == 0);
            if (prefix_ok) {
                for (size_t i = indexed_len_; i < hlen; ++i) {
                    push(history[i]);
                }
                return;
            }
        }
        size_t common = 0;
        const size_t min_len = (hlen < indexed_len_) ? hlen : indexed_len_;
        while (common < min_len && tokens_[common] == history[common]) {
            ++common;
        }
        truncate(common);
        for (size_t i = common; i < hlen; ++i) {
            push(history[i]);
        }
    }

    /* Propose 0..min(max_drafts, kMaxDrafts) draft tokens following pending_tok
     * (the last sampled token not yet pushed into tokens_).
     *
     * Never writes a stop/special token or any token following one. */
    int draft_next(uint32_t pending_tok,
                   const StopTokens& stops,
                   int max_drafts,
                   int accept_streak,
                   bool greedy_like,
                   uint32_t out_drafts[kMaxDrafts],
                   bool high_verify_cost = false) const {
        if (!out_drafts || max_drafts <= 0 || indexed_len_ == 0) {
            return 0;
        }
        const int cap = (max_drafts > static_cast<int>(kMaxDrafts))
                            ? static_cast<int>(kMaxDrafts)
                            : max_drafts;

        // Logical query sequence is tokens_[0..indexed_len_-1] followed by pending_tok.
        const size_t qlen = indexed_len_ + 1;
        auto query_at = [&](size_t idx) -> uint32_t {
            return (idx < indexed_len_) ? tokens_[idx] : pending_tok;
        };

        const uint32_t last_tok = pending_tok;
        if (stops.is_stop(last_tok)) {
            return 0;
        }

        VoteSlot votes[kMaxDrafts][kMaxCandidates];
        int vote_count[kMaxDrafts] = {0, 0, 0};
        float total_w[kMaxDrafts] = {0.0f, 0.0f, 0.0f};
        struct MatchCand {
            size_t pos = 0;
            float weight = 0.0f;
        };
        MatchCand cands[kMaxCandidates];
        int n_cands = 0;

        size_t best_lcp = 0;

        // --- Stage 1: Bigram hash chain (lcp >= 2) ---
        if (qlen >= 3) {
            const uint32_t prev_tok = query_at(qlen - 2);
            int32_t cur = head2_[hash2(prev_tok, last_tok)];
            int probed = 0;

            while (cur >= 1 && n_cands < kMaxCandidates && probed < kMaxProbeSteps) {
                ++probed;
                const size_t p = static_cast<size_t>(cur);
                cur = prev2_[p];

                // Candidate must be strictly before pending_tok (p < indexed_len_),
                // which guarantees at least 1 follow token inside tokens_ or pending_tok.
                if (p >= indexed_len_) continue;
                if (tokens_[p] != last_tok || tokens_[p - 1] != prev_tok) continue;

                // First follow token must be allowed (Poison-Suffix-Fix: skip, do NOT break!).
                const uint32_t f0 = query_at(p + 1);
                if (stops.is_stop(f0)) continue;

                // Exact backward LCP depth in [2, kMaxLcp].
                size_t lcp = 2;
                while (lcp < kMaxLcp && lcp <= p && lcp < qlen) {
                    if (tokens_[p - lcp] != query_at(qlen - 1 - lcp)) break;
                    ++lcp;
                }
                if (lcp > best_lcp) best_lcp = lcp;

                const float w = lcp_weight(lcp) * recency_decay(n_cands);
                cands[n_cands++] = {p, w};
                add_vote(votes[0], vote_count[0], total_w[0], f0, w);
            }
        }

        // --- Stage 2: Unigram consensus fallback (lcp == 1 -> B=2) ---
        if (best_lcp == 0 && !is_ambiguous(last_tok)) {
            int32_t cur = head1_[hash1(last_tok)];
            int found = 0;
            int probed = 0;

            while (cur >= 0 && found < kMaxCandidates && probed < kMaxProbeSteps) {
                ++probed;
                const size_t p = static_cast<size_t>(cur);
                cur = prev1_[p];

                if (p >= indexed_len_) continue;
                if (tokens_[p] != last_tok) continue;

                const uint32_t f0 = query_at(p + 1);
                if (stops.is_stop(f0)) continue;

                const float w = recency_decay(found);
                add_vote(votes[0], vote_count[0], total_w[0], f0, w);
                ++found;
            }
            if (found > 0) {
                best_lcp = 1;
            }
        }

        if (best_lcp == 0 || vote_count[0] == 0) {
            return 0;
        }

        // Pick top token and consensus share c_d = W_top / W_total for each position.
        // For d >= 1, only candidates whose follow tokens 0..d-1 match top_tok[0..d-1] may vote
        // (prevents chimeric multi-token drafts and spurious B=3/4 escalations).
        uint32_t top_tok[kMaxDrafts] = {0, 0, 0};
        float consensus[kMaxDrafts] = {0.0f, 0.0f, 0.0f};
        int available = 0;

        for (int d = 0; d < cap; ++d) {
            if (d >= 1) {
                for (int ci = 0; ci < n_cands; ++ci) {
                    const size_t p = cands[ci].pos;
                    const size_t fpos = p + 1 + static_cast<size_t>(d);
                    if (fpos >= qlen) continue;
                    bool prefix_match = true;
                    for (int j = 0; j < d; ++j) {
                        if (query_at(p + 1 + static_cast<size_t>(j)) != top_tok[j]) {
                            prefix_match = false;
                            break;
                        }
                    }
                    if (!prefix_match) continue;
                    const uint32_t cand = query_at(fpos);
                    if (stops.is_stop(cand)) continue;
                    add_vote(votes[d], vote_count[d], total_w[d], cand, cands[ci].weight);
                }
            }
            if (vote_count[d] == 0 || total_w[d] <= 0.0f) break;
            int best_idx = 0;
            for (int i = 1; i < vote_count[d]; ++i) {
                if (votes[d][i].weight > votes[d][best_idx].weight) {
                    best_idx = i;
                }
            }
            top_tok[d] = votes[d][best_idx].tok;
            consensus[d] = votes[d][best_idx].weight / total_w[d];
            ++available;
        }

        if (available == 0) {
            return 0;
        }

        // K620-calibrated dynamic draft count (B = want + 1).
        const float c0 = consensus[0];
        const float c1 = (available >= 2) ? consensus[1] : 0.0f;
        const float c2 = (available >= 3) ? consensus[2] : 0.0f;

        int want = 0;
        if (high_verify_cost) {
            // Calibrated for Qwen3.5-4B on K620 v4.1 (T(2)/T(1) = 1.126x, T(3)/T(1) = 1.254x, T(4)/T(1) = 1.402x).
            // Break-even marginal accept rates: B=2 >12.6%, B=3 >12.8%, B=4 >14.8%.
            // Keep lcp==2 gated on accept_streak >= 1 so Free-Prose stays >= 0.99x B=1.
            if ((best_lcp >= 4 && c0 >= 0.75f && c1 >= 0.70f && c2 >= 0.65f) ||
                (best_lcp == 3 && accept_streak >= 1 && c0 >= 0.85f && c1 >= 0.80f && c2 >= 0.75f)) {
                want = 3;
            } else if ((best_lcp >= 4 && c0 >= 0.75f && c1 >= 0.70f) ||
                       (best_lcp == 3 && c0 >= 0.80f && c1 >= 0.75f && (greedy_like || accept_streak >= 1))) {
                want = 2;
            } else if ((best_lcp >= 3 && c0 >= 0.75f) ||
                       (best_lcp == 2 && accept_streak >= 1 && c0 >= 0.85f)) {
                want = 1;
            }
        } else {
            if (best_lcp >= 6 ||
                (best_lcp >= 4 && (accept_streak >= 1 || (greedy_like && c2 >= 0.75f) || c2 >= 0.90f))) {
                want = 3;
            } else if (best_lcp >= 4 ||
                       (best_lcp == 3 && (accept_streak >= 1 || (greedy_like && c1 >= 0.75f) || c1 >= 0.90f))) {
                want = 2;
            } else if (best_lcp >= 2 || (best_lcp == 1 && c0 >= 0.50f)) {
                want = 1;
            }
        }

        if (want > available) want = available;
        if (want > cap) want = cap;

        for (int d = 0; d < want; ++d) {
            out_drafts[d] = top_tok[d];
        }
        return want;
    }

private:
    struct VoteSlot {
        uint32_t tok = 0;
        float weight = 0.0f;
    };

    static uint32_t hash1(uint32_t a) {
        return ((a * 2654435761u) >> 18) & static_cast<uint32_t>(kHashMask);
    }

    static uint32_t hash2(uint32_t a, uint32_t b) {
        uint32_t x = (a * 2654435761u) ^ (b * 2246822519u);
        x ^= (x >> 16);
        return x & static_cast<uint32_t>(kHashMask);
    }

    static float lcp_weight(size_t lcp) {
        const float f = static_cast<float>(lcp);
        return f * f;
    }

    static float recency_decay(int rank) {
        return 1.0f / (1.0f + 0.15f * static_cast<float>(rank));
    }

    static void add_vote(VoteSlot slots[kMaxCandidates],
                         int& count,
                         float& total_w,
                         uint32_t tok,
                         float w) {
        total_w += w;
        for (int i = 0; i < count; ++i) {
            if (slots[i].tok == tok) {
                slots[i].weight += w;
                return;
            }
        }
        if (count < kMaxCandidates) {
            slots[count].tok = tok;
            slots[count].weight = w;
            ++count;
        }
    }

    static bool is_ambiguous_piece(const std::string& piece) {
        if (piece.empty()) return true;
        bool all_ws = true;
        for (unsigned char c : piece) {
            if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
                all_ws = false;
                break;
            }
        }
        if (all_ws) return true;
        if (piece.size() == 1) {
            switch (piece[0]) {
                case '.':
                case ',':
                case ':':
                case ';':
                case '-':
                case '(':
                case ')':
                case '[':
                case ']':
                case '{':
                case '}':
                    return true;
                default:
                    break;
            }
        }
        return false;
    }

    bool is_ambiguous(uint32_t tok) const {
        return tok < ambiguous_.size() && ambiguous_[tok] != 0;
    }

    std::array<int32_t, kHashSize> head1_{};
    std::array<int32_t, kHashSize> head2_{};
    std::vector<uint32_t> tokens_;
    std::vector<int32_t> prev1_;
    std::vector<int32_t> prev2_;
    std::vector<uint8_t> ambiguous_;
    size_t indexed_len_ = 0;
};

} /* namespace mxw */
