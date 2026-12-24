#pragma once

#include <cstddef>
#include <cstdint>

namespace mxw {

/* Lightweight, deterministic CPU N-gram prompt-lookup drafter for lossless
 * speculative decoding on Quadro K620 (sm_50).
 *
 * Adaptive verify batch sizes matched to measured K620 verify costs
 * (B=2: 1.07x, B=3: 1.38x, B=4: 1.62x vs B=1):
 *   - n == 4 match -> up to 3 draft tokens (B = 4)
 *   - n == 3 match -> up to 2 draft tokens (B = 3)
 *   - n == 2 match -> at most 1 draft token (B = 2)
 *
 * Searches backwards over at most the last kDefaultWindow tokens so the most
 * recent context wins with < 20 us latency and zero heap allocation per token.
 */
class PromptLookupDrafter {
public:
    static constexpr size_t kMaxDrafts = 3;
    static constexpr size_t kDefaultWindow = 4096;

    struct StopTokens {
        uint32_t eos = UINT32_MAX;
        uint32_t eot = UINT32_MAX;
        uint32_t im_end = UINT32_MAX;

        bool is_stop(uint32_t tok) const {
            return tok == eos || tok == eot || tok == im_end;
        }
    };

    /* Propose up to min(max_drafts, kMaxDrafts) draft tokens that follow the
     * most recent occurrence of the current suffix of history[0..len-1].
     *
     * Returns the number of drafts written to out_drafts (0..3).
     * Never writes a stop token or any token following a stop token.
     */
    static int draft(const uint32_t* history,
                     size_t len,
                     const StopTokens& stops,
                     int max_drafts,
                     uint32_t out_drafts[kMaxDrafts],
                     size_t search_window = kDefaultWindow) {
        if (!history || !out_drafts || max_drafts <= 0 || len < 3) {
            return 0;
        }
        const int cap = (max_drafts > static_cast<int>(kMaxDrafts))
                            ? static_cast<int>(kMaxDrafts)
                            : max_drafts;

        const size_t window_start = (len > search_window) ? (len - search_window) : 0;
        const uint32_t last_tok = history[len - 1];

        // Try n = 4 (up to 3 drafts, B=4), then n = 3 (up to 2 drafts, B=3),
        // then n = 2 (up to 1 draft, B=2).
        for (size_t n = 4; n >= 2; --n) {
            if (len < n + 1) continue;
            const int n_cap = static_cast<int>(n - 1);
            const int target_drafts = (n_cap < cap) ? n_cap : cap;
            if (target_drafts <= 0) continue;

            const size_t suffix_pos = len - n;
            // Latest possible start s so that s + n < len (at least 1 follow token).
            size_t s = len - n - 1;
            for (;;) {
                if (history[s + n - 1] == last_tok) {
                    bool match = true;
                    for (size_t k = 0; k < n - 1; ++k) {
                        if (history[s + k] != history[suffix_pos + k]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        const size_t follow_start = s + n;
                        int count = 0;
                        for (int d = 0; d < target_drafts; ++d) {
                            if (follow_start + static_cast<size_t>(d) >= len) break;
                            const uint32_t cand = history[follow_start + static_cast<size_t>(d)];
                            if (stops.is_stop(cand)) break;
                            out_drafts[count++] = cand;
                        }
                        // Return immediately on the most recent match of length n
                        // (even if followed by a stop token, fall back to B=1).
                        if (count > 0) return count;
                        break;
                    }
                }
                if (s <= window_start) break;
                --s;
            }
        }
        return 0;
    }
};

} /* namespace mxw */
