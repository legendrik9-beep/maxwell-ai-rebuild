#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mxw {

/* Minimal dependency-free C++17 byte-level BPE tokenizer for Qwen3 and LFM3.
 * Loads HuggingFace tokenizer.json directly (auto-detecting \p{N}{1,3} vs \p{N},
 * normalizer NFC vs null, and added_tokens), with fallback to vocab.json + merges.txt. */
class Tokenizer {
public:
    bool load(const std::string& model_dir, std::string* err = nullptr);

    std::vector<uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<uint32_t>& ids) const;
    std::string decode_token(uint32_t id) const;

    size_t vocab_size() const { return id_to_token_.size(); }
    uint32_t max_number_digits() const { return max_number_digits_; }
    bool use_nfc() const { return use_nfc_; }

private:
    void encode_bpe_chunk(const std::string& chunk, std::vector<uint32_t>& out) const;
    void encode_plain_segment(const std::string& seg, std::vector<uint32_t>& out) const;
    void rebuild_special_index();

    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> merge_ranks_; /* key: a + '\0' + b */
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    std::vector<size_t> special_by_first_[256];
    uint32_t max_number_digits_ = 1; /* 1 for Qwen3 (\p{N}), 3 for LFM3 (\p{N}{1,3}) */
    bool use_nfc_ = true;            /* true for Qwen3 (NFC), false for LFM3 (null) */

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
};

} /* namespace mxw */
