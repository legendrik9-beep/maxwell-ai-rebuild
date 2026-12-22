#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mxw {

/* Minimal dependency-free C++17 byte-level BPE tokenizer for Qwen3.
 * Loads HuggingFace vocab.json + merges.txt directly (plus built-in Qwen3 special tokens). */
class Tokenizer {
public:
    bool load(const std::string& model_dir, std::string* err = nullptr);

    std::vector<uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<uint32_t>& ids) const;
    std::string decode_token(uint32_t id) const;

    size_t vocab_size() const { return id_to_token_.size(); }

private:
    void encode_bpe_chunk(const std::string& chunk, std::vector<uint32_t>& out) const;

    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> merge_ranks_; /* key: a + '\0' + b */
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
};

} /* namespace mxw */
