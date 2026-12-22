#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace mxw {

namespace {

void append_utf8(uint32_t cp, std::string& out) {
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

bool parse_hex4(const std::string& s, size_t pos, uint32_t& val) {
    if (pos + 4 > s.size()) return false;
    val = 0;
    for (size_t i = 0; i < 4; ++i) {
        char c = s[pos + i];
        val <<= 4;
        if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    return true;
}

bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char esc = s[pos++];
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
                    if (!parse_hex4(s, pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= s.size() &&
                        s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t low = 0;
                        if (!parse_hex4(s, pos + 2, low)) return false;
                        if (low >= 0xDC00u && low <= 0xDFFFu) {
                            pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        }
                    }
                    append_utf8(cp, out);
                    break;
                }
                default: return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

bool is_ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}

bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

} /* namespace */

bool Tokenizer::load(const std::string& model_dir, std::string* err) {
    // 1. Build GPT-2 / Qwen2 bytes_to_unicode mapping
    bool in_bs[256] = {};
    auto mark = [&](int a, int b) {
        for (int i = a; i <= b; ++i) in_bs[i] = true;
    };
    mark('!', '~');
    mark(0xA1, 0xAC);
    mark(0xAE, 0xFF);

    int next_cp = 256;
    utf8_to_byte_.clear();
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = in_bs[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(next_cp++);
        byte_to_utf8_[b].clear();
        append_utf8(cp, byte_to_utf8_[b]);
        utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }

    // 2. Parse vocab.json (flat object: {"piece": id, ...})
    std::ifstream vf(model_dir + "/vocab.json");
    if (!vf) {
        if (err) *err = "Failed to open " + model_dir + "/vocab.json";
        return false;
    }
    std::stringstream vss;
    vss << vf.rdbuf();
    const std::string vcontent = vss.str();

    token_to_id_.clear();
    size_t max_id = 0;
    size_t pos = 0;
    skip_ws(vcontent, pos);
    if (pos >= vcontent.size() || vcontent[pos] != '{') {
        if (err) *err = "Invalid vocab.json format";
        return false;
    }
    ++pos;
    std::string key;
    while (pos < vcontent.size()) {
        skip_ws(vcontent, pos);
        if (pos < vcontent.size() && vcontent[pos] == '}') break;
        if (!parse_json_string(vcontent, pos, key)) {
            if (err) *err = "Failed to parse key in vocab.json";
            return false;
        }
        skip_ws(vcontent, pos);
        if (pos >= vcontent.size() || vcontent[pos] != ':') {
            if (err) *err = "Expected ':' in vocab.json";
            return false;
        }
        ++pos;
        skip_ws(vcontent, pos);
        uint32_t id = 0;
        size_t digits = 0;
        while (pos < vcontent.size() && is_ascii_digit(static_cast<unsigned char>(vcontent[pos]))) {
            id = id * 10u + static_cast<uint32_t>(vcontent[pos] - '0');
            ++pos;
            ++digits;
        }
        if (digits == 0) {
            if (err) *err = "Expected integer token ID in vocab.json";
            return false;
        }
        token_to_id_[key] = id;
        if (id > max_id) max_id = id;
        skip_ws(vcontent, pos);
        if (pos < vcontent.size() && vcontent[pos] == ',') ++pos;
    }

    // 3. Built-in Qwen3 special tokens (from tokenizer_config.json)
    special_tokens_ = {
        {"<|endoftext|>", 151643},
        {"<|im_start|>",  151644},
        {"<|im_end|>",    151645},
        {"<think>",       151667},
        {"</think>",      151668},
    };
    for (const auto& sp : special_tokens_) {
        token_to_id_[sp.first] = sp.second;
        if (sp.second > max_id) max_id = sp.second;
    }

    id_to_token_.assign(max_id + 1, "");
    for (const auto& kv : token_to_id_) {
        id_to_token_[kv.second] = kv.first;
    }

    // 4. Parse merges.txt
    std::ifstream mf(model_dir + "/merges.txt");
    if (!mf) {
        if (err) *err = "Failed to open " + model_dir + "/merges.txt";
        return false;
    }
    merge_ranks_.clear();
    std::string line;
    int32_t rank = 0;
    while (std::getline(mf, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string a = line.substr(0, sp);
        std::string b = line.substr(sp + 1);
        std::string mkey;
        mkey.reserve(a.size() + 1 + b.size());
        mkey.append(a);
        mkey.push_back('\0');
        mkey.append(b);
        merge_ranks_[mkey] = rank++;
    }

    return true;
}

void Tokenizer::encode_bpe_chunk(const std::string& chunk, std::vector<uint32_t>& out) const {
    if (chunk.empty()) return;

    std::vector<std::string> word;
    word.reserve(chunk.size());
    for (unsigned char b : chunk) {
        word.push_back(byte_to_utf8_[b]);
    }

    while (word.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = word.size();
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            std::string mkey;
            mkey.reserve(word[i].size() + 1 + word[i + 1].size());
            mkey.append(word[i]);
            mkey.push_back('\0');
            mkey.append(word[i + 1]);
            auto it = merge_ranks_.find(mkey);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == word.size()) break;

        const std::string a = word[best_idx];
        const std::string b = word[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(word.size());
        for (size_t i = 0; i < word.size();) {
            if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                next.push_back(a + b);
                i += 2;
            } else {
                next.push_back(word[i]);
                ++i;
            }
        }
        word.swap(next);
    }

    for (const auto& piece : word) {
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> out;
    size_t i = 0;
    const size_t n = text.size();

    while (i < n) {
        // Match special tokens first
        bool matched_special = false;
        for (const auto& sp : special_tokens_) {
            const size_t slen = sp.first.size();
            if (i + slen <= n && text.compare(i, slen, sp.first) == 0) {
                out.push_back(sp.second);
                i += slen;
                matched_special = true;
                break;
            }
        }
        if (matched_special) continue;

        // Pre-tokenizer matching: " ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+"
        size_t start = i;
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == ' ' && i + 1 < n) {
            unsigned char c1 = static_cast<unsigned char>(text[i + 1]);
            if (is_ascii_alpha(c1)) {
                i += 2;
                while (i < n && is_ascii_alpha(static_cast<unsigned char>(text[i]))) ++i;
            } else if (is_ascii_digit(c1)) {
                i += 2;
                while (i < n && is_ascii_digit(static_cast<unsigned char>(text[i]))) ++i;
            } else if (!is_ascii_space(c1)) {
                i += 2;
                while (i < n) {
                    unsigned char ck = static_cast<unsigned char>(text[i]);
                    if (is_ascii_space(ck) || is_ascii_alpha(ck) || is_ascii_digit(ck)) break;
                    ++i;
                }
            } else {
                while (i < n && is_ascii_space(static_cast<unsigned char>(text[i]))) ++i;
            }
        } else if (is_ascii_alpha(c)) {
            ++i;
            while (i < n && is_ascii_alpha(static_cast<unsigned char>(text[i]))) ++i;
        } else if (is_ascii_digit(c)) {
            ++i;
            while (i < n && is_ascii_digit(static_cast<unsigned char>(text[i]))) ++i;
        } else if (is_ascii_space(c)) {
            while (i < n && is_ascii_space(static_cast<unsigned char>(text[i]))) ++i;
        } else {
            ++i;
            while (i < n) {
                unsigned char ck = static_cast<unsigned char>(text[i]);
                if (is_ascii_space(ck) || is_ascii_alpha(ck) || is_ascii_digit(ck)) break;
                ++i;
            }
        }

        encode_bpe_chunk(text.substr(start, i - start), out);
    }

    return out;
}

std::string Tokenizer::decode_token(uint32_t id) const {
    if (id >= id_to_token_.size()) return "";
    const std::string& piece = id_to_token_[id];
    for (const auto& sp : special_tokens_) {
        if (sp.second == id) return sp.first;
    }

    // Reverse GPT-2 byte-to-unicode mapping
    std::string out;
    size_t i = 0;
    while (i < piece.size()) {
        unsigned char c = static_cast<unsigned char>(piece[i]);
        size_t len = 1;
        if ((c & 0xE0u) == 0xC0u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u) len = 4;
        if (i + len > piece.size()) break;
        std::string ch = piece.substr(i, len);
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(ch);
        }
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
    std::string out;
    for (uint32_t id : ids) {
        out.append(decode_token(id));
    }
    return out;
}

} /* namespace mxw */
