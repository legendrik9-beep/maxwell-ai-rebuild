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

bool is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}

uint32_t decode_utf8_cp(const std::string& s, size_t pos, size_t& out_len) {
    const size_t n = s.size();
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80u) {
        out_len = 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            out_len = 2;
            return ((static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                    static_cast<uint32_t>(b1 & 0x3Fu));
        }
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            out_len = 3;
            return ((static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                    (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                    static_cast<uint32_t>(b2 & 0x3Fu));
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        const unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            out_len = 4;
            return ((static_cast<uint32_t>(b0 & 0x07u) << 18) |
                    (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                    (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                    static_cast<uint32_t>(b3 & 0x3Fu));
        }
    }
    out_len = 1;
    return b0;
}

bool is_nl_cp(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

bool is_space_cp(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f') return true;
    return cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) ||
           cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

bool is_letter_cp(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0xC0u) return false;
    return (cp >= 0x00C0u && cp <= 0x00D6u) ||
           (cp >= 0x00D8u && cp <= 0x00F6u) ||
           (cp >= 0x00F8u && cp <= 0x02AFu) ||
           (cp >= 0x0370u && cp <= 0x0373u) ||
           (cp >= 0x0376u && cp <= 0x0377u) ||
           (cp >= 0x037Bu && cp <= 0x037Du) ||
           cp == 0x037Fu || cp == 0x0386u ||
           (cp >= 0x0388u && cp <= 0x038Au) || cp == 0x038Cu ||
           (cp >= 0x038Eu && cp <= 0x03A1u) ||
           (cp >= 0x03A3u && cp <= 0x052Fu) ||
           (cp >= 0x0531u && cp <= 0x0556u) ||
           (cp >= 0x0560u && cp <= 0x0588u) ||
           (cp >= 0x05D0u && cp <= 0x05EAu) ||
           (cp >= 0x0620u && cp <= 0x064Au) ||
           (cp >= 0x066Eu && cp <= 0x066Fu) ||
           (cp >= 0x0671u && cp <= 0x06D3u) ||
           (cp >= 0x0904u && cp <= 0x0939u) ||
           (cp >= 0x1E00u && cp <= 0x1FFFu) ||
           (cp >= 0x3041u && cp <= 0x3096u) ||
           (cp >= 0x30A1u && cp <= 0x30FAu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0xAC00u && cp <= 0xD7AFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0x20000u && cp <= 0x2FFFFu);
}

bool is_mark_cp(uint32_t cp) {
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

bool is_letter_or_mark_cp(uint32_t cp) {
    return is_letter_cp(cp) || is_mark_cp(cp);
}

bool is_number_cp(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    return cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
           (cp >= 0x00BCu && cp <= 0x00BEu) ||
           (cp >= 0x0660u && cp <= 0x0669u) ||
           (cp >= 0x06F0u && cp <= 0x06F9u) ||
           (cp >= 0x0966u && cp <= 0x096Fu) ||
           cp == 0x2070u || (cp >= 0x2074u && cp <= 0x2079u) ||
           (cp >= 0x2080u && cp <= 0x2089u) ||
           (cp >= 0xFF10u && cp <= 0xFF19u);
}

unsigned char ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

size_t match_qwen3_contraction(const std::string& s, size_t i) {
    if (i + 1 >= s.size() || s[i] != '\'') return 0;
    const unsigned char c1 = ascii_lower(static_cast<unsigned char>(s[i + 1]));
    if (i + 2 < s.size()) {
        const unsigned char c2 = ascii_lower(static_cast<unsigned char>(s[i + 2]));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    return 0;
}

// Matches Qwen2/Qwen3 (\p{N}, max_number_digits=1) and LFM3 (\p{N}{1,3}, max_number_digits=3):
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,k}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
size_t next_chunk_len(const std::string& s, size_t start, uint32_t max_number_digits) {
    const size_t n = s.size();
    if (start >= n) return 0;

    // 1) (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (const size_t clen = match_qwen3_contraction(s, start)) return clen;

    size_t len0 = 0;
    const uint32_t cp0 = decode_utf8_cp(s, start, len0);

    // 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_letter_or_mark_cp(cp0)) {
        size_t pos = start + len0;
        while (pos < n) {
            size_t l = 0;
            if (!is_letter_or_mark_cp(decode_utf8_cp(s, pos, l))) break;
            pos += l;
        }
        return pos - start;
    }
    if (!is_nl_cp(cp0) && !is_letter_cp(cp0) && !is_number_cp(cp0) && start + len0 < n) {
        size_t len1 = 0;
        const uint32_t cp1 = decode_utf8_cp(s, start + len0, len1);
        if (is_letter_or_mark_cp(cp1)) {
            size_t pos = start + len0 + len1;
            while (pos < n) {
                size_t l = 0;
                if (!is_letter_or_mark_cp(decode_utf8_cp(s, pos, l))) break;
                pos += l;
            }
            return pos - start;
        }
    }

    // 3) \p{N} (Qwen3/3.5: max_number_digits == 1) or \p{N}{1,3} (LFM3: max_number_digits == 3)
    if (is_number_cp(cp0)) {
        size_t pos = start + len0;
        uint32_t count = 1;
        while (pos < n && count < max_number_digits) {
            size_t l = 0;
            if (!is_number_cp(decode_utf8_cp(s, pos, l))) break;
            pos += l;
            ++count;
        }
        return pos - start;
    }

    // 4)  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        size_t pos = start;
        if (cp0 == ' ') pos += len0;
        if (pos < n) {
            size_t l = 0;
            const uint32_t c = decode_utf8_cp(s, pos, l);
            if (!is_space_cp(c) && !is_letter_or_mark_cp(c) && !is_number_cp(c)) {
                pos += l;
                while (pos < n) {
                    size_t lk = 0;
                    const uint32_t ck = decode_utf8_cp(s, pos, lk);
                    if (is_space_cp(ck) || is_letter_or_mark_cp(ck) || is_number_cp(ck)) break;
                    pos += lk;
                }
                while (pos < n && (s[pos] == '\r' || s[pos] == '\n')) ++pos;
                return pos - start;
            }
        }
    }

    // 5) \s*[\r\n]+  |  6) \s+(?!\S)  |  7) \s+
    if (is_space_cp(cp0)) {
        size_t pos = start;
        size_t last_nl_end = 0;
        size_t last_ws_start = start;
        while (pos < n) {
            size_t l = 0;
            const uint32_t c = decode_utf8_cp(s, pos, l);
            if (!is_space_cp(c)) break;
            last_ws_start = pos;
            pos += l;
            if (is_nl_cp(c)) last_nl_end = pos;
        }
        if (last_nl_end > 0) return last_nl_end - start;          // \s*[\r\n]+
        if (pos == n) return pos - start;                         // \s+(?!\S) at EOF
        if (last_ws_start > start) return last_ws_start - start;  // \s+(?!\S) before \S
        return pos - start;                                       // \s+
    }

    return len0;
}

bool parse_json_uint(const std::string& s, size_t& pos, uint32_t& out) {
    skip_ws(s, pos);
    uint32_t val = 0;
    size_t digits = 0;
    while (pos < s.size() && is_ascii_digit(static_cast<unsigned char>(s[pos]))) {
        val = val * 10u + static_cast<uint32_t>(s[pos] - '0');
        ++pos;
        ++digits;
    }
    if (digits == 0) return false;
    out = val;
    return true;
}

bool skip_json_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '"') {
        ++pos;
        while (pos < s.size()) {
            char ch = s[pos++];
            if (ch == '\\') {
                if (pos >= s.size()) return false;
                ++pos;
            } else if (ch == '"') {
                return true;
            }
        }
        return false;
    }
    if (c == '{' || c == '[') {
        const char open_ch = c;
        const char close_ch = (c == '{') ? '}' : ']';
        int depth = 1;
        ++pos;
        while (pos < s.size() && depth > 0) {
            char ch = s[pos++];
            if (ch == '"') {
                while (pos < s.size()) {
                    char sc = s[pos++];
                    if (sc == '\\') {
                        if (pos >= s.size()) return false;
                        ++pos;
                    } else if (sc == '"') {
                        break;
                    }
                }
            } else if (ch == open_ch) {
                ++depth;
            } else if (ch == close_ch) {
                --depth;
            }
        }
        return depth == 0;
    }
    // Primitive: number, true, false, null
    while (pos < s.size()) {
        char ch = s[pos];
        if (ch == ',' || ch == '}' || ch == ']' ||
            ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            break;
        }
        ++pos;
    }
    return true;
}

// Scan a JSON subtree (pre_tokenizer) for any "Regex" string value and detect \p{N}{1,3}.
bool scan_pretokenizer_for_regex(const std::string& s, size_t& pos, uint32_t& max_digits_out) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const size_t val_start = pos;
    if (!skip_json_value(s, pos)) return false;
    const size_t val_end = pos;

    // Walk inside [val_start, val_end) looking for key "Regex" followed by ':' and a string.
    size_t p = val_start;
    std::string str;
    while (p < val_end) {
        if (s[p] == '"') {
            if (!parse_json_string(s, p, str)) break;
            if (str == "Regex") {
                size_t q = p;
                skip_ws(s, q);
                if (q < val_end && s[q] == ':') {
                    ++q;
                    skip_ws(s, q);
                    std::string regex_str;
                    if (q < val_end && s[q] == '"' && parse_json_string(s, q, regex_str)) {
                        if (regex_str.find("\\p{N}{1,3}") != std::string::npos) {
                            max_digits_out = 3;
                        } else if (regex_str.find("\\p{N}") != std::string::npos) {
                            max_digits_out = 1;
                        }
                        p = q;
                    }
                }
            }
        } else {
            ++p;
        }
    }
    return true;
}

// Scan normalizer JSON value: null -> false, {"type": "NFC"} -> true
bool scan_normalizer(const std::string& s, size_t& pos, bool& use_nfc_out) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    if (s.compare(pos, 4, "null") == 0) {
        pos += 4;
        use_nfc_out = false;
        return true;
    }
    const size_t val_start = pos;
    if (!skip_json_value(s, pos)) return false;
    const size_t val_end = pos;
    use_nfc_out = (s.substr(val_start, val_end - val_start).find("\"NFC\"") != std::string::npos);
    return true;
}

bool parse_added_tokens(const std::string& s, size_t& pos,
                        std::vector<std::pair<std::string, uint32_t>>& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        if (pos >= s.size() || s[pos] != '{') return false;
        ++pos;
        bool has_id = false, has_content = false;
        uint32_t id = 0;
        std::string content;
        while (pos < s.size()) {
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                break;
            }
            std::string key;
            if (!parse_json_string(s, pos, key)) return false;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            skip_ws(s, pos);
            if (key == "id") {
                if (!parse_json_uint(s, pos, id)) return false;
                has_id = true;
            } else if (key == "content") {
                if (!parse_json_string(s, pos, content)) return false;
                has_content = true;
            } else {
                if (!skip_json_value(s, pos)) return false;
            }
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') ++pos;
        }
        if (has_id && has_content && !content.empty()) {
            out.emplace_back(std::move(content), id);
        }
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
    }
    return false;
}

bool parse_vocab_object(const std::string& s, size_t& pos,
                        std::unordered_map<std::string, uint32_t>& token_to_id,
                        size_t& max_id) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') return false;
    ++pos;
    std::string key;
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return true;
        }
        if (!parse_json_string(s, pos, key)) return false;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') return false;
        ++pos;
        uint32_t id = 0;
        if (!parse_json_uint(s, pos, id)) return false;
        token_to_id[key] = id;
        if (id > max_id) max_id = id;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
    }
    return false;
}

bool parse_merges_array(const std::string& s, size_t& pos,
                        std::unordered_map<std::string, int32_t>& merge_ranks) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    merge_ranks.clear();
    int32_t rank = 0;
    std::string a, b, mkey;
    while (pos < s.size()) {
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        if (pos >= s.size()) return false;
        if (s[pos] == '[') {
            // ["a", "b"] format
            ++pos;
            skip_ws(s, pos);
            if (!parse_json_string(s, pos, a)) return false;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ',') return false;
            ++pos;
            skip_ws(s, pos);
            if (!parse_json_string(s, pos, b)) return false;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ']') return false;
            ++pos;
        } else if (s[pos] == '"') {
            // "a b" format
            std::string pair_str;
            if (!parse_json_string(s, pos, pair_str)) return false;
            size_t sp = pair_str.find(' ');
            if (sp == std::string::npos) {
                skip_ws(s, pos);
                if (pos < s.size() && s[pos] == ',') ++pos;
                continue;
            }
            a = pair_str.substr(0, sp);
            b = pair_str.substr(sp + 1);
        } else {
            return false;
        }
        mkey.clear();
        mkey.reserve(a.size() + 1 + b.size());
        mkey.append(a);
        mkey.push_back('\0');
        mkey.append(b);
        merge_ranks[mkey] = rank++;

        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
    }
    return false;
}

} /* namespace */

void Tokenizer::rebuild_special_index() {
    // Longest-match first (matches HF tokenizers / llama.cpp)
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.second < b.second;
              });
    for (auto& bucket : special_by_first_) bucket.clear();
    for (size_t idx = 0; idx < special_tokens_.size(); ++idx) {
        if (!special_tokens_[idx].first.empty()) {
            const unsigned char fb = static_cast<unsigned char>(special_tokens_[idx].first[0]);
            special_by_first_[fb].push_back(idx);
        }
    }
}

bool Tokenizer::load(const std::string& model_dir, std::string* err) {
    // 1. Build GPT-2 / Qwen2 / LFM3 bytes_to_unicode mapping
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

    token_to_id_.clear();
    id_to_token_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();
    max_number_digits_ = 1;
    use_nfc_ = true;

    // 2. Prefer tokenizer.json (supports both Qwen3 and LFM3 with auto-detection)
    std::ifstream tjf(model_dir + "/tokenizer.json");
    if (tjf) {
        std::stringstream tjss;
        tjss << tjf.rdbuf();
        const std::string content = tjss.str();

        size_t pos = 0;
        skip_ws(content, pos);
        if (pos >= content.size() || content[pos] != '{') {
            if (err) *err = "Invalid tokenizer.json format";
            return false;
        }
        ++pos;

        size_t max_id = 0;
        bool got_vocab = false;
        bool got_merges = false;

        while (pos < content.size()) {
            skip_ws(content, pos);
            if (pos < content.size() && content[pos] == '}') break;
            std::string key;
            if (!parse_json_string(content, pos, key)) {
                if (err) *err = "Failed to parse top-level key in tokenizer.json";
                return false;
            }
            skip_ws(content, pos);
            if (pos >= content.size() || content[pos] != ':') {
                if (err) *err = "Expected ':' in tokenizer.json";
                return false;
            }
            ++pos;
            skip_ws(content, pos);

            if (key == "normalizer") {
                if (!scan_normalizer(content, pos, use_nfc_)) {
                    if (err) *err = "Failed to parse normalizer in tokenizer.json";
                    return false;
                }
            } else if (key == "pre_tokenizer") {
                if (!scan_pretokenizer_for_regex(content, pos, max_number_digits_)) {
                    if (err) *err = "Failed to parse pre_tokenizer in tokenizer.json";
                    return false;
                }
            } else if (key == "added_tokens") {
                if (!parse_added_tokens(content, pos, special_tokens_)) {
                    if (err) *err = "Failed to parse added_tokens in tokenizer.json";
                    return false;
                }
            } else if (key == "model") {
                if (pos >= content.size() || content[pos] != '{') {
                    if (err) *err = "Expected object for 'model' in tokenizer.json";
                    return false;
                }
                ++pos;
                while (pos < content.size()) {
                    skip_ws(content, pos);
                    if (pos < content.size() && content[pos] == '}') {
                        ++pos;
                        break;
                    }
                    std::string mkey;
                    if (!parse_json_string(content, pos, mkey)) {
                        if (err) *err = "Failed to parse key in tokenizer.json model";
                        return false;
                    }
                    skip_ws(content, pos);
                    if (pos >= content.size() || content[pos] != ':') {
                        if (err) *err = "Expected ':' in tokenizer.json model";
                        return false;
                    }
                    ++pos;
                    skip_ws(content, pos);
                    if (mkey == "vocab") {
                        if (!parse_vocab_object(content, pos, token_to_id_, max_id)) {
                            if (err) *err = "Failed to parse model.vocab in tokenizer.json";
                            return false;
                        }
                        got_vocab = true;
                    } else if (mkey == "merges") {
                        if (!parse_merges_array(content, pos, merge_ranks_)) {
                            if (err) *err = "Failed to parse model.merges in tokenizer.json";
                            return false;
                        }
                        got_merges = true;
                    } else {
                        if (!skip_json_value(content, pos)) {
                            if (err) *err = "Failed to skip model field in tokenizer.json";
                            return false;
                        }
                    }
                    skip_ws(content, pos);
                    if (pos < content.size() && content[pos] == ',') ++pos;
                }
            } else {
                if (!skip_json_value(content, pos)) {
                    if (err) *err = "Failed to skip field in tokenizer.json";
                    return false;
                }
            }

            skip_ws(content, pos);
            if (pos < content.size() && content[pos] == ',') ++pos;
        }

        if (!got_vocab || !got_merges) {
            if (err) *err = "tokenizer.json missing model.vocab or model.merges";
            return false;
        }

        for (const auto& sp : special_tokens_) {
            token_to_id_[sp.first] = sp.second;
            if (sp.second > max_id) max_id = sp.second;
        }
        id_to_token_.assign(max_id + 1, "");
        for (const auto& kv : token_to_id_) {
            id_to_token_[kv.second] = kv.first;
        }
        rebuild_special_index();
        return true;
    }

    // 3. Legacy fallback: vocab.json + merges.txt (Qwen3)
    std::ifstream vf(model_dir + "/vocab.json");
    if (!vf) {
        if (err) *err = "Failed to open " + model_dir + "/tokenizer.json or vocab.json";
        return false;
    }
    std::stringstream vss;
    vss << vf.rdbuf();
    const std::string vcontent = vss.str();

    size_t max_id = 0;
    size_t pos = 0;
    if (!parse_vocab_object(vcontent, pos, token_to_id_, max_id)) {
        if (err) *err = "Invalid vocab.json format";
        return false;
    }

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
    rebuild_special_index();

    std::ifstream mf(model_dir + "/merges.txt");
    if (!mf) {
        if (err) *err = "Failed to open " + model_dir + "/merges.txt";
        return false;
    }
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

void Tokenizer::encode_plain_segment(const std::string& seg, std::vector<uint32_t>& out) const {
    size_t i = 0;
    const size_t n = seg.size();
    while (i < n) {
        const size_t clen = next_chunk_len(seg, i, max_number_digits_);
        encode_bpe_chunk(seg.substr(i, clen), out);
        i += clen;
    }
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> out;
    const size_t n = text.size();
    size_t pos = 0;
    size_t seg_start = 0;

    // Split on added/special tokens first (longest match), then pre-tokenize plain segments.
    while (pos < n) {
        const auto& bucket = special_by_first_[static_cast<unsigned char>(text[pos])];
        bool matched = false;
        for (size_t sidx : bucket) {
            const auto& sp = special_tokens_[sidx];
            const size_t slen = sp.first.size();
            if (pos + slen <= n && text.compare(pos, slen, sp.first) == 0) {
                if (pos > seg_start) {
                    encode_plain_segment(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(sp.second);
                pos += slen;
                seg_start = pos;
                matched = true;
                break;
            }
        }
        if (!matched) {
            ++pos;
        }
    }
    if (seg_start < n) {
        encode_plain_segment(text.substr(seg_start, n - seg_start), out);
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
