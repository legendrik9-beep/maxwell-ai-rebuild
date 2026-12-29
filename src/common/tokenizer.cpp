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
            const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                                 static_cast<uint32_t>(b1 & 0x3Fu));
            if (cp >= 0x80u) {
                out_len = 2;
                return cp;
            }
        }
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                 (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                                 static_cast<uint32_t>(b2 & 0x3Fu));
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                out_len = 3;
                return cp;
            }
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        const unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((static_cast<uint32_t>(b0 & 0x07u) << 18) |
                                 (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                                 (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                                 static_cast<uint32_t>(b3 & 0x3Fu));
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                out_len = 4;
                return cp;
            }
        }
    }
    out_len = 1;
    return 0xFFFDu;
}

uint8_t nfc_ccc(uint32_t cp) {
    if (cp < 0x0300u || cp > 0x036Fu) return 0;
    if (cp == 0x0327u || cp == 0x0328u) return 202; // Cedilla / Ogonek
    if (cp >= 0x0316u && cp <= 0x0333u) return 220; // Below marks
    if (cp >= 0x0334u && cp <= 0x0338u) return 1;   // Overlay
    return 230; // Above marks (grave, acute, circumflex, tilde, macron, breve, dot, diaeresis, ring, caron, ...)
}

uint32_t nfc_compose_pair(uint32_t a, uint32_t b) {
    // 1. Canonical Hangul Jamo composition
    constexpr uint32_t kSBase = 0xAC00u, kLBase = 0x1100u, kVBase = 0x1161u, kTBase = 0x11A7u;
    constexpr uint32_t kLCount = 19u, kVCount = 21u, kTCount = 28u, kNCount = kVCount * kTCount;
    constexpr uint32_t kSCount = kLCount * kNCount;
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount) {
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    }
    if (a >= kSBase && a < kSBase + kSCount && ((a - kSBase) % kTCount) == 0u &&
        b > kTBase && b < kTBase + kTCount) {
        return a + (b - kTBase);
    }
    if (b < 0x0300u || b > 0x036Fu) return 0;

    // 2. Common Latin-1, Latin Extended-A, Greek, Cyrillic & Vietnamese compositions
    struct Pair { uint32_t base; uint16_t mark; uint16_t comp; };
    static constexpr Pair kTable[] = {
        // Latin-1 Supplement (U+00C0..U+00FF)
        {'A', 0x0300, 0x00C0}, {'A', 0x0301, 0x00C1}, {'A', 0x0302, 0x00C2}, {'A', 0x0303, 0x00C3},
        {'A', 0x0308, 0x00C4}, {'A', 0x030A, 0x00C5}, {'C', 0x0327, 0x00C7},
        {'E', 0x0300, 0x00C8}, {'E', 0x0301, 0x00C9}, {'E', 0x0302, 0x00CA}, {'E', 0x0308, 0x00CB},
        {'I', 0x0300, 0x00CC}, {'I', 0x0301, 0x00CD}, {'I', 0x0302, 0x00CE}, {'I', 0x0308, 0x00CF},
        {'N', 0x0303, 0x00D1},
        {'O', 0x0300, 0x00D2}, {'O', 0x0301, 0x00D3}, {'O', 0x0302, 0x00D4}, {'O', 0x0303, 0x00D5}, {'O', 0x0308, 0x00D6},
        {'U', 0x0300, 0x00D9}, {'U', 0x0301, 0x00DA}, {'U', 0x0302, 0x00DB}, {'U', 0x0308, 0x00DC},
        {'Y', 0x0301, 0x00DD},
        {'a', 0x0300, 0x00E0}, {'a', 0x0301, 0x00E1}, {'a', 0x0302, 0x00E2}, {'a', 0x0303, 0x00E3},
        {'a', 0x0308, 0x00E4}, {'a', 0x030A, 0x00E5}, {'c', 0x0327, 0x00E7},
        {'e', 0x0300, 0x00E8}, {'e', 0x0301, 0x00E9}, {'e', 0x0302, 0x00EA}, {'e', 0x0308, 0x00EB},
        {'i', 0x0300, 0x00EC}, {'i', 0x0301, 0x00ED}, {'i', 0x0302, 0x00EE}, {'i', 0x0308, 0x00EF},
        {'n', 0x0303, 0x00F1},
        {'o', 0x0300, 0x00F2}, {'o', 0x0301, 0x00F3}, {'o', 0x0302, 0x00F4}, {'o', 0x0303, 0x00F5}, {'o', 0x0308, 0x00F6},
        {'u', 0x0300, 0x00F9}, {'u', 0x0301, 0x00FA}, {'u', 0x0302, 0x00FB}, {'u', 0x0308, 0x00FC},
        {'y', 0x0301, 0x00FD}, {'y', 0x0308, 0x00FF},
        // Latin Extended-A (U+0100..U+017F)
        {'A', 0x0304, 0x0100}, {'a', 0x0304, 0x0101}, {'A', 0x0306, 0x0102}, {'a', 0x0306, 0x0103},
        {'A', 0x0328, 0x0104}, {'a', 0x0328, 0x0105},
        {'C', 0x0301, 0x0106}, {'c', 0x0301, 0x0107}, {'C', 0x0302, 0x0108}, {'c', 0x0302, 0x0109},
        {'C', 0x0307, 0x010A}, {'c', 0x0307, 0x010B}, {'C', 0x030C, 0x010C}, {'c', 0x030C, 0x010D},
        {'D', 0x030C, 0x010E}, {'d', 0x030C, 0x010F},
        {'E', 0x0304, 0x0112}, {'e', 0x0304, 0x0113}, {'E', 0x0306, 0x0114}, {'e', 0x0306, 0x0115},
        {'E', 0x0307, 0x0116}, {'e', 0x0307, 0x0117}, {'E', 0x0328, 0x0118}, {'e', 0x0328, 0x0119},
        {'E', 0x030C, 0x011A}, {'e', 0x030C, 0x011B},
        {'G', 0x0302, 0x011C}, {'g', 0x0302, 0x011D}, {'G', 0x0306, 0x011E}, {'g', 0x0306, 0x011F},
        {'G', 0x0307, 0x0120}, {'g', 0x0307, 0x0121}, {'G', 0x0327, 0x0122}, {'g', 0x0327, 0x0123},
        {'H', 0x0302, 0x0124}, {'h', 0x0302, 0x0125},
        {'I', 0x0303, 0x0128}, {'i', 0x0303, 0x0129}, {'I', 0x0304, 0x012A}, {'i', 0x0304, 0x012B},
        {'I', 0x0306, 0x012C}, {'i', 0x0306, 0x012D}, {'I', 0x0328, 0x012E}, {'i', 0x0328, 0x012F},
        {'I', 0x0307, 0x0130}, {'J', 0x0302, 0x0134}, {'j', 0x0302, 0x0135},
        {'K', 0x0327, 0x0136}, {'k', 0x0327, 0x0137},
        {'L', 0x0301, 0x0139}, {'l', 0x0301, 0x013A}, {'L', 0x0327, 0x013B}, {'l', 0x0327, 0x013C},
        {'L', 0x030C, 0x013D}, {'l', 0x030C, 0x013E},
        {'N', 0x0301, 0x0143}, {'n', 0x0301, 0x0144}, {'N', 0x0327, 0x0145}, {'n', 0x0327, 0x0146},
        {'N', 0x030C, 0x0147}, {'n', 0x030C, 0x0148},
        {'O', 0x0304, 0x014C}, {'o', 0x0304, 0x014D}, {'O', 0x0306, 0x014E}, {'o', 0x0306, 0x014F},
        {'O', 0x030B, 0x0150}, {'o', 0x030B, 0x0151},
        {'R', 0x0301, 0x0154}, {'r', 0x0301, 0x0155}, {'R', 0x0327, 0x0156}, {'r', 0x0327, 0x0157},
        {'R', 0x030C, 0x0158}, {'r', 0x030C, 0x0159},
        {'S', 0x0301, 0x015A}, {'s', 0x0301, 0x015B}, {'S', 0x0302, 0x015C}, {'s', 0x0302, 0x015D},
        {'S', 0x0327, 0x015E}, {'s', 0x0327, 0x015F}, {'S', 0x030C, 0x0160}, {'s', 0x030C, 0x0161},
        {'T', 0x0327, 0x0162}, {'t', 0x0327, 0x0163}, {'T', 0x030C, 0x0164}, {'t', 0x030C, 0x0165},
        {'U', 0x0303, 0x0168}, {'u', 0x0303, 0x0169}, {'U', 0x0304, 0x016A}, {'u', 0x0304, 0x016B},
        {'U', 0x0306, 0x016C}, {'u', 0x0306, 0x016D}, {'U', 0x030A, 0x016E}, {'u', 0x030A, 0x016F},
        {'U', 0x030B, 0x0170}, {'u', 0x030B, 0x0171}, {'U', 0x0328, 0x0172}, {'u', 0x0328, 0x0173},
        {'W', 0x0302, 0x0174}, {'w', 0x0302, 0x0175}, {'Y', 0x0302, 0x0176}, {'y', 0x0302, 0x0177},
        {'Y', 0x0308, 0x0178},
        {'Z', 0x0301, 0x0179}, {'z', 0x0301, 0x017A}, {'Z', 0x0307, 0x017B}, {'z', 0x0307, 0x017C},
        {'Z', 0x030C, 0x017D}, {'z', 0x030C, 0x017E},
        // Cyrillic & Greek common
        {0x0415, 0x0308, 0x0401}, {0x0435, 0x0308, 0x0451},
        {0x0418, 0x0306, 0x0419}, {0x0438, 0x0306, 0x0439},
        {0x0406, 0x0308, 0x0407}, {0x0456, 0x0308, 0x0457},
        {0x0391, 0x0301, 0x0386}, {0x0395, 0x0301, 0x0388}, {0x0397, 0x0301, 0x0389},
        {0x0399, 0x0301, 0x038A}, {0x039F, 0x0301, 0x038C}, {0x03A5, 0x0301, 0x038E}, {0x03A9, 0x0301, 0x038F},
        {0x03B1, 0x0301, 0x03AC}, {0x03B5, 0x0301, 0x03AD}, {0x03B7, 0x0301, 0x03AE},
        {0x03B9, 0x0301, 0x03AF}, {0x03BF, 0x0301, 0x03CC}, {0x03C5, 0x0301, 0x03CD}, {0x03C9, 0x0301, 0x03CE},
    };
    for (const auto& e : kTable) {
        if (e.base == a && e.mark == b) return e.comp;
    }
    return 0;
}

std::string normalize_nfc(const std::string& s) {
    // Fast path: pure ASCII needs no NFC work
    bool has_non_ascii = false;
    for (unsigned char c : s) {
        if (c >= 0x80u) { has_non_ascii = true; break; }
    }
    if (!has_non_ascii) return s;

    // Decode valid UTF-8; if any invalid byte sequence exists, preserve raw bytes untouched.
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    for (size_t pos = 0; pos < s.size(); ) {
        size_t len = 0;
        const uint32_t cp = decode_utf8_cp(s, pos, len);
        if (cp == 0xFFFDu && !(pos + 2 < s.size() &&
                               static_cast<unsigned char>(s[pos]) == 0xEFu &&
                               static_cast<unsigned char>(s[pos + 1]) == 0xBFu &&
                               static_cast<unsigned char>(s[pos + 2]) == 0xBDu)) {
            return s;
        }
        cps.push_back(cp);
        pos += len;
    }

    // Canonical ordering of combining mark runs
    for (size_t i = 0; i < cps.size(); ) {
        if (nfc_ccc(cps[i]) == 0) { ++i; continue; }
        size_t j = i + 1;
        while (j < cps.size() && nfc_ccc(cps[j]) != 0) ++j;
        for (size_t a = i + 1; a < j; ++a) {
            const uint32_t key = cps[a];
            const uint8_t kc = nfc_ccc(key);
            size_t b = a;
            while (b > i && nfc_ccc(cps[b - 1]) > kc) {
                cps[b] = cps[b - 1];
                --b;
            }
            cps[b] = key;
        }
        i = j;
    }

    // Canonical composition
    std::vector<uint32_t> out_cps;
    out_cps.reserve(cps.size());
    int starter_idx = -1;
    uint8_t last_cc = 0;
    for (uint32_t ch : cps) {
        const uint8_t cc = nfc_ccc(ch);
        if (starter_idx >= 0 && (last_cc == 0 || last_cc < cc)) {
            const uint32_t comp = nfc_compose_pair(out_cps[static_cast<size_t>(starter_idx)], ch);
            if (comp != 0) {
                out_cps[static_cast<size_t>(starter_idx)] = comp;
                continue;
            }
        }
        if (cc == 0) {
            starter_idx = static_cast<int>(out_cps.size());
            last_cc = 0;
        } else {
            last_cc = cc;
        }
        out_cps.push_back(ch);
    }

    std::string out;
    out.reserve(s.size());
    for (uint32_t cp : out_cps) append_utf8(cp, out);
    return out;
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
           (cp >= 0x0958u && cp <= 0x0961u) ||
           (cp >= 0x0971u && cp <= 0x097Fu) ||
           (cp >= 0x0985u && cp <= 0x09B9u) ||
           (cp >= 0x0A05u && cp <= 0x0A39u) ||
           (cp >= 0x0A85u && cp <= 0x0AB9u) ||
           (cp >= 0x0B85u && cp <= 0x0BB9u) ||
           (cp >= 0x0C05u && cp <= 0x0C39u) ||
           (cp >= 0x0C85u && cp <= 0x0CB9u) ||
           (cp >= 0x0D05u && cp <= 0x0D3Au) ||
           (cp >= 0x0E01u && cp <= 0x0E30u) ||
           (cp >= 0x0E32u && cp <= 0x0E33u) ||
           (cp >= 0x0E40u && cp <= 0x0E46u) ||
           (cp >= 0x0E81u && cp <= 0x0EAEu) ||
           (cp >= 0x1000u && cp <= 0x102Au) ||
           (cp >= 0x10A0u && cp <= 0x10FFu) ||
           (cp >= 0x1100u && cp <= 0x11FFu) ||
           (cp >= 0x1C90u && cp <= 0x1CBFu) ||
           (cp >= 0x1E00u && cp <= 0x1FFFu) ||
           (cp >= 0x2D00u && cp <= 0x2D2Fu) ||
           (cp >= 0x3041u && cp <= 0x3096u) ||
           (cp >= 0x30A1u && cp <= 0x30FAu) ||
           (cp >= 0x3131u && cp <= 0x318Eu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0xAC00u && cp <= 0xD7AFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0xFF21u && cp <= 0xFF3Au) ||
           (cp >= 0xFF41u && cp <= 0xFF5Au) ||
           (cp >= 0xFF66u && cp <= 0xFFDCu) ||
           (cp >= 0x1D400u && cp <= 0x1D7C9u) ||
           (cp >= 0x20000u && cp <= 0x2FFFFu);
}

bool is_mark_cp(uint32_t cp) {
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x0591u && cp <= 0x05BDu) ||
           cp == 0x05BFu || cp == 0x05C1u || cp == 0x05C2u ||
           cp == 0x05C4u || cp == 0x05C5u || cp == 0x05C7u ||
           (cp >= 0x0610u && cp <= 0x061Au) ||
           (cp >= 0x064Bu && cp <= 0x065Fu) ||
           cp == 0x0670u ||
           (cp >= 0x06D6u && cp <= 0x06EDu) ||
           (cp >= 0x0900u && cp <= 0x0903u) ||
           (cp >= 0x093Au && cp <= 0x094Fu) ||
           (cp >= 0x0951u && cp <= 0x0957u) ||
           (cp >= 0x0962u && cp <= 0x0963u) ||
           cp == 0x0E31u ||
           (cp >= 0x0E34u && cp <= 0x0E3Au) ||
           (cp >= 0x0E47u && cp <= 0x0E4Eu) ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE00u && cp <= 0xFE0Fu) ||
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
    const std::string norm = use_nfc_ ? normalize_nfc(seg) : seg;
    size_t i = 0;
    const size_t n = norm.size();
    while (i < n) {
        const size_t clen = next_chunk_len(norm, i, max_number_digits_);
        encode_bpe_chunk(norm.substr(i, clen), out);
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
