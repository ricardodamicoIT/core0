// SPDX-License-Identifier: Apache-2.0
// Sub-Microsecond C++17 Byte-Boundary BPE Re-Lexer Implementation (Dual-Audit Hardened).

#include "ptr_relexer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_map>

namespace core0::ptr {

namespace {

constexpr int kMaxJsonSkipDepth = 64;

void build_unicode_to_byte(int16_t u2b[512]) {
    for (int i = 0; i < 512; ++i) u2b[i] = -1;
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) { direct[b] = true; u2b[b] = static_cast<int16_t>(b); }
    for (int b = 161; b <= 172; ++b) { direct[b] = true; u2b[b] = static_cast<int16_t>(b); }
    for (int b = 174; b <= 255; ++b) { direct[b] = true; u2b[b] = static_cast<int16_t>(b); }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) {
            u2b[256 + n] = static_cast<int16_t>(b);
            ++n;
        }
    }
}

void append_utf8(std::string& out, uint32_t cp) {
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

bool decode_bytelevel_utf8(const std::string& utf8, const int16_t u2b[512], std::string& raw_out) {
    raw_out.clear();
    size_t i = 0;
    while (i < utf8.size()) {
        uint32_t cp = 0;
        unsigned char c = static_cast<unsigned char>(utf8[i]);
        if (c < 0x80u) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < utf8.size()) {
            unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            cp = ((c & 0x1Fu) << 6) | (b1 & 0x3Fu);
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < utf8.size()) {
            unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(utf8[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            cp = ((c & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < utf8.size()) {
            unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(utf8[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(utf8[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            cp = ((c & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            i += 4;
        } else {
            return false;
        }
        if (cp >= 512u || u2b[cp] < 0) return false;
        raw_out.push_back(static_cast<char>(static_cast<uint8_t>(u2b[cp])));
    }
    return true;
}

struct JsonCursor {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() &&
               (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
            ++pos;
        }
    }

    bool consume(char ch) {
        skip_ws();
        if (pos < s.size() && s[pos] == ch) {
            ++pos;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > s.size()) return false;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char h = s[pos++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(10 + h - 'a');
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(10 + h - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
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
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos + 6 > s.size() || s[pos] != '\\' || s[pos + 1] != 'u') return false;
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo < 0xDC00u || lo > 0xDFFFu) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return false;
                        }
                        append_utf8(out, cp);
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

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
        uint64_t v = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            uint64_t d = static_cast<uint64_t>(s[pos++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
            v = v * 10ULL + d;
        }
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > kMaxJsonSkipDepth) return false;
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            while (pos < s.size()) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            while (pos < s.size()) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t') {
            ++pos;
        }
        return true;
    }
};

} // namespace

bool ByteBoundaryBPERelexer::load_tokenizer_json(const std::string& json_path, std::string* err_out) {
    loaded_ = false;
    num_merges_ = 0;
    id_to_bytes_.assign(65536, "");
    std::memset(single_byte_to_id_, 0, sizeof(single_byte_to_id_));
    std::memset(single_byte_valid_, 0, sizeof(single_byte_valid_));

    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs) {
        if (err_out) *err_out = "Cannot open tokenizer json: " + json_path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string content = ss.str();

    int16_t u2b[512];
    build_unicode_to_byte(u2b);

    std::unordered_map<std::string, uint16_t> token_str_to_id;
    token_str_to_id.reserve(70000);
    std::vector<std::pair<std::string, std::string>> merges_raw;
    merges_raw.reserve(66000);

    JsonCursor jc{content, 0};
    if (!jc.consume('{')) {
        if (err_out) *err_out = "Invalid JSON root";
        return false;
    }
    while (jc.pos < content.size()) {
        std::string key;
        if (!jc.parse_string(key)) {
            if (err_out) *err_out = "Expected top-level key";
            return false;
        }
        if (!jc.consume(':')) return false;
        if (key == "added_tokens") {
            if (!jc.consume('[')) return false;
            jc.skip_ws();
            if (!jc.consume(']')) {
                while (true) {
                    if (!jc.consume('{')) return false;
                    uint64_t tid = 0;
                    bool has_id = false;
                    std::string tok_content;
                    while (true) {
                        std::string ak;
                        if (!jc.parse_string(ak)) return false;
                        if (!jc.consume(':')) return false;
                        if (ak == "id") {
                            if (!jc.parse_uint64(tid)) return false;
                            has_id = true;
                        } else if (ak == "content") {
                            if (!jc.parse_string(tok_content)) return false;
                        } else {
                            if (!jc.skip_value()) return false;
                        }
                        if (jc.consume('}')) break;
                        if (!jc.consume(',')) return false;
                    }
                    if (has_id && tid < 65536ULL) {
                        id_to_bytes_[static_cast<size_t>(tid)] = tok_content;
                    }
                    if (jc.consume(']')) break;
                    if (!jc.consume(',')) return false;
                }
            }
        } else if (key == "model") {
            if (!jc.consume('{')) return false;
            while (true) {
                std::string mk;
                if (!jc.parse_string(mk)) return false;
                if (!jc.consume(':')) return false;
                if (mk == "vocab") {
                    if (!jc.consume('{')) return false;
                    jc.skip_ws();
                    if (!jc.consume('}')) {
                        while (true) {
                            std::string tstr;
                            uint64_t tid = 0;
                            if (!jc.parse_string(tstr)) return false;
                            if (!jc.consume(':')) return false;
                            if (!jc.parse_uint64(tid)) return false;
                            if (tid < 65536ULL) {
                                uint16_t id16 = static_cast<uint16_t>(tid);
                                token_str_to_id[tstr] = id16;
                                std::string raw;
                                if (!decode_bytelevel_utf8(tstr, u2b, raw)) {
                                    raw = tstr;
                                }
                                id_to_bytes_[id16] = raw;
                                if (raw.size() == 1) {
                                    uint8_t b = static_cast<uint8_t>(raw[0]);
                                    single_byte_to_id_[b] = id16;
                                    single_byte_valid_[b] = true;
                                }
                            }
                            if (jc.consume('}')) break;
                            if (!jc.consume(',')) return false;
                        }
                    }
                } else if (mk == "merges") {
                    if (!jc.consume('[')) return false;
                    jc.skip_ws();
                    if (!jc.consume(']')) {
                        while (true) {
                            jc.skip_ws();
                            if (jc.pos < content.size() && content[jc.pos] == '[') {
                                ++jc.pos;
                                std::string a, b;
                                if (!jc.parse_string(a)) return false;
                                if (!jc.consume(',')) return false;
                                if (!jc.parse_string(b)) return false;
                                if (!jc.consume(']')) return false;
                                merges_raw.emplace_back(std::move(a), std::move(b));
                            } else {
                                std::string pair_str;
                                if (!jc.parse_string(pair_str)) return false;
                                auto sp = pair_str.find(' ');
                                if (sp != std::string::npos) {
                                    merges_raw.emplace_back(pair_str.substr(0, sp), pair_str.substr(sp + 1));
                                }
                            }
                            if (jc.consume(']')) break;
                            if (!jc.consume(',')) return false;
                        }
                    }
                } else {
                    if (!jc.skip_value()) return false;
                }
                if (jc.consume('}')) break;
                if (!jc.consume(',')) return false;
            }
        } else {
            if (!jc.skip_value()) return false;
        }
        if (jc.consume('}')) break;
        if (!jc.consume(',')) return false;
    }

    for (int b = 0; b < 256; ++b) {
        if (!single_byte_valid_[b]) {
            if (err_out) *err_out = "Missing single-byte token for byte " + std::to_string(b);
            return false;
        }
    }

    size_t cap = 1;
    while (cap < merges_raw.size() * 4) cap <<= 1;
    merge_table_.assign(cap, MergeSlot{});
    table_mask_ = static_cast<uint32_t>(cap - 1);

    uint32_t rank = 0;
    for (const auto& [a_str, b_str] : merges_raw) {
        auto ia = token_str_to_id.find(a_str);
        auto ib = token_str_to_id.find(b_str);
        auto ic = token_str_to_id.find(a_str + b_str);
        if (ia == token_str_to_id.end() || ib == token_str_to_id.end() || ic == token_str_to_id.end()) {
            ++rank;
            continue;
        }
        uint16_t a_id = ia->second;
        uint16_t b_id = ib->second;
        uint16_t c_id = ic->second;
        if (id_to_bytes_[c_id] != id_to_bytes_[a_id] + id_to_bytes_[b_id]) {
            if (err_out) *err_out = "Tokenizer merge byte invariant mismatch";
            return false;
        }
        uint32_t key = (static_cast<uint32_t>(a_id) << 16) | static_cast<uint32_t>(b_id);
        uint32_t h = key;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        uint32_t idx = h & table_mask_;
        while (merge_table_[idx].key != 0xFFFFFFFFu && merge_table_[idx].key != key) {
            idx = (idx + 1u) & table_mask_;
        }
        if (merge_table_[idx].key == 0xFFFFFFFFu) {
            merge_table_[idx] = {key, rank, c_id};
            ++num_merges_;
        }
        ++rank;
    }

    loaded_ = true;
    return true;
}

const std::string& ByteBoundaryBPERelexer::token_bytes(uint16_t id) const {
    static const std::string kEmpty;
    if (!loaded_ || id >= id_to_bytes_.size()) return kEmpty;
    return id_to_bytes_[id];
}

std::string ByteBoundaryBPERelexer::decode_bytes(const uint16_t* ids, size_t n) const {
    if (!loaded_ || !ids || n == 0) return "";
    std::string out;
    out.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < id_to_bytes_.size()) out += id_to_bytes_[ids[i]];
    }
    return out;
}

std::string ByteBoundaryBPERelexer::extract_span_bytes(
    const uint16_t* context_tokens,
    size_t context_len,
    size_t start_pos,
    size_t end_pos,
    size_t trim_left_bytes,
    size_t trim_right_bytes) const {
    if (!loaded_ || !context_tokens || context_len == 0 || start_pos > end_pos || end_pos >= context_len) {
        return "";
    }
    std::string out;
    out.reserve((end_pos - start_pos + 1) * 4);
    for (size_t i = start_pos; i <= end_pos; ++i) {
        if (context_tokens[i] < id_to_bytes_.size()) out += id_to_bytes_[context_tokens[i]];
    }
    // Overflow-safe trim bounds check (prevents size_t wraparound)
    if (trim_left_bytes >= out.size() || trim_right_bytes >= out.size() - trim_left_bytes) return "";
    return out.substr(trim_left_bytes, out.size() - trim_left_bytes - trim_right_bytes);
}

void ByteBoundaryBPERelexer::relex_small_inplace(
    const uint8_t* data, size_t len, std::vector<uint16_t>& out) const {
    uint16_t ids[256];
    uint32_t pair_rank[256];
    uint16_t pair_merged[256];
    for (size_t i = 0; i < len; ++i) ids[i] = single_byte_to_id_[data[i]];
    size_t n = len;
    if (n < 2) {
        out.assign(ids, ids + n);
        return;
    }
    auto eval_pair = [&](size_t i) {
        uint32_t r = 0xFFFFFFFFu;
        uint16_t m = 0;
        if (lookup_merge(ids[i], ids[i + 1], r, m)) {
            pair_rank[i] = r;
            pair_merged[i] = m;
        } else {
            pair_rank[i] = 0xFFFFFFFFu;
            pair_merged[i] = 0;
        }
    };
    for (size_t i = 0; i + 1 < n; ++i) eval_pair(i);

    while (n >= 2) {
        uint32_t best_rank = 0xFFFFFFFFu;
        size_t best_pos = n;
        for (size_t i = 0; i + 1 < n; ++i) {
            if (pair_rank[i] < best_rank) {
                best_rank = pair_rank[i];
                best_pos = i;
            }
        }
        if (best_pos == n) break;
        ids[best_pos] = pair_merged[best_pos];
        size_t tail = n - best_pos - 2;
        if (tail > 0) {
            std::memmove(ids + best_pos + 1, ids + best_pos + 2, tail * sizeof(uint16_t));
            if (tail > 1) {
                std::memmove(pair_rank + best_pos + 1, pair_rank + best_pos + 2, (tail - 1) * sizeof(uint32_t));
                std::memmove(pair_merged + best_pos + 1, pair_merged + best_pos + 2, (tail - 1) * sizeof(uint16_t));
            }
        }
        --n;
        if (best_pos > 0) eval_pair(best_pos - 1);
        if (best_pos + 1 < n) eval_pair(best_pos);
    }
    out.assign(ids, ids + n);
}

void ByteBoundaryBPERelexer::relex_large_heap(
    const uint8_t* data, size_t len, std::vector<uint16_t>& out) const {
    if (len > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return;
    std::vector<uint16_t> sym(len);
    std::vector<int32_t> prev(len), next(len);
    std::vector<uint8_t> alive(len, 1);
    for (size_t i = 0; i < len; ++i) {
        sym[i] = single_byte_to_id_[data[i]];
        prev[i] = static_cast<int32_t>(i) - 1;
        next[i] = (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1;
    }
    struct Cand {
        uint32_t rank;
        uint32_t left_pos;
        uint16_t left_sym;
        uint16_t right_sym;
        uint16_t merged;
        bool operator>(const Cand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left_pos > o.left_pos;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
    auto push_pair = [&](int32_t lp) {
        if (lp < 0) return;
        int32_t rp = next[static_cast<size_t>(lp)];
        if (rp < 0) return;
        uint32_t r = 0;
        uint16_t m = 0;
        if (lookup_merge(sym[static_cast<size_t>(lp)], sym[static_cast<size_t>(rp)], r, m)) {
            pq.push({r, static_cast<uint32_t>(lp), sym[static_cast<size_t>(lp)], sym[static_cast<size_t>(rp)], m});
        }
    };
    for (size_t i = 0; i + 1 < len; ++i) push_pair(static_cast<int32_t>(i));

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        size_t lp = c.left_pos;
        if (!alive[lp] || sym[lp] != c.left_sym) continue;
        int32_t rp_i = next[lp];
        if (rp_i < 0) continue;
        size_t rp = static_cast<size_t>(rp_i);
        if (!alive[rp] || sym[rp] != c.right_sym) continue;

        sym[lp] = c.merged;
        alive[rp] = 0;
        int32_t nxt = next[rp];
        next[lp] = nxt;
        if (nxt >= 0) prev[static_cast<size_t>(nxt)] = static_cast<int32_t>(lp);

        push_pair(prev[lp]);
        push_pair(static_cast<int32_t>(lp));
    }

    out.clear();
    out.reserve(len / 2 + 1);
    for (int32_t cur = 0; cur >= 0; cur = next[static_cast<size_t>(cur)]) {
        if (alive[static_cast<size_t>(cur)]) out.push_back(sym[static_cast<size_t>(cur)]);
    }
}

std::vector<uint16_t> ByteBoundaryBPERelexer::relex_bytes(const uint8_t* data, size_t len) const {
    std::vector<uint16_t> out;
    if (!loaded_ || !data || len == 0) return out;
    if (len <= 256) {
        relex_small_inplace(data, len, out);
    } else {
        relex_large_heap(data, len, out);
    }
    return out;
}

RelexSeamResult ByteBoundaryBPERelexer::relex_with_seam(
    int32_t prev_token_id,
    const uint8_t* span_data,
    size_t span_len) const {
    RelexSeamResult res;
    if (!loaded_ || !span_data || span_len == 0) return res;
    if (prev_token_id >= 0 && prev_token_id < 65472) {
        const std::string& prev_bytes = token_bytes(static_cast<uint16_t>(prev_token_id));
        if (!prev_bytes.empty() && prev_bytes.size() <= 16) {
            std::string combined;
            combined.reserve(prev_bytes.size() + span_len);
            combined += prev_bytes;
            combined.append(reinterpret_cast<const char*>(span_data), span_len);
            auto merged_ids = relex_bytes(reinterpret_cast<const uint8_t*>(combined.data()), combined.size());
            if (!merged_ids.empty() && merged_ids[0] != static_cast<uint16_t>(prev_token_id)) {
                res.rewind_prev = 1;
                res.token_ids = std::move(merged_ids);
                return res;
            }
        }
    }
    res.rewind_prev = 0;
    res.token_ids = relex_bytes(span_data, span_len);
    return res;
}

} // namespace core0::ptr

struct Core0PtrRelexerHandle {
    core0::ptr::ByteBoundaryBPERelexer relexer;
};

extern "C" {

Core0PtrRelexerHandle* ptr_relexer_create(const char* tokenizer_json_path) {
    try {
        if (!tokenizer_json_path) return nullptr;
        auto* h = new Core0PtrRelexerHandle();
        std::string err;
        if (!h->relexer.load_tokenizer_json(tokenizer_json_path, &err)) {
            delete h;
            return nullptr;
        }
        return h;
    } catch (...) {
        return nullptr;
    }
}

void ptr_relexer_destroy(Core0PtrRelexerHandle* handle) {
    delete handle;
}

int32_t ptr_relexer_relex_bytes(
    Core0PtrRelexerHandle* handle,
    const uint8_t* bytes,
    size_t byte_len,
    uint16_t* out_ids,
    size_t out_cap) {
    try {
        if (!handle || (!bytes && byte_len > 0)) return -1;
        auto ids = handle->relexer.relex_bytes(bytes, byte_len);
        if (ids.size() > out_cap || ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return -1;
        if (!ids.empty()) {
            if (!out_ids) return -1;
            std::memcpy(out_ids, ids.data(), ids.size() * sizeof(uint16_t));
        }
        return static_cast<int32_t>(ids.size());
    } catch (...) {
        return -1;
    }
}

int32_t ptr_relexer_relex_with_seam(
    Core0PtrRelexerHandle* handle,
    int32_t prev_token_id,
    const uint8_t* span_bytes,
    size_t span_len,
    int32_t* out_rewind_prev,
    uint16_t* out_ids,
    size_t out_cap) {
    try {
        if (!handle || (!span_bytes && span_len > 0)) return -1;
        auto r = handle->relexer.relex_with_seam(prev_token_id, span_bytes, span_len);
        if (r.token_ids.size() > out_cap || r.token_ids.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return -1;
        if (out_rewind_prev) *out_rewind_prev = r.rewind_prev;
        if (!r.token_ids.empty()) {
            if (!out_ids) return -1;
            std::memcpy(out_ids, r.token_ids.data(), r.token_ids.size() * sizeof(uint16_t));
        }
        return static_cast<int32_t>(r.token_ids.size());
    } catch (...) {
        return -1;
    }
}

int32_t ptr_relexer_decode_bytes(
    Core0PtrRelexerHandle* handle,
    const uint16_t* ids,
    size_t n_ids,
    uint8_t* out_bytes,
    size_t out_cap) {
    try {
        if (!handle || (!ids && n_ids > 0)) return -1;
        std::string s = handle->relexer.decode_bytes(ids, n_ids);
        if (s.size() > out_cap || s.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return -1;
        if (!s.empty()) {
            if (!out_bytes) return -1;
            std::memcpy(out_bytes, s.data(), s.size());
        }
        return static_cast<int32_t>(s.size());
    } catch (...) {
        return -1;
    }
}

double ptr_relexer_bench_us(
    Core0PtrRelexerHandle* handle,
    const uint8_t* bytes,
    size_t byte_len,
    int32_t iters) {
    try {
        if (!handle || (!bytes && byte_len > 0) || iters <= 0) return -1.0;
        volatile size_t sink = 0;
        for (int i = 0; i < 64; ++i) sink += handle->relexer.relex_bytes(bytes, byte_len).size();
        auto t0 = std::chrono::steady_clock::now();
        for (int32_t i = 0; i < iters; ++i) {
            sink += handle->relexer.relex_bytes(bytes, byte_len).size();
        }
        double total_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        (void)sink;
        return total_us / static_cast<double>(iters);
    } catch (...) {
        return -1.0;
    }
}

} // extern "C"
