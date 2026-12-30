// SPDX-License-Identifier: Apache-2.0
// Fast batch C++17 bridge calling core0::lexer::IncrementalShadowLexer and
// core0::ptr::ByteBoundaryBPERelexer directly (zero edits to parent primitives!)
// to produce exact `(struct_ids [B, S, 14], num_feats [B, S, 64], parser_states [B, S])`
// in < 0.5 ms per batch on CPU.

#include "../ptr_relexer.hpp"
#include "../shadow_lexer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kLog10Freqs[12] = {
    0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 0.125, 0.75, 1.5, 3.0
};
constexpr double kMantFreqs[8] = {
    1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0
};

struct BatchLexerContext {
    core0::ptr::ByteBoundaryBPERelexer relexer;
    std::vector<uint8_t> is_boilerplate_tok;
};

inline uint8_t map_parser_state(const core0::lexer::ShadowState& st, bool is_boilerplate) {
    if (st.parser_mode == 7) return 5;  // PTR_COPY
    if (st.parser_mode == 3) {
        if (st.json_state == 1 || st.json_state == 2 || st.json_state == 3) return 3;  // TOOL_CALL_KEY
        return 4;  // TOOL_CALL_VAL
    }
    if (st.parser_mode == 2) return 2;  // COPROC_EXPR
    if (st.parser_mode == 1 || st.parser_mode == 5) return 1;  // THINK
    if (is_boilerplate) return 6;       // BOILERPLATE (punctuation / closing delimiters / whitespace)
    if (st.code_fence_state == 1) return 7;  // HARD_CODE
    return 0;  // PROSE
}

inline bool check_boilerplate_bytes(const std::string& s) {
    if (s.empty()) return false;
    bool has_alnum = false;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 0x80) {
            has_alnum = true;
            break;
        }
    }
    if (has_alnum) return false;
    // Pure ASCII punctuation/brackets/whitespace/newlines (closing delims, semicolons, commas, indent)
    for (unsigned char c : s) {
        if (c == ')' || c == ']' || c == '}' || c == ';' || c == ',' || c == ':' ||
            c == '.' || c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            continue;
        }
        return false;
    }
    return true;
}

inline void encode_num_64(const core0::lexer::ShadowState& st, float* vec) {
    std::memset(vec, 0, 64 * sizeof(float));
    int kind = static_cast<int>(st.num_kind);
    vec[0] = static_cast<float>(st.is_num_token);
    vec[1] = static_cast<float>(st.is_num_boundary);
    if (kind >= 0 && kind < 5) {
        vec[2 + kind] = 1.0f;
    }
    vec[7] = static_cast<float>(st.leading_zeros);

    if (kind == 0 || kind == 4 || (st.is_num_token == 0 && st.is_num_boundary == 0)) {
        return;
    }

    double val = st.causal_val;
    if (!std::isfinite(val)) val = 0.0;
    double av = std::fabs(val);
    vec[8] = (av == 0.0) ? 0.0f : static_cast<float>(st.num_sign);
    vec[9] = static_cast<float>(std::min<int>(31, static_cast<int>(st.digit_count))) / 31.0f;

    double log2_v = std::max(-40.0, std::min(40.0, std::log2(av + 1e-12)));
    double log10_v = std::max(-12.0, std::min(12.0, std::log10(av + 1e-12)));
    vec[10] = static_cast<float>(log2_v / 40.0);
    vec[11] = static_cast<float>(log10_v / 12.0);
    vec[12] = (av == 0.0) ? 1.0f : 0.0f;

    bool is_int = ((kind == 1 || kind == 3) && av <= 9007199254740992.0) ||
                  (av < 9007199254740992.0 && std::fabs(av - std::round(av)) < 1e-9);
    vec[13] = is_int ? 1.0f : 0.0f;
    if (is_int && av >= 1.0) {
        uint64_t iv = static_cast<uint64_t>(std::llround(av));
        vec[14] = ((iv & (iv - 1ULL)) == 0ULL) ? 1.0f : 0.0f;
        vec[15] = ((iv % 10ULL) == 0ULL) ? 1.0f : 0.0f;
    }

    double frac_mant = 0.0;
    if (av > 0.0) {
        int exp2 = 0;
        double m_half = std::frexp(av, &exp2);
        double mant = 2.0 * m_half;
        frac_mant = mant - 1.0;
        vec[16] = static_cast<float>(frac_mant);
        vec[17] = static_cast<float>(std::max(-1.0, std::min(1.0, static_cast<double>(exp2) / 64.0)));
        vec[18] = static_cast<float>(std::min(1.0, std::log1p(av) / 30.0));
        vec[19] = static_cast<float>(std::fmod(av, 1.0));
        vec[20] = (av < 1.0) ? 1.0f : 0.0f;
        vec[21] = (av >= 1.0 && av < 1e3) ? 1.0f : 0.0f;
        vec[22] = (av >= 1e3 && av < 1e6) ? 1.0f : 0.0f;
        vec[23] = (av >= 1e6) ? 1.0f : 0.0f;
    } else {
        vec[20] = 1.0f;
    }

    int idx = 24;
    for (int i = 0; i < 12; ++i) {
        double ang = 2.0 * kPi * kLog10Freqs[i] * log10_v;
        vec[idx] = static_cast<float>(std::sin(ang));
        vec[idx + 1] = static_cast<float>(std::cos(ang));
        idx += 2;
    }
    for (int i = 0; i < 8; ++i) {
        double ang = 2.0 * kPi * kMantFreqs[i] * frac_mant;
        vec[idx] = static_cast<float>(std::sin(ang));
        vec[idx + 1] = static_cast<float>(std::cos(ang));
        idx += 2;
    }
}

}  // namespace

extern "C" {

void* batch_lexer_create(const char* tokenizer_json_path) {
    try {
        if (!tokenizer_json_path) return nullptr;
        auto* ctx = new BatchLexerContext();
        std::string err;
        if (!ctx->relexer.load_tokenizer_json(tokenizer_json_path, &err)) {
            delete ctx;
            return nullptr;
        }
        size_t vs = ctx->relexer.vocab_size();
        ctx->is_boilerplate_tok.assign(vs, 0);
        for (size_t id = 0; id < vs; ++id) {
            if (id >= 65472) continue;
            const std::string& b = ctx->relexer.token_bytes(static_cast<uint16_t>(id));
            if (check_boilerplate_bytes(b)) {
                ctx->is_boilerplate_tok[id] = 1;
            }
        }
        return ctx;
    } catch (...) {
        return nullptr;
    }
}

void batch_lexer_destroy(void* handle) {
    delete static_cast<BatchLexerContext*>(handle);
}

int32_t batch_lexer_scan_and_encode(
    void* handle,
    const uint16_t* token_ids,
    size_t batch_size,
    size_t seq_len,
    uint8_t* out_struct_14,     // [B, S, 14] uint8 (nullable)
    float* out_num_64,          // [B, S, 64] float32 (nullable)
    uint8_t* out_parser_state,  // [B, S] uint8 (nullable)
    uint8_t* out_is_num_tok,    // [B, S] uint8 (nullable)
    int32_t default_code_mode   // if 1, treat non-fenced tokens as code (HARD_CODE) unless boilerplate
) {
    try {
        if (!handle || !token_ids) return -1;
        auto* ctx = static_cast<BatchLexerContext*>(handle);
        const size_t vocab_sz = ctx->relexer.vocab_size();

        for (size_t b = 0; b < batch_size; ++b) {
            core0::lexer::IncrementalShadowLexer lexer;
            const uint16_t* row_ids = token_ids + b * seq_len;
            for (size_t t = 0; t < seq_len; ++t) {
                uint16_t tid = row_ids[t];
                const std::string& bytes = (tid < vocab_sz) ? ctx->relexer.token_bytes(tid) : ctx->relexer.token_bytes(0);
                core0::lexer::ShadowState st = lexer.step_token(
                    tid,
                    reinterpret_cast<const uint8_t*>(bytes.data()),
                    bytes.size()
                );

                size_t flat_i = b * seq_len + t;
                if (out_struct_14) {
                    uint8_t* dst = out_struct_14 + flat_i * 14;
                    dst[0] = std::min<uint8_t>(15, st.paren_depth);
                    dst[1] = std::min<uint8_t>(15, st.bracket_depth);
                    dst[2] = std::min<uint8_t>(15, st.brace_depth);
                    dst[3] = std::min<uint8_t>(1, st.underflow_error);
                    dst[4] = std::min<uint8_t>(15, st.indent_level);
                    dst[5] = std::min<uint8_t>(7, st.col_bucket);
                    dst[6] = std::min<uint8_t>(5, st.string_state);
                    dst[7] = std::min<uint8_t>(1, st.escape_pending);
                    dst[8] = std::min<uint8_t>(2, st.comment_state);
                    dst[9] = std::min<uint8_t>(1, st.code_fence_state);
                    dst[10] = std::min<uint8_t>(7, st.fence_lang_id);
                    dst[11] = std::min<uint8_t>(8, st.parser_mode);
                    dst[12] = std::min<uint8_t>(5, st.json_state);
                    dst[13] = std::min<uint8_t>(3, st.open_delim_top);
                }
                if (out_num_64) {
                    encode_num_64(st, out_num_64 + flat_i * 64);
                }
                if (out_parser_state) {
                    bool is_bp = (tid < vocab_sz) && (ctx->is_boilerplate_tok[tid] != 0);
                    uint8_t ps = map_parser_state(st, is_bp);
                    if (default_code_mode && ps == 0) {
                        ps = 7;  // HARD_CODE for unfenced raw OSS code files
                    }
                    out_parser_state[flat_i] = ps;
                }
                if (out_is_num_tok) {
                    out_is_num_tok[flat_i] = st.is_num_token;
                }
            }
        }
        return static_cast<int32_t>(batch_size * seq_len);
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
