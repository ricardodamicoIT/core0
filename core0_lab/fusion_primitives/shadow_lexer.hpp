// SPDX-License-Identifier: Apache-2.0
// Core 0 Stage C2: Incremental O(1)/Token C++17 Shadow Lexer `S_t` +
// Strictly-Causal Streaming Numeric Prefix Automaton (Dual-Audit Hardened).
#pragma once

#include <cstddef>
#include <cstdint>

namespace core0::lexer {

constexpr uint16_t kTokThinkOpen = 65480;
constexpr uint16_t kTokThinkClose = 65481;
constexpr uint16_t kTokCOpen = 65482;
constexpr uint16_t kTokCClose = 65483;
constexpr uint16_t kTokFrameOpen = 65491;
constexpr uint16_t kTokFrameClose = 65492;
constexpr uint16_t kTokRetOpen = 65493;
constexpr uint16_t kTokRetClose = 65494;
constexpr uint16_t kTokAbort = 65495;
constexpr uint16_t kTokPtrOpen = 65496;
constexpr uint16_t kTokPtrClose = 65497;
constexpr uint16_t kTokKbRefOpen = 65498;
constexpr uint16_t kTokKbRefClose = 65499;
constexpr uint16_t kTokToolCallOpen = 65500;
constexpr uint16_t kTokToolCallClose = 65501;
constexpr uint16_t kTokToolRespOpen = 65502;
constexpr uint16_t kTokToolRespClose = 65503;

enum ParserMode : uint8_t {
    kModeProse = 0,
    kModeThink = 1,
    kModeCoprocC = 2,
    kModeToolCall = 3,
    kModeToolResp = 4,
    kModeFrame = 5,
    kModeRet = 6,
    kModePtr = 7,
    kModeKbRef = 8,
};

enum StringState : uint8_t {
    kStrNone = 0,
    kStrSingle = 1,
    kStrDouble = 2,
    kStrTripleSingle = 3,
    kStrTripleDouble = 4,
    kStrBacktick = 5,
};

enum CommentState : uint8_t {
    kCommentNone = 0,
    kCommentLine = 1,
    kCommentBlock = 2,
};

enum JsonState : uint8_t {
    kJsonNone = 0,
    kJsonExpectKey = 1,
    kJsonInKey = 2,
    kJsonExpectColon = 3,
    kJsonExpectVal = 4,
    kJsonInVal = 5,
};

enum NumKind : uint8_t {
    kNumNone = 0,
    kNumInt = 1,
    kNumFloat = 2,
    kNumHex = 3,
    kNumTupleVersion = 4,
};

struct alignas(8) ShadowState {
    uint8_t paren_depth;
    uint8_t bracket_depth;
    uint8_t brace_depth;
    uint8_t underflow_error;
    uint8_t indent_level;
    uint8_t col_bucket;
    uint8_t string_state;
    uint8_t escape_pending;
    uint8_t comment_state;
    uint8_t code_fence_state;
    uint8_t fence_lang_id;
    uint8_t parser_mode;
    uint8_t json_state;
    uint8_t open_delim_top;
    uint8_t is_num_token;
    uint8_t is_num_boundary;
    uint8_t num_kind;
    uint8_t leading_zeros;
    int8_t num_sign;
    uint8_t digit_count;
    uint8_t _pad[4];
    double causal_val;
};

static_assert(sizeof(ShadowState) == 32, "ShadowState must be exact 32 bytes");

class IncrementalShadowLexer {
public:
    IncrementalShadowLexer() { reset(); }
    void reset();

    ShadowState step_token(uint16_t token_id, const uint8_t* bytes, size_t len);
    const ShadowState& current_state() const { return st_; }

private:
    ShadowState st_{};
    uint8_t delim_stack_[32] = {};
    uint8_t delim_sp_ = 0;
    uint8_t mode_stack_[16] = {};
    uint8_t mode_sp_ = 0;
    bool expect_opt_frame_close_ = false;

    bool at_line_start_ = true;
    uint16_t col_ = 0;
    uint16_t indent_spaces_ = 0;
    uint8_t backtick_run_ = 0;
    bool reading_fence_lang_ = false;
    char fence_lang_buf_[16] = {};
    uint8_t fence_lang_len_ = 0;
    char prev_char_ = '\n';
    bool in_ident_ = false;

    // Triple-quote promotion state (handles `"""` / `'''` across token boundaries!)
    uint8_t quote_open_run_ = 0;    // 0, 1, or 2 consecutive quotes just opened
    char quote_open_ch_ = 0;
    uint8_t quote_close_run_ = 0;   // consecutive closing quotes inside triple string

    // Causal numeric prefix accumulator
    bool in_num_ = false;
    bool num_had_dot_ = false;
    bool num_had_exp_ = false;
    bool num_is_hex_ = false;
    bool num_is_version_ = false;
    bool num_leading_zero_ = false;
    bool num_pending_minus_ = false;
    bool num_pending_dot_ = false;
    int8_t num_sign_ = 1;
    uint8_t num_digits_ = 0;
    double num_int_acc_ = 0.0;
    double num_frac_scale_ = 0.1;
    int num_exp_sign_ = 1;
    int num_exp_acc_ = 0;
    bool num_exp_expect_sign_ = false;
    bool num_just_ended_ = false;
    bool had_digit_in_token_ = false;
    double last_ended_val_ = 0.0;
    uint8_t last_ended_kind_ = 0;
    int8_t last_ended_sign_ = 0;
    uint8_t last_ended_digits_ = 0;
    uint8_t last_ended_lz_ = 0;

    bool in_code_or_json() const;
    void push_mode(uint8_t m);
    void pop_mode(uint8_t expected);
    void push_delim(uint8_t d);
    void pop_delim(uint8_t expected);
    void flush_fence_lang();
    void reset_num_acc(bool mark_ended);
    void step_byte(uint8_t b);
    double current_num_val() const;
    static uint8_t bucket_col(uint16_t col);
};

} // namespace core0::lexer

extern "C" {

typedef struct Core0ShadowLexerHandle Core0ShadowLexerHandle;

Core0ShadowLexerHandle* shadow_lexer_create();
void shadow_lexer_destroy(Core0ShadowLexerHandle* handle);
void shadow_lexer_reset(Core0ShadowLexerHandle* handle);

int32_t shadow_lexer_run_sequence(
    Core0ShadowLexerHandle* handle,
    const uint16_t* token_ids,
    const uint8_t* flat_bytes,
    const uint32_t* offsets,
    size_t n_tokens,
    core0::lexer::ShadowState* out_states);

double shadow_lexer_bench_ns_per_tok(
    Core0ShadowLexerHandle* handle,
    const uint16_t* token_ids,
    const uint8_t* flat_bytes,
    const uint32_t* offsets,
    size_t n_tokens,
    int32_t iters);

} // extern "C"
