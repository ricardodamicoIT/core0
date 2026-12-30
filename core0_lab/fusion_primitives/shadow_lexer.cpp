// SPDX-License-Identifier: Apache-2.0
// Incremental O(1)/Token C++17 Shadow Lexer & Causal Numeric Prefix Automaton (Dual-Audit Hardened).

#include "shadow_lexer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string_view>

namespace core0::lexer {

void IncrementalShadowLexer::reset() {
    std::memset(&st_, 0, sizeof(st_));
    delim_sp_ = 0;
    mode_sp_ = 0;
    expect_opt_frame_close_ = false;
    at_line_start_ = true;
    col_ = 0;
    indent_spaces_ = 0;
    backtick_run_ = 0;
    reading_fence_lang_ = false;
    fence_lang_len_ = 0;
    prev_char_ = '\n';
    in_ident_ = false;
    quote_open_run_ = 0;
    quote_open_ch_ = 0;
    quote_close_run_ = 0;
    in_num_ = false;
    num_had_dot_ = false;
    num_had_exp_ = false;
    num_is_hex_ = false;
    num_is_version_ = false;
    num_leading_zero_ = false;
    num_pending_minus_ = false;
    num_pending_dot_ = false;
    num_sign_ = 1;
    num_digits_ = 0;
    num_int_acc_ = 0.0;
    num_frac_scale_ = 0.1;
    num_exp_sign_ = 1;
    num_exp_acc_ = 0;
    num_exp_expect_sign_ = false;
    num_just_ended_ = false;
    had_digit_in_token_ = false;
    last_ended_val_ = 0.0;
    last_ended_kind_ = 0;
    last_ended_sign_ = 0;
    last_ended_digits_ = 0;
    last_ended_lz_ = 0;
}

bool IncrementalShadowLexer::in_code_or_json() const {
    return st_.code_fence_state == 1 ||
           st_.parser_mode == kModeCoprocC ||
           st_.parser_mode == kModeToolCall;
}

uint8_t IncrementalShadowLexer::bucket_col(uint16_t col) {
    if (col == 0) return 0;
    if (col <= 4) return 1;
    if (col <= 12) return 2;
    if (col <= 24) return 3;
    if (col <= 48) return 4;
    if (col <= 80) return 5;
    if (col <= 120) return 6;
    return 7;
}

void IncrementalShadowLexer::push_mode(uint8_t m) {
    if (mode_sp_ < 16) mode_stack_[mode_sp_++] = m;
    st_.parser_mode = m;
}

void IncrementalShadowLexer::pop_mode(uint8_t expected) {
    if (mode_sp_ > 0 && mode_stack_[mode_sp_ - 1] == expected) {
        --mode_sp_;
    } else if (mode_sp_ > 0) {
        for (int i = static_cast<int>(mode_sp_) - 1; i >= 0; --i) {
            if (mode_stack_[i] == expected) {
                mode_sp_ = static_cast<uint8_t>(i);
                break;
            }
        }
    }
    st_.parser_mode = (mode_sp_ > 0) ? mode_stack_[mode_sp_ - 1] : static_cast<uint8_t>(kModeProse);
}

void IncrementalShadowLexer::push_delim(uint8_t d) {
    if (delim_sp_ < 32) delim_stack_[delim_sp_++] = d;
    st_.open_delim_top = d;
}

void IncrementalShadowLexer::pop_delim(uint8_t expected) {
    if (delim_sp_ > 0 && delim_stack_[delim_sp_ - 1] == expected) {
        --delim_sp_;
    } else {
        st_.underflow_error = 1;
        if (delim_sp_ > 0) --delim_sp_;
    }
    st_.open_delim_top = (delim_sp_ > 0) ? delim_stack_[delim_sp_ - 1] : 0;
}

void IncrementalShadowLexer::flush_fence_lang() {
    reading_fence_lang_ = false;
    char lower[16];
    for (uint8_t i = 0; i < fence_lang_len_; ++i) {
        char c = fence_lang_buf_[i];
        lower[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    std::string_view lang(lower, fence_lang_len_);
    if (lang.empty()) st_.fence_lang_id = 0;
    else if (lang == "py" || lang == "python" || lang == "python3") st_.fence_lang_id = 1;
    else if (lang == "c" || lang == "cpp" || lang == "c++" || lang == "cxx" || lang == "hpp") st_.fence_lang_id = 2;
    else if (lang == "rs" || lang == "rust") st_.fence_lang_id = 3;
    else if (lang == "json" || lang == "jsonl") st_.fence_lang_id = 4;
    else if (lang == "js" || lang == "ts" || lang == "javascript" || lang == "typescript") st_.fence_lang_id = 5;
    else if (lang == "sh" || lang == "bash" || lang == "zsh") st_.fence_lang_id = 6;
    else st_.fence_lang_id = 7;
    fence_lang_len_ = 0;
}

double IncrementalShadowLexer::current_num_val() const {
    if (!in_num_ || num_is_version_ || num_digits_ == 0) return 0.0;
    double v = num_int_acc_;
    if (num_had_exp_) {
        int e = std::clamp(num_exp_sign_ * num_exp_acc_, -300, 300);
        v *= std::pow(10.0, static_cast<double>(e));
    }
    if (!std::isfinite(v)) v = (v < 0 ? -1e300 : 1e300);
    if (v == 0.0) return 0.0;
    return (num_sign_ < 0) ? -v : v;
}

void IncrementalShadowLexer::reset_num_acc(bool mark_ended) {
    if (mark_ended && in_num_ && num_digits_ > 0) {
        num_just_ended_ = true;
        last_ended_val_ = current_num_val();
        if (num_is_version_) last_ended_kind_ = kNumTupleVersion;
        else if (num_is_hex_) last_ended_kind_ = kNumHex;
        else if (num_had_dot_ || num_had_exp_) last_ended_kind_ = kNumFloat;
        else last_ended_kind_ = kNumInt;
        last_ended_sign_ = (num_is_version_ || last_ended_val_ == 0.0) ? 0 : num_sign_;
        last_ended_digits_ = num_digits_;
        last_ended_lz_ = num_leading_zero_ ? 1 : 0;
    }
    in_num_ = false;
    num_had_dot_ = false;
    num_had_exp_ = false;
    num_is_hex_ = false;
    num_is_version_ = false;
    num_leading_zero_ = false;
    num_pending_minus_ = false;
    num_pending_dot_ = false;
    num_sign_ = 1;
    num_digits_ = 0;
    num_int_acc_ = 0.0;
    num_frac_scale_ = 0.1;
    num_exp_sign_ = 1;
    num_exp_acc_ = 0;
    num_exp_expect_sign_ = false;
}

void IncrementalShadowLexer::step_byte(uint8_t b) {
    char c = static_cast<char>(b);
    auto is_digit = [](char ch) { return ch >= '0' && ch <= '9'; };
    auto is_hex_digit = [](char ch) {
        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
    };
    auto is_ident_start = [](uint8_t ub) {
        char ch = static_cast<char>(ub);
        return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_' || (ub >= 0x80u);
    };
    auto is_ident_cont = [&](uint8_t ub) {
        return is_ident_start(ub) || is_digit(static_cast<char>(ub));
    };

    // 1. Newline handling (also resets unescaped single-line quotes so malformed lines can't blind lexer!)
    if (c == '\n') {
        if (reading_fence_lang_) flush_fence_lang();
        if (st_.comment_state == kCommentLine) st_.comment_state = kCommentNone;
        if (st_.string_state == kStrSingle || st_.string_state == kStrDouble) {
            st_.string_state = kStrNone;
            st_.escape_pending = 0;
            quote_open_run_ = 0;
        }
        at_line_start_ = true;
        col_ = 0;
        indent_spaces_ = 0;
        backtick_run_ = 0;
        in_ident_ = false;
        reset_num_acc(true);
        prev_char_ = '\n';
        return;
    }

    if (at_line_start_) {
        if (c == ' ') {
            if (indent_spaces_ < 65535u) ++indent_spaces_;
            if (col_ < 65535u) ++col_;
            st_.indent_level = static_cast<uint8_t>(std::min<uint16_t>(15, indent_spaces_ / 4));
            prev_char_ = c;
            return;
        }
        if (c == '\t') {
            indent_spaces_ = static_cast<uint16_t>(std::min<uint32_t>(65535u, static_cast<uint32_t>(indent_spaces_) + 4u));
            col_ = static_cast<uint16_t>(std::min<uint32_t>(65535u, static_cast<uint32_t>(col_) + 4u));
            st_.indent_level = static_cast<uint8_t>(std::min<uint16_t>(15, indent_spaces_ / 4));
            prev_char_ = c;
            return;
        }
        at_line_start_ = false;
        st_.indent_level = static_cast<uint8_t>(std::min<uint16_t>(15, indent_spaces_ / 4));
    }
    if (col_ < 65535u) ++col_;

    // 2. Code fence language header reading (right after ```)
    if (reading_fence_lang_) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '+' || c == '_') {
            if (fence_lang_len_ < 15) fence_lang_buf_[fence_lang_len_++] = c;
        } else {
            flush_fence_lang();
        }
        prev_char_ = c;
        return;
    }

    // 3. Markdown triple-backtick code fence & inline backtick (outside string/comment)
    if (st_.string_state == kStrNone && st_.comment_state == kCommentNone) {
        if (c == '`') {
            ++backtick_run_;
            if (backtick_run_ == 3) {
                backtick_run_ = 0;
                if (st_.code_fence_state == 0) {
                    st_.code_fence_state = 1;
                    reading_fence_lang_ = true;
                    fence_lang_len_ = 0;
                } else {
                    st_.code_fence_state = 0;
                    st_.fence_lang_id = 0;
                }
            }
            in_ident_ = false;
            reset_num_acc(true);
            prev_char_ = c;
            return;
        } else if (backtick_run_ == 1 && st_.code_fence_state == 1 && st_.fence_lang_id == 5) {
            // JS/TS template literal backtick
            backtick_run_ = 0;
            st_.string_state = kStrBacktick;
            // Fall through to process `c` inside kStrBacktick
        } else {
            backtick_run_ = 0;
        }
    }

    // 4. Inside comments
    if (st_.comment_state == kCommentLine) {
        prev_char_ = c;
        return;
    }
    if (st_.comment_state == kCommentBlock) {
        if (prev_char_ == '*' && c == '/') {
            st_.comment_state = kCommentNone;
            prev_char_ = ' ';
            return;
        }
        prev_char_ = c;
        return;
    }

    // 5. Handle pending triple-quote promotion (`""` followed by `"` -> `kStrTripleDouble`)
    if (quote_open_run_ == 2) {
        if (c == quote_open_ch_) {
            st_.string_state = (quote_open_ch_ == '\'') ? kStrTripleSingle : kStrTripleDouble;
            quote_open_run_ = 0;
            quote_close_run_ = 0;
            prev_char_ = c;
            return;
        } else {
            // Was an empty string `""` or `''`! Already closed.
            quote_open_run_ = 0;
        }
    }

    // 6. Inside string literals (single, double, triple-single, triple-double, backtick)
    if (st_.string_state != kStrNone) {
        if (st_.escape_pending) {
            st_.escape_pending = 0;
            quote_open_run_ = 0;
            quote_close_run_ = 0;
            prev_char_ = ' ';
            return;
        }
        if (c == '\\') {
            st_.escape_pending = 1;
            quote_open_run_ = 0;
            quote_close_run_ = 0;
            prev_char_ = c;
            return;
        }
        if (st_.string_state == kStrSingle) {
            if (c == '\'') {
                st_.string_state = kStrNone;
                if (quote_open_run_ == 1 && quote_open_ch_ == '\'') quote_open_run_ = 2;
                else quote_open_run_ = 0;
            } else {
                quote_open_run_ = 0;
            }
        } else if (st_.string_state == kStrDouble) {
            if (c == '"') {
                st_.string_state = kStrNone;
                if (quote_open_run_ == 1 && quote_open_ch_ == '"') quote_open_run_ = 2;
                else quote_open_run_ = 0;
                if (st_.json_state == kJsonInKey) st_.json_state = kJsonExpectColon;
                else if (st_.json_state == kJsonInVal) st_.json_state = kJsonExpectVal;
            } else {
                quote_open_run_ = 0;
            }
        } else if (st_.string_state == kStrTripleSingle) {
            if (c == '\'') {
                if (++quote_close_run_ == 3) { st_.string_state = kStrNone; quote_close_run_ = 0; }
            } else {
                quote_close_run_ = 0;
            }
        } else if (st_.string_state == kStrTripleDouble) {
            if (c == '"') {
                if (++quote_close_run_ == 3) { st_.string_state = kStrNone; quote_close_run_ = 0; }
            } else {
                quote_close_run_ = 0;
            }
        } else if (st_.string_state == kStrBacktick) {
            if (c == '`') st_.string_state = kStrNone;
        }
        prev_char_ = c;
        return;
    }

    // 7. Persistent alphanumeric identifier tracking (`sha256`, `float32`, `é2` never emit numbers!)
    if (in_ident_) {
        if (is_ident_cont(b)) {
            prev_char_ = c;
            return;
        }
        in_ident_ = false;
    }

    // 8. Causal numeric prefix automaton (supports `.5`, `-.5`, `0xFF`, `1e-5`, `1.10.2` TUPLE_VERSION)
    if (in_num_) {
        if (num_is_hex_) {
            if (is_hex_digit(c)) {
                int d = (c <= '9') ? (c - '0') : ((c >= 'a') ? (10 + c - 'a') : (10 + c - 'A'));
                num_int_acc_ = num_int_acc_ * 16.0 + static_cast<double>(d);
                if (num_digits_ < 31) ++num_digits_;
                had_digit_in_token_ = true;
                prev_char_ = c;
                return;
            }
            if (c == '_') { prev_char_ = c; return; }
            reset_num_acc(true);
        } else if (num_had_exp_) {
            if (num_exp_expect_sign_ && (c == '+' || c == '-')) {
                num_exp_sign_ = (c == '-') ? -1 : 1;
                num_exp_expect_sign_ = false;
                prev_char_ = c;
                return;
            }
            if (is_digit(c)) {
                num_exp_expect_sign_ = false;
                if (num_exp_acc_ < 1000) num_exp_acc_ = num_exp_acc_ * 10 + (c - '0');
                if (num_digits_ < 31) ++num_digits_;
                had_digit_in_token_ = true;
                prev_char_ = c;
                return;
            }
            reset_num_acc(true);
        } else if (num_digits_ == 1 && num_int_acc_ == 0.0 && !num_had_dot_ && (c == 'x' || c == 'X')) {
            num_is_hex_ = true;
            num_leading_zero_ = false;
            num_digits_ = 0;
            prev_char_ = c;
            return;
        } else if (is_digit(c)) {
            if (num_digits_ == 1 && num_int_acc_ == 0.0 && !num_had_dot_) {
                num_leading_zero_ = true;
            }
            if (!num_had_dot_) {
                num_int_acc_ = num_int_acc_ * 10.0 + static_cast<double>(c - '0');
            } else if (!num_is_version_) {
                num_int_acc_ += static_cast<double>(c - '0') * num_frac_scale_;
                num_frac_scale_ *= 0.1;
            }
            if (num_digits_ < 31) ++num_digits_;
            had_digit_in_token_ = true;
            prev_char_ = c;
            return;
        } else if (c == '.') {
            if (num_had_dot_) num_is_version_ = true;
            else num_had_dot_ = true;
            prev_char_ = c;
            return;
        } else if (!num_is_version_ && (c == 'e' || c == 'E')) {
            num_had_exp_ = true;
            num_exp_expect_sign_ = true;
            num_exp_sign_ = 1;
            num_exp_acc_ = 0;
            prev_char_ = c;
            return;
        } else if (c == '_') {
            prev_char_ = c;
            return;
        } else {
            reset_num_acc(true);
        }
    } else {
        if (is_digit(c)) {
            in_num_ = true;
            num_sign_ = num_pending_minus_ ? -1 : 1;
            if (num_pending_dot_) {
                num_had_dot_ = true;
                num_int_acc_ = static_cast<double>(c - '0') * 0.1;
                num_frac_scale_ = 0.01;
            } else {
                num_had_dot_ = false;
                num_int_acc_ = static_cast<double>(c - '0');
                num_frac_scale_ = 0.1;
            }
            num_pending_minus_ = false;
            num_pending_dot_ = false;
            num_digits_ = 1;
            had_digit_in_token_ = true;
            prev_char_ = c;
            return;
        }
        if (c == '.' && !in_ident_ && prev_char_ != ')' && prev_char_ != ']') {
            num_pending_dot_ = true;
            // Preserve num_pending_minus_ across `-.5`!
            prev_char_ = c;
            return;
        }
        num_pending_dot_ = false;
        num_pending_minus_ = (c == '-' && prev_char_ != ')' && prev_char_ != ']');
    }

    // Start identifier if alphabetic / `_` / UTF-8 non-ASCII
    if (is_ident_start(b)) {
        in_ident_ = true;
        prev_char_ = c;
        return;
    }

    // 9. Comments & strings — gated on code/JSON context so prose apostrophes/#/`https://` never blind lexer!
    const bool code_ctx = in_code_or_json();
    const bool is_python = (st_.fence_lang_id == 1 || st_.parser_mode == kModeCoprocC);
    if (code_ctx) {
        if (c == '#' && (is_python || st_.fence_lang_id == 6 || st_.fence_lang_id == 0)) {
            st_.comment_state = kCommentLine;
            prev_char_ = c;
            return;
        }
        if (!is_python && prev_char_ == '/' && c == '/') {
            st_.comment_state = kCommentLine;
            prev_char_ = c;
            return;
        }
        if (!is_python && prev_char_ == '/' && c == '*') {
            st_.comment_state = kCommentBlock;
            prev_char_ = ' ';
            return;
        }
        if (c == '\'' || c == '"') {
            st_.string_state = (c == '\'') ? kStrSingle : kStrDouble;
            quote_open_run_ = 1;
            quote_open_ch_ = c;
            if (c == '"' && (st_.parser_mode == kModeToolCall || st_.fence_lang_id == 4 || st_.brace_depth > 0)) {
                if (st_.json_state == kJsonExpectKey) st_.json_state = kJsonInKey;
                else if (st_.json_state == kJsonExpectVal) st_.json_state = kJsonInVal;
            }
            prev_char_ = c;
            return;
        }
    }

    // 10. Brackets & JSON structural transitions
    if (c == '(') {
        if (st_.paren_depth < 15) ++st_.paren_depth;
        push_delim(1);
    } else if (c == ')') {
        if (st_.paren_depth > 0) --st_.paren_depth;
        else st_.underflow_error = 1;
        pop_delim(1);
    } else if (c == '[') {
        if (st_.bracket_depth < 15) ++st_.bracket_depth;
        push_delim(2);
    } else if (c == ']') {
        if (st_.bracket_depth > 0) --st_.bracket_depth;
        else st_.underflow_error = 1;
        pop_delim(2);
    } else if (c == '{') {
        if (st_.brace_depth < 15) ++st_.brace_depth;
        push_delim(3);
        if (st_.parser_mode == kModeToolCall || st_.fence_lang_id == 4) {
            st_.json_state = kJsonExpectKey;
        }
    } else if (c == '}') {
        if (st_.brace_depth > 0) --st_.brace_depth;
        else st_.underflow_error = 1;
        pop_delim(3);
        if (st_.brace_depth == 0 && (st_.parser_mode == kModeToolCall || st_.fence_lang_id == 4)) {
            st_.json_state = kJsonNone;
        }
    } else if (c == ':' && (st_.json_state == kJsonExpectColon || st_.json_state == kJsonInKey)) {
        st_.json_state = kJsonExpectVal;
    } else if (c == ',' && (st_.parser_mode == kModeToolCall || st_.fence_lang_id == 4) && st_.open_delim_top == 3) {
        // Only expect JSON key after `,` directly inside `{...}` (NOT inside JSON arrays `[...]`)!
        st_.json_state = kJsonExpectKey;
    }

    prev_char_ = c;
}

ShadowState IncrementalShadowLexer::step_token(uint16_t token_id, const uint8_t* bytes, size_t len) {
    num_just_ended_ = false;
    had_digit_in_token_ = false;
    bool had_num_before = in_num_;

    if (token_id >= 65472) {
        reset_num_acc(true);
        // Reset lexical glue state cleanly across control boundaries
        prev_char_ = ' ';
        in_ident_ = false;
        quote_open_run_ = 0;
        quote_close_run_ = 0;
        backtick_run_ = 0;
        st_.string_state = kStrNone;
        st_.escape_pending = 0;
        st_.comment_state = kCommentNone;

        if (token_id == kTokFrameClose && expect_opt_frame_close_) {
            expect_opt_frame_close_ = false;
        } else {
            expect_opt_frame_close_ = false;
            switch (token_id) {
                case kTokThinkOpen: push_mode(kModeThink); break;
                case kTokThinkClose: pop_mode(kModeThink); break;
                case kTokCOpen: push_mode(kModeCoprocC); break;
                case kTokCClose: pop_mode(kModeCoprocC); break;
                case kTokToolCallOpen:
                    push_mode(kModeToolCall);
                    st_.json_state = kJsonExpectKey;
                    break;
                case kTokToolCallClose:
                    pop_mode(kModeToolCall);
                    st_.json_state = kJsonNone;
                    break;
                case kTokToolRespOpen: push_mode(kModeToolResp); break;
                case kTokToolRespClose: pop_mode(kModeToolResp); break;
                case kTokFrameOpen: push_mode(kModeFrame); break;
                case kTokFrameClose: pop_mode(kModeFrame); break;
                case kTokRetOpen: push_mode(kModeRet); break;
                case kTokRetClose:
                    // Closing `</ret>` completes both `<ret>` and its enclosing `<frame>`!
                    pop_mode(kModeRet);
                    pop_mode(kModeFrame);
                    expect_opt_frame_close_ = true;
                    break;
                case kTokAbort:
                    pop_mode(kModeFrame);
                    expect_opt_frame_close_ = true;
                    break;
                case kTokPtrOpen: push_mode(kModePtr); break;
                case kTokPtrClose: pop_mode(kModePtr); break;
                case kTokKbRefOpen: push_mode(kModeKbRef); break;
                case kTokKbRefClose: pop_mode(kModeKbRef); break;
                default: break;
            }
        }
        st_.col_bucket = bucket_col(col_);
        st_.is_num_token = 0;
        st_.is_num_boundary = num_just_ended_ ? 1 : 0;
        if (num_just_ended_) {
            st_.num_kind = last_ended_kind_;
            st_.leading_zeros = last_ended_lz_;
            st_.num_sign = last_ended_sign_;
            st_.digit_count = last_ended_digits_;
            st_.causal_val = last_ended_val_;
        } else {
            st_.num_kind = kNumNone;
            st_.leading_zeros = 0;
            st_.num_sign = 0;
            st_.digit_count = 0;
            st_.causal_val = 0.0;
        }
        return st_;
    }

    expect_opt_frame_close_ = false;
    if (bytes) {
        for (size_t i = 0; i < len; ++i) {
            step_byte(bytes[i]);
        }
    }

    st_.col_bucket = bucket_col(col_);
    if (in_num_ && num_digits_ > 0) {
        double cv = current_num_val();
        st_.is_num_token = 1;
        st_.is_num_boundary = 0;
        if (num_is_version_) st_.num_kind = kNumTupleVersion;
        else if (num_is_hex_) st_.num_kind = kNumHex;
        else if (num_had_dot_ || num_had_exp_) st_.num_kind = kNumFloat;
        else st_.num_kind = kNumInt;
        st_.leading_zeros = num_leading_zero_ ? 1 : 0;
        st_.num_sign = (num_is_version_ || cv == 0.0) ? 0 : num_sign_;
        st_.digit_count = num_digits_;
        st_.causal_val = cv;
    } else if (num_just_ended_ && had_num_before && !had_digit_in_token_) {
        st_.is_num_token = 0;
        st_.is_num_boundary = 1;
        st_.num_kind = last_ended_kind_;
        st_.leading_zeros = last_ended_lz_;
        st_.num_sign = last_ended_sign_;
        st_.digit_count = last_ended_digits_;
        st_.causal_val = last_ended_val_;
    } else if (num_just_ended_) {
        st_.is_num_token = 1;
        st_.is_num_boundary = 1;
        st_.num_kind = last_ended_kind_;
        st_.leading_zeros = last_ended_lz_;
        st_.num_sign = last_ended_sign_;
        st_.digit_count = last_ended_digits_;
        st_.causal_val = last_ended_val_;
    } else {
        st_.is_num_token = 0;
        st_.is_num_boundary = 0;
        st_.num_kind = kNumNone;
        st_.leading_zeros = 0;
        st_.num_sign = 0;
        st_.digit_count = 0;
        st_.causal_val = 0.0;
    }

    return st_;
}

} // namespace core0::lexer

struct Core0ShadowLexerHandle {
    core0::lexer::IncrementalShadowLexer lexer;
};

static bool validate_packed_inputs(
    const uint16_t* token_ids,
    const uint8_t* flat_bytes,
    const uint32_t* offsets,
    size_t n_tokens) {
    if (n_tokens == 0) return true;
    if (!token_ids || !offsets) return false;
    if (offsets[0] != 0u) return false;
    for (size_t i = 0; i < n_tokens; ++i) {
        if (offsets[i + 1] < offsets[i]) return false;
        if (offsets[i + 1] > offsets[i] && !flat_bytes) return false;
    }
    return true;
}

extern "C" {

Core0ShadowLexerHandle* shadow_lexer_create() {
    try {
        return new Core0ShadowLexerHandle();
    } catch (...) {
        return nullptr;
    }
}

void shadow_lexer_destroy(Core0ShadowLexerHandle* handle) {
    delete handle;
}

void shadow_lexer_reset(Core0ShadowLexerHandle* handle) {
    if (handle) handle->lexer.reset();
}

int32_t shadow_lexer_run_sequence(
    Core0ShadowLexerHandle* handle,
    const uint16_t* token_ids,
    const uint8_t* flat_bytes,
    const uint32_t* offsets,
    size_t n_tokens,
    core0::lexer::ShadowState* out_states) {
    try {
        if (!handle || (!out_states && n_tokens > 0)) return -1;
        if (!validate_packed_inputs(token_ids, flat_bytes, offsets, n_tokens)) return -1;
        handle->lexer.reset();
        for (size_t i = 0; i < n_tokens; ++i) {
            uint32_t s = offsets[i];
            uint32_t e = offsets[i + 1];
            const uint8_t* ptr = (e > s) ? (flat_bytes + s) : nullptr;
            out_states[i] = handle->lexer.step_token(token_ids[i], ptr, static_cast<size_t>(e - s));
        }
        return static_cast<int32_t>(n_tokens);
    } catch (...) {
        return -1;
    }
}

double shadow_lexer_bench_ns_per_tok(
    Core0ShadowLexerHandle* handle,
    const uint16_t* token_ids,
    const uint8_t* flat_bytes,
    const uint32_t* offsets,
    size_t n_tokens,
    int32_t iters) {
    try {
        if (!handle || n_tokens == 0 || iters <= 0) return -1.0;
        if (!validate_packed_inputs(token_ids, flat_bytes, offsets, n_tokens)) return -1.0;
        volatile uint8_t sink = 0;
        for (int w = 0; w < 8; ++w) {
            handle->lexer.reset();
            for (size_t i = 0; i < n_tokens; ++i) {
                uint32_t s = offsets[i], e = offsets[i + 1];
                const uint8_t* ptr = (e > s) ? (flat_bytes + s) : nullptr;
                sink ^= handle->lexer.step_token(token_ids[i], ptr, e - s).paren_depth;
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int32_t it = 0; it < iters; ++it) {
            handle->lexer.reset();
            for (size_t i = 0; i < n_tokens; ++i) {
                uint32_t s = offsets[i], e = offsets[i + 1];
                const uint8_t* ptr = (e > s) ? (flat_bytes + s) : nullptr;
                sink ^= handle->lexer.step_token(token_ids[i], ptr, e - s).paren_depth;
            }
        }
        double total_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        (void)sink;
        return total_ns / (static_cast<double>(iters) * static_cast<double>(n_tokens));
    } catch (...) {
        return -1.0;
    }
}

} // extern "C"
