// SPDX-License-Identifier: Apache-2.0
// Core 0 Stage C2: Native C++17 Real-Time `<c>` Python-Math Coprocessor REPL
// Lexer, Parser, AST, Sandboxed Evaluator, `m.*` Namespace & Flat C ABI.

#include "coproc_c_internal.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace core0::coproc {

using namespace detail;

namespace {

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

size_t utf8_codepoint_len(const std::string& s) {
    size_t cnt = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0u) != 0x80u) ++cnt;
    }
    return cnt;
}

std::string utf8_truncate_codepoints(const std::string& s, size_t max_cp) {
    size_t cp = 0;
    size_t i = 0;
    while (i < s.size() && cp < max_cp) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t adv = 1;
        if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) adv = 2;
        else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) adv = 3;
        else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) adv = 4;
        i += adv;
        ++cp;
    }
    return s.substr(0, i);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            ++i;
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        } else {
            // Full RFC 3629 UTF-8 validation (rejects overlongs & UTF-16 surrogates U+D800..U+DFFF);
            // escape any invalid raw byte as \u00XX so JSON stays 100% valid UTF-8!
            size_t seq = 0;
            if ((c & 0xE0u) == 0xC0u && c >= 0xC2u && i + 1 < s.size()) {
                unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
                if ((b1 & 0xC0u) == 0x80u) seq = 2;
            } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
                unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
                unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
                bool b1_ok = (b1 & 0xC0u) == 0x80u &&
                             (c != 0xE0u || b1 >= 0xA0u) &&
                             (c != 0xEDu || b1 <= 0x9Fu);
                if (b1_ok && (b2 & 0xC0u) == 0x80u) seq = 3;
            } else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u && i + 3 < s.size()) {
                unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
                unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
                unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
                bool b1_ok = (b1 & 0xC0u) == 0x80u &&
                             (c != 0xF0u || b1 >= 0x90u) &&
                             (c != 0xF4u || b1 <= 0x8Fu);
                if (b1_ok && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) seq = 4;
            }
            if (seq > 0) {
                out.append(s, i, seq);
                i += seq;
            } else {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
                ++i;
            }
        }
    }
    out.push_back('"');
    return out;
}

std::string python_string_repr(const std::string& s) {
    bool has_single = (s.find('\'') != std::string::npos);
    bool has_double = (s.find('"') != std::string::npos);
    char q = (has_single && !has_double) ? '"' : '\'';
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back(q);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == static_cast<unsigned char>(q)) { out.push_back('\\'); out.push_back(q); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20u || c == 0x7Fu) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back(q);
    return out;
}

std::string strip_ws(const std::string& s) {
    size_t l = 0;
    while (l < s.size() && std::isspace(static_cast<unsigned char>(s[l]))) ++l;
    size_t r = s.size();
    while (r > l && std::isspace(static_cast<unsigned char>(s[r - 1]))) --r;
    return s.substr(l, r - l);
}

bool is_obs_arrow_line(const std::string& ln) {
    size_t i = 0;
    while (i < ln.size() && (ln[i] == ' ' || ln[i] == '\t')) ++i;
    return i + 1 < ln.size() && ln[i] == '=' && ln[i + 1] == '>';
}

// ---------------------------------------------------------------------------
// AST Nodes
// ---------------------------------------------------------------------------

struct Expr;
struct Stmt;
using ExprPtr = std::shared_ptr<Expr>;
using StmtPtr = std::shared_ptr<Stmt>;

struct CompGen {
    ExprPtr target;
    ExprPtr iter;
    std::vector<ExprPtr> ifs;
};

struct CallArg {
    bool is_starred = false;
    std::string kw_name; // empty for positional
    ExprPtr value;
};

enum class ExprKind {
    NoneLit, BoolLit, IntLit, FloatLit, StrLit, FStr,
    Name, ListLit, TupleLit, SetLit, DictLit,
    UnaryOp, BinOp, BoolOp, Compare, IfExp,
    Subscript, Slice, Attr, Call, Lambda,
    ListComp, SetComp, DictComp, GenExp
};

struct Expr {
    ExprKind kind = ExprKind::NoneLit;
    bool bval = false;
    BigInt ival;
    double fval = 0.0;
    std::string sval; // Name, StrLit, op name, attr name
    std::vector<ExprPtr> elts; // List/Tuple/Set/BoolOp/FStr parts/Dict keys
    std::vector<ExprPtr> vals; // Dict values / Compare comparators / Lambda defaults
    std::vector<std::string> ops; // Compare ops / Lambda param names / FStr specs
    std::vector<bool> fstr_is_expr; // For FStr
    ExprPtr a, b, c; // UnaryOp(a), BinOp(a,b), IfExp(a=test,b=body,c=orelse), Subscript(a=obj,b=idx), Slice(a,b,c), Attr(a), Call(a=func), Lambda(a=body)
    std::vector<CallArg> args;
    std::vector<CompGen> gens;
};

enum class StmtKind {
    ExprStmt, Assign, AugAssign, Del, Assert, Raise, Try,
    Pass, Break, Continue, Return, If, For, While, FuncDef
};

struct ExceptClause {
    ExprPtr exc_type; // nullptr for bare except
    std::string var_name;
    std::vector<StmtPtr> body;
};

struct Stmt {
    StmtKind kind = StmtKind::Pass;
    int start_line = 1;
    int end_line = 1;
    std::string op; // AugAssign op, FuncDef name
    ExprPtr expr; // ExprStmt, Assign rhs, AugAssign rhs, Assert test, Raise exc, Return val, If test, While test, For iter
    ExprPtr expr2; // Assert msg, AugAssign target, For target
    std::vector<ExprPtr> targets; // Assign/Del targets, FuncDef defaults
    std::vector<std::string> params; // FuncDef params
    std::vector<StmtPtr> body;
    std::vector<StmtPtr> orelse;
    std::vector<StmtPtr> finalbody;
    std::vector<ExceptClause> handlers;
};

// ---------------------------------------------------------------------------
// Dynamic Runtime Value
// ---------------------------------------------------------------------------

struct Value;
struct UserFunc;
using ValueList = std::vector<Value>;
using DictEntries = std::vector<std::pair<Value, Value>>;
using EnvMap = std::unordered_map<std::string, Value>;

struct RangeVal {
    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;
    int64_t length() const {
        __int128 st = start, sp = stop, sd = step;
        if (sd > 0) {
            if (sp <= st) return 0;
            __int128 len = (sp - st - 1) / sd + 1;
            return len > std::numeric_limits<int64_t>::max()
                       ? std::numeric_limits<int64_t>::max()
                       : static_cast<int64_t>(len);
        }
        if (sp >= st) return 0;
        __int128 len = (st - sp - 1) / (-sd) + 1;
        return len > std::numeric_limits<int64_t>::max()
                   ? std::numeric_limits<int64_t>::max()
                   : static_cast<int64_t>(len);
    }
    int64_t at(int64_t i) const {
        __int128 val = static_cast<__int128>(start) +
                       static_cast<__int128>(i) * static_cast<__int128>(step);
        return static_cast<int64_t>(val);
    }
};

// Locale-independent C++17 float parser (never throws std::out_of_range on subnormal underflow)
double parse_double_c_locale(const std::string& s, bool allow_inf_overflow) {
    if (s.empty()) throw_coproc("Empty float literal");
    double val = 0.0;
    const char* first = s.data();
    const char* last = first + s.size();
    if (*first == '+') ++first;
    auto [ptr, ec] = std::from_chars(first, last, val);
    if (ec == std::errc::result_out_of_range) {
        if (val == 0.0) return 0.0;
        if (allow_inf_overflow) {
            return (s[0] == '-') ? -std::numeric_limits<double>::infinity()
                                 : std::numeric_limits<double>::infinity();
        }
        throw_coproc("Float overflow in host JSON");
    }
    if (ec != std::errc{} || ptr != last) {
        throw_coproc("Invalid float literal");
    }
    return val;
}

// Output-boundary delimiter sanitizer for C++17 `<c>` REPL observations/prints/errors.
// Guarantees no emitted line can break out of `<c>...</c>` or forge `=>` / `<tool_call>` / `<|...|>` tokens.
std::string sanitize_repl_output_boundary(const std::string& raw) {
    if (raw.find_first_of("<>=|") == std::string::npos) return raw;
    std::string s = raw;
    auto replace_ci = [](std::string& str, const std::string& needle, const std::string& repl) {
        std::string low;
        low.reserve(str.size());
        for (unsigned char c : str) low.push_back(static_cast<char>(std::tolower(c)));
        std::string nlow;
        nlow.reserve(needle.size());
        for (unsigned char c : needle) nlow.push_back(static_cast<char>(std::tolower(c)));
        size_t pos = 0;
        while ((pos = low.find(nlow, pos)) != std::string::npos) {
            str.replace(pos, needle.size(), repl);
            low.replace(pos, needle.size(), repl.size(), ' ');
            pos += repl.size();
        }
    };
    replace_ci(s, "=>", "= >");
    replace_ci(s, "</c>", "[ESC_TAG:/c]");
    replace_ci(s, "<c>", "[ESC_TAG:c]");
    replace_ci(s, "<tool_call>", "[ESC_TAG:tool_call]");
    replace_ci(s, "</tool_call>", "[ESC_TAG:/tool_call]");
    replace_ci(s, "<tool_response>", "[ESC_TAG:tool_response]");
    replace_ci(s, "</tool_response>", "[ESC_TAG:/tool_response]");
    replace_ci(s, "<kb_ref>", "[ESC_TAG:kb_ref]");
    replace_ci(s, "</kb_ref>", "[ESC_TAG:/kb_ref]");
    replace_ci(s, "<think>", "[ESC_TAG:think]");
    replace_ci(s, "</think>", "[ESC_TAG:/think]");
    replace_ci(s, "<obs>", "[ESC_TAG:obs]");
    replace_ci(s, "</obs>", "[ESC_TAG:/obs]");
    replace_ci(s, "<|", "[|");
    replace_ci(s, "|>", "|]");
    return s;
}

struct BoundMethod {
    std::shared_ptr<Value> obj;
    std::string method;
};

struct ExcInstance {
    std::string type_name;
    std::string msg;
};

enum class ValKind {
    None, Bool, Int, Rat, Float, Str,
    List, Tuple, Dict, Set, Range,
    Func, Builtin, BoundMethod, MathNS, HostNS,
    ExcClass, ExcInst
};

inline bool is_protected_ns_name(const std::string& name) {
    return name == "m" || name == "kb" || name == "sym";
}

struct Value {
    ValKind kind = ValKind::None;
    bool bval = false;
    BigInt ival;
    BigRat rval;
    double fval = 0.0;
    std::string sval; // Str, Builtin name, ExcClass name
    std::shared_ptr<ValueList> list_ptr;
    std::shared_ptr<DictEntries> dict_ptr;
    RangeVal range_val;
    std::shared_ptr<UserFunc> func_ptr;
    BoundMethod bound;
    ExcInstance exc;

    static Value make_none() { return Value{}; }
    static Value make_bool(bool b) { Value v; v.kind = ValKind::Bool; v.bval = b; return v; }
    static Value make_int(BigInt i) { Value v; v.kind = ValKind::Int; v.ival = std::move(i); return v; }
    static Value make_int64(int64_t i) { return make_int(BigInt(i)); }
    static Value make_rat(BigRat r) { Value v; v.kind = ValKind::Rat; v.rval = std::move(r); return v; }
    static Value make_float(double f) { Value v; v.kind = ValKind::Float; v.fval = f; return v; }
    static Value make_str(std::string s) { Value v; v.kind = ValKind::Str; v.sval = std::move(s); return v; }
    static Value make_list(ValueList xs = {}) {
        Value v; v.kind = ValKind::List; v.list_ptr = std::make_shared<ValueList>(std::move(xs)); return v;
    }
    static Value make_tuple(ValueList xs = {}) {
        Value v; v.kind = ValKind::Tuple; v.list_ptr = std::make_shared<ValueList>(std::move(xs)); return v;
    }
    static Value make_set(ValueList xs = {}) {
        Value v; v.kind = ValKind::Set; v.list_ptr = std::make_shared<ValueList>(std::move(xs)); return v;
    }
    static Value make_dict(DictEntries xs = {}) {
        Value v; v.kind = ValKind::Dict; v.dict_ptr = std::make_shared<DictEntries>(std::move(xs)); return v;
    }
    static Value make_range(RangeVal r) { Value v; v.kind = ValKind::Range; v.range_val = r; return v; }
    static Value make_func(std::shared_ptr<UserFunc> f) { Value v; v.kind = ValKind::Func; v.func_ptr = std::move(f); return v; }
    static Value make_builtin(std::string n) { Value v; v.kind = ValKind::Builtin; v.sval = std::move(n); return v; }
    static Value make_bound(const Value& obj, std::string m) {
        Value v; v.kind = ValKind::BoundMethod;
        v.bound.obj = std::make_shared<Value>(obj);
        v.bound.method = std::move(m);
        return v;
    }
    static Value make_math_ns() { Value v; v.kind = ValKind::MathNS; return v; }
    static Value make_host_ns(std::string ns) { Value v; v.kind = ValKind::HostNS; v.sval = std::move(ns); return v; }
    static Value make_exc_class(std::string n) { Value v; v.kind = ValKind::ExcClass; v.sval = std::move(n); return v; }
    static Value make_exc_inst(std::string t, std::string m) {
        Value v; v.kind = ValKind::ExcInst; v.exc = {std::move(t), std::move(m)}; return v;
    }
};

struct UserFunc {
    std::string name;
    std::vector<std::string> params;
    std::vector<Value> defaults;
    bool is_lambda = false;
    ExprPtr lambda_body;
    std::vector<StmtPtr> body;
    // Non-cyclic captured locals (top-level globals resolved dynamically in session env)
    EnvMap captured_locals;
};

struct BreakSignal {};
struct ContinueSignal {};
struct ReturnSignal { Value value; };

// ---------------------------------------------------------------------------
// Value Helpers: Truthiness, Equality, Ordering, Formatting
// ---------------------------------------------------------------------------

bool is_numeric(const Value& v) {
    return v.kind == ValKind::Bool || v.kind == ValKind::Int || v.kind == ValKind::Rat || v.kind == ValKind::Float;
}

bool is_exact_int_or_bool(const Value& v) {
    return v.kind == ValKind::Int || v.kind == ValKind::Bool;
}

bool is_exact_scalar(const Value& v) {
    return v.kind == ValKind::Int || v.kind == ValKind::Rat;
}

BigInt as_bigint(const Value& v) {
    if (v.kind == ValKind::Int) return v.ival;
    if (v.kind == ValKind::Bool) return BigInt(v.bval ? 1 : 0);
    throw_py("TypeError", "Expected integer");
    return BigInt(0);
}

BigRat as_bigrat(const Value& v) {
    if (v.kind == ValKind::Rat) return v.rval;
    if (v.kind == ValKind::Int) return BigRat(v.ival);
    if (v.kind == ValKind::Bool) return BigRat(v.bval ? 1 : 0);
    if (v.kind == ValKind::Float) return BigRat::from_double_str(v.fval);
    throw_py("TypeError", "Expected numeric value");
    return BigRat(0);
}

double as_double(const Value& v) {
    if (v.kind == ValKind::Float) return v.fval;
    if (v.kind == ValKind::Int) return v.ival.to_double();
    if (v.kind == ValKind::Bool) return v.bval ? 1.0 : 0.0;
    if (v.kind == ValKind::Rat) return v.rval.to_double();
    throw_py("TypeError", "Expected numeric value");
    return 0.0;
}

int64_t as_int64(const Value& v) {
    return as_bigint(v).to_int64();
}

bool is_truthy(const Value& v) {
    switch (v.kind) {
        case ValKind::None: return false;
        case ValKind::Bool: return v.bval;
        case ValKind::Int: return !v.ival.is_zero();
        case ValKind::Rat: return !v.rval.is_zero();
        case ValKind::Float: return v.fval != 0.0;
        case ValKind::Str: return !v.sval.empty();
        case ValKind::List:
        case ValKind::Tuple:
        case ValKind::Set: return !v.list_ptr->empty();
        case ValKind::Dict: return !v.dict_ptr->empty();
        case ValKind::Range: return v.range_val.length() > 0;
        default: return true;
    }
}

bool val_equal_impl(const Value& a, const Value& b, int depth, int& ops);
int val_compare_impl(const Value& a, const Value& b, int depth, int& ops);

bool val_equal(const Value& a, const Value& b) {
    int ops = 0;
    return val_equal_impl(a, b, 0, ops);
}

int val_compare(const Value& a, const Value& b) {
    int ops = 0;
    return val_compare_impl(a, b, 0, ops);
}

bool val_equal_impl(const Value& a, const Value& b, int depth, int& ops) {
    if (++ops > 50000) throw_step_limit("Comparison budget exceeded");
    if (depth > kMaxRecursionDepth) throw_coproc("Comparison recursion depth exceeded");
    if (is_numeric(a) && is_numeric(b)) {
        if (a.kind == ValKind::Float || b.kind == ValKind::Float) {
            return as_double(a) == as_double(b);
        }
        if (a.kind == ValKind::Rat || b.kind == ValKind::Rat) {
            return as_bigrat(a) == as_bigrat(b);
        }
        return as_bigint(a) == as_bigint(b);
    }
    if (a.kind != b.kind) return false;
    switch (a.kind) {
        case ValKind::None: return true;
        case ValKind::Str: return a.sval == b.sval;
        case ValKind::List:
        case ValKind::Tuple: {
            if (a.list_ptr->size() != b.list_ptr->size()) return false;
            for (size_t i = 0; i < a.list_ptr->size(); ++i) {
                if (!val_equal_impl((*a.list_ptr)[i], (*b.list_ptr)[i], depth + 1, ops)) return false;
            }
            return true;
        }
        case ValKind::Set: {
            if (a.list_ptr->size() != b.list_ptr->size()) return false;
            for (const auto& x : *a.list_ptr) {
                bool found = false;
                for (const auto& y : *b.list_ptr) {
                    if (val_equal_impl(x, y, depth + 1, ops)) { found = true; break; }
                }
                if (!found) return false;
            }
            return true;
        }
        case ValKind::Dict: {
            if (a.dict_ptr->size() != b.dict_ptr->size()) return false;
            for (const auto& [k, v] : *a.dict_ptr) {
                bool found = false;
                for (const auto& [bk, bv] : *b.dict_ptr) {
                    if (val_equal_impl(k, bk, depth + 1, ops)) {
                        if (!val_equal_impl(v, bv, depth + 1, ops)) return false;
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
            return true;
        }
        case ValKind::Range:
            return a.range_val.start == b.range_val.start &&
                   a.range_val.stop == b.range_val.stop &&
                   a.range_val.step == b.range_val.step;
        case ValKind::ExcClass:
        case ValKind::Builtin:
        case ValKind::HostNS: return a.sval == b.sval;
        case ValKind::MathNS: return true;
        case ValKind::Func: return a.func_ptr.get() == b.func_ptr.get();
        default: return false;
    }
}

int val_compare_impl(const Value& a, const Value& b, int depth, int& ops) {
    if (++ops > 50000) throw_step_limit("Comparison budget exceeded");
    if (depth > kMaxRecursionDepth) throw_coproc("Comparison recursion depth exceeded");
    if (is_numeric(a) && is_numeric(b)) {
        if (a.kind == ValKind::Float || b.kind == ValKind::Float) {
            double da = as_double(a), db = as_double(b);
            if (std::isnan(da) || std::isnan(db)) throw_py("TypeError", "cannot order NaN");
            return da < db ? -1 : (da > db ? 1 : 0);
        }
        if (a.kind == ValKind::Rat || b.kind == ValKind::Rat) {
            return as_bigrat(a).cmp(as_bigrat(b));
        }
        return as_bigint(a).cmp(as_bigint(b));
    }
    if (a.kind == ValKind::Str && b.kind == ValKind::Str) {
        return a.sval < b.sval ? -1 : (a.sval > b.sval ? 1 : 0);
    }
    if ((a.kind == ValKind::List && b.kind == ValKind::List) ||
        (a.kind == ValKind::Tuple && b.kind == ValKind::Tuple)) {
        size_t n = std::min(a.list_ptr->size(), b.list_ptr->size());
        for (size_t i = 0; i < n; ++i) {
            int c = val_compare_impl((*a.list_ptr)[i], (*b.list_ptr)[i], depth + 1, ops);
            if (c != 0) return c;
        }
        return a.list_ptr->size() < b.list_ptr->size() ? -1 :
               (a.list_ptr->size() > b.list_ptr->size() ? 1 : 0);
    }
    throw_py("TypeError", "Unorderable types in comparison");
}

void format_inner_budget(const Value& v, std::string& out, size_t max_bytes, int depth = 0) {
    if (out.size() >= max_bytes) return;
    if (depth > 16) { out += "..."; return; }
    switch (v.kind) {
        case ValKind::None: out += "None"; return;
        case ValKind::Bool: out += (v.bval ? "True" : "False"); return;
        case ValKind::Int: out += v.ival.to_string(); return;
        case ValKind::Rat: out += v.rval.to_string(); return;
        case ValKind::Float: out += format_double_g10(v.fval); return;
        case ValKind::Str: {
            if (v.sval.size() > max_bytes) {
                out += python_string_repr(utf8_truncate_codepoints(v.sval, max_bytes));
            } else {
                out += python_string_repr(v.sval);
            }
            return;
        }
        case ValKind::List: {
            out.push_back('[');
            for (size_t i = 0; i < v.list_ptr->size(); ++i) {
                if (out.size() >= max_bytes) { out += "..."; break; }
                if (i > 0) out += ", ";
                format_inner_budget((*v.list_ptr)[i], out, max_bytes, depth + 1);
            }
            out.push_back(']');
            return;
        }
        case ValKind::Tuple: {
            out.push_back('(');
            for (size_t i = 0; i < v.list_ptr->size(); ++i) {
                if (out.size() >= max_bytes) { out += "..."; break; }
                if (i > 0) out += ", ";
                format_inner_budget((*v.list_ptr)[i], out, max_bytes, depth + 1);
            }
            if (v.list_ptr->size() == 1) out.push_back(',');
            out.push_back(')');
            return;
        }
        case ValKind::Set: {
            if (v.list_ptr->empty()) { out += "set()"; return; }
            const auto& items = *v.list_ptr;
            // Sort indices (never moves Value objects in-place -> 0 null-ptr deref if comparator throws!)
            std::vector<size_t> order(items.size());
            for (size_t i = 0; i < items.size(); ++i) order[i] = i;
            try {
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return val_compare(items[a], items[b]) < 0;
                });
            } catch (...) {
                for (size_t i = 0; i < items.size(); ++i) order[i] = i;
            }
            out.push_back('{');
            for (size_t i = 0; i < order.size(); ++i) {
                if (out.size() >= max_bytes) { out += "..."; break; }
                if (i > 0) out += ", ";
                format_inner_budget(items[order[i]], out, max_bytes, depth + 1);
            }
            out.push_back('}');
            return;
        }
        case ValKind::Dict: {
            out.push_back('{');
            for (size_t i = 0; i < v.dict_ptr->size(); ++i) {
                if (out.size() >= max_bytes) { out += "..."; break; }
                if (i > 0) out += ", ";
                format_inner_budget((*v.dict_ptr)[i].first, out, max_bytes, depth + 1);
                out += ": ";
                format_inner_budget((*v.dict_ptr)[i].second, out, max_bytes, depth + 1);
            }
            out.push_back('}');
            return;
        }
        case ValKind::Range:
            out += "range(" + std::to_string(v.range_val.start) + ", " +
                   std::to_string(v.range_val.stop);
            if (v.range_val.step != 1) out += ", " + std::to_string(v.range_val.step);
            out.push_back(')');
            return;
        case ValKind::ExcInst:
            out += v.exc.type_name + "(" + python_string_repr(v.exc.msg) + ")";
            return;
        case ValKind::Func: out += "<function " + v.func_ptr->name + ">"; return;
        case ValKind::Builtin: out += "<builtin " + v.sval + ">"; return;
        case ValKind::MathNS: out += "<MathNamespace>"; return;
        case ValKind::HostNS: out += "<HostNamespace:" + v.sval + ">"; return;
        case ValKind::ExcClass: out += "<class '" + v.sval + "'>"; return;
        case ValKind::BoundMethod: out += "<method " + v.bound.method + ">"; return;
    }
    out += "None";
}

std::string format_inner(const Value& v, size_t max_bytes = 4096) {
    std::string out;
    format_inner_budget(v, out, max_bytes, 0);
    return out;
}

std::string value_to_print_str(const Value& v) {
    if (v.kind == ValKind::Str) return v.sval;
    if (v.kind == ValKind::Rat) return v.rval.to_string();
    if (v.kind == ValKind::ExcInst) return v.exc.msg;
    return format_inner(v);
}

std::string format_value(const Value& val, size_t max_chars, bool is_assignment) {
    std::string s = format_inner(val, std::max<size_t>(max_chars * 4 + 32, 512));
    size_t cp_len = utf8_codepoint_len(s);
    if (is_assignment && cp_len > kAssignEchoMaxChars) {
        if (val.kind == ValKind::Str) return "<str len=" + std::to_string(utf8_codepoint_len(val.sval)) + ">";
        if (val.kind == ValKind::List) return "<list len=" + std::to_string(val.list_ptr->size()) + ">";
        if (val.kind == ValKind::Dict) return "<dict len=" + std::to_string(val.dict_ptr->size()) + ">";
        if (val.kind == ValKind::Tuple) return "<tuple len=" + std::to_string(val.list_ptr->size()) + ">";
        if (val.kind == ValKind::Set) return "<set len=" + std::to_string(val.list_ptr->size()) + ">";
    }
    if (cp_len > max_chars) {
        return utf8_truncate_codepoints(s, max_chars - 3) + "...";
    }
    return s;
}

bool is_hashable(const Value& v, int depth = 0) {
    if (depth > kMaxRecursionDepth) return false;
    if (v.kind == ValKind::List || v.kind == ValKind::Dict || v.kind == ValKind::Set) return false;
    if (v.kind == ValKind::Tuple) {
        for (const auto& el : *v.list_ptr) {
            if (!is_hashable(el, depth + 1)) return false;
        }
    }
    return true;
}

bool contains_ptr(const Value& container, const void* target_ptr, int depth = 0) {
    if (depth > kMaxRecursionDepth) return true;
    if (container.kind == ValKind::List || container.kind == ValKind::Tuple || container.kind == ValKind::Set) {
        if (container.list_ptr.get() == target_ptr) return true;
        for (const auto& el : *container.list_ptr) {
            if (contains_ptr(el, target_ptr, depth + 1)) return true;
        }
    } else if (container.kind == ValKind::Dict) {
        if (container.dict_ptr.get() == target_ptr) return true;
        for (const auto& [k, v] : *container.dict_ptr) {
            if (contains_ptr(k, target_ptr, depth + 1) || contains_ptr(v, target_ptr, depth + 1)) return true;
        }
    } else if (container.kind == ValKind::BoundMethod && container.bound.obj) {
        if (contains_ptr(*container.bound.obj, target_ptr, depth + 1)) return true;
    } else if (container.kind == ValKind::Func && container.func_ptr) {
        for (const auto& [_, cv] : container.func_ptr->captured_locals) {
            if (contains_ptr(cv, target_ptr, depth + 1)) return true;
        }
        for (const auto& dv : container.func_ptr->defaults) {
            if (contains_ptr(dv, target_ptr, depth + 1)) return true;
        }
    }
    return false;
}

void dict_set(DictEntries& entries, const Value& key, const Value& val) {
    if (!is_hashable(key)) throw_py("TypeError", "unhashable type as dict key");
    if (contains_ptr(key, &entries) || contains_ptr(val, &entries)) {
        throw_sandbox("Cyclic container reference not allowed");
    }
    for (auto& kv : entries) {
        if (val_equal(kv.first, key)) {
            kv.second = val;
            return;
        }
    }
    if (static_cast<int64_t>(entries.size()) >= kMaxContainerRep) {
        throw_sandbox("Dict exceeds sandbox size limit");
    }
    entries.emplace_back(key, val);
}

Value* dict_find(DictEntries& entries, const Value& key) {
    if (!is_hashable(key)) throw_py("TypeError", "unhashable type as dict key");
    for (auto& kv : entries) {
        if (val_equal(kv.first, key)) return &kv.second;
    }
    return nullptr;
}

void set_insert(ValueList& entries, const Value& item) {
    if (!is_hashable(item)) throw_py("TypeError", "unhashable type in set");
    if (contains_ptr(item, &entries)) {
        throw_sandbox("Cyclic container reference not allowed");
    }
    for (const auto& x : entries) {
        if (val_equal(x, item)) return;
    }
    if (static_cast<int64_t>(entries.size()) >= kMaxContainerRep) {
        throw_sandbox("Set exceeds sandbox size limit");
    }
    entries.push_back(item);
}

ValueList materialize_iterable(const Value& v) {
    if (v.kind == ValKind::List || v.kind == ValKind::Tuple || v.kind == ValKind::Set) {
        return *v.list_ptr;
    }
    if (v.kind == ValKind::Dict) {
        ValueList out;
        out.reserve(v.dict_ptr->size());
        for (const auto& kv : *v.dict_ptr) out.push_back(kv.first);
        return out;
    }
    if (v.kind == ValKind::Range) {
        int64_t n = v.range_val.length();
        if (n > kMaxRangeLen) throw_sandbox("range length exceeds limit");
        ValueList out;
        out.reserve(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            out.push_back(Value::make_int64(v.range_val.at(i)));
        }
        return out;
    }
    if (v.kind == ValKind::Str) {
        ValueList out;
        const std::string& s = v.sval;
        for (size_t i = 0; i < s.size(); ) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            size_t len = 1;
            if ((c & 0xE0u) == 0xC0u) len = 2;
            else if ((c & 0xF0u) == 0xE0u) len = 3;
            else if ((c & 0xF8u) == 0xF0u) len = 4;
            if (i + len > s.size()) len = 1;
            out.push_back(Value::make_str(s.substr(i, len)));
            i += len;
        }
        return out;
    }
    throw_py("TypeError", "Object is not iterable");
    return {};
}

// ---------------------------------------------------------------------------
// Indentation-Aware Python-Subset Lexer
// ---------------------------------------------------------------------------

enum class TokKind {
    Eof, Newline, Indent, Dedent,
    Ident, Int, Float, Str, FStr,
    Op, // + - * ** / // % @ & | ^ ~ << >> == != < <= > >= = += -= ... := ( ) [ ] { } , : . ;
    Kw
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string text;
    int line = 1;
    int int_base = 10;
};

static const std::set<std::string> kKeywords = {
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield"
};

static const std::set<std::string> kForbiddenKeywords = {
    "import", "from", "class", "async", "await", "with", "global", "nonlocal", "yield"
};

std::string parse_string_literal(const std::string& src, size_t& i, bool is_raw, int line) {
    char q = src[i];
    bool triple = (i + 2 < src.size() && src[i + 1] == q && src[i + 2] == q);
    i += triple ? 3 : 1;
    std::string out;
    while (i < src.size()) {
        if (triple) {
            if (i + 2 < src.size() && src[i] == q && src[i + 1] == q && src[i + 2] == q) {
                i += 3;
                return out;
            }
        } else {
            if (src[i] == q) {
                ++i;
                return out;
            }
            if (src[i] == '\n') {
                throw_py("SyntaxError", "unterminated string literal at line " + std::to_string(line));
            }
        }
        if (src[i] == '\\' && i + 1 < src.size()) {
            if (is_raw) {
                out.push_back(src[i]);
                out.push_back(src[i + 1]);
                i += 2;
                continue;
            }
            ++i;
            char esc = src[i++];
            switch (esc) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case '\\': out.push_back('\\'); break;
                case '\'': out.push_back('\''); break;
                case '"': out.push_back('"'); break;
                case '0': out.push_back('\0'); break;
                case '\n': break; // line continuation
                case 'x': {
                    if (i + 1 < src.size() && std::isxdigit(static_cast<unsigned char>(src[i])) &&
                        std::isxdigit(static_cast<unsigned char>(src[i + 1]))) {
                        unsigned v = static_cast<unsigned>(std::stoul(src.substr(i, 2), nullptr, 16));
                        if (v < 0x80u) {
                            out.push_back(static_cast<char>(v));
                        } else {
                            // Encode U+00NN as valid 2-byte UTF-8 (matching Python str '\xNN')
                            out.push_back(static_cast<char>(0xC0u | (v >> 6)));
                            out.push_back(static_cast<char>(0x80u | (v & 0x3Fu)));
                        }
                        i += 2;
                    } else {
                        throw_py("SyntaxError", "invalid \\x escape");
                    }
                    break;
                }
                default:
                    out.push_back('\\');
                    out.push_back(esc);
                    break;
            }
        } else {
            out.push_back(src[i++]);
        }
    }
    throw_py("SyntaxError", "unterminated string literal");
    return out;
}

std::vector<Token> tokenize(const std::string& src) {
    if (src.size() > 65536) throw_sandbox("Source block exceeds 64 KiB limit");
    std::vector<Token> toks;
    std::vector<int> indent_stack = {0};
    int paren_depth = 0;
    int line = 1;
    size_t i = 0;
    bool at_line_start = true;

    while (i < src.size()) {
        if (toks.size() > 16384) throw_sandbox("Token count exceeds sandbox limit (16384)");
        if (at_line_start) {
            at_line_start = false;
            if (paren_depth == 0) {
                int col = 0;
                size_t j = i;
                while (j < src.size() && (src[j] == ' ' || src[j] == '\t')) {
                    col += (src[j] == '\t') ? 4 : 1;
                    ++j;
                }
                if (j >= src.size() || src[j] == '\n' || src[j] == '\r' || src[j] == '#') {
                    // Blank or comment-only line
                    while (j < src.size() && src[j] != '\n') ++j;
                    if (j < src.size() && src[j] == '\n') { ++j; ++line; }
                    i = j;
                    at_line_start = true;
                    continue;
                }
                i = j;
                if (col > indent_stack.back()) {
                    indent_stack.push_back(col);
                    toks.push_back({TokKind::Indent, "", line, 10});
                } else {
                    while (col < indent_stack.back()) {
                        indent_stack.pop_back();
                        toks.push_back({TokKind::Dedent, "", line, 10});
                    }
                    if (col != indent_stack.back()) {
                        throw_py("IndentationError", "unindent does not match any outer indentation level");
                    }
                }
            }
        }

        char c = src[i];
        if (c == ' ' || c == '\t' || c == '\r') { ++i; continue; }
        if (c == '\\' && i + 1 < src.size() && (src[i + 1] == '\n' || (src[i + 1] == '\r' && i + 2 < src.size() && src[i + 2] == '\n'))) {
            i += (src[i + 1] == '\r') ? 3 : 2;
            ++line;
            continue;
        }
        if (c == '#') {
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }
        if (c == '\n') {
            ++i;
            if (paren_depth == 0) {
                if (!toks.empty() && toks.back().kind != TokKind::Newline && toks.back().kind != TokKind::Indent && toks.back().kind != TokKind::Dedent) {
                    toks.push_back({TokKind::Newline, "\n", line, 10});
                }
                at_line_start = true;
            }
            ++line;
            continue;
        }

        // String / raw string / f-string
        if (c == '\'' || c == '"' ||
            ((c == 'r' || c == 'R' || c == 'f' || c == 'F') && i + 1 < src.size() && (src[i + 1] == '\'' || src[i + 1] == '"')) ||
            (((c == 'r' || c == 'R') && i + 2 < src.size() && (src[i + 1] == 'f' || src[i + 1] == 'F') && (src[i + 2] == '\'' || src[i + 2] == '"')) ||
             ((c == 'f' || c == 'F') && i + 2 < src.size() && (src[i + 1] == 'r' || src[i + 1] == 'R') && (src[i + 2] == '\'' || src[i + 2] == '"')))) {
            bool is_raw = false, is_f = false;
            while (i < src.size() && src[i] != '\'' && src[i] != '"') {
                char p = static_cast<char>(std::tolower(static_cast<unsigned char>(src[i])));
                if (p == 'r') is_raw = true;
                if (p == 'f') is_f = true;
                ++i;
            }
            std::string s = parse_string_literal(src, i, is_raw, line);
            toks.push_back({is_f ? TokKind::FStr : TokKind::Str, std::move(s), line, 10});
            continue;
        }

        // Number
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '.' && i + 1 < src.size() && std::isdigit(static_cast<unsigned char>(src[i + 1])))) {
            size_t start = i;
            bool is_float = false;
            int base = 10;
            if (c == '0' && i + 1 < src.size() && (src[i + 1] == 'x' || src[i + 1] == 'X' ||
                                                    src[i + 1] == 'b' || src[i + 1] == 'B' ||
                                                    src[i + 1] == 'o' || src[i + 1] == 'O')) {
                char b = static_cast<char>(std::tolower(static_cast<unsigned char>(src[i + 1])));
                base = (b == 'x') ? 16 : (b == 'b' ? 2 : 8);
                i += 2;
                while (i < src.size() && (std::isxdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
            } else {
                while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
                if (i < src.size() && src[i] == '.' && !(i + 1 < src.size() && src[i + 1] == '.')) {
                    is_float = true;
                    ++i;
                    while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
                }
                if (i < src.size() && (src[i] == 'e' || src[i] == 'E')) {
                    is_float = true;
                    ++i;
                    if (i < src.size() && (src[i] == '+' || src[i] == '-')) ++i;
                    if (i >= src.size() || !std::isdigit(static_cast<unsigned char>(src[i]))) {
                        throw_py("SyntaxError", "invalid float exponent");
                    }
                    while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
                }
            }
            toks.push_back({is_float ? TokKind::Float : TokKind::Int, src.substr(start, i - start), line, base});
            continue;
        }

        // Identifier / Keyword
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t start = i;
            while (i < src.size() && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
            std::string word = src.substr(start, i - start);
            if (kForbiddenKeywords.count(word)) {
                throw_sandbox("Forbidden syntax: " + word);
            }
            if (word.size() >= 2 && word[0] == '_' && word[1] == '_') {
                throw_sandbox("Forbidden dunder identifier: " + word);
            }
            toks.push_back({kKeywords.count(word) ? TokKind::Kw : TokKind::Ident, std::move(word), line, 10});
            continue;
        }

        // Multi-char operators
        std::string op;
        if (i + 2 < src.size()) {
            std::string s3 = src.substr(i, 3);
            if (s3 == "**=" || s3 == "//=" || s3 == "<<=" || s3 == ">>=") {
                op = s3;
                i += 3;
            }
        }
        if (op.empty() && i + 1 < src.size()) {
            std::string s2 = src.substr(i, 2);
            if (s2 == "**" || s2 == "//" || s2 == "<<" || s2 == ">>" ||
                s2 == "==" || s2 == "!=" || s2 == "<=" || s2 == ">=" ||
                s2 == "+=" || s2 == "-=" || s2 == "*=" || s2 == "/=" ||
                s2 == "%=" || s2 == "&=" || s2 == "|=" || s2 == "^=" ||
                s2 == ":=" || s2 == "->") {
                if (s2 == ":=") throw_sandbox("Forbidden syntax: NamedExpr (:=)");
                op = s2;
                i += 2;
            }
        }
        if (op.empty()) {
            op.assign(1, c);
            ++i;
            if (c == '(' || c == '[' || c == '{') ++paren_depth;
            else if (c == ')' || c == ']' || c == '}') {
                if (paren_depth == 0) throw_py("SyntaxError", std::string("unmatched '") + c + "'");
                --paren_depth;
            }
        }
        toks.push_back({TokKind::Op, std::move(op), line, 10});
    }

    if (paren_depth != 0) throw_py("SyntaxError", "unclosed bracket/parenthesis");
    if (!toks.empty() && toks.back().kind != TokKind::Newline && toks.back().kind != TokKind::Dedent) {
        toks.push_back({TokKind::Newline, "\n", line, 10});
    }
    while (indent_stack.size() > 1) {
        indent_stack.pop_back();
        toks.push_back({TokKind::Dedent, "", line, 10});
    }
    toks.push_back({TokKind::Eof, "", line, 10});
    return toks;
}

// ---------------------------------------------------------------------------
// Recursive-Descent Parser (with strict MAX_PARSE_DEPTH guard)
// ---------------------------------------------------------------------------

class Parser {
public:
    Parser(std::vector<Token> toks, int max_depth) : toks_(std::move(toks)), max_depth_(max_depth) {}

    std::vector<StmtPtr> parse_module() {
        std::vector<StmtPtr> stmts;
        while (!at(TokKind::Eof)) {
            if (at(TokKind::Newline) || at_op(";")) { advance(); continue; }
            auto s = parse_stmt();
            stmts.push_back(std::move(s));
        }
        return stmts;
    }

    ExprPtr parse_single_expr() {
        ExprPtr e = parse_expr();
        while (at(TokKind::Newline)) advance();
        if (!at(TokKind::Eof)) throw_py("SyntaxError", "unexpected trailing token: " + cur().text);
        return e;
    }

private:
    std::vector<Token> toks_;
    size_t pos_ = 0;
    int depth_ = 0;
    int max_depth_ = kMaxParseDepth;
    int ast_nodes_ = 0;
    int loop_depth_ = 0;
    int func_depth_ = 0;

    void count_node() {
        if (++ast_nodes_ > 8192) throw_sandbox("AST node count exceeds sandbox limit (8192)");
    }

    struct DepthGuard {
        int& d;
        int max_d;
        DepthGuard(int& d_, int m_) : d(d_), max_d(m_) {
            if (++d > max_d) throw_sandbox("Maximum expression/statement nesting depth exceeded");
        }
        ~DepthGuard() { --d; }
    };

    const Token& cur() const { return toks_[std::min(pos_, toks_.size() - 1)]; }
    const Token& peek(size_t offset) const { return toks_[std::min(pos_ + offset, toks_.size() - 1)]; }
    bool at(TokKind k) const { return cur().kind == k; }
    bool at_op(const char* op) const { return cur().kind == TokKind::Op && cur().text == op; }
    bool at_kw(const char* kw) const { return cur().kind == TokKind::Kw && cur().text == kw; }
    Token advance() { Token t = cur(); if (pos_ + 1 < toks_.size()) ++pos_; return t; }

    void expect_op(const char* op) {
        if (!at_op(op)) throw_py("SyntaxError", std::string("expected '") + op + "', got '" + cur().text + "'");
        advance();
    }
    void expect_kw(const char* kw) {
        if (!at_kw(kw)) throw_py("SyntaxError", std::string("expected '") + kw + "', got '" + cur().text + "'");
        advance();
    }

    std::vector<StmtPtr> parse_suite() {
        if (at(TokKind::Newline)) {
            advance();
            if (!at(TokKind::Indent)) throw_py("IndentationError", "expected an indented block");
            advance();
            std::vector<StmtPtr> body;
            while (!at(TokKind::Dedent) && !at(TokKind::Eof)) {
                if (at(TokKind::Newline)) { advance(); continue; }
                body.push_back(parse_stmt());
            }
            if (at(TokKind::Dedent)) advance();
            if (body.empty()) throw_py("IndentationError", "empty suite");
            return body;
        }
        // Single-line suite e.g. `if x: a = 1; return a`
        std::vector<StmtPtr> body;
        body.push_back(parse_simple_stmt());
        while (at_op(";")) {
            advance();
            if (at(TokKind::Newline) || at(TokKind::Eof)) break;
            body.push_back(parse_simple_stmt());
        }
        if (at(TokKind::Newline)) advance();
        return body;
    }

    StmtPtr parse_stmt() {
        DepthGuard dg(depth_, max_depth_);
        count_node();
        int start_ln = cur().line;
        if (at_kw("if")) return parse_if(start_ln);
        if (at_kw("for")) return parse_for(start_ln);
        if (at_kw("while")) return parse_while(start_ln);
        if (at_kw("def")) return parse_def(start_ln);
        if (at_kw("try")) return parse_try(start_ln);
        StmtPtr s = parse_simple_stmt();
        s->start_line = start_ln;
        if (at_op(";")) {
            s->end_line = cur().line;
            advance();
        } else if (at(TokKind::Newline)) {
            s->end_line = cur().line;
            advance();
        } else {
            s->end_line = cur().line;
        }
        return s;
    }

    StmtPtr parse_simple_stmt() {
        count_node();
        int start_ln = cur().line;
        auto s = std::make_shared<Stmt>();
        s->start_line = start_ln;
        if (at_kw("pass")) { advance(); s->kind = StmtKind::Pass; return s; }
        if (at_kw("break")) {
            if (loop_depth_ <= 0) throw_py("SyntaxError", "'break' outside loop");
            advance(); s->kind = StmtKind::Break; return s;
        }
        if (at_kw("continue")) {
            if (loop_depth_ <= 0) throw_py("SyntaxError", "'continue' not properly in loop");
            advance(); s->kind = StmtKind::Continue; return s;
        }
        if (at_kw("return")) {
            if (func_depth_ <= 0) throw_py("SyntaxError", "'return' outside function");
            advance();
            s->kind = StmtKind::Return;
            if (!at(TokKind::Newline) && !at(TokKind::Eof) && !at_op(";")) {
                s->expr = parse_tuple_or_expr();
            }
            return s;
        }
        if (at_kw("del")) {
            advance();
            s->kind = StmtKind::Del;
            s->targets.push_back(parse_expr());
            while (at_op(",")) {
                advance();
                if (at(TokKind::Newline) || at(TokKind::Eof)) break;
                s->targets.push_back(parse_expr());
            }
            return s;
        }
        if (at_kw("assert")) {
            advance();
            s->kind = StmtKind::Assert;
            s->expr = parse_expr();
            if (at_op(",")) { advance(); s->expr2 = parse_expr(); }
            return s;
        }
        if (at_kw("raise")) {
            advance();
            s->kind = StmtKind::Raise;
            if (!at(TokKind::Newline) && !at(TokKind::Eof) && !at_op(";")) {
                s->expr = parse_expr();
            }
            return s;
        }

        ExprPtr first = parse_tuple_or_expr();

        // Augmented assignment
        if (cur().kind == TokKind::Op) {
            const std::string& op = cur().text;
            if (op == "+=" || op == "-=" || op == "*=" || op == "/=" || op == "//=" ||
                op == "%=" || op == "**=" || op == "&=" || op == "|=" || op == "^=" ||
                op == "<<=" || op == ">>=") {
                s->kind = StmtKind::AugAssign;
                s->expr2 = first;
                s->op = op.substr(0, op.size() - 1);
                advance();
                s->expr = parse_tuple_or_expr();
                return s;
            }
        }

        // Plain or chained assignment
        if (at_op("=")) {
            s->kind = StmtKind::Assign;
            s->targets.push_back(first);
            while (at_op("=")) {
                advance();
                ExprPtr next = parse_tuple_or_expr();
                if (at_op("=")) {
                    s->targets.push_back(next);
                } else {
                    s->expr = next;
                }
            }
            return s;
        }

        s->kind = StmtKind::ExprStmt;
        s->expr = first;
        return s;
    }

    StmtPtr parse_if(int start_ln) {
        expect_kw("if");
        auto s = std::make_shared<Stmt>();
        s->kind = StmtKind::If;
        s->start_line = start_ln;
        s->expr = parse_expr();
        expect_op(":");
        s->body = parse_suite();
        StmtPtr tail = s;
        while (at_kw("elif")) {
            int el_ln = cur().line;
            advance();
            auto el = std::make_shared<Stmt>();
            el->kind = StmtKind::If;
            el->start_line = el_ln;
            el->expr = parse_expr();
            expect_op(":");
            el->body = parse_suite();
            tail->orelse.push_back(el);
            tail = el;
        }
        if (at_kw("else")) {
            advance();
            expect_op(":");
            tail->orelse = parse_suite();
        }
        s->end_line = cur().line - (cur().line > start_ln ? 1 : 0);
        return s;
    }

    StmtPtr parse_for(int start_ln) {
        expect_kw("for");
        auto s = std::make_shared<Stmt>();
        s->kind = StmtKind::For;
        s->start_line = start_ln;
        s->expr2 = parse_target_list();
        expect_kw("in");
        s->expr = parse_tuple_or_expr();
        expect_op(":");
        ++loop_depth_;
        s->body = parse_suite();
        --loop_depth_;
        if (at_kw("else")) {
            advance();
            expect_op(":");
            s->orelse = parse_suite();
        }
        s->end_line = cur().line - (cur().line > start_ln ? 1 : 0);
        return s;
    }

    StmtPtr parse_while(int start_ln) {
        expect_kw("while");
        auto s = std::make_shared<Stmt>();
        s->kind = StmtKind::While;
        s->start_line = start_ln;
        s->expr = parse_expr();
        expect_op(":");
        ++loop_depth_;
        s->body = parse_suite();
        --loop_depth_;
        if (at_kw("else")) {
            advance();
            expect_op(":");
            s->orelse = parse_suite();
        }
        s->end_line = cur().line - (cur().line > start_ln ? 1 : 0);
        return s;
    }

    StmtPtr parse_def(int start_ln) {
        expect_kw("def");
        auto s = std::make_shared<Stmt>();
        s->kind = StmtKind::FuncDef;
        s->start_line = start_ln;
        if (!at(TokKind::Ident)) throw_py("SyntaxError", "expected function name");
        s->op = advance().text;
        if (is_protected_ns_name(s->op) || (s->op.size() >= 2 && s->op[0] == '_' && s->op[1] == '_')) {
            throw_sandbox("Forbidden function name: " + s->op);
        }
        expect_op("(");
        bool seen_default = false;
        while (!at_op(")") && !at(TokKind::Eof)) {
            if (!at(TokKind::Ident)) throw_py("SyntaxError", "expected parameter name");
            std::string pname = advance().text;
            if (pname.size() >= 2 && pname[0] == '_' && pname[1] == '_') {
                throw_sandbox("Forbidden dunder parameter: " + pname);
            }
            s->params.push_back(pname);
            if (at_op("=")) {
                advance();
                seen_default = true;
                s->targets.push_back(parse_expr());
            } else if (seen_default) {
                throw_py("SyntaxError", "non-default argument follows default argument");
            }
            if (at_op(",")) advance();
            else break;
        }
        expect_op(")");
        expect_op(":");
        int saved_loop = loop_depth_;
        loop_depth_ = 0;
        ++func_depth_;
        s->body = parse_suite();
        --func_depth_;
        loop_depth_ = saved_loop;
        s->end_line = cur().line - (cur().line > start_ln ? 1 : 0);
        return s;
    }

    StmtPtr parse_try(int start_ln) {
        expect_kw("try");
        auto s = std::make_shared<Stmt>();
        s->kind = StmtKind::Try;
        s->start_line = start_ln;
        expect_op(":");
        s->body = parse_suite();
        while (at_kw("except")) {
            advance();
            ExceptClause ec;
            if (!at_op(":")) {
                ec.exc_type = parse_expr();
                if (at_kw("as")) {
                    advance();
                    if (!at(TokKind::Ident)) throw_py("SyntaxError", "expected exception target name");
                    ec.var_name = advance().text;
                    if (is_protected_ns_name(ec.var_name) || (ec.var_name.size() >= 2 && ec.var_name[0] == '_' && ec.var_name[1] == '_')) {
                        throw_sandbox("Forbidden exception target name: " + ec.var_name);
                    }
                }
            }
            expect_op(":");
            ec.body = parse_suite();
            s->handlers.push_back(std::move(ec));
        }
        if (at_kw("else")) {
            advance();
            expect_op(":");
            s->orelse = parse_suite();
        }
        if (at_kw("finally")) {
            advance();
            expect_op(":");
            s->finalbody = parse_suite();
        }
        if (s->handlers.empty() && s->finalbody.empty()) {
            throw_py("SyntaxError", "try statement requires except or finally");
        }
        s->end_line = cur().line - (cur().line > start_ln ? 1 : 0);
        return s;
    }

    ExprPtr parse_target_list() {
        ExprPtr first = parse_primary_target();
        if (!at_op(",")) return first;
        auto tup = std::make_shared<Expr>();
        tup->kind = ExprKind::TupleLit;
        tup->elts.push_back(first);
        while (at_op(",")) {
            advance();
            if (at_kw("in") || at_op("=") || at_op(")") || at(TokKind::Newline)) break;
            tup->elts.push_back(parse_primary_target());
        }
        return tup;
    }

    ExprPtr parse_primary_target() {
        if (at_op("(")) {
            advance();
            ExprPtr t = parse_target_list();
            expect_op(")");
            return t;
        }
        return parse_postfix();
    }

    ExprPtr parse_tuple_or_expr() {
        ExprPtr first = parse_expr();
        if (!at_op(",")) return first;
        auto tup = std::make_shared<Expr>();
        tup->kind = ExprKind::TupleLit;
        tup->elts.push_back(first);
        while (at_op(",")) {
            advance();
            if (at(TokKind::Newline) || at(TokKind::Eof) || at_op("=") || at_op(")") || at_op("]") || at_op(":")) break;
            tup->elts.push_back(parse_expr());
        }
        return tup;
    }

    ExprPtr parse_expr() {
        DepthGuard dg(depth_, max_depth_);
        if (at_kw("lambda")) return parse_lambda();
        ExprPtr body = parse_or();
        if (at_kw("if")) {
            advance();
            ExprPtr test = parse_or();
            expect_kw("else");
            ExprPtr orelse = parse_expr();
            auto e = std::make_shared<Expr>();
            e->kind = ExprKind::IfExp;
            e->a = test;
            e->b = body;
            e->c = orelse;
            return e;
        }
        return body;
    }

    ExprPtr parse_lambda() {
        expect_kw("lambda");
        auto e = std::make_shared<Expr>();
        e->kind = ExprKind::Lambda;
        bool seen_def = false;
        while (!at_op(":") && !at(TokKind::Eof)) {
            if (!at(TokKind::Ident)) throw_py("SyntaxError", "expected lambda parameter");
            e->ops.push_back(advance().text);
            if (at_op("=")) {
                advance();
                seen_def = true;
                e->vals.push_back(parse_expr());
            } else if (seen_def) {
                throw_py("SyntaxError", "non-default argument follows default argument");
            }
            if (at_op(",")) advance();
            else break;
        }
        expect_op(":");
        e->a = parse_expr();
        return e;
    }

    ExprPtr parse_or() {
        ExprPtr lhs = parse_and();
        if (!at_kw("or")) return lhs;
        auto e = std::make_shared<Expr>();
        e->kind = ExprKind::BoolOp;
        e->sval = "or";
        e->elts.push_back(lhs);
        while (at_kw("or")) {
            advance();
            e->elts.push_back(parse_and());
        }
        return e;
    }

    ExprPtr parse_and() {
        ExprPtr lhs = parse_not();
        if (!at_kw("and")) return lhs;
        auto e = std::make_shared<Expr>();
        e->kind = ExprKind::BoolOp;
        e->sval = "and";
        e->elts.push_back(lhs);
        while (at_kw("and")) {
            advance();
            e->elts.push_back(parse_not());
        }
        return e;
    }

    ExprPtr parse_not() {
        DepthGuard dg(depth_, max_depth_);
        if (at_kw("not")) {
            advance();
            count_node();
            auto e = std::make_shared<Expr>();
            e->kind = ExprKind::UnaryOp;
            e->sval = "not";
            e->a = parse_not();
            return e;
        }
        return parse_comparison();
    }

    ExprPtr parse_comparison() {
        ExprPtr lhs = parse_bitor();
        auto is_cmp = [&]() -> std::string {
            if (cur().kind == TokKind::Op) {
                const auto& t = cur().text;
                if (t == "==" || t == "!=" || t == "<" || t == "<=" || t == ">" || t == ">=") return t;
            }
            if (at_kw("in")) return "in";
            if (at_kw("not") && peek(1).kind == TokKind::Kw && peek(1).text == "in") return "not in";
            if (at_kw("is")) {
                if (peek(1).kind == TokKind::Kw && peek(1).text == "not") return "is not";
                return "is";
            }
            return "";
        };
        std::string op = is_cmp();
        if (op.empty()) return lhs;
        auto e = std::make_shared<Expr>();
        e->kind = ExprKind::Compare;
        e->a = lhs;
        while (!(op = is_cmp()).empty()) {
            advance();
            if (op == "not in" || op == "is not") advance();
            e->ops.push_back(op);
            e->vals.push_back(parse_bitor());
        }
        return e;
    }

    ExprPtr make_binop(const std::string& op, ExprPtr l, ExprPtr r) {
        count_node();
        auto e = std::make_shared<Expr>();
        e->kind = ExprKind::BinOp;
        e->sval = op;
        e->a = std::move(l);
        e->b = std::move(r);
        return e;
    }

    ExprPtr parse_bitor() {
        ExprPtr lhs = parse_bitxor();
        while (at_op("|")) { advance(); lhs = make_binop("|", lhs, parse_bitxor()); }
        return lhs;
    }
    ExprPtr parse_bitxor() {
        ExprPtr lhs = parse_bitand();
        while (at_op("^")) { advance(); lhs = make_binop("^", lhs, parse_bitand()); }
        return lhs;
    }
    ExprPtr parse_bitand() {
        ExprPtr lhs = parse_shift();
        while (at_op("&")) { advance(); lhs = make_binop("&", lhs, parse_shift()); }
        return lhs;
    }
    ExprPtr parse_shift() {
        ExprPtr lhs = parse_add();
        while (at_op("<<") || at_op(">>")) {
            std::string op = advance().text;
            lhs = make_binop(op, lhs, parse_add());
        }
        return lhs;
    }
    ExprPtr parse_add() {
        ExprPtr lhs = parse_mul();
        while (at_op("+") || at_op("-")) {
            std::string op = advance().text;
            lhs = make_binop(op, lhs, parse_mul());
        }
        return lhs;
    }
    ExprPtr parse_mul() {
        ExprPtr lhs = parse_unary();
        while (at_op("*") || at_op("/") || at_op("//") || at_op("%") || at_op("@")) {
            std::string op = advance().text;
            lhs = make_binop(op, lhs, parse_unary());
        }
        return lhs;
    }
    ExprPtr parse_unary() {
        DepthGuard dg(depth_, max_depth_);
        if (at_op("+") || at_op("-") || at_op("~")) {
            count_node();
            auto e = std::make_shared<Expr>();
            e->kind = ExprKind::UnaryOp;
            e->sval = advance().text;
            e->a = parse_unary();
            return e;
        }
        return parse_power();
    }
    ExprPtr parse_power() {
        ExprPtr base = parse_postfix();
        if (at_op("**")) {
            advance();
            return make_binop("**", base, parse_unary());
        }
        return base;
    }

    ExprPtr parse_postfix() {
        ExprPtr obj = parse_atom();
        while (true) {
            if (at_op(".")) {
                advance();
                if (!at(TokKind::Ident)) throw_py("SyntaxError", "expected attribute name");
                std::string attr = advance().text;
                if (!attr.empty() && attr[0] == '_') {
                    throw_sandbox("Forbidden dunder/private attribute: ." + attr);
                }
                auto e = std::make_shared<Expr>();
                e->kind = ExprKind::Attr;
                e->a = obj;
                e->sval = std::move(attr);
                obj = e;
            } else if (at_op("(")) {
                advance();
                auto call = std::make_shared<Expr>();
                call->kind = ExprKind::Call;
                call->a = obj;
                while (!at_op(")") && !at(TokKind::Eof)) {
                    if (at_op("**")) throw_sandbox("**kwargs unpacking not supported");
                    if (at_op("*")) {
                        advance();
                        CallArg ca; ca.is_starred = true; ca.value = parse_expr();
                        call->args.push_back(std::move(ca));
                    } else if (at(TokKind::Ident) && peek(1).kind == TokKind::Op && peek(1).text == "=") {
                        std::string kwn = advance().text;
                        advance(); // =
                        CallArg ca; ca.kw_name = std::move(kwn); ca.value = parse_expr();
                        call->args.push_back(std::move(ca));
                    } else {
                        ExprPtr val = parse_expr();
                        if (at_kw("for")) {
                            auto ge = std::make_shared<Expr>();
                            ge->kind = ExprKind::GenExp;
                            ge->a = val;
                            ge->gens = parse_comp_gens();
                            val = ge;
                        }
                        CallArg ca; ca.value = std::move(val);
                        call->args.push_back(std::move(ca));
                    }
                    if (at_op(",")) advance();
                    else break;
                }
                expect_op(")");
                obj = call;
            } else if (at_op("[")) {
                advance();
                auto sub = std::make_shared<Expr>();
                sub->kind = ExprKind::Subscript;
                sub->a = obj;
                sub->b = parse_slice_or_index();
                expect_op("]");
                obj = sub;
            } else {
                break;
            }
        }
        return obj;
    }

    ExprPtr parse_slice_or_index() {
        ExprPtr lo, hi, st;
        bool is_slice = false;
        if (!at_op(":")) {
            lo = parse_expr();
        }
        if (at_op(":")) {
            is_slice = true;
            advance();
            if (!at_op(":") && !at_op("]")) hi = parse_expr();
            if (at_op(":")) {
                advance();
                if (!at_op("]")) st = parse_expr();
            }
        }
        if (!is_slice) return lo;
        auto sl = std::make_shared<Expr>();
        sl->kind = ExprKind::Slice;
        sl->a = lo;
        sl->b = hi;
        sl->c = st;
        return sl;
    }

    std::vector<CompGen> parse_comp_gens() {
        std::vector<CompGen> gens;
        while (at_kw("for")) {
            advance();
            CompGen g;
            g.target = parse_target_list();
            expect_kw("in");
            g.iter = parse_or();
            while (at_kw("if")) {
                advance();
                g.ifs.push_back(parse_or());
            }
            gens.push_back(std::move(g));
        }
        return gens;
    }

    ExprPtr parse_fstring(const std::string& raw) {
        auto e = std::make_shared<Expr>();
        e->kind = ExprKind::FStr;
        std::string lit;
        size_t i = 0;
        while (i < raw.size()) {
            if (raw[i] == '{') {
                if (i + 1 < raw.size() && raw[i + 1] == '{') {
                    lit.push_back('{');
                    i += 2;
                    continue;
                }
                if (!lit.empty()) {
                    auto le = std::make_shared<Expr>();
                    le->kind = ExprKind::StrLit;
                    le->sval = std::move(lit);
                    lit.clear();
                    e->elts.push_back(le);
                    e->ops.push_back("");
                    e->fstr_is_expr.push_back(false);
                }
                ++i;
                int brace = 1;
                size_t start = i;
                size_t colon_pos = std::string::npos;
                int pdepth = 0;
                while (i < raw.size() && brace > 0) {
                    if (raw[i] == '{') ++brace;
                    else if (raw[i] == '}') { if (--brace == 0) break; }
                    else if (raw[i] == '(' || raw[i] == '[') ++pdepth;
                    else if (raw[i] == ')' || raw[i] == ']') --pdepth;
                    else if (raw[i] == ':' && brace == 1 && pdepth == 0 && colon_pos == std::string::npos) colon_pos = i;
                    ++i;
                }
                if (brace != 0) throw_py("SyntaxError", "unclosed '{' in f-string");
                std::string expr_src = (colon_pos == std::string::npos) ? raw.substr(start, i - start) : raw.substr(start, colon_pos - start);
                std::string spec = (colon_pos == std::string::npos) ? "" : raw.substr(colon_pos + 1, i - colon_pos - 1);
                ++i; // consume '}'
                Parser subp(tokenize(expr_src), max_depth_ - depth_);
                e->elts.push_back(subp.parse_single_expr());
                e->ops.push_back(std::move(spec));
                e->fstr_is_expr.push_back(true);
            } else if (raw[i] == '}' && i + 1 < raw.size() && raw[i + 1] == '}') {
                lit.push_back('}');
                i += 2;
            } else {
                lit.push_back(raw[i++]);
            }
        }
        if (!lit.empty()) {
            auto le = std::make_shared<Expr>();
            le->kind = ExprKind::StrLit;
            le->sval = std::move(lit);
            e->elts.push_back(le);
            e->ops.push_back("");
            e->fstr_is_expr.push_back(false);
        }
        return e;
    }

    ExprPtr parse_atom() {
        DepthGuard dg(depth_, max_depth_);
        if (at_kw("None")) { advance(); auto e = std::make_shared<Expr>(); e->kind = ExprKind::NoneLit; return e; }
        if (at_kw("True")) { advance(); auto e = std::make_shared<Expr>(); e->kind = ExprKind::BoolLit; e->bval = true; return e; }
        if (at_kw("False")) { advance(); auto e = std::make_shared<Expr>(); e->kind = ExprKind::BoolLit; e->bval = false; return e; }
        if (at(TokKind::Int)) {
            Token t = advance();
            auto e = std::make_shared<Expr>();
            e->kind = ExprKind::IntLit;
            e->ival = BigInt::from_string(t.text, t.int_base);
            return e;
        }
        if (at(TokKind::Float)) {
            Token t = advance();
            std::string clean;
            for (char ch : t.text) if (ch != '_') clean.push_back(ch);
            auto e = std::make_shared<Expr>();
            e->kind = ExprKind::FloatLit;
            e->fval = parse_double_c_locale(clean, true);
            return e;
        }
        if (at(TokKind::Str)) {
            std::string s = advance().text;
            while (at(TokKind::Str)) s += advance().text; // implicit string concatenation
            auto e = std::make_shared<Expr>();
            e->kind = ExprKind::StrLit;
            e->sval = std::move(s);
            return e;
        }
        if (at(TokKind::FStr)) {
            return parse_fstring(advance().text);
        }
        if (at(TokKind::Ident)) {
            auto e = std::make_shared<Expr>();
            e->kind = ExprKind::Name;
            e->sval = advance().text;
            return e;
        }
        if (at_op("(")) {
            advance();
            if (at_op(")")) {
                advance();
                auto e = std::make_shared<Expr>();
                e->kind = ExprKind::TupleLit;
                return e;
            }
            ExprPtr first = parse_expr();
            if (at_kw("for")) {
                auto ge = std::make_shared<Expr>();
                ge->kind = ExprKind::GenExp;
                ge->a = first;
                ge->gens = parse_comp_gens();
                expect_op(")");
                return ge;
            }
            if (at_op(",")) {
                auto tup = std::make_shared<Expr>();
                tup->kind = ExprKind::TupleLit;
                tup->elts.push_back(first);
                while (at_op(",")) {
                    advance();
                    if (at_op(")")) break;
                    tup->elts.push_back(parse_expr());
                }
                expect_op(")");
                return tup;
            }
            expect_op(")");
            return first;
        }
        if (at_op("[")) {
            advance();
            if (at_op("]")) {
                advance();
                auto e = std::make_shared<Expr>();
                e->kind = ExprKind::ListLit;
                return e;
            }
            ExprPtr first = parse_expr();
            if (at_kw("for")) {
                auto lc = std::make_shared<Expr>();
                lc->kind = ExprKind::ListComp;
                lc->a = first;
                lc->gens = parse_comp_gens();
                expect_op("]");
                return lc;
            }
            auto lst = std::make_shared<Expr>();
            lst->kind = ExprKind::ListLit;
            lst->elts.push_back(first);
            while (at_op(",")) {
                advance();
                if (at_op("]")) break;
                lst->elts.push_back(parse_expr());
            }
            expect_op("]");
            return lst;
        }
        if (at_op("{")) {
            advance();
            if (at_op("}")) {
                advance();
                auto e = std::make_shared<Expr>();
                e->kind = ExprKind::DictLit;
                return e;
            }
            ExprPtr first = parse_expr();
            if (at_op(":")) {
                advance();
                ExprPtr fval = parse_expr();
                if (at_kw("for")) {
                    auto dc = std::make_shared<Expr>();
                    dc->kind = ExprKind::DictComp;
                    dc->a = first;
                    dc->b = fval;
                    dc->gens = parse_comp_gens();
                    expect_op("}");
                    return dc;
                }
                auto d = std::make_shared<Expr>();
                d->kind = ExprKind::DictLit;
                d->elts.push_back(first);
                d->vals.push_back(fval);
                while (at_op(",")) {
                    advance();
                    if (at_op("}")) break;
                    ExprPtr k = parse_expr();
                    expect_op(":");
                    ExprPtr v = parse_expr();
                    d->elts.push_back(k);
                    d->vals.push_back(v);
                }
                expect_op("}");
                return d;
            }
            if (at_kw("for")) {
                auto sc = std::make_shared<Expr>();
                sc->kind = ExprKind::SetComp;
                sc->a = first;
                sc->gens = parse_comp_gens();
                expect_op("}");
                return sc;
            }
            auto st = std::make_shared<Expr>();
            st->kind = ExprKind::SetLit;
            st->elts.push_back(first);
            while (at_op(",")) {
                advance();
                if (at_op("}")) break;
                st->elts.push_back(parse_expr());
            }
            expect_op("}");
            return st;
        }
        throw_py("SyntaxError", "unexpected token '" + cur().text + "' at line " + std::to_string(cur().line));
        return nullptr;
    }
};

// ---------------------------------------------------------------------------
// CoprocREPL::Impl (Evaluator + Builtins + `m.*` Namespace)
// ---------------------------------------------------------------------------

} // namespace

struct CoprocREPL::Impl {
    Limits limits;
    EnvMap env;
    int64_t steps = 0;
    int64_t allocs = 0;
    int depth = 0;
    std::chrono::steady_clock::time_point deadline;
    std::vector<std::string> print_buf;
    size_t print_buf_chars = 0;
    std::vector<ExcInstance> active_exc_stack;
    HostCallFn host_cb;

    explicit Impl(Limits lim) : limits(lim) {}

    ~Impl() {
        env.clear();
    }

    static const EnvMap& shared_builtins() {
        static const EnvMap kBuiltins = []() {
            EnvMap b;
            static const char* kNames[] = {
                "abs", "all", "any", "bin", "bool", "chr", "dict", "divmod",
                "enumerate", "filter", "float", "hex", "int", "isinstance",
                "len", "list", "map", "max", "min", "oct", "ord", "pow",
                "print", "range", "reversed", "round", "set", "sorted", "str",
                "sum", "tuple", "zip", "Fraction"
            };
            for (const char* n : kNames) b[n] = Value::make_builtin(n);
            b["True"] = Value::make_bool(true);
            b["False"] = Value::make_bool(false);
            b["None"] = Value::make_none();
            b["m"] = Value::make_math_ns();
            b["kb"] = Value::make_host_ns("kb");
            b["sym"] = Value::make_host_ns("sym");
            static const char* kExcs[] = {
                "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
                "ZeroDivisionError", "AssertionError", "RuntimeError", "ArithmeticError",
                "LookupError", "AttributeError", "NameError", "StopIteration",
                "OverflowError", "NotImplementedError"
            };
            for (const char* e : kExcs) b[e] = Value::make_exc_class(e);
            return b;
        }();
        return kBuiltins;
    }

    void tick() {
        ++steps;
        if (steps > limits.max_steps) {
            throw_step_limit("Exceeded step limit (" + std::to_string(limits.max_steps) + " ops)");
        }
        if ((steps & 255) == 0 && std::chrono::steady_clock::now() > deadline) {
            throw_timeout("Statement exceeded timeout");
        }
    }

    void charge_alloc(int64_t n = 1) {
        allocs += n;
        if (allocs > limits.max_alloc_budget) {
            throw_sandbox("Memory allocation budget exceeded");
        }
    }

    Value lookup(const std::string& name, EnvMap& local_env) {
        auto it = local_env.find(name);
        if (it != local_env.end()) return it->second;
        auto git = env.find(name);
        if (git != env.end()) return git->second;
        const auto& bmap = shared_builtins();
        auto bit = bmap.find(name);
        if (bit != bmap.end()) return bit->second;
        throw_py("NameError", "name '" + name + "' is not defined");
    }

    void assign_target(const ExprPtr& target, const Value& val, EnvMap& local_env) {
        if (target->kind == ExprKind::Name) {
            if (is_protected_ns_name(target->sval) || (target->sval.size() >= 2 && target->sval[0] == '_' && target->sval[1] == '_')) {
                throw_sandbox("Cannot overwrite protected name '" + target->sval + "'");
            }
            local_env[target->sval] = val;
            return;
        }
        if (target->kind == ExprKind::TupleLit || target->kind == ExprKind::ListLit) {
            ValueList xs = materialize_iterable(val);
            if (xs.size() != target->elts.size()) {
                throw_py("ValueError", "unpack length mismatch");
            }
            for (size_t i = 0; i < xs.size(); ++i) {
                assign_target(target->elts[i], xs[i], local_env);
            }
            return;
        }
        if (target->kind == ExprKind::Subscript) {
            Value obj = eval_expr(target->a, local_env);
            if (target->b->kind == ExprKind::Slice) {
                if (obj.kind != ValKind::List) throw_py("TypeError", "slice assignment only supported on list");
                auto [start, stop, step] = resolve_slice(target->b, static_cast<int64_t>(obj.list_ptr->size()), local_env);
                ValueList repl = materialize_iterable(val);
                if (contains_ptr(val, obj.list_ptr.get())) throw_sandbox("Cyclic container reference not allowed");
                if (step != 1) throw_py("ValueError", "extended slice assignment unsupported");
                size_t erased = (stop > start) ? static_cast<size_t>(stop - start) : 0;
                int64_t new_size = static_cast<int64_t>(obj.list_ptr->size() - erased + repl.size());
                if (new_size > kMaxContainerRep) throw_sandbox("List slice assignment exceeds sandbox limit");
                charge_alloc(static_cast<int64_t>(repl.size()) + 1);
                obj.list_ptr->erase(obj.list_ptr->begin() + start, obj.list_ptr->begin() + stop);
                obj.list_ptr->insert(obj.list_ptr->begin() + start, repl.begin(), repl.end());
                return;
            }
            Value idx = eval_expr(target->b, local_env);
            if (obj.kind == ValKind::List) {
                if (contains_ptr(val, obj.list_ptr.get())) throw_sandbox("Cyclic container reference not allowed");
                int64_t i = as_int64(idx);
                int64_t n = static_cast<int64_t>(obj.list_ptr->size());
                if (i < 0) i += n;
                if (i < 0 || i >= n) throw_py("IndexError", "list assignment index out of range");
                (*obj.list_ptr)[static_cast<size_t>(i)] = val;
                return;
            }
            if (obj.kind == ValKind::Dict) {
                if (contains_ptr(val, obj.dict_ptr.get())) throw_sandbox("Cyclic container reference not allowed");
                dict_set(*obj.dict_ptr, idx, val);
                return;
            }
            throw_py("TypeError", "object does not support item assignment");
        }
        throw_sandbox("Unsupported assignment target");
    }

    void delete_target(const ExprPtr& target, EnvMap& local_env) {
        if (target->kind == ExprKind::Name) {
            if (is_protected_ns_name(target->sval) || (target->sval.size() >= 2 && target->sval[0] == '_' && target->sval[1] == '_')) {
                throw_sandbox("Cannot delete protected name '" + target->sval + "'");
            }
            auto it = local_env.find(target->sval);
            if (it != local_env.end()) { local_env.erase(it); return; }
            throw_py("NameError", "name '" + target->sval + "' is not defined");
        }
        if (target->kind == ExprKind::Subscript) {
            Value obj = eval_expr(target->a, local_env);
            if (target->b->kind == ExprKind::Slice) {
                if (obj.kind != ValKind::List) throw_py("TypeError", "slice deletion only supported on list");
                auto [start, stop, step] = resolve_slice(target->b, static_cast<int64_t>(obj.list_ptr->size()), local_env);
                if (step == 1) {
                    if (start < stop) obj.list_ptr->erase(obj.list_ptr->begin() + start, obj.list_ptr->begin() + stop);
                    return;
                }
                std::set<int64_t> to_del;
                if (step > 0) for (__int128 i = start; i < stop; i += step) to_del.insert(static_cast<int64_t>(i));
                else for (__int128 i = start; i > stop; i += step) to_del.insert(static_cast<int64_t>(i));
                ValueList kept;
                for (int64_t i = 0; i < static_cast<int64_t>(obj.list_ptr->size()); ++i) {
                    if (!to_del.count(i)) kept.push_back((*obj.list_ptr)[static_cast<size_t>(i)]);
                }
                *obj.list_ptr = std::move(kept);
                return;
            }
            Value idx = eval_expr(target->b, local_env);
            if (obj.kind == ValKind::List) {
                int64_t i = as_int64(idx);
                int64_t n = static_cast<int64_t>(obj.list_ptr->size());
                if (i < 0) i += n;
                if (i < 0 || i >= n) throw_py("IndexError", "list index out of range");
                obj.list_ptr->erase(obj.list_ptr->begin() + i);
                return;
            }
            if (obj.kind == ValKind::Dict) {
                for (auto it = obj.dict_ptr->begin(); it != obj.dict_ptr->end(); ++it) {
                    if (val_equal(it->first, idx)) { obj.dict_ptr->erase(it); return; }
                }
                throw_py("KeyError", format_inner(idx));
            }
            throw_py("TypeError", "object does not support item deletion");
        }
        if (target->kind == ExprKind::TupleLit || target->kind == ExprKind::ListLit) {
            for (const auto& el : target->elts) delete_target(el, local_env);
            return;
        }
        throw_sandbox("Unsupported delete target");
    }

    std::tuple<int64_t, int64_t, int64_t> resolve_slice(const ExprPtr& sl, int64_t len, EnvMap& local_env) {
        int64_t step = 1;
        if (sl->c) {
            Value sv = eval_expr(sl->c, local_env);
            if (sv.kind != ValKind::None) step = as_int64(sv);
        }
        if (step == 0) throw_py("ValueError", "slice step cannot be zero");
        int64_t start, stop;
        if (sl->a) {
            Value av = eval_expr(sl->a, local_env);
            if (av.kind == ValKind::None) start = (step > 0) ? 0 : len - 1;
            else {
                start = as_int64(av);
                if (start < 0) start += len;
                if (step > 0) start = std::clamp<int64_t>(start, 0, len);
                else start = std::clamp<int64_t>(start, -1, len - 1);
            }
        } else {
            start = (step > 0) ? 0 : len - 1;
        }
        if (sl->b) {
            Value bv = eval_expr(sl->b, local_env);
            if (bv.kind == ValKind::None) stop = (step > 0) ? len : -1;
            else {
                stop = as_int64(bv);
                if (stop < 0) stop += len;
                if (step > 0) stop = std::clamp<int64_t>(stop, 0, len);
                else stop = std::clamp<int64_t>(stop, -1, len - 1);
            }
        } else {
            stop = (step > 0) ? len : -1;
        }
        return {start, stop, step};
    }

    // -----------------------------------------------------------------------
    // Binary Operations
    // -----------------------------------------------------------------------
    Value eval_binop(const std::string& op, const Value& l, const Value& r) {
        if (op == "+") {
            if (l.kind == ValKind::Str && r.kind == ValKind::Str) {
                if (static_cast<int64_t>(l.sval.size() + r.sval.size()) > kMaxContainerRep) {
                    throw_sandbox("String concatenation exceeds sandbox limit");
                }
                charge_alloc(1);
                return Value::make_str(l.sval + r.sval);
            }
            if (l.kind == ValKind::List && r.kind == ValKind::List) {
                if (static_cast<int64_t>(l.list_ptr->size() + r.list_ptr->size()) > kMaxContainerRep) {
                    throw_sandbox("List concatenation exceeds sandbox limit");
                }
                ValueList out = *l.list_ptr;
                out.insert(out.end(), r.list_ptr->begin(), r.list_ptr->end());
                charge_alloc(static_cast<int64_t>(out.size()) + 1);
                return Value::make_list(std::move(out));
            }
            if (l.kind == ValKind::Tuple && r.kind == ValKind::Tuple) {
                if (static_cast<int64_t>(l.list_ptr->size() + r.list_ptr->size()) > kMaxContainerRep) {
                    throw_sandbox("Tuple concatenation exceeds sandbox limit");
                }
                ValueList out = *l.list_ptr;
                out.insert(out.end(), r.list_ptr->begin(), r.list_ptr->end());
                charge_alloc(static_cast<int64_t>(out.size()) + 1);
                return Value::make_tuple(std::move(out));
            }
            if (is_numeric(l) && is_numeric(r)) {
                if (l.kind == ValKind::Float || r.kind == ValKind::Float) return Value::make_float(as_double(l) + as_double(r));
                if (l.kind == ValKind::Rat || r.kind == ValKind::Rat) return Value::make_rat(as_bigrat(l) + as_bigrat(r));
                return Value::make_int(as_bigint(l) + as_bigint(r));
            }
            throw_py("TypeError", "unsupported operand type(s) for +");
        }
        if (op == "-") {
            if (l.kind == ValKind::Set && r.kind == ValKind::Set) {
                ValueList out;
                for (const auto& x : *l.list_ptr) {
                    bool in_r = false;
                    for (const auto& y : *r.list_ptr) if (val_equal(x, y)) { in_r = true; break; }
                    if (!in_r) out.push_back(x);
                }
                return Value::make_set(std::move(out));
            }
            if (is_numeric(l) && is_numeric(r)) {
                if (l.kind == ValKind::Float || r.kind == ValKind::Float) return Value::make_float(as_double(l) - as_double(r));
                if (l.kind == ValKind::Rat || r.kind == ValKind::Rat) return Value::make_rat(as_bigrat(l) - as_bigrat(r));
                return Value::make_int(as_bigint(l) - as_bigint(r));
            }
            throw_py("TypeError", "unsupported operand type(s) for -");
        }
        if (op == "*") {
            auto rep_seq = [&](const Value& seq, const Value& cnt_v) -> Value {
                BigInt cnt_b = as_bigint(cnt_v);
                if (cnt_b <= BigInt(0)) {
                    if (seq.kind == ValKind::Str) return Value::make_str("");
                    if (seq.kind == ValKind::List) return Value::make_list({});
                    return Value::make_tuple({});
                }
                if (seq.kind == ValKind::Str) {
                    if (seq.sval.empty()) return Value::make_str("");
                    int64_t sz = static_cast<int64_t>(seq.sval.size());
                    if (!cnt_b.fits_int64() || cnt_b.to_int64() > kMaxContainerRep / sz) {
                        throw_sandbox("Sequence repetition exceeds sandbox limit");
                    }
                    int64_t cnt = cnt_b.to_int64();
                    std::string out; out.reserve(static_cast<size_t>(sz * cnt));
                    for (int64_t i = 0; i < cnt; ++i) out += seq.sval;
                    charge_alloc(cnt);
                    return Value::make_str(std::move(out));
                }
                if (seq.list_ptr->empty()) {
                    return seq.kind == ValKind::List ? Value::make_list({}) : Value::make_tuple({});
                }
                int64_t sz = static_cast<int64_t>(seq.list_ptr->size());
                if (!cnt_b.fits_int64() || cnt_b.to_int64() > kMaxContainerRep / sz) {
                    throw_sandbox("Sequence repetition exceeds sandbox limit");
                }
                int64_t cnt = cnt_b.to_int64();
                int64_t total = sz * cnt;
                ValueList out; out.reserve(static_cast<size_t>(total));
                for (int64_t i = 0; i < cnt; ++i) out.insert(out.end(), seq.list_ptr->begin(), seq.list_ptr->end());
                charge_alloc(total + 1);
                return seq.kind == ValKind::List ? Value::make_list(std::move(out)) : Value::make_tuple(std::move(out));
            };
            if ((l.kind == ValKind::Str || l.kind == ValKind::List || l.kind == ValKind::Tuple) && is_exact_int_or_bool(r)) {
                return rep_seq(l, r);
            }
            if ((r.kind == ValKind::Str || r.kind == ValKind::List || r.kind == ValKind::Tuple) && is_exact_int_or_bool(l)) {
                return rep_seq(r, l);
            }
            if (is_numeric(l) && is_numeric(r)) {
                if (l.kind == ValKind::Float || r.kind == ValKind::Float) return Value::make_float(as_double(l) * as_double(r));
                if (l.kind == ValKind::Rat || r.kind == ValKind::Rat) return Value::make_rat(as_bigrat(l) * as_bigrat(r));
                return Value::make_int(as_bigint(l) * as_bigint(r));
            }
            throw_py("TypeError", "unsupported operand type(s) for *");
        }
        if (op == "/") {
            if (!is_numeric(l) || !is_numeric(r)) throw_py("TypeError", "unsupported operand type(s) for /");
            if (l.kind == ValKind::Float || r.kind == ValKind::Float) {
                double rv = as_double(r);
                if (rv == 0.0) throw_py("ZeroDivisionError", "float division by zero");
                return Value::make_float(as_double(l) / rv);
            }
            if (l.kind == ValKind::Rat || r.kind == ValKind::Rat) {
                return Value::make_rat(as_bigrat(l) / as_bigrat(r));
            }
            BigInt lb = as_bigint(l), rb = as_bigint(r);
            if (rb.is_zero()) throw_py("ZeroDivisionError", "division by zero");
            return Value::make_float(BigRat(lb, rb).to_double());
        }
        if (op == "//") {
            if (!is_numeric(l) || !is_numeric(r)) throw_py("TypeError", "unsupported operand type(s) for //");
            if (l.kind == ValKind::Float || r.kind == ValKind::Float) {
                double lv = as_double(l), rv = as_double(r);
                if (rv == 0.0) throw_py("ZeroDivisionError", "float floor division by zero");
                double mod = std::fmod(lv, rv);
                double div = (lv - mod) / rv;
                if (mod != 0.0 && ((rv < 0.0) != (mod < 0.0))) div -= 1.0;
                return Value::make_float(std::floor(div));
            }
            if (l.kind == ValKind::Rat || r.kind == ValKind::Rat) {
                BigRat q = as_bigrat(l) / as_bigrat(r);
                return Value::make_int(BigInt::divmod_floor(q.num(), q.den()).first);
            }
            return Value::make_int(BigInt::divmod_floor(as_bigint(l), as_bigint(r)).first);
        }
        if (op == "%") {
            if (!is_numeric(l) || !is_numeric(r)) throw_py("TypeError", "unsupported operand type(s) for %");
            if (l.kind == ValKind::Float || r.kind == ValKind::Float) {
                double lv = as_double(l), rv = as_double(r);
                if (rv == 0.0) throw_py("ZeroDivisionError", "float modulo");
                double mod = std::fmod(lv, rv);
                if (mod != 0.0) {
                    if ((rv < 0.0) != (mod < 0.0)) mod += rv;
                } else {
                    mod = std::copysign(0.0, rv);
                }
                return Value::make_float(mod);
            }
            if (l.kind == ValKind::Rat || r.kind == ValKind::Rat) {
                BigRat lr = as_bigrat(l), rr = as_bigrat(r);
                BigRat q = lr / rr;
                BigInt qf = BigInt::divmod_floor(q.num(), q.den()).first;
                return Value::make_rat(lr - rr * BigRat(qf));
            }
            return Value::make_int(BigInt::divmod_floor(as_bigint(l), as_bigint(r)).second);
        }
        if (op == "**") {
            if (!is_numeric(l) || !is_numeric(r)) throw_py("TypeError", "unsupported operand type(s) for **");
            if (l.kind == ValKind::Rat && is_exact_int_or_bool(r)) {
                return Value::make_rat(l.rval.pow_int(as_int64(r)));
            }
            if (is_exact_int_or_bool(l) && is_exact_int_or_bool(r)) {
                BigInt lb = as_bigint(l), rb = as_bigint(r);
                if (!rb.is_neg()) {
                    if (!rb.fits_int64()) {
                        if (lb.abs_val() > BigInt(1)) throw_sandbox("Exponentiation result too large");
                        if (lb == BigInt(0)) return Value::make_int64(0);
                        if (lb == BigInt(1)) return Value::make_int64(1);
                        return Value::make_int64(rb.is_odd() ? -1 : 1);
                    }
                    return Value::make_int(BigInt::pow_int(lb, rb.to_int64(), kMaxPowResultBits));
                }
                if (lb.is_zero()) throw_py("ZeroDivisionError", "0.0 cannot be raised to a negative power");
                return Value::make_float(std::pow(lb.to_double(), rb.to_double()));
            }
            double ld = as_double(l), rd = as_double(r);
            if (ld == 0.0 && rd < 0.0) throw_py("ZeroDivisionError", "0.0 cannot be raised to a negative power");
            return Value::make_float(std::pow(ld, rd));
        }
        if (op == "@") {
            if (l.kind != ValKind::List || r.kind != ValKind::List || l.list_ptr->empty() || r.list_ptr->empty()) {
                throw_py("TypeError", "@ requires non-empty 2D list matrices");
            }
            size_t m = l.list_ptr->size();
            if ((*l.list_ptr)[0].kind != ValKind::List || (*r.list_ptr)[0].kind != ValKind::List) {
                throw_py("TypeError", "@ requires 2D list matrices");
            }
            size_t k = (*l.list_ptr)[0].list_ptr->size();
            size_t n = (*r.list_ptr)[0].list_ptr->size();
            if (m > 64 || k > 64 || n > 64) throw_sandbox("Matrix multiply dimension exceeds limit (64)");
            if (r.list_ptr->size() != k) throw_py("ValueError", "matrix multiply inner dimension mismatch");
            for (const auto& row : *l.list_ptr) {
                if (row.kind != ValKind::List || row.list_ptr->size() != k) {
                    throw_py("ValueError", "ragged left matrix in @");
                }
            }
            for (const auto& row : *r.list_ptr) {
                if (row.kind != ValKind::List || row.list_ptr->size() != n) {
                    throw_py("ValueError", "ragged right matrix in @");
                }
            }
            ValueList out(m);
            charge_alloc(static_cast<int64_t>(m * n + m));
            for (size_t i = 0; i < m; ++i) {
                ValueList row(n);
                for (size_t j = 0; j < n; ++j) {
                    Value acc = Value::make_int64(0);
                    for (size_t p = 0; p < k; ++p) {
                        tick();
                        acc = eval_binop("+", acc, eval_binop("*", (*(*l.list_ptr)[i].list_ptr)[p], (*(*r.list_ptr)[p].list_ptr)[j]));
                    }
                    row[j] = std::move(acc);
                }
                out[i] = Value::make_list(std::move(row));
            }
            return Value::make_list(std::move(out));
        }
        if (op == "&" || op == "|" || op == "^") {
            if (l.kind == ValKind::Set && r.kind == ValKind::Set) {
                ValueList out;
                if (op == "|") {
                    for (const auto& x : *l.list_ptr) set_insert(out, x);
                    for (const auto& x : *r.list_ptr) set_insert(out, x);
                } else if (op == "&") {
                    for (const auto& x : *l.list_ptr) {
                        for (const auto& y : *r.list_ptr) if (val_equal(x, y)) { set_insert(out, x); break; }
                    }
                } else {
                    for (const auto& x : *l.list_ptr) {
                        bool f = false;
                        for (const auto& y : *r.list_ptr) if (val_equal(x, y)) { f = true; break; }
                        if (!f) set_insert(out, x);
                    }
                    for (const auto& x : *r.list_ptr) {
                        bool f = false;
                        for (const auto& y : *l.list_ptr) if (val_equal(x, y)) { f = true; break; }
                        if (!f) set_insert(out, x);
                    }
                }
                return Value::make_set(std::move(out));
            }
            if (!is_exact_int_or_bool(l) || !is_exact_int_or_bool(r)) throw_py("TypeError", "bitwise op requires ints");
            BigInt lb = as_bigint(l), rb = as_bigint(r);
            if (op == "&") return Value::make_int(lb.bit_and(rb));
            if (op == "|") return Value::make_int(lb.bit_or(rb));
            return Value::make_int(lb.bit_xor(rb));
        }
        if (op == "<<" || op == ">>") {
            if (!is_exact_int_or_bool(l) || !is_exact_int_or_bool(r)) throw_py("TypeError", "shift requires ints");
            BigInt lb = as_bigint(l), rb = as_bigint(r);
            if (rb.is_neg()) throw_py("ValueError", "negative shift count");
            if (op == "<<") {
                if (!rb.fits_int64() || rb.to_int64() > kMaxPowResultBits) {
                    throw_sandbox("Bit shift exceeds sandbox limit");
                }
                return Value::make_int(lb.lshift(rb.to_int64(), kMaxPowResultBits));
            }
            if (!rb.fits_int64()) return Value::make_int64(lb.is_neg() ? -1 : 0);
            return Value::make_int(lb.rshift(rb.to_int64()));
        }
        throw_sandbox("Unsupported binary operator: " + op);
        return Value::make_none();
    }

    // -----------------------------------------------------------------------
    // Comprehensions
    // -----------------------------------------------------------------------
    void eval_comp_gens(
        const std::vector<CompGen>& gens,
        size_t idx,
        EnvMap& local_env,
        const std::function<void(EnvMap&)>& emit_fn) {
        if (idx >= gens.size()) {
            emit_fn(local_env);
            return;
        }
        const auto& g = gens[idx];
        Value iterable = eval_expr(g.iter, local_env);
        if (iterable.kind == ValKind::Range) {
            int64_t n = iterable.range_val.length();
            if (n > kMaxRangeLen) throw_sandbox("range length exceeds limit");
            for (int64_t i = 0; i < n; ++i) {
                tick();
                EnvMap sub = local_env;
                assign_target(g.target, Value::make_int64(iterable.range_val.at(i)), sub);
                bool ok = true;
                for (const auto& cond : g.ifs) {
                    if (!is_truthy(eval_expr(cond, sub))) { ok = false; break; }
                }
                if (ok) eval_comp_gens(gens, idx + 1, sub, emit_fn);
            }
            return;
        }
        ValueList items = materialize_iterable(iterable);
        for (const auto& item : items) {
            tick();
            EnvMap sub = local_env;
            assign_target(g.target, item, sub);
            bool ok = true;
            for (const auto& cond : g.ifs) {
                if (!is_truthy(eval_expr(cond, sub))) { ok = false; break; }
            }
            if (ok) eval_comp_gens(gens, idx + 1, sub, emit_fn);
        }
    }

    // -----------------------------------------------------------------------
    // Expression Evaluation
    // -----------------------------------------------------------------------
    Value eval_expr(const ExprPtr& e, EnvMap& local_env) {
        tick();
        switch (e->kind) {
            case ExprKind::NoneLit: return Value::make_none();
            case ExprKind::BoolLit: return Value::make_bool(e->bval);
            case ExprKind::IntLit: return Value::make_int(e->ival);
            case ExprKind::FloatLit: return Value::make_float(e->fval);
            case ExprKind::StrLit: return Value::make_str(e->sval);
            case ExprKind::Name: return lookup(e->sval, local_env);
            case ExprKind::FStr: {
                std::string out;
                for (size_t i = 0; i < e->elts.size(); ++i) {
                    Value v = eval_expr(e->elts[i], local_env);
                    if (!e->fstr_is_expr[i]) {
                        out += v.sval;
                    } else {
                        const std::string& spec = e->ops[i];
                        if (!spec.empty() && spec.back() == 'f' && is_numeric(v)) {
                            int prec = 6;
                            auto dot = spec.find('.');
                            if (dot != std::string::npos) {
                                std::string pstr = spec.substr(dot + 1, spec.size() - dot - 2);
                                if (pstr.empty()) {
                                    prec = 0;
                                } else {
                                    int parsed_p = 0;
                                    auto [pptr, pec] = std::from_chars(
                                        pstr.data(), pstr.data() + pstr.size(), parsed_p);
                                    if (pec != std::errc{} || pptr != pstr.data() + pstr.size()) {
                                        throw_py("ValueError", "Invalid format specifier");
                                    }
                                    prec = parsed_p;
                                }
                            }
                            prec = std::clamp(prec, 0, 20);
                            char buf[128];
                            auto [tptr, tec] = std::to_chars(
                                buf, buf + sizeof(buf), as_double(v), std::chars_format::fixed, prec);
                            if (tec == std::errc{}) {
                                out.append(buf, tptr);
                            } else {
                                std::snprintf(buf, sizeof(buf), "%.*f", prec, as_double(v));
                                std::string fb(buf);
                                std::replace(fb.begin(), fb.end(), ',', '.');
                                out += fb;
                            }
                        } else {
                            out += value_to_print_str(v);
                        }
                    }
                }
                return Value::make_str(std::move(out));
            }
            case ExprKind::ListLit: {
                ValueList xs; xs.reserve(e->elts.size());
                for (const auto& el : e->elts) xs.push_back(eval_expr(el, local_env));
                charge_alloc(static_cast<int64_t>(xs.size()) + 1);
                return Value::make_list(std::move(xs));
            }
            case ExprKind::TupleLit: {
                ValueList xs; xs.reserve(e->elts.size());
                for (const auto& el : e->elts) xs.push_back(eval_expr(el, local_env));
                charge_alloc(static_cast<int64_t>(xs.size()) + 1);
                return Value::make_tuple(std::move(xs));
            }
            case ExprKind::SetLit: {
                ValueList xs;
                for (const auto& el : e->elts) set_insert(xs, eval_expr(el, local_env));
                charge_alloc(static_cast<int64_t>(xs.size()) + 1);
                return Value::make_set(std::move(xs));
            }
            case ExprKind::DictLit: {
                DictEntries d;
                for (size_t i = 0; i < e->elts.size(); ++i) {
                    dict_set(d, eval_expr(e->elts[i], local_env), eval_expr(e->vals[i], local_env));
                }
                charge_alloc(static_cast<int64_t>(d.size()) + 1);
                return Value::make_dict(std::move(d));
            }
            case ExprKind::UnaryOp: {
                Value v = eval_expr(e->a, local_env);
                if (e->sval == "not") return Value::make_bool(!is_truthy(v));
                if (e->sval == "+") {
                    if (!is_numeric(v)) throw_py("TypeError", "bad operand for unary +");
                    if (v.kind == ValKind::Bool) return Value::make_int64(v.bval ? 1 : 0);
                    return v;
                }
                if (e->sval == "-") {
                    if (v.kind == ValKind::Int) return Value::make_int(-v.ival);
                    if (v.kind == ValKind::Bool) return Value::make_int64(v.bval ? -1 : 0);
                    if (v.kind == ValKind::Rat) return Value::make_rat(-v.rval);
                    if (v.kind == ValKind::Float) return Value::make_float(-v.fval);
                    throw_py("TypeError", "bad operand for unary -");
                }
                if (e->sval == "~") {
                    if (!is_exact_int_or_bool(v)) throw_py("TypeError", "bad operand for ~");
                    return Value::make_int(as_bigint(v).bit_not());
                }
                throw_sandbox("Unsupported unary op");
            }
            case ExprKind::BinOp: {
                Value l = eval_expr(e->a, local_env);
                Value r = eval_expr(e->b, local_env);
                return eval_binop(e->sval, l, r);
            }
            case ExprKind::BoolOp: {
                if (e->sval == "and") {
                    Value v = Value::make_bool(true);
                    for (const auto& el : e->elts) {
                        v = eval_expr(el, local_env);
                        if (!is_truthy(v)) return v;
                    }
                    return v;
                }
                Value v = Value::make_bool(false);
                for (const auto& el : e->elts) {
                    v = eval_expr(el, local_env);
                    if (is_truthy(v)) return v;
                }
                return v;
            }
            case ExprKind::Compare: {
                Value left = eval_expr(e->a, local_env);
                for (size_t i = 0; i < e->ops.size(); ++i) {
                    Value right = eval_expr(e->vals[i], local_env);
                    const auto& op = e->ops[i];
                    bool ok = false;
                    if (op == "==") ok = val_equal(left, right);
                    else if (op == "!=") ok = !val_equal(left, right);
                    else if (op == "<") ok = val_compare(left, right) < 0;
                    else if (op == "<=") ok = val_compare(left, right) <= 0;
                    else if (op == ">") ok = val_compare(left, right) > 0;
                    else if (op == ">=") ok = val_compare(left, right) >= 0;
                    else if (op == "is" || op == "is not") {
                        bool same = (left.kind == right.kind) &&
                                    ((left.kind == ValKind::None) ||
                                     (left.kind == ValKind::Bool && left.bval == right.bval) ||
                                     (left.kind == ValKind::Int && left.ival == right.ival) ||
                                     (left.kind == ValKind::List && left.list_ptr.get() == right.list_ptr.get()));
                        ok = (op == "is") ? same : !same;
                    } else if (op == "in" || op == "not in") {
                        bool found = false;
                        if (right.kind == ValKind::Str) {
                            if (left.kind != ValKind::Str) throw_py("TypeError", "'in <string>' requires string as left operand");
                            found = (right.sval.find(left.sval) != std::string::npos);
                        } else if (right.kind == ValKind::Dict) {
                            found = (dict_find(*right.dict_ptr, left) != nullptr);
                        } else if (right.kind == ValKind::Range) {
                            if (is_exact_int_or_bool(left) && as_bigint(left).fits_int64()) {
                                __int128 x = as_int64(left);
                                __int128 st = right.range_val.start;
                                __int128 sp = right.range_val.stop;
                                __int128 sd = right.range_val.step;
                                if (sd > 0) found = (x >= st && x < sp && ((x - st) % sd == 0));
                                else found = (x <= st && x > sp && ((st - x) % (-sd) == 0));
                            }
                        } else {
                            ValueList xs = materialize_iterable(right);
                            for (const auto& x : xs) if (val_equal(left, x)) { found = true; break; }
                        }
                        ok = (op == "in") ? found : !found;
                    }
                    if (!ok) return Value::make_bool(false);
                    left = std::move(right);
                }
                return Value::make_bool(true);
            }
            case ExprKind::IfExp:
                return is_truthy(eval_expr(e->a, local_env)) ? eval_expr(e->b, local_env) : eval_expr(e->c, local_env);
            case ExprKind::Subscript: {
                Value obj = eval_expr(e->a, local_env);
                if (e->b->kind == ExprKind::Slice) {
                    if (obj.kind == ValKind::List || obj.kind == ValKind::Tuple) {
                        int64_t n = static_cast<int64_t>(obj.list_ptr->size());
                        auto [start, stop, step] = resolve_slice(e->b, n, local_env);
                        ValueList out;
                        if (step > 0) for (__int128 i = start; i < stop; i += step) out.push_back((*obj.list_ptr)[static_cast<size_t>(i)]);
                        else for (__int128 i = start; i > stop; i += step) out.push_back((*obj.list_ptr)[static_cast<size_t>(i)]);
                        return obj.kind == ValKind::List ? Value::make_list(std::move(out)) : Value::make_tuple(std::move(out));
                    }
                    if (obj.kind == ValKind::Str) {
                        ValueList chars = materialize_iterable(obj);
                        int64_t n = static_cast<int64_t>(chars.size());
                        auto [start, stop, step] = resolve_slice(e->b, n, local_env);
                        std::string out;
                        if (step > 0) for (__int128 i = start; i < stop; i += step) out += chars[static_cast<size_t>(i)].sval;
                        else for (__int128 i = start; i > stop; i += step) out += chars[static_cast<size_t>(i)].sval;
                        return Value::make_str(std::move(out));
                    }
                    throw_py("TypeError", "object is not sliceable");
                }
                Value idx = eval_expr(e->b, local_env);
                if (obj.kind == ValKind::Dict) {
                    Value* found = dict_find(*obj.dict_ptr, idx);
                    if (!found) throw_py("KeyError", format_inner(idx));
                    return *found;
                }
                if (obj.kind == ValKind::List || obj.kind == ValKind::Tuple) {
                    int64_t i = as_int64(idx);
                    int64_t n = static_cast<int64_t>(obj.list_ptr->size());
                    if (i < 0) i += n;
                    if (i < 0 || i >= n) throw_py("IndexError", "sequence index out of range");
                    return (*obj.list_ptr)[static_cast<size_t>(i)];
                }
                if (obj.kind == ValKind::Str) {
                    ValueList chars = materialize_iterable(obj);
                    int64_t i = as_int64(idx);
                    int64_t n = static_cast<int64_t>(chars.size());
                    if (i < 0) i += n;
                    if (i < 0 || i >= n) throw_py("IndexError", "string index out of range");
                    return chars[static_cast<size_t>(i)];
                }
                if (obj.kind == ValKind::Range) {
                    int64_t i = as_int64(idx);
                    int64_t n = obj.range_val.length();
                    if (i < 0) i += n;
                    if (i < 0 || i >= n) throw_py("IndexError", "range object index out of range");
                    return Value::make_int64(obj.range_val.at(i));
                }
                throw_py("TypeError", "object is not subscriptable");
            }
            case ExprKind::Attr: {
                if (!e->sval.empty() && e->sval[0] == '_') {
                    throw_sandbox("Forbidden attribute: ." + e->sval);
                }
                Value obj = eval_expr(e->a, local_env);
                if (obj.kind == ValKind::MathNS) {
                    if (e->sval == "pi") return Value::make_float(3.14159265358979323846);
                    if (e->sval == "e") return Value::make_float(2.71828182845904523536);
                    static const std::set<std::string> kMHelpers = {
                        "frac", "rat", "gcd", "lcm", "isprime", "factor", "modpow",
                        "comb", "perm", "factorial", "solve", "simplify", "expand",
                        "diff", "integ", "mat", "det", "inv", "dot", "norm",
                        "sqrt", "log", "log2", "log10", "exp", "sin", "cos", "tan",
                        "floor", "ceil", "sum", "prod", "stats", "hex", "bin", "bits", "verify"
                    };
                    if (!kMHelpers.count(e->sval)) {
                        throw_py("AttributeError", "m has no helper '" + e->sval + "'");
                    }
                    return Value::make_builtin("m." + e->sval);
                }
                if (obj.kind == ValKind::HostNS) {
                    if (obj.sval == "kb") {
                        static const std::set<std::string> kKbHelpers = {"search", "get", "links"};
                        if (!kKbHelpers.count(e->sval)) {
                            throw_py("AttributeError", "kb has no helper '" + e->sval + "'");
                        }
                        return Value::make_builtin("kb." + e->sval);
                    }
                    if (obj.sval == "sym") {
                        static const std::set<std::string> kSymHelpers = {"find", "sig", "callers", "imports"};
                        if (!kSymHelpers.count(e->sval)) {
                            throw_py("AttributeError", "sym has no helper '" + e->sval + "'");
                        }
                        return Value::make_builtin("sym." + e->sval);
                    }
                    throw_sandbox("Unknown host namespace: " + obj.sval);
                }
                if (obj.kind == ValKind::Rat) {
                    if (e->sval == "numerator") return Value::make_int(obj.rval.num());
                    if (e->sval == "denominator") return Value::make_int(obj.rval.den());
                }
                if (obj.kind == ValKind::ExcInst && e->sval == "args") {
                    return Value::make_tuple({Value::make_str(obj.exc.msg)});
                }
                // Safe methods allowlist
                if (obj.kind == ValKind::List) {
                    static const std::set<std::string> m = {"append", "extend", "pop", "insert", "remove", "clear", "index", "count", "sort", "reverse", "copy"};
                    if (m.count(e->sval)) return Value::make_bound(obj, e->sval);
                } else if (obj.kind == ValKind::Dict) {
                    static const std::set<std::string> m = {"get", "keys", "values", "items", "pop", "update", "copy", "clear", "setdefault"};
                    if (m.count(e->sval)) return Value::make_bound(obj, e->sval);
                } else if (obj.kind == ValKind::Set) {
                    static const std::set<std::string> m = {"add", "remove", "discard", "pop", "union", "intersection", "difference", "copy", "clear"};
                    if (m.count(e->sval)) return Value::make_bound(obj, e->sval);
                } else if (obj.kind == ValKind::Tuple) {
                    if (e->sval == "index" || e->sval == "count") return Value::make_bound(obj, e->sval);
                } else if (obj.kind == ValKind::Str) {
                    static const std::set<std::string> m = {"lower", "upper", "strip", "lstrip", "rstrip", "split", "splitlines", "join", "replace", "startswith", "endswith", "find", "count", "isdigit", "isalpha", "isalnum", "islower", "isupper", "isspace", "isnumeric", "title"};
                    if (m.count(e->sval)) return Value::make_bound(obj, e->sval);
                }
                throw_sandbox("Disallowed attribute '" + e->sval + "'");
            }
            case ExprKind::Call: {
                Value fn = eval_expr(e->a, local_env);
                ValueList args;
                std::map<std::string, Value> kwargs;
                for (const auto& ca : e->args) {
                    if (ca.is_starred) {
                        ValueList exp = materialize_iterable(eval_expr(ca.value, local_env));
                        args.insert(args.end(), exp.begin(), exp.end());
                    } else if (!ca.kw_name.empty()) {
                        kwargs[ca.kw_name] = eval_expr(ca.value, local_env);
                    } else {
                        args.push_back(eval_expr(ca.value, local_env));
                    }
                }
                return invoke_callable(fn, args, kwargs);
            }
            case ExprKind::Lambda: {
                auto uf = std::make_shared<UserFunc>();
                uf->name = "<lambda>";
                uf->is_lambda = true;
                uf->params = e->ops;
                for (const auto& dv : e->vals) uf->defaults.push_back(eval_expr(dv, local_env));
                uf->lambda_body = e->a;
                if (&local_env != &env) uf->captured_locals = local_env;
                return Value::make_func(std::move(uf));
            }
            case ExprKind::ListComp:
            case ExprKind::GenExp: {
                ValueList out;
                eval_comp_gens(e->gens, 0, local_env, [&](EnvMap& sub) {
                    if (static_cast<int64_t>(out.size()) >= kMaxContainerRep) throw_sandbox("Comprehension exceeds size limit");
                    out.push_back(eval_expr(e->a, sub));
                });
                charge_alloc(static_cast<int64_t>(out.size()) + 1);
                return Value::make_list(std::move(out));
            }
            case ExprKind::SetComp: {
                ValueList out;
                eval_comp_gens(e->gens, 0, local_env, [&](EnvMap& sub) {
                    set_insert(out, eval_expr(e->a, sub));
                });
                charge_alloc(static_cast<int64_t>(out.size()) + 1);
                return Value::make_set(std::move(out));
            }
            case ExprKind::DictComp: {
                DictEntries out;
                eval_comp_gens(e->gens, 0, local_env, [&](EnvMap& sub) {
                    dict_set(out, eval_expr(e->a, sub), eval_expr(e->b, sub));
                });
                charge_alloc(static_cast<int64_t>(out.size()) + 1);
                return Value::make_dict(std::move(out));
            }
            default:
                throw_sandbox("Unsupported expression node");
        }
        return Value::make_none();
    }

    // -----------------------------------------------------------------------
    // Callables: User Functions, Bound Methods, Builtins, `m.*` Namespace
    // -----------------------------------------------------------------------
    Value invoke_callable(const Value& fn, const ValueList& args, const std::map<std::string, Value>& kwargs) {
        if (fn.kind == ValKind::Func) return call_user_func(*fn.func_ptr, args, kwargs);
        if (fn.kind == ValKind::ExcClass) {
            std::string msg = args.empty() ? "" : value_to_print_str(args[0]);
            return Value::make_exc_inst(fn.sval, msg);
        }
        if (fn.kind == ValKind::BoundMethod) return call_bound_method(*fn.bound.obj, fn.bound.method, args, kwargs);
        if (fn.kind == ValKind::Builtin) {
            if (fn.sval.rfind("m.", 0) == 0) {
                return call_math_ns(fn.sval.substr(2), args, kwargs);
            }
            if (fn.sval.rfind("kb.", 0) == 0) {
                return call_host_ns("kb", fn.sval.substr(3), args, kwargs);
            }
            if (fn.sval.rfind("sym.", 0) == 0) {
                return call_host_ns("sym", fn.sval.substr(4), args, kwargs);
            }
            return call_builtin(fn.sval, args, kwargs);
        }
        throw_py("TypeError", "Object is not callable");
        return Value::make_none();
    }

    // -----------------------------------------------------------------------
    // Bounded JSON Codec & Read-Only Host Callback Bridge (`kb.*` / `sym.*`)
    // -----------------------------------------------------------------------
    static void encode_value_json(const Value& v, std::string& out, int depth, size_t max_bytes) {
        if (depth > 32) throw_coproc("Host call argument nesting too deep");
        if (out.size() > max_bytes) throw_sandbox("Host call argument payload too large");
        switch (v.kind) {
            case ValKind::None: out += "null"; return;
            case ValKind::Bool: out += (v.bval ? "true" : "false"); return;
            case ValKind::Int: out += v.ival.to_string(); return;
            case ValKind::Float:
                if (!std::isfinite(v.fval)) throw_py("ValueError", "Non-finite float not supported in host call");
                out += format_double_g10(v.fval);
                return;
            case ValKind::Rat:
                out += format_double_g10(v.rval.to_double());
                return;
            case ValKind::Str:
                out += json_escape(v.sval);
                return;
            case ValKind::List:
            case ValKind::Tuple:
                out.push_back('[');
                for (size_t i = 0; i < v.list_ptr->size(); ++i) {
                    if (i > 0) out.push_back(',');
                    encode_value_json((*v.list_ptr)[i], out, depth + 1, max_bytes);
                }
                out.push_back(']');
                return;
            case ValKind::Dict:
                out.push_back('{');
                for (size_t i = 0; i < v.dict_ptr->size(); ++i) {
                    if (i > 0) out.push_back(',');
                    const auto& kv = (*v.dict_ptr)[i];
                    if (kv.first.kind != ValKind::Str) {
                        throw_py("TypeError", "Host call dict keys must be str");
                    }
                    out += json_escape(kv.first.sval);
                    out.push_back(':');
                    encode_value_json(kv.second, out, depth + 1, max_bytes);
                }
                out.push_back('}');
                return;
            default:
                throw_py("TypeError", "Unsupported argument type for host call");
        }
    }

    struct MiniJsonParser {
        const std::string& s;
        size_t pos = 0;
        Impl& repl;

        void skip_ws() {
            while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
                ++pos;
            }
        }

        static void append_utf8(std::string& out, uint32_t cp) {
            if (cp <= 0x7Fu) {
                out.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FFu) {
                out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else if (cp <= 0xFFFFu) {
                out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else if (cp <= 0x10FFFFu) {
                out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        }

        uint32_t parse_hex4() {
            if (pos + 4 > s.size()) throw_coproc("Invalid JSON \\u escape");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                char c = s[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + (c - 'a'));
                else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + (c - 'A'));
                else throw_coproc("Invalid hex digit in JSON \\u escape");
            }
            return v;
        }

        std::string parse_str() {
            if (pos >= s.size() || s[pos] != '"') throw_coproc("Expected JSON string");
            ++pos;
            std::string out;
            while (pos < s.size()) {
                char c = s[pos++];
                if (c == '"') return out;
                if (c == '\\') {
                    if (pos >= s.size()) throw_coproc("Unterminated JSON escape");
                    char e = s[pos++];
                    switch (e) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            uint32_t u1 = parse_hex4();
                            if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                                if (pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                                    size_t saved = pos;
                                    pos += 2;
                                    uint32_t u2 = parse_hex4();
                                    if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                        uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                        append_utf8(out, cp);
                                    } else {
                                        pos = saved;
                                        append_utf8(out, 0xFFFDu);
                                    }
                                } else {
                                    append_utf8(out, 0xFFFDu);
                                }
                            } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                                append_utf8(out, 0xFFFDu);
                            } else {
                                append_utf8(out, u1);
                            }
                            break;
                        }
                        default:
                            throw_coproc("Unknown JSON escape");
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw_coproc("Unterminated JSON string");
        }

        Value parse_val(int depth) {
            if (depth > 32) throw_coproc("Host response JSON nesting too deep");
            skip_ws();
            if (pos >= s.size()) throw_coproc("Unexpected end of host JSON");
            char c = s[pos];
            if (c == '"') {
                std::string str = parse_str();
                repl.charge_alloc(static_cast<int64_t>(str.size() / 16) + 1);
                return Value::make_str(std::move(str));
            }
            if (c == '[') {
                ++pos;
                ValueList arr;
                skip_ws();
                if (pos < s.size() && s[pos] == ']') {
                    ++pos;
                    repl.charge_alloc(1);
                    return Value::make_list(std::move(arr));
                }
                while (true) {
                    repl.tick();
                    if (static_cast<int64_t>(arr.size()) >= kMaxContainerRep) {
                        throw_sandbox("Host JSON array exceeds sandbox limit");
                    }
                    arr.push_back(parse_val(depth + 1));
                    skip_ws();
                    if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                    if (pos < s.size() && s[pos] == ']') { ++pos; break; }
                    throw_coproc("Malformed JSON array from host");
                }
                repl.charge_alloc(static_cast<int64_t>(arr.size()) + 1);
                return Value::make_list(std::move(arr));
            }
            if (c == '{') {
                ++pos;
                DictEntries obj;
                std::unordered_map<std::string, size_t> key_slots;
                skip_ws();
                if (pos < s.size() && s[pos] == '}') {
                    ++pos;
                    repl.charge_alloc(1);
                    return Value::make_dict(std::move(obj));
                }
                while (true) {
                    repl.tick();
                    if (static_cast<int64_t>(obj.size()) >= kMaxContainerRep) {
                        throw_sandbox("Host JSON object exceeds sandbox limit");
                    }
                    skip_ws();
                    std::string key = parse_str();
                    skip_ws();
                    if (pos >= s.size() || s[pos] != ':') throw_coproc("Expected ':' in host JSON");
                    ++pos;
                    Value val = parse_val(depth + 1);
                    auto it = key_slots.find(key);
                    if (it != key_slots.end()) {
                        obj[it->second].second = std::move(val);
                    } else {
                        key_slots.emplace(key, obj.size());
                        obj.emplace_back(Value::make_str(std::move(key)), std::move(val));
                    }
                    skip_ws();
                    if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                    if (pos < s.size() && s[pos] == '}') { ++pos; break; }
                    throw_coproc("Malformed JSON object from host");
                }
                repl.charge_alloc(static_cast<int64_t>(obj.size()) + 1);
                return Value::make_dict(std::move(obj));
            }
            if (s.compare(pos, 4, "true") == 0) { pos += 4; return Value::make_bool(true); }
            if (s.compare(pos, 5, "false") == 0) { pos += 5; return Value::make_bool(false); }
            if (s.compare(pos, 4, "null") == 0) { pos += 4; return Value::make_none(); }
            if (c == '-' || (c >= '0' && c <= '9')) {
                size_t start = pos;
                bool is_float = false;
                if (s[pos] == '-') ++pos;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
                if (pos < s.size() && s[pos] == '.') {
                    is_float = true;
                    ++pos;
                    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
                }
                if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
                    is_float = true;
                    ++pos;
                    if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
                    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
                }
                std::string num_s = s.substr(start, pos - start);
                if (is_float) {
                    double dv = parse_double_c_locale(num_s, false);
                    if (!std::isfinite(dv)) throw_coproc("Non-finite number in host JSON");
                    return Value::make_float(dv);
                }
                return Value::make_int(BigInt::from_string(num_s, 10));
            }
            throw_coproc("Unexpected token in host JSON");
        }
    };

    Value call_host_ns(
        const std::string& ns,
        const std::string& method,
        const ValueList& args,
        const std::map<std::string, Value>& kwargs) {
        if (!host_cb) {
            throw_coproc("Host callback not registered for " + ns + "." + method);
        }
        std::string payload = "{\"args\":[";
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) payload.push_back(',');
            encode_value_json(args[i], payload, 0, 65536);
        }
        payload += "],\"kwargs\":{";
        bool first_kw = true;
        for (const auto& [k, v] : kwargs) {
            if (!first_kw) payload.push_back(',');
            first_kw = false;
            payload += json_escape(k);
            payload.push_back(':');
            encode_value_json(v, payload, 0, 65536);
        }
        payload += "}}";
        if (payload.size() > 65536) {
            throw_sandbox("Host call argument payload too large");
        }

        std::string resp = host_cb(ns, method, payload);
        if (resp.size() > 1024 * 1024) {
            throw_sandbox("Host callback response exceeds 1 MiB safety cap");
        }
        MiniJsonParser parser{resp, 0, *this};
        Value env_val = parser.parse_val(0);
        parser.skip_ws();
        if (parser.pos != resp.size() || env_val.kind != ValKind::Dict) {
            throw_coproc("Invalid JSON envelope returned by host callback");
        }

        const Value* ok_v = dict_find(*env_val.dict_ptr, Value::make_str("ok"));
        if (!ok_v || !is_truthy(*ok_v)) {
            const Value* et_v = dict_find(*env_val.dict_ptr, Value::make_str("error_type"));
            const Value* em_v = dict_find(*env_val.dict_ptr, Value::make_str("error"));
            std::string et = (et_v && et_v->kind == ValKind::Str && !et_v->sval.empty())
                                 ? et_v->sval
                                 : "RuntimeError";
            std::string em = (em_v && em_v->kind == ValKind::Str)
                                 ? em_v->sval
                                 : "Host callback failed";
            if (et == "SandboxViolation" || et == "SecurityViolationError") {
                throw_sandbox(em);
            }
            if (et == "StepLimitError") throw_step_limit(em);
            if (et == "CoprocTimeoutError") throw_timeout(em);
            if (et == "CoprocError") throw_coproc(em);
            throw_py(et, em);
        }
        const Value* val_v = dict_find(*env_val.dict_ptr, Value::make_str("value"));
        return val_v ? *val_v : Value::make_none();
    }

    Value call_user_func(const UserFunc& uf, const ValueList& args, const std::map<std::string, Value>& kwargs) {
        if (depth >= limits.max_recursion) {
            throw_coproc("Maximum recursion depth (" + std::to_string(limits.max_recursion) + ") exceeded");
        }
        EnvMap bound = uf.captured_locals;
        size_t n_params = uf.params.size();
        size_t n_def = uf.defaults.size();
        size_t def_start = n_params - n_def;
        for (size_t i = 0; i < n_params; ++i) {
            const std::string& p = uf.params[i];
            if (i < args.size()) bound[p] = args[i];
            else if (kwargs.count(p)) bound[p] = kwargs.at(p);
            else if (i >= def_start) bound[p] = uf.defaults[i - def_start];
            else throw_py("TypeError", "Missing required argument '" + p + "'");
        }
        for (const auto& [k, _] : kwargs) {
            if (std::find(uf.params.begin(), uf.params.end(), k) == uf.params.end()) {
                throw_py("TypeError", "Unexpected keyword argument: " + k);
            }
        }
        ++depth;
        struct Guard { int& d; ~Guard() { --d; } } g{depth};
        if (uf.is_lambda) return eval_expr(uf.lambda_body, bound);
        try {
            for (const auto& st : uf.body) exec_stmt(st, bound);
        } catch (const ReturnSignal& ret) {
            return ret.value;
        }
        return Value::make_none();
    }

    Value call_bound_method(Value& obj, const std::string& m, const ValueList& args, const std::map<std::string, Value>& kwargs) {
        if (obj.kind == ValKind::List) {
            auto& vec = *obj.list_ptr;
            if (m == "append") {
                if (args.size() != 1) throw_py("TypeError", "append() takes 1 argument");
                if (contains_ptr(args[0], obj.list_ptr.get())) throw_sandbox("Cyclic container reference not allowed");
                if (static_cast<int64_t>(vec.size()) >= kMaxContainerRep) throw_sandbox("List exceeds size limit");
                vec.push_back(args[0]);
                return Value::make_none();
            }
            if (m == "extend") {
                if (args.size() != 1) throw_py("TypeError", "extend() takes 1 argument");
                ValueList extra = materialize_iterable(args[0]);
                if (static_cast<int64_t>(vec.size() + extra.size()) > kMaxContainerRep) throw_sandbox("List exceeds size limit");
                for (const auto& x : extra) {
                    if (contains_ptr(x, obj.list_ptr.get())) throw_sandbox("Cyclic container reference not allowed");
                    vec.push_back(x);
                }
                return Value::make_none();
            }
            if (m == "pop") {
                if (vec.empty()) throw_py("IndexError", "pop from empty list");
                int64_t idx = args.empty() ? static_cast<int64_t>(vec.size()) - 1 : as_int64(args[0]);
                if (idx < 0) idx += static_cast<int64_t>(vec.size());
                if (idx < 0 || idx >= static_cast<int64_t>(vec.size())) throw_py("IndexError", "pop index out of range");
                Value res = vec[static_cast<size_t>(idx)];
                vec.erase(vec.begin() + idx);
                return res;
            }
            if (m == "insert") {
                if (args.size() != 2) throw_py("TypeError", "insert() takes 2 arguments");
                if (contains_ptr(args[1], obj.list_ptr.get())) throw_sandbox("Cyclic container reference not allowed");
                if (static_cast<int64_t>(vec.size()) >= kMaxContainerRep) throw_sandbox("List exceeds size limit");
                charge_alloc(1);
                int64_t idx = as_int64(args[0]);
                int64_t n = static_cast<int64_t>(vec.size());
                if (idx < 0) idx += n;
                idx = std::clamp<int64_t>(idx, 0, n);
                vec.insert(vec.begin() + idx, args[1]);
                return Value::make_none();
            }
            if (m == "remove") {
                if (args.size() != 1) throw_py("TypeError", "remove() takes 1 argument");
                for (auto it = vec.begin(); it != vec.end(); ++it) {
                    if (val_equal(*it, args[0])) { vec.erase(it); return Value::make_none(); }
                }
                throw_py("ValueError", "list.remove(x): x not in list");
            }
            if (m == "clear") { vec.clear(); return Value::make_none(); }
            if (m == "reverse") { std::reverse(vec.begin(), vec.end()); return Value::make_none(); }
            if (m == "copy") { return Value::make_list(vec); }
            if (m == "count") {
                if (args.size() != 1) throw_py("TypeError", "count() takes 1 argument");
                int64_t c = 0;
                for (const auto& x : vec) if (val_equal(x, args[0])) ++c;
                return Value::make_int64(c);
            }
            if (m == "index") {
                if (args.empty()) throw_py("TypeError", "index() takes at least 1 argument");
                for (size_t i = 0; i < vec.size(); ++i) if (val_equal(vec[i], args[0])) return Value::make_int64(static_cast<int64_t>(i));
                throw_py("ValueError", "x is not in list");
            }
            if (m == "sort") {
                bool rev = kwargs.count("reverse") && is_truthy(kwargs.at("reverse"));
                Value key_fn = kwargs.count("key") ? kwargs.at("key") : Value::make_none();
                ValueList snap = vec; // Snapshot prevents UAF if key_fn mutates `vec`!
                std::vector<std::pair<Value, Value>> decorated;
                decorated.reserve(snap.size());
                for (const auto& x : snap) {
                    Value k = (key_fn.kind == ValKind::None) ? x : invoke_callable(key_fn, {x}, {});
                    decorated.emplace_back(std::move(k), x);
                }
                std::stable_sort(decorated.begin(), decorated.end(), [&](const auto& a, const auto& b) {
                    int c = val_compare(a.first, b.first);
                    return rev ? (c > 0) : (c < 0);
                });
                vec.clear();
                for (auto& kv : decorated) vec.push_back(std::move(kv.second));
                return Value::make_none();
            }
        }
        if (obj.kind == ValKind::Dict) {
            auto& d = *obj.dict_ptr;
            if (m == "get") {
                if (args.empty() || args.size() > 2) throw_py("TypeError", "dict.get takes 1 or 2 args");
                Value* f = dict_find(d, args[0]);
                return f ? *f : (args.size() == 2 ? args[1] : Value::make_none());
            }
            if (m == "keys") {
                ValueList out; for (const auto& kv : d) out.push_back(kv.first);
                return Value::make_list(std::move(out));
            }
            if (m == "values") {
                ValueList out; for (const auto& kv : d) out.push_back(kv.second);
                return Value::make_list(std::move(out));
            }
            if (m == "items") {
                ValueList out; for (const auto& kv : d) out.push_back(Value::make_tuple({kv.first, kv.second}));
                return Value::make_list(std::move(out));
            }
            if (m == "pop") {
                if (args.empty()) throw_py("TypeError", "dict.pop requires key");
                for (auto it = d.begin(); it != d.end(); ++it) {
                    if (val_equal(it->first, args[0])) { Value res = it->second; d.erase(it); return res; }
                }
                if (args.size() >= 2) return args[1];
                throw_py("KeyError", format_inner(args[0]));
            }
            if (m == "clear") { d.clear(); return Value::make_none(); }
            if (m == "copy") { return Value::make_dict(d); }
            if (m == "update") {
                if (args.size() == 1 && args[0].kind == ValKind::Dict) {
                    DictEntries snap = *args[0].dict_ptr; // Snapshot prevents UAF on d.update(d) with NaN keys!
                    for (const auto& kv : snap) dict_set(d, kv.first, kv.second);
                }
                return Value::make_none();
            }
            if (m == "setdefault") {
                if (args.empty()) throw_py("TypeError", "setdefault requires key");
                Value* f = dict_find(d, args[0]);
                if (f) return *f;
                Value def = args.size() >= 2 ? args[1] : Value::make_none();
                dict_set(d, args[0], def);
                return def;
            }
        }
        if (obj.kind == ValKind::Set) {
            auto& s = *obj.list_ptr;
            if (m == "add" && args.size() == 1) { set_insert(s, args[0]); return Value::make_none(); }
            if (m == "discard" && args.size() == 1) {
                for (auto it = s.begin(); it != s.end(); ++it) if (val_equal(*it, args[0])) { s.erase(it); break; }
                return Value::make_none();
            }
            if (m == "remove" && args.size() == 1) {
                for (auto it = s.begin(); it != s.end(); ++it) if (val_equal(*it, args[0])) { s.erase(it); return Value::make_none(); }
                throw_py("KeyError", format_inner(args[0]));
            }
            if (m == "clear") { s.clear(); return Value::make_none(); }
            if (m == "copy") { return Value::make_set(s); }
        }
        if (obj.kind == ValKind::Tuple) {
            auto& vec = *obj.list_ptr;
            if (m == "count" && args.size() == 1) {
                int64_t c = 0; for (const auto& x : vec) if (val_equal(x, args[0])) ++c;
                return Value::make_int64(c);
            }
            if (m == "index" && !args.empty()) {
                for (size_t i = 0; i < vec.size(); ++i) if (val_equal(vec[i], args[0])) return Value::make_int64(static_cast<int64_t>(i));
                throw_py("ValueError", "tuple.index(x): x not in tuple");
            }
        }
        if (obj.kind == ValKind::Str) {
            const std::string& s = obj.sval;
            if (m == "lower") {
                std::string out = s;
                for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                return Value::make_str(std::move(out));
            }
            if (m == "upper") {
                std::string out = s;
                for (char& ch : out) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                return Value::make_str(std::move(out));
            }
            if (m == "strip" || m == "lstrip" || m == "rstrip") {
                std::string chars = (args.size() == 1 && args[0].kind == ValKind::Str) ? args[0].sval : " \t\r\n\v\f";
                size_t l = (m == "rstrip") ? 0 : s.find_first_not_of(chars);
                if (l == std::string::npos) return Value::make_str("");
                size_t r = (m == "lstrip") ? s.size() - 1 : s.find_last_not_of(chars);
                return Value::make_str(s.substr(l, r - l + 1));
            }
            if (m == "split") {
                ValueList parts;
                if (args.empty() || args[0].kind == ValKind::None) {
                    size_t i = 0;
                    while (i < s.size()) {
                        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
                        if (i >= s.size()) break;
                        size_t start = i;
                        while (i < s.size() && !std::isspace(static_cast<unsigned char>(s[i]))) ++i;
                        parts.push_back(Value::make_str(s.substr(start, i - start)));
                    }
                } else {
                    const std::string& sep = args[0].sval;
                    if (sep.empty()) throw_py("ValueError", "empty separator");
                    size_t pos = 0;
                    while (true) {
                        auto f = s.find(sep, pos);
                        if (f == std::string::npos) { parts.push_back(Value::make_str(s.substr(pos))); break; }
                        parts.push_back(Value::make_str(s.substr(pos, f - pos)));
                        pos = f + sep.size();
                    }
                }
                return Value::make_list(std::move(parts));
            }
            if (m == "splitlines") {
                ValueList parts;
                size_t pos = 0;
                while (pos < s.size()) {
                    auto f = s.find('\n', pos);
                    if (f == std::string::npos) { parts.push_back(Value::make_str(s.substr(pos))); break; }
                    std::string line = s.substr(pos, f - pos);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    parts.push_back(Value::make_str(std::move(line)));
                    pos = f + 1;
                }
                return Value::make_list(std::move(parts));
            }
            if (m == "join" && args.size() == 1) {
                ValueList xs = materialize_iterable(args[0]);
                std::string out;
                for (size_t i = 0; i < xs.size(); ++i) {
                    if (xs[i].kind != ValKind::Str) throw_py("TypeError", "join expects strings");
                    if (i > 0) out += s;
                    out += xs[i].sval;
                    if (static_cast<int64_t>(out.size()) > kMaxContainerRep) throw_sandbox("join exceeds size limit");
                }
                return Value::make_str(std::move(out));
            }
            if (m == "replace" && args.size() >= 2) {
                const std::string& old_s = args[0].sval;
                const std::string& new_s = args[1].sval;
                if (old_s.empty()) return Value::make_str(s);
                std::string out;
                size_t pos = 0;
                while (true) {
                    auto f = s.find(old_s, pos);
                    if (f == std::string::npos) { out += s.substr(pos); break; }
                    out += s.substr(pos, f - pos) + new_s;
                    pos = f + old_s.size();
                    if (static_cast<int64_t>(out.size()) > kMaxContainerRep) throw_sandbox("replace exceeds size limit");
                }
                return Value::make_str(std::move(out));
            }
            if (m == "startswith" && args.size() == 1) return Value::make_bool(s.rfind(args[0].sval, 0) == 0);
            if (m == "endswith" && args.size() == 1) {
                const auto& suf = args[0].sval;
                return Value::make_bool(s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0);
            }
            if (m == "find" && args.size() >= 1) {
                auto f = s.find(args[0].sval);
                return Value::make_int64(f == std::string::npos ? -1 : static_cast<int64_t>(f));
            }
            if (m == "count" && args.size() == 1) {
                const auto& sub = args[0].sval;
                if (sub.empty()) return Value::make_int64(static_cast<int64_t>(s.size()) + 1);
                int64_t c = 0; size_t pos = 0;
                while ((pos = s.find(sub, pos)) != std::string::npos) { ++c; pos += sub.size(); }
                return Value::make_int64(c);
            }
            if (m == "isdigit" || m == "isnumeric") {
                bool ok = !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char ch) { return std::isdigit(ch); });
                return Value::make_bool(ok);
            }
            if (m == "isalpha") {
                bool ok = !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char ch) { return std::isalpha(ch); });
                return Value::make_bool(ok);
            }
            if (m == "isalnum") {
                bool ok = !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char ch) { return std::isalnum(ch); });
                return Value::make_bool(ok);
            }
        }
        throw_py("AttributeError", "unsupported method call: " + m);
        return Value::make_none();
    }

    Value call_builtin(const std::string& name, const ValueList& args, const std::map<std::string, Value>& kwargs) {
        if (name == "print") {
            if (kwargs.count("file") && kwargs.at("file").kind != ValKind::None) {
                throw_sandbox("print() file argument is forbidden in sandbox");
            }
            std::string sep = " ", end = "\n";
            if (kwargs.count("sep")) {
                if (kwargs.at("sep").kind != ValKind::Str) throw_py("TypeError", "sep must be str");
                sep = kwargs.at("sep").sval;
            }
            if (kwargs.count("end")) {
                if (kwargs.at("end").kind != ValKind::Str) throw_py("TypeError", "end must be str");
                end = kwargs.at("end").sval;
            }
            std::string line;
            for (size_t i = 0; i < args.size(); ++i) {
                if (i > 0) line += sep;
                line += value_to_print_str(args[i]);
            }
            line += end;
            if (print_buf_chars < kObsMaxChars * 4) {
                print_buf_chars += line.size();
                print_buf.push_back(std::move(line));
            }
            return Value::make_none();
        }
        if (name == "len") {
            if (args.size() != 1) throw_py("TypeError", "len() takes 1 argument");
            const auto& v = args[0];
            if (v.kind == ValKind::Str) return Value::make_int64(static_cast<int64_t>(utf8_codepoint_len(v.sval)));
            if (v.kind == ValKind::List || v.kind == ValKind::Tuple || v.kind == ValKind::Set) return Value::make_int64(static_cast<int64_t>(v.list_ptr->size()));
            if (v.kind == ValKind::Dict) return Value::make_int64(static_cast<int64_t>(v.dict_ptr->size()));
            if (v.kind == ValKind::Range) return Value::make_int64(v.range_val.length());
            throw_py("TypeError", "object has no len()");
        }
        if (name == "range") {
            int64_t start = 0, stop = 0, step = 1;
            if (args.size() == 1) stop = as_int64(args[0]);
            else if (args.size() == 2) { start = as_int64(args[0]); stop = as_int64(args[1]); }
            else if (args.size() == 3) { start = as_int64(args[0]); stop = as_int64(args[1]); step = as_int64(args[2]); }
            else throw_py("TypeError", "range expected 1..3 arguments");
            if (step == 0) throw_py("ValueError", "range() arg 3 must not be zero");
            RangeVal rv{start, stop, step};
            if (rv.length() > kMaxRangeLen) {
                throw_sandbox("range length " + std::to_string(rv.length()) + " exceeds limit " + std::to_string(kMaxRangeLen));
            }
            return Value::make_range(rv);
        }
        if (name == "abs") {
            if (args.size() != 1) throw_py("TypeError", "abs() takes 1 argument");
            const auto& v = args[0];
            if (v.kind == ValKind::Int) return Value::make_int(v.ival.abs_val());
            if (v.kind == ValKind::Bool) return Value::make_int64(v.bval ? 1 : 0);
            if (v.kind == ValKind::Rat) return Value::make_rat(v.rval < BigRat(0) ? -v.rval : v.rval);
            if (v.kind == ValKind::Float) return Value::make_float(std::abs(v.fval));
            throw_py("TypeError", "bad operand type for abs()");
        }
        if (name == "int") {
            if (args.empty()) return Value::make_int64(0);
            if (args[0].kind == ValKind::Str) {
                int base = args.size() >= 2 ? static_cast<int>(as_int64(args[1])) : 10;
                return Value::make_int(BigInt::from_string(args[0].sval, base));
            }
            if (args[0].kind == ValKind::Int) return args[0];
            if (args[0].kind == ValKind::Bool) return Value::make_int64(args[0].bval ? 1 : 0);
            if (args[0].kind == ValKind::Rat) return Value::make_int(BigInt::divmod_trunc(args[0].rval.num(), args[0].rval.den()).first);
            if (args[0].kind == ValKind::Float) {
                double d = args[0].fval;
                if (!std::isfinite(d)) throw_py("OverflowError", "cannot convert non-finite float to int");
                double tr = std::trunc(d);
                if (tr >= -9007199254740992.0 && tr <= 9007199254740992.0) return Value::make_int64(static_cast<int64_t>(tr));
                return Value::make_int(BigRat::from_double_str(tr).num());
            }
            throw_py("TypeError", "int() argument invalid");
        }
        if (name == "float") {
            if (args.empty()) return Value::make_float(0.0);
            if (args[0].kind == ValKind::Str) {
                std::string s = strip_ws(args[0].sval);
                if (s.empty()) throw_py("ValueError", "could not convert string to float");
                char* endptr = nullptr;
                double v = std::strtod(s.c_str(), &endptr);
                if (endptr != s.c_str() + s.size()) {
                    throw_py("ValueError", "could not convert string to float: '" + args[0].sval + "'");
                }
                return Value::make_float(v);
            }
            return Value::make_float(as_double(args[0]));
        }
        if (name == "bool") { return Value::make_bool(args.empty() ? false : is_truthy(args[0])); }
        if (name == "str") { return Value::make_str(args.empty() ? "" : value_to_print_str(args[0])); }
        if (name == "list") { return args.empty() ? Value::make_list({}) : Value::make_list(materialize_iterable(args[0])); }
        if (name == "tuple") { return args.empty() ? Value::make_tuple({}) : Value::make_tuple(materialize_iterable(args[0])); }
        if (name == "set") {
            ValueList out;
            if (!args.empty()) for (const auto& x : materialize_iterable(args[0])) set_insert(out, x);
            return Value::make_set(std::move(out));
        }
        if (name == "dict") {
            DictEntries out;
            if (!args.empty()) {
                if (args[0].kind == ValKind::Dict) out = *args[0].dict_ptr;
                else {
                    for (const auto& item : materialize_iterable(args[0])) {
                        ValueList pair = materialize_iterable(item);
                        if (pair.size() != 2) throw_py("ValueError", "dict update sequence element has wrong length");
                        dict_set(out, pair[0], pair[1]);
                    }
                }
            }
            for (const auto& [k, v] : kwargs) dict_set(out, Value::make_str(k), v);
            return Value::make_dict(std::move(out));
        }
        if (name == "sum") {
            if (args.empty()) throw_py("TypeError", "sum() requires iterable");
            Value acc = (args.size() >= 2) ? args[1] : Value::make_int64(0);
            for (const auto& x : materialize_iterable(args[0])) acc = eval_binop("+", acc, x);
            return acc;
        }
        if (name == "min" || name == "max") {
            bool is_max = (name == "max");
            ValueList items = (args.size() == 1) ? materialize_iterable(args[0]) : args;
            if (items.empty()) {
                if (kwargs.count("default")) return kwargs.at("default");
                throw_py("ValueError", name + "() arg is an empty sequence");
            }
            Value key_fn = kwargs.count("key") ? kwargs.at("key") : Value::make_none();
            Value best = items[0];
            Value best_k = (key_fn.kind == ValKind::None) ? best : invoke_callable(key_fn, {best}, {});
            for (size_t i = 1; i < items.size(); ++i) {
                Value k = (key_fn.kind == ValKind::None) ? items[i] : invoke_callable(key_fn, {items[i]}, {});
                int c = val_compare(k, best_k);
                if (is_max ? (c > 0) : (c < 0)) { best = items[i]; best_k = std::move(k); }
            }
            return best;
        }
        if (name == "sorted") {
            if (args.empty()) throw_py("TypeError", "sorted() requires iterable");
            Value lst = Value::make_list(materialize_iterable(args[0]));
            call_bound_method(lst, "sort", {}, kwargs);
            return lst;
        }
        if (name == "reversed") {
            if (args.size() != 1) throw_py("TypeError", "reversed() takes 1 argument");
            ValueList xs = materialize_iterable(args[0]);
            std::reverse(xs.begin(), xs.end());
            return Value::make_list(std::move(xs));
        }
        if (name == "enumerate") {
            if (args.empty()) throw_py("TypeError", "enumerate() requires iterable");
            BigInt idx = (args.size() >= 2) ? as_bigint(args[1]) : BigInt(0);
            ValueList out;
            for (const auto& x : materialize_iterable(args[0])) {
                out.push_back(Value::make_tuple({Value::make_int(idx), x}));
                idx = idx + BigInt(1);
            }
            return Value::make_list(std::move(out));
        }
        if (name == "zip") {
            std::vector<ValueList> cols;
            size_t min_len = args.empty() ? 0 : std::numeric_limits<size_t>::max();
            for (const auto& a : args) {
                cols.push_back(materialize_iterable(a));
                min_len = std::min(min_len, cols.back().size());
            }
            ValueList out;
            for (size_t i = 0; i < min_len; ++i) {
                ValueList row;
                for (const auto& col : cols) row.push_back(col[i]);
                out.push_back(Value::make_tuple(std::move(row)));
            }
            return Value::make_list(std::move(out));
        }
        if (name == "map") {
            if (args.size() < 2) throw_py("TypeError", "map() requires function and iterable");
            ValueList xs = materialize_iterable(args[1]);
            ValueList out;
            for (const auto& x : xs) out.push_back(invoke_callable(args[0], {x}, {}));
            return Value::make_list(std::move(out));
        }
        if (name == "filter") {
            if (args.size() != 2) throw_py("TypeError", "filter() requires 2 arguments");
            ValueList xs = materialize_iterable(args[1]);
            ValueList out;
            for (const auto& x : xs) {
                bool keep = (args[0].kind == ValKind::None) ? is_truthy(x) : is_truthy(invoke_callable(args[0], {x}, {}));
                if (keep) out.push_back(x);
            }
            return Value::make_list(std::move(out));
        }
        if (name == "all") {
            if (args.size() != 1) throw_py("TypeError", "all() takes exactly 1 argument");
            for (const auto& x : materialize_iterable(args[0])) if (!is_truthy(x)) return Value::make_bool(false);
            return Value::make_bool(true);
        }
        if (name == "any") {
            if (args.size() != 1) throw_py("TypeError", "any() takes exactly 1 argument");
            for (const auto& x : materialize_iterable(args[0])) if (is_truthy(x)) return Value::make_bool(true);
            return Value::make_bool(false);
        }
        if (name == "divmod") {
            if (args.size() != 2) throw_py("TypeError", "divmod() takes 2 args");
            auto [q, r] = BigInt::divmod_floor(as_bigint(args[0]), as_bigint(args[1]));
            return Value::make_tuple({Value::make_int(std::move(q)), Value::make_int(std::move(r))});
        }
        if (name == "pow") {
            if (args.size() == 3) return Value::make_int(BigInt::modpow(as_bigint(args[0]), as_bigint(args[1]), as_bigint(args[2])));
            if (args.size() == 2) return eval_binop("**", args[0], args[1]);
            throw_py("TypeError", "pow() takes 2 or 3 arguments");
        }
        if (name == "round") {
            if (args.empty() || args.size() > 2) throw_py("TypeError", "round() takes 1 or 2 arguments");
            double v = as_double(args[0]);
            if (args.size() == 1) {
                if (!std::isfinite(v)) throw_py("OverflowError", "cannot convert non-finite float to integer");
                double r = std::nearbyint(v);
                if (r >= -9007199254740992.0 && r <= 9007199254740992.0) return Value::make_int64(static_cast<int64_t>(r));
                return Value::make_int(BigRat::from_double_str(r).num());
            }
            int64_t nd = as_int64(args[1]);
            if (nd < -300 || nd > 300) return Value::make_float(nd > 0 ? v : 0.0);
            double p = std::pow(10.0, static_cast<double>(nd));
            return Value::make_float(std::nearbyint(v * p) / p);
        }
        if (name == "hex") {
            if (args.size() != 1) throw_py("TypeError", "hex() takes 1 argument");
            return Value::make_str(as_bigint(args[0]).to_hex());
        }
        if (name == "bin") {
            if (args.size() != 1) throw_py("TypeError", "bin() takes 1 argument");
            return Value::make_str(as_bigint(args[0]).to_bin());
        }
        if (name == "oct") {
            if (args.size() != 1) throw_py("TypeError", "oct() takes 1 argument");
            return Value::make_str(as_bigint(args[0]).to_oct());
        }
        if (name == "ord") {
            if (args.size() != 1 || args[0].kind != ValKind::Str || args[0].sval.size() != 1) throw_py("TypeError", "ord() expected single ASCII char");
            return Value::make_int64(static_cast<unsigned char>(args[0].sval[0]));
        }
        if (name == "chr") {
            if (args.size() != 1) throw_py("TypeError", "chr() takes 1 argument");
            int64_t cp = as_int64(args[0]);
            if (cp < 0 || cp > 127) throw_py("ValueError", "chr() out of ASCII range");
            return Value::make_str(std::string(1, static_cast<char>(cp)));
        }
        if (name == "Fraction") return call_math_ns("frac", args, kwargs);
        throw_py("NameError", "unknown builtin: " + name);
        return Value::make_none();
    }

    // -----------------------------------------------------------------------
    // `m.*` Coprocessor Namespace (1:1 parity with coproc_c_repl.py)
    // -----------------------------------------------------------------------
    Value call_math_ns(const std::string& fn, const ValueList& args, const std::map<std::string, Value>& /*kwargs*/) {
        if (fn == "frac" || fn == "rat") {
            if (args.size() == 2) {
                return Value::make_rat(as_bigrat(args[0]) / as_bigrat(args[1]));
            }
            if (args.size() == 1) {
                if (args[0].kind == ValKind::Str) return Value::make_rat(BigRat::from_string(args[0].sval));
                return Value::make_rat(as_bigrat(args[0]));
            }
            throw_coproc("m.frac expects 1 or 2 arguments");
        }
        if (fn == "gcd") {
            BigInt g(0);
            for (const auto& a : args) g = BigInt::gcd(g, as_bigint(a));
            return Value::make_int(std::move(g));
        }
        if (fn == "lcm") {
            if (args.empty()) return Value::make_int64(1);
            BigInt l = as_bigint(args[0]).abs_val();
            for (size_t i = 1; i < args.size(); ++i) l = BigInt::lcm(l, as_bigint(args[i]));
            return Value::make_int(std::move(l));
        }
        if (fn == "isprime") {
            if (args.size() != 1) throw_py("TypeError", "m.isprime takes 1 arg");
            return Value::make_bool(isprime_bigint(as_bigint(args[0])));
        }
        if (fn == "factor") {
            if (args.size() != 1) throw_py("TypeError", "m.factor takes 1 arg");
            auto facs = factor_bigint(as_bigint(args[0]));
            DictEntries d;
            for (const auto& [p, e] : facs) d.emplace_back(Value::make_int(p), Value::make_int64(e));
            return Value::make_dict(std::move(d));
        }
        if (fn == "modpow") {
            if (args.size() != 3) throw_py("TypeError", "m.modpow takes 3 args");
            return Value::make_int(BigInt::modpow(as_bigint(args[0]), as_bigint(args[1]), as_bigint(args[2])));
        }
        if (fn == "comb") {
            if (args.size() != 2) throw_py("TypeError", "m.comb takes 2 args");
            return Value::make_int(comb_bigint(as_int64(args[0]), as_int64(args[1]), limits.max_bigint_bits));
        }
        if (fn == "perm") {
            if (args.empty() || args.size() > 2) throw_py("TypeError", "m.perm takes 1 or 2 args");
            int64_t n = as_int64(args[0]);
            int64_t k = (args.size() == 2) ? as_int64(args[1]) : n;
            return Value::make_int(perm_bigint(n, k, limits.max_bigint_bits));
        }
        if (fn == "factorial") {
            if (args.size() != 1) throw_py("TypeError", "m.factorial takes 1 arg");
            return Value::make_int(factorial_bigint(as_int64(args[0])));
        }
        if (fn == "expand" || fn == "simplify") {
            if (args.size() != 1) throw_py("TypeError", "m." + fn + " takes 1 arg");
            if (fn == "simplify" && args[0].kind == ValKind::Rat) return args[0];
            return Value::make_str(Poly::parse(value_to_print_str(args[0])).to_str());
        }
        if (fn == "diff") {
            if (args.empty()) throw_py("TypeError", "m.diff requires expr");
            std::string var = (args.size() >= 2) ? value_to_print_str(args[1]) : "x";
            int64_t order = (args.size() >= 3) ? as_int64(args[2]) : 1;
            if (order < 0 || order > 10) throw_coproc("diff order must be in [0, 10]");
            Poly p = Poly::parse(value_to_print_str(args[0]));
            for (int64_t i = 0; i < order; ++i) p = p.diff(var);
            return Value::make_str(p.to_str());
        }
        if (fn == "integ") {
            if (args.empty()) throw_py("TypeError", "m.integ requires expr");
            if (args[0].kind == ValKind::Func || args[0].kind == ValKind::Builtin) {
                if (args.size() < 3) throw_coproc("Numerical m.integ(fn, a, b) requires bounds");
                double af = as_double(args[1]), bf = as_double(args[2]);
                int n = 200;
                double h = (bf - af) / n;
                double s = as_double(invoke_callable(args[0], {Value::make_float(af)}, {})) +
                           as_double(invoke_callable(args[0], {Value::make_float(bf)}, {}));
                for (int i = 1; i < n; ++i) {
                    s += ((i & 1) ? 4.0 : 2.0) * as_double(invoke_callable(args[0], {Value::make_float(af + i * h)}, {}));
                }
                return Value::make_float(s * h / 3.0);
            }
            std::string var = (args.size() >= 2) ? value_to_print_str(args[1]) : "x";
            Poly p = Poly::parse(value_to_print_str(args[0])).integ(var);
            if (args.size() >= 4) {
                BigRat af = as_bigrat(args[2]), bf = as_bigrat(args[3]);
                BigRat res = p.eval_at({{var, bf}}) - p.eval_at({{var, af}});
                return Value::make_rat(std::move(res));
            }
            return Value::make_str(p.to_str());
        }
        if (fn == "solve") {
            if (args.empty()) throw_coproc("m.solve requires arguments");
            // Case 1: Matrix linear system m.solve(A, b)
            if (args.size() == 2 && (args[0].kind == ValKind::List || args[0].kind == ValKind::Tuple) &&
                !args[0].list_ptr->empty() &&
                ((*args[0].list_ptr)[0].kind == ValKind::List || (*args[0].list_ptr)[0].kind == ValKind::Tuple)) {
                auto rows_v = *args[0].list_ptr;
                auto b_v = materialize_iterable(args[1]);
                bool all_exact = true;
                for (const auto& r : rows_v) for (const auto& x : materialize_iterable(r)) if (!is_exact_scalar(x)) all_exact = false;
                for (const auto& x : b_v) if (!is_exact_scalar(x)) all_exact = false;
                if (all_exact) {
                    std::vector<std::vector<BigRat>> A;
                    for (const auto& r : rows_v) {
                        std::vector<BigRat> row;
                        for (const auto& x : materialize_iterable(r)) row.push_back(as_bigrat(x));
                        A.push_back(std::move(row));
                    }
                    std::vector<BigRat> b;
                    for (const auto& x : b_v) b.push_back(as_bigrat(x));
                    auto sol = exact_linear_solve(A, b);
                    ValueList out;
                    for (auto& x : sol) out.push_back(Value::make_rat(std::move(x)));
                    return Value::make_list(std::move(out));
                }
                std::vector<std::vector<double>> A;
                for (const auto& r : rows_v) {
                    std::vector<double> row;
                    for (const auto& x : materialize_iterable(r)) row.push_back(as_double(x));
                    A.push_back(std::move(row));
                }
                std::vector<double> b;
                for (const auto& x : b_v) b.push_back(as_double(x));
                auto sol = float_linear_solve(A, b);
                ValueList out;
                for (double x : sol) out.push_back(Value::make_float(x));
                return Value::make_list(std::move(out));
            }
            // Case 2: Single polynomial equation
            if (args[0].kind == ValKind::Str) {
                Poly p = Poly::parse(args[0].sval);
                std::vector<std::string> vs;
                if (args.size() >= 2 && args[1].kind != ValKind::None) {
                    if (args[1].kind == ValKind::Str) vs.push_back(args[1].sval);
                    else for (const auto& x : materialize_iterable(args[1])) vs.push_back(value_to_print_str(x));
                } else {
                    vs = p.variables();
                }
                if (vs.size() != 1) throw_coproc("Single equation requires 1 unknown");
                const std::string& v = vs[0];
                for (const auto& pv : p.variables()) {
                    if (pv != v) throw_coproc("Equation contains extraneous variable: " + pv);
                }
                int deg = p.degree(v);
                BigRat c0 = p.coeff_of({});
                BigRat c1 = p.coeff_of({{v, 1}});
                BigRat c2 = p.coeff_of({{v, 2}});
                if (deg == 1) return Value::make_list({Value::make_rat(-c0 / c1)});
                if (deg == 2) {
                    BigRat disc = c1 * c1 - BigRat(4) * c2 * c0;
                    if (disc >= BigRat(0)) {
                        BigInt nr = BigInt::isqrt(disc.num());
                        BigInt dr = BigInt::isqrt(disc.den());
                        if (nr * nr == disc.num() && dr * dr == disc.den()) {
                            BigRat rt(nr, dr);
                            BigRat r1 = (-c1 - rt) / (BigRat(2) * c2);
                            BigRat r2 = (-c1 + rt) / (BigRat(2) * c2);
                            if (r1 == r2) return Value::make_list({Value::make_rat(r1)});
                            if (r2 < r1) std::swap(r1, r2);
                            return Value::make_list({Value::make_rat(r1), Value::make_rat(r2)});
                        }
                        double rt_f = std::sqrt(disc.to_double());
                        double r1 = (-c1.to_double() - rt_f) / (2.0 * c2.to_double());
                        double r2 = (-c1.to_double() + rt_f) / (2.0 * c2.to_double());
                        if (r2 < r1) std::swap(r1, r2);
                        return Value::make_list({Value::make_float(r1), Value::make_float(r2)});
                    }
                    throw_coproc("Complex roots not represented in real-only solver");
                }
                throw_coproc("m.solve supports linear/quadratic single equations");
            }
            // Case 3: Linear system of string equations
            if (args[0].kind == ValKind::List || args[0].kind == ValKind::Tuple) {
                std::vector<Poly> polys;
                std::set<std::string> vset;
                for (const auto& eq : *args[0].list_ptr) {
                    Poly p = Poly::parse(value_to_print_str(eq));
                    for (const auto& v : p.variables()) vset.insert(v);
                    polys.push_back(std::move(p));
                }
                std::vector<std::string> vs;
                if (args.size() >= 2 && args[1].kind != ValKind::None) {
                    if (args[1].kind == ValKind::Str) vs.push_back(args[1].sval);
                    else for (const auto& x : materialize_iterable(args[1])) vs.push_back(value_to_print_str(x));
                } else {
                    vs.assign(vset.begin(), vset.end());
                }
                if (polys.size() != vs.size()) throw_coproc("Need square linear system");
                std::set<std::string> vs_set(vs.begin(), vs.end());
                for (const auto& pv : vset) {
                    if (!vs_set.count(pv)) throw_coproc("Linear system contains extraneous variable: " + pv);
                }
                std::vector<std::vector<BigRat>> A;
                std::vector<BigRat> b;
                for (const auto& p : polys) {
                    if (p.degree() > 1) throw_coproc("Multi-equation m.solve supports linear systems");
                    std::vector<BigRat> row;
                    for (const auto& v : vs) row.push_back(p.coeff_of({{v, 1}}));
                    A.push_back(std::move(row));
                    b.push_back(-p.coeff_of({}));
                }
                auto sol = exact_linear_solve(A, b);
                DictEntries d;
                for (size_t i = 0; i < vs.size(); ++i) {
                    d.emplace_back(Value::make_str(vs[i]), Value::make_rat(sol[i]));
                }
                return Value::make_dict(std::move(d));
            }
            throw_coproc("Unsupported arguments to m.solve()");
        }
        if (fn == "mat") {
            if (args.size() != 1) throw_py("TypeError", "m.mat takes 1 arg");
            ValueList rows = materialize_iterable(args[0]);
            ValueList out;
            for (const auto& r : rows) out.push_back(Value::make_list(materialize_iterable(r)));
            return Value::make_list(std::move(out));
        }
        if (fn == "det" || fn == "inv") {
            if (args.size() != 1) throw_py("TypeError", "m." + fn + " takes 1 arg");
            ValueList rows_v = materialize_iterable(args[0]);
            bool all_exact = true;
            for (const auto& r : rows_v) for (const auto& x : materialize_iterable(r)) if (!is_exact_scalar(x)) all_exact = false;
            if (all_exact) {
                std::vector<std::vector<BigRat>> A;
                for (const auto& r : rows_v) {
                    std::vector<BigRat> row;
                    for (const auto& x : materialize_iterable(r)) row.push_back(as_bigrat(x));
                    A.push_back(std::move(row));
                }
                if (fn == "det") return Value::make_rat(exact_det(A));
                auto invA = exact_inv(A);
                ValueList out;
                for (const auto& r : invA) {
                    ValueList row;
                    for (const auto& x : r) row.push_back(Value::make_rat(x));
                    out.push_back(Value::make_list(std::move(row)));
                }
                return Value::make_list(std::move(out));
            }
            std::vector<std::vector<double>> A;
            for (const auto& r : rows_v) {
                std::vector<double> row;
                for (const auto& x : materialize_iterable(r)) row.push_back(as_double(x));
                A.push_back(std::move(row));
            }
            if (fn == "det") return Value::make_float(float_det(A));
            auto invA = float_inv(A);
            ValueList out;
            for (const auto& r : invA) {
                ValueList row;
                for (double x : r) row.push_back(Value::make_float(x));
                out.push_back(Value::make_list(std::move(row)));
            }
            return Value::make_list(std::move(out));
        }
        if (fn == "dot") {
            if (args.size() != 2) throw_py("TypeError", "m.dot takes 2 args");
            ValueList u = materialize_iterable(args[0]), v = materialize_iterable(args[1]);
            if (u.size() != v.size()) throw_coproc("dot length mismatch");
            bool exact = true;
            for (const auto& x : u) if (!is_exact_scalar(x)) exact = false;
            for (const auto& x : v) if (!is_exact_scalar(x)) exact = false;
            if (exact) {
                BigRat tot(0);
                for (size_t i = 0; i < u.size(); ++i) tot = tot + as_bigrat(u[i]) * as_bigrat(v[i]);
                return tot.is_int() ? Value::make_int(tot.num()) : Value::make_rat(std::move(tot));
            }
            double tot = 0.0;
            for (size_t i = 0; i < u.size(); ++i) tot += as_double(u[i]) * as_double(v[i]);
            return Value::make_float(tot);
        }
        if (fn == "norm") {
            if (args.empty()) throw_py("TypeError", "m.norm takes 1 or 2 args");
            ValueList v = materialize_iterable(args[0]);
            double p = (args.size() >= 2) ? as_double(args[1]) : 2.0;
            if (p == 2.0) {
                double s = 0.0; for (const auto& x : v) { double d = as_double(x); s += d * d; }
                return Value::make_float(std::sqrt(s));
            }
            if (p == 1.0) {
                double s = 0.0; for (const auto& x : v) s += std::abs(as_double(x));
                return Value::make_float(s);
            }
            if (std::isinf(p) && p > 0) {
                double mx = 0.0; for (const auto& x : v) mx = std::max(mx, std::abs(as_double(x)));
                return Value::make_float(mx);
            }
            double s = 0.0; for (const auto& x : v) s += std::pow(std::abs(as_double(x)), p);
            return Value::make_float(std::pow(s, 1.0 / p));
        }
        auto require_args = [&](size_t n_req, const char* helper) {
            if (args.size() < n_req) throw_py("TypeError", std::string("m.") + helper + " missing required argument(s)");
        };
        auto double_to_exact_int = [](double d) -> Value {
            if (!std::isfinite(d)) throw_py("OverflowError", "cannot convert non-finite float to integer");
            if (d >= -9007199254740992.0 && d <= 9007199254740992.0) return Value::make_int64(static_cast<int64_t>(d));
            return Value::make_int(BigRat::from_double_str(d).num());
        };
        if (fn == "sqrt") {
            require_args(1, "sqrt");
            double x = as_double(args[0]);
            if (x < 0.0) throw_py("ValueError", "math domain error");
            return Value::make_float(std::sqrt(x));
        }
        if (fn == "log") {
            require_args(1, "log");
            double x = as_double(args[0]);
            if (x <= 0.0) throw_py("ValueError", "math domain error");
            if (args.size() >= 2) {
                double b = as_double(args[1]);
                if (b <= 0.0 || b == 1.0) throw_py("ValueError", "math domain error");
                return Value::make_float(std::log(x) / std::log(b));
            }
            return Value::make_float(std::log(x));
        }
        if (fn == "log2") {
            require_args(1, "log2");
            double x = as_double(args[0]);
            if (x <= 0.0) throw_py("ValueError", "math domain error");
            return Value::make_float(std::log2(x));
        }
        if (fn == "log10") {
            require_args(1, "log10");
            double x = as_double(args[0]);
            if (x <= 0.0) throw_py("ValueError", "math domain error");
            return Value::make_float(std::log10(x));
        }
        if (fn == "exp") {
            require_args(1, "exp");
            double x = as_double(args[0]);
            double r = std::exp(x);
            if (!std::isfinite(r)) throw_py("OverflowError", "math range error");
            return Value::make_float(r);
        }
        if (fn == "sin") { require_args(1, "sin"); return Value::make_float(std::sin(as_double(args[0]))); }
        if (fn == "cos") { require_args(1, "cos"); return Value::make_float(std::cos(as_double(args[0]))); }
        if (fn == "tan") { require_args(1, "tan"); return Value::make_float(std::tan(as_double(args[0]))); }
        if (fn == "floor") { require_args(1, "floor"); return double_to_exact_int(std::floor(as_double(args[0]))); }
        if (fn == "ceil") { require_args(1, "ceil"); return double_to_exact_int(std::ceil(as_double(args[0]))); }
        if (fn == "sum") {
            require_args(1, "sum");
            ValueList xs = materialize_iterable(args[0]);
            if (xs.empty()) return Value::make_int64(0);
            Value res = xs[0];
            for (size_t i = 1; i < xs.size(); ++i) res = eval_binop("+", res, xs[i]);
            return res;
        }
        if (fn == "prod") {
            require_args(1, "prod");
            ValueList xs = materialize_iterable(args[0]);
            if (xs.empty()) return Value::make_int64(1);
            Value res = xs[0];
            for (size_t i = 1; i < xs.size(); ++i) res = eval_binop("*", res, xs[i]);
            return res;
        }
        if (fn == "stats") {
            require_args(1, "stats");
            ValueList xs = materialize_iterable(args[0]);
            if (xs.empty()) throw_coproc("m.stats requires non-empty input");
            std::vector<double> vals;
            vals.reserve(xs.size());
            double sum = 0.0;
            for (const auto& x : xs) { double d = as_double(x); vals.push_back(d); sum += d; }
            double n = static_cast<double>(vals.size());
            double mean = sum / n;
            double var = 0.0;
            for (double x : vals) var += (x - mean) * (x - mean);
            var /= n;
            double sd = std::sqrt(var);
            std::sort(vals.begin(), vals.end());
            size_t mid = vals.size() / 2;
            double med = (vals.size() % 2 == 1) ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
            DictEntries d;
            d.emplace_back(Value::make_str("n"), Value::make_int64(static_cast<int64_t>(vals.size())));
            d.emplace_back(Value::make_str("mean"), Value::make_float(mean));
            d.emplace_back(Value::make_str("var"), Value::make_float(var));
            d.emplace_back(Value::make_str("std"), Value::make_float(sd));
            d.emplace_back(Value::make_str("median"), Value::make_float(med));
            d.emplace_back(Value::make_str("min"), Value::make_float(vals.front()));
            d.emplace_back(Value::make_str("max"), Value::make_float(vals.back()));
            return Value::make_dict(std::move(d));
        }
        if (fn == "hex") { require_args(1, "hex"); return Value::make_str(as_bigint(args[0]).to_hex()); }
        if (fn == "bin") { require_args(1, "bin"); return Value::make_str(as_bigint(args[0]).to_bin()); }
        if (fn == "bits") {
            require_args(1, "bits");
            BigInt iv = as_bigint(args[0]);
            BigInt av = iv.abs_val();
            DictEntries d;
            d.emplace_back(Value::make_str("bit_length"), Value::make_int64(av.bit_length()));
            d.emplace_back(Value::make_str("popcount"), Value::make_int64(av.popcount()));
            d.emplace_back(Value::make_str("bin"), Value::make_str(iv.to_bin()));
            d.emplace_back(Value::make_str("hex"), Value::make_str(iv.to_hex()));
            return Value::make_dict(std::move(d));
        }
        if (fn == "verify") {
            if (args.empty()) throw_py("TypeError", "m.verify requires cond");
            if (is_truthy(args[0])) return Value::make_str("PASS");
            std::string msg = (args.size() >= 2 && !value_to_print_str(args[1]).empty())
                                  ? ("VERIFY FAILED: " + value_to_print_str(args[1]))
                                  : "VERIFY FAILED";
            throw_py("AssertionError", msg);
        }
        throw_py("AttributeError", "m has no helper '" + fn + "'");
        return Value::make_none();
    }

    // -----------------------------------------------------------------------
    // Statement Execution
    // -----------------------------------------------------------------------
    struct StmtOut {
        bool has_obs = false;
        Value val;
        bool is_assign = false;
    };

    bool match_exc_spec(const Value& spec, const std::string& exc_type) {
        if (spec.kind == ValKind::ExcClass) return py_exc_matches(exc_type, spec.sval);
        if (spec.kind == ValKind::Tuple && !spec.list_ptr->empty()) {
            for (const auto& x : *spec.list_ptr) {
                if (x.kind != ValKind::ExcClass) throw_sandbox("Disallowed exception type in except clause");
            }
            for (const auto& x : *spec.list_ptr) {
                if (py_exc_matches(exc_type, x.sval)) return true;
            }
            return false;
        }
        throw_sandbox("Disallowed exception type in except clause");
        return false;
    }

    StmtOut exec_stmt(const StmtPtr& st, EnvMap& local_env) {
        tick();
        switch (st->kind) {
            case StmtKind::Pass: return {};
            case StmtKind::Break: throw BreakSignal{};
            case StmtKind::Continue: throw ContinueSignal{};
            case StmtKind::Return: {
                Value v = st->expr ? eval_expr(st->expr, local_env) : Value::make_none();
                throw ReturnSignal{std::move(v)};
            }
            case StmtKind::ExprStmt: {
                Value v = eval_expr(st->expr, local_env);
                return {v.kind != ValKind::None, std::move(v), false};
            }
            case StmtKind::Assign: {
                Value v = eval_expr(st->expr, local_env);
                for (const auto& t : st->targets) assign_target(t, v, local_env);
                return {true, std::move(v), true};
            }
            case StmtKind::AugAssign: {
                Value cur = eval_expr(st->expr2, local_env);
                Value rhs = eval_expr(st->expr, local_env);
                Value nv = eval_binop(st->op, cur, rhs);
                assign_target(st->expr2, nv, local_env);
                return {true, std::move(nv), true};
            }
            case StmtKind::Del: {
                for (const auto& t : st->targets) delete_target(t, local_env);
                return {};
            }
            case StmtKind::Assert: {
                if (!is_truthy(eval_expr(st->expr, local_env))) {
                    std::string msg = st->expr2 ? value_to_print_str(eval_expr(st->expr2, local_env)) : "Assertion failed";
                    throw_py("AssertionError", msg);
                }
                return {true, Value::make_str("OK"), false};
            }
            case StmtKind::Raise: {
                if (!st->expr) {
                    if (!active_exc_stack.empty()) {
                        auto& top = active_exc_stack.back();
                        throw_py(top.type_name, top.msg);
                    }
                    throw_py("RuntimeError", "No active exception to reraise");
                }
                Value ev = eval_expr(st->expr, local_env);
                if (ev.kind == ValKind::ExcClass) throw_py(ev.sval, "");
                if (ev.kind == ValKind::ExcInst) throw_py(ev.exc.type_name, ev.exc.msg);
                throw_sandbox("raise target must be a standard Exception");
            }
            case StmtKind::If: {
                const auto& branch = is_truthy(eval_expr(st->expr, local_env)) ? st->body : st->orelse;
                for (const auto& s : branch) exec_stmt(s, local_env);
                return {};
            }
            case StmtKind::For: {
                Value iter = eval_expr(st->expr, local_env);
                bool broke = false;
                auto run_iter = [&](const Value& item) -> bool {
                    tick();
                    assign_target(st->expr2, item, local_env);
                    try {
                        for (const auto& s : st->body) exec_stmt(s, local_env);
                    } catch (const ContinueSignal&) {
                        return false;
                    } catch (const BreakSignal&) {
                        return true;
                    }
                    return false;
                };
                if (iter.kind == ValKind::Range) {
                    int64_t n = iter.range_val.length();
                    if (n > kMaxRangeLen) throw_sandbox("range length exceeds limit");
                    for (int64_t i = 0; i < n; ++i) {
                        if (run_iter(Value::make_int64(iter.range_val.at(i)))) {
                            broke = true;
                            break;
                        }
                    }
                } else {
                    for (const auto& item : materialize_iterable(iter)) {
                        if (run_iter(item)) { broke = true; break; }
                    }
                }
                if (!broke) {
                    for (const auto& s : st->orelse) exec_stmt(s, local_env);
                }
                return {};
            }
            case StmtKind::While: {
                bool broke = false;
                while (is_truthy(eval_expr(st->expr, local_env))) {
                    tick();
                    try {
                        for (const auto& s : st->body) exec_stmt(s, local_env);
                    } catch (const ContinueSignal&) {
                        continue;
                    } catch (const BreakSignal&) {
                        broke = true;
                        break;
                    }
                }
                if (!broke) {
                    for (const auto& s : st->orelse) exec_stmt(s, local_env);
                }
                return {};
            }
            case StmtKind::FuncDef: {
                auto uf = std::make_shared<UserFunc>();
                uf->name = st->op;
                uf->params = st->params;
                for (const auto& dv : st->targets) uf->defaults.push_back(eval_expr(dv, local_env));
                uf->body = st->body;
                if (&local_env != &env) uf->captured_locals = local_env;
                local_env[st->op] = Value::make_func(std::move(uf));
                return {};
            }
            case StmtKind::Try: {
                auto run_finally = [&]() {
                    if (!st->finalbody.empty()) {
                        for (const auto& s : st->finalbody) exec_stmt(s, local_env);
                    }
                };
                try {
                    bool raised_py = false;
                    try {
                        for (const auto& s : st->body) exec_stmt(s, local_env);
                    } catch (const CoprocInternalError&) {
                        throw;
                    } catch (const PyException& pye) {
                        raised_py = true;
                        bool handled = false;
                        for (const auto& h : st->handlers) {
                            bool matched = !h.exc_type || match_exc_spec(eval_expr(h.exc_type, local_env), pye.type_name);
                            if (matched) {
                                handled = true;
                                bool prev_had = false;
                                Value prev_val;
                                if (!h.var_name.empty()) {
                                    auto it = local_env.find(h.var_name);
                                    if (it != local_env.end()) { prev_had = true; prev_val = it->second; }
                                    local_env[h.var_name] = Value::make_exc_inst(pye.type_name, pye.what());
                                }
                                active_exc_stack.push_back({pye.type_name, pye.what()});
                                try {
                                    for (const auto& s : h.body) exec_stmt(s, local_env);
                                } catch (...) {
                                    active_exc_stack.pop_back();
                                    if (!h.var_name.empty()) {
                                        if (prev_had) local_env[h.var_name] = prev_val;
                                        else local_env.erase(h.var_name);
                                    }
                                    throw;
                                }
                                active_exc_stack.pop_back();
                                if (!h.var_name.empty()) {
                                    if (prev_had) local_env[h.var_name] = prev_val;
                                    else local_env.erase(h.var_name);
                                }
                                break;
                            }
                        }
                        if (!handled) throw;
                    }
                    if (!raised_py) {
                        for (const auto& s : st->orelse) exec_stmt(s, local_env);
                    }
                } catch (const CoprocInternalError&) {
                    // NEVER run finally: on SandboxViolation / StepLimitError / CoprocTimeoutError!
                    throw;
                } catch (...) {
                    run_finally();
                    throw;
                }
                run_finally();
                return {};
            }
        }
        return {};
    }

    BlockExecResult eval_block(const std::string& raw_block) {
        auto t0 = std::chrono::steady_clock::now();
        // Split lines & strip fabricated `=> ...` lines
        std::vector<std::string> cleaned;
        size_t pos = 0;
        while (pos <= raw_block.size()) {
            auto nl = raw_block.find('\n', pos);
            std::string ln = (nl == std::string::npos) ? raw_block.substr(pos) : raw_block.substr(pos, nl - pos);
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            if (!is_obs_arrow_line(ln)) cleaned.push_back(std::move(ln));
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        while (!cleaned.empty() && strip_ws(cleaned.front()).empty()) cleaned.erase(cleaned.begin());
        while (!cleaned.empty() && strip_ws(cleaned.back()).empty()) cleaned.pop_back();

        BlockExecResult res;
        if (cleaned.empty()) {
            res.ok = true;
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        std::string source;
        for (size_t i = 0; i < cleaned.size(); ++i) {
            if (i > 0) source.push_back('\n');
            source += cleaned[i];
        }

        std::vector<StmtPtr> stmts;
        try {
            auto toks = tokenize(source);
            Parser parser(std::move(toks), limits.max_parse_depth);
            stmts = parser.parse_module();
        } catch (const CoprocInternalError& e) {
            res.ok = false;
            std::string msg = e.type_name + ": " + e.what();
            res.rendered = source + "\n=> ERROR: " + msg;
            res.errors.push_back(std::move(msg));
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        } catch (const PyException& e) {
            res.ok = false;
            std::string msg = e.type_name + ": " + e.what();
            res.rendered = source + "\n=> ERROR: " + msg;
            res.errors.push_back(std::move(msg));
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        } catch (const std::exception& e) {
            res.ok = false;
            std::string msg = std::string("RuntimeError: ") + e.what();
            res.rendered = source + "\n=> ERROR: " + msg;
            res.errors.push_back(std::move(msg));
            res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        std::vector<std::string> out_lines;
        int prev_end = 0;
        auto flush_prints = [&]() {
            if (print_buf.empty()) return;
            std::string printed;
            for (const auto& chunk : print_buf) printed += chunk;
            while (!printed.empty() && printed.back() == '\n') printed.pop_back();
            if (utf8_codepoint_len(printed) > kObsMaxChars) {
                printed = utf8_truncate_codepoints(printed, kObsMaxChars - 3) + "...";
            }
            printed = sanitize_repl_output_boundary(printed);
            if (printed.empty()) {
                out_lines.push_back("=> ");
            } else {
                size_t p = 0;
                while (p <= printed.size()) {
                    auto nl = printed.find('\n', p);
                    std::string pl = (nl == std::string::npos) ? printed.substr(p) : printed.substr(p, nl - p);
                    out_lines.push_back("=> " + pl);
                    if (nl == std::string::npos) break;
                    p = nl + 1;
                }
            }
            res.observations.push_back(std::move(printed));
        };

        // Block-wide cumulative deadline & allocation cap (prevents multi-statement budget bypass)
        double clamped_ms = std::clamp(limits.timeout_ms, 1.0, 60000.0);
        deadline = std::chrono::steady_clock::now() +
                   std::chrono::microseconds(static_cast<int64_t>(clamped_ms * 1000.0));
        allocs = 0;

        for (size_t idx = 0; idx < stmts.size(); ++idx) {
            const auto& st = stmts[idx];
            int sl = std::max(1, st->start_line);
            int el = (idx + 1 < stmts.size())
                         ? std::max(sl, stmts[idx + 1]->start_line - 1)
                         : static_cast<int>(cleaned.size());
            if (sl <= prev_end) sl = prev_end + 1;
            for (int ln = sl; ln <= el && ln <= static_cast<int>(cleaned.size()); ++ln) {
                out_lines.push_back(cleaned[static_cast<size_t>(ln - 1)]);
            }
            prev_end = std::max(prev_end, el);

            steps = 0;
            depth = 0;
            print_buf.clear();
            print_buf_chars = 0;
            active_exc_stack.clear();

            try {
                StmtOut out = exec_stmt(st, env);
                flush_prints();
                if (out.has_obs) {
                    size_t obs_cap = kObsMaxChars;
                    if (st->kind == StmtKind::ExprStmt && st->expr &&
                        st->expr->kind == ExprKind::Call && st->expr->a &&
                        st->expr->a->kind == ExprKind::Attr && st->expr->a->a &&
                        st->expr->a->a->kind == ExprKind::Name &&
                        (st->expr->a->a->sval == "kb" || st->expr->a->a->sval == "sym")) {
                        obs_cap = kHostObsMaxChars;
                    }
                    std::string fmt = sanitize_repl_output_boundary(
                        format_value(out.val, obs_cap, out.is_assign));
                    out_lines.push_back("=> " + fmt);
                    res.observations.push_back(std::move(fmt));
                }
            } catch (const CoprocInternalError& e) {
                flush_prints();
                std::string msg = sanitize_repl_output_boundary(e.type_name + ": " + e.what());
                out_lines.push_back("=> ERROR: " + msg);
                res.errors.push_back(std::move(msg));
                break;
            } catch (const PyException& e) {
                flush_prints();
                std::string msg = sanitize_repl_output_boundary(e.type_name + ": " + e.what());
                out_lines.push_back("=> ERROR: " + msg);
                res.errors.push_back(std::move(msg));
                break;
            } catch (const BreakSignal&) {
                flush_prints();
                std::string msg = "SyntaxError: 'break' outside loop";
                out_lines.push_back("=> ERROR: " + msg);
                res.errors.push_back(std::move(msg));
                break;
            } catch (const ContinueSignal&) {
                flush_prints();
                std::string msg = "SyntaxError: 'continue' not properly in loop";
                out_lines.push_back("=> ERROR: " + msg);
                res.errors.push_back(std::move(msg));
                break;
            } catch (const ReturnSignal&) {
                flush_prints();
                std::string msg = "SyntaxError: 'return' outside function";
                out_lines.push_back("=> ERROR: " + msg);
                res.errors.push_back(std::move(msg));
                break;
            } catch (const std::exception& e) {
                flush_prints();
                std::string msg = sanitize_repl_output_boundary(std::string("RuntimeError: ") + e.what());
                out_lines.push_back("=> ERROR: " + msg);
                res.errors.push_back(std::move(msg));
                break;
            } catch (...) {
                flush_prints();
                std::string msg = "RuntimeError: unknown internal error";
                out_lines.push_back("=> ERROR: " + msg);
                res.errors.push_back(std::move(msg));
                break;
            }
        }

        res.ok = res.errors.empty();
        res.statements = static_cast<int>(stmts.size());
        for (size_t i = 0; i < out_lines.size(); ++i) {
            if (i > 0) res.rendered.push_back('\n');
            res.rendered += out_lines[i];
        }
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
};

// ---------------------------------------------------------------------------
// Public CoprocREPL Methods & Trace Splicer
// ---------------------------------------------------------------------------

CoprocREPL::CoprocREPL(Limits limits) : impl_(std::make_unique<Impl>(limits)) {}
CoprocREPL::~CoprocREPL() = default;

void CoprocREPL::reset() {
    impl_->env.clear();
}

void CoprocREPL::set_host_callback(HostCallFn cb) {
    impl_->host_cb = std::move(cb);
}

BlockExecResult CoprocREPL::eval_block(const std::string& raw_block) {
    return impl_->eval_block(raw_block);
}

const Limits& CoprocREPL::limits() const {
    return impl_->limits;
}

TraceSpliceResult execute_and_splice_think_with_repl(const std::string& think_text, CoprocREPL& repl) {
    TraceSpliceResult out;
    if (think_text.empty()) return out;
    double total_budget_ms = std::clamp(repl.limits().timeout_ms, 1.0, 60000.0);
    auto trace_start = std::chrono::steady_clock::now();
    size_t pos = 0;
    const std::string open_tag = "<c>";
    const std::string close_tag = "</c>";
    while (pos < think_text.size()) {
        auto s = think_text.find(open_tag, pos);
        if (s == std::string::npos) {
            out.spliced_think += think_text.substr(pos);
            break;
        }
        auto e = think_text.find(close_tag, s + open_tag.size());
        if (e == std::string::npos) {
            out.spliced_think += think_text.substr(pos);
            break;
        }
        out.spliced_think += think_text.substr(pos, s - pos);
        std::string inner = think_text.substr(s + open_tag.size(), e - (s + open_tag.size()));
        size_t lp = 0;
        while (lp <= inner.size()) {
            auto nl = inner.find('\n', lp);
            std::string ln = (nl == std::string::npos) ? inner.substr(lp) : inner.substr(lp, nl - lp);
            if (is_obs_arrow_line(ln)) ++out.stripped_fabricated_obs_lines;
            if (nl == std::string::npos) break;
            lp = nl + 1;
        }
        double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - trace_start).count();
        BlockExecResult br;
        if (elapsed_ms >= total_budget_ms) {
            br.ok = false;
            br.errors.push_back("CoprocTimeoutError: Trace aggregate timeout exceeded");
            br.rendered = "=> ERROR: CoprocTimeoutError: Trace aggregate timeout exceeded";
        } else {
            br = repl.eval_block(inner);
        }
        out.total_blocks++;
        if (br.ok) out.ok_blocks++; else out.failed_blocks++;
        out.total_statements += br.statements;
        out.total_elapsed_ms += br.elapsed_ms;
        if (br.rendered.empty()) out.spliced_think += "<c>\n</c>";
        else out.spliced_think += "<c>\n" + br.rendered + "\n</c>";
        out.block_results.push_back(std::move(br));
        pos = e + close_tag.size();
    }
    return out;
}

TraceSpliceResult execute_and_splice_think(const std::string& think_text, Limits limits) {
    if (think_text.empty()) return TraceSpliceResult{};
    CoprocREPL repl(limits);
    return execute_and_splice_think_with_repl(think_text, repl);
}

} // namespace core0::coproc

// ---------------------------------------------------------------------------
// Flat C ABI Implementation
// ---------------------------------------------------------------------------

struct Core0CoprocHandle {
    core0::coproc::CoprocREPL repl;
    std::mutex mtx;
    std::condition_variable cv;
    bool busy = false;
    std::thread::id owner{};
    explicit Core0CoprocHandle(core0::coproc::Limits lim) : repl(lim) {}
};

struct HandleScopeLock {
    Core0CoprocHandle* h = nullptr;
    bool acquired = false;
    explicit HandleScopeLock(Core0CoprocHandle* handle) : h(handle) {
        if (!h) return;
        std::unique_lock<std::mutex> lk(h->mtx);
        if (h->busy && h->owner == std::this_thread::get_id()) {
            return;
        }
        h->cv.wait(lk, [&]() { return !h->busy; });
        h->busy = true;
        h->owner = std::this_thread::get_id();
        acquired = true;
    }
    ~HandleScopeLock() {
        if (acquired && h) {
            {
                std::lock_guard<std::mutex> lk(h->mtx);
                h->busy = false;
                h->owner = std::thread::id{};
            }
            h->cv.notify_one();
        }
    }
};

static char* dup_string(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size() + 1);
    return p;
}

static std::string block_result_to_json(const core0::coproc::BlockExecResult& r) {
    std::ostringstream oss;
    oss << "{\"ok\":" << (r.ok ? "true" : "false")
        << ",\"statements\":" << r.statements
        << ",\"elapsed_ms\":" << r.elapsed_ms
        << ",\"rendered\":" << core0::coproc::json_escape(r.rendered)
        << ",\"observations\":[";
    for (size_t i = 0; i < r.observations.size(); ++i) {
        if (i > 0) oss << ",";
        oss << core0::coproc::json_escape(r.observations[i]);
    }
    oss << "],\"errors\":[";
    for (size_t i = 0; i < r.errors.size(); ++i) {
        if (i > 0) oss << ",";
        oss << core0::coproc::json_escape(r.errors[i]);
    }
    oss << "]}";
    return oss.str();
}

extern "C" {

Core0CoprocHandle* coproc_c_create(double timeout_ms, int64_t max_steps) {
    try {
        core0::coproc::Limits lim;
        if (timeout_ms > 0.0 && std::isfinite(timeout_ms)) lim.timeout_ms = timeout_ms;
        if (max_steps > 0) lim.max_steps = max_steps;
        return new Core0CoprocHandle(lim);
    } catch (...) {
        return nullptr;
    }
}

void coproc_c_destroy(Core0CoprocHandle* handle) {
    if (!handle) return;
    {
        std::unique_lock<std::mutex> lk(handle->mtx);
        if (handle->busy && handle->owner == std::this_thread::get_id()) {
            return;
        }
        handle->cv.wait(lk, [&]() { return !handle->busy; });
    }
    delete handle;
}

void coproc_c_reset(Core0CoprocHandle* handle) {
    try {
        HandleScopeLock guard(handle);
        if (guard.acquired) handle->repl.reset();
    } catch (...) {}
}

void coproc_c_set_host_callback(
    Core0CoprocHandle* handle,
    Core0HostCallFn callback,
    Core0HostFreeFn free_fn,
    void* user_data) {
    try {
        HandleScopeLock guard(handle);
        if (!guard.acquired) return;
        if (!callback) {
            handle->repl.set_host_callback(nullptr);
            return;
        }
        handle->repl.set_host_callback(
            [callback, free_fn, user_data](
                const std::string& ns,
                const std::string& method,
                const std::string& args_json) -> std::string {
                const char* raw = callback(ns.c_str(), method.c_str(), args_json.c_str(), user_data);
                struct Guard {
                    const char* p;
                    Core0HostFreeFn fn;
                    void* ud;
                    ~Guard() {
                        if (p && fn) fn(p, ud);
                    }
                } fguard{raw, free_fn, user_data};
                if (!raw) {
                    return "{\"ok\":false,\"error_type\":\"CoprocError\",\"error\":\"Host callback returned NULL\"}";
                }
                return std::string(raw);
            });
    } catch (...) {}
}

char* coproc_c_eval_block_json(Core0CoprocHandle* handle, const char* raw_block) {
    try {
        if (!handle) return dup_string("{\"ok\":false,\"errors\":[\"null handle\"]}");
        HandleScopeLock guard(handle);
        if (!guard.acquired) {
            return dup_string("{\"ok\":false,\"errors\":[\"SandboxViolation: re-entrant REPL call rejected\"]}");
        }
        std::string src = raw_block ? raw_block : "";
        auto r = handle->repl.eval_block(src);
        return dup_string(block_result_to_json(r));
    } catch (...) {
        return dup_string("{\"ok\":false,\"errors\":[\"fatal internal error\"]}");
    }
}

static std::string splice_result_to_json(const core0::coproc::TraceSpliceResult& r) {
    std::ostringstream oss;
    oss << "{\"spliced_think\":" << core0::coproc::json_escape(r.spliced_think)
        << ",\"total_blocks\":" << r.total_blocks
        << ",\"ok_blocks\":" << r.ok_blocks
        << ",\"failed_blocks\":" << r.failed_blocks
        << ",\"total_statements\":" << r.total_statements
        << ",\"total_elapsed_ms\":" << r.total_elapsed_ms
        << ",\"stripped_fabricated_obs_lines\":" << r.stripped_fabricated_obs_lines
        << "}";
    return oss.str();
}

char* coproc_c_splice_think_json(const char* think_text, double timeout_ms, int64_t max_steps) {
    try {
        core0::coproc::Limits lim;
        if (timeout_ms > 0.0 && std::isfinite(timeout_ms)) lim.timeout_ms = timeout_ms;
        if (max_steps > 0) lim.max_steps = max_steps;
        auto r = core0::coproc::execute_and_splice_think(think_text ? think_text : "", lim);
        return dup_string(splice_result_to_json(r));
    } catch (...) {
        return dup_string("{\"spliced_think\":\"\",\"total_blocks\":0,\"ok_blocks\":0,\"failed_blocks\":1}");
    }
}

char* coproc_c_splice_think_with_handle_json(Core0CoprocHandle* handle, const char* think_text) {
    try {
        if (!handle) {
            return dup_string("{\"spliced_think\":\"\",\"total_blocks\":0,\"ok_blocks\":0,\"failed_blocks\":1}");
        }
        HandleScopeLock guard(handle);
        if (!guard.acquired) {
            return dup_string("{\"spliced_think\":\"\",\"total_blocks\":0,\"ok_blocks\":0,\"failed_blocks\":1}");
        }
        auto r = core0::coproc::execute_and_splice_think_with_repl(
            think_text ? think_text : "", handle->repl);
        return dup_string(splice_result_to_json(r));
    } catch (...) {
        return dup_string("{\"spliced_think\":\"\",\"total_blocks\":0,\"ok_blocks\":0,\"failed_blocks\":1}");
    }
}

void coproc_c_free_str(char* ptr) {
    std::free(ptr);
}

} // extern "C"
