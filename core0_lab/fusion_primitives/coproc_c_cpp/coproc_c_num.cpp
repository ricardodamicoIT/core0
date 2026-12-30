// SPDX-License-Identifier: Apache-2.0
// BigInt, BigRat, Number Theory, Exact Linear Algebra, and Exact Multivariate Polynomials.

#include "coproc_c_internal.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <sstream>

namespace core0::coproc {

using namespace detail;

// ---------------------------------------------------------------------------
// Formatting helper
// ---------------------------------------------------------------------------
namespace detail {

std::string format_double_g10(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
    if (v == 0.0) {
        return std::signbit(v) ? "-0" : "0";
    }
    // Locale-independent general formatting with 10 significant digits (always '.' decimal point).
    char buf[64];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general, 10);
    if (ec == std::errc{}) {
        return std::string(buf, ptr);
    }
    std::snprintf(buf, sizeof(buf), "%.10g", v);
    std::string s(buf);
    std::replace(s.begin(), s.end(), ',', '.');
    return s;
}

bool py_exc_matches(const std::string& exc_type, const std::string& handler_type) {
    if (handler_type == "Exception") return true;
    if (exc_type == handler_type) return true;
    if (handler_type == "ArithmeticError") {
        return exc_type == "ZeroDivisionError" || exc_type == "OverflowError";
    }
    if (handler_type == "LookupError") {
        return exc_type == "KeyError" || exc_type == "IndexError";
    }
    return false;
}

} // namespace detail

// ---------------------------------------------------------------------------
// BigInt Implementation (Base 2^32, little-endian limbs)
// ---------------------------------------------------------------------------

void BigInt::trim() {
    while (!limbs_.empty() && limbs_.back() == 0u) {
        limbs_.pop_back();
    }
    if (limbs_.empty()) {
        neg_ = false;
    }
}

void BigInt::check_bits(int max_bits) const {
    if (bit_length() > max_bits) {
        throw_sandbox("Integer exceeds bit limit (" + std::to_string(max_bits) + " bits)");
    }
}

BigInt::BigInt(int64_t v) {
    if (v == 0) return;
    neg_ = (v < 0);
    // Overflow-free magnitude conversion (handles INT64_MIN cleanly with zero UB)
    uint64_t mag = neg_ ? (static_cast<uint64_t>(-(v + 1)) + 1ULL) : static_cast<uint64_t>(v);
    limbs_.push_back(static_cast<uint32_t>(mag & 0xFFFFFFFFULL));
    uint32_t hi = static_cast<uint32_t>(mag >> 32);
    if (hi != 0u) limbs_.push_back(hi);
}

BigInt BigInt::from_u64(uint64_t v) {
    BigInt res;
    if (v == 0) return res;
    res.limbs_.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    if (hi != 0u) res.limbs_.push_back(hi);
    return res;
}

int BigInt::bit_length() const {
    if (limbs_.empty()) return 0;
    uint32_t top = limbs_.back();
    int top_bits = 0;
    while (top != 0u) {
        top >>= 1;
        ++top_bits;
    }
    return static_cast<int>(limbs_.size() - 1) * 32 + top_bits;
}

int BigInt::popcount() const {
    int total = 0;
    for (uint32_t w : limbs_) {
        total += __builtin_popcount(w);
    }
    return total;
}

bool BigInt::fits_int64() const {
    if (limbs_.empty()) return true;
    if (limbs_.size() > 2) return false;
    uint64_t mag = limbs_[0];
    if (limbs_.size() == 2) {
        mag |= (static_cast<uint64_t>(limbs_[1]) << 32);
    }
    if (!neg_) return mag <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return mag <= (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL);
}

int64_t BigInt::to_int64() const {
    if (!fits_int64()) {
        throw_py("OverflowError", "Integer too large for int64");
    }
    if (limbs_.empty()) return 0;
    uint64_t mag = limbs_[0];
    if (limbs_.size() == 2) {
        mag |= (static_cast<uint64_t>(limbs_[1]) << 32);
    }
    if (!neg_) return static_cast<int64_t>(mag);
    if (mag == (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)) {
        return std::numeric_limits<int64_t>::min();
    }
    return -static_cast<int64_t>(mag);
}

double BigInt::to_double() const {
    if (limbs_.empty()) return 0.0;
    if (bit_length() > 1024) {
        throw_py("OverflowError", "int too large to convert to float");
    }
    double acc = 0.0;
    for (size_t i = limbs_.size(); i > 0; --i) {
        acc = std::ldexp(acc, 32) + static_cast<double>(limbs_[i - 1]);
    }
    if (!std::isfinite(acc)) {
        throw_py("OverflowError", "int too large to convert to float");
    }
    return neg_ ? -acc : acc;
}

BigInt BigInt::abs_val() const {
    BigInt r = *this;
    r.neg_ = false;
    return r;
}

BigInt BigInt::operator-() const {
    BigInt r = *this;
    if (!r.limbs_.empty()) r.neg_ = !r.neg_;
    return r;
}

int BigInt::cmp_limbs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i > 0; --i) {
        if (a[i - 1] != b[i - 1]) return a[i - 1] < b[i - 1] ? -1 : 1;
    }
    return 0;
}

int BigInt::cmp_abs(const BigInt& o) const {
    return cmp_limbs(limbs_, o.limbs_);
}

int BigInt::cmp(const BigInt& o) const {
    if (neg_ != o.neg_) return neg_ ? -1 : 1;
    int c = cmp_abs(o);
    return neg_ ? -c : c;
}

void BigInt::add_abs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, std::vector<uint32_t>& out) {
    size_t n = std::max(a.size(), b.size());
    out.assign(n, 0u);
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t sum = carry;
        if (i < a.size()) sum += a[i];
        if (i < b.size()) sum += b[i];
        out[i] = static_cast<uint32_t>(sum & 0xFFFFFFFFULL);
        carry = sum >> 32;
    }
    if (carry != 0) out.push_back(static_cast<uint32_t>(carry));
}

// Requires a >= b
void BigInt::sub_abs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, std::vector<uint32_t>& out) {
    out.assign(a.size(), 0u);
    int64_t borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        int64_t diff = static_cast<int64_t>(a[i]) - borrow - (i < b.size() ? static_cast<int64_t>(b[i]) : 0LL);
        if (diff < 0) {
            diff += (1LL << 32);
            borrow = 1;
        } else {
            borrow = 0;
        }
        out[i] = static_cast<uint32_t>(diff);
    }
}

BigInt BigInt::operator+(const BigInt& o) const {
    BigInt r;
    if (neg_ == o.neg_) {
        add_abs(limbs_, o.limbs_, r.limbs_);
        r.neg_ = neg_;
    } else {
        int c = cmp_abs(o);
        if (c == 0) return BigInt(0);
        if (c > 0) {
            sub_abs(limbs_, o.limbs_, r.limbs_);
            r.neg_ = neg_;
        } else {
            sub_abs(o.limbs_, limbs_, r.limbs_);
            r.neg_ = o.neg_;
        }
    }
    r.trim();
    r.check_bits();
    return r;
}

BigInt BigInt::operator-(const BigInt& o) const {
    return *this + (-o);
}

BigInt BigInt::operator*(const BigInt& o) const {
    if (limbs_.empty() || o.limbs_.empty()) return BigInt(0);
    if (bit_length() + o.bit_length() > kMaxBigIntBits + 64) {
        throw_sandbox("Integer multiplication exceeds bit limit");
    }
    BigInt r;
    r.limbs_.assign(limbs_.size() + o.limbs_.size(), 0u);
    for (size_t i = 0; i < limbs_.size(); ++i) {
        uint64_t carry = 0;
        uint64_t ai = limbs_[i];
        for (size_t j = 0; j < o.limbs_.size(); ++j) {
            uint64_t cur = static_cast<uint64_t>(r.limbs_[i + j]) + ai * static_cast<uint64_t>(o.limbs_[j]) + carry;
            r.limbs_[i + j] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
        }
        size_t k = i + o.limbs_.size();
        while (carry != 0) {
            uint64_t cur = static_cast<uint64_t>(r.limbs_[k]) + carry;
            r.limbs_[k] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
            ++k;
        }
    }
    r.neg_ = (neg_ != o.neg_);
    r.trim();
    r.check_bits();
    return r;
}

std::pair<BigInt, BigInt> BigInt::divmod_trunc(const BigInt& a, const BigInt& b) {
    if (b.is_zero()) {
        throw_py("ZeroDivisionError", "integer division or modulo by zero");
    }
    int c = a.cmp_abs(b);
    if (c < 0) {
        return {BigInt(0), a};
    }
    if (c == 0) {
        BigInt q(1);
        q.neg_ = (a.neg_ != b.neg_);
        return {q, BigInt(0)};
    }

    // Single-limb fast path
    if (b.limbs_.size() == 1) {
        uint64_t d = b.limbs_[0];
        BigInt q;
        q.limbs_.assign(a.limbs_.size(), 0u);
        uint64_t rem = 0;
        for (size_t i = a.limbs_.size(); i > 0; --i) {
            uint64_t cur = (rem << 32) | a.limbs_[i - 1];
            q.limbs_[i - 1] = static_cast<uint32_t>(cur / d);
            rem = cur % d;
        }
        q.neg_ = (a.neg_ != b.neg_);
        q.trim();
        BigInt r = BigInt::from_u64(rem);
        if (!r.is_zero()) r.neg_ = a.neg_;
        return {q, r};
    }

    // Knuth Algorithm D (base 2^32)
    size_t n = b.limbs_.size();
    size_t m = a.limbs_.size() - n;

    // Normalize so highest bit of v[n-1] is 1
    int s = __builtin_clz(b.limbs_.back());
    std::vector<uint32_t> vn(n, 0u);
    if (s > 0) {
        for (size_t i = n - 1; i > 0; --i) {
            vn[i] = (b.limbs_[i] << s) | (b.limbs_[i - 1] >> (32 - s));
        }
        vn[0] = b.limbs_[0] << s;
    } else {
        vn = b.limbs_;
    }

    std::vector<uint32_t> un(a.limbs_.size() + 1, 0u);
    if (s > 0) {
        un[a.limbs_.size()] = a.limbs_.back() >> (32 - s);
        for (size_t i = a.limbs_.size() - 1; i > 0; --i) {
            un[i] = (a.limbs_[i] << s) | (a.limbs_[i - 1] >> (32 - s));
        }
        un[0] = a.limbs_[0] << s;
    } else {
        for (size_t i = 0; i < a.limbs_.size(); ++i) un[i] = a.limbs_[i];
    }

    BigInt q;
    q.limbs_.assign(m + 1, 0u);
    const uint64_t base = 1ULL << 32;

    for (size_t j_rev = 0; j_rev <= m; ++j_rev) {
        size_t j = m - j_rev;
        uint64_t num = (static_cast<uint64_t>(un[j + n]) << 32) | un[j + n - 1];
        uint64_t qhat = num / vn[n - 1];
        uint64_t rhat = num % vn[n - 1];
        while (qhat >= base || qhat * vn[n - 2] > (rhat << 32) + un[j + n - 2]) {
            --qhat;
            rhat += vn[n - 1];
            if (rhat >= base) break;
        }

        // Multiply and subtract: un[j..j+n] -= qhat * vn[0..n-1]
        int64_t borrow = 0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t p = qhat * vn[i];
            int64_t sub = static_cast<int64_t>(un[j + i]) - static_cast<int64_t>(p & 0xFFFFFFFFULL) - borrow;
            un[j + i] = static_cast<uint32_t>(sub & 0xFFFFFFFFLL);
            borrow = static_cast<int64_t>(p >> 32) - (sub >> 32);
        }
        int64_t final_diff = static_cast<int64_t>(un[j + n]) - borrow;
        un[j + n] = static_cast<uint32_t>(final_diff & 0xFFFFFFFFLL);

        q.limbs_[j] = static_cast<uint32_t>(qhat);
        if (final_diff < 0) {
            // Overestimated qhat by 1: add back vn
            --q.limbs_[j];
            uint64_t carry = 0;
            for (size_t i = 0; i < n; ++i) {
                uint64_t sum = static_cast<uint64_t>(un[j + i]) + vn[i] + carry;
                un[j + i] = static_cast<uint32_t>(sum & 0xFFFFFFFFULL);
                carry = sum >> 32;
            }
            un[j + n] = static_cast<uint32_t>(static_cast<uint64_t>(un[j + n]) + carry);
        }
    }

    q.neg_ = (a.neg_ != b.neg_);
    q.trim();

    BigInt r;
    r.limbs_.assign(n, 0u);
    if (s > 0) {
        for (size_t i = 0; i < n - 1; ++i) {
            r.limbs_[i] = (un[i] >> s) | (un[i + 1] << (32 - s));
        }
        r.limbs_[n - 1] = un[n - 1] >> s;
    } else {
        for (size_t i = 0; i < n; ++i) r.limbs_[i] = un[i];
    }
    r.neg_ = a.neg_;
    r.trim();
    return {q, r};
}

std::pair<BigInt, BigInt> BigInt::divmod_floor(const BigInt& a, const BigInt& b) {
    auto [q, r] = divmod_trunc(a, b);
    if (!r.is_zero() && (a.is_neg() != b.is_neg())) {
        q = q - BigInt(1);
        r = r + b;
    }
    return {q, r};
}

std::vector<uint32_t> BigInt::to_twos_complement(size_t nwords) const {
    std::vector<uint32_t> w(nwords, 0u);
    for (size_t i = 0; i < std::min(nwords, limbs_.size()); ++i) {
        w[i] = limbs_[i];
    }
    if (neg_) {
        uint64_t carry = 1;
        for (size_t i = 0; i < nwords; ++i) {
            uint64_t v = static_cast<uint64_t>(~w[i]) + carry;
            w[i] = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
            carry = v >> 32;
        }
    }
    return w;
}

BigInt BigInt::from_twos_complement(std::vector<uint32_t> words, bool negative) {
    BigInt r;
    if (!negative) {
        r.limbs_ = std::move(words);
        r.neg_ = false;
    } else {
        uint64_t carry = 1;
        for (size_t i = 0; i < words.size(); ++i) {
            uint64_t v = static_cast<uint64_t>(~words[i]) + carry;
            words[i] = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
            carry = v >> 32;
        }
        if (carry != 0) words.push_back(static_cast<uint32_t>(carry));
        r.limbs_ = std::move(words);
        r.neg_ = true;
    }
    r.trim();
    r.check_bits();
    return r;
}

BigInt BigInt::bit_and(const BigInt& o) const {
    size_t n = std::max(limbs_.size(), o.limbs_.size()) + 1;
    auto a = to_twos_complement(n);
    auto b = o.to_twos_complement(n);
    for (size_t i = 0; i < n; ++i) a[i] &= b[i];
    return from_twos_complement(std::move(a), neg_ && o.neg_);
}

BigInt BigInt::bit_or(const BigInt& o) const {
    size_t n = std::max(limbs_.size(), o.limbs_.size()) + 1;
    auto a = to_twos_complement(n);
    auto b = o.to_twos_complement(n);
    for (size_t i = 0; i < n; ++i) a[i] |= b[i];
    return from_twos_complement(std::move(a), neg_ || o.neg_);
}

BigInt BigInt::bit_xor(const BigInt& o) const {
    size_t n = std::max(limbs_.size(), o.limbs_.size()) + 1;
    auto a = to_twos_complement(n);
    auto b = o.to_twos_complement(n);
    for (size_t i = 0; i < n; ++i) a[i] ^= b[i];
    return from_twos_complement(std::move(a), neg_ != o.neg_);
}

BigInt BigInt::bit_not() const {
    return -(*this + BigInt(1));
}

BigInt BigInt::lshift(int64_t bits, int max_bits) const {
    if (bits < 0) throw_py("ValueError", "negative shift count");
    if (bits > max_bits) throw_sandbox("Bit shift exceeds sandbox limit");
    if (limbs_.empty() || bits == 0) return *this;
    if (static_cast<int64_t>(bit_length()) + bits > max_bits) {
        throw_sandbox("Bit shift exceeds sandbox limit");
    }
    size_t word_shift = static_cast<size_t>(bits / 32);
    unsigned bit_shift = static_cast<unsigned>(bits % 32);
    BigInt r;
    r.limbs_.assign(limbs_.size() + word_shift + 1, 0u);
    if (bit_shift == 0) {
        for (size_t i = 0; i < limbs_.size(); ++i) r.limbs_[i + word_shift] = limbs_[i];
    } else {
        uint32_t carry = 0;
        for (size_t i = 0; i < limbs_.size(); ++i) {
            uint32_t w = limbs_[i];
            r.limbs_[i + word_shift] = (w << bit_shift) | carry;
            carry = w >> (32u - bit_shift);
        }
        r.limbs_[limbs_.size() + word_shift] = carry;
    }
    r.neg_ = neg_;
    r.trim();
    r.check_bits(max_bits);
    return r;
}

BigInt BigInt::rshift(int64_t bits) const {
    if (bits < 0) throw_py("ValueError", "negative shift count");
    if (limbs_.empty() || bits == 0) return *this;
    if (neg_) {
        // Exact Python arithmetic right shift for negative integers: ~((~x) >> bits)
        return bit_not().rshift(bits).bit_not();
    }
    size_t word_shift = static_cast<size_t>(bits / 32);
    unsigned bit_shift = static_cast<unsigned>(bits % 32);
    if (word_shift >= limbs_.size()) return BigInt(0);
    BigInt r;
    size_t out_n = limbs_.size() - word_shift;
    r.limbs_.assign(out_n, 0u);
    if (bit_shift == 0) {
        for (size_t i = 0; i < out_n; ++i) r.limbs_[i] = limbs_[i + word_shift];
    } else {
        for (size_t i = 0; i < out_n; ++i) {
            uint32_t lo = limbs_[i + word_shift] >> bit_shift;
            uint32_t hi = (i + word_shift + 1 < limbs_.size())
                              ? (limbs_[i + word_shift + 1] << (32u - bit_shift))
                              : 0u;
            r.limbs_[i] = lo | hi;
        }
    }
    r.trim();
    return r;
}

BigInt BigInt::from_string(const std::string& raw, int base) {
    std::string s;
    size_t i = 0;
    while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
    size_t end = raw.size();
    while (end > i && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
    if (i >= end) throw_py("ValueError", "invalid literal for int()");

    bool neg = false;
    if (raw[i] == '+' || raw[i] == '-') {
        neg = (raw[i] == '-');
        ++i;
    }
    if (i >= end) throw_py("ValueError", "invalid literal for int()");

    if (base == 0) {
        base = 10;
        if (i + 1 < end && raw[i] == '0') {
            char c = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i + 1])));
            if (c == 'x') { base = 16; i += 2; }
            else if (c == 'b') { base = 2; i += 2; }
            else if (c == 'o') { base = 8; i += 2; }
        }
    } else if (i + 1 < end && raw[i] == '0') {
        char c = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i + 1])));
        if ((base == 16 && c == 'x') || (base == 2 && c == 'b') || (base == 8 && c == 'o')) {
            i += 2;
        }
    }

    if (base < 2 || base > 36) throw_py("ValueError", "int() base must be >= 2 and <= 36");
    BigInt res(0);
    BigInt b_val(base);
    bool any_digit = false;
    for (; i < end; ++i) {
        char ch = raw[i];
        if (ch == '_') continue;
        int d = -1;
        if (ch >= '0' && ch <= '9') d = ch - '0';
        else if (ch >= 'a' && ch <= 'z') d = 10 + (ch - 'a');
        else if (ch >= 'A' && ch <= 'Z') d = 10 + (ch - 'A');
        if (d < 0 || d >= base) {
            throw_py("ValueError", "invalid literal for int(): '" + raw + "'");
        }
        any_digit = true;
        res = res * b_val + BigInt(d);
    }
    if (!any_digit) throw_py("ValueError", "invalid literal for int(): '" + raw + "'");
    if (neg && !res.is_zero()) res.neg_ = true;
    return res;
}

std::string BigInt::to_string() const {
    if (limbs_.empty()) return "0";
    std::vector<uint32_t> tmp = limbs_;
    std::vector<uint32_t> chunks;
    constexpr uint64_t kChunk = 1000000000ULL;
    while (!tmp.empty()) {
        uint64_t rem = 0;
        for (size_t i = tmp.size(); i > 0; --i) {
            uint64_t cur = (rem << 32) | tmp[i - 1];
            tmp[i - 1] = static_cast<uint32_t>(cur / kChunk);
            rem = cur % kChunk;
        }
        chunks.push_back(static_cast<uint32_t>(rem));
        while (!tmp.empty() && tmp.back() == 0u) tmp.pop_back();
    }
    std::string out;
    if (neg_) out.push_back('-');
    out += std::to_string(chunks.back());
    char buf[16];
    for (size_t i = chunks.size() - 1; i > 0; --i) {
        std::snprintf(buf, sizeof(buf), "%09u", chunks[i - 1]);
        out += buf;
    }
    return out;
}

std::string BigInt::to_hex() const {
    if (limbs_.empty()) return "0x0";
    static const char* kHex = "0123456789abcdef";
    std::string out;
    if (neg_) out.push_back('-');
    out += "0x";
    bool started = false;
    for (size_t i = limbs_.size(); i > 0; --i) {
        uint32_t w = limbs_[i - 1];
        for (int shift = 28; shift >= 0; shift -= 4) {
            unsigned nib = (w >> shift) & 0xFu;
            if (started || nib != 0u) {
                out.push_back(kHex[nib]);
                started = true;
            }
        }
    }
    return out;
}

std::string BigInt::to_bin() const {
    if (limbs_.empty()) return "0b0";
    std::string out;
    if (neg_) out.push_back('-');
    out += "0b";
    bool started = false;
    for (size_t i = limbs_.size(); i > 0; --i) {
        uint32_t w = limbs_[i - 1];
        for (int shift = 31; shift >= 0; --shift) {
            unsigned bit = (w >> shift) & 1u;
            if (started || bit != 0u) {
                out.push_back(bit ? '1' : '0');
                started = true;
            }
        }
    }
    return out;
}

std::string BigInt::to_oct() const {
    if (limbs_.empty()) return "0o0";
    BigInt tmp = abs_val();
    std::string digits;
    BigInt eight(8);
    while (!tmp.is_zero()) {
        auto [q, r] = divmod_trunc(tmp, eight);
        digits.push_back(static_cast<char>('0' + (r.is_zero() ? 0 : r.limbs_[0])));
        tmp = std::move(q);
    }
    std::reverse(digits.begin(), digits.end());
    return std::string(neg_ ? "-0o" : "0o") + digits;
}

BigInt BigInt::gcd(BigInt a, BigInt b) {
    a = a.abs_val();
    b = b.abs_val();
    while (!b.is_zero()) {
        auto [q, r] = divmod_trunc(a, b);
        (void)q;
        a = std::move(b);
        b = std::move(r);
    }
    return a;
}

BigInt BigInt::lcm(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) return BigInt(0);
    BigInt g = gcd(a, b);
    auto [q, r] = divmod_trunc(a.abs_val(), g);
    (void)r;
    return q * b.abs_val();
}

BigInt BigInt::pow_int(const BigInt& base, int64_t exp, int max_bits) {
    if (exp < 0) throw_py("ValueError", "negative exponent for integer pow");
    if (exp == 0) return BigInt(1);
    if (base.is_zero()) return BigInt(0);
    if (base == BigInt(1)) return BigInt(1);
    if (base == BigInt(-1)) return (exp & 1) ? BigInt(-1) : BigInt(1);
    int bl = base.bit_length();
    if (exp > max_bits || static_cast<int64_t>(bl) * exp > max_bits) {
        throw_sandbox("Exponentiation result too large");
    }
    BigInt res(1);
    BigInt b = base;
    uint64_t e = static_cast<uint64_t>(exp);
    while (e > 0) {
        if (e & 1ULL) {
            res = res * b;
            res.check_bits(max_bits);
        }
        e >>= 1;
        if (e > 0) {
            b = b * b;
            b.check_bits(max_bits);
        }
    }
    return res;
}

BigInt BigInt::modpow(BigInt base, BigInt exp, const BigInt& mod) {
    if (mod.is_zero()) throw_py("ValueError", "pow() 3rd argument cannot be 0");
    if (exp.is_neg()) {
        // Modular inverse via extended Euclidean algorithm
        BigInt m = mod.abs_val();
        auto [_, a] = divmod_floor(base, m);
        (void)_;
        BigInt old_r = a, r = m;
        BigInt old_s(1), s(0);
        while (!r.is_zero()) {
            auto [q, rem] = divmod_floor(old_r, r);
            old_r = std::move(r);
            r = std::move(rem);
            BigInt ns = old_s - q * s;
            old_s = std::move(s);
            s = std::move(ns);
        }
        if (old_r != BigInt(1)) {
            throw_py("ValueError", "base is not invertible for the given modulus");
        }
        base = old_s;
        exp = -exp;
    }
    BigInt m = mod.abs_val();
    if (m == BigInt(1)) return BigInt(0);
    auto [_, b] = divmod_floor(base, m);
    (void)_;
    BigInt res(1);
    while (!exp.is_zero()) {
        if (exp.is_odd()) {
            res = divmod_floor(res * b, m).second;
        }
        exp = exp.rshift(1);
        if (!exp.is_zero()) {
            b = divmod_floor(b * b, m).second;
        }
    }
    if (mod.is_neg() && !res.is_zero()) {
        res = res + mod;
    }
    return res;
}

BigInt BigInt::isqrt(const BigInt& n) {
    if (n.is_neg()) throw_py("ValueError", "isqrt() argument must be nonnegative");
    if (n.is_zero()) return BigInt(0);
    int shift = (n.bit_length() + 1) / 2;
    BigInt x = BigInt(1).lshift(shift);
    while (true) {
        BigInt y = (x + divmod_trunc(n, x).first).rshift(1);
        if (y >= x) return x;
        x = std::move(y);
    }
}

// ---------------------------------------------------------------------------
// BigRat Implementation
// ---------------------------------------------------------------------------

void BigRat::normalize() {
    if (den_.is_zero()) {
        throw_py("ZeroDivisionError", "Fraction(" + num_.to_string() + ", 0)");
    }
    if (den_.is_neg()) {
        num_ = -num_;
        den_ = -den_;
    }
    if (num_.is_zero()) {
        den_ = BigInt(1);
        return;
    }
    BigInt g = BigInt::gcd(num_, den_);
    if (g > BigInt(1)) {
        num_ = BigInt::divmod_trunc(num_, g).first;
        den_ = BigInt::divmod_trunc(den_, g).first;
    }
}

BigRat::BigRat(const BigInt& n, const BigInt& d) : num_(n), den_(d) {
    normalize();
}

BigRat BigRat::from_string(const std::string& raw) {
    std::string s = raw;
    auto l = s.find_first_not_of(" \t\r\n");
    if (l == std::string::npos) throw_py("ValueError", "Invalid literal for Fraction");
    auto r = s.find_last_not_of(" \t\r\n");
    s = s.substr(l, r - l + 1);

    auto slash = s.find('/');
    if (slash != std::string::npos) {
        return BigRat(BigInt::from_string(s.substr(0, slash), 10),
                      BigInt::from_string(s.substr(slash + 1), 10));
    }
    // Decimal or scientific notation e.g. "0.25", "-1.5e-2"
    bool neg = false;
    size_t pos = 0;
    if (s[pos] == '+' || s[pos] == '-') {
        neg = (s[pos] == '-');
        ++pos;
    }
    std::string digits;
    int64_t exp10 = 0;
    bool seen_dot = false;
    size_t exp_pos = s.find_first_of("eE", pos);
    std::string mant = (exp_pos == std::string::npos) ? s.substr(pos) : s.substr(pos, exp_pos - pos);
    for (char c : mant) {
        if (c == '.') {
            if (seen_dot) throw_py("ValueError", "Invalid literal for Fraction: " + raw);
            seen_dot = true;
        } else if (c >= '0' && c <= '9') {
            digits.push_back(c);
            if (seen_dot) --exp10;
        } else if (c == '_') {
            continue;
        } else {
            throw_py("ValueError", "Invalid literal for Fraction: " + raw);
        }
    }
    if (digits.empty()) throw_py("ValueError", "Invalid literal for Fraction: " + raw);
    if (exp_pos != std::string::npos) {
        std::string exp_str = s.substr(exp_pos + 1);
        BigInt eb = BigInt::from_string(exp_str, 10);
        if (eb < BigInt(-2000) || eb > BigInt(2000)) {
            throw_sandbox("Fraction exponent out of range");
        }
        exp10 += eb.to_int64();
    }
    if (exp10 < -2000 || exp10 > 2000) {
        throw_sandbox("Fraction exponent out of range");
    }
    BigInt num = BigInt::from_string(digits, 10);
    if (neg) num = -num;
    if (exp10 >= 0) {
        return BigRat(num * BigInt::pow_int(BigInt(10), exp10), BigInt(1));
    }
    return BigRat(num, BigInt::pow_int(BigInt(10), -exp10));
}

BigRat BigRat::from_double_str(double v) {
    if (!std::isfinite(v)) throw_py("OverflowError", "Cannot convert non-finite float to Fraction");
    char buf[64];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc()) {
        return from_string(std::string(buf, static_cast<size_t>(ptr - buf)));
    }
    std::snprintf(buf, sizeof(buf), "%.15g", v);
    return from_string(buf);
}

double BigRat::to_double() const {
    if (num_.is_zero()) return 0.0;
    int nb = num_.bit_length();
    int db = den_.bit_length();
    if (nb <= 1000 && db <= 1000) {
        return num_.to_double() / den_.to_double();
    }
    // Scale both numerator and denominator by common shift so huge ratios never spuriously overflow!
    int shift = std::max(nb, db) - 512;
    BigInt sn = (shift > 0) ? num_.abs_val().rshift(shift) : num_.abs_val();
    BigInt sd = (shift > 0) ? den_.rshift(shift) : den_;
    if (sd.is_zero()) {
        throw_py("OverflowError", "Fraction too large to convert to float");
    }
    double r = sn.to_double() / sd.to_double();
    if (!std::isfinite(r)) throw_py("OverflowError", "Fraction too large to convert to float");
    return num_.is_neg() ? -r : r;
}

std::string BigRat::to_string() const {
    if (den_ == BigInt(1)) return num_.to_string();
    return num_.to_string() + "/" + den_.to_string();
}

BigRat BigRat::operator-() const {
    BigRat r = *this;
    r.num_ = -r.num_;
    return r;
}

BigRat BigRat::operator+(const BigRat& o) const {
    // Cross-cancel gcd(den_, o.den_) before multiplying to prevent bit explosion
    BigInt g = BigInt::gcd(den_, o.den_);
    if (g == BigInt(1)) {
        return BigRat(num_ * o.den_ + o.num_ * den_, den_ * o.den_);
    }
    BigInt d1 = BigInt::divmod_trunc(den_, g).first;
    BigInt d2 = BigInt::divmod_trunc(o.den_, g).first;
    return BigRat(num_ * d2 + o.num_ * d1, d1 * o.den_);
}

BigRat BigRat::operator-(const BigRat& o) const {
    return *this + (-o);
}

BigRat BigRat::operator*(const BigRat& o) const {
    BigInt g1 = BigInt::gcd(num_, o.den_);
    BigInt g2 = BigInt::gcd(o.num_, den_);
    BigInt n1 = (g1 > BigInt(1)) ? BigInt::divmod_trunc(num_, g1).first : num_;
    BigInt d2 = (g1 > BigInt(1)) ? BigInt::divmod_trunc(o.den_, g1).first : o.den_;
    BigInt n2 = (g2 > BigInt(1)) ? BigInt::divmod_trunc(o.num_, g2).first : o.num_;
    BigInt d1 = (g2 > BigInt(1)) ? BigInt::divmod_trunc(den_, g2).first : den_;
    return BigRat(n1 * n2, d1 * d2);
}

BigRat BigRat::operator/(const BigRat& o) const {
    if (o.is_zero()) throw_py("ZeroDivisionError", "Fraction division by zero");
    return *this * BigRat(o.den_, o.num_);
}

BigRat BigRat::pow_int(int64_t exp) const {
    if (exp < -2000 || exp > 2000) {
        throw_sandbox("Fraction exponent magnitude exceeds 2000");
    }
    if (exp == 0) return BigRat(1);
    if (exp > 0) {
        return BigRat(BigInt::pow_int(num_, exp), BigInt::pow_int(den_, exp));
    }
    if (num_.is_zero()) throw_py("ZeroDivisionError", "0 cannot be raised to a negative power");
    return BigRat(BigInt::pow_int(den_, -exp), BigInt::pow_int(num_, -exp));
}

int BigRat::cmp(const BigRat& o) const {
    return (num_ * o.den_).cmp(o.num_ * den_);
}

// ---------------------------------------------------------------------------
// Number Theory, Combinatorics, Linear Algebra & Exact Polynomial Engine
// ---------------------------------------------------------------------------

namespace detail {

bool isprime_bigint(const BigInt& n) {
    if (n < BigInt(2)) return false;
    static const int64_t kSmall[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int64_t p : kSmall) {
        BigInt bp(p);
        if (n == bp) return true;
        if (BigInt::divmod_trunc(n, bp).second.is_zero()) return false;
    }
    // Deterministic Miller-Rabin for all 64-bit integers (and strong probabilistic above)
    BigInt d = n - BigInt(1);
    int s = 0;
    while (!d.is_odd()) {
        d = d.rshift(1);
        ++s;
    }
    BigInt nm1 = n - BigInt(1);
    for (int64_t a : kSmall) {
        BigInt ba(a);
        if (ba >= n) continue;
        BigInt x = BigInt::modpow(ba, d, n);
        if (x == BigInt(1) || x == nm1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = BigInt::divmod_floor(x * x, n).second;
            if (x == nm1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

std::vector<std::pair<BigInt, int>> factor_bigint(const BigInt& n_in) {
    if (n_in.is_zero()) throw_coproc("Cannot factor 0");
    std::map<BigInt, int> factors;
    BigInt n = n_in;
    if (n.is_neg()) {
        factors[BigInt(-1)] = 1;
        n = -n;
    }
    if (n == BigInt(1)) return {factors.begin(), factors.end()};

    for (int64_t d : {2LL, 3LL, 5LL}) {
        BigInt bd(d);
        while (BigInt::divmod_trunc(n, bd).second.is_zero()) {
            factors[bd]++;
            n = BigInt::divmod_trunc(n, bd).first;
        }
    }

    int64_t d = 7;
    static const int64_t kWheel[8] = {4, 2, 4, 2, 4, 6, 2, 6};
    int wi = 0;
    while (d <= 1000000) {
        BigInt bd(d);
        if (bd * bd > n) break;
        while (BigInt::divmod_trunc(n, bd).second.is_zero()) {
            factors[bd]++;
            n = BigInt::divmod_trunc(n, bd).first;
        }
        d += kWheel[wi];
        wi = (wi + 1) & 7;
    }

    if (n > BigInt(1)) {
        if (n.bit_length() > 192 && !isprime_bigint(n)) {
            throw_coproc("m.factor() composite exceeds safe 192-bit factorization budget");
        }
        auto rho = [](const BigInt& num) -> BigInt {
            if (!num.is_odd()) return BigInt(2);
            for (int64_t c = 1; c < 50; ++c) {
                BigInt x(2), y(2), g(1), bc(c);
                int steps = 0;
                while (g == BigInt(1) && steps < 50000) {
                    x = BigInt::divmod_floor(x * x + bc, num).second;
                    y = BigInt::divmod_floor(y * y + bc, num).second;
                    y = BigInt::divmod_floor(y * y + bc, num).second;
                    g = BigInt::gcd((x - y).abs_val(), num);
                    ++steps;
                }
                if (g > BigInt(1) && g < num) return g;
            }
            return BigInt(0);
        };

        std::vector<BigInt> stack = {n};
        int split_ops = 0;
        while (!stack.empty()) {
            if (++split_ops > 256) throw_coproc("m.factor() exceeded split budget");
            BigInt cur = std::move(stack.back());
            stack.pop_back();
            if (cur == BigInt(1)) continue;
            if (isprime_bigint(cur)) {
                factors[cur]++;
            } else {
                BigInt fac = rho(cur);
                if (fac.is_zero() || fac == cur) {
                    throw_coproc("m.factor() failed to split composite factor within budget");
                }
                stack.push_back(fac);
                stack.push_back(BigInt::divmod_trunc(cur, fac).first);
            }
        }
    }

    return {factors.begin(), factors.end()};
}

BigInt comb_bigint(int64_t n, int64_t k, int max_bits) {
    if (n < 0 || k < 0) throw_py("ValueError", "comb() arguments must be non-negative");
    if (k > n) return BigInt(0);
    if (k > n - k) k = n - k;
    if (k > 20000) throw_sandbox("comb() k exceeds safe limit");
    BigInt res(1);
    for (int64_t i = 1; i <= k; ++i) {
        res = res * BigInt(n - k + i);
        res = BigInt::divmod_trunc(res, BigInt(i)).first;
        if (res.bit_length() > max_bits) throw_sandbox("comb() result exceeds bit limit");
    }
    return res;
}

BigInt perm_bigint(int64_t n, int64_t k, int max_bits) {
    if (n < 0 || k < 0) throw_py("ValueError", "perm() arguments must be non-negative");
    if (k > n) return BigInt(0);
    if (k > 20000) throw_sandbox("perm() k exceeds safe limit");
    BigInt res(1);
    for (int64_t i = 0; i < k; ++i) {
        res = res * BigInt(n - i);
        if (res.bit_length() > max_bits) throw_sandbox("perm() result exceeds bit limit");
    }
    return res;
}

BigInt factorial_bigint(int64_t n) {
    if (n < 0 || n > 2000) {
        throw_coproc("factorial argument out of safe range [0, 2000]");
    }
    BigInt res(1);
    for (int64_t i = 2; i <= n; ++i) {
        res = res * BigInt(i);
    }
    return res;
}

BigRat exact_det(const std::vector<std::vector<BigRat>>& rows) {
    size_t n = rows.size();
    if (n == 0) return BigRat(1);
    if (n > 32) throw_sandbox("Exact matrix dimension exceeds sandbox limit (32)");
    for (const auto& r : rows) {
        if (r.size() != n) throw_coproc("Matrix must be square for det()");
    }
    auto mat = rows;
    BigRat det(1);
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = n;
        for (size_t r = col; r < n; ++r) {
            if (!mat[r][col].is_zero()) { pivot = r; break; }
        }
        if (pivot == n) return BigRat(0);
        if (pivot != col) {
            std::swap(mat[col], mat[pivot]);
            det = -det;
        }
        BigRat pv = mat[col][col];
        det = det * pv;
        for (size_t r = col + 1; r < n; ++r) {
            if (!mat[r][col].is_zero()) {
                BigRat factor = mat[r][col] / pv;
                for (size_t c = col; c < n; ++c) {
                    mat[r][c] = mat[r][c] - factor * mat[col][c];
                }
            }
        }
    }
    return det;
}

std::vector<std::vector<BigRat>> exact_inv(const std::vector<std::vector<BigRat>>& rows) {
    size_t n = rows.size();
    if (n == 0) throw_coproc("Matrix must be non-empty and square for inv()");
    if (n > 32) throw_sandbox("Exact matrix dimension exceeds sandbox limit (32)");
    for (const auto& r : rows) {
        if (r.size() != n) throw_coproc("Matrix must be non-empty and square for inv()");
    }
    std::vector<std::vector<BigRat>> aug(n, std::vector<BigRat>(2 * n, BigRat(0)));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) aug[i][j] = rows[i][j];
        aug[i][n + i] = BigRat(1);
    }
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = n;
        for (size_t r = col; r < n; ++r) {
            if (!aug[r][col].is_zero()) { pivot = r; break; }
        }
        if (pivot == n) throw_coproc("Singular matrix cannot be inverted");
        if (pivot != col) std::swap(aug[col], aug[pivot]);
        BigRat pv = aug[col][col];
        for (size_t c = 0; c < 2 * n; ++c) aug[col][c] = aug[col][c] / pv;
        for (size_t r = 0; r < n; ++r) {
            if (r != col && !aug[r][col].is_zero()) {
                BigRat factor = aug[r][col];
                for (size_t c = 0; c < 2 * n; ++c) {
                    aug[r][c] = aug[r][c] - factor * aug[col][c];
                }
            }
        }
    }
    std::vector<std::vector<BigRat>> out(n, std::vector<BigRat>(n));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) out[i][j] = aug[i][n + j];
    }
    return out;
}

std::vector<BigRat> exact_linear_solve(
    const std::vector<std::vector<BigRat>>& A,
    const std::vector<BigRat>& b) {
    size_t n = A.size();
    if (n == 0) return {};
    if (n > 32) throw_sandbox("Exact matrix dimension exceeds sandbox limit (32)");
    if (b.size() != n) throw_coproc("Linear system dimension mismatch");
    for (const auto& r : A) {
        if (r.size() != n) throw_coproc("Linear system must be square");
    }
    std::vector<std::vector<BigRat>> aug(n, std::vector<BigRat>(n + 1));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) aug[i][j] = A[i][j];
        aug[i][n] = b[i];
    }
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = n;
        for (size_t r = col; r < n; ++r) {
            if (!aug[r][col].is_zero()) { pivot = r; break; }
        }
        if (pivot == n) throw_coproc("Singular linear system (no unique solution)");
        if (pivot != col) std::swap(aug[col], aug[pivot]);
        BigRat pv = aug[col][col];
        for (size_t c = 0; c <= n; ++c) aug[col][c] = aug[col][c] / pv;
        for (size_t r = 0; r < n; ++r) {
            if (r != col && !aug[r][col].is_zero()) {
                BigRat factor = aug[r][col];
                for (size_t c = 0; c <= n; ++c) {
                    aug[r][c] = aug[r][c] - factor * aug[col][c];
                }
            }
        }
    }
    std::vector<BigRat> sol(n);
    for (size_t i = 0; i < n; ++i) sol[i] = aug[i][n];
    return sol;
}

double float_det(const std::vector<std::vector<double>>& rows) {
    size_t n = rows.size();
    if (n == 0) return 1.0;
    if (n > 64) throw_sandbox("Matrix dimension exceeds sandbox limit (64)");
    double max_norm = 0.0;
    for (const auto& r : rows) {
        if (r.size() != n) throw_coproc("Matrix must be square for det()");
        for (double v : r) max_norm = std::max(max_norm, std::abs(v));
    }
    if (max_norm == 0.0) return 0.0;
    const double tol = 1e-15 * max_norm;
    auto mat = rows;
    double det = 1.0;
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        double best = std::abs(mat[col][col]);
        for (size_t r = col + 1; r < n; ++r) {
            if (std::abs(mat[r][col]) > best) { best = std::abs(mat[r][col]); pivot = r; }
        }
        if (best <= tol) return 0.0;
        if (pivot != col) { std::swap(mat[col], mat[pivot]); det = -det; }
        double pv = mat[col][col];
        det *= pv;
        for (size_t r = col + 1; r < n; ++r) {
            double f = mat[r][col] / pv;
            for (size_t c = col; c < n; ++c) mat[r][c] -= f * mat[col][c];
        }
    }
    return det;
}

std::vector<std::vector<double>> float_inv(const std::vector<std::vector<double>>& rows) {
    size_t n = rows.size();
    if (n == 0) throw_coproc("Matrix must be non-empty and square for inv()");
    if (n > 64) throw_sandbox("Matrix dimension exceeds sandbox limit (64)");
    double max_norm = 0.0;
    for (const auto& r : rows) {
        if (r.size() != n) throw_coproc("Matrix must be square for inv()");
        for (double v : r) max_norm = std::max(max_norm, std::abs(v));
    }
    if (max_norm == 0.0) throw_coproc("Singular matrix cannot be inverted");
    const double tol = 1e-15 * max_norm;
    std::vector<std::vector<double>> aug(n, std::vector<double>(2 * n, 0.0));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) aug[i][j] = rows[i][j];
        aug[i][n + i] = 1.0;
    }
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        double best = std::abs(aug[col][col]);
        for (size_t r = col + 1; r < n; ++r) {
            if (std::abs(aug[r][col]) > best) { best = std::abs(aug[r][col]); pivot = r; }
        }
        if (best <= tol) throw_coproc("Singular matrix cannot be inverted");
        if (pivot != col) std::swap(aug[col], aug[pivot]);
        double pv = aug[col][col];
        for (size_t c = 0; c < 2 * n; ++c) aug[col][c] /= pv;
        for (size_t r = 0; r < n; ++r) {
            if (r != col) {
                double f = aug[r][col];
                for (size_t c = 0; c < 2 * n; ++c) aug[r][c] -= f * aug[col][c];
            }
        }
    }
    std::vector<std::vector<double>> out(n, std::vector<double>(n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) out[i][j] = aug[i][n + j];
    return out;
}

std::vector<double> float_linear_solve(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>& b) {
    size_t n = A.size();
    if (n == 0) return {};
    if (n > 64) throw_sandbox("Matrix dimension exceeds sandbox limit (64)");
    if (b.size() != n) throw_coproc("Linear system dimension mismatch");
    double max_norm = 0.0;
    for (const auto& r : A) {
        if (r.size() != n) throw_coproc("Linear system must be square");
        for (double v : r) max_norm = std::max(max_norm, std::abs(v));
    }
    if (max_norm == 0.0) throw_coproc("Singular linear system");
    const double tol = 1e-15 * max_norm;
    std::vector<std::vector<double>> aug(n, std::vector<double>(n + 1));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) aug[i][j] = A[i][j];
        aug[i][n] = b[i];
    }
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        double best = std::abs(aug[col][col]);
        for (size_t r = col + 1; r < n; ++r) {
            if (std::abs(aug[r][col]) > best) { best = std::abs(aug[r][col]); pivot = r; }
        }
        if (best <= tol) throw_coproc("Singular linear system");
        if (pivot != col) std::swap(aug[col], aug[pivot]);
        double pv = aug[col][col];
        for (size_t c = 0; c <= n; ++c) aug[col][c] /= pv;
        for (size_t r = 0; r < n; ++r) {
            if (r != col) {
                double f = aug[r][col];
                for (size_t c = 0; c <= n; ++c) aug[r][c] -= f * aug[col][c];
            }
        }
    }
    std::vector<double> sol(n);
    for (size_t i = 0; i < n; ++i) sol[i] = aug[i][n];
    return sol;
}

// ---------------------------------------------------------------------------
// Exact Multivariate Polynomial over Q (`Poly`)
// ---------------------------------------------------------------------------

void Poly::clean() {
    for (auto it = terms_.begin(); it != terms_.end(); ) {
        if (it->second.is_zero()) it = terms_.erase(it);
        else ++it;
    }
}

Poly Poly::constant(const BigRat& c) {
    Poly p;
    if (!c.is_zero()) p.terms_[Monomial{}] = c;
    return p;
}

Poly Poly::var(const std::string& name) {
    Poly p;
    p.terms_[Monomial{{name, 1}}] = BigRat(1);
    return p;
}

bool Poly::is_const() const {
    for (const auto& kv : terms_) {
        if (!kv.first.empty()) return false;
    }
    return true;
}

BigRat Poly::const_val() const {
    auto it = terms_.find(Monomial{});
    return it == terms_.end() ? BigRat(0) : it->second;
}

std::vector<std::string> Poly::variables() const {
    std::set<std::string> vs;
    for (const auto& kv : terms_) {
        for (const auto& ve : kv.first) vs.insert(ve.first);
    }
    return {vs.begin(), vs.end()};
}

int Poly::degree(const std::string& var) const {
    int deg = 0;
    for (const auto& kv : terms_) {
        if (var.empty()) {
            int s = 0;
            for (const auto& ve : kv.first) s += ve.second;
            if (s > deg) deg = s;
        } else {
            for (const auto& ve : kv.first) {
                if (ve.first == var && ve.second > deg) deg = ve.second;
            }
        }
    }
    return deg;
}

BigRat Poly::coeff_of(const Monomial& mon) const {
    auto it = terms_.find(mon);
    return it == terms_.end() ? BigRat(0) : it->second;
}

Poly Poly::operator-() const {
    Poly p;
    for (const auto& kv : terms_) p.terms_[kv.first] = -kv.second;
    return p;
}

Poly Poly::operator+(const Poly& o) const {
    Poly p = *this;
    for (const auto& kv : o.terms_) {
        p.terms_[kv.first] = p.terms_[kv.first] + kv.second;
    }
    p.clean();
    return p;
}

Poly Poly::operator-(const Poly& o) const {
    return *this + (-o);
}

Poly Poly::operator*(const Poly& o) const {
    Poly p;
    for (const auto& kv1 : terms_) {
        for (const auto& kv2 : o.terms_) {
            std::map<std::string, int> d;
            for (const auto& ve : kv1.first) d[ve.first] += ve.second;
            for (const auto& ve : kv2.first) d[ve.first] += ve.second;
            Monomial mon;
            for (const auto& ve : d) if (ve.second != 0) mon.push_back(ve);
            p.terms_[mon] = p.terms_[mon] + kv1.second * kv2.second;
            if (p.terms_.size() > 4096) throw_sandbox("Symbolic polynomial expansion too large");
        }
    }
    p.clean();
    return p;
}

Poly Poly::operator/(const Poly& o) const {
    if (o.is_zero()) throw_py("ZeroDivisionError", "division by zero in symbolic expression");
    if (o.is_const()) {
        BigRat c = o.const_val();
        Poly p;
        for (const auto& kv : terms_) p.terms_[kv.first] = kv.second / c;
        return p;
    }
    if (o.terms_.size() == 1) {
        const auto& [omon, oc] = *o.terms_.begin();
        std::map<std::string, int> od(omon.begin(), omon.end());
        Poly p;
        for (const auto& kv : terms_) {
            std::map<std::string, int> md(kv.first.begin(), kv.first.end());
            for (const auto& [v, e] : od) {
                if (md[v] < e) throw_coproc("Non-exact symbolic polynomial division");
                md[v] -= e;
                if (md[v] == 0) md.erase(v);
            }
            Monomial mon(md.begin(), md.end());
            p.terms_[mon] = kv.second / oc;
        }
        return p;
    }
    throw_coproc("General rational function division not supported in polynomial engine");
}

Poly Poly::pow_poly(const Poly& o) const {
    if (!o.is_const()) throw_coproc("Symbolic exponent must be a non-negative integer");
    BigRat ef = o.const_val();
    if (!ef.is_int() || ef.num() < BigInt(0) || ef.num() > BigInt(20)) {
        throw_coproc("Unsupported polynomial exponent: " + ef.to_string());
    }
    int64_t n = ef.num().to_int64();
    Poly res = Poly::constant(BigRat(1));
    Poly base = *this;
    while (n > 0) {
        if (n & 1) res = res * base;
        n >>= 1;
        if (n > 0) base = base * base;
    }
    return res;
}

Poly Poly::diff(const std::string& var) const {
    Poly p;
    for (const auto& kv : terms_) {
        std::map<std::string, int> d(kv.first.begin(), kv.first.end());
        auto it = d.find(var);
        if (it == d.end() || it->second == 0) continue;
        int e = it->second;
        BigRat nc = kv.second * BigRat(e);
        if (e == 1) d.erase(it);
        else it->second = e - 1;
        Monomial mon(d.begin(), d.end());
        p.terms_[mon] = p.terms_[mon] + nc;
    }
    p.clean();
    return p;
}

Poly Poly::integ(const std::string& var) const {
    Poly p;
    for (const auto& kv : terms_) {
        std::map<std::string, int> d(kv.first.begin(), kv.first.end());
        int ne = d[var] + 1;
        d[var] = ne;
        Monomial mon(d.begin(), d.end());
        p.terms_[mon] = p.terms_[mon] + kv.second / BigRat(ne);
    }
    p.clean();
    return p;
}

BigRat Poly::eval_at(const std::map<std::string, BigRat>& env) const {
    BigRat total(0);
    for (const auto& kv : terms_) {
        BigRat term = kv.second;
        for (const auto& [v, e] : kv.first) {
            auto it = env.find(v);
            if (it == env.end()) throw_coproc("Unbound symbolic variable: " + v);
            term = term * it->second.pow_int(e);
        }
        total = total + term;
    }
    return total;
}

std::string Poly::to_str() const {
    if (terms_.empty()) return "0";
    std::vector<std::pair<Monomial, BigRat>> items(terms_.begin(), terms_.end());
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        int da = 0, db = 0;
        for (const auto& ve : a.first) da += ve.second;
        for (const auto& ve : b.first) db += ve.second;
        if (da != db) return da > db;
        return a.first < b.first;
    });
    std::string out;
    for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto& [mon, coeff] = items[idx];
        bool neg = (coeff < BigRat(0));
        BigRat ac = neg ? -coeff : coeff;
        std::string mon_str;
        for (size_t j = 0; j < mon.size(); ++j) {
            if (j > 0) mon_str += "*";
            mon_str += mon[j].first;
            if (mon[j].second != 1) mon_str += "**" + std::to_string(mon[j].second);
        }
        std::string term_s;
        if (mon_str.empty()) {
            term_s = ac.to_string();
        } else if (ac == BigRat(1)) {
            term_s = mon_str;
        } else {
            std::string cs = ac.is_int() ? ac.num().to_string() : ("(" + ac.to_string() + ")");
            term_s = cs + "*" + mon_str;
        }
        if (idx == 0) {
            out += (neg ? ("-" + term_s) : term_s);
        } else {
            out += (neg ? (" - " + term_s) : (" + " + term_s));
        }
    }
    return out;
}

namespace {

struct PolyParser {
    const std::string& s;
    size_t pos = 0;
    int depth = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    Poly parse_expr() {
        if (++depth > kMaxParseDepth) throw_sandbox("Symbolic expression nesting too deep");
        Poly lhs = parse_term();
        while (true) {
            skip_ws();
            if (pos < s.size() && s[pos] == '+') { ++pos; lhs = lhs + parse_term(); }
            else if (pos < s.size() && s[pos] == '-') { ++pos; lhs = lhs - parse_term(); }
            else break;
        }
        --depth;
        return lhs;
    }

    Poly parse_term() {
        Poly lhs = parse_unary();
        while (true) {
            skip_ws();
            if (pos < s.size() && s[pos] == '*' && !(pos + 1 < s.size() && s[pos + 1] == '*')) {
                ++pos;
                lhs = lhs * parse_unary();
            } else if (pos < s.size() && s[pos] == '/') {
                ++pos;
                lhs = lhs / parse_unary();
            } else break;
        }
        return lhs;
    }

    Poly parse_unary() {
        if (++depth > kMaxParseDepth) throw_sandbox("Symbolic expression nesting too deep");
        struct DG { int& d; ~DG() { --d; } } g{depth};
        skip_ws();
        if (pos < s.size() && s[pos] == '+') { ++pos; return parse_unary(); }
        if (pos < s.size() && s[pos] == '-') { ++pos; return -parse_unary(); }
        return parse_power();
    }

    Poly parse_power() {
        Poly base = parse_primary();
        skip_ws();
        if (pos + 1 < s.size() && s[pos] == '*' && s[pos + 1] == '*') {
            pos += 2;
            Poly exp = parse_unary();
            return base.pow_poly(exp);
        }
        return base;
    }

    Poly parse_primary() {
        skip_ws();
        if (pos >= s.size()) throw_coproc("Unexpected end of symbolic expression");
        char c = s[pos];
        if (c == '(') {
            ++pos;
            Poly inner = parse_expr();
            skip_ws();
            if (pos >= s.size() || s[pos] != ')') throw_coproc("Unclosed '(' in symbolic expression");
            ++pos;
            return inner;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
            size_t start = pos;
            while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.')) ++pos;
            if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
                ++pos;
                if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            }
            return Poly::constant(BigRat::from_string(s.substr(start, pos - start)));
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t start = pos;
            while (pos < s.size() && (std::isalnum(static_cast<unsigned char>(s[pos])) || s[pos] == '_')) ++pos;
            return Poly::var(s.substr(start, pos - start));
        }
        throw_coproc(std::string("Unexpected char in symbolic expression: ") + c);
    }
};

} // namespace

Poly Poly::parse(const std::string& raw) {
    if (raw.size() > 4096) throw_sandbox("Symbolic expression exceeds 4096-byte limit");
    auto parse_side = [](const std::string& side) -> Poly {
        PolyParser p{side, 0, 0};
        Poly res = p.parse_expr();
        p.skip_ws();
        if (p.pos != side.size()) {
            throw_coproc("Trailing characters in symbolic expression: " + side.substr(p.pos));
        }
        return res;
    };
    auto eq2 = raw.find("==");
    if (eq2 != std::string::npos) {
        if (raw.find('=', eq2 + 2) != std::string::npos) throw_coproc("Multiple '=' in symbolic equation");
        return parse_side(raw.substr(0, eq2)) - parse_side(raw.substr(eq2 + 2));
    }
    auto eq1 = raw.find('=');
    if (eq1 != std::string::npos) {
        if (raw.find('=', eq1 + 1) != std::string::npos) throw_coproc("Multiple '=' in symbolic equation");
        return parse_side(raw.substr(0, eq1)) - parse_side(raw.substr(eq1 + 1));
    }
    return parse_side(raw);
}

} // namespace detail
} // namespace core0::coproc
