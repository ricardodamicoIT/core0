// SPDX-License-Identifier: Apache-2.0
// Core 0 Stage C2: Native C++17 Real-Time `<c>` Python-Math Coprocessor REPL
// Zero-dependency deterministic interpreter matching `core0_lab/coproc_c_repl.py`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace core0::coproc {

// Hard sandbox safety limits (1:1 with coproc_c_repl.py)
constexpr double kDefaultTimeoutMs = 1000.0;
constexpr int64_t kDefaultMaxSteps = 250000;
constexpr int64_t kMaxRangeLen = 100000;
constexpr int64_t kMaxContainerRep = 100000;
constexpr int kMaxPowResultBits = 16384;
constexpr int kMaxBigIntBits = 16384;
constexpr int kMaxRecursionDepth = 48;
constexpr int kMaxParseDepth = 64;
constexpr int64_t kMaxAllocBudget = 400000;
constexpr size_t kAssignEchoMaxChars = 80;
constexpr size_t kObsMaxChars = 200;
constexpr size_t kHostObsMaxChars = 420;

// Optional read-only host callback for `kb.*` and `sym.*` namespaces.
// Receives (ns, method, args_json) where args_json is {"args":[...],"kwargs":{...}}
// and returns JSON envelope {"ok":true,"value":...} or {"ok":false,"error_type":"...","error":"..."}.
using HostCallFn = std::function<std::string(
    const std::string& ns,
    const std::string& method,
    const std::string& args_json)>;

struct Limits {
    double timeout_ms = kDefaultTimeoutMs;
    int64_t max_steps = kDefaultMaxSteps;
    int max_recursion = kMaxRecursionDepth;
    int max_parse_depth = kMaxParseDepth;
    int max_bigint_bits = kMaxBigIntBits;
    int64_t max_alloc_budget = kMaxAllocBudget;
};

struct BlockExecResult {
    bool ok = true;
    std::string rendered;
    int statements = 0;
    double elapsed_ms = 0.0;
    std::vector<std::string> observations;
    std::vector<std::string> errors;
};

struct TraceSpliceResult {
    std::string spliced_think;
    int total_blocks = 0;
    int ok_blocks = 0;
    int failed_blocks = 0;
    int total_statements = 0;
    double total_elapsed_ms = 0.0;
    int stripped_fabricated_obs_lines = 0;
    std::vector<BlockExecResult> block_results;
};

// ---------------------------------------------------------------------------
// Exact Arbitrary-Precision Signed Integer (Base 2^32, bounded at 16,384 bits)
// ---------------------------------------------------------------------------
class BigInt {
public:
    BigInt() = default;
    BigInt(int64_t v);
    static BigInt from_u64(uint64_t v);
    static BigInt from_string(const std::string& s, int base = 10);

    bool is_zero() const { return limbs_.empty(); }
    bool is_neg() const { return neg_ && !limbs_.empty(); }
    bool is_odd() const { return !limbs_.empty() && (limbs_[0] & 1u) != 0u; }
    int sign() const { return limbs_.empty() ? 0 : (neg_ ? -1 : 1); }

    int bit_length() const;
    int popcount() const;
    bool fits_int64() const;
    int64_t to_int64() const;
    double to_double() const;
    std::string to_string() const;
    std::string to_hex() const;
    std::string to_bin() const;
    std::string to_oct() const;

    BigInt abs_val() const;
    BigInt operator-() const;

    int cmp_abs(const BigInt& o) const;
    int cmp(const BigInt& o) const;
    bool operator==(const BigInt& o) const { return cmp(o) == 0; }
    bool operator!=(const BigInt& o) const { return cmp(o) != 0; }
    bool operator<(const BigInt& o) const { return cmp(o) < 0; }
    bool operator<=(const BigInt& o) const { return cmp(o) <= 0; }
    bool operator>(const BigInt& o) const { return cmp(o) > 0; }
    bool operator>=(const BigInt& o) const { return cmp(o) >= 0; }

    BigInt operator+(const BigInt& o) const;
    BigInt operator-(const BigInt& o) const;
    BigInt operator*(const BigInt& o) const;
    static std::pair<BigInt, BigInt> divmod_trunc(const BigInt& a, const BigInt& b);
    static std::pair<BigInt, BigInt> divmod_floor(const BigInt& a, const BigInt& b);

    BigInt bit_and(const BigInt& o) const;
    BigInt bit_or(const BigInt& o) const;
    BigInt bit_xor(const BigInt& o) const;
    BigInt bit_not() const;
    BigInt lshift(int64_t bits, int max_bits = kMaxBigIntBits) const;
    BigInt rshift(int64_t bits) const;

    static BigInt gcd(BigInt a, BigInt b);
    static BigInt lcm(const BigInt& a, const BigInt& b);
    static BigInt pow_int(const BigInt& base, int64_t exp, int max_bits = kMaxPowResultBits);
    static BigInt modpow(BigInt base, BigInt exp, const BigInt& mod);
    static BigInt isqrt(const BigInt& n);

    const std::vector<uint32_t>& limbs() const { return limbs_; }

private:
    bool neg_ = false;
    std::vector<uint32_t> limbs_; // little-endian base 2^32

    void trim();
    void check_bits(int max_bits = kMaxBigIntBits) const;
    static void add_abs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, std::vector<uint32_t>& out);
    static void sub_abs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, std::vector<uint32_t>& out);
    static int cmp_limbs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b);
    std::vector<uint32_t> to_twos_complement(size_t nwords) const;
    static BigInt from_twos_complement(std::vector<uint32_t> words, bool negative);
};

// ---------------------------------------------------------------------------
// Exact Reduced Rational Number (den > 0, gcd(|num|, den) == 1)
// ---------------------------------------------------------------------------
class BigRat {
public:
    BigRat() : num_(0), den_(1) {}
    BigRat(const BigInt& n) : num_(n), den_(1) {}
    BigRat(int64_t n) : num_(n), den_(1) {}
    BigRat(const BigInt& n, const BigInt& d);
    static BigRat from_string(const std::string& s);
    static BigRat from_double_str(double v);

    const BigInt& num() const { return num_; }
    const BigInt& den() const { return den_; }
    bool is_zero() const { return num_.is_zero(); }
    bool is_int() const { return den_ == BigInt(1); }
    double to_double() const;
    std::string to_string() const;

    BigRat operator-() const;
    BigRat operator+(const BigRat& o) const;
    BigRat operator-(const BigRat& o) const;
    BigRat operator*(const BigRat& o) const;
    BigRat operator/(const BigRat& o) const;
    BigRat pow_int(int64_t exp) const;

    int cmp(const BigRat& o) const;
    bool operator==(const BigRat& o) const { return num_ == o.num_ && den_ == o.den_; }
    bool operator!=(const BigRat& o) const { return !(*this == o); }
    bool operator<(const BigRat& o) const { return cmp(o) < 0; }
    bool operator<=(const BigRat& o) const { return cmp(o) <= 0; }
    bool operator>(const BigRat& o) const { return cmp(o) > 0; }
    bool operator>=(const BigRat& o) const { return cmp(o) >= 0; }

private:
    BigInt num_;
    BigInt den_;
    void normalize();
};

// ---------------------------------------------------------------------------
// Persistent Sandboxed `<c>` REPL Session
// ---------------------------------------------------------------------------
class CoprocREPL {
public:
    explicit CoprocREPL(Limits limits = Limits{});
    ~CoprocREPL();
    CoprocREPL(const CoprocREPL&) = delete;
    CoprocREPL& operator=(const CoprocREPL&) = delete;

    void reset();
    void set_host_callback(HostCallFn cb);
    BlockExecResult eval_block(const std::string& raw_block);
    const Limits& limits() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Execute all `<c>...</c>` blocks in a `<think>` trace sequentially in one persistent session.
TraceSpliceResult execute_and_splice_think(const std::string& think_text, Limits limits = Limits{});
TraceSpliceResult execute_and_splice_think_with_repl(const std::string& think_text, CoprocREPL& repl);

} // namespace core0::coproc

// ---------------------------------------------------------------------------
// Flat C ABI for ctypes / Radiance C++ Engine Integration
// ---------------------------------------------------------------------------
extern "C" {

typedef struct Core0CoprocHandle Core0CoprocHandle;

// Read-only host callback hook for `kb.*` and `sym.*` dispatch.
// Returns a UTF-8 JSON envelope string (or NULL on fatal host error).
// If `free_fn` is non-NULL, the REPL invokes `free_fn(ret_ptr, user_data)` after copying.
// If `free_fn` is NULL, the host owns the returned pointer's lifetime (e.g., ctypes buffer).
typedef const char* (*Core0HostCallFn)(
    const char* ns,
    const char* method,
    const char* args_json,
    void* user_data);
typedef void (*Core0HostFreeFn)(const char* ptr, void* user_data);

Core0CoprocHandle* coproc_c_create(double timeout_ms, int64_t max_steps);
void coproc_c_destroy(Core0CoprocHandle* handle);
void coproc_c_reset(Core0CoprocHandle* handle);
void coproc_c_set_host_callback(
    Core0CoprocHandle* handle,
    Core0HostCallFn callback,
    Core0HostFreeFn free_fn,
    void* user_data);

// Returns a heap-allocated JSON string containing {ok, statements, elapsed_ms, rendered, observations, errors}.
// Caller must free with coproc_c_free_str().
char* coproc_c_eval_block_json(Core0CoprocHandle* handle, const char* raw_block);
char* coproc_c_splice_think_json(const char* think_text, double timeout_ms, int64_t max_steps);
char* coproc_c_splice_think_with_handle_json(Core0CoprocHandle* handle, const char* think_text);
void coproc_c_free_str(char* ptr);

} // extern "C"
