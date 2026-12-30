// SPDX-License-Identifier: Apache-2.0
// Internal helpers shared between coproc_c_num.cpp and coproc_c.cpp.
#pragma once

#include "coproc_c.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace core0::coproc::detail {

// Uncatchable sandbox/engine errors (user try/except MUST NEVER catch these)
struct CoprocInternalError : std::runtime_error {
    std::string type_name;
    CoprocInternalError(std::string t, std::string m)
        : std::runtime_error(std::move(m)), type_name(std::move(t)) {}
};

[[noreturn]] inline void throw_sandbox(const std::string& msg) {
    throw CoprocInternalError("SandboxViolation", msg);
}
[[noreturn]] inline void throw_step_limit(const std::string& msg) {
    throw CoprocInternalError("StepLimitError", msg);
}
[[noreturn]] inline void throw_timeout(const std::string& msg) {
    throw CoprocInternalError("CoprocTimeoutError", msg);
}
[[noreturn]] inline void throw_coproc(const std::string& msg) {
    throw CoprocInternalError("CoprocError", msg);
}

// Catchable standard Python runtime exceptions
struct PyException : std::runtime_error {
    std::string type_name;
    PyException(std::string t, std::string m)
        : std::runtime_error(std::move(m)), type_name(std::move(t)) {}
};

[[noreturn]] inline void throw_py(const std::string& type_name, const std::string& msg) {
    throw PyException(type_name, msg);
}

bool py_exc_matches(const std::string& exc_type, const std::string& handler_type);

// Number theory helpers
bool isprime_bigint(const BigInt& n);
std::vector<std::pair<BigInt, int>> factor_bigint(const BigInt& n);
BigInt comb_bigint(int64_t n, int64_t k, int max_bits = kMaxBigIntBits);
BigInt perm_bigint(int64_t n, int64_t k, int max_bits = kMaxBigIntBits);
BigInt factorial_bigint(int64_t n);

// Exact rational linear algebra
BigRat exact_det(const std::vector<std::vector<BigRat>>& rows);
std::vector<std::vector<BigRat>> exact_inv(const std::vector<std::vector<BigRat>>& rows);
std::vector<BigRat> exact_linear_solve(
    const std::vector<std::vector<BigRat>>& A,
    const std::vector<BigRat>& b);
double float_det(const std::vector<std::vector<double>>& rows);
std::vector<std::vector<double>> float_inv(const std::vector<std::vector<double>>& rows);
std::vector<double> float_linear_solve(
    const std::vector<std::vector<double>>& A,
    const std::vector<double>& b);

// Exact multivariate polynomial over Q (1:1 with _Poly in coproc_c_repl.py)
using Monomial = std::vector<std::pair<std::string, int>>;

class Poly {
public:
    Poly() = default;
    static Poly constant(const BigRat& c);
    static Poly var(const std::string& name);
    static Poly parse(const std::string& expr);

    bool is_zero() const { return terms_.empty(); }
    bool is_const() const;
    BigRat const_val() const;
    std::vector<std::string> variables() const;
    int degree(const std::string& var = "") const;
    BigRat coeff_of(const Monomial& mon) const;

    Poly operator-() const;
    Poly operator+(const Poly& o) const;
    Poly operator-(const Poly& o) const;
    Poly operator*(const Poly& o) const;
    Poly operator/(const Poly& o) const;
    Poly pow_poly(const Poly& o) const;

    Poly diff(const std::string& var) const;
    Poly integ(const std::string& var) const;
    BigRat eval_at(const std::map<std::string, BigRat>& env) const;
    std::string to_str() const;

    const std::map<Monomial, BigRat>& terms() const { return terms_; }

private:
    std::map<Monomial, BigRat> terms_;
    void clean();
};

std::string format_double_g10(double v);

} // namespace core0::coproc::detail
