#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Core 0 Unified Real-Time Python-Math Coprocessor REPL (<c> ... => ... </c>).

Deterministic, thread-safe, AST-sandboxed reference prototype for the Core 0
`<c>` compute coprocessor specified in `08_UNIFIED_ENGRAM_KB_DESIGN.md`.

Design invariants:
  - Strict valid Python subset under the explicit `m.*` namespace:
    NO contradictory operators (`**` for power, `^` remains bitwise XOR,
    no `:=` walrus operator).
  - Strict AST sandbox: ZERO `import`, ZERO `__dunder__` access, ZERO file/OS/
    network access, bounded integer exponentiation, bounded iteration steps,
    and per-statement wall-clock timeout (<= 1.0s).
  - Persistent environment across statements in a `<c>` block and across
    multiple `<c>` blocks within a single `<think>` trace.
  - Authentic execution only: strips any pre-existing `=>` lines inside `<c>`
    and splices live deterministic `=> <result>` observations.
  - Includes `check_syntax_leakage(final_answer)` to guarantee ZERO `<c>`,
    `</c>`, `=>`, or `m.*` leakage into user-facing final answers.
"""
from __future__ import annotations

import ast
import cmath
import math
import operator
import re
import textwrap
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    from . import coproc_kb_sym as _kb_sym_mod
except Exception:
    try:
        import coproc_kb_sym as _kb_sym_mod  # type: ignore[no-redef]
    except Exception:
        _kb_sym_mod = None  # type: ignore[assignment]

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

try:
    import sympy as _sp
except Exception:
    _sp = None


# ---------------------------------------------------------------------------
# Exceptions & Limits
# ---------------------------------------------------------------------------

class CoprocError(Exception):
    """Base error for `<c>` REPL execution."""


class SandboxViolation(CoprocError):
    """Raised when code violates AST or runtime sandbox rules."""


class CoprocTimeoutError(CoprocError):
    """Raised when a statement exceeds the wall-clock timeout."""


class StepLimitError(CoprocError):
    """Raised when a statement exceeds the AST step budget."""


DEFAULT_TIMEOUT_S = 1.0
DEFAULT_MAX_STEPS = 250_000
MAX_RANGE_LEN = 100_000
MAX_CONTAINER_REP = 100_000
MAX_POW_RESULT_BITS = 16_384
MAX_RECURSION_DEPTH = 48
ASSIGN_ECHO_MAX_CHARS = 80
OBS_MAX_CHARS = 200


# ---------------------------------------------------------------------------
# Lightweight Exact Multivariate Polynomial & Symbolic Fallback (Zero SymPy)
# ---------------------------------------------------------------------------

# A monomial is a sorted tuple of (var_name, positive_int_exp). Constant = ().
Monomial = Tuple[Tuple[str, int], ...]


class _Poly:
    """Exact multivariate polynomial over Q (fractions.Fraction)."""

    __slots__ = ("terms",)

    def __init__(self, terms: Optional[Dict[Monomial, Fraction]] = None):
        cleaned: Dict[Monomial, Fraction] = {}
        if terms:
            for mon, coeff in terms.items():
                c = Fraction(coeff)
                if c != 0:
                    cleaned[mon] = c
        self.terms = cleaned

    @classmethod
    def const(cls, val: Union[int, Fraction, float, str]) -> "_Poly":
        if isinstance(val, float):
            val = Fraction(str(val))
        return cls({(): Fraction(val)})

    @classmethod
    def var(cls, name: str) -> "_Poly":
        return cls({((name, 1),): Fraction(1)})

    def is_zero(self) -> bool:
        return not self.terms

    def is_const(self) -> bool:
        return all(len(m) == 0 for m in self.terms)

    def const_val(self) -> Fraction:
        return self.terms.get((), Fraction(0))

    def variables(self) -> List[str]:
        vs = set()
        for mon in self.terms:
            for v, _ in mon:
                vs.add(v)
        return sorted(vs)

    def degree(self, var: Optional[str] = None) -> int:
        if not self.terms:
            return 0
        if var is None:
            return max(sum(e for _, e in mon) for mon in self.terms)
        deg = 0
        for mon in self.terms:
            for v, e in mon:
                if v == var and e > deg:
                    deg = e
        return deg

    def __neg__(self) -> "_Poly":
        return _Poly({m: -c for m, c in self.terms.items()})

    def __add__(self, other: "_Poly") -> "_Poly":
        res = dict(self.terms)
        for m, c in other.terms.items():
            res[m] = res.get(m, Fraction(0)) + c
        return _Poly(res)

    def __sub__(self, other: "_Poly") -> "_Poly":
        return self + (-other)

    def __mul__(self, other: "_Poly") -> "_Poly":
        res: Dict[Monomial, Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                d: Dict[str, int] = dict(m1)
                for v, e in m2:
                    d[v] = d.get(v, 0) + e
                mon = tuple(sorted((v, e) for v, e in d.items() if e != 0))
                res[mon] = res.get(mon, Fraction(0)) + c1 * c2
        return _Poly(res)

    def __truediv__(self, other: "_Poly") -> "_Poly":
        if other.is_zero():
            raise ZeroDivisionError("division by zero in symbolic expression")
        if other.is_const():
            c = other.const_val()
            return _Poly({m: coeff / c for m, coeff in self.terms.items()})
        # Exact monomial division if possible
        if len(other.terms) == 1:
            (omon, oc), = other.terms.items()
            od = dict(omon)
            res: Dict[Monomial, Fraction] = {}
            for m, c in self.terms.items():
                md = dict(m)
                for v, e in od.items():
                    if md.get(v, 0) < e:
                        raise CoprocError("Non-exact symbolic polynomial division")
                    md[v] -= e
                    if md[v] == 0:
                        del md[v]
                res[tuple(sorted(md.items()))] = c / oc
            return _Poly(res)
        raise CoprocError("General rational function division requires sympy")

    def __pow__(self, other: "_Poly") -> "_Poly":
        if not other.is_const():
            raise CoprocError("Symbolic exponent must be a non-negative integer")
        exp_f = other.const_val()
        if exp_f.denominator != 1 or exp_f.numerator < 0 or exp_f.numerator > 20:
            raise CoprocError(f"Unsupported polynomial exponent: {exp_f}")
        n = exp_f.numerator
        res = _Poly.const(1)
        base = self
        while n > 0:
            if n & 1:
                res = res * base
            base = base * base
            n >>= 1
        return res

    def diff(self, var: str) -> "_Poly":
        res: Dict[Monomial, Fraction] = {}
        for mon, coeff in self.terms.items():
            d = dict(mon)
            e = d.get(var, 0)
            if e == 0:
                continue
            new_coeff = coeff * e
            if e == 1:
                del d[var]
            else:
                d[var] = e - 1
            new_mon = tuple(sorted(d.items()))
            res[new_mon] = res.get(new_mon, Fraction(0)) + new_coeff
        return _Poly(res)

    def integ(self, var: str) -> "_Poly":
        res: Dict[Monomial, Fraction] = {}
        for mon, coeff in self.terms.items():
            d = dict(mon)
            e = d.get(var, 0)
            new_e = e + 1
            d[var] = new_e
            new_mon = tuple(sorted(d.items()))
            res[new_mon] = res.get(new_mon, Fraction(0)) + coeff / new_e
        return _Poly(res)

    def eval_at(self, env: Dict[str, Fraction]) -> Fraction:
        total = Fraction(0)
        for mon, coeff in self.terms.items():
            term = coeff
            for v, e in mon:
                if v not in env:
                    raise CoprocError(f"Unbound symbolic variable: {v}")
                term *= env[v] ** e
            total += term
        return total

    def to_str(self) -> str:
        if not self.terms:
            return "0"
        # Sort descending by total degree, then lexicographically
        items = sorted(
            self.terms.items(),
            key=lambda kv: (-sum(e for _, e in kv[0]), kv[0]),
        )
        parts: List[str] = []
        for idx, (mon, coeff) in enumerate(items):
            neg = coeff < 0
            ac = -coeff if neg else coeff
            mon_str = "*".join(f"{v}**{e}" if e != 1 else v for v, e in mon)
            if not mon_str:
                term_s = _fmt_fraction(ac)
            elif ac == 1:
                term_s = mon_str
            else:
                c_s = f"({_fmt_fraction(ac)})" if ac.denominator != 1 else str(ac.numerator)
                term_s = f"{c_s}*{mon_str}"
            if idx == 0:
                parts.append(f"-{term_s}" if neg else term_s)
            else:
                parts.append(f" - {term_s}" if neg else f" + {term_s}")
        return "".join(parts)


def _parse_poly(expr: str) -> _Poly:
    """Parse a Python-syntax polynomial string into `_Poly`."""
    s = str(expr).strip()
    if "=" in s and "==" not in s:
        lhs, rhs = s.split("=", 1)
        return _parse_poly(lhs) - _parse_poly(rhs)
    if "==" in s:
        lhs, rhs = s.split("==", 1)
        return _parse_poly(lhs) - _parse_poly(rhs)
    tree = ast.parse(s, mode="eval")

    def _eval_node(node: ast.AST) -> _Poly:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return _Poly.const(node.value)
        if isinstance(node, ast.Name):
            return _Poly.var(node.id)
        if isinstance(node, ast.UnaryOp):
            val = _eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return val
            if isinstance(node.op, ast.USub):
                return -val
        if isinstance(node, ast.BinOp):
            l = _eval_node(node.left)
            r = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.Pow):
                return l ** r
        raise CoprocError(f"Unsupported symbolic node: {ast.dump(node)}")

    return _eval_node(tree)


def _exact_linear_solve(A_rows: List[List[Fraction]], b_vec: List[Fraction]) -> List[Fraction]:
    """Exact Gaussian elimination over Q (fractions.Fraction)."""
    n = len(A_rows)
    if n == 0:
        return []
    m = len(A_rows[0])
    if n != m or len(b_vec) != n:
        raise CoprocError(f"Linear system must be square: A is {n}x{m}, b has len {len(b_vec)}")
    aug = [list(map(Fraction, row)) + [Fraction(b_vec[i])] for i, row in enumerate(A_rows)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise CoprocError("Singular linear system (no unique solution)")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(n + 1)]
    return [aug[i][n] for i in range(n)]


def _exact_det(rows: List[List[Fraction]]) -> Fraction:
    n = len(rows)
    if n == 0:
        return Fraction(1)
    if any(len(r) != n for r in rows):
        raise CoprocError("Matrix must be square for det()")
    mat = [list(map(Fraction, r)) for r in rows]
    det = Fraction(1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
            det = -det
        pv = mat[col][col]
        det *= pv
        for r in range(col + 1, n):
            if mat[r][col] != 0:
                factor = mat[r][col] / pv
                for c in range(col, n):
                    mat[r][c] -= factor * mat[col][c]
    return det


def _exact_inv(rows: List[List[Fraction]]) -> List[List[Fraction]]:
    n = len(rows)
    if n == 0 or any(len(r) != n for r in rows):
        raise CoprocError("Matrix must be non-empty and square for inv()")
    aug = [
        list(map(Fraction, rows[i])) + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise CoprocError("Singular matrix cannot be inverted")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _is_exact_scalar(v: Any) -> bool:
    return isinstance(v, (int, Fraction)) and not isinstance(v, bool)


def _to_2d_list(A: Any) -> List[List[Any]]:
    if _np is not None and isinstance(A, _np.ndarray):
        A = A.tolist()
    if not isinstance(A, (list, tuple)) or not A or not isinstance(A[0], (list, tuple)):
        raise CoprocError("Expected a 2D matrix (list of rows)")
    return [list(r) for r in A]


def _to_1d_list(v: Any) -> List[Any]:
    if _np is not None and isinstance(v, _np.ndarray):
        v = v.tolist()
    if not isinstance(v, (list, tuple)):
        raise CoprocError("Expected a 1D vector")
    return list(v)


def _isprime_int(n: int) -> bool:
    n = int(n)
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    # Deterministic Miller-Rabin for all 64-bit integers (and probabilistic above)
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _factor_int(n: int) -> Dict[int, int]:
    n = int(n)
    if n == 0:
        raise CoprocError("Cannot factor 0")
    factors: Dict[int, int] = {}
    if n < 0:
        factors[-1] = 1
        n = -n
    if n == 1:
        return factors
    for d in (2, 3, 5):
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
    # Wheel trial division up to 10^6, then Pollard's rho for larger composites
    d = 7
    step_wheel = (4, 2, 4, 2, 4, 6, 2, 6)
    wi = 0
    while d * d <= n and d <= 1_000_000:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += step_wheel[wi]
        wi = (wi + 1) & 7
    if n > 1:
        if _isprime_int(n):
            factors[n] = factors.get(n, 0) + 1
        else:
            # Pollard's rho fallback
            def _rho(num: int) -> int:
                if num % 2 == 0:
                    return 2
                for c in range(1, 50):
                    x, y, g = 2, 2, 1
                    steps = 0
                    while g == 1 and steps < 50_000:
                        x = (x * x + c) % num
                        y = (y * y + c) % num
                        y = (y * y + c) % num
                        g = math.gcd(abs(x - y), num)
                        steps += 1
                    if 1 < g < num:
                        return g
                return num

            stack = [n]
            while stack:
                cur = stack.pop()
                if cur == 1:
                    continue
                if _isprime_int(cur):
                    factors[cur] = factors.get(cur, 0) + 1
                else:
                    fac = _rho(cur)
                    if fac == cur:
                        factors[cur] = factors.get(cur, 0) + 1
                    else:
                        stack.append(fac)
                        stack.append(cur // fac)
    return dict(sorted(factors.items()))


# ---------------------------------------------------------------------------
# `m.*` Coprocessor Namespace
# ---------------------------------------------------------------------------

class MathNamespace:
    """Explicit `m.*` namespace for `<c>` Python-Math coprocessor blocks."""

    pi: float = math.pi
    e: float = math.e

    # Exact rational / integer arithmetic & number theory
    @staticmethod
    def frac(a: Any, b: Any = None) -> Fraction:
        if b is not None:
            if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)):
                return Fraction(a, b)
            return Fraction(str(a)) / Fraction(str(b))
        if isinstance(a, Fraction):
            return a
        if isinstance(a, int):
            return Fraction(a, 1)
        if isinstance(a, float):
            return Fraction(str(a))
        if isinstance(a, str):
            return Fraction(a.strip())
        raise CoprocError(f"m.frac cannot convert {type(a).__name__}")

    rat = frac  # Spec alias from 08_UNIFIED_ENGRAM_KB_DESIGN.md

    @staticmethod
    def gcd(*args: int) -> int:
        return math.gcd(*(int(x) for x in args))

    @staticmethod
    def lcm(*args: int) -> int:
        return math.lcm(*(int(x) for x in args))

    @staticmethod
    def isprime(n: int) -> bool:
        return _isprime_int(int(n))

    @staticmethod
    def factor(n: int) -> Dict[int, int]:
        return _factor_int(int(n))

    @staticmethod
    def modpow(base: int, exp: int, mod: int) -> int:
        return pow(int(base), int(exp), int(mod))

    @staticmethod
    def comb(n: int, k: int) -> int:
        return math.comb(int(n), int(k))

    @staticmethod
    def perm(n: int, k: Optional[int] = None) -> int:
        return math.perm(int(n)) if k is None else math.perm(int(n), int(k))

    @staticmethod
    def factorial(n: int) -> int:
        n = int(n)
        if n < 0 or n > 2000:
            raise CoprocError("factorial argument out of safe range [0, 2000]")
        return math.factorial(n)

    # Symbolic & equation solving (SymPy when installed, else exact pure-Python fallback)
    @staticmethod
    def solve(eqs: Any, vars_arg: Any = None) -> Any:
        # Case 1: Matrix linear system m.solve(A, b)
        if vars_arg is not None and isinstance(eqs, (list, tuple)) and eqs and isinstance(eqs[0], (list, tuple)):
            A = _to_2d_list(eqs)
            b = _to_1d_list(vars_arg)
            if all(_is_exact_scalar(x) for r in A for x in r) and all(_is_exact_scalar(x) for x in b):
                return _exact_linear_solve([[Fraction(x) for x in r] for r in A], [Fraction(x) for x in b])
            if _np is not None:
                return _np.linalg.solve(_np.asarray(A, dtype=float), _np.asarray(b, dtype=float)).tolist()
            return [float(x) for x in _exact_linear_solve([[Fraction(str(x)) for x in r] for r in A], [Fraction(str(x)) for x in b])]

        if _sp is not None:  # pragma: no cover
            if isinstance(eqs, str):
                eq_list = [eqs]
            else:
                eq_list = list(eqs)
            parsed = []
            for e in eq_list:
                s = str(e)
                if "==" in s:
                    l, r = s.split("==", 1)
                    parsed.append(_sp.Eq(_sp.sympify(l), _sp.sympify(r)))
                elif "=" in s:
                    l, r = s.split("=", 1)
                    parsed.append(_sp.Eq(_sp.sympify(l), _sp.sympify(r)))
                else:
                    parsed.append(_sp.sympify(s))
            if vars_arg is None:
                sol = _sp.solve(parsed, dict=True)
            else:
                vlist = [vars_arg] if isinstance(vars_arg, str) else list(vars_arg)
                sol = _sp.solve(parsed, [_sp.Symbol(v) for v in vlist], dict=True)
            return sol

        # Pure-Python exact fallback:
        # Case 2: Single polynomial equation (degree 1 or 2)
        if isinstance(eqs, str):
            p = _parse_poly(eqs)
            vs = [vars_arg] if isinstance(vars_arg, str) else (list(vars_arg) if vars_arg is not None else p.variables())
            if len(vs) != 1:
                raise CoprocError(f"Single equation requires 1 unknown, got {vs}")
            v = vs[0]
            deg = p.degree(v)
            c0 = p.terms.get((), Fraction(0))
            c1 = p.terms.get(((v, 1),), Fraction(0))
            c2 = p.terms.get(((v, 2),), Fraction(0))
            if deg == 1:
                return [-c0 / c1]
            if deg == 2:
                disc = c1 * c1 - 4 * c2 * c0
                if disc >= 0:
                    num_rt = math.isqrt(disc.numerator)
                    den_rt = math.isqrt(disc.denominator)
                    if num_rt * num_rt == disc.numerator and den_rt * den_rt == disc.denominator:
                        rt = Fraction(num_rt, den_rt)
                        r1 = (-c1 - rt) / (2 * c2)
                        r2 = (-c1 + rt) / (2 * c2)
                        return [r1] if r1 == r2 else sorted([r1, r2])
                    rt_f = math.sqrt(float(disc))
                    r1 = (-float(c1) - rt_f) / (2.0 * float(c2))
                    r2 = (-float(c1) + rt_f) / (2.0 * float(c2))
                    return sorted([r1, r2])
                rt_c = cmath.sqrt(float(disc))
                return [(-float(c1) - rt_c) / (2.0 * float(c2)), (-float(c1) + rt_c) / (2.0 * float(c2))]
            raise CoprocError(f"Pure-Python m.solve supports linear/quadratic single equations (got degree {deg})")

        # Case 3: System of linear equations (list of strings)
        if isinstance(eqs, (list, tuple)) and all(isinstance(e, str) for e in eqs):
            polys = [_parse_poly(e) for e in eqs]
            if vars_arg is None:
                vset = set()
                for p in polys:
                    vset.update(p.variables())
                vs = sorted(vset)
            elif isinstance(vars_arg, str):
                vs = [vars_arg]
            else:
                vs = list(vars_arg)
            if len(polys) != len(vs):
                raise CoprocError(f"Need square linear system: {len(polys)} eqs for {len(vs)} vars ({vs})")
            A_rows: List[List[Fraction]] = []
            b_vec: List[Fraction] = []
            for p in polys:
                if p.degree() > 1:
                    raise CoprocError("Pure-Python multi-equation m.solve supports linear systems")
                row = [p.terms.get(((v, 1),), Fraction(0)) for v in vs]
                rhs = -p.terms.get((), Fraction(0))
                A_rows.append(row)
                b_vec.append(rhs)
            sol = _exact_linear_solve(A_rows, b_vec)
            return {v: val for v, val in zip(vs, sol)}

        raise CoprocError("Unsupported arguments to m.solve()")

    @staticmethod
    def simplify(expr: Any) -> Any:
        if isinstance(expr, Fraction):
            return expr
        if _sp is not None:  # pragma: no cover
            return str(_sp.simplify(_sp.sympify(str(expr))))
        return _parse_poly(str(expr)).to_str()

    @staticmethod
    def expand(expr: Any) -> str:
        if _sp is not None:  # pragma: no cover
            return str(_sp.expand(_sp.sympify(str(expr))))
        return _parse_poly(str(expr)).to_str()

    @staticmethod
    def diff(expr: Any, var: str = "x", order: int = 1) -> str:
        order = int(order)
        if order < 0 or order > 10:
            raise CoprocError("diff order must be in [0, 10]")
        if _sp is not None:  # pragma: no cover
            return str(_sp.diff(_sp.sympify(str(expr)), _sp.Symbol(var), order))
        p = _parse_poly(str(expr))
        for _ in range(order):
            p = p.diff(var)
        return p.to_str()

    @staticmethod
    def integ(expr: Any, var: str = "x", a: Any = None, b: Any = None) -> Any:
        if _sp is not None:  # pragma: no cover
            e = _sp.sympify(str(expr))
            v = _sp.Symbol(var)
            if a is not None and b is not None:
                return str(_sp.integrate(e, (v, _sp.sympify(str(a)), _sp.sympify(str(b)))))
            return str(_sp.integrate(e, v))
        if callable(expr):
            if a is None or b is None:
                raise CoprocError("Numerical m.integ(fn, a, b) requires bounds")
            # Composite Simpson's rule (n = 200)
            af, bf = float(a), float(b)
            n = 200
            h = (bf - af) / n
            s = float(expr(af)) + float(expr(bf))
            for i in range(1, n):
                s += (4.0 if i % 2 == 1 else 2.0) * float(expr(af + i * h))
            return s * h / 3.0
        p = _parse_poly(str(expr))
        antideriv = p.integ(var)
        if a is not None and b is not None:
            af = Fraction(a) if _is_exact_scalar(a) else Fraction(str(a))
            bf = Fraction(b) if _is_exact_scalar(b) else Fraction(str(b))
            return antideriv.eval_at({var: bf}) - antideriv.eval_at({var: af})
        return antideriv.to_str()

    # Linear algebra
    @staticmethod
    def mat(rows: Any) -> Any:
        r = _to_2d_list(rows)
        if _np is not None:
            return _np.asarray(r, dtype=float)
        return r

    @staticmethod
    def det(A: Any) -> Any:
        rows = _to_2d_list(A)
        if all(_is_exact_scalar(x) for r in rows for x in r):
            return _exact_det([[Fraction(x) for x in r] for r in rows])
        if _np is not None:
            return float(_np.linalg.det(_np.asarray(rows, dtype=float)))
        return float(_exact_det([[Fraction(str(x)) for x in r] for r in rows]))

    @staticmethod
    def inv(A: Any) -> Any:
        rows = _to_2d_list(A)
        if all(_is_exact_scalar(x) for r in rows for x in r):
            return _exact_inv([[Fraction(x) for x in r] for r in rows])
        if _np is not None:
            return _np.linalg.inv(_np.asarray(rows, dtype=float)).tolist()
        inv_f = _exact_inv([[Fraction(str(x)) for x in r] for r in rows])
        return [[float(x) for x in r] for r in inv_f]

    @staticmethod
    def eig(A: Any) -> Dict[str, Any]:
        rows = _to_2d_list(A)
        if _np is None:
            raise CoprocError("m.eig requires numpy")
        arr = _np.asarray(rows, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise CoprocError("m.eig requires a square 2D matrix")
        vals, vecs = _np.linalg.eig(arr)
        clean_vals = [float(v.real) if abs(v.imag) < 1e-12 else complex(v) for v in vals]
        clean_vecs = [
            [float(x.real) if abs(x.imag) < 1e-12 else complex(x) for x in row]
            for row in vecs.tolist()
        ]
        return {"values": clean_vals, "vectors": clean_vecs}

    @staticmethod
    def dot(u: Any, v: Any) -> Any:
        ul = _to_1d_list(u)
        vl = _to_1d_list(v)
        if len(ul) != len(vl):
            raise CoprocError(f"dot length mismatch: {len(ul)} vs {len(vl)}")
        if all(_is_exact_scalar(x) for x in ul) and all(_is_exact_scalar(x) for x in vl):
            total = Fraction(0)
            for a, b in zip(ul, vl):
                total += Fraction(a) * Fraction(b)
            return int(total) if total.denominator == 1 else total
        return float(sum(float(a) * float(b) for a, b in zip(ul, vl)))

    @staticmethod
    def norm(v: Any, p: Union[int, float] = 2) -> float:
        vl = _to_1d_list(v)
        if _np is not None:
            return float(_np.linalg.norm(_np.asarray(vl, dtype=float), ord=p))
        if p == 2:
            return math.sqrt(sum(float(x) ** 2 for x in vl))
        if p == 1:
            return sum(abs(float(x)) for x in vl)
        if p == float("inf"):
            return max(abs(float(x)) for x in vl) if vl else 0.0
        return sum(abs(float(x)) ** p for x in vl) ** (1.0 / p)

    # Elementary math
    @staticmethod
    def sqrt(x: Any) -> float:
        return math.sqrt(float(x))

    @staticmethod
    def log(x: Any, base: Optional[float] = None) -> float:
        return math.log(float(x)) if base is None else math.log(float(x), float(base))

    @staticmethod
    def log2(x: Any) -> float:
        return math.log2(float(x))

    @staticmethod
    def log10(x: Any) -> float:
        return math.log10(float(x))

    @staticmethod
    def exp(x: Any) -> float:
        return math.exp(float(x))

    @staticmethod
    def sin(x: Any) -> float:
        return math.sin(float(x))

    @staticmethod
    def cos(x: Any) -> float:
        return math.cos(float(x))

    @staticmethod
    def tan(x: Any) -> float:
        return math.tan(float(x))

    @staticmethod
    def floor(x: Any) -> int:
        return math.floor(float(x))

    @staticmethod
    def ceil(x: Any) -> int:
        return math.ceil(float(x))

    # Aggregations & statistics
    @staticmethod
    def sum(xs: Iterable[Any]) -> Any:
        items = list(xs)
        if not items:
            return 0
        res = items[0]
        for x in items[1:]:
            res = res + x
        return res

    @staticmethod
    def prod(xs: Iterable[Any]) -> Any:
        items = list(xs)
        if not items:
            return 1
        res = items[0]
        for x in items[1:]:
            res = res * x
        return res

    @staticmethod
    def stats(xs: Iterable[Any]) -> Dict[str, Any]:
        vals = [float(x) for x in xs]
        n = len(vals)
        if n == 0:
            raise CoprocError("m.stats requires non-empty input")
        mean = sum(vals) / n
        var = sum((x - mean) ** 2 for x in vals) / n
        std = math.sqrt(var)
        svals = sorted(vals)
        mid = n // 2
        med = svals[mid] if n % 2 == 1 else 0.5 * (svals[mid - 1] + svals[mid])
        return {
            "n": n,
            "mean": mean,
            "var": var,
            "std": std,
            "median": med,
            "min": svals[0],
            "max": svals[-1],
        }

    # Bit & base helpers
    @staticmethod
    def hex(n: int) -> str:
        return hex(int(n))

    @staticmethod
    def bin(n: int) -> str:
        return bin(int(n))

    @staticmethod
    def bits(n: int) -> Dict[str, Any]:
        iv = int(n)
        av = abs(iv)
        return {
            "bit_length": av.bit_length(),
            "popcount": av.bit_count(),
            "bin": bin(iv),
            "hex": hex(iv),
        }

    # Verification helper
    @staticmethod
    def verify(cond: Any, msg: str = "") -> str:
        if bool(cond):
            return "PASS"
        raise AssertionError(f"VERIFY FAILED: {msg}" if msg else "VERIFY FAILED")


M_HELPER_NAMES = frozenset(
    name for name in dir(MathNamespace) if not name.startswith("_")
)


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------

def _fmt_fraction(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def format_value(
    val: Any,
    max_chars: int = OBS_MAX_CHARS,
    is_assignment: bool = False,
) -> str:
    """Format a Python/Fraction/NumPy value cleanly for `=> <result>` output.

    When `is_assignment` is True and `val` is a long string or container
    (`len(formatted) > ASSIGN_ECHO_MAX_CHARS`, default 80), suppresses echoing
    the full blob and emits a compact `<type len=N>` summary instead.
    """
    s = _format_inner(val)
    if is_assignment and len(s) > ASSIGN_ECHO_MAX_CHARS:
        if isinstance(val, str):
            return f"<str len={len(val)}>"
        if isinstance(val, list):
            return f"<list len={len(val)}>"
        if isinstance(val, dict):
            return f"<dict len={len(val)}>"
        if isinstance(val, tuple):
            return f"<tuple len={len(val)}>"
        if isinstance(val, set):
            return f"<set len={len(val)}>"
        if _np is not None and isinstance(val, _np.ndarray):
            return f"<ndarray shape={val.shape}>"
    if len(s) > max_chars:
        return s[: max_chars - 3] + "..."
    return s


def _format_inner(val: Any) -> str:
    if val is None:
        return "None"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, Fraction):
        return _fmt_fraction(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        return f"{val:.10g}"
    if isinstance(val, complex):
        return f"{val.real:.6g}{val.imag:+.6g}j"
    if isinstance(val, str):
        return repr(val)
    if _np is not None and isinstance(val, _np.ndarray):
        return _format_inner(val.tolist())
    if isinstance(val, list):
        return "[" + ", ".join(_format_inner(x) for x in val) + "]"
    if isinstance(val, tuple):
        if len(val) == 1:
            return f"({_format_inner(val[0])},)"
        return "(" + ", ".join(_format_inner(x) for x in val) + ")"
    if isinstance(val, set):
        try:
            items = sorted(val)
        except TypeError:
            items = list(val)
        return "{" + ", ".join(_format_inner(x) for x in items) + "}" if items else "set()"
    if isinstance(val, dict):
        return "{" + ", ".join(f"{_format_inner(k)}: {_format_inner(v)}" for k, v in val.items()) + "}"
    return repr(val)


# ---------------------------------------------------------------------------
# AST-Sandboxed Thread-Safe Interpreter
# ---------------------------------------------------------------------------

_SAFE_METHODS: Dict[type, frozenset] = {
    list: frozenset({"append", "extend", "pop", "insert", "remove", "clear", "index", "count", "sort", "reverse", "copy"}),
    dict: frozenset({"get", "keys", "values", "items", "pop", "popitem", "setdefault", "update", "copy", "clear"}),
    set: frozenset({"add", "remove", "discard", "pop", "union", "intersection", "difference", "symmetric_difference", "issubset", "issuperset", "copy", "clear"}),
    tuple: frozenset({"index", "count"}),
    str: frozenset({"lower", "upper", "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "join", "replace", "startswith", "endswith", "find", "rfind", "partition", "rpartition", "count", "isdigit", "isalpha", "isalnum", "islower", "isupper", "isspace", "isnumeric", "title"}),
    Fraction: frozenset({"limit_denominator", "as_integer_ratio"}),
}
if _np is not None:
    _SAFE_METHODS[_np.ndarray] = frozenset({"tolist", "reshape", "transpose", "sum", "mean", "min", "max", "copy", "round"})

_SAFE_ATTRS: Dict[type, frozenset] = {
    Fraction: frozenset({"numerator", "denominator"}),
    complex: frozenset({"real", "imag", "conjugate"}),
}
if _np is not None:
    _SAFE_ATTRS[_np.ndarray] = frozenset({"shape", "ndim", "size", "T", "dtype"})


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, value: Any):
        self.value = value


def _safe_pow(a: Any, b: Any) -> Any:
    if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool) and not isinstance(b, bool):
        if b > 0 and abs(a) > 1:
            est_bits = b * abs(a).bit_length()
            if est_bits > MAX_POW_RESULT_BITS:
                raise SandboxViolation(f"Exponentiation result too large (~{est_bits} bits > {MAX_POW_RESULT_BITS})")
    if isinstance(a, Fraction) and isinstance(b, int) and abs(b) > 2000:
        raise SandboxViolation("Fraction exponent magnitude exceeds 2000")
    return a ** b


def _safe_mul(a: Any, b: Any) -> Any:
    if isinstance(a, (list, tuple, str)) and isinstance(b, int):
        if len(a) * b > MAX_CONTAINER_REP:
            raise SandboxViolation("Sequence repetition exceeds sandbox limit")
    if isinstance(b, (list, tuple, str)) and isinstance(a, int):
        if len(b) * a > MAX_CONTAINER_REP:
            raise SandboxViolation("Sequence repetition exceeds sandbox limit")
    return a * b


def _safe_lshift(a: Any, b: Any) -> Any:
    if isinstance(a, int) and isinstance(b, int):
        if b > MAX_POW_RESULT_BITS or (abs(a).bit_length() + max(b, 0)) > MAX_POW_RESULT_BITS:
            raise SandboxViolation("Bit shift exceeds sandbox limit")
    return a << b


_BINOPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: _safe_mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
    ast.MatMult: operator.matmul,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: _safe_lshift,
    ast.RShift: operator.rshift,
}

_UNARYOPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_CMPOPS: Dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def _safe_range(*args: int) -> range:
    r = range(*args)
    if len(r) > MAX_RANGE_LEN:
        raise SandboxViolation(f"range length {len(r)} exceeds limit {MAX_RANGE_LEN}")
    return r


def _safe_pow_builtin(a: Any, b: Any, mod: Any = None) -> Any:
    if mod is not None:
        return pow(int(a), int(b), int(mod))
    return _safe_pow(a, b)


_PROTECTED_NAMES: frozenset[str] = frozenset({"m", "kb", "sym"})
KB_HELPER_NAMES: frozenset[str] = (
    _kb_sym_mod.KB_HELPER_NAMES
    if _kb_sym_mod is not None
    else frozenset({"search", "get", "links"})
)
SYM_HELPER_NAMES: frozenset[str] = (
    _kb_sym_mod.SYM_HELPER_NAMES
    if _kb_sym_mod is not None
    else frozenset({"find", "sig", "callers", "imports"})
)
KB_OBS_MAX_CHARS = 420


def _validate_ast(tree: ast.AST) -> None:
    """Static AST security pass rejecting forbidden syntax before execution."""
    forbidden_nodes = (
        ast.Import,
        ast.ImportFrom,
        ast.NamedExpr,       # Reject `:=` (contradictory / unnecessary)
        ast.ClassDef,
        ast.AsyncFunctionDef,
        ast.AsyncFor,
        ast.AsyncWith,
        ast.With,
        ast.Global,
        ast.Nonlocal,
        ast.Yield,
        ast.YieldFrom,
        ast.Await,
    )
    for node in ast.walk(tree):
        if isinstance(node, forbidden_nodes):
            raise SandboxViolation(f"Forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxViolation(f"Forbidden dunder/private attribute: .{node.attr}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise SandboxViolation(f"Forbidden dunder identifier: {node.id}")
        if isinstance(node, ast.arg):
            if node.arg.startswith("__"):
                raise SandboxViolation(f"Forbidden dunder parameter: {node.arg}")
        if isinstance(node, ast.ExceptHandler):
            if node.name and (node.name in _PROTECTED_NAMES or node.name.startswith("__")):
                raise SandboxViolation(f"Forbidden exception target name: {node.name}")


class _UserFunction:
    def __init__(self, name: str, params: List[str], defaults: List[Any], body: List[ast.stmt], closure_env: Dict[str, Any]):
        self.name = name
        self.params = params
        self.defaults = defaults
        self.body = body
        self.closure_env = closure_env


class _UserLambda:
    def __init__(self, params: List[str], defaults: List[Any], body: ast.expr, closure_env: Dict[str, Any]):
        self.params = params
        self.defaults = defaults
        self.body = body
        self.closure_env = closure_env


_SAFE_EXCEPTION_TYPES: Tuple[type, ...] = (
    Exception,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    ZeroDivisionError,
    AssertionError,
    RuntimeError,
    ArithmeticError,
    LookupError,
    AttributeError,
    NameError,
    StopIteration,
    OverflowError,
    NotImplementedError,
)

_UNCATCHABLE_SANDBOX_EXCS = (
    CoprocError,
    _BreakSignal,
    _ContinueSignal,
    _ReturnSignal,
)


def _is_allowed_exc_spec(obj: Any) -> bool:
    if isinstance(obj, type):
        return issubclass(obj, Exception) and not issubclass(obj, CoprocError)
    if isinstance(obj, tuple) and len(obj) > 0:
        return all(_is_allowed_exc_spec(x) for x in obj)
    return False


class CoprocREPL:
    """Persistent, thread-safe, sandboxed `<c>` REPL session (`m.*`, `kb.*`, `sym.*`)."""

    def __init__(
        self,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_steps: int = DEFAULT_MAX_STEPS,
        kb: Optional[Any] = None,
        sym: Optional[Any] = None,
        kb_path: Optional[Union[str, Path]] = None,
        sym_root: Optional[Union[str, Path]] = None,
    ):
        self.timeout_s = float(timeout_s)
        self.max_steps = int(max_steps)
        self.m = MathNamespace()
        if kb is not None:
            self.kb = kb
        elif _kb_sym_mod is not None:
            self.kb = _kb_sym_mod.KBNamespace(source_path=kb_path)
        else:
            self.kb = None
        if sym is not None:
            self.sym = sym
        elif _kb_sym_mod is not None:
            self.sym = _kb_sym_mod.SymNamespace(repo_root=sym_root)
        else:
            self.sym = None
        self._print_buf: List[str] = []
        self._active_exc_stack: List[Exception] = []
        self.builtins: Dict[str, Any] = {
            "abs": abs,
            "all": all,
            "any": any,
            "bin": bin,
            "bool": bool,
            "chr": chr,
            "dict": dict,
            "divmod": divmod,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "hex": hex,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "oct": oct,
            "ord": ord,
            "pow": _safe_pow_builtin,
            "print": self._safe_print,
            "range": _safe_range,
            "reversed": reversed,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "True": True,
            "False": False,
            "None": None,
            "Fraction": Fraction,
            "m": self.m,
            **{exc_cls.__name__: exc_cls for exc_cls in _SAFE_EXCEPTION_TYPES},
        }
        if self.kb is not None:
            self.builtins["kb"] = self.kb
        if self.sym is not None:
            self.builtins["sym"] = self.sym
        self.env: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._steps = 0
        self._deadline = 0.0
        self._depth = 0

    @staticmethod
    def _sanitize_output_text(text: str, *, max_chars: Optional[int] = None) -> str:
        """Gate E2 output-boundary enforcement on REPL observations/prints/errors."""
        if _kb_sym_mod is not None:
            try:
                return _kb_sym_mod.sanitize_coproc_text(
                    text, max_chars=max_chars, escape_arrow=True
                )
            except Exception:
                return "[REDACTED_OUTPUT]"
        # Lightweight fallback if Gate E2 module unavailable
        s = text.replace("=>", "= >").replace("</c>", "[ESC_TAG:/c]").replace("<c>", "[ESC_TAG:c]")
        s = s.replace("<tool_call>", "[ESC_TAG:tool_call]").replace("</tool_call>", "[ESC_TAG:/tool_call]")
        s = s.replace("<|im_end|>", "[ESC_TAG:im_end]").replace("<|im_start|>", "[ESC_TAG:im_start]")
        if max_chars is not None and len(s) > max_chars:
            s = s[:max_chars]
        return s

    def _safe_print(self, *args: Any, sep: str = " ", end: str = "\n", file: Any = None, flush: bool = False) -> None:
        if file is not None:
            raise SandboxViolation("print() file argument is forbidden in sandbox")
        if not isinstance(sep, str) or not isinstance(end, str):
            raise TypeError("sep and end must be strings")
        text = sep.join(
            _fmt_fraction(a) if isinstance(a, Fraction) else str(a)
            for a in args
        ) + end
        # Cap buffer growth defensively
        cur_len = sum(len(x) for x in self._print_buf)
        if cur_len < OBS_MAX_CHARS * 4:
            self._print_buf.append(text)
        return None

    def _tick(self) -> None:
        self._steps += 1
        if self._steps > self.max_steps:
            raise StepLimitError(f"Exceeded step limit ({self.max_steps} ops)")
        if (self._steps & 255) == 0 and time.perf_counter() > self._deadline:
            raise CoprocTimeoutError(f"Statement exceeded {self.timeout_s:.2f}s timeout")

    def _lookup(self, name: str, local_env: Dict[str, Any]) -> Any:
        if name in local_env:
            return local_env[name]
        if name in self.env:
            return self.env[name]
        if name in self.builtins:
            return self.builtins[name]
        raise NameError(f"name '{name}' is not defined")

    def _assign(self, target: ast.AST, value: Any, local_env: Dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            if target.id in _PROTECTED_NAMES or target.id.startswith("__"):
                raise SandboxViolation(f"Cannot overwrite protected name '{target.id}'")
            local_env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            vals = list(value)
            if len(vals) != len(target.elts):
                raise ValueError(f"Expected {len(target.elts)} values to unpack, got {len(vals)}")
            for t, v in zip(target.elts, vals):
                self._assign(t, v, local_env)
            return
        if isinstance(target, ast.Subscript):
            obj = self._eval_expr(target.value, local_env)
            idx = self._eval_slice(target.slice, local_env)
            obj[idx] = value
            return
        raise SandboxViolation(f"Unsupported assignment target: {type(target).__name__}")

    def _eval_slice(self, node: ast.AST, local_env: Dict[str, Any]) -> Any:
        if isinstance(node, ast.Slice):
            lo = self._eval_expr(node.lower, local_env) if node.lower is not None else None
            hi = self._eval_expr(node.upper, local_env) if node.upper is not None else None
            st = self._eval_expr(node.step, local_env) if node.step is not None else None
            return slice(lo, hi, st)
        return self._eval_expr(node, local_env)

    def _call_user(self, fn: Union[_UserFunction, _UserLambda], args: List[Any], kwargs: Dict[str, Any]) -> Any:
        if self._depth >= MAX_RECURSION_DEPTH:
            raise CoprocError(f"Maximum recursion depth ({MAX_RECURSION_DEPTH}) exceeded")
        bound: Dict[str, Any] = dict(fn.closure_env)
        n_params = len(fn.params)
        n_def = len(fn.defaults)
        def_start = n_params - n_def
        for i, p in enumerate(fn.params):
            if i < len(args):
                bound[p] = args[i]
            elif p in kwargs:
                bound[p] = kwargs[p]
            elif i >= def_start:
                bound[p] = fn.defaults[i - def_start]
            else:
                raise TypeError(f"Missing required argument '{p}'")
        extra = set(kwargs.keys()) - set(fn.params)
        if extra:
            raise TypeError(f"Unexpected keyword argument(s): {sorted(extra)}")
        self._depth += 1
        try:
            if isinstance(fn, _UserLambda):
                return self._eval_expr(fn.body, bound)
            for stmt in fn.body:
                try:
                    self._exec_stmt(stmt, bound)
                except _ReturnSignal as ret:
                    return ret.value
            return None
        finally:
            self._depth -= 1

    def _wrap_callable(self, val: Any) -> Any:
        """Wrap user lambdas/functions so builtins like `sorted(..., key=...)` can call them."""
        if isinstance(val, (_UserFunction, _UserLambda)):
            def _bridge(*a: Any, **kw: Any) -> Any:
                return self._call_user(val, list(a), kw)
            return _bridge
        return val

    def _eval_comp_gens(
        self,
        generators: List[ast.comprehension],
        idx: int,
        local_env: Dict[str, Any],
        emit_fn: Callable[[Dict[str, Any]], None],
    ) -> None:
        if idx >= len(generators):
            emit_fn(local_env)
            return
        gen = generators[idx]
        iterable = self._eval_expr(gen.iter, local_env)
        for item in iterable:
            self._tick()
            sub = dict(local_env)
            self._assign(gen.target, item, sub)
            if all(bool(self._eval_expr(cond, sub)) for cond in gen.ifs):
                self._eval_comp_gens(generators, idx + 1, sub, emit_fn)

    def _eval_expr(self, node: ast.AST, local_env: Dict[str, Any]) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self._lookup(node.id, local_env)
        if isinstance(node, ast.List):
            return [self._eval_expr(e, local_env) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e, local_env) for e in node.elts)
        if isinstance(node, ast.Set):
            return {self._eval_expr(e, local_env) for e in node.elts}
        if isinstance(node, ast.Dict):
            return {
                self._eval_expr(k, local_env): self._eval_expr(v, local_env)
                for k, v in zip(node.keys, node.values)
                if k is not None
            }
        if isinstance(node, ast.JoinedStr):
            parts = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue):
                    fv = self._eval_expr(v.value, local_env)
                    spec = self._eval_expr(v.format_spec, local_env) if v.format_spec is not None else ""
                    parts.append(format(fv, spec) if spec else str(fv))
            return "".join(parts)
        if isinstance(node, ast.UnaryOp):
            op = _UNARYOPS.get(type(node.op))
            if op is None:
                raise SandboxViolation(f"Unsupported unary op: {type(node.op).__name__}")
            return op(self._eval_expr(node.operand, local_env))
        if isinstance(node, ast.BinOp):
            op = _BINOPS.get(type(node.op))
            if op is None:
                raise SandboxViolation(f"Unsupported binary op: {type(node.op).__name__}")
            l = self._eval_expr(node.left, local_env)
            r = self._eval_expr(node.right, local_env)
            return op(l, r)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                val = True
                for v in node.values:
                    val = self._eval_expr(v, local_env)
                    if not val:
                        return val
                return val
            if isinstance(node.op, ast.Or):
                val = False
                for v in node.values:
                    val = self._eval_expr(v, local_env)
                    if val:
                        return val
                return val
        if isinstance(node, ast.Compare):
            left = self._eval_expr(node.left, local_env)
            for op_node, comp_node in zip(node.ops, node.comparators):
                fn = _CMPOPS.get(type(op_node))
                if fn is None:
                    raise SandboxViolation(f"Unsupported comparison: {type(op_node).__name__}")
                right = self._eval_expr(comp_node, local_env)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            cond = self._eval_expr(node.test, local_env)
            return self._eval_expr(node.body if cond else node.orelse, local_env)
        if isinstance(node, ast.Subscript):
            obj = self._eval_expr(node.value, local_env)
            idx = self._eval_slice(node.slice, local_env)
            return obj[idx]
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxViolation(f"Forbidden attribute: .{node.attr}")
            obj = self._eval_expr(node.value, local_env)
            if isinstance(obj, MathNamespace):
                if node.attr not in M_HELPER_NAMES:
                    raise AttributeError(f"m has no helper '{node.attr}'")
                return getattr(obj, node.attr)
            if self.kb is not None and obj is self.kb:
                if node.attr not in KB_HELPER_NAMES:
                    raise AttributeError(f"kb has no helper '{node.attr}'")
                return getattr(obj, node.attr)
            if self.sym is not None and obj is self.sym:
                if node.attr not in SYM_HELPER_NAMES:
                    raise AttributeError(f"sym has no helper '{node.attr}'")
                return getattr(obj, node.attr)
            if isinstance(obj, Exception) and node.attr == "args":
                return obj.args
            t = type(obj)
            if node.attr in _SAFE_METHODS.get(t, frozenset()) or node.attr in _SAFE_ATTRS.get(t, frozenset()):
                return getattr(obj, node.attr)
            raise SandboxViolation(f"Disallowed attribute '{node.attr}' on type '{t.__name__}'")
        if isinstance(node, ast.Call):
            fn = self._eval_expr(node.func, local_env)
            args = []
            for a in node.args:
                if isinstance(a, ast.Starred):
                    args.extend(self._eval_expr(a.value, local_env))
                else:
                    args.append(self._eval_expr(a, local_env))
            kwargs = {}
            for kw in node.keywords:
                if kw.arg is None:
                    raise SandboxViolation("**kwargs unpacking not supported")
                kwargs[kw.arg] = self._eval_expr(kw.value, local_env)
            if isinstance(fn, (_UserFunction, _UserLambda)):
                return self._call_user(fn, args, kwargs)
            if callable(fn):
                wrapped_args = [self._wrap_callable(x) for x in args]
                wrapped_kwargs = {k: self._wrap_callable(v) for k, v in kwargs.items()}
                try:
                    return fn(*wrapped_args, **wrapped_kwargs)
                except PermissionError as exc:
                    raise SandboxViolation(str(exc)) from exc
                except Exception as exc:
                    if _kb_sym_mod is not None and isinstance(exc, _kb_sym_mod.SecurityViolationError):
                        raise SandboxViolation(str(exc)) from exc
                    raise
            raise TypeError(f"Object of type '{type(fn).__name__}' is not callable")
        if isinstance(node, ast.Lambda):
            params = [a.arg for a in node.args.args]
            defs = [self._eval_expr(d, local_env) for d in node.args.defaults]
            return _UserLambda(params, defs, node.body, dict(local_env))
        if isinstance(node, ast.ListComp):
            out: List[Any] = []
            self._eval_comp_gens(node.generators, 0, local_env, lambda env: out.append(self._eval_expr(node.elt, env)))
            return out
        if isinstance(node, ast.SetComp):
            out_s: set = set()
            self._eval_comp_gens(node.generators, 0, local_env, lambda env: out_s.add(self._eval_expr(node.elt, env)))
            return out_s
        if isinstance(node, ast.DictComp):
            out_d: Dict[Any, Any] = {}
            self._eval_comp_gens(
                node.generators,
                0,
                local_env,
                lambda env: out_d.__setitem__(self._eval_expr(node.key, env), self._eval_expr(node.value, env)),
            )
            return out_d
        if isinstance(node, ast.GeneratorExp):
            out_g: List[Any] = []
            self._eval_comp_gens(node.generators, 0, local_env, lambda env: out_g.append(self._eval_expr(node.elt, env)))
            return out_g
        raise SandboxViolation(f"Unsupported expression node: {type(node).__name__}")

    def _delete_target(self, target: ast.AST, local_env: Dict[str, Any]) -> None:
        if isinstance(target, ast.Subscript):
            obj = self._eval_expr(target.value, local_env)
            idx = self._eval_slice(target.slice, local_env)
            del obj[idx]
            return
        if isinstance(target, ast.Name):
            if target.id in _PROTECTED_NAMES or target.id.startswith("__"):
                raise SandboxViolation(f"Cannot delete protected name '{target.id}'")
            if target.id in local_env:
                del local_env[target.id]
                return
            raise NameError(f"name '{target.id}' is not defined")
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._delete_target(elt, local_env)
            return
        raise SandboxViolation(f"Unsupported delete target: {type(target).__name__}")

    def _exec_stmt(self, stmt: ast.stmt, local_env: Dict[str, Any]) -> Tuple[bool, Any, bool]:
        """Execute one statement. Returns `(has_observation, value, is_assignment)`."""
        self._tick()
        if isinstance(stmt, ast.Expr):
            val = self._eval_expr(stmt.value, local_env)
            return (val is not None), val, False
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, local_env)
            for tgt in stmt.targets:
                self._assign(tgt, val, local_env)
            return True, val, True
        if isinstance(stmt, ast.AugAssign):
            op = _BINOPS.get(type(stmt.op))
            if op is None:
                raise SandboxViolation(f"Unsupported augmented op: {type(stmt.op).__name__}")
            cur = self._eval_expr(stmt.target, local_env)
            rhs = self._eval_expr(stmt.value, local_env)
            new_val = op(cur, rhs)
            self._assign(stmt.target, new_val, local_env)
            return True, new_val, True
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, local_env)
                self._assign(stmt.target, val, local_env)
                return True, val, True
            return False, None, False
        if isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                self._delete_target(tgt, local_env)
            return False, None, False
        if isinstance(stmt, ast.Assert):
            cond = self._eval_expr(stmt.test, local_env)
            if not cond:
                msg = self._eval_expr(stmt.msg, local_env) if stmt.msg is not None else "Assertion failed"
                raise AssertionError(str(msg))
            return True, "OK", False
        if isinstance(stmt, ast.Raise):
            if stmt.exc is None:
                if self._active_exc_stack:
                    raise self._active_exc_stack[-1]
                raise RuntimeError("No active exception to reraise")
            exc_obj = self._eval_expr(stmt.exc, local_env)
            if isinstance(exc_obj, type) and issubclass(exc_obj, Exception) and not issubclass(exc_obj, CoprocError):
                exc_obj = exc_obj()
            if isinstance(exc_obj, Exception) and not isinstance(exc_obj, CoprocError):
                raise exc_obj
            raise SandboxViolation("raise target must be a standard Exception")
        if isinstance(stmt, ast.Try):
            sandbox_abort = False
            try:
                try:
                    for s in stmt.body:
                        self._exec_stmt(s, local_env)
                except _UNCATCHABLE_SANDBOX_EXCS as abort_exc:
                    if isinstance(abort_exc, CoprocError):
                        sandbox_abort = True
                    raise
                except Exception as exc:
                    handled = False
                    for handler in stmt.handlers:
                        if handler.type is None:
                            matched = True
                        else:
                            exc_spec = self._eval_expr(handler.type, local_env)
                            if not _is_allowed_exc_spec(exc_spec):
                                raise SandboxViolation("Disallowed exception type in except clause")
                            matched = isinstance(exc, exc_spec)
                        if matched:
                            handled = True
                            prev_had = False
                            prev_val = None
                            if handler.name:
                                if handler.name in _PROTECTED_NAMES or handler.name.startswith("__"):
                                    raise SandboxViolation(f"Forbidden exception target name: {handler.name}")
                                prev_had = handler.name in local_env
                                prev_val = local_env.get(handler.name)
                                local_env[handler.name] = exc
                            self._active_exc_stack.append(exc)
                            try:
                                for s in handler.body:
                                    self._exec_stmt(s, local_env)
                            except CoprocError:
                                sandbox_abort = True
                                raise
                            finally:
                                self._active_exc_stack.pop()
                                if handler.name:
                                    if prev_had:
                                        local_env[handler.name] = prev_val
                                    else:
                                        local_env.pop(handler.name, None)
                            break
                    if not handled:
                        raise
                else:
                    for s in stmt.orelse:
                        self._exec_stmt(s, local_env)
            finally:
                if not sandbox_abort and stmt.finalbody:
                    for s in stmt.finalbody:
                        self._exec_stmt(s, local_env)
            return False, None, False
        if isinstance(stmt, ast.Pass):
            return False, None, False
        if isinstance(stmt, ast.Break):
            raise _BreakSignal()
        if isinstance(stmt, ast.Continue):
            raise _ContinueSignal()
        if isinstance(stmt, ast.Return):
            val = self._eval_expr(stmt.value, local_env) if stmt.value is not None else None
            raise _ReturnSignal(val)
        if isinstance(stmt, ast.If):
            branch = stmt.body if bool(self._eval_expr(stmt.test, local_env)) else stmt.orelse
            for s in branch:
                self._exec_stmt(s, local_env)
            return False, None, False
        if isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter, local_env)
            for item in iterable:
                self._tick()
                self._assign(stmt.target, item, local_env)
                try:
                    for s in stmt.body:
                        self._exec_stmt(s, local_env)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
            else:
                for s in stmt.orelse:
                    self._exec_stmt(s, local_env)
            return False, None, False
        if isinstance(stmt, ast.While):
            while bool(self._eval_expr(stmt.test, local_env)):
                self._tick()
                try:
                    for s in stmt.body:
                        self._exec_stmt(s, local_env)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
            else:
                for s in stmt.orelse:
                    self._exec_stmt(s, local_env)
            return False, None, False
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name in _PROTECTED_NAMES or stmt.name.startswith("__"):
                raise SandboxViolation(f"Forbidden function name: {stmt.name}")
            params = [a.arg for a in stmt.args.args]
            defs = [self._eval_expr(d, local_env) for d in stmt.args.defaults]
            fn = _UserFunction(stmt.name, params, defs, stmt.body, local_env)
            local_env[stmt.name] = fn
            return False, None, False
        raise SandboxViolation(f"Unsupported statement node: {type(stmt).__name__}")

    def eval_block(self, raw_block: str, *, deadline_override: Optional[float] = None) -> "BlockExecResult":
        """Strip any fabricated `=>` lines, execute statements live, and splice `=> <result>`."""
        with self._lock:
            return self._eval_block_locked(raw_block, deadline_override=deadline_override)

    def _eval_block_locked(
        self, raw_block: str, *, deadline_override: Optional[float] = None
    ) -> "BlockExecResult":
        t0 = time.perf_counter()
        # Strip any pre-existing `=> ...` observation lines so outputs are 100% live-computed
        raw_lines = raw_block.splitlines()
        cleaned_lines = [
            ln for ln in raw_lines if not re.match(r"^\s*=>", ln)
        ]
        # Trim leading/trailing blank lines
        while cleaned_lines and not cleaned_lines[0].strip():
            cleaned_lines.pop(0)
        while cleaned_lines and not cleaned_lines[-1].strip():
            cleaned_lines.pop()

        source = "\n".join(cleaned_lines)
        if not source.strip():
            return BlockExecResult(
                ok=True,
                rendered="",
                statements=0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                observations=[],
                errors=[],
            )

        try:
            tree = ast.parse(source, mode="exec")
            _validate_ast(tree)
        except Exception as e:
            err_msg = self._sanitize_output_text(f"{type(e).__name__}: {e}", max_chars=300)
            rendered = source + f"\n=> ERROR: {err_msg}"
            return BlockExecResult(
                ok=False,
                rendered=rendered,
                statements=0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                observations=[],
                errors=[err_msg],
            )

        out_lines: List[str] = []
        observations: List[str] = []
        errors: List[str] = []
        src_lines = source.splitlines()

        # Block-wide cumulative deadline (prevents N-statement timeout bypass)
        block_deadline = time.perf_counter() + self.timeout_s
        if deadline_override is not None:
            block_deadline = min(block_deadline, deadline_override)
        self._deadline = block_deadline

        prev_end_ln = -1
        for stmt in tree.body:
            start_ln = stmt.lineno - 1
            end_ln = (stmt.end_lineno or stmt.lineno)
            if start_ln < prev_end_ln or stmt.col_offset > 0:
                stmt_src = [ast.unparse(stmt)]
            else:
                stmt_src = src_lines[start_ln:end_ln]
                prev_end_ln = end_ln
            out_lines.extend(stmt_src)

            self._steps = 0
            self._depth = 0
            self._print_buf = []
            self._active_exc_stack = []
            try:
                if time.perf_counter() > self._deadline:
                    raise CoprocTimeoutError(f"Statement exceeded {self.timeout_s:.2f}s timeout")
                has_obs, val, is_assign = self._exec_stmt(stmt, self.env)
                if self._print_buf:
                    printed = "".join(self._print_buf).rstrip("\n")
                    if len(printed) > OBS_MAX_CHARS:
                        printed = printed[: OBS_MAX_CHARS - 3] + "..."
                    printed = self._sanitize_output_text(printed, max_chars=OBS_MAX_CHARS)
                    for pl in (printed.splitlines() if printed else [""]):
                        out_lines.append(f"=> {pl}")
                    observations.append(printed)
                if has_obs:
                    obs_cap = OBS_MAX_CHARS
                    if (
                        isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Call)
                        and isinstance(stmt.value.func, ast.Attribute)
                        and isinstance(stmt.value.func.value, ast.Name)
                        and stmt.value.func.value.id in ("kb", "sym")
                    ):
                        obs_cap = KB_OBS_MAX_CHARS
                    fmt = format_value(val, max_chars=obs_cap, is_assignment=is_assign)
                    fmt = self._sanitize_output_text(fmt, max_chars=obs_cap)
                    out_lines.append(f"=> {fmt}")
                    observations.append(fmt)
            except Exception as e:
                if self._print_buf:
                    printed = "".join(self._print_buf).rstrip("\n")
                    if len(printed) > OBS_MAX_CHARS:
                        printed = printed[: OBS_MAX_CHARS - 3] + "..."
                    printed = self._sanitize_output_text(printed, max_chars=OBS_MAX_CHARS)
                    for pl in (printed.splitlines() if printed else [""]):
                        out_lines.append(f"=> {pl}")
                    observations.append(printed)
                err_msg = self._sanitize_output_text(f"{type(e).__name__}: {e}", max_chars=300)
                out_lines.append(f"=> ERROR: {err_msg}")
                errors.append(err_msg)
                break  # Stop executing subsequent statements in a broken block

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return BlockExecResult(
            ok=(len(errors) == 0),
            rendered="\n".join(out_lines),
            statements=len(tree.body),
            elapsed_ms=elapsed_ms,
            observations=observations,
            errors=errors,
        )


@dataclass
class BlockExecResult:
    ok: bool
    rendered: str
    statements: int
    elapsed_ms: float
    observations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class TraceSpliceResult:
    spliced_think: str
    total_blocks: int
    ok_blocks: int
    failed_blocks: int
    total_statements: int
    total_elapsed_ms: float
    block_results: List[Dict[str, Any]] = field(default_factory=list)
    stripped_fabricated_obs_lines: int = 0


_C_BLOCK_RE = re.compile(r"<c>(.*?)</c>", flags=re.DOTALL)


def execute_and_splice_think(
    think_text: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_steps: int = DEFAULT_MAX_STEPS,
    kb: Optional[Any] = None,
    sym: Optional[Any] = None,
    kb_path: Optional[Union[str, Path]] = None,
    sym_root: Optional[Union[str, Path]] = None,
) -> TraceSpliceResult:
    """Execute every `<c>...</c>` block in `think_text` sequentially in one persistent session.

    Any pre-existing `=> ...` lines inside `<c>...</c>` are stripped and replaced
    with authentic live execution outputs from `CoprocREPL`.
    """
    if not think_text:
        return TraceSpliceResult(
            spliced_think="",
            total_blocks=0,
            ok_blocks=0,
            failed_blocks=0,
            total_statements=0,
            total_elapsed_ms=0.0,
        )

    repl = CoprocREPL(
        timeout_s=timeout_s,
        max_steps=max_steps,
        kb=kb,
        sym=sym,
        kb_path=kb_path,
        sym_root=sym_root,
    )
    block_results: List[Dict[str, Any]] = []
    ok_blocks = 0
    failed_blocks = 0
    total_statements = 0
    total_ms = 0.0
    stripped_obs = 0

    trace_deadline = time.perf_counter() + float(timeout_s)

    def _replace(match: re.Match) -> str:
        nonlocal ok_blocks, failed_blocks, total_statements, total_ms, stripped_obs
        raw_inner = match.group(1)
        stripped_obs += sum(1 for ln in raw_inner.splitlines() if re.match(r"^\s*=>", ln))
        res = repl.eval_block(raw_inner, deadline_override=trace_deadline)
        if res.ok:
            ok_blocks += 1
        else:
            failed_blocks += 1
        total_statements += res.statements
        total_ms += res.elapsed_ms
        block_results.append({
            "ok": res.ok,
            "statements": res.statements,
            "elapsed_ms": res.elapsed_ms,
            "observations": res.observations,
            "errors": res.errors,
            "rendered": res.rendered,
        })
        if not res.rendered:
            return "<c>\n</c>"
        return f"<c>\n{res.rendered}\n</c>"

    spliced = _C_BLOCK_RE.sub(_replace, think_text)
    return TraceSpliceResult(
        spliced_think=spliced,
        total_blocks=ok_blocks + failed_blocks,
        ok_blocks=ok_blocks,
        failed_blocks=failed_blocks,
        total_statements=total_statements,
        total_elapsed_ms=round(total_ms, 3),
        block_results=block_results,
        stripped_fabricated_obs_lines=stripped_obs,
    )


# ---------------------------------------------------------------------------
# Syntax-Leakage Checker for Final Answers (True Python Unbound-AST Analysis)
# ---------------------------------------------------------------------------

_M_HELPER_PATTERN = re.compile(
    r"\bm\.(" + "|".join(sorted(M_HELPER_NAMES)) + r")\b"
)
_KB_HELPER_PATTERN = re.compile(
    r"\bkb\.(" + "|".join(sorted(KB_HELPER_NAMES)) + r")\b"
)
_SYM_HELPER_PATTERN = re.compile(
    r"\bsym\.(" + "|".join(sorted(SYM_HELPER_NAMES)) + r")\b"
)
_OBS_LINE_PATTERN = re.compile(r"(?m)^\s*=>\s*\S")
_FENCED_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*(`{3,}|~{3,})([^\r\n`~]*)\r?\n(.*?)^[ \t]*\1[ \t]*$",
    flags=re.DOTALL,
)
_COPROC_NS_NAMES = frozenset({"m", "kb", "sym"})


def _collect_target_names(target: ast.AST, out: Set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _collect_pattern_names(pattern: ast.AST, out: Set[str]) -> None:
    """Collect names bound by Python 3.10+ match/case patterns."""
    name = getattr(pattern, "name", None)
    if isinstance(name, str):
        out.add(name)
    rest = getattr(pattern, "rest", None)
    if isinstance(rest, str):
        out.add(rest)
    for child in ast.iter_child_nodes(pattern):
        _collect_pattern_names(child, out)


def _collect_scope_bindings(
    stmts: Sequence[ast.stmt], *, track_deletes: bool = False
) -> Tuple[Set[str], Set[str]]:
    """Collect `(assigned_names, declared_global_or_nonlocal)` within the immediate scope only.

    Does NOT descend into nested `FunctionDef`, `AsyncFunctionDef`, `ClassDef`, or
    `Lambda` bodies (matching Python's lexical scoping rules), and does NOT count
    annotation-only `AnnAssign` (`x: int` with `value is None`) as a binding.
    """
    bound: Set[str] = set()
    declared_outer: Set[str] = set()

    def _scan_expr_walrus(node: Optional[ast.AST]) -> None:
        if node is None:
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.NamedExpr):
            _collect_target_names(node.target, bound)
        for child in ast.iter_child_nodes(node):
            _scan_expr_walrus(child)

    def _scan_stmts(seq: Sequence[ast.stmt]) -> None:
        for stmt in seq:
            if isinstance(stmt, (ast.Global, ast.Nonlocal)):
                declared_outer.update(stmt.names)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        bound.add(alias.asname or alias.name)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                _scan_expr_walrus(stmt.value)
                for t in stmt.targets:
                    _collect_target_names(t, bound)
            elif isinstance(stmt, ast.AnnAssign):
                _scan_expr_walrus(stmt.annotation)
                if stmt.value is not None:
                    _scan_expr_walrus(stmt.value)
                    _collect_target_names(stmt.target, bound)
            elif isinstance(stmt, ast.AugAssign):
                _scan_expr_walrus(stmt.value)
                _collect_target_names(stmt.target, bound)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr_walrus(stmt.iter)
                _collect_target_names(stmt.target, bound)
                _scan_stmts(stmt.body)
                _scan_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_expr_walrus(item.context_expr)
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, bound)
                _scan_stmts(stmt.body)
            elif isinstance(stmt, ast.If):
                _scan_expr_walrus(stmt.test)
                _scan_stmts(stmt.body)
                _scan_stmts(stmt.orelse)
            elif isinstance(stmt, ast.While):
                _scan_expr_walrus(stmt.test)
                _scan_stmts(stmt.body)
                _scan_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _scan_stmts(stmt.body)
                for h in stmt.handlers:
                    if h.name:
                        bound.add(h.name)
                    _scan_stmts(h.body)
                _scan_stmts(stmt.orelse)
                _scan_stmts(stmt.finalbody)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):  # pragma: no branch
                _scan_expr_walrus(stmt.subject)
                for case in stmt.cases:
                    _collect_pattern_names(case.pattern, bound)
                    _scan_expr_walrus(case.guard)
                    _scan_stmts(case.body)
            elif isinstance(stmt, ast.Delete):
                if track_deletes:
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            bound.discard(t.id)
            else:
                for child in ast.iter_child_nodes(stmt):
                    _scan_expr_walrus(child)

    _scan_stmts(stmts)
    return bound, declared_outer


def _extract_prompt_defined_symbols(user_prompt: str) -> Set[str]:
    """Extract ONLY top-level module bindings explicitly defined in `user_prompt`.

    Deliberately excludes inner function parameters (`def f(m):`) and prose math
    equations (`m = 12`, `kb == 1`) so they NEVER suppress leak checks globally.
    """
    if not user_prompt:
        return set()
    defined: Set[str] = set()
    for _, lang_raw, body in _FENCED_BLOCK_RE.findall(user_prompt):
        lang = lang_raw.strip().lower()
        if lang in ("", "python", "py", "python3"):
            try:
                tree = ast.parse(textwrap.dedent(body))
                top_bound, _ = _collect_scope_bindings(tree.body, track_deletes=True)
                defined |= (top_bound & _COPROC_NS_NAMES)
            except SyntaxError:
                pass
    # Only allow unambiguous explicit Python import bindings mentioned inline in prompt.
    for m_imp in re.finditer(r"\bimport\s+[A-Za-z0-9_.]+\s+as\s+(m|kb|sym)\b", user_prompt):
        defined.add(m_imp.group(1))
    for m_from in re.finditer(r"\bfrom\s+[A-Za-z0-9_.]+\s+import\s+(m|kb|sym)\b", user_prompt):
        defined.add(m_from.group(1))
    return defined


def _find_unbound_coproc_attrs(
    tree: ast.Module, prebound: Optional[Set[str]] = None
) -> Dict[str, Set[str]]:
    """Scope-aware Python AST analysis flagging `m.*`, `kb.*`, `sym.*` ONLY when unbound."""
    leaks: Dict[str, Set[str]] = {"m": set(), "kb": set(), "sym": set()}
    base_prebound: Set[str] = set(prebound or ())
    mod_surviving, _ = _collect_scope_bindings(tree.body, track_deletes=True)
    module_deferred = base_prebound | mod_surviving

    def _visit_pattern_exprs(
        pattern: ast.AST, bound: Set[str], deferred_bound: Set[str], enclosing_bound: Set[str]
    ) -> None:
        """Visit runtime-evaluated expressions inside Python 3.10+ match patterns."""
        if isinstance(pattern, ast.expr):
            _visit_expr(pattern, bound, deferred_bound, enclosing_bound)
            return
        for child in ast.iter_child_nodes(pattern):
            _visit_pattern_exprs(child, bound, deferred_bound, enclosing_bound)

    def _visit_expr(
        node: Optional[ast.AST],
        bound: Set[str],
        deferred_bound: Set[str],
        enclosing_bound: Set[str],
    ) -> None:
        if node is None:
            return
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in _COPROC_NS_NAMES:
                ns = node.value.id
                if ns not in bound:
                    leaks[ns].add(f"{ns}.{node.attr}")
            else:
                _visit_expr(node.value, bound, deferred_bound, enclosing_bound)
            return
        if isinstance(node, ast.NamedExpr):
            _visit_expr(node.value, bound, deferred_bound, enclosing_bound)
            _collect_target_names(node.target, bound)
            # Per PEP 572, walrus inside comprehensions binds in enclosing function/module scope!
            _collect_target_names(node.target, enclosing_bound)
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _visit_expr(d, bound, deferred_bound, enclosing_bound)
            for d in node.args.kw_defaults:
                _visit_expr(d, bound, deferred_bound, enclosing_bound)
            lam_bound = set(bound) | set(deferred_bound)
            for a in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                lam_bound.add(a.arg)
            if node.args.vararg:
                lam_bound.add(node.args.vararg.arg)
            if node.args.kwarg:
                lam_bound.add(node.args.kwarg.arg)
            _visit_expr(node.body, lam_bound, deferred_bound, lam_bound)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_bound = set(bound)
            for i, gen in enumerate(node.generators):
                _visit_expr(gen.iter, bound if i == 0 else comp_bound, deferred_bound, enclosing_bound)
                _collect_target_names(gen.target, comp_bound)
                for cond in gen.ifs:
                    _visit_expr(cond, comp_bound, deferred_bound, enclosing_bound)
            if isinstance(node, ast.DictComp):
                _visit_expr(node.key, comp_bound, deferred_bound, enclosing_bound)
                _visit_expr(node.value, comp_bound, deferred_bound, enclosing_bound)
            else:
                _visit_expr(node.elt, comp_bound, deferred_bound, enclosing_bound)
            return
        for child in ast.iter_child_nodes(node):
            _visit_expr(child, bound, deferred_bound, enclosing_bound)

    def _visit_stmts(
        stmts: Sequence[ast.stmt],
        bound: Set[str],
        deferred_bound: Set[str],
        closure_outer_bound: Optional[Set[str]] = None,
    ) -> None:
        # `closure_outer_bound` is used for ClassDef bodies: class-body assignments
        # are visible to subsequent class-body statements (`bound`), but NOT to nested
        # methods/lambdas (which close over `closure_outer_bound` instead!).
        for stmt in stmts:
            fn_outer = closure_outer_bound if closure_outer_bound is not None else bound
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        bound.add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Assign):
                _visit_expr(stmt.value, bound, deferred_bound, bound)
                for t in stmt.targets:
                    if not isinstance(t, ast.Name):
                        _visit_expr(t, bound, deferred_bound, bound)
                    _collect_target_names(t, bound)
            elif isinstance(stmt, ast.AnnAssign):
                _visit_expr(stmt.annotation, bound, deferred_bound, bound)
                if stmt.value is not None:
                    _visit_expr(stmt.value, bound, deferred_bound, bound)
                    _collect_target_names(stmt.target, bound)
                # Note: annotation-only `kb: int` does NOT bind `kb`!
            elif isinstance(stmt, ast.AugAssign):
                _visit_expr(stmt.target, bound, deferred_bound, bound)
                _visit_expr(stmt.value, bound, deferred_bound, bound)
                _collect_target_names(stmt.target, bound)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in stmt.decorator_list:
                    _visit_expr(dec, bound, deferred_bound, bound)
                for d in stmt.args.defaults:
                    _visit_expr(d, bound, deferred_bound, bound)
                for d in stmt.args.kw_defaults:
                    _visit_expr(d, bound, deferred_bound, bound)
                # Visit runtime-evaluated parameter & return annotations in enclosing scope!
                for a in (
                    list(stmt.args.posonlyargs)
                    + list(stmt.args.args)
                    + list(stmt.args.kwonlyargs)
                ):
                    _visit_expr(a.annotation, bound, deferred_bound, bound)
                if stmt.args.vararg:
                    _visit_expr(stmt.args.vararg.annotation, bound, deferred_bound, bound)
                if stmt.args.kwarg:
                    _visit_expr(stmt.args.kwarg.annotation, bound, deferred_bound, bound)
                _visit_expr(stmt.returns, bound, deferred_bound, bound)
                for tp in getattr(stmt, "type_params", ()):
                    _visit_expr(getattr(tp, "bound", None), bound, deferred_bound, bound)
                bound.add(stmt.name)

                # Python function scoping:
                # 1. Methods inside a class do NOT inherit class-body locals (`fn_outer`).
                # 2. Names assigned locally in `stmt.body` (unless declared global/nonlocal)
                #    shadow outer bindings and are UNBOUND until assigned (UnboundLocalError)!
                local_assigned, declared_outer = _collect_scope_bindings(
                    stmt.body, track_deletes=False
                )
                local_surviving, _ = _collect_scope_bindings(
                    stmt.body, track_deletes=True
                )
                shadowed = local_assigned - declared_outer

                fn_bound = (set(fn_outer) | set(deferred_bound)) - shadowed
                for a in (
                    list(stmt.args.posonlyargs)
                    + list(stmt.args.args)
                    + list(stmt.args.kwonlyargs)
                ):
                    fn_bound.add(a.arg)
                if stmt.args.vararg:
                    fn_bound.add(stmt.args.vararg.arg)
                if stmt.args.kwarg:
                    fn_bound.add(stmt.args.kwarg.arg)

                # Nested closures inside this function see surviving bindings of this function.
                nested_deferred = (set(fn_outer) | set(deferred_bound) | local_surviving)
                _visit_stmts(stmt.body, fn_bound, nested_deferred, closure_outer_bound=None)
            elif isinstance(stmt, ast.ClassDef):
                for dec in stmt.decorator_list:
                    _visit_expr(dec, bound, deferred_bound, bound)
                for base in stmt.bases:
                    _visit_expr(base, bound, deferred_bound, bound)
                for kw in stmt.keywords:
                    _visit_expr(kw.value, bound, deferred_bound, bound)
                for tp in getattr(stmt, "type_params", ()):
                    _visit_expr(getattr(tp, "bound", None), bound, deferred_bound, bound)
                bound.add(stmt.name)
                cls_bound = set(bound)
                # Class-body statements see `cls_bound`, while methods close over `fn_outer`!
                _visit_stmts(stmt.body, cls_bound, deferred_bound, closure_outer_bound=set(fn_outer))
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _visit_expr(stmt.iter, bound, deferred_bound, bound)
                _collect_target_names(stmt.target, bound)
                _visit_stmts(stmt.body, bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                _visit_stmts(stmt.orelse, bound, deferred_bound, closure_outer_bound=closure_outer_bound)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _visit_expr(item.context_expr, bound, deferred_bound, bound)
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, bound)
                _visit_stmts(stmt.body, bound, deferred_bound, closure_outer_bound=closure_outer_bound)
            elif isinstance(stmt, ast.If):
                _visit_expr(stmt.test, bound, deferred_bound, bound)
                body_bound = set(bound)
                else_bound = set(bound)
                _visit_stmts(stmt.body, body_bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                _visit_stmts(stmt.orelse, else_bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                bound |= body_bound | else_bound
            elif isinstance(stmt, ast.While):
                _visit_expr(stmt.test, bound, deferred_bound, bound)
                _visit_stmts(stmt.body, bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                _visit_stmts(stmt.orelse, bound, deferred_bound, closure_outer_bound=closure_outer_bound)
            elif isinstance(stmt, ast.Try):
                pre_try = set(bound)
                body_bound = set(bound)
                _visit_stmts(stmt.body, body_bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                merged = set(body_bound)
                for h in stmt.handlers:
                    if h.type is not None:
                        _visit_expr(h.type, pre_try, deferred_bound, bound)
                    h_bound = set(pre_try)
                    if h.name:
                        h_bound.add(h.name)
                    _visit_stmts(h.body, h_bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                    merged |= h_bound - ({h.name} if h.name else set())
                else_bound = set(body_bound)
                _visit_stmts(stmt.orelse, else_bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                merged |= else_bound
                bound |= merged
                _visit_stmts(stmt.finalbody, bound, deferred_bound, closure_outer_bound=closure_outer_bound)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):  # pragma: no branch
                _visit_expr(stmt.subject, bound, deferred_bound, bound)
                for case in stmt.cases:
                    _visit_pattern_exprs(case.pattern, bound, deferred_bound, bound)
                    case_bound = set(bound)
                    _collect_pattern_names(case.pattern, case_bound)
                    _visit_expr(case.guard, case_bound, deferred_bound, case_bound)
                    _visit_stmts(case.body, case_bound, deferred_bound, closure_outer_bound=closure_outer_bound)
                    bound |= case_bound
            elif isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        bound.discard(t.id)
                    else:
                        _visit_expr(t, bound, deferred_bound, bound)
            else:
                for child in ast.iter_child_nodes(stmt):
                    _visit_expr(child, bound, deferred_bound, bound)

    _visit_stmts(tree.body, set(base_prebound), module_deferred)
    return leaks


def _analyze_python_snippet(
    code: str, prebound: Set[str]
) -> Tuple[bool, Dict[str, Set[str]]]:
    """Dedent & parse Python code (stripping stray `=>` lines on SyntaxError) and find unbound leaks."""
    dedented = textwrap.dedent(code)
    try:
        tree = ast.parse(dedented, mode="exec")
    except SyntaxError:
        stripped = "\n".join(
            ln for ln in dedented.splitlines() if not re.match(r"^\s*=>", ln)
        )
        try:
            tree = ast.parse(stripped, mode="exec")
        except SyntaxError:
            return False, {"m": set(), "kb": set(), "sym": set()}
    return True, _find_unbound_coproc_attrs(tree, prebound=prebound)


def check_syntax_leakage(final_answer: str, user_prompt: str = "") -> Dict[str, Any]:
    """Verify ZERO `<c>`, `</c>`, `<obs>`, `=>`, or unbound `m.*`/`kb.*`/`sym.*` leaks.

    Uses true Python unbound-AST scope analysis on Python code blocks (and raw Python
    snippets) so bound local/imported names such as `m = re.match(...); m.group(0)`
    or `import my_kb as kb; kb.search('x')` produce ZERO false positives, while
    unbound `m.*`, `kb.*`, and `sym.*` calls are deterministically caught.
    """
    text = final_answer or ""
    leaks: List[str] = []
    prebound = _extract_prompt_defined_symbols(user_prompt)

    if re.search(r"</?c\b[^>]*>", text):
        leaks.append("tag:<c> or </c>")
    if re.search(r"</?obs\b[^>]*>", text):
        leaks.append("tag:<obs> or </obs>")

    obs_hits = _OBS_LINE_PATTERN.findall(text)
    if obs_hits:
        leaks.append(f"repl_arrow_lines:{len(obs_hits)}")

    ns_leaks: Dict[str, Set[str]] = {"m": set(), "kb": set(), "sym": set()}
    fenced_matches = list(_FENCED_BLOCK_RE.finditer(text))
    _FALLBACK_TEXT_LANGS = frozenset({"", "python", "py", "python3", "text", "txt", "plaintext", "repl", "console", "markdown", "md"})

    if fenced_matches:
        non_code_parts: List[str] = []
        last_end = 0
        for fm in fenced_matches:
            non_code_parts.append(text[last_end : fm.start()])
            last_end = fm.end()
            lang = fm.group(2).strip().split()[0].lower() if fm.group(2).strip() else ""
            code_body = fm.group(3)
            if lang in ("python", "py", "python3", ""):
                parsed, found = _analyze_python_snippet(code_body, prebound)
                if parsed:
                    for ns in ("m", "kb", "sym"):
                        ns_leaks[ns] |= found[ns]
                else:
                    # Fail-closed on unparseable Python or untagged blocks!
                    for ns, pat in (
                        ("m", _M_HELPER_PATTERN),
                        ("kb", _KB_HELPER_PATTERN),
                        ("sym", _SYM_HELPER_PATTERN),
                    ):
                        if ns not in prebound:
                            ns_leaks[ns].update(m.group(0) for m in pat.finditer(code_body))
            elif lang in _FALLBACK_TEXT_LANGS:
                # Scan text/repl/markdown fences instead of silently dropping them.
                for ns, pat in (
                    ("m", _M_HELPER_PATTERN),
                    ("kb", _KB_HELPER_PATTERN),
                    ("sym", _SYM_HELPER_PATTERN),
                ):
                    if ns not in prebound:
                        ns_leaks[ns].update(m.group(0) for m in pat.finditer(code_body))
        non_code_parts.append(text[last_end:])
        prose_text = "\n".join(non_code_parts)
    else:
        parsed, found = _analyze_python_snippet(text, prebound)
        if parsed:
            for ns in ("m", "kb", "sym"):
                ns_leaks[ns] |= found[ns]
            prose_text = ""
        else:
            prose_text = text

    if prose_text:
        for ns, pat in (
            ("m", _M_HELPER_PATTERN),
            ("kb", _KB_HELPER_PATTERN),
            ("sym", _SYM_HELPER_PATTERN),
        ):
            if ns not in prebound:
                ns_leaks[ns].update(m.group(0) for m in pat.finditer(prose_text))

    for ns in ("m", "kb", "sym"):
        hits = sorted(ns_leaks[ns])
        if hits:
            leaks.append(f"{ns}_namespace:{','.join(hits)}")

    return {
        "clean": len(leaks) == 0,
        "leak_count": len(leaks),
        "leaks": leaks,
    }


if __name__ == "__main__":
    # Quick CLI smoke test
    demo = (
        "Checking discrete opt:\n"
        "<c>\n"
        "best = max((x*y*z, (x,y,z)) for z in range(1, 14) for y in range(1, 20) "
        "for x in [40 - 2*y - 3*z] if x > 0 and m.gcd(x, y) == 1 and x != 2*y)\n"
        "best\n"
        "</c>\n"
        "Done."
    )
    r = execute_and_splice_think(demo)
    print(r.spliced_think)
    print(f"blocks={r.total_blocks} ok={r.ok_blocks} elapsed_ms={r.total_elapsed_ms}")
