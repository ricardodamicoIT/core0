#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for `core0_lab/coproc_c_repl.py`.

Verifies:
  - Exact rational & integer arithmetic, number theory, combinatorics
  - Symbolic algebra (solve, simplify, expand, diff, integ)
  - Linear algebra (mat, det, inv, eig, dot, norm, linear system solve)
  - Bit-math, statistics, elementary math, m.verify
  - Persistent state across multiple `<c>` blocks & stripping fabricated `=>` lines
  - Sandbox escape rejection (imports, dunder attrs, walrus `:=`, huge pow/range)
  - Step-limit & wall-clock timeout protection
  - Syntax-leakage checker on clean vs leaked final answers
"""
from __future__ import annotations

import pathlib
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import coproc_c_repl as repl_mod  # noqa: E402


class TestCoprocCREPL(unittest.TestCase):
    def test_exact_arithmetic_and_number_theory(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block(
            "a = m.frac(53, 13)\n"
            "b = m.rat(5, 7)\n"
            "a + b\n"
            "m.gcd(14, 7)\n"
            "m.lcm(6, 7)\n"
            "m.isprime(97)\n"
            "m.isprime(91)\n"
            "m.factor(360)\n"
            "m.modpow(3, 19, 7)\n"
            "m.comb(12, 4)\n"
            "m.perm(6, 3)\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[2], "436/91")
        self.assertEqual(res.observations[3], "7")
        self.assertEqual(res.observations[4], "42")
        self.assertEqual(res.observations[5], "True")
        self.assertEqual(res.observations[6], "False")
        self.assertEqual(res.observations[7], "{2: 3, 3: 2, 5: 1}")
        self.assertEqual(res.observations[8], "3")
        self.assertEqual(res.observations[9], "495")
        self.assertEqual(res.observations[10], "120")

    def test_algebra_and_calculus(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block(
            "m.expand('(x + 1)**3')\n"
            "m.simplify('(x + 2)*(x - 2) + 4')\n"
            "m.diff('x**3 + 3*x**2 - 5*x + 2', 'x')\n"
            "m.integ('3*x**2', 'x', 0, 2)\n"
            "m.solve('x**2 - 5*x + 6 = 0', 'x')\n"
            "m.solve(['E_A - 1 - 1/2*E_B - 1/2*E_C = 0', "
            "'E_B - 1 - 1/3*E_A - 1/3*E_C = 0', "
            "'E_C - 1 - 1/4*E_A - 1/4*E_B = 0'], ['E_A', 'E_B', 'E_C'])\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[0], "'x**3 + 3*x**2 + 3*x + 1'")
        self.assertEqual(res.observations[1], "'x**2'")
        self.assertEqual(res.observations[2], "'3*x**2 + 6*x - 5'")
        self.assertEqual(res.observations[3], "8")
        self.assertEqual(res.observations[4], "[2, 3]")
        self.assertIn("'E_A': 53/13", res.observations[5])

    def test_linear_algebra(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block(
            "A = [[2, 1], [5, 3]]\n"
            "m.det(A)\n"
            "invA = m.inv(A)\n"
            "invA\n"
            "m.solve(A, [1, 2])\n"
            "m.dot([1, 2, 3], [4, 5, 6])\n"
            "m.norm([3, 4])\n"
            "ev = m.eig([[2, 0], [0, 5]])\n"
            "sorted(ev['values'])\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[1], "1")
        self.assertEqual(res.observations[3], "[[3, -1], [-5, 2]]")
        self.assertEqual(res.observations[4], "[1, -1]")
        self.assertEqual(res.observations[5], "32")
        self.assertEqual(res.observations[6], "5")
        self.assertEqual(res.observations[8], "[2, 5]")

    def test_bits_stats_elementary_and_verify(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block(
            "m.hex(255)\n"
            "m.bin(13)\n"
            "m.bits(13)['popcount']\n"
            "m.sum([m.frac(1, 2), m.frac(1, 3), m.frac(1, 6)])\n"
            "m.prod([2, 3, 5, 7])\n"
            "st = m.stats([2, 4, 4, 4, 5, 5, 7, 9])\n"
            "round(st['mean'], 4)\n"
            "round(st['std'], 4)\n"
            "round(m.sin(m.pi / 2) + m.cos(0) + m.log(m.e), 6)\n"
            "m.verify(2 + 2 == 4, 'sanity')\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[0], "'0xff'")
        self.assertEqual(res.observations[1], "'0b1101'")
        self.assertEqual(res.observations[2], "3")
        self.assertEqual(res.observations[3], "1")
        self.assertEqual(res.observations[4], "210")
        self.assertEqual(res.observations[6], "5")
        self.assertEqual(res.observations[7], "2")
        self.assertEqual(res.observations[8], "3")
        self.assertEqual(res.observations[9], "'PASS'")

    def test_persistent_blocks_and_fabricated_obs_stripping(self):
        think = (
            "Step 1:\n"
            "<c>\n"
            "vals = [n for n in range(1, 151) if (m.modpow(3, n, 7) + n**2) % 7 == 0 and n % 3 != 0]\n"
            "=> [999, 999]  # fabricated!\n"
            "len(vals)\n"
            "=> 99\n"
            "</c>\n"
            "Step 2:\n"
            "<c>\n"
            "total = sum(vals)\n"
            "m.verify(total == 1181)\n"
            "</c>\n"
        )
        res = repl_mod.execute_and_splice_think(think)
        self.assertEqual(res.total_blocks, 2)
        self.assertEqual(res.ok_blocks, 2)
        self.assertEqual(res.failed_blocks, 0)
        self.assertEqual(res.stripped_fabricated_obs_lines, 2)
        self.assertIn("=> 15", res.spliced_think)
        self.assertIn("=> 1181", res.spliced_think)
        self.assertIn("=> 'PASS'", res.spliced_think)
        self.assertNotIn("999", res.spliced_think)

    def test_verify_failure_flagged(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block("m.verify(2 + 2 == 5, 'bad math')\n")
        self.assertFalse(res.ok)
        self.assertIn("VERIFY FAILED: bad math", res.rendered)

    def test_sandbox_escapes_rejected(self):
        bad_snippets = [
            "import os",
            "from sys import exit",
            "().__class__.__base__.__subclasses__()",
            "__import__('os').system('id')",
            "open('/etc/passwd')",
            "(x := 5)",  # walrus operator rejected
            "2 ** 1000000",
            "list(range(10**9))",
            "[0] * 1000000",
            "m = 123",
        ]
        for snip in bad_snippets:
            repl = repl_mod.CoprocREPL()
            res = repl.eval_block(snip)
            self.assertFalse(res.ok, f"Should have rejected: {snip!r}")

    def test_step_limit_and_timeout_protection(self):
        # Step limit on infinite loop
        repl = repl_mod.CoprocREPL(timeout_s=0.5, max_steps=500)
        res = repl.eval_block("i = 0\nwhile True:\n    i += 1\n")
        self.assertFalse(res.ok)
        self.assertTrue(
            any("StepLimitError" in e or "CoprocTimeoutError" in e for e in res.errors),
            res.errors,
        )

        # Wall-clock timeout with high step limit
        repl2 = repl_mod.CoprocREPL(timeout_s=0.05, max_steps=50_000_000)
        res2 = repl2.eval_block("s = 0\nfor i in range(100000):\n    for j in range(1000):\n        s += 1\n")
        self.assertFalse(res2.ok)
        self.assertTrue(any("CoprocTimeoutError" in e for e in res2.errors), res2.errors)

    def test_syntax_leakage_checker(self):
        clean_code = (
            "```python\n"
            "import re, math\n"
            "def f(s):\n"
            "    m = re.match(r'(\\d+)', s)\n"
            "    return math.gcd(int(m.group(1)), 12) if m else 0\n"
            "```\n"
        )
        chk_clean = repl_mod.check_syntax_leakage(clean_code)
        self.assertTrue(chk_clean["clean"], chk_clean)

        leaked_tag = "Answer is <c>2+2</c> = 4."
        self.assertFalse(repl_mod.check_syntax_leakage(leaked_tag)["clean"])

        leaked_m = "```python\ndef f(a, b):\n    return m.gcd(a, b)\n```"
        chk_m = repl_mod.check_syntax_leakage(leaked_m)
        self.assertFalse(chk_m["clean"])
        self.assertIn("m_namespace:m.gcd", chk_m["leaks"])

        leaked_obs = "Here is the trace:\n=> 390\nDone."
        chk_obs = repl_mod.check_syntax_leakage(leaked_obs)
        self.assertFalse(chk_obs["clean"])
        self.assertIn("repl_arrow_lines:1", chk_obs["leaks"])

    def test_print_capture_and_cap(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block(
            "print('hello', 42, m.frac(3, 4))\n"
            "for i in range(3):\n"
            "    print(i, i * i, sep='->')\n"
            "print('A' * 300)\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[0], "hello 42 3/4")
        self.assertIn("=> hello 42 3/4", res.rendered)
        self.assertEqual(res.observations[1], "0->0\n1->1\n2->4")
        self.assertIn("=> 0->0\n=> 1->1\n=> 2->4", res.rendered)
        self.assertEqual(len(res.observations[2]), 200)
        self.assertTrue(res.observations[2].endswith("..."))

        # print(file=...) must be rejected by sandbox
        res_bad = repl.eval_block("print('hi', file=1)\n")
        self.assertFalse(res_bad.ok)
        self.assertTrue(any("SandboxViolation" in e for e in res_bad.errors), res_bad.errors)

    def test_delete_containers_and_slices(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block(
            "xs = [10, 20, 30, 40, 50]\n"
            "del xs[1:3]\n"
            "xs\n"
            "d = {'a': 1, 'b': 2, 'c': 3}\n"
            "del d['b']\n"
            "sorted(d.keys())\n"
            "tmp = 99\n"
            "del tmp\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[1], "[10, 40, 50]")
        self.assertEqual(res.observations[3], "['a', 'c']")

        # Deleting protected 'm' or attribute must fail
        res_m = repl.eval_block("del m\n")
        self.assertFalse(res_m.ok)
        self.assertTrue(any("SandboxViolation" in e for e in res_m.errors))

        res_attr = repl.eval_block("del xs.append\n")
        self.assertFalse(res_attr.ok)
        self.assertTrue(any("SandboxViolation" in e for e in res_attr.errors))

    def test_try_except_raise_and_sandbox_isolation(self):
        repl = repl_mod.CoprocREPL()
        res = repl.eval_block(
            "log = []\n"
            "try:\n"
            "    raise ValueError('bad input')\n"
            "except ValueError as err:\n"
            "    log.append(str(err))\n"
            "finally:\n"
            "    log.append('done')\n"
            "log\n"
            "try:\n"
            "    x = 1 / 0\n"
            "except (KeyError, ZeroDivisionError):\n"
            "    caught = 'zdiv'\n"
            "caught\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[1], "['bad input', 'done']")
        self.assertEqual(res.observations[2], "'zdiv'")

        # CRITICAL: User try/except MUST NOT swallow SandboxViolation or StepLimitError!
        res_esc = repl.eval_block(
            "try:\n"
            "    x = 2 ** 1000000\n"
            "except Exception:\n"
            "    x = 'swallowed'\n"
        )
        self.assertFalse(res_esc.ok)
        self.assertTrue(any("SandboxViolation" in e for e in res_esc.errors), res_esc.errors)

        repl_small = repl_mod.CoprocREPL(timeout_s=0.5, max_steps=200)
        res_step = repl_small.eval_block(
            "try:\n"
            "    while True:\n"
            "        pass\n"
            "except Exception:\n"
            "    caught = True\n"
        )
        self.assertFalse(res_step.ok)
        self.assertTrue(any("StepLimitError" in e for e in res_step.errors), res_step.errors)

        # Bare except must ALSO never swallow SandboxViolation or StepLimitError
        res_bare = repl_small.eval_block(
            "try:\n"
            "    while True:\n"
            "        pass\n"
            "except:\n"
            "    caught = True\n"
        )
        self.assertFalse(res_bare.ok)
        self.assertTrue(any("StepLimitError" in e for e in res_bare.errors), res_bare.errors)

        # Static sandbox escapes inside try/except must still be rejected
        res_imp = repl.eval_block("try:\n    import os\nexcept Exception:\n    pass\n")
        self.assertFalse(res_imp.ok)
        self.assertTrue(any("SandboxViolation" in e for e in res_imp.errors))

    def test_long_assignment_echo_suppression(self):
        repl = repl_mod.CoprocREPL()
        story = "A harbor town stands calm at dawn while boats drift along bright docks and gulls call across salt spray."
        res = repl.eval_block(
            f"story = {story!r}\n"
            "short = 'ok'\n"
            "nums = list(range(40))\n"
            "mapping = {i: i * i for i in range(20)}\n"
            "len(story)\n"
            "print(story[:30])\n"
        )
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[0], f"<str len={len(story)}>")
        self.assertEqual(res.observations[1], "'ok'")
        self.assertEqual(res.observations[2], "<list len=40>")
        self.assertEqual(res.observations[3], "<dict len=20>")
        self.assertEqual(res.observations[4], str(len(story)))
        self.assertEqual(res.observations[5], story[:30])
        # Full story blob must NOT be echoed in assignment observation
        self.assertIn(f"=> <str len={len(story)}>", res.rendered)
        self.assertIn("=> <list len=40>", res.rendered)
        self.assertIn("=> <dict len=20>", res.rendered)

    def test_bumped_default_step_limit(self):
        self.assertEqual(repl_mod.DEFAULT_MAX_STEPS, 250_000)
        repl = repl_mod.CoprocREPL()
        # >50,000 steps should succeed under the 250,000 budget
        res = repl.eval_block("s = 0\nfor i in range(20000):\n    s += i\ns\n")
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.observations[-1], "199990000")


if __name__ == "__main__":
    unittest.main(verbosity=2)
