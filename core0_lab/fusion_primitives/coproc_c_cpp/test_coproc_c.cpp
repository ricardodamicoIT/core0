// SPDX-License-Identifier: Apache-2.0
// Unit, Hostile Fuzz, Edge-Case & Sub-0.1ms Latency Tests for C++17 `<c>` REPL.

#include "coproc_c.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#if defined(__linux__)
#include <time.h>
#endif

using namespace core0::coproc;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " " << (msg)  \
                      << "\n";                                                     \
            ++g_failed;                                                            \
        } else {                                                                   \
            ++g_passed;                                                            \
        }                                                                          \
    } while (0)

static void test_exact_arithmetic_and_number_theory() {
    CoprocREPL repl;
    auto res = repl.eval_block(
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
        "m.factorial(25)\n");
    CHECK(res.ok, "exact arithmetic ok");
    CHECK(res.observations.size() == 12, "obs count");
    CHECK(res.observations[2] == "436/91", "frac add: " + res.observations[2]);
    CHECK(res.observations[3] == "7", "gcd");
    CHECK(res.observations[4] == "42", "lcm");
    CHECK(res.observations[5] == "True", "isprime 97");
    CHECK(res.observations[6] == "False", "isprime 91");
    CHECK(res.observations[7] == "{2: 3, 3: 2, 5: 1}", "factor 360: " + res.observations[7]);
    CHECK(res.observations[8] == "3", "modpow");
    CHECK(res.observations[9] == "495", "comb");
    CHECK(res.observations[10] == "120", "perm");
    CHECK(res.observations[11] == "15511210043330985984000000", "25!: " + res.observations[11]);
}

static void test_bigint_and_int64_min_no_ub() {
    CoprocREPL repl;
    auto res = repl.eval_block(
        "x = -9223372036854775808\n"
        "x // -1\n"
        "x % -1\n"
        "x / -1\n"
        "-x\n"
        "(-7) // 3\n"
        "(-7) % 3\n"
        "7 // (-3)\n"
        "7 % (-3)\n"
        "(1 << 128) // (1 << 64)\n"
        "((1 << 100) + 123456789) % 997\n"
        "~(-5)\n"
        "(-17) >> 2\n"
        "(-12) & 10\n"
        "(-12) ^ 10\n");
    CHECK(res.ok, "int64 min & bigint ops ok");
    CHECK(res.observations[1] == "9223372036854775808", "INT64_MIN // -1");
    CHECK(res.observations[2] == "0", "INT64_MIN % -1");
    CHECK(res.observations[4] == "9223372036854775808", "-INT64_MIN");
    CHECK(res.observations[5] == "-3", "floor div -7 // 3");
    CHECK(res.observations[6] == "2", "floor mod -7 % 3");
    CHECK(res.observations[7] == "-3", "floor div 7 // -3");
    CHECK(res.observations[8] == "-2", "floor mod 7 % -3");
    CHECK(res.observations[9] == "18446744073709551616", "2^128 // 2^64");
    CHECK(res.observations[11] == "4", "~(-5)");
    CHECK(res.observations[12] == "-5", "(-17) >> 2");
    CHECK(res.observations[13] == "0", "(-12) & 10");
    CHECK(res.observations[14] == "-2", "(-12) ^ 10: " + res.observations[14]);
}

static void test_algebra_and_linear_algebra() {
    CoprocREPL repl;
    auto res = repl.eval_block(
        "m.expand('(x + 1)**3')\n"
        "m.simplify('(x + 2)*(x - 2) + 4')\n"
        "m.diff('x**3 + 3*x**2 - 5*x + 2', 'x')\n"
        "m.integ('3*x**2', 'x', 0, 2)\n"
        "m.solve('x**2 - 5*x + 6 = 0', 'x')\n"
        "m.solve(['E_A - 1 - 1/2*E_B - 1/2*E_C = 0', 'E_B - 1 - 1/3*E_A - 1/3*E_C = 0', 'E_C - 1 - 1/4*E_A - 1/4*E_B = 0'], ['E_A', 'E_B', 'E_C'])\n"
        "A = [[2, 1], [5, 3]]\n"
        "m.det(A)\n"
        "m.inv(A)\n"
        "m.solve(A, [1, 2])\n"
        "m.dot([1, 2, 3], [4, 5, 6])\n"
        "m.norm([3, 4])\n");
    CHECK(res.ok, "algebra & linalg ok");
    CHECK(res.observations[0] == "'x**3 + 3*x**2 + 3*x + 1'", "expand: " + res.observations[0]);
    CHECK(res.observations[1] == "'x**2'", "simplify: " + res.observations[1]);
    CHECK(res.observations[2] == "'3*x**2 + 6*x - 5'", "diff: " + res.observations[2]);
    CHECK(res.observations[3] == "8", "integ: " + res.observations[3]);
    CHECK(res.observations[4] == "[2, 3]", "solve quad: " + res.observations[4]);
    CHECK(res.observations[5].find("'E_A': 53/13") != std::string::npos, "solve sys: " + res.observations[5]);
    CHECK(res.observations[7] == "1", "det");
    CHECK(res.observations[8] == "[[3, -1], [-5, 2]]", "inv: " + res.observations[8]);
    CHECK(res.observations[9] == "[1, -1]", "solve A,b: " + res.observations[9]);
    CHECK(res.observations[10] == "32", "dot");
    CHECK(res.observations[11] == "5", "norm");
}

static void test_bits_stats_elem_print_echo_suppression() {
    CoprocREPL repl;
    auto res = repl.eval_block(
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
        "print('hello', 42, m.frac(3, 4))\n"
        "story = 'A harbor town stands calm at dawn while boats drift along bright docks and gulls call across salt spray.'\n"
        "nums = list(range(40))\n"
        "mapping = {i: i * i for i in range(20)}\n");
    CHECK(res.ok, "bits/stats/print/echo ok");
    CHECK(res.observations[0] == "'0xff'", "hex");
    CHECK(res.observations[1] == "'0b1101'", "bin");
    CHECK(res.observations[2] == "3", "popcount");
    CHECK(res.observations[3] == "1", "m.sum");
    CHECK(res.observations[4] == "210", "m.prod");
    CHECK(res.observations[6] == "5", "mean");
    CHECK(res.observations[7] == "2", "std");
    CHECK(res.observations[8] == "3", "trig+log");
    CHECK(res.observations[9] == "'PASS'", "verify");
    CHECK(res.observations[10] == "hello 42 3/4", "print: " + res.observations[10]);
    CHECK(res.observations[11] == "<str len=104>", "str echo suppress: " + res.observations[11]);
    CHECK(res.observations[12] == "<list len=40>", "list echo suppress: " + res.observations[12]);
    CHECK(res.observations[13] == "<dict len=20>", "dict echo suppress: " + res.observations[13]);
}

static void test_persistent_blocks_and_try_except() {
    std::string think =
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
        "</c>\n";
    auto sr = execute_and_splice_think(think);
    CHECK(sr.total_blocks == 2 && sr.ok_blocks == 2 && sr.failed_blocks == 0, "splice 2 blocks ok");
    CHECK(sr.stripped_fabricated_obs_lines == 2, "stripped 2 fabricated obs");
    CHECK(sr.spliced_think.find("=> 15") != std::string::npos, "len(vals)==15");
    CHECK(sr.spliced_think.find("=> 1181") != std::string::npos, "sum==1181");
    CHECK(sr.spliced_think.find("=> 'PASS'") != std::string::npos, "verify PASS");
    CHECK(sr.spliced_think.find("999") == std::string::npos, "fabricated stripped");

    CoprocREPL repl;
    auto tr = repl.eval_block(
        "log = []\n"
        "try:\n"
        "    raise ValueError('bad input')\n"
        "except ValueError as err:\n"
        "    log.append(str(err))\n"
        "finally:\n"
        "    log.append('done')\n"
        "log\n");
    CHECK(tr.ok, "try/except/finally ok");
    CHECK(tr.observations.back() == "['bad input', 'done']", "try log: " + tr.observations.back());
}

static void test_hostile_fuzz_and_sandbox() {
    std::string deep_parens(200, '(');
    deep_parens += "1";
    deep_parens += std::string(200, ')');

    std::vector<std::string> hostile = {
        "1 / 0",
        "1 // 0",
        "1 % 0",
        "m.frac(1, 0)",
        "0 ** -1",
        "import os",
        "from sys import exit",
        "().__class__.__base__.__subclasses__()",
        "__import__('os')",
        "(x := 5)",
        "2 ** 1000000",
        "1 << 1000000",
        "1 << -5",
        "1 >> -5",
        "list(range(10**9))",
        "[0] * 1000000",
        "'A' * 1000000",
        "m = 123",
        "del m",
        "print('hi', file=1)",
        deep_parens,
        "def f(n):\n    return f(n + 1)\nf(0)\n",
        "a = []\na.append(a)\n",
        "try:\n    x = 2 ** 1000000\nexcept Exception:\n    x = 'swallowed'\n",
        "try:\n    while True:\n        pass\nexcept:\n    caught = True\n",
        "def g():\n    return 1\n  bad_indent = 2\n",
        "(((1 + 2",
        "\"unterminated",
        "m.sqrt(-1)",
        "m.log(0)",
        "m.factor(0)",
        "m.verify(False, 'boom')",
        "a = [1]\nfor i in range(30):\n    a = a + a\n",
        // Dual-audit P0/P1 regression cases (Carbon High + Ergo 1.0):
        "return 1",
        "break",
        "continue",
        "all()",
        "any()",
        "hex()",
        "m.sqrt()",
        "m.bits()",
        "[[1, 2], [3]] @ [[1], [2]]",
        "[[1, 2], 3] @ [[1], [2]]",
        "\"ab\" * (1 << 62)",
        "range(-9223372036854775808, 9223372036854775807)",
        "m.frac('0.1e-9223372036854775808')",
        "m.floor(float('inf'))",
        "round(float('nan'))",
        "l = []\nl.append(l.append)\n",
        "d = {}\nd.setdefault('k', d)\n",
        "d = {}\nd[[1, 2]] = 3\n",
        "try:\n    x = 1\nelse:\n    x = 2 ** 1000000\nfinally:\n    x = 0\n",
        "m.solve('x + x*y - 4 = 0', 'x')",
        "float('1x')",
        std::string(200, '-') + "1",
    };

    Limits lim;
    lim.max_steps = 2000;
    lim.timeout_ms = 200.0;
    for (const auto& code : hostile) {
        CoprocREPL repl(lim);
        auto r = repl.eval_block(code);
        CHECK(!r.ok, "hostile rejected: " + code.substr(0, 40));
    }

    // Dual-audit P0/P1 edge-case correctness regressions (must SUCCEED cleanly, 0 UB/crash/leak!)
    {
        CoprocREPL repl;
        auto r = repl.eval_block(
            "{(1, 'a'), (2, 99), (2, 'b')}\n"
            "a = [3, 1, 2]\na.sort(key=lambda x: a.append(x) or x)\n"
            "d = {float('nan'): 1, 2: 3}\nd.update(d)\n"
            "\"\" * (10**18)\n"
            "m.frac(0.1)\n"
            "m.det([[1e-20]])\n"
            "m.floor(1e30)\n"
            "a = 1; b = 2; a + b\n"
            "print('\\xff')\n"
            "\"π\" * 120\n"
            "range(0, 10, 2)\n");
        CHECK(r.ok, "dual-audit safe edge cases ok");
        CHECK(r.observations[4] == "1/10", "m.frac(0.1) == 1/10: " + r.observations[4]);
        CHECK(r.observations[5] == "1e-20", "m.det([[1e-20]]): " + r.observations[5]);
        CHECK(r.observations[6] == "1000000000000000000000000000000", "m.floor(1e30): " + r.observations[6]);
        CHECK(r.observations.back() == "range(0, 10, 2)", "range step repr: " + r.observations.back());
    }

    // Randomized malformed syntax fuzzing (200 hostile strings, zero crashes/leaks/UB!)
    std::mt19937 rng(42);
    const std::string alphabet = "0123456789+-*/%()[]{}:,.'\"=<>!~^&| \n\t#abcxyz_m.";
    for (int iter = 0; iter < 200; ++iter) {
        std::string fuzz;
        int len = 1 + static_cast<int>(rng() % 80);
        fuzz.reserve(static_cast<size_t>(len));
        for (int j = 0; j < len; ++j) fuzz.push_back(alphabet[rng() % alphabet.size()]);
        CoprocREPL repl(lim);
        auto r = repl.eval_block(fuzz);
        (void)r;
    }
    ++g_passed; // Survived 200 randomized fuzz inputs under ASan+UBSan+LSan!
}

static void test_c_abi_and_latency_benchmark() {
    Core0CoprocHandle* h = coproc_c_create(1000.0, 250000);
    CHECK(h != nullptr, "c_abi create");
    char* j1 = coproc_c_eval_block_json(h, "x = m.frac(7, 11) + m.frac(3, 5)\nx\n");
    CHECK(j1 != nullptr && std::string(j1).find("68/55") != std::string::npos, "c_abi eval");
    coproc_c_free_str(j1);
    coproc_c_destroy(h);

    // Latency benchmark (typical multi-statement math/combinatorics block)
    const std::string bench_block =
        "a = m.frac(53, 13) + m.frac(5, 7)\n"
        "g = m.gcd(1071, 462)\n"
        "c = m.comb(20, 7)\n"
        "d = m.det([[2, 1, 3], [0, 4, 1], [5, 2, 1]])\n"
        "m.verify(g == 21 and c == 77520)\n";

    // Warmup
    CoprocREPL persist_repl;
    for (int i = 0; i < 50; ++i) {
        auto r = persist_repl.eval_block(bench_block);
        assert(r.ok);
    }
    constexpr int kIters = 1000;
    auto t0 = std::chrono::steady_clock::now();
#if defined(__linux__)
    struct timespec cpu0{}, cpu1{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu0);
#endif
    for (int i = 0; i < kIters; ++i) {
        persist_repl.reset();
        auto r = persist_repl.eval_block(bench_block);
        if (!r.ok) { ++g_failed; break; }
    }
    double total_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double mean_wall_ms = total_wall_ms / kIters;
#if defined(__linux__)
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu1);
    double total_cpu_ms = (static_cast<double>(cpu1.tv_sec - cpu0.tv_sec) * 1000.0) +
                          (static_cast<double>(cpu1.tv_nsec - cpu0.tv_nsec) / 1e6);
    double mean_ms = total_cpu_ms / kIters;
    std::cout << "[BENCH] C++17 <c> REPL mean per-block latency (" << kIters << " iters): "
              << mean_ms << " ms CPU (" << (mean_ms * 1000.0) << " us), "
              << mean_wall_ms << " ms wall\n";
#else
    double mean_ms = mean_wall_ms;
    std::cout << "[BENCH] C++17 <c> REPL mean per-block latency (" << kIters << " iters): "
              << mean_ms << " ms (" << (mean_ms * 1000.0) << " us)\n";
#endif
#if defined(__SANITIZE_ADDRESS__)
    CHECK(mean_ms < 5.0, "ASan instrumented latency sanity: " + std::to_string(mean_ms));
#else
    CHECK(mean_ms < 0.1, "strict sub-0.1ms release latency: " + std::to_string(mean_ms));
#endif
}

static const char* c_host_cb_test(
    const char* ns,
    const char* method,
    const char* args_json,
    void* user_data) {
    int* call_count = static_cast<int*>(user_data);
    if (call_count) ++(*call_count);
    std::string resp;
    std::string ns_s = ns ? ns : "";
    std::string m_s = method ? method : "";
    std::string a_s = args_json ? args_json : "";
    if (ns_s == "kb" && m_s == "search") {
        resp = R"JSON({"ok":true,"value":[{"id":"doc:alpha","title":"Alpha","pack":"core","links":["doc:beta"]}]})JSON";
    } else if (ns_s == "kb" && m_s == "get") {
        if (a_s.find("doc:beta") != std::string::npos) {
            resp = R"JSON({"ok":true,"value":"Beta linked body (sanitized)"})JSON";
        } else {
            resp = R"JSON({"ok":false,"error_type":"KeyError","error":"not found"})JSON";
        }
    } else if (ns_s == "kb" && m_s == "links") {
        resp = R"JSON({"ok":true,"value":["doc:beta"]})JSON";
    } else if (ns_s == "sym" && m_s == "find") {
        resp = R"JSON({"ok":true,"value":[{"name":"foo","kind":"function","file":"a.py","line":10,"sig":"def foo(x):"}]})JSON";
    } else if (ns_s == "sym" && m_s == "imports") {
        if (a_s.find("..") != std::string::npos) {
            resp = R"JSON({"ok":false,"error_type":"SandboxViolation","error":"Path traversal rejected"})JSON";
        } else {
            resp = R"JSON({"ok":true,"value":["math","json"]})JSON";
        }
    } else {
        resp = R"JSON({"ok":false,"error_type":"AttributeError","error":"unknown method"})JSON";
    }
    char* p = static_cast<char*>(std::malloc(resp.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, resp.data(), resp.size() + 1);
    return p;
}

static void c_host_free_test(const char* ptr, void* user_data) {
    (void)user_data;
    std::free(const_cast<char*>(ptr));
}

static void test_host_callback_kb_sym() {
    // 1. Without callback registered: pure C++17 fails cleanly & protects kb/sym names
    {
        CoprocREPL repl;
        auto r1 = repl.eval_block("kb.search('test')\n");
        CHECK(!r1.ok, "kb.search without callback fails cleanly");
        auto r2 = repl.eval_block("sym.find('foo')\n");
        CHECK(!r2.ok, "sym.find without callback fails cleanly");
        auto r3 = repl.eval_block("kb = 123\n");
        CHECK(!r3.ok, "cannot overwrite protected kb");
        auto r4 = repl.eval_block("sym = 123\n");
        CHECK(!r4.ok, "cannot overwrite protected sym");
        auto r5 = repl.eval_block("del kb\n");
        CHECK(!r5.ok, "cannot delete protected kb");
        auto r6 = repl.eval_block("kb.unknown()\n");
        CHECK(!r6.ok, "unknown kb helper rejected");
    }

    // 2. C++ HostCallFn multi-hop kb + sym + persistent vars + try/except SandboxViolation isolation
    {
        CoprocREPL repl;
        repl.set_host_callback([](const std::string& ns, const std::string& method, const std::string& args) -> std::string {
            if (ns == "kb" && method == "search") {
                return R"({"ok":true,"value":[{"id":"d1","title":"Doc 1","pack":"p","links":["d2"]}]})";
            }
            if (ns == "kb" && method == "get") {
                return R"({"ok":true,"value":"Linked content for d2"})";
            }
            if (ns == "sym" && method == "sig") {
                return R"JSON({"ok":true,"value":"main.cpp:42: int solve(int x)"})JSON";
            }
            if (ns == "sym" && method == "imports" && args.find("..") != std::string::npos) {
                return R"({"ok":false,"error_type":"SandboxViolation","error":"traversal"})";
            }
            return R"({"ok":false,"error_type":"KeyError","error":"missing"})";
        });
        auto r = repl.eval_block(
            "hits = kb.search('test', top=1)\n"
            "txt = kb.get(hits[0]['links'][0])\n"
            "txt\n"
            "sym.sig('solve')\n");
        CHECK(r.ok, "C++ host callback kb+sym ok");
        CHECK(r.observations.size() == 4, "host callback obs count");
        CHECK(r.observations[2] == "'Linked content for d2'", "kb multi-hop: " + r.observations[2]);
        CHECK(r.observations[3] == "'main.cpp:42: int solve(int x)'", "sym.sig: " + r.observations[3]);

        // SandboxViolation from host callback MUST NOT be swallowed by user try/except!
        auto r_esc = repl.eval_block(
            "try:\n"
            "    sym.imports('../etc/passwd')\n"
            "except Exception:\n"
            "    escaped = True\n");
        CHECK(!r_esc.ok, "host SandboxViolation uncatchable by try/except");
    }

    // 3. extern "C" coproc_c_set_host_callback + free_fn (LSan leak check!) + splice_think_with_handle
    {
        int call_count = 0;
        Core0CoprocHandle* h = coproc_c_create(1000.0, 250000);
        CHECK(h != nullptr, "c_abi host handle");
        coproc_c_set_host_callback(h, c_host_cb_test, c_host_free_test, &call_count);

        const char* think =
            "Check docs:\n<c>\n"
            "h = kb.search('alpha', top=1)\n"
            "kb.get(h[0]['links'][0])\n"
            "sym.imports('a.py')\n"
            "</c>\nDone.";
        char* spliced = coproc_c_splice_think_with_handle_json(h, think);
        CHECK(spliced != nullptr, "splice_think_with_handle non-null");
        std::string sp(spliced);
        CHECK(sp.find("Beta linked body (sanitized)") != std::string::npos, "c_abi kb.get link");
        CHECK(sp.find("['math', 'json']") != std::string::npos, "c_abi sym.imports");
        CHECK(call_count == 3, "c_abi callback invoked 3 times");
        coproc_c_free_str(spliced);

        // Unregister callback cleanly and verify pure C++17 behavior restored
        coproc_c_set_host_callback(h, nullptr, nullptr, nullptr);
        char* after = coproc_c_eval_block_json(h, "kb.search('x')\n");
        CHECK(after != nullptr && std::string(after).find("\"ok\":false") != std::string::npos,
              "unregistered callback fails cleanly");
        coproc_c_free_str(after);
        coproc_c_destroy(h);
    }

    // 4. Dual-audit P0/P1 C++17 security, UB, LSan & UTF-16 surrogate regressions!
    {
        CoprocREPL repl;
        // P0-3: No signed int64 overflow UB on large-stride range or INT64_MAX enumerate
        auto r_ub = repl.eval_block(
            "r = range(-6000000000000000000, 6000000000000000000, 5000000000000000000)\n"
            "r[2]\n"
            "list(r)\n"
            "enumerate([10, 20], (1 << 63) - 1)\n"
            "1e-400\n"
            "f'{1.5:.f}'\n");
        CHECK(r_ub.ok, "P0-3 & P1-3 no UB / subnormal / f-string ok");
        CHECK(r_ub.observations[1] == "4000000000000000000", "range __int128 at(2): " + r_ub.observations[1]);
        CHECK(r_ub.observations[3].find("9223372036854775808") != std::string::npos, "enumerate BigInt: " + r_ub.observations[3]);
        CHECK(r_ub.observations[4] == "0", "subnormal 1e-400 -> 0: " + r_ub.observations[4]);
        CHECK(r_ub.observations[5] == "'2'", "f'{1.5:.f}' -> '2': " + r_ub.observations[5]);

        // P0-4: No shared_ptr cycle leak via dict key or set element (LSan verified!)
        CHECK(!repl.eval_block("d = {}\nd[d.get] = 1\n").ok, "dict key cycle rejected");
        CHECK(!repl.eval_block("s = set()\ns.add(s.clear)\n").ok, "set elem cycle rejected");

        // P0-1: Output-boundary sanitization blocks computed </c> and => breakout
        auto r_out = repl.eval_block("print('<' + '/c>' + '<' + 'tool_call>')\nprint('=' + '> 999')\n");
        CHECK(r_out.ok, "output boundary print ok");
        CHECK(r_out.observations[0].find("</c>") == std::string::npos, "no raw </c> in obs");
        CHECK(r_out.observations[0].find("<tool_call>") == std::string::npos, "no raw <tool_call> in obs");
        CHECK(r_out.observations[1].find("=>") == std::string::npos, "no raw => in obs");

        // P0-5: Lone UTF-16 surrogates never emit WTF-8 & valid following \u0041 is preserved
        repl.set_host_callback([](const std::string&, const std::string&, const std::string&) -> std::string {
            return R"JSON({"ok":true,"value":"\uD800\u0041BC_\uDC00"})JSON";
        });
        auto r_utf = repl.eval_block("kb.get('surrogate')\n");
        CHECK(r_utf.ok, "surrogate host JSON ok");
        CHECK(r_utf.observations[0].find("ABC_") != std::string::npos, "surrogate preserves A: " + r_utf.observations[0]);
    }
}

int main() {
    test_exact_arithmetic_and_number_theory();
    test_bigint_and_int64_min_no_ub();
    test_algebra_and_linear_algebra();
    test_bits_stats_elem_print_echo_suppression();
    test_persistent_blocks_and_try_except();
    test_hostile_fuzz_and_sandbox();
    test_host_callback_kb_sym();
    test_c_abi_and_latency_benchmark();

    std::cout << "C++17 <c> REPL Tests: passed=" << g_passed << " failed=" << g_failed << "\n";
    return g_failed == 0 ? 0 : 1;
}
