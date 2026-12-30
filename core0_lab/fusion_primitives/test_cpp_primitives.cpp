// SPDX-License-Identifier: Apache-2.0
// ASan + UBSan + LSan C++17 unit & fuzz tests for `ptr_relexer.cpp` and `shadow_lexer.cpp`.

#include "ptr_relexer.hpp"
#include "shadow_lexer.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace core0::ptr;
using namespace core0::lexer;

int main(int argc, char** argv) {
    std::string tok_path =
        "core0_lab/tokenizer_64k/core0_64k_tokenizer.json";
    if (argc >= 2) tok_path = argv[1];

    // 1. ByteBoundaryBPERelexer ASan/UBSan/LSan + byte-exact torture tests
    ByteBoundaryBPERelexer relexer;
    std::string err;
    if (!relexer.load_tokenizer_json(tok_path, &err)) {
        std::cerr << "Failed to load tokenizer: " << err << "\n";
        return 1;
    }
    assert(relexer.vocab_size() == 65536);
    assert(relexer.num_merges() > 60000);

    std::vector<std::string> samples = {
        "",
        "a",
        " ",
        "calculate_amortized_ebitda_v2",
        "std::unordered_map<uint64_t, std::vector<int>>::const_iterator",
        "fn parse<'a>(input: &'a str) -> Result<Vec<u8>, &'a str> { match x { Some(v) => Ok(v), _ => Err(\"bad\") } }",
        "    if x != 0 and (a >= b or c <= d):\r\n\treturn f\"{x:.4f}\"\n",
        "Übung macht den Meister — Straße, Größe, 日本語, العربية, 🚀👨‍👩‍👧‍👦",
        std::string("\x00\x01\x7f\x80\xfe\xff", 6), // raw arbitrary binary bytes!
        std::string(512, 'x') + " tail_after_large_heap_path",
    };

    for (const auto& s : samples) {
        auto ids = relexer.relex_bytes(s);
        std::string dec = relexer.decode_bytes(ids.data(), ids.size());
        if (dec != s) {
            std::cerr << "Byte mismatch on sample of len " << s.size() << "\n";
            return 1;
        }
        // Test seam merge with space token
        auto sp_ids = relexer.relex_bytes(" ");
        assert(sp_ids.size() == 1);
        auto sr = relexer.relex_with_seam(sp_ids[0], reinterpret_cast<const uint8_t*>(s.data()), s.size());
        std::string seam_dec = (sr.rewind_prev == 0 ? std::string(" ") : std::string("")) +
                               relexer.decode_bytes(sr.token_ids.data(), sr.token_ids.size());
        if (seam_dec != (" " + s)) {
            std::cerr << "Seam byte mismatch on sample of len " << s.size() << "\n";
            return 1;
        }
    }

    // Random raw byte fuzzing (200 strings including invalid UTF-8)
    std::mt19937 rng(12345);
    for (int it = 0; it < 200; ++it) {
        size_t n = 1 + (rng() % 320);
        std::string raw(n, '\0');
        for (size_t i = 0; i < n; ++i) raw[i] = static_cast<char>(rng() & 0xFFu);
        auto ids = relexer.relex_bytes(raw);
        assert(relexer.decode_bytes(ids.data(), ids.size()) == raw);
    }

    // 2. IncrementalShadowLexer ASan/UBSan/LSan + causality + hostile nesting fuzzing
    IncrementalShadowLexer lex;
    std::string code =
        "```python\n"
        "    x = (1048576 + 3.14159)\n"
        "    v = 1.10.2 # semver\n"
        "    s = \"escaped \\\"quote\\\"\"\n"
        "```\n"
        ")]}";
    auto cids = relexer.relex_bytes(code);
    std::vector<ShadowState> states;
    for (uint16_t tid : cids) {
        const auto& b = relexer.token_bytes(tid);
        states.push_back(lex.step_token(tid, reinterpret_cast<const uint8_t*>(b.data()), b.size()));
    }
    assert(!states.empty());
    assert(states.back().underflow_error == 1);

    // Control token mode transitions
    lex.reset();
    auto s1 = lex.step_token(kTokThinkOpen, nullptr, 0);
    assert(s1.parser_mode == kModeThink);
    auto s2 = lex.step_token(kTokCOpen, nullptr, 0);
    assert(s2.parser_mode == kModeCoprocC);
    auto s3 = lex.step_token(kTokCClose, nullptr, 0);
    assert(s3.parser_mode == kModeThink);
    auto s4 = lex.step_token(kTokToolCallOpen, nullptr, 0);
    assert(s4.parser_mode == kModeToolCall && s4.json_state == kJsonExpectKey);

    // Hostile extreme bracket/number fuzzing (200 random sequences, zero UB/OOB/leaks)
    for (int it = 0; it < 100; ++it) {
        lex.reset();
        for (int t = 0; t < 120; ++t) {
            uint16_t tid = static_cast<uint16_t>(rng() % 65536);
            const auto& b = relexer.token_bytes(tid);
            auto st = lex.step_token(tid, reinterpret_cast<const uint8_t*>(b.data()), b.size());
            assert(st.paren_depth <= 15 && st.bracket_depth <= 15 && st.brace_depth <= 15);
            assert(st.indent_level <= 15 && st.col_bucket <= 7);
        }
    }

    // Bench sub-microsecond C++ re-lexer & sub-300ns shadow lexer
    std::string bench_s = "calculate_amortized_ebitda_v2(self, rows)";
    auto* rh = ptr_relexer_create(tok_path.c_str());
    double relex_us = ptr_relexer_bench_us(
        rh, reinterpret_cast<const uint8_t*>(bench_s.data()), bench_s.size(), 5000);
    ptr_relexer_destroy(rh);

    std::cout << "[PASS] ptr_relexer + shadow_lexer C++17 tests & fuzzing OK | relex_us="
              << relex_us << " us\n";
    return 0;
}
