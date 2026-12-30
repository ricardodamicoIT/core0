// SPDX-License-Identifier: Apache-2.0
// Core 0 Stage C2: Sub-Microsecond C++17 Byte-Boundary BPE Re-Lexer for `<ptr>` Context `memcpy`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core0::ptr {

struct RelexSeamResult {
    int rewind_prev = 0;                 // 0 or 1: whether previous token was merged across seam
    std::vector<uint16_t> token_ids;     // Replacement + copied token IDs
};

class ByteBoundaryBPERelexer {
public:
    ByteBoundaryBPERelexer() = default;

    // Load frozen `core0_64k_tokenizer.json` (65,472 BPE + 64 control tokens).
    bool load_tokenizer_json(const std::string& json_path, std::string* err_out = nullptr);

    bool is_loaded() const { return loaded_; }
    size_t vocab_size() const { return id_to_bytes_.size(); }
    size_t num_merges() const { return num_merges_; }

    // Exact raw UTF-8 bytes of token ID (100% lossless round-trip).
    const std::string& token_bytes(uint16_t id) const;

    // Decode a sequence of token IDs into exact raw UTF-8 bytes.
    std::string decode_bytes(const uint16_t* ids, size_t n) const;

    // Extract raw UTF-8 byte span from context_tokens[start_pos .. end_pos] (inclusive),
    // with optional sub-token byte slicing [trim_left_bytes, trim_right_bytes].
    std::string extract_span_bytes(
        const uint16_t* context_tokens,
        size_t context_len,
        size_t start_pos,
        size_t end_pos,
        size_t trim_left_bytes = 0,
        size_t trim_right_bytes = 0) const;

    // Sub-microsecond greedy BPE re-lexer guaranteeing decode(out) == bytes 100% byte-exact!
    std::vector<uint16_t> relex_bytes(const uint8_t* data, size_t len) const;
    std::vector<uint16_t> relex_bytes(const std::string& s) const {
        return relex_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    // Seam-aware re-lex: checks if merging `prev_token_id` with `span_bytes` yields a
    // cleaner BPE merge across the seam while preserving exact byte concatenation.
    RelexSeamResult relex_with_seam(
        int32_t prev_token_id,
        const uint8_t* span_data,
        size_t span_len) const;

private:
    struct MergeSlot {
        uint32_t key = 0xFFFFFFFFu; // (id_a << 16) | id_b; 0xFFFFFFFF = empty
        uint32_t rank = 0;
        uint16_t merged_id = 0;
    };

    bool loaded_ = false;
    size_t num_merges_ = 0;
    std::vector<std::string> id_to_bytes_;
    uint16_t single_byte_to_id_[256] = {};
    bool single_byte_valid_[256] = {};
    std::vector<MergeSlot> merge_table_;
    uint32_t table_mask_ = 0;

    inline bool lookup_merge(uint16_t a, uint16_t b, uint32_t& rank_out, uint16_t& merged_out) const {
        uint32_t key = (static_cast<uint32_t>(a) << 16) | static_cast<uint32_t>(b);
        // Fast Murmur3-style mix for 32-bit key
        uint32_t h = key;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        uint32_t idx = h & table_mask_;
        while (true) {
            const MergeSlot& slot = merge_table_[idx];
            if (slot.key == key) {
                rank_out = slot.rank;
                merged_out = slot.merged_id;
                return true;
            }
            if (slot.key == 0xFFFFFFFFu) return false;
            idx = (idx + 1u) & table_mask_;
        }
    }

    void relex_small_inplace(const uint8_t* data, size_t len, std::vector<uint16_t>& out) const;
    void relex_large_heap(const uint8_t* data, size_t len, std::vector<uint16_t>& out) const;
};

} // namespace core0::ptr

extern "C" {

typedef struct Core0PtrRelexerHandle Core0PtrRelexerHandle;

Core0PtrRelexerHandle* ptr_relexer_create(const char* tokenizer_json_path);
void ptr_relexer_destroy(Core0PtrRelexerHandle* handle);

// Re-lex raw bytes into uint16 token IDs. Returns number of tokens written (or -1 on error).
int32_t ptr_relexer_relex_bytes(
    Core0PtrRelexerHandle* handle,
    const uint8_t* bytes,
    size_t byte_len,
    uint16_t* out_ids,
    size_t out_cap);

// Seam-aware re-lex. Sets *out_rewind_prev to 0 or 1, returns number of tokens written (or -1).
int32_t ptr_relexer_relex_with_seam(
    Core0PtrRelexerHandle* handle,
    int32_t prev_token_id,
    const uint8_t* span_bytes,
    size_t span_len,
    int32_t* out_rewind_prev,
    uint16_t* out_ids,
    size_t out_cap);

// Decode uint16 token IDs into raw UTF-8 bytes. Returns byte count (or -1 if buffer too small).
int32_t ptr_relexer_decode_bytes(
    Core0PtrRelexerHandle* handle,
    const uint16_t* ids,
    size_t n_ids,
    uint8_t* out_bytes,
    size_t out_cap);

// Benchmark re-lexing `bytes` `iters` times inside C++ and return mean microseconds/call.
double ptr_relexer_bench_us(
    Core0PtrRelexerHandle* handle,
    const uint8_t* bytes,
    size_t byte_len,
    int32_t iters);

} // extern "C"
