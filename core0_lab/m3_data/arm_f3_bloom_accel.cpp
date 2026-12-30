// SPDX-License-Identifier: Apache-2.0
// Core 0 Arm F3 Offline Cross-Document df >= min_df Exact Static Bloom Builder.
//
// Bit-exact mirror of core0_lab/pack_forge/engram_multihead.py:
//   - Code-safe uint32_t[65536] canonicalizer LUT
//   - SplitMix64 hash_ngram_keys for all 4 orders:
//       0: bigram        (t[i-1], t[i])
//       1: skip_bigram_1 (t[i-2], t[i])
//       2: skip_bigram_2 (t[i-3], t[i])
//       3: trigram       (t[i-2], t[i-1], t[i])
//   - Strict document boundaries from doc_offsets.u64 (NEVER crosses doc edges!)
//   - Exact within-document deduplication (at most +1 df increment per doc!)
//   - Multi-threaded striped radix bucketing -> exact df >= min_df with lean RAM!
//   - Static 1-bit Bloom packing bit-compatible with BloomAdmissionFilter seeds.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kMul1 = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kMul2 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kMul3 = 0x94D049BB133111EBULL;

constexpr uint64_t kOrderSalts[4] = {
    0x1A2B3C4D5E6F0001ULL,
    0x1A2B3C4D5E6F0002ULL,
    0x1A2B3C4D5E6F0003ULL,
    0x1A2B3C4D5E6F0004ULL,
};

static inline uint64_t splitmix64_mix(uint64_t x) {
    uint64_t z = x + kMul1;
    z = (z ^ (z >> 30)) * kMul2;
    z = (z ^ (z >> 27)) * kMul3;
    return z ^ (z >> 31);
}

static inline uint64_t hash2(uint32_t a, uint32_t b, uint64_t salt) {
    uint64_t h = splitmix64_mix(salt ^ (static_cast<uint64_t>(a) + kMul1));
    h = splitmix64_mix(h ^ (static_cast<uint64_t>(b) + (kMul1 * 2ULL)));
    return h;
}

static inline uint64_t hash3(uint32_t a, uint32_t b, uint32_t c, uint64_t salt) {
    uint64_t h = splitmix64_mix(salt ^ (static_cast<uint64_t>(a) + kMul1));
    h = splitmix64_mix(h ^ (static_cast<uint64_t>(b) + (kMul1 * 2ULL)));
    h = splitmix64_mix(h ^ (static_cast<uint64_t>(c) + (kMul1 * 3ULL)));
    return h;
}

struct MappedFile {
    void* ptr = nullptr;
    size_t size = 0;
    int fd = -1;

    bool open_ro(const char* path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        if (size == 0) return true;
        ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            ptr = nullptr;
            ::close(fd);
            fd = -1;
            return false;
        }
        ::madvise(ptr, size, MADV_SEQUENTIAL);
        return true;
    }

    ~MappedFile() {
        if (ptr && size > 0) ::munmap(ptr, size);
        if (fd >= 0) ::close(fd);
    }
};

}  // namespace

extern "C" {

struct OrderBuildResult {
    uint64_t total_docs;
    uint64_t total_doc_ngram_pairs;
    uint64_t total_unique_keys;
    uint64_t admitted_keys;
    uint64_t num_slots;
    uint32_t num_hashes;
    uint32_t reserved;
    double empirical_fpr;
    double admitted_recall;
};

// Parity check helper for Python unit tests
void c0_hash_order_array(
    const uint32_t* canon_tokens,
    uint64_t n_tokens,
    int order_idx,
    uint64_t* out_keys
) {
    const uint64_t salt = kOrderSalts[order_idx];
    if (order_idx == 0) {
        for (uint64_t i = 1; i < n_tokens; ++i)
            out_keys[i - 1] = hash2(canon_tokens[i - 1], canon_tokens[i], salt);
    } else if (order_idx == 1) {
        for (uint64_t i = 2; i < n_tokens; ++i)
            out_keys[i - 2] = hash2(canon_tokens[i - 2], canon_tokens[i], salt);
    } else if (order_idx == 2) {
        for (uint64_t i = 3; i < n_tokens; ++i)
            out_keys[i - 3] = hash2(canon_tokens[i - 3], canon_tokens[i], salt);
    } else {
        for (uint64_t i = 2; i < n_tokens; ++i)
            out_keys[i - 2] = hash3(canon_tokens[i - 2], canon_tokens[i - 1], canon_tokens[i], salt);
    }
}

// Query a 1-bit static Bloom array for a batch of uint64 keys -> uint8 (0 or 1).
void c0_bloom1_query(
    const uint8_t* bloom_bits,
    uint64_t num_slots,
    const uint64_t* seeds,
    uint32_t num_hashes,
    const uint64_t* keys,
    uint64_t n_keys,
    uint8_t* out_admitted
) {
    const uint64_t mask = num_slots - 1ULL;
    for (uint64_t i = 0; i < n_keys; ++i) {
        const uint64_t k = keys[i];
        uint8_t ok = 1;
        for (uint32_t h = 0; h < num_hashes; ++h) {
            const uint64_t pos = splitmix64_mix(k ^ seeds[h]) & mask;
            if (((bloom_bits[pos >> 3] >> (pos & 7ULL)) & 1U) == 0U) {
                ok = 0;
                break;
            }
        }
        out_admitted[i] = ok;
    }
}

// Compute exact cross-document df >= min_df keys for ONE order across all shards,
// size the 1-bit static Bloom to >= min_slots_per_key * admitted_keys (power of 2),
// populate it, verify empirical FPR on unseen random keys + 100% recall on admitted
// keys, and write the raw 1-bit Bloom buffer to `out_bloom_path`.
int c0_build_order_df_bloom(
    const char** token_paths,
    const char** offset_paths,
    int num_shards,
    const uint32_t* canon_lut,
    int order_idx,
    int min_df,
    int num_stripes,
    uint64_t min_num_slots,
    uint64_t min_slots_per_key,
    uint64_t seed_base,
    int num_threads,
    const char* out_bloom_path,
    OrderBuildResult* out_res
) {
    if (order_idx < 0 || order_idx > 3 || num_shards <= 0 || num_stripes <= 0) return -1;
    if ((num_stripes & (num_stripes - 1)) != 0) return -2;  // power of 2 stripes
    if (num_threads < 1) num_threads = 1;

    constexpr int kSubBuckets = 64;  // 64 sub-buckets per stripe
    const uint64_t stripe_mask = static_cast<uint64_t>(num_stripes - 1);
    const int stripe_shift = __builtin_ctz(static_cast<unsigned int>(num_stripes));
    const uint64_t salt = kOrderSalts[order_idx];

    // Mmap all shards read-only once
    std::vector<MappedFile> tok_files(num_shards);
    std::vector<MappedFile> off_files(num_shards);
    uint64_t total_docs = 0;
    for (int s = 0; s < num_shards; ++s) {
        if (!tok_files[s].open_ro(token_paths[s]) || !off_files[s].open_ro(offset_paths[s])) {
            return -3;
        }
        size_t n_off = off_files[s].size / sizeof(uint64_t);
        if (n_off >= 2) total_docs += (n_off - 1);
    }

    std::vector<uint64_t> all_admitted_keys;
    all_admitted_keys.reserve(1 << 23);

    uint64_t total_doc_ngram_pairs = 0;
    uint64_t total_unique_keys = 0;

    // Striped exact cross-document df counting (keeps peak RAM <= ~8 GB even at 5B tokens!)
    for (int stripe = 0; stripe < num_stripes; ++stripe) {
        std::vector<std::vector<uint64_t>> buckets(kSubBuckets);
        std::vector<std::mutex> bucket_locks(kSubBuckets);
        std::atomic<int> next_shard{0};
        std::atomic<uint64_t> stripe_pairs{0};

        auto scan_worker = [&]() {
            std::vector<uint64_t> doc_keys;
            doc_keys.reserve(8192);
            std::vector<std::vector<uint64_t>> local_b(kSubBuckets);
            for (int b = 0; b < kSubBuckets; ++b) local_b[b].reserve(4096);

            auto flush_local = [&](int b) {
                if (local_b[b].empty()) return;
                std::lock_guard<std::mutex> lk(bucket_locks[b]);
                auto& dst = buckets[b];
                dst.insert(dst.end(), local_b[b].begin(), local_b[b].end());
                local_b[b].clear();
            };

            uint64_t my_pairs = 0;
            while (true) {
                int s = next_shard.fetch_add(1);
                if (s >= num_shards) break;

                const uint16_t* toks = reinterpret_cast<const uint16_t*>(tok_files[s].ptr);
                const uint64_t* offs = reinterpret_cast<const uint64_t*>(off_files[s].ptr);
                const size_t n_toks = tok_files[s].size / sizeof(uint16_t);
                const size_t n_off = off_files[s].size / sizeof(uint64_t);
                if (n_off < 2 || n_toks == 0) continue;

                const size_t n_docs = n_off - 1;
                for (size_t d = 0; d < n_docs; ++d) {
                    const uint64_t a = offs[d];
                    const uint64_t b = offs[d + 1];
                    if (b <= a || b > n_toks) continue;
                    const uint64_t len = b - a;

                    doc_keys.clear();
                    if (order_idx == 0) {
                        if (len < 2) continue;
                        uint32_t prev = canon_lut[toks[a]];
                        for (uint64_t i = a + 1; i < b; ++i) {
                            uint32_t cur = canon_lut[toks[i]];
                            uint64_t k = hash2(prev, cur, salt);
                            if ((k & stripe_mask) == static_cast<uint64_t>(stripe)) {
                                doc_keys.push_back(k);
                            }
                            prev = cur;
                        }
                    } else if (order_idx == 1) {
                        if (len < 3) continue;
                        uint32_t c0 = canon_lut[toks[a]];
                        uint32_t c1 = canon_lut[toks[a + 1]];
                        for (uint64_t i = a + 2; i < b; ++i) {
                            uint32_t c2 = canon_lut[toks[i]];
                            uint64_t k = hash2(c0, c2, salt);
                            if ((k & stripe_mask) == static_cast<uint64_t>(stripe)) {
                                doc_keys.push_back(k);
                            }
                            c0 = c1;
                            c1 = c2;
                        }
                    } else if (order_idx == 2) {
                        if (len < 4) continue;
                        uint32_t c0 = canon_lut[toks[a]];
                        uint32_t c1 = canon_lut[toks[a + 1]];
                        uint32_t c2 = canon_lut[toks[a + 2]];
                        for (uint64_t i = a + 3; i < b; ++i) {
                            uint32_t c3 = canon_lut[toks[i]];
                            uint64_t k = hash2(c0, c3, salt);
                            if ((k & stripe_mask) == static_cast<uint64_t>(stripe)) {
                                doc_keys.push_back(k);
                            }
                            c0 = c1;
                            c1 = c2;
                            c2 = c3;
                        }
                    } else {
                        if (len < 3) continue;
                        uint32_t c0 = canon_lut[toks[a]];
                        uint32_t c1 = canon_lut[toks[a + 1]];
                        for (uint64_t i = a + 2; i < b; ++i) {
                            uint32_t c2 = canon_lut[toks[i]];
                            uint64_t k = hash3(c0, c1, c2, salt);
                            if ((k & stripe_mask) == static_cast<uint64_t>(stripe)) {
                                doc_keys.push_back(k);
                            }
                            c0 = c1;
                            c1 = c2;
                        }
                    }

                    if (doc_keys.empty()) continue;
                    // Exact within-document deduplication: <= 1 df increment per doc!
                    if (doc_keys.size() > 1) {
                        std::sort(doc_keys.begin(), doc_keys.end());
                        doc_keys.erase(std::unique(doc_keys.begin(), doc_keys.end()), doc_keys.end());
                    }
                    my_pairs += doc_keys.size();
                    for (uint64_t k : doc_keys) {
                        int sub = static_cast<int>((k >> stripe_shift) & (kSubBuckets - 1));
                        local_b[sub].push_back(k);
                        if (local_b[sub].size() >= 16384) flush_local(sub);
                    }
                }
            }
            for (int b = 0; b < kSubBuckets; ++b) flush_local(b);
            stripe_pairs.fetch_add(my_pairs);
        };

        {
            std::vector<std::thread> pool;
            int n_w = std::min(num_threads, num_shards);
            pool.reserve(n_w);
            for (int t = 0; t < n_w; ++t) pool.emplace_back(scan_worker);
            for (auto& th : pool) th.join();
        }
        total_doc_ngram_pairs += stripe_pairs.load();

        // Sort each sub-bucket in parallel & extract exact df >= min_df keys
        std::atomic<int> next_bucket{0};
        std::atomic<uint64_t> stripe_unique{0};
        std::mutex admit_mu;

        auto sort_worker = [&]() {
            std::vector<uint64_t> local_adm;
            local_adm.reserve(65536);
            uint64_t my_uniq = 0;
            while (true) {
                int b = next_bucket.fetch_add(1);
                if (b >= kSubBuckets) break;
                auto& vec = buckets[b];
                if (vec.empty()) continue;
                std::sort(vec.begin(), vec.end());
                const size_t n = vec.size();
                size_t i = 0;
                while (i < n) {
                    const uint64_t key = vec[i];
                    size_t j = i + 1;
                    while (j < n && vec[j] == key) ++j;
                    ++my_uniq;
                    if (static_cast<int>(j - i) >= min_df) {
                        local_adm.push_back(key);
                    }
                    i = j;
                }
                // Free sub-bucket memory immediately!
                std::vector<uint64_t>().swap(vec);
            }
            stripe_unique.fetch_add(my_uniq);
            if (!local_adm.empty()) {
                std::lock_guard<std::mutex> lk(admit_mu);
                all_admitted_keys.insert(all_admitted_keys.end(), local_adm.begin(), local_adm.end());
            }
        };

        {
            std::vector<std::thread> pool;
            int n_w = std::min(num_threads, kSubBuckets);
            pool.reserve(n_w);
            for (int t = 0; t < n_w; ++t) pool.emplace_back(sort_worker);
            for (auto& th : pool) th.join();
        }
        total_unique_keys += stripe_unique.load();
    }

    // Choose smallest power-of-2 num_slots >= max(min_num_slots, min_slots_per_key * n_admitted)
    const uint64_t n_adm = all_admitted_keys.size();
    uint64_t need_slots = std::max(min_num_slots, std::max<uint64_t>(1ULL << 20, n_adm * min_slots_per_key));
    uint64_t num_slots = 1ULL << 20;
    while (num_slots < need_slots && num_slots < (1ULL << 34)) {
        num_slots <<= 1;
    }

    // Select optimal num_hashes so empirical FPR is strictly < 0.1%:
    // - If bits_per_key >= 32: k = 3 gives FPR <= (1 - exp(-3/32))^3 = 0.072% < 0.1%
    // - Else: k = 7 gives FPR <= (1 - exp(-7/16))^7 = 0.070% < 0.1% (and << 0.01% at 24x!)
    double bits_per_key = n_adm > 0 ? (static_cast<double>(num_slots) / static_cast<double>(n_adm)) : 100.0;
    uint32_t num_hashes = (bits_per_key >= 32.0) ? 3U : 7U;

    std::vector<uint64_t> seeds(num_hashes);
    for (uint32_t h = 0; h < num_hashes; ++h) {
        seeds[h] = seed_base + static_cast<uint64_t>(h) * 0x9E3779B9ULL;
    }

    const size_t n_bytes = static_cast<size_t>(num_slots >> 3);
    std::vector<uint8_t> bloom_bits(n_bytes, 0);
    const uint64_t slot_mask = num_slots - 1ULL;

    // Populate 1-bit static Bloom filter (single-pass atomic-free by stripe or simple single-thread loop:
    // 50M keys * 7 hashes takes ~0.8s single-threaded; even faster with atomic OR across threads!)
    {
        auto* raw_bytes = reinterpret_cast<std::atomic<uint8_t>*>(bloom_bits.data());
        int n_w = std::min(num_threads, 8);
        size_t chunk = (n_adm + n_w - 1) / n_w;
        std::vector<std::thread> pool;
        for (int t = 0; t < n_w; ++t) {
            size_t s0 = t * chunk;
            size_t s1 = std::min<size_t>(n_adm, s0 + chunk);
            if (s0 >= s1) continue;
            pool.emplace_back([&, s0, s1]() {
                for (size_t i = s0; i < s1; ++i) {
                    const uint64_t k = all_admitted_keys[i];
                    for (uint32_t h = 0; h < num_hashes; ++h) {
                        const uint64_t pos = splitmix64_mix(k ^ seeds[h]) & slot_mask;
                        raw_bytes[pos >> 3].fetch_or(
                            static_cast<uint8_t>(1U << (pos & 7ULL)),
                            std::memory_order_relaxed
                        );
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Verify 100.00% recall on sampled admitted keys (up to 500,000 keys)
    uint64_t recall_checked = std::min<uint64_t>(n_adm, 500000ULL);
    uint64_t recall_hits = 0;
    if (recall_checked > 0) {
        uint64_t step = std::max<uint64_t>(1, n_adm / recall_checked);
        uint64_t cnt = 0;
        for (uint64_t i = 0; i < n_adm && cnt < recall_checked; i += step, ++cnt) {
            const uint64_t k = all_admitted_keys[i];
            bool ok = true;
            for (uint32_t h = 0; h < num_hashes; ++h) {
                const uint64_t pos = splitmix64_mix(k ^ seeds[h]) & slot_mask;
                if (((bloom_bits[pos >> 3] >> (pos & 7ULL)) & 1U) == 0U) {
                    ok = false;
                    break;
                }
            }
            if (ok) ++recall_hits;
        }
        recall_checked = cnt;
    }

    // Verify empirical FPR on 1,000,000 deterministic unseen random 64-bit keys
    constexpr uint64_t kFprTrials = 1000000ULL;
    uint64_t fpr_hits = 0;
    uint64_t prng_state = 0x20261229CAFE0001ULL + static_cast<uint64_t>(order_idx) * 0x123456789ABCDEFULL;
    for (uint64_t i = 0; i < kFprTrials; ++i) {
        prng_state += kMul1;
        uint64_t rk = splitmix64_mix(prng_state);
        bool hit = true;
        for (uint32_t h = 0; h < num_hashes; ++h) {
            const uint64_t pos = splitmix64_mix(rk ^ seeds[h]) & slot_mask;
            if (((bloom_bits[pos >> 3] >> (pos & 7ULL)) & 1U) == 0U) {
                hit = false;
                break;
            }
        }
        if (hit) ++fpr_hits;
    }

    // Write raw 1-bit Bloom buffer to disk
    FILE* fp = std::fopen(out_bloom_path, "wb");
    if (!fp) return -4;
    size_t written = std::fwrite(bloom_bits.data(), 1, n_bytes, fp);
    std::fclose(fp);
    if (written != n_bytes) return -5;

    out_res->total_docs = total_docs;
    out_res->total_doc_ngram_pairs = total_doc_ngram_pairs;
    out_res->total_unique_keys = total_unique_keys;
    out_res->admitted_keys = n_adm;
    out_res->num_slots = num_slots;
    out_res->num_hashes = num_hashes;
    out_res->reserved = 0;
    out_res->empirical_fpr = static_cast<double>(fpr_hits) / static_cast<double>(kFprTrials);
    out_res->admitted_recall = recall_checked > 0
        ? (static_cast<double>(recall_hits) / static_cast<double>(recall_checked))
        : 1.0;
    return 0;
}

}  // extern "C"
