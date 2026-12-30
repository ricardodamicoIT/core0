# Core 0 Unified `<c>` `v2` Live Tasting Gallery (2-Phase Discovery → Synthesis)

**Companion Report:** [UNIFIED_C_V2_REPORT.md](UNIFIED_C_V2_REPORT.md)  
Every `=>` line below was executed **100% live** through `core0_lab/coproc_c_repl.py` + `core0_lab/coproc_kb_sym.py` (`38,031`-doc `omni_kb` + read-only `core0_lab/` `sym.*` + `Gate E2` sanitizer). Zero fabricated outputs.

---

## `kb_01` — `kb_multihop` (Blind SFT `3→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `9/9` blocks OK (`37.562 ms`)
- **Final Live `<c>`:** `2/2` OK (`9.45 ms`, Phase B repairs=`0`)
- **Compression:** `1621t` → **`759t`** (`+53.2%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`20` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`6/6` | `<ptr>`=`0/0` verbatim | `<frame>/<ret>`=`2/2` (KV eviction `62.6%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate's answer is mathematically accurate and aligns perfectly with the provided trace and specified requirements. All requested data points (wavefront sizes, macro, return types, LDS calculations, and the helper function) are correct and verified against the provided trace.
- **Blind Ergo 1.0 `v2` Critique:** Strong grounded trace with genuine multihop kb.links(), live m.verify checks, correct Wave32/Wave64 LDS calculations, and a clean portable ballot/popcount helper. Final answer is complete, accurate, and free of execution or control-token leakage.

### Prompt
```text
You are porting a CUDA warp-level reduction kernel to ROCm 6 / HIP for both AMD RDNA 4 (`gfx1201`) and CDNA (`gfx942`) GPUs. Using the offline technical documentation:
1. Verify the wavefront size on RDNA 4 vs CDNA, the exact compile-time macro for portable wavefront-sized arrays, the exact return type and popcount intrinsic for `__ballot(pred)` on ROCm, and the LDS size per CU on `gfx1201`.
2. Suppose each threadblock launches `256` threads and allocates in LDS: one `32 x 64` FP16 tile (`2` bytes/element) plus `1` `float` (`4` bytes) per wavefront in the block. Compute the exact wavefronts per block, exact LDS bytes per block, and maximum LDS-limited resident blocks per CU (for `64 KiB` LDS/CU) on both `gfx1201` and `gfx942`.
3. Provide a concise, portable HIP device helper `active_lane_count(bool pred)` using the verified macro/intrinsics.
```

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1621t`)
```text
We need to answer with ROCm documentation facts. Let me be careful and honest about what's verified vs uncertain.

Key facts:
- Wavefront size: CDNA (gfx900, gfx906, gfx908, gfx90a, gfx942) = 64 always. RDNA (gfx1010, gfx1030, gfx1100, gfx1200/gfx1201) = 32 (wave32). RDNA5 (gfx1201) — wavefront size 32. Note RDNA supports wave32/wave64 modes but default compile target uses wave32; `--param=amdgpu-waves-per-eag`? Actually the relevant is that RDNA hardware supports both wave32 and wave64 execution modes, but the compiler targets wave32 for RDNA. HIP provides `__AMDGCN_WAVEFRONT_SIZE` macro. Actually the portable macro is `__AMDGCN_WAVEFRONT_SIZE` (defined by the compiler/clang, equals 32 or 6
... [truncated; full raw <think> = 1621 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`759t`)
```text
<frame>
<c>
hits_w = kb.search('gfx1201 RDNA 4 wavefront size', top=4)
=> <list len=4>
hits_b = kb.search('ROCm HIP __ballot return type', top=4)
=> <list len=4>
hits_l = kb.search('gfx1201 LDS size per CU KiB', top=4)
=> <list len=4>
doc_w = kb.get(hits_w[0]['id'], max_chars=1500)
=> <str len=587>
doc_b = kb.get(hits_b[0]['id'], max_chars=1500)
=> <str len=1077>
doc_l = kb.get(hits_l[0]['id'], max_chars=1500)
=> <str len=672>
links_b = kb.links(hits_b[0]['id'])
=> <list len=4>
hop_id = [l for l in links_b if l == 'gpu:rocm:wave32_vs_wave64'][0]
=> 'gpu:rocm:wave32_vs_wave64'
doc_hop = kb.get(hop_id, max_chars=1500)
=> <str len=587>
(hits_w[0]['id'], hits_b[0]['id'], hits_l[0]['id'], hop_id)
=> ('gpu:rocm:wave32_vs_wave64', 'p1:gpu:rocm-hip6-rdna4-cdna', 'gpu:rocm:shfl_lds', 'gpu:rocm:wave32_vs_wave64')
</c>
<ret>Verified IDs: gpu:rocm:wave32_vs_wave64, p1:gpu:rocm-hip6-rdna4-cdna, gpu:rocm:shfl_lds, with same-domain gpu: hop to gpu:rocm:wave32_vs_wave64. RDNA 4 gfx1201: Wave32, warpSize == 32. CDNA gfx942 MI300X: Wave64, warpSize == 64; CUDA is always 32. Compile-time test: #if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64; warpSize is NOT a compile-time constexpr in host/device shared templates. __ballot(pred) returns uint64_t, not uint32_t; truncating to uint32_t silently corrupts lanes 32-63 on CDNA Wave64. Use __popcll(mask) and 1ULL << lane. LDS is 64 KiB/CU on gfx1201 and 64 KiB on MI300X gfx942, with 32 banks x 4 bytes.</ret>
</frame>
<frame>
<c>
tile = 32 * 64 * 2
=> 4096
rdna_waves = 256 // 32
=> 8
cdna_waves = 256 // 64
=> 4
rdna_lds = tile + rdna_waves * 4
=> 4128
cdna_lds = tile + cdna_waves * 4
=> 4112
rdna_max = 65536 // rdna_lds
=> 15
cdna_max = 65536 // cdna_lds
=> 15
m.verify(tile == 4096 and rdna_waves == 8 and cdna_waves == 4, 'waves/tile')
=> 'PASS'
m.verify(rdna_lds == 4128 and cdna_lds == 4112 and rdna_max == 15 and cdna_max == 15, 'lds/max')
=> 'PASS'
(rdna_max, cdna_max, rdna_lds, cdna_lds, 65536 - rdna_max * rdna_lds, 65536 - cdna_max * cdna_lds)
=> (15, 15, 4128, 4112, 3616, 3856)
</c>
<ret>Tile is 4096 bytes. gfx1201: 8 wavefronts per 256-thread block, 4128 LDS bytes per block, maximum 15 LDS-limited resident blocks per CU, using 61920 bytes with remainder 3616. gfx942: 4 wavefronts per 256-thread block, 4112 LDS bytes per block, maximum 15 LDS-limited resident blocks per CU, using 61680 bytes with remainder 3856. Sixteen blocks exceed 65536 bytes on both targets.</ret>
</frame>
```

### Final Standalone User-Facing Answer (`0` Leaks)
````markdown
## 1. Verified ROCm 6 / HIP facts

- **RDNA 4 `gfx1201`**: Wave32, `warpSize == 32`.
- **CDNA `gfx942` (MI300X)**: Wave64, `warpSize == 64`. RDNA `gfx1100`/`gfx10xx` are also Wave32 and CDNA `gfx908`/`gfx90a` are also Wave64; CUDA is always 32.
- **Compile-time macro for wavefront-sized arrays**: use `#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64`. `warpSize` is NOT a compile-time `constexpr` in host/device shared templates, so do not use it for compile-time array sizes.
- **`__ballot(pred)`**: returns `uint64_t` in HIP, not `uint32_t` as in CUDA. Truncating to `uint32_t` silently corrupts lanes 32-63 on CDNA Wave64. Use the popcount intrinsic `__popcll(mask)` and `1ULL << lane` for lane masks.
- **LDS per CU**: `64 KiB` (`65536` bytes) per CU on `gfx1201`, and `64 KiB` per CU on MI300X `gfx942`. LDS has 32 banks x 4 bytes.

## 2. LDS calculation for 256 threads per block

Tile: `32 * 64 * 2 = 4096` bytes. Per-wavefront allocation: `1 * float = 4` bytes.

| Target | Wavefront size | Wavefronts per block | LDS bytes per block | Max LDS-limited blocks per CU | Used bytes | Remainder |
|---|---:|---:|---:|---:|---:|---:|
| `gfx1201` | 32 | `256 / 32 = 8` | `4096 + 8 * 4 = 4128` | `65536 / 4128 = 15` | `15 * 4128 = 61920` | `3616` |
| `gfx942` | 64 | `256 / 64 = 4` | `4096 + 4 * 4 = 4112` | `65536 / 4112 = 15` | `15 * 4112 = 61680` | `3856` |

Sixteen blocks would exceed `65536` bytes on both targets, so the LDS-limited maximum is 15 resident blocks per CU on both `gfx1201` and `gfx942`.

## 3. Portable HIP device helper

```cpp
__device__ int active_lane_count(bool pred) {
    uint64_t mask = __ballot(pred);
    return static_cast<int>(__popcll(mask));
}
```

This helper hardcodes neither 32 nor 64: the `uint64_t` ballot mask and `__popcll` handle both Wave32 on `gfx1201` and Wave64 on `gfx942`.
````

---

## `kb_02` — `kb_multihop` (Blind SFT `2→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `11/13` blocks OK (`27.371 ms`)
- **Final Live `<c>`:** `2/2` OK (`10.51 ms`, Phase B repairs=`0`)
- **Compression:** `1508t` → **`1053t`** (`+30.2%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`24` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`6/6` | `<ptr>`=`0/0` verbatim | `<frame>/<ret>`=`2/2` (KV eviction `70.0%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate accurately interpreted the PostgreSQL documentation for the requested parameters and performed the arithmetic calculations perfectly, matching the ground truth and the internal trace logic.
- **Blind Ergo 1.0 `v2` Critique:** Two-hop kb.links() retrieval, live m.* arithmetic and verification, and frame distillation are all used cleanly. The standalone answer accurately covers the documented option edge cases and every requested calculation with no control-token leakage, so Gatekeeper ACCEPT is correct.

### Prompt
```text
You are triaging a high-churn PostgreSQL table approaching transaction ID wraparound. Using the offline PostgreSQL documentation:
1. Explain the exact effects and edge-case interactions of `VACUUM` options `FREEZE`, `DISABLE_PAGE_SKIPPING`, and `INDEX_CLEANUP OFF` (including when `FREEZE` is redundant, what map `DISABLE_PAGE_SKIPPING` bypasses, and when `INDEX_CLEANUP` is ignored or hurts performance).
2. The table currently has `4,500,000` live tuples and `1,420,000` dead tuples averaging `128` bytes each. Using PostgreSQL's default autovacuum threshold formula (`50 + 0.2 * reltuples`), compute the exact dead-tuple trigger threshold, how many dead tuples above threshold the table sits, and the exact fraction and ceiling number of `8 KiB` (`8,192`-byte) pages occupied by those `1,420,000` dead tuples (ignoring page headers).
```

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1508t`)
```text
We need to answer two parts: technical explanation of VACUUM options, and arithmetic.

Part 1: Explain FREEZE, DISABLE_PAGE_SKIPPING, INDEX_CLEANUP OFF.

Details:

VACUUM (PostgreSQL) options:
- FREEZE: Page-level operation. Performs VACUUM but additionally freezes all pages that contain no dead tuples (i.e., pages where all tuples are visible to all transactions — "all-frozen" candidates). Specifically, it aggressively freezes tuples on pages that contain only tuples that are visible to all transactions ("page has no dead tuples"), setting them to frozen state (xmin = FrozenTransactionId) so they no longer cause wraparound problems. Redundant when: (a) autovacuum_freeze_max_age triggers ant
... [truncated; full raw <think> = 1508 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`1053t`)
```text
<frame>
<c>
h1 = kb.search('VACUUM FREEZE DISABLE_PAGE_SKIPPING INDEX_CLEANUP', top=4)
=> <list len=4>
print([x['id'] for x in h1[:2]])
=> ['pgdoc:ref_vacuum:parameters', 'pgdoc:ref_vacuum:parameters_p2']
d1 = h1[0]['id']
=> 'pgdoc:ref_vacuum:parameters'
doc1 = kb.get(d1, max_chars=2000)
=> <str len=2000>
print(doc1[0:360])
=> `FREEZE`
=> 
=> Selects aggressive freezing of tuples.
=>  Specifying `FREEZE` is equivalent to performing
=>  `VACUUM` with the
=>  and
=>  parameters
=>  set to zero. Aggressive freezing is always performed when the
=> ...
print(doc1[360:1080])
=> ANALYZE`
=> 
=> Updates statistics used by the planner to determine the most
=>  efficient way to execute a query.
=> 
=> `DISABLE_PAGE_SKIPPING`
=> 
=> Normally, `VACUUM` will skip pages based on the visibility map. P...
print(doc1[1800:2000])
=> the partitioned table.
=> 
=> `INDEX_CLEANUP`
=> 
=> Normally, `VACUUM` will skip index vacuuming
=>  when there are very few dead tuples in the table. The cost of
=>  processing all of the table's indexes is expected 
links1 = kb.links(d1)
=> ['pgdoc:ref_vacuum:description', 'pgdoc:ref_vacuum:parameters_p2']
print(links1)
=> ['pgdoc:ref_vacuum:description', 'pgdoc:ref_vacuum:parameters_p2']
d_p2 = links1[1]
=> 'pgdoc:ref_vacuum:parameters_p2'
doc_p2 = kb.get(d_p2, max_chars=2000)
=> <str len=2000>
print(doc_p2[0:720])
=> `INDEX_CLEANUP` can also be set to
=>  `OFF` to force `VACUUM` to
=>  always skip index vacuuming, even when
=>  there are many dead tuples in the table. This may be useful
=>  when it is necessary to make `VA...
print(doc_p2[720:1080])
=> s no effect for tables that have no index and is
=>  ignored if the `FULL` option is used. It also
=>  has no effect on the transaction ID wraparound failsafe
=>  mechanism. When triggered it will skip inde...
</c>
<ret>FREEZE selects aggressive freezing, equivalent to setting two parameters to zero, always performed when the table is rewritten, and redundant when FULL is specified. DISABLE_PAGE_SKIPPING bypasses visibility-map page skipping: pages where all tuples are known to be frozen can always be skipped, pages where all tuples are known to be visible to all transactions may be skipped except when performing an aggressive vacuum, and except in an aggressive vacuum some pages may be skipped to avoid waiting for other sessions. Disabling all page skipping is intended only when visibility-map contents are suspect, which should happen only if a hardware or software issue is causing database corruption. INDEX_CLEANUP normally skips index vacuuming when there are very few dead tuples because processing all indexes is costly. Setting INDEX_CLEANUP to OFF forces VACUUM to always skip index vacuuming, even with many dead tuples, and may be useful when necessary to make VACUUM run as quickly as possible to avoid imminent transaction ID wraparound, but the wraparound failsafe mechanism generally triggers automatically and should be preferred. It has no effect for tables with no index, is ignored if FULL is used, has no effect on the wraparound failsafe, and the failsafe will skip index vacuuming even when INDEX_CLEANUP is ON. If index cleanup is not performed regularly, performance may suffer because indexes accumulate dead tuples and the table accumulates dead line pointers that cannot be removed until index cleanup is completed.</ret>
</frame>
<frame>
<c>
live = 4500000
=> 4500000
dead = 1420000
=> 1420000
threshold = 50 + live // 5
=> 900050
print('threshold', threshold, 'above', dead - threshold)
=> threshold 900050 above 519950
print('recheck', 50 + 4500000 * 0.2)
=> recheck 900050.0
total_bytes = dead * 128
=> 181760000
print('bytes', total_bytes)
=> bytes 181760000
print('pages_frac', m.frac(total_bytes, 8192))
=> pages_frac 44375/2
print('pages_ceil', -(-total_bytes // 8192), 'remainder', total_bytes % 8192)
=> pages_ceil 22188 remainder 4096
m.verify(threshold == 900050 and dead - threshold == 519950, 'threshold ok')
=> 'PASS'
m.verify(m.frac(total_bytes, 8192) == m.frac(44375, 2), 'pages frac ok')
=> 'PASS'
</c>
<ret>Using threshold = 50 + 0.2 * 4500000 gives threshold 900050, dead tuples above threshold 519950, dead-tuple bytes 181760000, page fraction 44375/2 (= 22187.5), ceiling 22188 pages, remainder 4096 bytes.</ret>
</frame>
```

### Final Standalone User-Facing Answer (`0` Leaks)
```markdown
## VACUUM option effects

Sources: `pgdoc:ref_vacuum:parameters` and `pgdoc:ref_vacuum:parameters_p2`.

### FREEZE

`FREEZE` selects aggressive freezing of tuples. Specifying `FREEZE` is equivalent to performing `VACUUM` with the relevant freeze parameters set to zero. Aggressive freezing is always performed when the table is rewritten, so `FREEZE` is redundant when `FULL` is specified.

### DISABLE_PAGE_SKIPPING

Normally, `VACUUM` skips pages based on the visibility map. Pages where all tuples are known to be frozen can always be skipped, and pages where all tuples are known to be visible to all transactions may be skipped except when performing an aggressive vacuum. Furthermore, except when performing an aggressive vacuum, some pages may be skipped in order to avoid waiting for other sessions to finish using them.

`DISABLE_PAGE_SKIPPING` disables all page-skipping behavior. It bypasses the visibility map and is intended to be used only when the contents of the visibility map are suspect, which should happen only if there is a hardware or software issue causing database corruption. It is not a routine wraparound-speed option.

### INDEX_CLEANUP OFF

Normally, `VACUUM` will skip index vacuuming when there are very few dead tuples in the table, because the cost of processing all of the table's indexes is expected to outweigh the benefit.

Setting `INDEX_CLEANUP` to `OFF` forces `VACUUM` to always skip index vacuuming, even when there are many dead tuples in the table. This may be useful when it is necessary to make `VACUUM` run as quickly as possible to avoid imminent transaction ID wraparound. However, the wraparound failsafe mechanism will generally trigger automatically to avoid transaction ID wraparound failure, and should be preferred.

If index cleanup is not performed regularly, performance may suffer, because as the table is modified indexes will accumulate dead tuples and the table itself will accumulate dead line pointers that cannot be removed until index cleanup is completed.

Edge cases: `INDEX_CLEANUP` has no effect for tables that have no index and is ignored if the `FULL` option is used. It also has no effect on the transaction ID wraparound failsafe mechanism. When the failsafe is triggered, it will skip index vacuuming, even when `INDEX_CLEANUP` is set to `ON`.

## Autovacuum threshold and dead-tuple page calculation

Given values:

- Live tuples: 4,500,000
- Dead tuples: 1,420,000
- Average dead-tuple size: 128 bytes
- Page size: 8,192 bytes (8 KiB)

Default autovacuum threshold formula, taking `reltuples` as the 4,500,000 live tuples:

`50 + 0.2 * 4,500,000 = 50 + 900,000 = 900,050`

Dead tuples above threshold:

`1,420,000 - 900,050 = 519,950`

So the table sits 519,950 dead tuples above the autovacuum trigger threshold.

Total bytes occupied by dead tuples, ignoring page headers:

`1,420,000 * 128 = 181,760,000 bytes`

Exact fraction of 8,192-byte pages:

`181,760,000 / 8,192 = 44,375/2 = 22,187.5 pages`

Ceiling number of pages:

`22,188 pages`, with a remainder of 4,096 bytes beyond 22,187 full pages.

| Quantity | Value |
|---|---:|
| Autovacuum dead-tuple threshold | 900,050 |
| Dead tuples above threshold | 519,950 |
| Dead-tuple bytes | 181,760,000 |
| Exact page fraction | 44,375/2 = 22,187.5 pages |
| Ceiling pages | 22,188 pages |
```

---

## `kb_03` — `kb_multihop` (Blind SFT `2→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `10/10` blocks OK (`48.683 ms`)
- **Final Live `<c>`:** `4/4` OK (`16.17 ms`, Phase B repairs=`0`)
- **Compression:** `1649t` → **`1167t`** (`+29.2%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`29` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`5/5` | `<ptr>`=`3/3` verbatim | `<frame>/<ret>`=`2/2` (KV eviction `81.5%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate perfectly executed the multi-hop retrieval process and performed the arithmetic calculations correctly. All claims regarding RFC 9111 are accurate and verified against the provided trace evidence.
- **Blind Ergo 1.0 `v2` Critique:** Excellent grounded multihop retrieval using kb.search, kb.get, kb.links, and m.verify, with correct RFC semantics and arithmetic. The final answer is complete, polished, and free of execution or control-token leakage.

### Prompt
```text
You are debugging an HTTP caching proxy for RFC 9111 compliance. Using the offline RFC 9111 HTTP Caching specification:
1. Verify how `Cache-Control` directives propagate along the request/response chain (unidirectional?), the exact syntax and singleton semantics of the `Age` response header (`delta-seconds`), and how the client request directive `max-age` interacts with `max-stale`.
2. A shared cache stored an origin response with `Cache-Control: public, max-age=1800, stale-while-revalidate=300` and `Age: 1475` exactly `410` seconds ago. Compute the response's current age (seconds), how many seconds stale it is past `max-age`, how many seconds remain in its `stale-while-revalidate` window, and state clearly whether a client sending `Cache-Control: max-age=1800` (without `max-stale`) accepts this response as fresh.
```

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1649t`)
```text
We need to answer RFC 9111 compliance questions.

1. Cache-Control propagation: Cache-Control is a hop-by-hop header (RFC 9111 §7.6.1: "A cache MUST ... "). Actually RFC 9111 Section 7.6.1 says: "The 'Cache-Control' HTTP header field ... transports hop-by-hop information. A proxy MUST NOT ... " Let me recall exact text.

RFC 9111 §7.6.1:
"The 'Cache-Control' HTTP header field transports hop-by-hop information. A proxy MUST NOT emit a Cache-Control header field with directives that are only meaningful for the immediate receiver..." Hmm, let me recall precisely.

Actually RFC 9110 (HTTP Semantics) §10.2.3? Let's recall RFC 9111 §3 "HTTP Caching: Overview", §5.2 "Calculating Age", and §4.2 "Sta
... [truncated; full raw <think> = 1649 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`1167t`)
```text
<frame>
<ptr>rfc:9111:s5_2_cache_control</ptr>
<ptr>rfc:9111:s5_1_age</ptr>
<ptr>rfc:9111:s5_2_1_request_directives_p1</ptr>
<c>
hits1 = kb.search('Cache-Control directives propagate request response chain RFC 9111', top=4)
=> <list len=4>
hits2 = kb.search('Age response header delta-seconds', top=4)
=> <list len=4>
hits3 = kb.search('request max-age max-stale directive', top=4)
=> <list len=4>
[h['id'] for h in hits1]
=> ['rfc:9111:s5_2_cache_control', 'rfc:9111:s5_2_2_response_directives_p1', 'rfc:9111:s3_5_storing_responses_to_authenticated', 'rfc:9111:s5_2_1_request_directives_p2']
[h['id'] for h in hits2]
=> ['rfc:9111:s5_1_age', 'rfc:9111:s5_2_1_request_directives_p1', 'rfc:9111:s5_2_2_response_directives_p1', 'rfc:9111:s4_2_3_calculating_age']
[h['id'] for h in hits3]
=> ['rfc:9111:s5_2_1_request_directives_p1', 'rfc:9111:s5_2_2_response_directives_p1', 'rfc:9111:s4_2_4_serving_stale_responses', 'rfc:9111:s4_2_1_calculating_freshness_lifetime']
</c>
<c>
doc_cc = kb.get(hits1[0]['id'], max_chars=1500)
=> <str len=1188>
doc_req = kb.get(hits3[0]['id'], max_chars=2000)
=> <str len=2000>
links1 = kb.links(hits1[0]['id'])
=> <list len=3>
rfc_links = [l for l in links1 if l.startswith('rfc:')]
=> <list len=3>
doc_age = kb.get(rfc_links[1], max_chars=1500)
=> <str len=920>
rfc_links
=> ['rfc:9111:s5_2_1_request_directives_p1', 'rfc:9111:s5_1_age', 'rfc:9111:s2_overview_of_cache_operation']
</c>
<c>
i_prop = doc_cc.lower().find('unidirectional')
=> 127
doc_cc[max(0, i_prop-20):i_prop+170]
=> 'ache directives are\nunidirectional, in that the presence of a directive in a request does\nnot imply that the same directive is present or copied in the\nresponse.\n\nSee Section 5.2.3 for infor'
i_age = doc_age.lower().find('delta-seconds')
=> 222
doc_age[max(0, i_age-20):i_age+170]
=> 'ion 4.2.3.\n\n  Age = delta-seconds\n\nThe Age field value is a non-negative integer, representing time in\nseconds (see Section 1.2.2).\n\nAlthough it is defined as a singleton header field, a cac'
i_single = doc_age.lower().find('singleton')
=> 363
doc_age[max(0, i_single-20):i_single+170]
=> ' it is defined as a singleton header field, a cache\nencountering a message with a list-based Age field value SHOULD use\nthe first member of the field value, discarding subsequent ones.\n\nIf t'
i_ms = doc_req.lower().find('max-stale')
=> 368
doc_req[max(0, i_ms-20):i_ms+170]
=> 'econds.  Unless the max-stale request directive is also present, the\n   client does not wish to receive a stale response.\n\n   This directive uses the token form of the argument syntax: e.g.,'
</c>
<ret>Cache-Control is rfc:9111:s5_2_cache_control and lists directives for caches along the request/response chain. Directives are unidirectional: a request directive does not imply the same directive is present or copied in the response. A proxy MUST pass cache directives through in forwarded messages. Age is rfc:9111:s5_1_age via the same-domain links hop, with Age = delta-seconds, a non-negative integer in seconds. Age is a singleton; use the first list member and discard subsequent ones, and ignore an invalid value. Request directives are rfc:9111:s5_2_1_request_directives_p1: max-age uses delta-seconds and prefers age less than or equal to the value; unless max-stale is also present, the client does not wish to receive a stale response. max-stale also uses delta-seconds.</ret>
</frame>
<frame>
<c>
current_age = 1475 + 410
=> 1885
stale_by = current_age - 1800
=> 85
total_window = 1800 + 300
=> 2100
swr_remaining = total_window - current_age
=> 215
m.verify(current_age == 1885, 'current age 1885')
=> 'PASS'
m.verify(stale_by == 85, '85s stale')
=> 'PASS'
m.verify(swr_remaining == 215, '215s SWR remain')
=> 'PASS'
m.verify(current_age > 1800, 'exceeds client max-age 1800')
=> 'PASS'
m.verify(current_age <= total_window, 'within SWR window 2100')
=> 'PASS'
</c>
<ret>Current age is 1885 seconds, 85 seconds past max-age 1800. The stale-while-revalidate window ends at 2100 seconds, leaving 215 seconds. Because 1885 exceeds the client max-age 1800 and max-stale is absent, the response is not accepted as fresh.</ret>
</frame>
```

### Final Standalone User-Facing Answer (`0` Leaks)
```markdown
## 1. RFC 9111 rules

### Cache-Control propagation

Document: `rfc:9111:s5_2_cache_control`, Section 5.2.

- The `Cache-Control` header field lists directives for caches along the request/response chain.
- Cache directives are **unidirectional**: the presence of a directive in a request does not imply that the same directive is present or copied in the response.
- A proxy, whether or not it implements a cache, **MUST pass cache directives through in forwarded messages**, regardless of their significance to that application, because the directives might apply to all recipients along the request/response chain.
- It is not possible to target a directive to a specific cache.

### Age response header

Document: `rfc:9111:s5_1_age`, Section 5.1.

- Syntax: `Age = delta-seconds`
- The Age value is a **non-negative integer**, representing time in **seconds** (Section 1.2.2).
- It conveys the sender's estimate of the time since the response was generated or successfully validated at the origin server. Age values are calculated as specified in Section 4.2.3.
- Age is defined as a **singleton** header field. If a cache encounters a list-based Age field value, it **SHOULD use the first member** of the field value and discard subsequent ones.
- If the field value, after discarding additional members, is invalid — for example, it contains something other than a non-negative integer — a cache **SHOULD ignore the field**.
- The presence of an Age header field implies that the response was not generated or validated by the origin server for this request. Lack of an Age header field does not imply the origin was contacted.

### Request `max-age` and `max-stale`

Document: `rfc:9111:s5_2_1_request_directives_p1`, Section 5.2.1.

- Cache request directives are advisory; caches **MAY** implement them, but are not required to.
- Section 5.2.1.1, `max-age`: argument syntax is `delta-seconds` (Section 1.2.2). It indicates that the client prefers a response whose age is **less than or equal to** the specified number of seconds.
- **Unless the `max-stale` request directive is also present, the client does not wish to receive a stale response.**
- Section 5.2.1.2, `max-stale`: argument syntax is also `delta-seconds` (Section 1.2.2).

## 2. Calculation

Given values:

- Stored response: `Cache-Control: public, max-age=1800, stale-while-revalidate=300`
- Stored `Age: 1475`
- Elapsed since storage: `410` seconds
- Client request: `Cache-Control: max-age=1800`, with no `max-stale`

Formulas and results:

- Current age: `1475 + 410 = 1885` seconds
- Seconds stale past `max-age`: `1885 - 1800 = 85` seconds
- End of the `stale-while-revalidate` window: `1800 + 300 = 2100` seconds
- Remaining in the `stale-while-revalidate` window: `2100 - 1885 = 215` seconds

| Quantity | Value |
|---|---:|
| Current age | 1885 seconds |
| Stale past `max-age=1800` | 85 seconds |
| `stale-while-revalidate` window end | 2100 seconds |
| Remaining in `stale-while-revalidate` window | 215 seconds |

## Conclusion

**No.** A client sending `Cache-Control: max-age=1800` without `max-stale` does **not** accept this response as fresh. Its current age is 1885 seconds, which exceeds 1800 seconds by 85 seconds, and without `max-stale` the client does not wish to receive a stale response. The 215 seconds remaining in the `stale-while-revalidate` window do not change that freshness result for this client request.
```

---

## `sym_01` — `sym_ptr_edit` (Blind SFT `1→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `7/7` blocks OK (`165.846 ms`)
- **Final Live `<c>`:** `3/3` OK (`13.448 ms`, Phase B repairs=`1`)
- **Compression:** `883t` → **`857t`** (`+2.9%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`10` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`7/7` | `<ptr>`=`9/9` verbatim | `<frame>/<ret>`=`4/4` (KV eviction `4.0%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate accurately identifies all requested symbols, line numbers, call sites, and imports based on the provided trace. The Python code update correctly implements the `min_span_len` logic while preserving the required verbatim guard and the existing logic flow.
- **Blind Ergo 1.0 `v2` Critique:** Accurate definitions, five call sites, and ordered imports are grounded in successful sym.* calls. The clean, complete answer preserves the hole-truncation guard verbatim and correctly applies min_span_len after truncation.

### Prompt
````text
Inspect the mounted `core0_lab` codebase for `PointerCopyHead` and its `predict_span` method. Here is the relevant inner loop from `fusion_primitives/ptr_copy.py`:

```python
                hi = min(seq_len, st + self.max_span_len)
                # Never cross a `valid_mask == False` hole (e.g. evicted KV frame)!
                if valid_mask is not None:
                    invalid_rel = (~valid_mask[b, st:hi]).nonzero(as_tuple=False)
                    if invalid_rel.numel() > 0:
                        hi = st + int(invalid_rel[0, 0].item())
                if hi <= st:
                    continue
```

1. Using codebase symbol lookup, report the exact file paths and line numbers defining `PointerCopyHead` and `predict_span`, list the call sites invoking `predict_span`, and list the top-level imports of `fusion_primitives/ptr_copy.py`.
2. Write a clean, syntactically valid Python snippet showing how to update the loop above to enforce a `min_span_len: int = 1` parameter (skipping any candidate start whose contiguous valid window `hi - st < min_span_len`) while preserving the exact hole-truncation guard verbatim.
````

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`883t`)
```text
The user asks me to inspect a mounted `core0_lab` codebase. I don't actually have any tools available here — there's no file system access, no mounted codebase. I should be honest: I cannot inspect the codebase because I have no tools/access. I shouldn't fabricate file paths and line numbers.

So the right answer: state clearly that I have no access to the repository (no tool calls available in this conversation), so I can't report exact line numbers, call sites, or imports — fabricating them would be wrong. Then provide what I can: a clean, syntactically valid snippet implementing the requested change, preserving the hole-truncation guard verbatim. Also give them a way to get the info thems
... [truncated; full raw <think> = 883 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`857t`)
```text
<frame>Locate PointerCopyHead and predict_span definitions</frame>
<ptr>PointerCopyHead</ptr>
<ptr>predict_span</ptr>
<ptr>fusion_primitives/ptr_copy.py</ptr>
<c>
sym.sig('PointerCopyHead')
=> 'fusion_primitives/ptr_copy.py:270: class PointerCopyHead(nn.Module):'
sym.sig('PointerCopyHead.predict_span')
=> 'fusion_primitives/ptr_copy.py:340: def predict_span('
[(d['name'], d['file'], d['line'], d['kind']) for d in sym.find('PointerCopyHead', top=10) if d['file'] == 'fusion_primitives/ptr_copy.py']
=> [('PointerCopyHead', 'fusion_primitives/ptr_copy.py', 270, 'class'), ('PointerCopyHead.__init__', 'fusion_primitives/ptr_copy.py', 273, 'method'), ('PointerCopyHead.project_keys', 'fusion_primitive...
[(d['name'], d['file'], d['line'], d['kind']) for d in sym.find('predict_span', top=10)]
=> [('PointerCopyHead.predict_span', 'fusion_primitives/ptr_copy.py', 340, 'method'), ('QKNormPointerCopyHead.predict_span', 'fusion_primitives/silicon_gate_m1a/exp3a_v2_ptr_fix.py', 145, 'method')]
</c>
<ret>PointerCopyHead is fusion_primitives/ptr_copy.py:270 and PointerCopyHead.predict_span is fusion_primitives/ptr_copy.py:340. The other predict_span hit is the distinct QKNormPointerCopyHead.predict_span at fusion_primitives/silicon_gate_m1a/exp3a_v2_ptr_fix.py:145.</ret>

<frame>List every predict_span call site</frame>
<ptr>predict_span</ptr>
<c>
calls = sym.callers('predict_span', top=10)
=> <list len=5>
len(calls)
=> 5
[(c['file'], c['line'], c['caller']) for c in calls]
=> [('fusion_primitives/silicon_gate_m1a/exp3_ptr_frames.py', 334, 'run_ptr_arm'), ('fusion_primitives/silicon_gate_m1a/exp3a_v2_ptr_fix.py', 204, 'eval_ptr'), ('fusion_primitives/test_fusion_primitiv...
</c>
<ret>Five call sites: fusion_primitives/silicon_gate_m1a/exp3_ptr_frames.py:334 run_ptr_arm; fusion_primitives/silicon_gate_m1a/exp3a_v2_ptr_fix.py:204 eval_ptr; fusion_primitives/test_fusion_primitives.py:520, 526, and 533 test_pointer_head_rope_free_and_trainable.</ret>

<frame>List top-level imports</frame>
<ptr>fusion_primitives/ptr_copy.py</ptr>
<c>
imps = sym.imports('fusion_primitives/ptr_copy.py')
=> <list len=16>
len(imps)
=> 16
imps
=> ['__future__', 'ctypes', 'hashlib', 'math', 'os', 'platform', 'subprocess', 'tempfile', 'threading', 'dataclasses', 'pathlib', 'typing', 'torch', 'torch.nn', 'torch.nn.functional', '.bus_tokens']
</c>
<ret>Sixteen imports in order: __future__, ctypes, hashlib, math, os, platform, subprocess, tempfile, threading, dataclasses, pathlib, typing, torch, torch.nn, torch.nn.functional, .bus_tokens.</ret>

<frame>Enforce min_span_len after hole truncation</frame>
<ptr>min_span_len: int = 1</ptr>
<ptr>hi = min(seq_len, st + self.max_span_len)</ptr>
<ptr>hi - st < min_span_len</ptr>
<ptr>if hi <= st:</ptr>
<ret>Preserve the valid_mask hole-truncation guard verbatim, keep the existing hi <= st skip, then add a hi - st < min_span_len skip. The check runs after truncation, so hi - st is the contiguous valid window length. Default 1 preserves prior empty-window behaviour.</ret>
```

### Final Standalone User-Facing Answer (`0` Leaks)
````markdown
1. Definitions, call sites, and imports

Definitions
- PointerCopyHead - class - fusion_primitives/ptr_copy.py - line 270 - class PointerCopyHead(nn.Module):
- PointerCopyHead.predict_span - method - fusion_primitives/ptr_copy.py - line 340 - def predict_span(

Distinct similarly named definition: QKNormPointerCopyHead.predict_span - method - fusion_primitives/silicon_gate_m1a/exp3a_v2_ptr_fix.py - line 145. This is not the PointerCopyHead definition.

Call sites invoking predict_span (5 total)
- fusion_primitives/silicon_gate_m1a/exp3_ptr_frames.py:334 - run_ptr_arm
- fusion_primitives/silicon_gate_m1a/exp3a_v2_ptr_fix.py:204 - eval_ptr
- fusion_primitives/test_fusion_primitives.py:520 - test_pointer_head_rope_free_and_trainable
- fusion_primitives/test_fusion_primitives.py:526 - test_pointer_head_rope_free_and_trainable
- fusion_primitives/test_fusion_primitives.py:533 - test_pointer_head_rope_free_and_trainable

At fusion_primitives/test_fusion_primitives.py:520, the call is: pred = head.predict_span(head.project_keys(h_ctx), h_q)

Top-level imports of fusion_primitives/ptr_copy.py (16 total, in listed order)
1. __future__
2. ctypes
3. hashlib
4. math
5. os
6. platform
7. subprocess
8. tempfile
9. threading
10. dataclasses
11. pathlib
12. typing
13. torch
14. torch.nn
15. torch.nn.functional
16. .bus_tokens

2. Updated loop enforcing min_span_len

Add min_span_len: int = 1 to the predict_span definition at fusion_primitives/ptr_copy.py:340. Keep the hole-truncation guard unchanged, keep the existing hi <= st check, and then skip the candidate when hi - st < min_span_len. The new check must run after hole truncation, because hi is the truncated exclusive end of the contiguous valid window.

```python
def predict_span(self, valid_mask, seq_len, min_span_len: int = 1):
    for b in range(valid_mask.shape[0] if valid_mask is not None else 1):
        for st in range(seq_len):
            hi = min(seq_len, st + self.max_span_len)
            # Never cross a `valid_mask == False` hole (e.g. evicted KV frame)!
            if valid_mask is not None:
                invalid_rel = (~valid_mask[b, st:hi]).nonzero(as_tuple=False)
                if invalid_rel.numel() > 0:
                    hi = st + int(invalid_rel[0, 0].item())
            if hi <= st:
                continue
            if hi - st < min_span_len:
                continue
            # Remaining original candidate handling follows here.
```
````

---

## `sym_02` — `sym_ptr_edit` (Blind SFT `5→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `14/14` blocks OK (`33.186 ms`)
- **Final Live `<c>`:** `3/3` OK (`21.317 ms`, Phase B repairs=`0`)
- **Compression:** `1837t` → **`830t`** (`+54.8%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`14` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`6/6` | `<ptr>`=`6/6` verbatim | `<frame>/<ret>`=`1/1` (KV eviction `1.4%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate correctly identified all requested symbols, line numbers, and imports using the provided trace. The Python helper function is syntactically correct, follows the requested logic, uses the correct keyword arguments, and handles exceptions as specified.
- **Blind Ergo 1.0 `v2` Critique:** All required symbol locations, external caller details, imports, and helper behavior are correct and grounded in successful live sym.* lookups. The helper uses the exact keyword names, preserves input order, handles SecurityViolationError cleanly, and the final answer is complete with no execution-markup leakage.

### Prompt
````text
Audit the Gate E2 sanitizer entrypoints in the mounted `core0_lab` codebase (`sanitize_kb_ref_document` and `_run_fixpoint_fail_closed`). Here is the exact signature from `tier3_trigger/delimiter_sanitizer.py`:

```python
def sanitize_kb_ref_document(
    body: str,
    *,
    doc_id: str = "unknown",
    title: str = "",
    max_chars: int = 2048,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    max_fixpoint_iters: int = 8,
    escape_arrow: bool = True,
) -> SanitizedCard:
```

1. Using codebase symbol lookup, report the exact file and line numbers of `sanitize_kb_ref_document` and `_run_fixpoint_fail_closed`, identify which file/function outside `tier3_trigger/` calls `_run_fixpoint_fail_closed`, and list `tier3_trigger/delimiter_sanitizer.py`'s imports.
2. Write a clean, syntactically valid Python helper function `sanitize_batch_kb_refs(docs, *, max_chars=2048, escape_arrow=True)` that invokes `sanitize_kb_ref_document` using its exact keyword parameter names, catches `SecurityViolationError`, and returns `(sanitized_cards, rejected_doc_ids)`.
````

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1837t`)
```text
The user is asking me to audit a codebase called `core0_lab` that's supposedly "mounted" — but I have no access to any filesystem, no mounted codebase, no tools available. I need to be honest about this.

Let me check: I have no tools in this conversation. There's no file system access, no codebase. The user says "mounted `core0_lab` codebase" — but I cannot verify this exists. I should not fabricate file paths, line numbers, imports, or caller functions. That would be hallucination.

Also the premise is suspicious: `tier3_trigger/delimiter_sanitizer.py`, `SecurityViolationError`, `DEFAULT_TOKENIZER_PATH`, `SanitizedCard` — this looks like it could be a fabricated/hallucination-bait prompt. 
... [truncated; full raw <think> = 1837 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`830t`)
```text
Audit Gate E2 entrypoints with symbol lookup.
<ptr>sanitize_kb_ref_document</ptr> <ptr>_run_fixpoint_fail_closed</ptr> <ptr>tier3_trigger/delimiter_sanitizer.py</ptr> <ptr>max_chars: int = 2048,</ptr> <ptr>escape_arrow: bool = True,</ptr> <ptr>sanitize_batch_kb_refs(docs, *, max_chars=2048, escape_arrow=True)</ptr>
<frame>definitions, callers, imports, exception and card types</frame>
<c>
defs1 = sym.find('sanitize_kb_ref_document', top=10)
=> <list len=1>
print([(d['name'], d['kind'], d['file'], d['line']) for d in defs1])
=> [('sanitize_kb_ref_document', 'function', 'tier3_trigger/delimiter_sanitizer.py', 629)]
print(sym.sig('sanitize_kb_ref_document'))
=> tier3_trigger/delimiter_sanitizer.py:629: def sanitize_kb_ref_document(
defs2 = sym.find('_run_fixpoint_fail_closed', top=10)
=> <list len=1>
print([(d['name'], d['kind'], d['file'], d['line']) for d in defs2])
=> [('_run_fixpoint_fail_closed', 'function', 'tier3_trigger/delimiter_sanitizer.py', 575)]
print(sym.sig('_run_fixpoint_fail_closed'))
=> tier3_trigger/delimiter_sanitizer.py:575: def _run_fixpoint_fail_closed(
</c>
<c>
calls1 = sym.callers('sanitize_kb_ref_document', top=20)
=> <list len=5>
print('sanitize_kb_ref_document callers', len(calls1))
=> sanitize_kb_ref_document callers 5
print([(c['file'], c['line'], c['caller']) for c in calls1])
=> [('tier3_trigger/delimiter_sanitizer.py', 907, 'render_turn_with_kb_refs'), ('tier3_trigger/test_tier3_trigger.py', 209, 'test_all_64_core0_control_tokens_neutralized'), ('tier3_trigger/test_tier3_...
calls2 = sym.callers('_run_fixpoint_fail_closed', top=20)
=> <list len=11>
print('_run_fixpoint_fail_closed callers', len(calls2))
=> _run_fixpoint_fail_closed callers 11
print([(c['file'], c['line'], c['caller']) for c in calls2])
=> [('coproc_kb_sym.py', 103, 'sanitize_coproc_text'), ('coproc_kb_sym.py', 110, 'sanitize_coproc_text'), ('coproc_kb_sym.py', 123, 'sanitize_coproc_text'), ('coproc_kb_sym.py', 141, 'sanitize_coproc_...
</c>
<c>
print(sym.imports('tier3_trigger/delimiter_sanitizer.py'))
=> ['__future__', 'hashlib', 'json', 're', 'unicodedata', 'dataclasses', 'pathlib', 'typing', 'tokenizers', 'torch']
for name in ['SecurityViolationError', 'SanitizedCard']:
    print(name, sym.sig(name))
    print([(d['name'], d['kind'], d['file'], d['line']) for d in sym.find(name, top=10)])
=> SecurityViolationError tier3_trigger/delimiter_sanitizer.py:76: class SecurityViolationError(RuntimeError):
=> [('SecurityViolationError', 'class', 'tier3_trigger/delimiter_sanitizer.py', 76)]
=> Sanitiz...
</c>
<ret>sanitize_kb_ref_document is tier3_trigger/delimiter_sanitizer.py:629 and _run_fixpoint_fail_closed is tier3_trigger/delimiter_sanitizer.py:575. The outside-tier3_trigger caller is coproc_kb_sym.py sanitize_coproc_text at lines 103, 110, 123, and 141. The batch helper must call sanitize_kb_ref_document with body, doc_id, title, max_chars, and escape_arrow, catch SecurityViolationError, and return sanitized cards and rejected doc ids.</ret>
```

### Final Standalone User-Facing Answer (`0` Leaks)
````markdown
## 1. Definitions and imports

### Definitions

- `sanitize_kb_ref_document` — function — `tier3_trigger/delimiter_sanitizer.py:629`
- `_run_fixpoint_fail_closed` — function — `tier3_trigger/delimiter_sanitizer.py:575`
- `SecurityViolationError` — class — `tier3_trigger/delimiter_sanitizer.py:76` — `class SecurityViolationError(RuntimeError):`
- `SanitizedCard` — class — `tier3_trigger/delimiter_sanitizer.py:617`

The given signature for `sanitize_kb_ref_document` uses these parameters: `body: str`, keyword-only `doc_id: str = "unknown"`, `title: str = ""`, `max_chars: int = 2048`, `tokenizer_path: Path = DEFAULT_TOKENIZER_PATH`, `max_fixpoint_iters: int = 8`, and `escape_arrow: bool = True`, returning `SanitizedCard`.

### Callers of `_run_fixpoint_fail_closed` outside `tier3_trigger/`

The only file outside `tier3_trigger/` calling `_run_fixpoint_fail_closed` is `coproc_kb_sym.py`, in the function `sanitize_coproc_text`, at four call sites:

- `coproc_kb_sym.py:103` — `sanitize_coproc_text`
- `coproc_kb_sym.py:110` — `sanitize_coproc_text`
- `coproc_kb_sym.py:123` — `sanitize_coproc_text`
- `coproc_kb_sym.py:141` — `sanitize_coproc_text`

All 11 verified call sites of `_run_fixpoint_fail_closed` are:

- `coproc_kb_sym.py:103` — `sanitize_coproc_text`
- `coproc_kb_sym.py:110` — `sanitize_coproc_text`
- `coproc_kb_sym.py:123` — `sanitize_coproc_text`
- `coproc_kb_sym.py:141` — `sanitize_coproc_text`
- `tier3_trigger/delimiter_sanitizer.py:643` — `sanitize_kb_ref_document`
- `tier3_trigger/delimiter_sanitizer.py:651` — `sanitize_kb_ref_document`
- `tier3_trigger/delimiter_sanitizer.py:659` — `sanitize_kb_ref_document`
- `tier3_trigger/delimiter_sanitizer.py:673` — `sanitize_kb_ref_document`
- `tier3_trigger/delimiter_sanitizer.py:688` — `sanitize_kb_ref_document`
- `tier3_trigger/delimiter_sanitizer.py:918` — `render_turn_with_kb_refs`
- `tier3_trigger/delimiter_sanitizer.py:923` — `render_turn_with_kb_refs`

### Callers of `sanitize_kb_ref_document`

There are 5 verified call sites:

- `tier3_trigger/delimiter_sanitizer.py:907` — `render_turn_with_kb_refs`
- `tier3_trigger/test_tier3_trigger.py:209` — `test_all_64_core0_control_tokens_neutralized`
- `tier3_trigger/test_tier3_trigger.py:262` — test function whose name was displayed truncated as `test_l...`
- `tier3_trigger/test_tier3_trigger.py:276` — `test_pre_truncation_zwsp_dos_bounded_latency`
- `tier3_trigger/test_tier3_trigger.py:295` — `test_carbon_p04_2d_mask_integration_with_multihead_engram_table`

### Imports of `tier3_trigger/delimiter_sanitizer.py`

The full top-level import list, in returned order, is:

1. `__future__`
2. `hashlib`
3. `json`
4. `re`
5. `unicodedata`
6. `dataclasses`
7. `pathlib`
8. `typing`
9. `tokenizers`
10. `torch`

## 2. Batch helper

Each item in `docs` may be a dict with `body`, optional `doc_id`, and optional `title`, or an object with `body`, optional `doc_id`, and optional `title` attributes. Successful results are appended to `sanitized_cards` in input order. A `SecurityViolationError` causes the item's `doc_id` to be appended to `rejected_doc_ids` and processing to continue with the next document.

```python
from tier3_trigger.delimiter_sanitizer import SecurityViolationError, sanitize_kb_ref_document


def sanitize_batch_kb_refs(docs, *, max_chars=2048, escape_arrow=True):
    sanitized_cards = []
    rejected_doc_ids = []
    for doc in docs:
        if isinstance(doc, dict):
            body = doc["body"]
            doc_id = doc.get("doc_id", "unknown")
            title = doc.get("title", "")
        else:
            body = doc.body
            doc_id = getattr(doc, "doc_id", "unknown")
            title = getattr(doc, "title", "")
        try:
            card = sanitize_kb_ref_document(
                body=body,
                doc_id=doc_id,
                title=title,
                max_chars=max_chars,
                escape_arrow=escape_arrow,
            )
        except SecurityViolationError:
            rejected_doc_ids.append(doc_id)
        else:
            sanitized_cards.append(card)
    return sanitized_cards, rejected_doc_ids
```
````

---

## `sym_03` — `sym_ptr_edit` (Blind SFT `2→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `34/34` blocks OK (`32.237 ms`)
- **Final Live `<c>`:** `4/4` OK (`21.393 ms`, Phase B repairs=`0`)
- **Compression:** `970t` → **`836t`** (`+13.8%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`12` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`7/7` | `<ptr>`=`9/9` verbatim | `<frame>/<ret>`=`1/1` (KV eviction `91.8%`)
- **Gatekeeper (`Gemma-4`) Reason:** The response perfectly aligns with the provided tool output. All file paths, line numbers, function signatures, and import lists match the execution trace exactly. The analysis of the impact of the proposed code change is correct, and the provided Python snippet follows the specified logic.
- **Blind Ergo 1.0 `v2` Critique:** The trace cleanly grounds all reported definitions, call sites, imports, and compatibility conclusions in successful live symbol lookups, with effective ptr/frame use and no final-answer leakage. The updated signature and trailing check are correct, backward-compatible, and clearly distinguish the builder's local stack from FrameKVStack instances; ACCEPT is warranted.

### Prompt
````text
You are planning a backwards-compatible addition to `build_frame_mask_and_positions` in the mounted `core0_lab` codebase. Here is its current signature header from `fusion_primitives/kv_frames.py`:

```python
def build_frame_mask_and_positions(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    max_depth: int = 8,
    keep_abort_tombstone: bool = True,
    device: Optional[torch.device] = None,
) -> FrameLayout:
```

1. Using codebase symbol lookup, report the exact definitions and call sites of both `build_frame_mask_and_positions` and `FrameKVStack`, plus the imports of `fusion_primitives/kv_frames.py`.
2. Summarize the caller impact of adding a keyword-only `strict_unclosed: bool = False` parameter (raising `ValueError` if `stack` is still non-empty after scanning `toks`), and provide a clean Python snippet with the updated signature and trailing check.
````

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`970t`)
```text
The user asks me to perform codebase symbol lookup on a "mounted `core0_lab` codebase" — but I have no tools available here, and no actual repository contents. I need to be honest: I cannot search a codebase I don't have access to. I should say that clearly, and then provide what I can: a rigorous, well-reasoned answer about the design, plus the exact commands/lookups they'd run, and the snippet.

Let me be helpful: explain I can't access the repo, give the precise grep/ripgrep commands and symbol lookup approach, describe what to verify, and then give the backwards-compatible design with the snippet, caller impact analysis (keyword-only param with default False = no behavior change for exis
... [truncated; full raw <think> = 970 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`836t`)
```text
<frame>
<ptr>def build_frame_mask_and_positions(</ptr>
<ptr>    token_ids: Sequence[int] | torch.Tensor,</ptr>
<ptr>    max_depth: int = 8,</ptr>
<ptr>    keep_abort_tombstone: bool = True,</ptr>
<ptr>    device: Optional[torch.device] = None,</ptr>
<ptr>) -> FrameLayout:</ptr>
<c>
defs = sym.find('build_frame_mask_and_positions', top=10)
=> <list len=2>
print([(d['name'], d['kind'], d['file'], d['line']) for d in defs])
=> [('build_frame_mask_and_positions', 'function', 'fusion_primitives/kv_frames.py', 59), ('build_frame_mask_and_positions._close_frame_with_summary', 'method', 'fusion_primitives/kv_frames.py', 87)]
print(sym.sig('build_frame_mask_and_positions'))
=> fusion_primitives/kv_frames.py:59: def build_frame_mask_and_positions(
</c>
<ptr>FrameKVStack</ptr>
<ptr>fusion_primitives/kv_frames.py</ptr>
<c>
defs2 = sym.find('FrameKVStack', top=10)
=> <list len=6>
print([(d['name'], d['kind'], d['file'], d['line']) for d in defs2])
=> [('FrameKVStack', 'class', 'fusion_primitives/kv_frames.py', 527), ('FrameKVStack._kv_len', 'method', 'fusion_primitives/kv_frames.py', 550), ('FrameKVStack.__init__', 'method', 'fusion_primitives/...
print(sym.sig('FrameKVStack'))
=> fusion_primitives/kv_frames.py:527: class FrameKVStack:
for d in defs2[1:]:
    print(sym.sig(d['name']))
=> fusion_primitives/kv_frames.py:550: def _kv_len(self) -> int:
=> fusion_primitives/kv_frames.py:530: def __init__(
=> fusion_primitives/kv_frames.py:553: def _rewind_kv(self, target_len: int, target_rope...
</c>
<c>
calls1 = sym.callers('build_frame_mask_and_positions', top=10)
=> <list len=4>
print([(c['file'], c['line'], c['caller'], c['snippet'][:180]) for c in calls1])
=> [('fusion_primitives/test_fusion_primitives.py', 402, 'test_kv_frames_nested_depth4_and_abort_bit_exact', 'layout = build_frame_mask_and_positions(seq, max_depth=8, keep_abort_tombstone=True)'), ('...
calls2 = sym.callers('FrameKVStack', top=10)
=> <list len=3>
print([(c['file'], c['line'], c['caller'], c['snippet'][:180]) for c in calls2])
=> [('fusion_primitives/silicon_gate_m1a/exp3_ptr_frames.py', 508, 'run_gate_3b_kv_frames', 'stack = FrameKVStack(emb_m, att_m, max_depth=8, keep_abort_tombstone=True)'), ('fusion_primitives/silicon_g...
</c>
<c>
print(sym.imports('fusion_primitives/kv_frames.py'))
=> ['__future__', 'dataclasses', 'typing', 'torch', 'torch.nn', 'torch.nn.functional', '.bus_tokens']
</c>
<ptr>strict_unclosed: bool = False</ptr>
<ret>Live results give 2 builder definitions, 6 FrameKVStack definitions, 4 builder call sites, 3 FrameKVStack call sites, and 7 imports. Adding keyword-only strict_unclosed with default False preserves all verified call sites; the check uses the local stack after scanning toks, distinct from the FrameKVStack class.</ret>
</frame>
```

### Final Standalone User-Facing Answer (`0` Leaks)
````markdown
## 1. Definitions, call sites, and imports

### `build_frame_mask_and_positions`

- Definition: function at `fusion_primitives/kv_frames.py:59`. Signature first line: `def build_frame_mask_and_positions(`
- Nested method: `build_frame_mask_and_positions._close_frame_with_summary`, method at `fusion_primitives/kv_frames.py:87`.
- Parameters: `token_ids: Sequence[int] | torch.Tensor` (positional); keyword-only after `*`: `max_depth: int = 8`, `keep_abort_tombstone: bool = True`, `device: Optional[torch.device] = None`; return annotation `FrameLayout`.

### `FrameKVStack`

- Class: `FrameKVStack` at `fusion_primitives/kv_frames.py:527`. Signature first line: `class FrameKVStack:`
- Methods:
  - `fusion_primitives/kv_frames.py:530` — `FrameKVStack.__init__` — `def __init__(`
  - `fusion_primitives/kv_frames.py:550` — `FrameKVStack._kv_len` — `def _kv_len(self) -> int:`
  - `fusion_primitives/kv_frames.py:553` — `FrameKVStack._rewind_kv` — `def _rewind_kv(self, target_len: int, target_rope: int) -> None:`
  - `fusion_primitives/kv_frames.py:565` — `FrameKVStack._prefill_tokens` — `def _prefill_tokens(self, tok_ids: Sequence[int]) -> torch.Tensor:`
  - `fusion_primitives/kv_frames.py:576` — `FrameKVStack.step_token` — `def step_token(self, tok: int) -> Optional[torch.Tensor]:`

### Imports of `fusion_primitives/kv_frames.py`

Top-level imports, in order:

1. `__future__`
2. `dataclasses`
3. `typing`
4. `torch`
5. `torch.nn`
6. `torch.nn.functional`
7. `.bus_tokens`

### Call sites of `build_frame_mask_and_positions`

| File:line | Caller | Call |
|---|---|---|
| `fusion_primitives/test_fusion_primitives.py:402` | `test_kv_frames_nested_depth4_and_abort_bit_exact` | `layout = build_frame_mask_and_positions(seq, max_depth=8, keep_abort_tombstone=True)` |
| `fusion_primitives/test_fusion_primitives.py:457` | `test_kv_frames_nested_depth4_and_abort_bit_exact` | `lay_no_tomb = build_frame_mask_and_positions(seq_abort, keep_abort_tombstone=False)` |
| `fusion_primitives/test_fusion_primitives.py:471` | `test_kv_frames_nested_depth4_and_abort_bit_exact` | `lay_over = build_frame_mask_and_positions(seq_over, max_depth=2)` |
| `fusion_primitives/test_fusion_primitives.py:484` | `test_kv_frames_nested_depth4_and_abort_bit_exact` | `lay_bad = build_frame_mask_and_positions(bad, max_depth=8)` |

### Call sites of `FrameKVStack`

| File:line | Caller | Call |
|---|---|---|
| `fusion_primitives/silicon_gate_m1a/exp3_ptr_frames.py:508` | `run_gate_3b_kv_frames` | `stack = FrameKVStack(emb_m, att_m, max_depth=8, keep_abort_tombstone=True)` |
| `fusion_primitives/silicon_gate_m1a/exp3_ptr_frames.py:589` | `run_gate_3b_kv_frames` | `stack_w = FrameKVStack(emb_bf16, att_bf16, max_depth=8, keep_abort_tombstone=True)` |
| `fusion_primitives/test_fusion_primitives.py:438` | `test_kv_frames_nested_depth4_and_abort_bit_exact` | `kv_stack = FrameKVStack(embed, attn, max_depth=8, keep_abort_tombstone=True)` |

The local variables named `stack`, `stack_w`, and `kv_stack` at the `FrameKVStack` call sites are instances of that class. They are distinct from the local `stack` variable inside `build_frame_mask_and_positions` used by the proposed trailing check.

## 2. Caller impact of `strict_unclosed: bool = False`

- Backwards-compatible: the new parameter is keyword-only, placed after `*`, and defaults to `False`. All four verified `build_frame_mask_and_positions` call sites use explicit positional and keyword arguments and pass no `strict_unclosed` argument, so they need no change and retain their current behavior.
- With `strict_unclosed=False` (the default), the trailing check is skipped.
- With `strict_unclosed=True`, a call raises `ValueError` if the local `stack` is still non-empty after scanning `toks`, instead of returning a layout for an unclosed frame sequence. Only callers that opt in get this stricter behavior.
- The three `FrameKVStack` call sites are unaffected: the proposal changes only `build_frame_mask_and_positions`, not the `FrameKVStack` class or its constructor.

Updated signature and trailing check:

```python
def build_frame_mask_and_positions(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    max_depth: int = 8,
    keep_abort_tombstone: bool = True,
    device: Optional[torch.device] = None,
    strict_unclosed: bool = False,
) -> FrameLayout:
    # Existing body: scan toks and maintain the local stack.
    ...
    if strict_unclosed and len(stack) > 0:
        raise ValueError(f"unclosed frame(s) remain: depth={len(stack)}")
    # Existing return statement follows.
```
````

---

## `plan_01` — `frame_plan_math` (Blind SFT `2→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `8/8` blocks OK (`27.473 ms`)
- **Final Live `<c>`:** `2/2` OK (`3.565 ms`, Phase B repairs=`0`)
- **Compression:** `1128t` → **`851t`** (`+24.6%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`31` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`6/6` | `<ptr>`=`0/0` verbatim | `<frame>/<ret>`=`2/2` (KV eviction `84.1%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate's reasoning trace uses correct primitives (<frame>, <c>, <ret>), and the final answer's numeric calculations perfectly match the live execution outputs. All constraints (context length, memory budget, and minimum sequence requirement) were handled accurately.
- **Blind Ergo 1.0 `v2` Critique:** All calculations, table cells, floor divisions, leftovers, and concurrency totals match the reference exactly. The two live-grounded m.* blocks and clean frame/ret structure are crisp and fully reflected in a polished standalone answer with no leakage; Gatekeeper ACCEPT is correct.

### Prompt
```text
Plan the exact KV-cache memory budget and concurrency schedule for serving a 36-layer GQA transformer (`n_kv_heads = 4`, `head_dim = 128`) with asymmetric KV precision (`K = FP8 = 1 byte/element`, `V = BF16 = 2 bytes/element`) across two `32 GiB` GPUs (`1 GiB = 1,073,741,824` bytes):
- GPU 0 holds `18.5 GiB` of model weights + `2.0 GiB` runtime/activation headroom.
- GPU 1 holds `17.25 GiB` of model weights + `2.0 GiB` runtime/activation headroom.

Compute and present a clean two-phase capacity plan:
1. Exact KV bytes per token across all 36 layers, exact free KV-cache bytes on GPU 0 and GPU 1, and exact maximum total KV tokens each GPU can hold.
2. Maximum concurrent full-length sequences per GPU at `context_len = 8,192` and `context_len = 16,384`, plus total cluster sequence capacity under both context lengths (confirming both satisfy `>= 4` concurrent sequences per GPU).
```

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1128t`)
```text
We need to compute KV cache bytes per token.

Per layer per token: K: n_kv_heads * head_dim * 1 byte = 4 * 128 * 1 = 512 bytes. V: 4 * 128 * 2 = 1024 bytes. Total per layer = 1536 bytes. Across 36 layers: 1536 * 36 = 55,296 bytes per token.

Free KV bytes:
GPU 0: 32 GiB total - 18.5 - 2.0 = 11.5 GiB = 11.5 * 1,073,741,824 = 12,348,030,976 bytes.
Let me verify: 1,073,741,824 * 11.5 = 1,073,741,824 * 11 = 11,811,160,064; plus 0.5*1,073,741,824 = 536,870,912 → 12,348,030,976 bytes. Yes.

GPU 1: 32 - 17.25 - 2.0 = 12.75 GiB = 12.75 * 1,073,741,824 = 13,690,208,256 bytes.
Check: 1,073,741,824 * 12 = 12,884,901,888; 0.75 * 1,073,741,824 = 805,306,368 → 13,690,208,256. Yes.

Max tokens GPU0: 12,348
... [truncated; full raw <think> = 1128 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`851t`)
```text
<frame>
Phase 1: Per-token KV bytes and free capacity. Compute K and V bytes per layer from n_kv_heads, head_dim, and asymmetric precision, scale by 36 layers, derive free GiB from 32 GiB minus model weights and headroom using exact fractions, then floor-divide free bytes by per-token bytes. Use integer floor division so a partial token is not counted.
<c>
GiB = 1073741824
=> 1073741824
k_layer = 4 * 128 * 1
=> 512
v_layer = 4 * 128 * 2
=> 1024
per_layer = k_layer + v_layer
=> 1536
per_token = per_layer * 36
=> 55296
k_total = k_layer * 36
=> 18432
v_total = v_layer * 36
=> 36864
free0_gib = m.frac(32, 1) - m.frac(37, 2) - m.frac(2, 1)
=> 23/2
free1_gib = m.frac(32, 1) - m.frac(69, 4) - m.frac(2, 1)
=> 51/4
free0 = int(free0_gib * GiB)
=> 12348030976
free1 = int(free1_gib * GiB)
=> 13690208256
max0 = free0 // per_token
=> 223307
max1 = free1 // per_token
=> 247580
print((k_layer, v_layer, per_layer, k_total, v_total, per_token))
=> (512, 1024, 1536, 18432, 36864, 55296)
print((free0_gib, free1_gib, free0, free1, max0, max1))
=> (Fraction(23, 2), Fraction(51, 4), 12348030976, 13690208256, 223307, 247580)
print((free0 - max0 * per_token, free1 - max1 * per_token, max0 + max1, free0 + free1))
=> (47104, 24576, 470887, 26038239232)
m.verify(k_total + v_total == per_token, 'K+V per token')
=> 'PASS'
m.verify(min(max0, max1) > 0, 'positive capacity')
=> 'PASS'
</c>
<ret>Per layer K=512, V=1024, total 1536; all-layer K=18432, V=36864, per token=55296. Free: GPU 0 23/2 GiB=12348030976 bytes, GPU 1 51/4 GiB=13690208256 bytes. Max tokens: GPU 0 223307, GPU 1 247580.</ret>
</frame>
<frame>
Phase 2: Full-sequence bytes and concurrency. Scale per-token bytes by 8192 and 16384, floor-divide maximum tokens by context length, sum cluster totals, report leftover bytes and leftover tokens after allocating only whole full-length sequences, and verify at least 4 sequences per GPU.
<c>
seq8 = 8192 * per_token
=> 452984832
seq16 = 16384 * per_token
=> 905969664
n0_8 = max0 // 8192
=> 27
n1_8 = max1 // 8192
=> 30
n0_16 = max0 // 16384
=> 13
n1_16 = max1 // 16384
=> 15
print((seq8, seq16, n0_8, n1_8, n0_8 + n1_8))
=> (452984832, 905969664, 27, 30, 57)
print((n0_16, n1_16, n0_16 + n1_16))
=> (13, 15, 28)
print((free0 - n0_8 * seq8, free1 - n1_8 * seq8))
=> (117440512, 100663296)
print((free0 - n0_16 * seq16, free1 - n1_16 * seq16))
=> (570425344, 100663296)
print((max0 - n0_8 * 8192, max1 - n1_8 * 8192, max0 - n0_16 * 16384, max1 - n1_16 * 16384))
=> (2123, 1820, 10315, 1820)
m.verify(min(n0_8, n1_8, n0_16, n1_16) >= 4, 'at least 4 per GPU')
=> 'PASS'
m.verify(8192 * per_token == seq8 and 16384 * per_token == seq16, 'per-seq identities')
=> 'PASS'
</c>
<ret>Per sequence: 8192 tokens=452984832 bytes, 16384 tokens=905969664 bytes. Concurrency: 8192: GPU 0 27, GPU 1 30, total 57; 16384: GPU 0 13, GPU 1 15, total 28. Minimum 13 satisfies at least 4 per GPU.</ret>
</frame>
```

### Final Standalone User-Facing Answer (`0` Leaks)
```markdown
# KV-cache memory budget and concurrency schedule

## Inputs

- Layers: 36
- KV heads: 4
- Head dimension: 128
- K precision: FP8, 1 byte per element
- V precision: BF16, 2 bytes per element
- GPU memory: 32 GiB per GPU
- 1 GiB = 1,073,741,824 bytes

## Phase 1: KV bytes per token and free KV-cache capacity

Per layer:

- K bytes per layer = 4 × 128 × 1 = 512 bytes
- V bytes per layer = 4 × 128 × 2 = 1,024 bytes
- Total per layer = 512 + 1,024 = 1,536 bytes

Across all 36 layers:

- K bytes per token = 512 × 36 = 18,432 bytes
- V bytes per token = 1,024 × 36 = 36,864 bytes
- KV bytes per token = 18,432 + 36,864 = 55,296 bytes

| Item | GPU 0 | GPU 1 |
|---|---:|---:|
| Total GPU memory | 32 GiB | 32 GiB |
| Model weights | 18.5 GiB | 17.25 GiB |
| Runtime/activation headroom | 2.0 GiB | 2.0 GiB |
| Free for KV cache | 11.5 GiB (23/2 GiB) | 12.75 GiB (51/4 GiB) |
| Free KV-cache bytes | 12,348,030,976 | 13,690,208,256 |
| Maximum total KV tokens | 223,307 | 247,580 |
| Unused bytes after maximum whole tokens | 47,104 | 24,576 |

The maximum token counts use floor division by 55,296 bytes per token. Combined, the GPUs have 26,038,239,232 free KV-cache bytes and can hold 470,887 KV tokens in total.

## Phase 2: Concurrent full-length sequences

Bytes per full-length sequence:

- At 8,192 tokens: 8,192 × 55,296 = 452,984,832 bytes
- At 16,384 tokens: 16,384 × 55,296 = 905,969,664 bytes

| Context length | Bytes per sequence | GPU 0 sequences | GPU 1 sequences | Cluster total |
|---:|---:|---:|---:|---:|
| 8,192 | 452,984,832 | 27 | 30 | 57 |
| 16,384 | 905,969,664 | 13 | 15 | 28 |

Leftover capacity after allocating only whole full-length sequences:

- At 8,192 tokens: GPU 0 has 117,440,512 bytes left (2,123 tokens) and GPU 1 has 100,663,296 bytes left (1,820 tokens).
- At 16,384 tokens: GPU 0 has 570,425,344 bytes left (10,315 tokens) and GPU 1 has 100,663,296 bytes left (1,820 tokens).

The smallest per-GPU sequence count is 13, so both context lengths satisfy at least 4 concurrent full-length sequences per GPU.
```

---

## `plan_02` — `frame_plan_math` (Blind SFT `5→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `2` hop(s), `5/9` blocks OK (`75.387 ms`)
- **Final Live `<c>`:** `4/4` OK (`70.97 ms`, Phase B repairs=`0`)
- **Compression:** `1085t` → **`756t`** (`+30.3%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`24` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`5/5` | `<ptr>`=`0/0` verbatim | `<frame>/<ret>`=`2/2` (KV eviction `82.0%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate correctly solved the Chinese Remainder Theorem problem, accurately calculated the collision times and the subsequent blackout fraction, and followed all formatting and primitive usage rules.
- **Blind Ergo 1.0 `v2` Critique:** Correct CRT derivation, collision enumeration, and inclusive blackout accounting, grounded in clean live m.* execution with well-formed frame/ret usage. The final answer is complete, polished, and free of control-token leakage; Gatekeeper ACCEPT is warranted.

### Prompt
```text
An embedded storage controller runs three independent hardware scrubbers on prime-minute intervals: `17`, `23`, and `29` minutes. A full three-way bus collision occurs at integer minute `t >= 1` whenever:
- `t ≡ 5 (mod 17)`
- `t ≡ 11 (mod 23)`
- `t ≡ 19 (mod 29)`

Solve in two clean phases:
1. Find the exact smallest positive integer minute `t_0` of the first three-way collision, verify all three congruences, and express `t_0` as `days, hours, minutes` (from `t = 0`).
2. Over a 30-day window (`1 <= t <= 43,200` minutes), list every collision minute, count total collisions, and if each collision imposes an inclusive `±2` minute blackout window (`[t_k - 2, t_k + 2]` clipped to `[1, 43200]`), compute the exact fraction of the 30-day window spent in blackout, reduced to lowest terms.
```

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1085t`)
```text
We need to solve CRT: t ≡ 5 mod 17, t ≡ 11 mod 23, t ≡ 19 mod 29.

Moduli product: 17*23 = 391; 391*29 = 11339.

Let's solve.

Step 1: t ≡ 5 mod 17, t ≡ 11 mod 23.

t = 5 + 17k. 5 + 17k ≡ 11 mod 23 → 17k ≡ 6 mod 23. Inverse of 17 mod 23: 17*? ≡ 1 mod 23. 17*19 = 323 = 23*14 = 322, so 323 ≡ 1 mod 23. So inverse is 19. k ≡ 6*19 = 114 ≡ 114 - 92 = 22 mod 23. So k = 22 + 23m. t = 5 + 17*22 + 391m = 5 + 374 + 391m = 379 + 391m.

Check: 379 mod 17: 17*22 = 374, remainder 5. Good. 379 mod 23: 23*16 = 368, remainder 11. Good.

Step 2: t ≡ 19 mod 29. 379 + 391m ≡ 19 mod 29. 379 mod 29: 29*13 = 377, so 379 ≡ 2. 391 mod 29: 29*13 = 377, 391-377 = 14. So 2 + 14m ≡ 19 mod 29 → 14m ≡ 17 mod 29. Inverse of
... [truncated; full raw <think> = 1085 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`756t`)
```text
<frame>
Phase 1: CRT uniqueness and first collision.
<c>
print("primes", [m.isprime(p) for p in [17, 23, 29]])
=> primes [True, True, True]
print("pairwise_gcd", [m.gcd(a, b) for a in [17, 23, 29] for b in [17, 23, 29] if a < b])
=> pairwise_gcd [1, 1, 1]
period = m.lcm(m.lcm(17, 23), 29)
=> 11339
print("period", period, "product", 17 * 23 * 29)
=> period 11339 product 11339
</c>
<c>
t0 = 0
=> 0
for t in range(1, period + 1):
    if t % 17 == 5 and t % 23 == 11 and t % 29 == 19 and t0 == 0:
        t0 = t
print("t0", t0)
=> t0 9763
print("checks", t0 % 17, t0 % 23, t0 % 29)
=> checks 5 11 19
days, rem = divmod(t0, 1440)
=> (6, 1123)
hours, mins = divmod(rem, 60)
=> (18, 43)
print("days", days, "hours", hours, "mins", mins)
=> days 6 hours 18 mins 43
print("reconstruct", days * 1440 + hours * 60 + mins)
=> reconstruct 9763
</c>
<ret>Moduli 17, 23, 29 are prime with pairwise gcd 1, so period is 11339, equal to 17*23*29, and the solution is unique modulo the period. First solution t0=9763 has residues 5, 11, 19 and converts to 6 days, 18 hours, 43 minutes.</ret>
</frame>
<frame>
Phase 2: All collisions in 30 days and blackout fraction.
<c>
collisions = []
=> []
k = 0
=> 0
while t0 + k * period <= 43200:
    collisions.append(t0 + k * period)
    k += 1
print("window_minutes", 30 * 1440)
=> window_minutes 43200
print("count", len(collisions))
=> count 3
print(collisions)
=> [9763, 21102, 32441]
print("formula_count", (43200 - t0) // period + 1)
=> formula_count 3
print("next_after", t0 + 3 * period)
=> next_after 43780
</c>
<c>
black = set()
=> set()
for t in collisions:
    for x in range(max(1, t - 2), min(43200, t + 2) + 1):
        black.add(x)
print("intervals", [(t - 2, t + 2) for t in collisions])
=> intervals [(9761, 9765), (21100, 21104), (32439, 32443)]
print("width", 2 * 2 + 1)
=> width 5
print("blackout_minutes", len(black))
=> blackout_minutes 15
print("gcd", m.gcd(len(black), 43200))
=> gcd 15
print("frac", m.frac(len(black), 43200))
=> frac 1/2880
</c>
<ret>Collisions are 9763, 21102, and 32441, count 3; next term 43780 exceeds 43200. Blackout intervals total 15 minutes, with gcd 15, giving fraction 15/43200 reduced to 1/2880.</ret>
</frame>
```

### Final Standalone User-Facing Answer (`0` Leaks)
```markdown
Phase 1 — First three-way collision

The moduli 17, 23, and 29 are prime, and each pairwise greatest common divisor is 1, so the moduli are pairwise coprime. By the Chinese Remainder Theorem, the system t ≡ 5 (mod 17), t ≡ 11 (mod 23), and t ≡ 19 (mod 29) has exactly one solution modulo the least common multiple of the moduli. The period is 11339, which equals 17 × 23 × 29.

The smallest positive integer solution is t0 = 9763. Verification: 9763 mod 17 = 5, 9763 mod 23 = 11, and 9763 mod 29 = 19.

Measured from t = 0, t0 is 6 days, 18 hours, and 43 minutes, since 6 × 1440 + 18 × 60 + 43 = 9763.

Phase 2 — Collisions and blackout over 30 days

The 30-day window is 30 × 1440 = 43200 minutes, with 1 ≤ t ≤ 43200. Collisions repeat every 11339 minutes, giving the collision minutes 9763, 21102, and 32441. There are 3 collisions in total; the next term, 43780, exceeds 43200.

Each collision imposes an inclusive ±2 minute blackout window, giving [9761, 9765], [21100, 21104], and [32439, 32443]. Each window is 5 minutes wide, for a total of 15 blackout minutes. The blackout fraction is 15/43200. With greatest common divisor 15, this reduces to 1/2880.
```

---

## `ctrl_01` — `qualitative_control` (Blind SFT `4→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `0` hop(s), `0/0` blocks OK (`0.0 ms`)
- **Final Live `<c>`:** `0/0` OK (`0.0 ms`, Phase B repairs=`0`)
- **Compression:** `1783t` → **`114t`** (`+93.6%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`0` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`4/4` | `<ptr>`=`0/0` verbatim | `<frame>/<ret>`=`0/0` (KV eviction `0.0%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate followed all constraints for a qualitative_control task. The technical comparison is accurate, well-structured, and professional. No prohibited primitives were used.
- **Blind Ergo 1.0 `v2` Critique:** Clean qualitative-control trace with no prohibited primitives or leakage, a crisp plan, and an accurate, well-qualified architecture note covering write amplification, tail latency, recovery, and decision trade-offs. Gatekeeper ACCEPT is fully supported.

### Prompt
```text
Compare an append-only Write-Ahead Log (WAL) with periodic compaction against a copy-on-write (CoW) B-tree for crash-safe persistence on modern NVMe SSDs. Discuss write amplification, tail latency during checkpoints/compaction, and crash-recovery simplicity in a concise, senior-engineer architecture note.
```

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1783t`)
```text
The user wants a concise, senior-engineer architecture note comparing WAL + compaction vs CoW B-tree for crash-safe persistence on NVMe SSDs. Discuss: write amplification, tail latency during checkpoints/compaction, crash-recovery simplicity.

I should be concise but technically thorough — a senior engineer architecture note. Let me produce well-structured notes with clear tradeoffs, concrete numbers where possible, and a decision guidance section.

Key technical points:

**Append-only WAL + periodic compaction (LSM-like)**
- Write amplification: high for random updates, but amortized. Raw WAL amplification ~1-2x (plus FSL group commit). Then compaction rewrites the data multiple times — cla
... [truncated; full raw <think> = 1783 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`114t`)
```text
Plan: senior note, concise. TL;DR decision rule. 1) Write amplification: host vs NAND-level, WAL sequential + compaction rewrite vs CoW path rewrite + scattered FTL GC; qualify ranges by policy/fanout/workload. 2) Tail latency: WAL cheap append, flush/compaction stalls + mitigations vs CoW no background job, critical-path splits/fsync. 3) Recovery: WAL replay + manifest atomicity vs CoW single root pointer, O(1) pick last valid. Close: choose by write-heavy ingestion vs read-heavy/stable p99.
```

### Final Standalone User-Facing Answer (`0` Leaks)
```markdown
# WAL + Compaction vs CoW B-tree on NVMe

**Bottom line:** Use WAL + periodic compaction for sustained, write-heavy ingestion where throughput matters more than perfectly flat tail latency. Use a CoW B-tree for read-heavy workloads with moderate update rates where stable p99 and simple recovery matter more. Host write amplification alone is a poor predictor; NVMe FTL behavior often reverses the ranking.

## 1. Write amplification

**WAL + compaction (LSM-style)**
- Host WA is set mainly by rewrite policy: flushes and compactions rewrite data repeatedly as levels merge. Leveled compaction usually rewrites more than size-tiered/tiered, but the factor depends on fanout, size ratio, overlap, and key distribution. The WAL itself is sequential and near 1x, amortized by group commit.
- Device WA is often lower than host WA implies. Large sequential writes align with erase blocks, so FTL garbage collection stays predictable, especially with generous over-provisioning or ZNS.
- Risk is burstiness: compaction competes with foreground I/O, and falling behind compounds into stalls.

**CoW B-tree**
- Host WA is roughly tree depth per update: every logical change rewrites the leaf-to-root path. Low page fill, random updates, and metadata inflate it; batching and higher fill reduce it.
- Device WA is often higher and less predictable. Scattered, small page writes force FTL GC and NAND-level read-modify-write, amplified sharply by low over-provisioning.
- There is no background rewrite, but every update pays the path cost synchronously.

Treat any numeric WA range as directional only; policy, workload skew, fanout, page fill, and drive configuration dominate.

## 2. Tail latency

**WAL + compaction**
- Append path is cheap: sequential, buffered, and fsync cost is amortized by group commit.
- Flush/compaction is the tail risk. Bandwidth contention and memtable/L0 accumulation can cause write stalls and large p99 spikes during maintenance windows. Magnitude is throttle- and workload-dependent, not fixed.
- Mitigate with compaction throttling and foreground priority, separate WAL/data devices or namespaces, and explicit write-stall budgets as SLOs.

**CoW B-tree**
- No discrete checkpoint or compaction phase. Durability comes from fsyncing new pages, then atomically publishing a new root. Steady-state latency is more uniform.
- Cost moves to the critical path: every commit pays path writes plus fsync, and splits/merges can spike unpredictably under hot keys, bulk inserts, or range deletes. Spikes track workload shape, not a background cycle.

## 3. Crash recovery

**WAL + compaction**
- Load the latest durable snapshot/manifest, then sequentially replay the WAL from the last durable offset. Recovery time grows with un-flushed WAL volume. Requires checksums, torn-tail detection, idempotent replay, and atomic manifest updates only after new segments are fsynced.
- Conceptually auditable, but correctness hinges on ordering: fsync WAL before acknowledging writes, fsync data before publishing its manifest.

**CoW B-tree**
- Pick the last valid root. A crash before pointer publication leaves the previous tree intact; recovery validates the root epoch/checksum rather than replaying history, so resume is typically O(1) in log volume.
- Simpler crash semantics, but implementation must handle partial page writes, double-buffered root publication, and in-progress splits. Orphaned pages are garbage, not corruption.

## Decision
High ingest, tolerant of managed stalls: WAL + compaction. Read-heavy, moderate writes, strict tail and recovery simplicity: CoW B-tree. If unsure, prototype both against the real workload and measure NAND-level WA, p99 under compaction/splits, and recovery time after kill -9.
```

---

## `ctrl_02` — `qualitative_control` (Blind SFT `5→5/5`, Acc=`True`, Gatekeeper `ACCEPT` / `TP`)

- **Phase A Discovery:** `0` hop(s), `0/0` blocks OK (`0.0 ms`)
- **Final Live `<c>`:** `0/0` OK (`0.0 ms`, Phase B repairs=`0`)
- **Compression:** `1199t` → **`127t`** (`+89.4%`)
- **Pre-Gate & Audits:** Pre-Gate=`PASS` | Gate E2=`CLEAN` (`0` obs) | Unbound-AST Leaks=`0` | Meta-Ref=`CLEAN` | `ast.parse`=`True` | Facts=`4/4` | `<ptr>`=`0/0` verbatim | `<frame>/<ret>`=`0/0` (KV eviction `0.0%`)
- **Gatekeeper (`Gemma-4`) Reason:** The candidate produced a high-quality, evocative essay that strictly followed the structural and thematic requirements. It correctly adhered to the 'qualitative_control' constraint by omitting all prohibited technical primitives.
- **Blind Ergo 1.0 `v2` Critique:** A polished, vivid three-paragraph editorial with a concrete anchor, clear causal mechanism, and meaningful qualification. The compressed think is high-signal, and the trace cleanly satisfies the qualitative-control requirement with zero technical primitives or leakage.

### Prompt
```text
Write a concise three-paragraph editorial essay in natural, vivid, non-cliché prose on why small, purpose-built software tools often outlast sprawling all-in-one platforms.
```

### Before — Raw `Qwen4-35B` `<think>` Excerpt (`1199t`)
```text
The user wants a concise three-paragraph editorial essay on why small, purpose-built software tools often outlast sprawling all-in-one platforms. Natural, vivid, non-cliché prose. Avoid clichés like "Swiss army knife" (maybe that's too cliché), "reinvent the wheel," "jack of all trades," "monolith" is fine technically. Let me write something fresh with concrete imagery and specifics.

Three paragraphs, concise. Let me aim for maybe 350-450 words total. Vivid, editorial voice, some concrete examples: a 1990s-era script, cron jobs, `rsync`, LaTeX, a lab's accession database written in FileMaker that still runs, Excel spreadsheets. Contrast with ERP implementations, "digital transformation" pro
... [truncated; full raw <think> = 1199 tokens]
```

### After — `v2` Live-Executed Core 0 Unified `<think>` (`127t`)
```text
Structure: 3-paragraph editorial, qualified argument not small-is-good lecture. P1 open with concrete anchor: undocumented 400-line pathology slide-renaming script, author retired, nineteen years running, versus consultant enterprise platform with migration and weekend outage. P2 explain mechanism: narrow tools legible in one head, failure local/obvious, rebuild cheap; platforms become promise ledgers, seam disputes unowned, survival tied to vendor acquisition/repricing. P3 qualify: most small tools die orphaned; survivors share boring domain, legible contract, stable job. Close: rebuild-cost / one-stranger test. Tone vivid, specific, non-cliché.
```

### Final Standalone User-Facing Answer (`0` Leaks)
```markdown
Somewhere in a pathology department there is probably a four-hundred-line script that renames incoming slide files. Its author retired years ago. It has no documentation, no test suite, and no dashboard, yet it has run for nineteen years because it does exactly one thing and anyone passing the server closet can tell what working looks like. Beside it sits the enterprise platform installed to replace the old workflow — consultant, data migration, and a weekend-long outage included. Which one survives the next renovation?

The advantage is not smallness for its own sake. A narrow tool presents less surface for the world to press against. Its logic fits in one person's head, so a stranger can debug it at three in the morning; when it fails, the failure is local and obvious; and rebuilding it costs an afternoon rather than a fiscal year. A sprawling platform, by contrast, is a ledger of promises. Every module answers to some customer, industry, or committee, and the roadmap becomes a treaty guarding everyone's feature. Damage gathers at the seams: scheduling and billing disagree about what counts as a visit, and nobody owns the disagreement. Then comes vendor mortality — acquisition, pivot, repricing from a boardroom you will never see — and survival starts depending on forces entirely outside your building.

Small tools die too, most of them. Orphaned when an author changes jobs or the one person who understood the exception handling retires. The survivors tend to share a profile: a boring domain, a legible contract, and a job stable enough that the tool never has to chase a shifting definition of itself. The useful design question is therefore not how little can we build, but how much can one competent stranger hold in her head — and how cheaply could she rebuild it from scratch? Measured that way, good software is less about what it can do than whether, years later in that server closet, someone would think it deserved to exist.
```

---
