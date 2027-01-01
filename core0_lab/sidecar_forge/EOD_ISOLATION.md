# Checking document isolation on the frozen sidecar path

The cross-entropy ignore index at EOS only removes one loss term. To check
whether document B can **read** A, hold B, the EOS position, token positions
and model weights fixed. Change A and compare every logit in B. Run the
comparison within each precision and backend, with dropout disabled.

## What failed on [f5307af1](https://github.com/rkcth/core0/commit/f5307af18d54a7b8d1b003d90900e57ed594cfcd)

On an RTX 3090 with PyTorch 2.5.1+cu124, the `core0_500m` architecture
used two loops and 32 positions, with EOS (65473) at zero-based position
15 and BOS (65472) at 16. The table reports the largest absolute logit
change over positions 16–31 under CUDA BF16 autocast. The Tier-1 control
used a nonzero table with all Bloom admissions enabled. These are
controlled implementation checks with test weights.

| Path with document masking requested | Max change in B |
| --- | ---: |
| Trunk with document-aware Tier-1 | 0 |
| Frozen sidecar with Tier-1 | 2.703125 |
| Frozen sidecar with Tier-1 removed | 2.703125 |

Removing Tier-1 still left all 16 suffix positions sensitive to A.
The original frozen path called the attention blocks without the document
mask. It also omitted the EOS argument on the Tier-1 lookup. Both paths
need coverage. The trunk-only test can stay green while the sidecar fails.

## Matched CUDA countercheck

Replace only `sidecar_arch.py` with the version from `2b05d196`.
The 500M test calls `forward_frozen_trunk_with_sidecar` with
`sidecar=None` to isolate the frozen path. Seed 101, the two inputs,
precision settings and weights were held fixed between revisions.

| Tier-1 enabled, 500M | Original, mask on | Patched, mask off | Patched, mask on | Patched, change B with mask on |
| --- | ---: | ---: | ---: | ---: |
| Native BF16 | 2.6953125 | 2.6953125 | 0 | 1.7890625 |
| BF16 autocast | 2.703125 | 2.703125 | 0 | 1.79296875 |

In the patched autocast run the count of changed logits fell from
1,047,524 to zero out of 1,048,576 when masking was enabled. With
Tier-1 removed the masked result was also exactly zero in both modes.
Use the smaller test below for coverage with an actual sidecar attached.

## Run the small regressions

From the checkout root on this branch, with Python assertions enabled:

```sh
python -m core0_lab.sidecar_forge.test_sidecar_eod --device cpu
python -m core0_lab.sidecar_forge.test_tier2_eod_backward
```

The first test uses a smaller fixture (vocabulary 256, EOS 250 at index 7).
On CPU the original maximum output changes were 0.058447 without Tier-2
and 0.072950 with Tier-2. With [2b05d196](https://github.com/ricardodamicoIT/core0/commit/2b05d1966145632449d4a7b60dc9c76eba322244)
both were zero, including the prelude and replay baseline. Keep the
mask-off control nonzero. The switch follows `trunk.config.eod_doc_masking`,
which defaults to false in the base configuration.

The second test checks the sparse backward pass. It compares the multiset
of (row ID, position tag) pairs against separately processed documents.
Both yielded 64 n-gram hits. Omitting document IDs produced 112. Comparing
only the count would miss a swap of two optimizer destinations.

To repeat the small forward test under CUDA BF16 autocast, wrap the
entry point explicitly. Selecting the CUDA device alone does not enable
autocast.

```sh
python - <<'PY'
import torch
from core0_lab.sidecar_forge.test_sidecar_eod import run

with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
    run("cuda")
PY
```

With Tier-2 enabled the observed maximum output change was 0.0732421875
with masking off and zero with masking on. The replay baseline and prelude
also matched exactly with masking on.

## Check dispatch before estimating memory

With grouped-query attention on the same PyTorch build, profiling the
causal path showed `aten::_flash_attention_forward`. Passing the boolean
block-causal mask selected `aten::_scaled_dot_product_attention_math`.
Forcing Flash with the mask failed. The committed-KV second pass uses
chunked FP32 einsum separately, so profile the actual sidecar call.

At batch 2, 16 query heads and sequence length 2048, one dense FP32 score
tensor would occupy **512 MiB** (2 × 16 × 2048² × 4 bytes). The boolean
mask itself occupies 8 MiB with one broadcast head. Neither figure is a
peak-memory measurement. Recheck dispatch and peak allocation with the
intended mask, sequence length and backward pass before sizing a run.
