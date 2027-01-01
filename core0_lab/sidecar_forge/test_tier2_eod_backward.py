"""Packed Tier-2 backprop must match independent documents, including sparse hits.

Run with python -m core0_lab.sidecar_forge.test_tier2_eod_backward
"""
from collections import Counter

import torch

from core0_lab.pack_forge.trunk_backbone import build_eod_doc_ids
from core0_lab.sidecar_forge.sidecar_arch import Tier2CartridgeEngram


def test_tier2_packed_sparse_backward():
    eos = 250
    # Different boundaries per batch row, adjacent EOS, and a partial final doc.
    docs = (
        ([11, 12, 13, eos], [eos], [21, 22, 23, 24]),
        ([eos], [31, 32, 33, 34, eos], [41, 42, eos]),
    )
    tokens = torch.tensor([sum(row, []) for row in docs])
    doc_ids = build_eod_doc_ids(tokens, eod_token_id=eos)
    table = Tier2CartridgeEngram(
        hidden_size=64, vocab_size=256, rows_per_head=128, use_bloom=False,
    )
    table.ng_w_i8.fill_(7)
    table.ng_scale.fill_(1.0)

    def capture(raw):
        # Tag each lookup by its packed position. A zeroed forward value alone
        # does not guarantee the sparse optimizer will skip a forbidden row.
        tags = torch.arange(1, tokens.numel() + 1).reshape_as(tokens)
        (raw * tags.unsqueeze(-1)).sum().backward()
        ids = torch.cat(table._pending_ng_ids)
        grads = torch.cat(table._pending_ng_grads)
        assert torch.equal(grads, grads[:, :1].expand_as(grads))
        hits = Counter(zip(ids.tolist(), grads[:, 0].tolist()))
        table.zero_sparse_grad()
        table.zero_grad(set_to_none=True)
        return raw.detach(), hits

    # The oracle never sees a boundary mask or a token from a previous doc.
    separate = torch.cat([
        torch.cat([table(torch.tensor([doc]), return_raw=True) for doc in row], dim=1)
        for row in docs
    ], dim=0)
    expected, expected_hits = capture(separate)
    # Lookbacks 1, 2, 3 and the consecutive trigram, per head.
    count = sum(max(0, len(doc) - lag) for row in docs for doc in row
                for lag in (1, 2, 3, 2))
    assert sum(expected_hits.values()) == count * table.num_heads > 0

    packed, hits = capture(table(tokens, doc_ids=doc_ids, return_raw=True))
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)
    assert hits == expected_hits

    unmasked, extra = capture(table(tokens, return_raw=True))
    assert not torch.equal(unmasked, expected)
    assert sum(extra.values()) > sum(expected_hits.values())


if __name__ == "__main__":
    test_tier2_packed_sparse_backward()
