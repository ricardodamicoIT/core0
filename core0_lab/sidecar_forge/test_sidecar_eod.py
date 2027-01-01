"""Regression for rkcth/core0 f5307af1. Run from the checkout with PYTHONPATH=.

Swap A, compare B in the trunk and in the actual sidecar training function.
The sidecar assertions intentionally fail before the candidate change.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from core0_lab.m3_train.arm_f3_bloom import BLOOM_SEED_BASES, Static1BitBloomAdmissionFilter
from core0_lab.pack_forge.engram_multihead import EngramConfig, MultiHeadEngramTable
from core0_lab.pack_forge.trunk_backbone import Core0LoopedTrunk
from core0_lab.sidecar_forge.sidecar_arch import (
    Core0SidecarModule,
    SidecarPackConfig,
    Tier2CartridgeEngram,
    forward_frozen_trunk_with_sidecar,
)
from core0_lab.tandem_wsd.bus_v31 import create_arm_f3_trunk_config


@torch.no_grad()
def run(device="cpu"):
    torch.manual_seed(101)
    cfg = create_arm_f3_trunk_config("tiny_test", grad_ckpt=False)
    cfg.vocab_size = 256
    cfg.eod_token_id = 250
    cfg.lat_slot_token_id = 251
    cfg.use_loop_phase_adarms = True
    cfg.eod_doc_masking = True
    trunk = Core0LoopedTrunk(cfg).eval()
    eng = MultiHeadEngramTable(EngramConfig(
        tier=1, vocab_size=256, num_heads=4, head_dim=8, rows_per_head=128,
        bloom_counters=64, bloom_hashes=1, bloom_threshold=1, init_mode="small_ternary",
    )).eval()
    for name in eng.ORDER_NAMES:
        eng.bloom_filters[name] = Static1BitBloomAdmissionFilter(
            num_slots=64, num_hashes=1, seed_base=BLOOM_SEED_BASES[0],
            bits_u8=torch.full((8,), 0xFF, dtype=torch.uint8),
        )
    sc = Core0SidecarModule(SidecarPackConfig(
        abi=cfg.to_bus_abi(), num_experts=4, top_k=1, d_ff=32, tier2_rows_per_head=128,
    )).eval()
    t2 = Tier2CartridgeEngram(
        hidden_size=cfg.hidden_size, vocab_size=256, rows_per_head=128, use_bloom=False,
    ).eval()
    # A zero-initialized cartridge is a vacuous n-gram control.
    t2.ng_w_i8.random_(-64, 65)
    for mod in (trunk, eng, sc, t2):
        mod.to(device)
    b = [249, 11, 22, 33, 44, 55, 66, 77]
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 250] + b], device=device)
    y = torch.tensor([[99, 98, 97, 96, 95, 94, 93, 250] + b], device=device)
    assert torch.equal(x[:, 8:], y[:, 8:]) and not torch.equal(x[:, :7], y[:, :7])

    def delta(a, b):
        d = (a[:, 8:].float() - b[:, 8:].float()).abs()
        assert d.numel() > 0 and torch.isfinite(d).all()
        return {"max_abs": d.max().item(), "different": d.count_nonzero().item()}

    def reference(ids):
        e = eng(ids, update_bloom=False, eod_token_id=cfg.eod_token_id)
        return trunk.forward_logits(ids, num_loops=2, e_tier1=e, eod_doc_masking=True)

    def side(ids, extra):
        return forward_frozen_trunk_with_sidecar(
            trunk, ids, tier1_engram=eng, tier2_engram=t2 if extra else None,
            sidecar=sc, num_loops=2, return_base_hidden=True, grad_ckpt=False,
        )

    def logits(h):
        return F.linear(h.float(), trunk.embed_tokens.weight.float())

    report = {"device": str(device), "reference": delta(reference(x), reference(y))}
    for enabled in (False, True):
        trunk.config.eod_doc_masking = enabled
        for use_t2 in (False, True):
            a, c = side(x, use_t2), side(y, use_t2)
            report[f"mask_{int(enabled)}_t2_{int(use_t2)}"] = {
                "prelude": delta(a["h0"], c["h0"]),
                "replay_base": delta(logits(a["u_base"]), logits(c["u_base"])),
                "output": delta(logits(a["u_out"]), logits(c["u_out"])),
            }
    print(json.dumps(report, indent=2), flush=True)
    assert report["reference"]["different"] == 0
    for t in (0, 1):
        assert report[f"mask_0_t2_{t}"]["output"]["max_abs"] > 1e-4, "negative control"
        for key, diff in report[f"mask_1_t2_{t}"].items():
            assert diff["different"] == 0, (key, t, diff)


def test_sidecar_eod():
    run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(parser.parse_args().device)
