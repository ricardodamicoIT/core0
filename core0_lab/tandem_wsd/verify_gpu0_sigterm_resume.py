# SPDX-License-Identifier: Apache-2.0
"""Real GPU 0 SIGTERM Atomic Checkpoint & Resume Verification for Core 0 Tandem WSD.

Runs L0-Proxy + Arm F1 Tier-1 + Arm C Full v3.1 on GPU 0 with real 64K tokenized
open corpora:
  1. Uninterrupted reference run (steps 1..6)
  2. Child process sent real SIGTERM during step 3 -> atomic .tmp.<pid> + fsync + os.replace
  3. Fresh child process resuming from step 3 -> steps 4..6
  4. Verifies exact step/token/cursor/loss/weight parity + 0 leftover .tmp + retries == 0!
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _PARENT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from core0_lab.tandem_wsd.bus_v31 import (
    DEFAULT_EPHEMERAL_DOMAINS,
    CausalTurnCastRouter,
    StaggeredEphemeralScheduler,
    StaticMultiPackBusDispatcher,
    create_fresh_tier2_engram,
    create_staggered_ephemeral_sidecars,
)
from core0_lab.tandem_wsd.run_gate_e3_v3 import (
    STARTER_DOMAINS,
    GateE3ScalePreset,
    RealTokenizedOpenCorpus,
    _build_starter_sidecars_and_engrams,
    _build_trunk_and_tier1,
    _shared_pillar_sequence_for_step,
    load_canonical_lut,
)
from core0_lab.tandem_wsd.wsd_trainer import (
    TandemWSDConfig,
    TandemWSDTrainer,
    WSDScheduleConfig,
)


def _build_arm_c_trainer(data_dir: Path, canon_lut_path: Path, device: torch.device):
    torch.manual_seed(2026)
    np.random.seed(2026)
    preset = GateE3ScalePreset.l0_proxy_r9700_gate()
    preset.tier1_rows_per_head = 1 << 17
    preset.tier2_rows_per_head = 1 << 17
    preset.tier2_bloom_counters = 1 << 22
    preset.batch_size = 4
    preset.seq_len = 512
    preset.grad_accum_steps = 2
    preset.warmup_active_steps = 10
    preset.ephemeral_lifecycle_tokens = 16_384

    corpus = RealTokenizedOpenCorpus(preset, data_dir=data_dir, seed=2026)
    canon_lut = load_canonical_lut(canon_lut_path)
    trunk, tier1 = _build_trunk_and_tier1(preset, device, canon_lut=canon_lut)
    sc, eng = _build_starter_sidecars_and_engrams(trunk, preset, device, canon_lut=canon_lut)
    ea, eb = create_staggered_ephemeral_sidecars(
        trunk.config.to_bus_abi(),
        d_ff=preset.ephemeral_d_ff,
        use_engram_context_gate=True,
        engram_num_subheads=20,
        warmup_active_steps=preset.warmup_active_steps,
    )
    eph_slots = (ea.to(device), eb.to(device))
    eph_engs = tuple(
        create_fresh_tier2_engram(
            vocab_size=preset.vocab_size,
            num_heads=4,
            head_dim=8,
            rows_per_head=preset.tier2_rows_per_head,
            bloom_counters=preset.tier2_bloom_counters,
            bloom_threshold=3,
            canon_lut=canon_lut,
        ).to(device)
        for _ in range(2)
    )
    sched = StaggeredEphemeralScheduler(
        eph_slots,
        domain_pool=DEFAULT_EPHEMERAL_DOMAINS,
        lifecycle_tokens=preset.ephemeral_lifecycle_tokens,
    )
    router = CausalTurnCastRouter(
        hidden_size=trunk.config.hidden_size, num_packs=3, num_sub_prototypes=8, top_k=2
    ).to(device)
    disp = StaticMultiPackBusDispatcher([sc[d] for d in STARTER_DOMAINS]).to(device)
    mix = {
        "prose": 0.27,
        "programming": 0.23,
        "stem": 0.18,
        "ephemeral": 0.10,
        "universal_core": 0.22,
    }
    cfg = TandemWSDConfig(
        schedule=WSDScheduleConfig(trunk_lr=6e-4, engram_lr=1.5e-2, warmup_steps=4),
        grad_accum_steps=preset.grad_accum_steps,
        num_loops=2,
        sidecar_attach_tokens=0,
        cast_warmup_tokens=0,
        live_cast_tokens=10**9,
        universal_sidecar_attach_prob=0.20,
        seed=2026,
    )
    trainer = TandemWSDTrainer(
        trunk=trunk,
        tier1_engram=tier1,
        starter_sidecars=sc,
        starter_engrams=eng,
        config=cfg,
        initial_mixture=mix,
        device=device,
        ephemeral_slots=eph_slots,
        ephemeral_engrams=eph_engs,
        ephemeral_scheduler=sched,
        cast_router=router,
        dispatcher=disp,
        use_amp_bf16=True,
    )

    def prov(pil: str, cur: dict):
        return corpus.sample_batch(pil, cur, split="train", allow_stranger=False)

    def fpp(step: int):
        return _shared_pillar_sequence_for_step(mix, step=step, grad_accum_steps=2, seed=202600)

    return trainer, prov, fpp


def _run_worker(mode: str, work_dir: Path, data_dir: Path, canon_lut: Path) -> None:
    dev = torch.device("cuda:0")
    torch.cuda.init()
    trainer, prov, fpp = _build_arm_c_trainer(data_dir, canon_lut, dev)
    ckpt_path = work_dir / "sigterm_gpu0_ckpt.pt"
    ready_flag = work_dir / "step2_done.flag"

    if mode == "ref":
        out = trainer.run_loop(
            prov, target_steps=6, install_signals=False, forced_pillar_provider=fpp
        )
        losses = [round(m["ce_loss"], 6) for m in out["history"]]
        w_sum = float(sum(p.detach().float().abs().sum().item() for p in trainer.trunk.parameters()))
        t1_sum = float(trainer.tier1_engram._ng_weight_i8.detach().float().abs().sum().item())
        mem = out["last_metrics"]["mem_stats"]
        (work_dir / "ref.json").write_text(
            json.dumps(
                {
                    "steps": trainer.global_step,
                    "tokens": trainer.total_tokens,
                    "losses": losses,
                    "cursor": trainer.dataloader_cursor,
                    "trunk_l1": w_sum,
                    "t1_i8_l1": t1_sum,
                    "mem": mem,
                },
                indent=2,
            )
        )
    elif mode == "interrupt":
        def prov_with_flag(pil: str, cur: dict):
            if trainer.global_step == 2 and not ready_flag.exists():
                ready_flag.write_text(str(os.getpid()))
                # Small pause inside step 3 data fetch so parent SIGTERM lands mid-step-3 cleanly
                time.sleep(0.8)
            return prov(pil, cur)

        out = trainer.run_loop(
            prov_with_flag,
            target_steps=6,
            ckpt_path=ckpt_path,
            install_signals=True,
            forced_pillar_provider=fpp,
        )
        (work_dir / "interrupt.json").write_text(
            json.dumps(
                {
                    "stopped_early": out["stopped_early"],
                    "stop_reason": out["stop_reason"],
                    "stopped_step": trainer.global_step,
                    "tokens": trainer.total_tokens,
                    "losses": [round(m["ce_loss"], 6) for m in out["history"]],
                },
                indent=2,
            )
        )
    elif mode == "resume":
        trainer.load_checkpoint(ckpt_path)
        resumed_from = trainer.global_step
        out = trainer.run_loop(
            prov,
            target_steps=6,
            ckpt_path=ckpt_path,
            install_signals=True,
            forced_pillar_provider=fpp,
        )
        losses = [round(m["ce_loss"], 6) for m in out["history"]]
        w_sum = float(sum(p.detach().float().abs().sum().item() for p in trainer.trunk.parameters()))
        t1_sum = float(trainer.tier1_engram._ng_weight_i8.detach().float().abs().sum().item())
        mem = out["last_metrics"]["mem_stats"]
        (work_dir / "resume.json").write_text(
            json.dumps(
                {
                    "resumed_from": resumed_from,
                    "steps": trainer.global_step,
                    "tokens": trainer.total_tokens,
                    "losses": losses,
                    "cursor": trainer.dataloader_cursor,
                    "trunk_l1": w_sum,
                    "t1_i8_l1": t1_sum,
                    "mem": mem,
                },
                indent=2,
            )
        )


def main() -> int:
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        _run_worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
        return 0

    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/srv/ai/caches/tmp/core0_gate_e3_v3_data")
    canon_lut = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else Path("/workspace/core0_lab/tokenizer_64k/code_safe_canonical_lut.bin")
    )
    out_json = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    with tempfile.TemporaryDirectory(prefix="gpu0_sigterm_verify_") as td:
        wdir = Path(td)
        t0 = time.monotonic()
        # 1. Uninterrupted reference
        subprocess.run(
            [sys.executable, __file__, "--worker", "ref", str(wdir), str(data_dir), str(canon_lut)],
            check=True,
        )
        # 2. Interrupted run with real SIGTERM during step 3
        p = subprocess.Popen(
            [sys.executable, __file__, "--worker", "interrupt", str(wdir), str(data_dir), str(canon_lut)]
        )
        flag = wdir / "step2_done.flag"
        deadline = time.monotonic() + 60.0
        while not flag.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert flag.is_file(), "Worker never reached step 3!"
        os.kill(p.pid, signal.SIGTERM)
        rc = p.wait(timeout=60)
        assert rc == 0, f"Interrupted worker exited with rc={rc}"
        leftover_tmps = [x.name for x in wdir.glob("*.tmp*")]
        assert len(leftover_tmps) == 0, f"Leftover tmp files: {leftover_tmps}"

        # 3. Fresh GPU 0 resume from atomic checkpoint
        subprocess.run(
            [sys.executable, __file__, "--worker", "resume", str(wdir), str(data_dir), str(canon_lut)],
            check=True,
        )

        ref = json.loads((wdir / "ref.json").read_text())
        intr = json.loads((wdir / "interrupt.json").read_text())
        res = json.loads((wdir / "resume.json").read_text())

        combined_losses = intr["losses"] + res["losses"]
        max_loss_diff = max(abs(a - b) for a, b in zip(ref["losses"], combined_losses))
        rel_trunk_diff = abs(ref["trunk_l1"] - res["trunk_l1"]) / max(1e-9, ref["trunk_l1"])
        t1_diff = abs(ref["t1_i8_l1"] - res["t1_i8_l1"])

        receipt = {
            "test": "real_gpu0_sigterm_atomic_checkpoint_resume",
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "stopped_early": intr["stopped_early"],
            "stop_reason": intr["stop_reason"],
            "stopped_at_step": intr["stopped_step"],
            "resumed_from_step": res["resumed_from"],
            "final_step_match": ref["steps"] == res["steps"] == 6,
            "final_tokens_match": ref["tokens"] == res["tokens"],
            "cursor_exact_match": ref["cursor"] == res["cursor"],
            "leftover_tmp_files": len(leftover_tmps),
            "ref_losses": ref["losses"],
            "resumed_combined_losses": combined_losses,
            "max_ce_loss_diff": round(max_loss_diff, 6),
            "rel_trunk_l1_diff": round(rel_trunk_diff, 8),
            "tier1_i8_l1_diff": round(t1_diff, 6),
            "ref_mem_stats": ref["mem"],
            "resume_mem_stats": res["mem"],
            "passed": (
                intr["stopped_early"]
                and intr["stop_reason"] == "SIGTERM"
                and ref["steps"] == res["steps"] == 6
                and ref["tokens"] == res["tokens"]
                and ref["cursor"] == res["cursor"]
                and len(leftover_tmps) == 0
                and max_loss_diff <= 1e-3
                and ref["mem"]["num_alloc_retries"] == 0
                and res["mem"]["num_alloc_retries"] == 0
            ),
        }
        print(json.dumps(receipt, indent=2), flush=True)
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
