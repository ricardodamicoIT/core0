# SPDX-License-Identifier: Apache-2.0
"""Single-node CUDA regression for fused ZeRO-1 AdamW checkpoint restore.

From the repository root with the trainer dependencies and two visible GPUs:
    torchrun --standalone --nproc-per-node=2 -m core0_lab.sidecar_forge.test_zero_adamw_resume_cuda

The first pass uses native ZeRO restore. The second reproduces the host
counter placement of PyTorch 2.5.1 even on versions that have fixed it.
No model, dataset, or pre-existing checkpoint is required.
"""

import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer

from core0_lab.sidecar_forge import train_sidecar_pack as trainer


class _HostCounterZero(ZeroRedundancyOptimizer):
    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Inject only the historical placement error, before the trainer
        # gets control back. Do not call the repair helper from the test.
        for state in self.optim.state.values():
            if "step" in state:
                state["step"] = state["step"].cpu()


def _build(device, zero_cls):
    # Two equal-sized parameters per rank guarantee nonempty local shards.
    model = torch.nn.ParameterList([
        torch.nn.Parameter(torch.full((16,), (i + 1) / 16, device=device))
        for i in range(2 * dist.get_world_size())
    ])
    optimizer = zero_cls(
        model.parameters(), optimizer_class=torch.optim.AdamW,
        lr=0.003, weight_decay=0.01, fused=True,
    )
    return model, optimizer


def _advance(model, optimizer, step):
    # Identical gradients on every rank. Vary them across steps and
    # parameters so resetting moments or swapping shards is detectable.
    for i, param in enumerate(model):
        param.grad = torch.full_like(param, ((i + 1) * step - 3) / 32)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _snapshot(model, optimizer, step):
    local = optimizer.optim
    owned = {id(p) for group in local.param_groups for p in group["params"]}
    if not owned or not all(group["fused"] for group in local.param_groups):
        raise AssertionError("Expected a nonempty fused AdamW shard on every rank")
    result = {}
    for i, param in enumerate(model):
        result[f"param/{i}"] = param.detach().clone()
        if id(param) in owned:
            state = local.state[param]
            counter = state["step"]
            if counter.device != param.device or counter.item() != step:
                raise AssertionError(
                    f"rank {dist.get_rank()}, param {i}: expected step {step} on "
                    f"{param.device}, got {counter.item()} on {counter.device}"
                )
            for key in ("step", "exp_avg", "exp_avg_sq"):
                result[f"{key}/{i}"] = state[key].clone()
    return result


def _check(directory, device):
    rank = dist.get_rank()
    common = dict(
        optimizer_kind="adamw", pack_name="resume-test",
        pack_cfg=trainer.get_sidecar_preset("228m_a28m"),
        tier2_engram=None, rank=rank, world_size=dist.get_world_size(),
        device=device, reg_generator=torch.Generator().manual_seed(42 + rank),
        domain_stream=torch.nn.Identity(), neg_stream=torch.nn.Identity(),
    )
    model, optimizer = _build(device, ZeroRedundancyOptimizer)
    for step in range(1, 4):
        _advance(model, optimizer, step)
    before = _snapshot(model, optimizer, 3)
    trainer.save_sidecar_atomic_checkpoint(
        directory, sidecar=model, optimizer=optimizer, is_zero1=True,
        sdk_cfg=trainer.StrangerSDKConfig(p_drop=0.2, p_interf=0.5, max_foreign_rms=0.3),
        global_step=3, total_tokens=0, qat_active=False, **common,
    )
    _advance(model, optimizer, 4)
    control = _snapshot(model, optimizer, 4)

    for cls in (ZeroRedundancyOptimizer, _HostCounterZero):
        restored, resumed = _build(device, cls)
        meta = trainer.load_sidecar_atomic_checkpoint(
            directory, sidecar=restored, optimizer=resumed, **common,
        )
        if meta["global_step"] != 3:
            raise AssertionError(f"Unexpected checkpoint step: {meta}")
        torch.testing.assert_close(_snapshot(restored, resumed, 3), before, rtol=0, atol=0)
        _advance(restored, resumed, 4)
        torch.testing.assert_close(_snapshot(restored, resumed, 4), control, rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print(f"PASS {cls.__name__}: restored step 3 and matched continuous step 4")


def main():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world < 2 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world:
        raise RuntimeError("Launch with torchrun on one node with at least two GPUs")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            shared = [tmp if dist.get_rank() == 0 else None]
            dist.broadcast_object_list(shared, src=0)
            _check(Path(shared[0]), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
