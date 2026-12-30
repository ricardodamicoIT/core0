# Core 0 Stage C3 (`M3`) `Core0-500M` `2× R9700` Nightly WSD Training Harness Report

**Date:** `2026-12-29`  
**License & Hygiene:** `Apache-2.0` (100% open-source · · `$0` cloud spend · **`0.0%` Sealed-Vault touch**)  
**Hardware Isolation:** **100% CPU-ONLY verification** inside `vllm-rocm-qwen4:gfx1201-fla` with ZERO `--device` flags (`CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`, `ROCR_VISIBLE_DEVICES=""`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`, `torch.cuda.is_available() == False`, `gloo=True`). GPU 0 (`0000:63:00.0`, serving `radiance-muse-1.5-gpu0` on `:8002`) and GPU 1 (`0000:03:00.0`) were completely untouched.  
**Module Isolation:** All new code lives strictly under [core0_lab/m3_train/](.). **ZERO** edits were made to `core0_lab/m3_data/`, `core0_lab/pack_forge/`, `core0_lab/tandem_wsd/`, or `core0_lab/fusion_primitives/`.

---

## 1. Deliverables Summary

| File | Role & Key Capabilities |
| :--- | :--- |
| [\_\_init\_\_.py](__init__.py) | Public Apache-2.0 package exports for `arm_f3_bloom`, `shard_loader`, and `snapshot_manager`. |
| [arm_f3_bloom.py](arm_f3_bloom.py) | Vectorized GPU/CPU `Static1BitBloomAdmissionFilter` reading `C0F3BLM1` (`arm_f3_crossdoc_bloom.bin`) with heterogeneous per-order `num_slots`/`num_hashes`, bit-exact SplitMix64 parity vs `arm_f3_bloom_accel.cpp` & 2-bit `BloomAdmissionFilter`, `canonical_lut_sha256` verification, durable PID+random `.tmp` + `fsync` + `os.replace` writer, and 50% lower Bloom VRAM vs 2-bit counters. |
| [shard_loader.py](shard_loader.py) | Zero-copy `np.memmap` streaming multi-shard `uint16` + `.doc_offsets.u64` loader matching `build_m3_shards.py`; strict multi-epoch physical-document disjointness across arbitrary `world_size` (`1..4+`); intact-document causal `turn_ids`/`is_user_prompt` carried cleanly across continuation windows; cross-doc `EOS -> BOS` `-100` masking; bit-exact `state_dict`/`load_state_dict` + zero-repeat `world_size` resize; unconditional `universal_core` fallback when `ephemeral/` shards are absent; validated `--mixture-override` with `250`-step linear ramp & hard `P0-6` quarantine; and `DevLockedLoader` for `dev_locked/`. |
| [run_core0_500m_m3.py](run_core0_500m_m3.py) | Production `Core0-500M` (`2+4+2`, `H=2304`, `D_ff=6144`, `16Q:4KV×128`, `V=65,536`, `R=2`) + `tiny_cpu_test` trainer with locked **`Arm F3`** Tier-1 Engram (`L2 + 20-Head Context Gate + 4×8d + Offline Cross-Doc df >= 3`), Phase 1 (`0 → 5B`) → zero-copy Phase 2 **`Arm C-v2` `v3.1`** Tandem WSD transition (`live_cast_ratio=0.25`, `cast_tau_quantile=0.80`, `1/n_sc_micro` grad norm, `2×` 180°-staggered `4E top-1` ephemeral slots with `>= 3× warmup_active_steps`, `20%` Universal Core control-token KL anchor, `15%` turn-scoped `e_null` with `kb_override_blend=0.95`, `BusRMSClamp`, `<bos>` zero-mask), `torchrun` DDP + ZeRO-1, in-place `--compile`, single-load authoritative `trainer_state.pt` resume, ROCm `gfx1201` safety guards (`PYTORCH_ALLOC_CONF`/`HIP`/`CUDA` `expandable_segments` reject, `num_alloc_retries == 0`, `<= 30.2 GiB`, `--require-gpu`, `--expected-pci-bus-id`), NaN diagnostic dump, and all-reduced `SIGTERM`/`SIGINT`/`--deadline-epoch`/30-min periodic atomic saves to `checkpoint_dir/latest/`. |
| [snapshot_manager.py](snapshot_manager.py) | Immutable (`0o444` read-only) atomic daily rollback snapshot manager (`save-snapshot`, `verify-snapshot`, `restore-snapshot`, `list-snapshots`, opt-in `archive-to-hf` with mutually exclusive `--dry-run` default vs `--execute`, commit-pinned remote SHA-256 verification before `--prune-local-after-verify`, strict path-traversal/symlink rejection, and torn `metadata.json` SHA cross-checking). |
| [morning_eval_m3.py](morning_eval_m3.py) | `08:00 EST` Morning Scorecard evaluating `dev_locked/` across all 4 pillars (`prose`, `programming`, `stem`, `universal_core`) + `rare_entity` + `<c>`-masked (exact token-weighted `overall_nll` & `macro_pillar_nll`), **BOTH** Standalone Trunk + Tier-1 AND full Phase-2 Live-CAST (`forward_trunk_with_cast_bus`, `cast_abstain_rate`, `tau_p`), deterministic greedy + seeded inclusive-nucleus `T=0.4` live tasting across 5 fixed non-vault prompts decoded with `core0_64k_tokenizer.json` (with NaN-logit protection), rollback-safe day-over-day diffs (`step < current_step`), atomic JSON receipts, and appended `daily_scorecard.md`. |
| [run_m3_2gpu_driver.sh](run_m3_2gpu_driver.sh) | Detached `docker run -d --entrypoint bash --ulimit core=0:0 --security-opt no-new-privileges:true` `2× R9700` / `1× R9700` launcher resolving numeric host GIDs for `/dev/kfd` & `/dev/dri/renderD*`, passing `--require-gpu`, isolating GPU 1 (`--expected-pci-bus-id 3`, `--grad-accum-steps 16`) when `--gpus 1`, DST-safe UTC curfew arithmetic (`--until-hhmm 08:00` / `21:55` minus `240s`), read-only `/workspace:ro` mount, inductor cache off `/`, `< 85%` disk check, and worker-only `SIGTERM` `stop` (`pkill -TERM -f '[r]un_core0_500m_m3\.py'`) avoiding torchelastic's 30s `SIGKILL`. |
| [test_m3_train.py](test_m3_train.py) | 9-suite 100% CPU-only unit & integration suite covering every requirement and every dual-audit regression case. |

---

## 2. Dual Clean-Context Code Audit Summary (`Gemini Carbon High` + `Amazon Ergo 1.0`)

Audited independently by **two clean-context reviewers** (**Gemini Carbon High** — Slice A + Slice B — AND **Amazon Ergo 1.0**). Every `P0`, `P1`, and high-value `P2` finding was fixed and locked down with regression tests:

| Severity | Reviewer(s) | File / Symbol | Finding Summary | Fix Applied & Verified |
| :---: | :---: | :--- | :--- | :--- |
| **P0** | Ergo `#1` | `shard_loader.py` (`DomainShardStream`) | Independent rank epoch wraps permuted all `total_docs`, letting fast-wrapping ranks collide with peer ranks on the same physical doc. | Partitioned physical docs statically into disjoint per-rank sets (`g_doc % world_size == rank`); epoch `>= 1` shuffles strictly inside each rank's disjoint slice. Regression-tested across 3 epochs (`world_size = 1..4`) on odd-count variable-length docs. |
| **P0** | Carbon A `P0-1` | `run_core0_500m_m3.py` (`transition_phase1_to_phase2`) | Live Phase 1→2 transition retained `1.87 GiB` stale trunk `.grad` + dual optimizers and serialized `~3.75 GiB` `trunk_opt_sd` through NCCL `broadcast_object_list` (OOM / `num_alloc_retries > 0` risk on R9700). | Freed `old_trainer.trunk.zero_grad(set_to_none=True)` before Phase-2 allocation and transferred `old_trainer.trunk_optimizer` directly (0 bytes extra VRAM, 0 bytes NCCL broadcast, exact local ZeRO-1 shards preserved!). |
| **P0** | Carbon A `P0-2`, Ergo `#5` | `shard_loader.py` (`M3ShardStreamManager.next_batch`, `parse_mixture_override`) | Empty `ephemeral/` dir crashed Phase 2 with `KeyError` (never hit `universal_core` fallback); typos or Phase-1 `"ephemeral"` overrides weren't rejected at parse time. | Implemented unconditional `universal_core` fallback when `ephemeral_domains` is empty; validated allowed mixture keys at parse time & startup. Tested end-to-end Phase 2 with zero ephemeral shards. |
| **P0** | Carbon B `#1` | `run_m3_2gpu_driver.sh` | Symbolic `--group-add video --group-add render` resolves container GIDs instead of host GID `990`, risking `/dev/kfd` permission denied + silent CPU fallback. | Dynamically resolved numeric host GIDs via `stat -c '%g'` and added `--require-gpu` hard assertion in `run_core0_500m_m3.py`. |
| **P0** | Carbon B `#2`, Ergo `#11` | `run_m3_2gpu_driver.sh` (`stop`) | Signaling `torchrun` PID 1 triggers `torchelastic`'s hardcoded 30s `SIGKILL` mid-checkpoint; unbracketed `pkill -f` matched `bash -lc`. | Changed `stop` to worker-only self-excluding `pkill -TERM -f '[r]un_core0_500m_m3\.py'` so workers cooperatively save and exit `0` within the full `300s` budget. Verified on real 2-rank `torchrun` ZeRO-1 Phase-2 `SIGTERM` test! |
| **P0** | Carbon B `#3`, Ergo `#9` | `snapshot_manager.py` (`verify_snapshot`, `restore_snapshot`) | Manifest `files` keys were not path-traversal/symlink validated (`../../victim`, `/abs/victim`). | Added `_validate_manifest_relpath` enforcing canonical relative POSIX paths, zero symlinks, and `resolve().is_relative_to(root.resolve())`. Verified in `test_07`. |
| **P0** | Carbon B `#4`, Ergo `#7` | `morning_eval_m3.py` | Phase-2 checkpoints dropped sidecars/Tier-2/CAST and evaluated with `sidecar=None` only. | Reconstructed Phase-2 starter sidecars, Tier-2 Engrams, `CausalTurnCastRouter`, and `StaticMultiPackBusDispatcher`, reporting BOTH standalone unplugged trunk AND full Live-CAST Phase-2 metrics + tasting. Verified in `test_08`. |
| **P1** | Ergo `#2`, Carbon A `P2-3` | `shard_loader.py` (`DomainShardStream`) | Continuation windows reset turn IDs and falsely marked plain-doc continuations `is_user_prompt=True`; split chat user turns lost `in_user` across windows. | Computed causal `turn_ids` & `is_user_prompt` once per intact document and carried parallel arrays in `_carry_turn_id`/`_carry_is_user` (serialized in `state_dict`). Verified in `test_01`. |
| **P1** | Carbon A `P1-1`, Ergo `#3`, `#6` | `run_core0_500m_m3.py` | Torn `metadata.json` vs `trainer_state.pt` broke resume; resume silently replaced saved `phase2_start_tokens`/`kb_override_blend`; duplicate `torch.load` peaked `~64 GiB` RAM on 2 ranks. | Single authoritative `load_atomic_checkpoint(trainer_state.pt)` load on resume, SHA-256 verification when metadata matches generation, automatic recipe restoration from `m3_meta`, and `_load_checkpoint_dict_into_trainer` avoiding duplicate loads. Verified in `test_03`. |
| **P1** | Carbon A `P1-2` | `run_core0_500m_m3.py` (`get_m3_preset`) | `ephemeral_lifecycle_tokens=25M` had half-lifecycle `12.5M < 1500 * 16.4K ≈ 24.6M`, collapsing 180° stagger. | Set per-slot active lifecycle to `125_000_000` (`core0_500m`) and `4_096` (`tiny_cpu_test`) so `lifecycle / 2 > min_active_steps * tok_per_step`. |
| **P1** | Carbon A `P1-3` | `arm_f3_bloom.py`, `run_core0_500m_m3.py` | Missing `--canon-lut` silently fell back to identity LUT without verifying `canonical_lut_sha256` in `C0F3BLM1`. | Fail-fast if explicit `--canon-lut` is missing and verified `canonical_lut_sha256` against the Bloom header. Verified in `test_02`. |
| **P1** | Carbon A `P1-4` | `run_core0_500m_m3.py` | `check_rocm_allocator_env_safety` missed `PYTORCH_ALLOC_CONF` (PyTorch 2.5+) and ran after `_init_distributed`. | Added `PYTORCH_ALLOC_CONF` and moved check before `_init_distributed`. Verified in `test_03`. |
| **P1** | Ergo `#4` | `run_core0_500m_m3.py` (`build_phase2_components`) | `torch.manual_seed` perturbed CUDA RNG without saving/restoring CUDA RNG state. | Wrapped `build_phase2_components` in device-aware `torch.random.fork_rng(devices=...)`. |
| **P1** | Carbon A `P1-5`, Ergo `P2` | `arm_f3_bloom.py` (`write_arm_f3_bloom_binary`) | Non-unique temp filename, missing `fsync`, and `extra_header` could clobber structural keys. | Unique PID+random temp name, contiguous `bits_cpu`, file + dir `fsync`, and applied `extra_header` before structural keys. Verified in `test_02`. |
| **P1** | Carbon B `#5`, Ergo `P2` | `run_m3_2gpu_driver.sh` (`compute_deadline_epoch`) | Naive local `timedelta` shifted DST spring-forward/fall-back deadlines by `+56m / -64m`; unvalidated empty deadline. | Normalized wall time in `America/New_York`, subtracted margin strictly in UTC seconds, and validated numeric epoch in bash. Verified across spring-forward, nonexistent `02:30`, fall-back, and midnight wrap in `test_09`. |
| **P1** | Carbon B `#6`, `#8`, Ergo `#8` | `snapshot_manager.py` | Hardlinked snapshots stayed writable (`0644`); no torn `metadata.json` SHA cross-check; non-recursive `.tmp` check. | `chmod 0o444` on all snapshot files (immutable against in-place writes while `os.replace` in `latest/` still works!), cross-checked `trainer_state_sha256`/bytes, and switched `.tmp` checks to `rglob("*")`. Verified in `test_07`. |
| **P1** | Carbon B `#7`, Ergo `P2` | `snapshot_manager.py` (`archive-to-hf`) | `--dry-run` was ignored when paired with `--execute`; unpinned `get_paths_info` revision; tombstone wrote `"pruned_local": false`. | Made `--dry-run`/`--execute` mutually exclusive, pinned `revision=commit_oid` + `force_download=True`, required non-None remote size & `commit_oid`, and recorded `"pruned_local": true` in tombstone. Verified with mocked `HfApi` in `test_07`. |
| **P1** | Carbon B `#9`, `#10`, Ergo `P2` | `morning_eval_m3.py`, `run_m3_2gpu_driver.sh` | `c_arith` prompted inside `-100`-masked span; off-by-one `top_p` collapsed to greedy; NaN logits crashed; rollback diffed against future steps; `--gpus 1` halved global batch size without GPU 1 PCI assertion; `overall_nll` was macro-mean instead of token-weighted. | Ended `c_arith` post-`</c>`, fixed inclusive `(cdf - sorted_p) < top_p` with `stable=True`, added NaN-logit guard, required `candidate_step < current_step`, reported exact token-weighted `overall_nll` + explicit `macro_pillar_nll`, and configured `--gpus 1` with `--expected-pci-bus-id 3` + `--grad-accum-steps 16`. Verified in `test_08` & `test_09`. |
| **P2** | Carbon A `P2-1/2/3/4`, Carbon B `#11/12`, Ergo `P2` | Multiple | Skip `dist.destroy_process_group()` on unhandled DDP exception; preserve `--mixture-override` across Phase 1→2; validate `doc_offsets` strictly; rebuild `_seeds_tensor` from `self.seeds`; validate eval tags; `require_arg`, `grep -Fxq`, `:ro` workspace, inductor cache off `/`, `--security-opt no-new-privileges:true`, `< 85%` disk guard. | All applied and verified in `test_01`–`test_09`. |

---

## 3. CPU-Only Verification Results (`9 / 9 PASS`, `77.35s`, ZERO GPU Touch)

Executed strictly CPU-only inside `vllm-rocm-qwen4:gfx1201-fla` (`torch 2.13.0+rocm10.0.0`, `cuda_avail=False`, `gloo=True`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`, `--user 1000:1000`):

1. **`test_01_shard_loader_continuity_multi_epoch_disjointness_and_masks` — PASS:** Bit-exact cursor continuity, cross-doc `EOS -> BOS` `-100` masking, 3-epoch variable-length physical-doc disjointness across `world_size = 1..4`, continuation-window `turn_ids`/`is_user_prompt` accuracy (plain & split chat), zero-repeat `2 → 3` resize, missing-ephemeral `universal_core` fallback, validated `250`-step mixture ramp, `P0-6` quarantine rejection, and `DevLockedLoader`.
2. **`test_02_arm_f3_static_1bit_bloom_bit_exact_parity` — PASS:** Heterogeneous per-order `C0F3BLM1` roundtrip (`bigram 2048/k=5`, `skip_bigram_1 4096/k=7`, `skip_bigram_2 2048/k=6`, `trigram 8192/k=9`), `extra_header` clobber protection, `100%` bit-exact parity vs 2-bit `BloomAdmissionFilter`, `canonical_lut_sha256` mismatch rejection, and `0.00e+00` INT4 export parity.
3. **`test_03_1rank_cpu_phase1_phase2_recipe_restore_and_guards` — PASS:** `PYTORCH_ALLOC_CONF=expandable_segments:True` guard, Phase 1 → Phase 2 transition, torn `metadata.json` recovery from authoritative `trainer_state.pt` with preserved `phase2_start_tokens`, and Phase 2 with zero ephemeral shards.
4. **`test_04_2rank_gloo_ddp_zero1_torchrun` — PASS:** Real `torchrun --standalone --nproc_per_node=2` (`gloo` + ZeRO-1 `ZeroRedundancyOptimizer`) Phase 1 → Phase 2 zero-copy transition (`2×` global tokens, consolidated `trainer_state.pt`, zero `.tmp`) + clean multi-rank resume (`step 3 → 5`).
5. **`test_05_real_sigterm_stop_and_bit_exact_resume_parity` — PASS:**
   - **1-Rank Phase 1:** Real OS `SIGTERM` mid-run → atomic checkpoint (`rc=0`, zero `.tmp`) → resume to step 6 with **exact `0.0` diff** across CE loss, trunk weights, Tier-1 Engram INT8/scales, and shard cursors/carry buffers.
   - **2-Rank `torchrun` ZeRO-1 Phase 2:** Real worker-only `SIGTERM` (identical to `run_m3_2gpu_driver.sh stop`) → clean exit `rc=0` → resume to step 4 with **exact `0.0` diff** across trunk, ALL starter & ephemeral sidecars, `cast_router`, and per-rank shard cursors!
6. **`test_06_deadline_epoch_clean_early_exit` — PASS:** Clean early exit (`rc=0`, `stop_reason="deadline_epoch"`, zero `.tmp` files).
7. **`test_07_snapshot_manager_immutability_security_and_hf` — PASS:** Default `auto` `0o444` immutability (`PermissionError` on in-place write while atomic `os.replace` succeeds), torn-metadata rejection, path-traversal (`../../`, `/abs`) rejection, 1-byte tamper detection, atomic rollback, CLI `--dry-run`/`--execute` mutual exclusion, HF `--dry-run` (0 network calls), and mocked `HfApi` commit-pinned remote verification (mismatch preserves local; verified prune removes local and records `"pruned_local": true`).
8. **`test_08_morning_eval_m3_phase1_phase2_sampling_and_rollback_diff` — PASS:** Inclusive nucleus `top_p=0.90` boundary (`probs=[0.55, 0.40, 0.05]`), NaN-logit guard, Day 1 Phase 1 + Day 2 Phase 2 full Live-CAST eval (`overall_nll`, `macro_pillar_nll`, 4 pillars, `rare_entity`, `<c>-masked`, `phase2_cast`, 5-prompt greedy/T=0.4 tasting decoded with `core0_64k_tokenizer.json`), day-over-day diffs, and rollback-safe `_find_previous_receipt`.
9. **`test_09_driver_script_dst_gids_isolation_and_stop` — PASS:** `bash -n`, 2-GPU & 1-GPU `--dry-run` (numeric host GIDs, `--require-gpu`, `--expected-pci-bus-id 3`, `--grad-accum-steps 16`, `--ulimit core=0:0`, `HSA_ENABLE_COREDUMP=0`, `:ro` workspace, worker-only `stop`), and exact `240s` UTC margin across DST spring-forward, nonexistent `02:30`, fall-back, and midnight wrap.

---

## 4. Production Launch & Daily Operations Cheatsheet

```bash
# 1. Nightly 2x R9700 launch (auto-stops 4m before 08:00 EST with atomic flush):
./core0_lab/m3_train/run_m3_2gpu_driver.sh start --until-hhmm 08:00 --gpus 2 --compile

# 2. Optional daytime 1x R9700 launch on GPU 1 only (keeps GPU 0 :8002 untouched, GA=16 batch-invariant):
./core0_lab/m3_train/run_m3_2gpu_driver.sh start --until-hhmm 21:55 --gpus 1 --compile

# 3. Graceful manual stop (worker-only SIGTERM -> atomic save -> exit 0):
./core0_lab/m3_train/run_m3_2gpu_driver.sh stop --container-name core0-m3-train-2gpu

# 4. Daily immutable rollback snapshot + verify:
python3 core0_lab/m3_train/snapshot_manager.py save-snapshot --tag day_001
python3 core0_lab/m3_train/snapshot_manager.py verify-snapshot --tag day_001

# 5. 08:00 EST Morning Scorecard & 5-prompt live tasting (inside container):
python3 core0_lab/m3_train/morning_eval_m3.py --tag day_001

# 6. Rollback if a daily mixture override regresses:
python3 core0_lab/m3_train/snapshot_manager.py restore-snapshot --tag day_001
```
