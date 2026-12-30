# SPDX-License-Identifier: Apache-2.0
"""Core 0 Stage C3 (M3) Core0-500M Nightly WSD Training Harness, Rollback Snapshots & Morning Eval.

100% open-source (Apache-2.0). Read-only consumer of ``core0_lab/m3_data``,
``core0_lab/pack_forge``, ``core0_lab/tandem_wsd``, and ``core0_lab/fusion_primitives``.
"""

from .arm_f3_bloom import (
    BLOOM_MAGIC,
    BLOOM_SEED_BASES,
    ORDER_NAMES,
    Static1BitBloomAdmissionFilter,
    build_arm_f3_tier1_engram_from_bloom,
    load_canonical_lut,
    read_arm_f3_bloom_binary,
    write_arm_f3_bloom_binary,
)
from .shard_loader import (
    DEFAULT_PHASE1_MIXTURE,
    DEFAULT_PHASE2_MIXTURE,
    EPHEMERAL_DOMAINS,
    PRIMARY_PILLARS,
    DevLockedLoader,
    DomainShardStream,
    M3ShardStreamManager,
    MixtureRampScheduler,
    parse_mixture_override,
)
from .snapshot_manager import (
    archive_to_hf,
    list_snapshots,
    restore_snapshot,
    save_snapshot,
    verify_snapshot,
)

__all__ = [
    "BLOOM_MAGIC",
    "BLOOM_SEED_BASES",
    "DEFAULT_PHASE1_MIXTURE",
    "DEFAULT_PHASE2_MIXTURE",
    "DevLockedLoader",
    "DomainShardStream",
    "EPHEMERAL_DOMAINS",
    "M3ShardStreamManager",
    "MixtureRampScheduler",
    "ORDER_NAMES",
    "PRIMARY_PILLARS",
    "Static1BitBloomAdmissionFilter",
    "archive_to_hf",
    "build_arm_f3_tier1_engram_from_bloom",
    "list_snapshots",
    "load_canonical_lut",
    "parse_mixture_override",
    "read_arm_f3_bloom_binary",
    "restore_snapshot",
    "save_snapshot",
    "verify_snapshot",
    "write_arm_f3_bloom_binary",
]
