# SPDX-License-Identifier: Apache-2.0
"""Memory-Mapped Multi-Shard uint16 Streaming Loader & Immutable dev_locked Reader.

Exact format match with ``core0_lab/m3_data/build_m3_shards.py``:
  - Train shards:     ``<shard_root>/train/{prose,programming,stem,universal_core}/shard_*.u16``
                      paired with ``shard_*.doc_offsets.u64`` (uint64[n_docs + 1])
  - Ephemeral shards: ``<shard_root>/ephemeral/{legal_finance,history,sql_data,game_rules}/shard_*.u16``
                      paired with ``shard_*.doc_offsets.u64``
  - Locked dev suite: ``<shard_root>/dev_locked/val_{prose,programming,stem,universal_core}.u16``
                      + optional ``rare_entity_mask.npy``, ``dev_c_masked.u16``,
                      ``dev_c_masked.loss_mask.u8``, ``dev_locked_manifest.json``

Hardened Dual-Audit Guarantees:
  - Zero-copy ``np.memmap`` reading across arbitrary shard counts.
  - Strict multi-epoch cross-rank physical-document disjointness (Ergo P0-1):
    physical documents are partitioned into strictly disjoint per-rank ownership sets
    ``{g_doc : g_doc % world_size == rank}``; epoch >= 1 deterministically shuffles ONLY
    within each rank's disjoint physical subset, so ranks can NEVER collide on the same
    physical document even when variable document lengths cause asynchronous epoch wraps!
  - Intact document-level causal turn/prompt labeling carried across window boundaries
    (Ergo P1-2 & Carbon P2-3): continuation windows NEVER receive bogus user-prompt flags
    or reset turn IDs mid-turn, and exact ``.doc_offsets.u64`` boundaries work even for
    small synthetic vocabularies.
  - Cross-document ``EOS -> BOS`` transitions are masked to ``target = -100``.
  - Bit-exact ``state_dict()`` / ``load_state_dict()`` across nights (zero repeated or
    skipped tokens at constant ``world_size``, and zero-repeat watermark advance across
    ``world_size`` changes).
  - Unconditional ``universal_core`` fallback when ``ephemeral/`` shards are absent
    (Carbon P0-2 & Ergo P1-5), plus strict ``parse_mixture_override`` validation and
    hard P0-6 Stranger-Domain quarantine enforcement.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from core0_lab.fusion_primitives.bus_tokens import (
    TOK_ARROW,
    TOK_BOS,
    TOK_C_CLOSE,
    TOK_C_OPEN,
    TOK_EOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_OBS_CLOSE,
    TOK_OBS_OPEN,
    TOK_TOOL_RESP_CLOSE,
    TOK_TOOL_RESP_OPEN,
    TOK_USER,
)
from core0_lab.tandem_wsd.bus_v31 import assert_domain_not_quarantined
from core0_lab.tandem_wsd.wsd_trainer import MixtureRampScheduler

PRIMARY_PILLARS: Tuple[str, ...] = ("prose", "programming", "stem", "universal_core")
EPHEMERAL_DOMAINS: Tuple[str, ...] = ("legal_finance", "history", "sql_data", "game_rules")
VALID_MIXTURE_KEYS: frozenset[str] = frozenset(PRIMARY_PILLARS) | frozenset({"ephemeral"}) | frozenset(EPHEMERAL_DOMAINS)

# Sorted alphabetically so key iteration order is 100% PYTHONHASHSEED-invariant across DDP ranks!
DEFAULT_PHASE1_MIXTURE: Dict[str, float] = {
    "programming": 0.25,
    "prose": 0.30,
    "stem": 0.20,
    "universal_core": 0.25,
}

DEFAULT_PHASE2_MIXTURE: Dict[str, float] = {
    "ephemeral": 0.10,
    "programming": 0.225,
    "prose": 0.27,
    "stem": 0.18,
    "universal_core": 0.225,
}


def parse_mixture_override(
    spec: str,
    *,
    allowed_domains: Optional[Collection[str]] = None,
) -> Dict[str, float]:
    """Parse ``'prose=0.35,programming=0.25,stem=0.20,universal_core=0.20'`` safely."""
    if not spec or not spec.strip():
        raise ValueError("Empty mixture specification")
    allowed = VALID_MIXTURE_KEYS if allowed_domains is None else frozenset(allowed_domains)
    raw: Dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        sep = "=" if "=" in item else ":"
        if sep not in item:
            raise ValueError(f"Invalid mixture item {item!r}; expected 'domain=weight'")
        k, v_str = item.split(sep, 1)
        dom = k.strip()
        assert_domain_not_quarantined(dom, context="mixture override")
        if dom not in allowed:
            raise ValueError(
                f"Unknown or disallowed mixture domain {dom!r}; allowed: {sorted(allowed)}"
            )
        val = float(v_str.strip())
        if val < 0.0:
            raise ValueError(f"Negative mixture weight for {dom!r}: {val}")
        raw[dom] = val
    tot = sum(raw.values())
    if not raw or tot <= 0.0:
        raise ValueError(f"Mixture weights must sum to > 0, got {raw}")
    return {k: raw[k] / tot for k in sorted(raw.keys())}


def _domain_seed_offset(domain: str) -> int:
    return zlib.crc32(domain.encode("utf-8")) & 0x7FFF_FFFF


def _label_intact_document_turns(
    doc_tokens: Sequence[int],
    start_turn_id: int,
    *,
    bos_id: int = TOK_BOS,
    im_start_id: int = TOK_IM_START,
    im_end_id: int = TOK_IM_END,
    user_id: int = TOK_USER,
) -> Tuple[List[int], List[bool], int]:
    """Compute exact causal ``(turn_ids, is_user_prompt, next_turn_id)`` over ONE intact document.

    Because labeling runs on the complete document BEFORE window slicing, continuation
    windows preserve exact in-turn identity and never invent spurious user-prompt flags!
    """
    n = len(doc_tokens)
    if n == 0:
        return [], [], start_turn_id

    turn_ids: List[int] = [start_turn_id] * n
    is_user: List[bool] = [False] * n
    cur_turn = start_turn_id

    has_user_tag = user_id >= 0 and (user_id in doc_tokens)
    if has_user_tag:
        in_user = False
        seen_first_user = False
        for i in range(n):
            tok = doc_tokens[i]
            nxt = doc_tokens[i + 1] if (i + 1 < n) else -1
            if tok == im_start_id and nxt == user_id:
                if seen_first_user:
                    cur_turn += 1
                seen_first_user = True
                in_user = True
                turn_ids[i] = cur_turn
                is_user[i] = True
            elif in_user:
                turn_ids[i] = cur_turn
                is_user[i] = True
                if tok == im_end_id:
                    in_user = False
            else:
                turn_ids[i] = cur_turn
    else:
        content_start = 1 if (bos_id >= 0 and doc_tokens[0] == bos_id) else 0
        content_len = n - content_start
        if content_len > 0:
            prefix_len = min(64, max(1, content_len // 3))
            for i in range(content_start, content_start + prefix_len):
                is_user[i] = True
        else:
            is_user[0] = True

    return turn_ids, is_user, cur_turn + 1


def _rezero_window_turn_ids(raw_turns: Sequence[int]) -> List[int]:
    """Compact arbitrary monotonic carried turn IDs inside a single row to 0..K-1 cleanly."""
    mapping: Dict[int, int] = {}
    out: List[int] = []
    nxt = 0
    for t in raw_turns:
        if t < 0:
            out.append(-1)
            continue
        cid = mapping.get(t)
        if cid is None:
            cid = nxt
            mapping[t] = cid
            nxt += 1
        out.append(cid)
    return out


@dataclass
class _ShardEntry:
    tokens_path: Path
    offsets_path: Path
    num_tokens: int
    num_docs: int
    tokens_mm: np.memmap
    offsets: np.ndarray  # uint64[num_docs + 1]
    doc_start_global: int


class DomainShardStream:
    """Deterministic memory-mapped multi-shard document stream for a single domain.

    Strict multi-epoch cross-rank disjointness:
      - Physical documents are partitioned statically by ``g_doc % world_size == rank``
        into ``self._rank_phys_docs`` (non-overlapping across ranks!).
      - Epoch 0 iterates ``self._rank_phys_docs`` in order; epoch >= 1 deterministically
        permutes ONLY ``self._rank_phys_docs`` (rank-local permutation of a disjoint set).
      - Therefore NO two ranks can EVER read the same physical document in any epoch, even
        when variable document lengths cause ranks to wrap epochs at different steps!
    """

    def __init__(
        self,
        domain: str,
        domain_dir: Path,
        *,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2026,
        bos_id: int = TOK_BOS,
        eos_id: int = TOK_EOS,
        vocab_size: int = 65_536,
    ) -> None:
        assert_domain_not_quarantined(domain, context="DomainShardStream")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank}, world_size={world_size}")

        self.domain = str(domain)
        self.domain_dir = Path(domain_dir)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.vocab_size = int(vocab_size)

        self.shards: List[_ShardEntry] = []
        self.total_tokens: int = 0
        self.total_docs: int = 0
        self._doc_shard_starts: np.ndarray = np.empty(0, dtype=np.int64)

        self._discover_shards()

        if self.total_docs < self.world_size:
            raise ValueError(
                f"Domain {self.domain!r} has only {self.total_docs} docs < world_size={self.world_size}; "
                "cannot guarantee strictly disjoint cross-rank document ownership!"
            )

        # Strictly disjoint physical document IDs owned by this rank across ALL epochs!
        self._rank_phys_docs: np.ndarray = np.arange(
            self.rank, self.total_docs, self.world_size, dtype=np.int64
        )
        self.rank_num_docs: int = int(self._rank_phys_docs.size)

        # Deterministic per-rank cursor state
        self.epoch: int = 0
        self.rank_slot_idx: int = 0  # index into _rank_phys_docs [0 .. rank_num_docs)
        self.docs_consumed: int = 0
        self.tokens_yielded: int = 0
        self._next_turn_id: int = 0

        # Parallel carry buffers preserving intact-document masks across window boundaries!
        self._carry_tokens: List[int] = []
        self._carry_doc_start: List[bool] = []
        self._carry_turn_id: List[int] = []
        self._carry_is_user: List[bool] = []
        self._epoch_perm_cache: Optional[Tuple[int, np.ndarray]] = None

    @property
    def next_doc_idx(self) -> int:
        """Global logical document cursor (``rank + rank_slot_idx * world_size``)."""
        return self.rank + self.rank_slot_idx * self.world_size

    def _discover_shards(self) -> None:
        shard_files = sorted(self.domain_dir.glob("shard_*.u16"))
        if not shard_files:
            raise FileNotFoundError(f"No shard_*.u16 files found in {self.domain_dir}")

        cum_docs = 0
        starts: List[int] = []
        for tok_p in shard_files:
            off_p = tok_p.with_suffix(".doc_offsets.u64")
            if tok_p.stat().st_size == 0:
                continue
            mm = np.memmap(tok_p, dtype=np.uint16, mode="r")
            n_tok = int(mm.size)
            if off_p.is_file():
                f_sz = off_p.stat().st_size
                if f_sz < 16 or (f_sz % 8) != 0:
                    raise ValueError(
                        f"Corrupt or truncated doc_offsets file {off_p}: size={f_sz} bytes"
                    )
                offs = np.fromfile(off_p, dtype=np.uint64)
                if (
                    offs.size < 2
                    or int(offs[0]) != 0
                    or int(offs[-1]) > n_tok
                    or bool(np.any(offs[1:] < offs[:-1]))
                ):
                    raise ValueError(
                        f"Malformed doc_offsets {off_p}: len={offs.size}, "
                        f"first={offs[0] if offs.size else None}, last={offs[-1] if offs.size else None}, n_tok={n_tok}"
                    )
                n_docs = int(offs.size) - 1
            else:
                # Only if .doc_offsets.u64 does not exist at all: fixed 1024-tok pseudo-docs
                chunk = 1024
                offs_list = list(range(0, n_tok, chunk))
                if offs_list[-1] != n_tok:
                    offs_list.append(n_tok)
                offs = np.asarray(offs_list, dtype=np.uint64)
                n_docs = int(offs.size) - 1

            if n_docs <= 0:
                continue
            starts.append(cum_docs)
            self.shards.append(
                _ShardEntry(
                    tokens_path=tok_p,
                    offsets_path=off_p,
                    num_tokens=n_tok,
                    num_docs=n_docs,
                    tokens_mm=mm,
                    offsets=offs,
                    doc_start_global=cum_docs,
                )
            )
            cum_docs += n_docs
            self.total_tokens += n_tok

        if cum_docs == 0:
            raise ValueError(f"All shards in {self.domain_dir} are empty (0 docs)")
        self.total_docs = cum_docs
        self._doc_shard_starts = np.asarray(starts, dtype=np.int64)

    def _map_rank_slot_to_phys_doc(self, slot_idx: int) -> int:
        """Map rank-local slot -> physical doc ID strictly within ``self._rank_phys_docs``."""
        if self.epoch == 0:
            return int(self._rank_phys_docs[slot_idx])
        if self._epoch_perm_cache is None or self._epoch_perm_cache[0] != self.epoch:
            rng = np.random.default_rng(
                self.seed
                + self.epoch * 1_000_003
                + _domain_seed_offset(self.domain)
                + self.rank * 7_919
            )
            perm = rng.permutation(self.rank_num_docs)
            self._epoch_perm_cache = (self.epoch, perm)
        return int(self._rank_phys_docs[int(self._epoch_perm_cache[1][slot_idx])])

    def _read_physical_doc(self, phys_doc_idx: int) -> np.ndarray:
        s_idx = int(np.searchsorted(self._doc_shard_starts, phys_doc_idx, side="right")) - 1
        entry = self.shards[s_idx]
        local_d = phys_doc_idx - entry.doc_start_global
        a = int(entry.offsets[local_d])
        b = int(entry.offsets[local_d + 1])
        return np.asarray(entry.tokens_mm[a:b], dtype=np.int64)

    def pop_next_physical_doc(self) -> Tuple[int, np.ndarray]:
        """Fetch next rank-owned intact ``(phys_doc_id, tokens)`` with bounded retry guard."""
        max_attempts = max(2, 2 * self.rank_num_docs)
        for _ in range(max_attempts):
            if self.rank_slot_idx >= self.rank_num_docs:
                self.epoch += 1
                self.rank_slot_idx = 0
            slot = self.rank_slot_idx
            self.rank_slot_idx += 1
            phys = self._map_rank_slot_to_phys_doc(slot)
            doc = self._read_physical_doc(phys)
            self.docs_consumed += 1
            if doc.size >= 2:
                return phys, doc
        raise RuntimeError(
            f"Domain {self.domain!r} rank {self.rank} contains zero documents with length >= 2!"
        )

    def _pop_next_doc(self) -> np.ndarray:
        _, doc = self.pop_next_physical_doc()
        return doc

    def _ensure_carry(self, min_len: int) -> None:
        eff_bos = self.bos_id if self.bos_id < self.vocab_size else -1
        eff_im_start = TOK_IM_START if TOK_IM_START < self.vocab_size else -1
        eff_im_end = TOK_IM_END if TOK_IM_END < self.vocab_size else -1
        eff_user = TOK_USER if TOK_USER < self.vocab_size else -1

        while len(self._carry_tokens) < min_len:
            doc = self._pop_next_doc()
            if self.vocab_size < 65_536:
                doc = np.where(doc < self.vocab_size, doc, doc % self.vocab_size)
            doc_list = doc.tolist()
            n_d = len(doc_list)
            t_ids, u_flags, next_tid = _label_intact_document_turns(
                doc_list,
                self._next_turn_id,
                bos_id=eff_bos,
                im_start_id=eff_im_start,
                im_end_id=eff_im_end,
                user_id=eff_user,
            )
            self._next_turn_id = next_tid
            self._carry_tokens.extend(doc_list)
            self._carry_doc_start.append(True)
            if n_d > 1:
                self._carry_doc_start.extend([False] * (n_d - 1))
            self._carry_turn_id.extend(t_ids)
            self._carry_is_user.extend(u_flags)

    def next_batch(self, batch_size: int, seq_len: int) -> Dict[str, torch.Tensor]:
        """Stream a packed, document-boundary-aware ``[batch_size, seq_len]`` batch."""
        if batch_size < 1 or seq_len < 2:
            raise ValueError(f"Expected batch_size >= 1 and seq_len >= 2, got ({batch_size}, {seq_len})")

        x_np = np.empty((batch_size, seq_len), dtype=np.int64)
        y_np = np.empty((batch_size, seq_len), dtype=np.int64)
        turn_np = np.empty((batch_size, seq_len), dtype=np.int64)
        user_np = np.empty((batch_size, seq_len), dtype=np.bool_)

        for b in range(batch_size):
            self._ensure_carry(seq_len + 1)
            tok_slice = self._carry_tokens[: seq_len + 1]
            start_slice = self._carry_doc_start[: seq_len + 1]
            turn_slice = self._carry_turn_id[:seq_len]
            user_slice = self._carry_is_user[:seq_len]

            del self._carry_tokens[:seq_len]
            del self._carry_doc_start[:seq_len]
            del self._carry_turn_id[:seq_len]
            del self._carry_is_user[:seq_len]

            x_row = np.asarray(tok_slice[:-1], dtype=np.int64)
            y_row = np.asarray(tok_slice[1:], dtype=np.int64)
            next_is_doc_start = np.asarray(start_slice[1:], dtype=np.bool_)

            # Mask cross-document boundary transitions (EOS -> next doc's BOS) with -100!
            y_row = np.where(next_is_doc_start, -100, y_row)
            x_np[b] = x_row
            y_np[b] = y_row
            turn_np[b] = np.asarray(_rezero_window_turn_ids(turn_slice), dtype=np.int64)
            user_np[b] = np.asarray(user_slice, dtype=np.bool_)

        self.tokens_yielded += int(batch_size * seq_len)
        return {
            "token_ids": torch.from_numpy(x_np),
            "targets": torch.from_numpy(y_np),
            "turn_ids": torch.from_numpy(turn_np),
            "is_user_prompt": torch.from_numpy(user_np),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "rank": self.rank,
            "world_size": self.world_size,
            "epoch": self.epoch,
            "rank_slot_idx": self.rank_slot_idx,
            "next_doc_idx": self.next_doc_idx,
            "docs_consumed": self.docs_consumed,
            "tokens_yielded": self.tokens_yielded,
            "next_turn_id": self._next_turn_id,
            "total_docs": self.total_docs,
            "carry_tokens": list(self._carry_tokens),
            "carry_doc_start": list(self._carry_doc_start),
            "carry_turn_id": list(self._carry_turn_id),
            "carry_is_user": list(self._carry_is_user),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        saved_ws = int(state.get("world_size", self.world_size))
        saved_rank = int(state.get("rank", self.rank))
        if saved_ws == self.world_size and saved_rank == self.rank:
            self.epoch = int(state["epoch"])
            if "rank_slot_idx" in state:
                self.rank_slot_idx = int(state["rank_slot_idx"])
            else:
                saved_nd = int(state.get("next_doc_idx", self.rank))
                self.rank_slot_idx = max(0, (saved_nd - self.rank) // max(1, self.world_size))
            self.docs_consumed = int(state.get("docs_consumed", 0))
            self.tokens_yielded = int(state.get("tokens_yielded", 0))
            self._next_turn_id = int(state.get("next_turn_id", 0))
            self._carry_tokens = [int(x) for x in state.get("carry_tokens", [])]
            self._carry_doc_start = [bool(x) for x in state.get("carry_doc_start", [])]
            c_turn = state.get("carry_turn_id")
            c_user = state.get("carry_is_user")
            if isinstance(c_turn, list) and len(c_turn) == len(self._carry_tokens):
                self._carry_turn_id = [int(x) for x in c_turn]
                self._carry_is_user = [bool(x) for x in c_user]
            else:
                # Backward compatibility if an older state lacks carried masks
                self._carry_turn_id = [0] * len(self._carry_tokens)
                self._carry_is_user = [False] * len(self._carry_tokens)
        else:
            self.epoch = int(state.get("epoch", 0))
            base_doc = int(state.get("next_doc_idx", 0))
            # Advance rank_slot_idx so rank + slot * world_size >= base_doc (zero epoch-0 repeats!)
            if base_doc <= self.rank:
                self.rank_slot_idx = 0
            else:
                self.rank_slot_idx = (base_doc - self.rank + self.world_size - 1) // self.world_size
            self.docs_consumed = int(state.get("docs_consumed", 0))
            self.tokens_yielded = int(state.get("tokens_yielded", 0))
            self._next_turn_id = 0
            self._carry_tokens = []
            self._carry_doc_start = []
            self._carry_turn_id = []
            self._carry_is_user = []
        self._epoch_perm_cache = None


class M3ShardStreamManager:
    """Manages all train pillar & ephemeral domain ``DomainShardStream`` instances."""

    def __init__(
        self,
        shard_root: str | Path,
        *,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2026,
        vocab_size: int = 65_536,
        include_ephemeral: bool = True,
    ) -> None:
        self.shard_root = Path(shard_root)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.vocab_size = int(vocab_size)
        self.streams: Dict[str, DomainShardStream] = {}

        train_root = self.shard_root / "train"
        for pillar in PRIMARY_PILLARS:
            pdir = train_root / pillar
            if pdir.is_dir() and any(pdir.glob("shard_*.u16")):
                self.streams[pillar] = DomainShardStream(
                    pillar,
                    pdir,
                    rank=self.rank,
                    world_size=self.world_size,
                    seed=self.seed,
                    vocab_size=self.vocab_size,
                )
        missing_primary = [p for p in PRIMARY_PILLARS if p not in self.streams]
        if missing_primary:
            raise FileNotFoundError(
                f"Missing primary train pillar shards under {train_root}: {missing_primary}"
            )

        self.ephemeral_domains: List[str] = []
        if include_ephemeral:
            eph_root = self.shard_root / "ephemeral"
            if eph_root.is_dir():
                for dom in EPHEMERAL_DOMAINS:
                    ddir = eph_root / dom
                    if ddir.is_dir() and any(ddir.glob("shard_*.u16")):
                        self.streams[dom] = DomainShardStream(
                            dom,
                            ddir,
                            rank=self.rank,
                            world_size=self.world_size,
                            seed=self.seed,
                            vocab_size=self.vocab_size,
                        )
                        self.ephemeral_domains.append(dom)

    def available_domains(self) -> List[str]:
        return sorted(self.streams.keys())

    def next_batch(self, domain: str, batch_size: int, seq_len: int) -> Dict[str, torch.Tensor]:
        assert_domain_not_quarantined(domain, context="M3ShardStreamManager.next_batch")
        if domain in self.streams:
            return self.streams[domain].next_batch(batch_size, seq_len)
        # Unconditional safe fallback when ephemeral shards are partially or completely absent
        # (never crashes Phase 2 and never touches quarantined stranger_eval!).
        if domain in EPHEMERAL_DOMAINS or domain == "ephemeral":
            if self.ephemeral_domains:
                return self.streams[self.ephemeral_domains[0]].next_batch(batch_size, seq_len)
            return self.streams["universal_core"].next_batch(batch_size, seq_len)
        raise KeyError(f"Unknown or missing shard domain {domain!r}; available: {self.available_domains()}")

    def make_batch_provider(self, batch_size: int, seq_len: int):
        """Return a ``TandemWSDTrainer``-compatible ``batch_provider(pillar, cursor_dict)``."""
        def _provider(pillar: str, cursor: Dict[str, int]) -> Dict[str, torch.Tensor]:
            cursor[pillar] = int(cursor.get(pillar, 0)) + 1
            return self.next_batch(pillar, batch_size=batch_size, seq_len=seq_len)

        return _provider

    def state_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "streams": {k: st.state_dict() for k, st in self.streams.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        saved_streams = state.get("streams", {})
        for name, st in self.streams.items():
            if name in saved_streams:
                st.load_state_dict(saved_streams[name])

    def load_from_per_rank_states(self, per_rank_states: Sequence[Optional[Dict[str, Any]]]) -> None:
        """Restore exact rank state when world_size matches, or safe max-watermark when resized."""
        valid = [s for s in per_rank_states if isinstance(s, dict) and "streams" in s]
        if not valid:
            return
        saved_ws = int(valid[0].get("world_size", len(valid)))
        if saved_ws == self.world_size and self.rank < len(per_rank_states):
            r_st = per_rank_states[self.rank]
            if isinstance(r_st, dict):
                self.load_state_dict(r_st)
                return

        # World size changed across nights: advance every domain cleanly past max(epoch, next_doc_idx)
        for name, st in self.streams.items():
            best_epoch = 0
            best_next_doc = 0
            total_consumed = 0
            total_yielded = 0
            found = False
            for r_st in valid:
                d_st = r_st.get("streams", {}).get(name)
                if not isinstance(d_st, dict):
                    continue
                found = True
                ep = int(d_st.get("epoch", 0))
                nd = int(d_st.get("next_doc_idx", 0))
                if (ep, nd) > (best_epoch, best_next_doc):
                    best_epoch, best_next_doc = ep, nd
                total_consumed += int(d_st.get("docs_consumed", 0))
                total_yielded += int(d_st.get("tokens_yielded", 0))
            if found:
                st.epoch = best_epoch
                if best_next_doc <= st.rank:
                    st.rank_slot_idx = 0
                else:
                    st.rank_slot_idx = (best_next_doc - st.rank + st.world_size - 1) // st.world_size
                st.docs_consumed = total_consumed
                st.tokens_yielded = total_yielded
                st._next_turn_id = 0
                st._carry_tokens = []
                st._carry_doc_start = []
                st._carry_turn_id = []
                st._carry_is_user = []
                st._epoch_perm_cache = None


# ---------------------------------------------------------------------------
# Immutable dev_locked Validation Reader
# ---------------------------------------------------------------------------


def _compute_c_loss_mask_on_the_fly(tokens_u16: np.ndarray) -> np.ndarray:
    """Mirror ``build_m3_shards.py`` exact <c>-observation loss mask if prebuilt file is absent."""
    lmask = np.ones(tokens_u16.size, dtype=np.uint8)
    in_c = False
    in_c_obs = False
    in_tool_resp = False
    in_obs = False
    for i, t_id in enumerate(tokens_u16):
        tid = int(t_id)
        if tid == TOK_BOS:
            in_c = False
            in_c_obs = False
            in_tool_resp = False
            in_obs = False
            lmask[i] = 0
        elif tid == TOK_C_OPEN:
            in_c = True
            in_c_obs = False
        elif tid == TOK_ARROW and in_c:
            in_c_obs = True
            lmask[i] = 0
        elif tid == TOK_C_CLOSE:
            in_c = False
            in_c_obs = False
        elif tid == TOK_TOOL_RESP_OPEN:
            in_tool_resp = True
        elif tid == TOK_TOOL_RESP_CLOSE:
            in_tool_resp = False
        elif tid == TOK_OBS_OPEN:
            in_obs = True
        elif tid == TOK_OBS_CLOSE:
            in_obs = False
        elif in_c_obs or in_tool_resp or in_obs:
            lmask[i] = 0
    return lmask


class DevLockedLoader:
    """Clean read-only reader for ``<shard_root>/dev_locked/``."""

    def __init__(self, shard_root: str | Path, *, vocab_size: int = 65_536) -> None:
        self.shard_root = Path(shard_root)
        self.dev_dir = self.shard_root / "dev_locked"
        self.vocab_size = int(vocab_size)
        if not self.dev_dir.is_dir():
            raise FileNotFoundError(f"dev_locked directory not found: {self.dev_dir}")

        self.manifest: Optional[Dict[str, Any]] = None
        m_path = self.dev_dir / "dev_locked_manifest.json"
        if m_path.is_file():
            self.manifest = json.loads(m_path.read_text(encoding="utf-8"))

        self.pillar_files: Dict[str, Path] = {}
        self.pillar_offset_files: Dict[str, Optional[Path]] = {}
        for p in PRIMARY_PILLARS:
            vp = self.dev_dir / f"val_{p}.u16"
            if vp.is_file() and vp.stat().st_size > 0:
                self.pillar_files[p] = vp
                vo = self.dev_dir / f"val_{p}.doc_offsets.u64"
                self.pillar_offset_files[p] = vo if (vo.is_file() and vo.stat().st_size >= 16) else None
        if not self.pillar_files:
            raise FileNotFoundError(f"No val_*.u16 files found in {self.dev_dir}")

    def available_pillars(self) -> List[str]:
        return [p for p in PRIMARY_PILLARS if p in self.pillar_files]

    def load_pillar_tokens(
        self,
        pillar: str,
        *,
        max_tokens: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return ``(tokens_u16, doc_offsets_u64_or_None)`` for a locked val pillar."""
        vp = self.pillar_files[pillar]
        mm = np.memmap(vp, dtype=np.uint16, mode="r")
        n = mm.size if max_tokens is None else min(int(max_tokens), int(mm.size))
        arr = np.asarray(mm[:n], dtype=np.uint16).copy()
        vo = self.pillar_offset_files.get(pillar)
        offs = None
        if vo is not None:
            raw_offs = np.fromfile(vo, dtype=np.uint64)
            offs = raw_offs[raw_offs <= n]
        return arr, offs

    def iter_pillar_windows(
        self,
        pillar: str,
        *,
        seq_len: int,
        batch_size: int,
        max_tokens: Optional[int] = None,
    ):
        """Yield ``(token_ids [B, S], targets [B, S], turn_ids [B, S], is_user_prompt [B, S])``."""
        arr, offs = self.load_pillar_tokens(pillar, max_tokens=max_tokens)
        n = int(arr.size)
        if n < seq_len + 1:
            return

        # Compute exact document boundaries and per-document causal turn/prompt masks
        doc_start_mask = np.zeros(n, dtype=np.bool_)
        if offs is not None and offs.size > 1:
            valid_starts = offs[(offs > 0) & (offs < n)]
            doc_start_mask[valid_starts] = True
            doc_bounds = [int(x) for x in offs.tolist() if int(x) <= n]
            if not doc_bounds or doc_bounds[0] != 0:
                doc_bounds.insert(0, 0)
            if doc_bounds[-1] < n:
                doc_bounds.append(n)
        else:
            bos_pos = np.flatnonzero(arr == TOK_BOS).tolist()
            doc_start_mask[arr == TOK_BOS] = True
            doc_start_mask[0] = True
            doc_bounds = sorted({0, *bos_pos, n})

        arr_i64 = arr.astype(np.int64)
        if self.vocab_size < 65_536:
            arr_i64 = np.where(arr_i64 < self.vocab_size, arr_i64, arr_i64 % self.vocab_size)

        eff_bos = TOK_BOS if TOK_BOS < self.vocab_size else -1
        eff_im_start = TOK_IM_START if TOK_IM_START < self.vocab_size else -1
        eff_im_end = TOK_IM_END if TOK_IM_END < self.vocab_size else -1
        eff_user = TOK_USER if TOK_USER < self.vocab_size else -1

        full_turns = np.zeros(n, dtype=np.int64)
        full_users = np.zeros(n, dtype=np.bool_)
        next_tid = 0
        for i_d in range(len(doc_bounds) - 1):
            a, b = doc_bounds[i_d], doc_bounds[i_d + 1]
            if b <= a:
                continue
            t_ids, u_flags, next_tid = _label_intact_document_turns(
                arr_i64[a:b].tolist(),
                next_tid,
                bos_id=eff_bos,
                im_start_id=eff_im_start,
                im_end_id=eff_im_end,
                user_id=eff_user,
            )
            full_turns[a:b] = t_ids
            full_users[a:b] = u_flags

        n_win = (n - 1) // seq_len
        for w0 in range(0, n_win, batch_size):
            w1 = min(w0 + batch_size, n_win)
            cur_b = w1 - w0
            xs = np.empty((cur_b, seq_len), dtype=np.int64)
            ys = np.empty((cur_b, seq_len), dtype=np.int64)
            ts = np.empty((cur_b, seq_len), dtype=np.int64)
            us = np.empty((cur_b, seq_len), dtype=np.bool_)
            for i, w_idx in enumerate(range(w0, w1)):
                s = w_idx * seq_len
                xs[i] = arr_i64[s : s + seq_len]
                y_raw = arr_i64[s + 1 : s + seq_len + 1]
                is_ds = doc_start_mask[s + 1 : s + seq_len + 1]
                ys[i] = np.where(is_ds, -100, y_raw)
                ts[i] = _rezero_window_turn_ids(full_turns[s : s + seq_len].tolist())
                us[i] = full_users[s : s + seq_len]
            yield (
                torch.from_numpy(xs),
                torch.from_numpy(ys),
                torch.from_numpy(ts),
                torch.from_numpy(us),
            )

    def load_rare_entity_mask(self) -> Tuple[np.ndarray, str]:
        """Load ``rare_entity_mask.npy`` (bool[vocab_size]) or deterministic fallback."""
        rp = self.dev_dir / "rare_entity_mask.npy"
        if rp.is_file():
            mask = np.load(rp).astype(np.bool_)
            if mask.size >= self.vocab_size:
                return mask[: self.vocab_size], "dev_locked/rare_entity_mask.npy"
            padded = np.zeros(self.vocab_size, dtype=np.bool_)
            padded[: mask.size] = mask
            return padded, "dev_locked/rare_entity_mask.npy"
        counts = np.zeros(self.vocab_size, dtype=np.int64)
        for p in self.available_pillars():
            arr, _ = self.load_pillar_tokens(p, max_tokens=200_000)
            idx = arr.astype(np.int64)
            if self.vocab_size < 65_536:
                idx = idx % self.vocab_size
            counts += np.bincount(idx, minlength=self.vocab_size)
        nz = counts[counts > 0]
        cutoff = int(np.percentile(nz, 25)) if nz.size > 0 else 1
        mask = (counts > 0) & (counts <= cutoff)
        if self.vocab_size == 65_536:
            mask[65_472:] = False
        return mask, "fallback_val_tail_25pct"

    def load_c_masked_stream(
        self,
        *,
        max_tokens: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Load ``(tokens_u16, loss_mask_u8, source_label)`` for <c>-masked evaluation."""
        cp = self.dev_dir / "dev_c_masked.u16"
        mp = self.dev_dir / "dev_c_masked.loss_mask.u8"
        if cp.is_file() and mp.is_file() and cp.stat().st_size > 0:
            mm_t = np.memmap(cp, dtype=np.uint16, mode="r")
            mm_m = np.memmap(mp, dtype=np.uint8, mode="r")
            n = min(int(mm_t.size), int(mm_m.size))
            if max_tokens is not None:
                n = min(n, int(max_tokens))
            return (
                np.asarray(mm_t[:n], dtype=np.uint16).copy(),
                np.asarray(mm_m[:n], dtype=np.uint8).copy(),
                "dev_locked/dev_c_masked.u16",
            )
        fallback_pillar = "universal_core" if "universal_core" in self.pillar_files else self.available_pillars()[0]
        arr, _ = self.load_pillar_tokens(fallback_pillar, max_tokens=max_tokens or 131_072)
        lmask = _compute_c_loss_mask_on_the_fly(arr)
        return arr, lmask, f"on_the_fly:{fallback_pillar}"


__all__ = [
    "DEFAULT_PHASE1_MIXTURE",
    "DEFAULT_PHASE2_MIXTURE",
    "DevLockedLoader",
    "DomainShardStream",
    "EPHEMERAL_DOMAINS",
    "M3ShardStreamManager",
    "MixtureRampScheduler",
    "PRIMARY_PILLARS",
    "VALID_MIXTURE_KEYS",
    "parse_mixture_override",
]
