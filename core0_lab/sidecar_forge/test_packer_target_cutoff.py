"""Check target cutoff accounting against the actual Coding shard bytes.

Run from the repository root with
python -m unittest core0_lab.sidecar_forge.test_packer_target_cutoff
"""

import json
import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core0_lab.sidecar_forge import pack_sidecar_shards as packer


class TargetCutoffTest(unittest.TestCase):
    def test_written_prefix_only(self):
        # Row 59 hashes to the validation split. Put it first to check that
        # validation contributes to byte/license counts but not the train cap.
        rows = {
            i: {"text": f"label_{i} = 'café'",
                "license": ["MIT", "Apache-2.0"] if i % 2 else ["ISC"]}
            for i in range(1, 301)
        }
        order = [59] + [i for i in rows if i != 59]
        lookup = {row["text"]: i for i, row in rows.items()}

        # Give each document a reversible one-token payload. Read the identity
        # back from disk instead of reimplementing the reservoir's RNG.
        def encode_batch(texts, *, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return [SimpleNamespace(ids=[lookup[text]]) for text in texts]

        tokenizer = SimpleNamespace(encode_batch=encode_batch)
        firewall = SimpleNamespace(check_text=lambda _: SimpleNamespace(contaminated=False))
        # Direct encoding, reservoir eviction, and final reservoir drain.
        for buffer in (0, 16, 512):
            with self.subTest(buffer=buffer), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "rows.jsonl"
                src.write_text("".join(json.dumps(rows[i]) + "\n" for i in order),
                               encoding="utf-8")
                out = Path(tmp) / "packed"
                with patch.object(packer, "load_verified_tokenizer",
                                  return_value=(tokenizer, packer.EXPECTED_TOKENIZER_SHA256)):
                    packer.pack_sidecar_shards(
                        inputs=[src], output_dir=out, domain="coding", domain_kind="coding",
                        min_chars=1, shard_tokens=6, target_tokens=10,
                        shuffle_buffer=buffer, seed=42, firewall_override=firewall,
                    )

                manifest = json.loads((out / "shard_manifest.json").read_text(encoding="utf-8"))
                counts = manifest["counts"]
                written = []
                for split in ("train", "val"):
                    ids = []
                    for path in sorted((out / split).glob("*.u16")):
                        for bos, doc, eos in struct.iter_unpack("<HHH", path.read_bytes()):
                            self.assertEqual((bos, eos), (packer.TOK_BOS, packer.TOK_EOS))
                            ids.append(doc)
                    self.assertEqual(counts[f"{split}_docs"], len(ids))
                    self.assertEqual(counts[f"{split}_tokens"], 3 * len(ids))
                    if buffer == 0:
                        self.assertEqual(ids, [59] if split == "val" else [1, 2, 3, 4])
                    written.extend(ids)

                # The fourth complete train document crosses the target.
                self.assertEqual(counts["train_tokens"], 12)
                self.assertEqual(len(written), len(set(written)))
                self.assertGreater(counts["total_rows_seen"], len(written))
                self.assertEqual(counts["accepted_docs"], len(written))
                self.assertEqual(counts["utf8_bytes"],
                                 sum(len(rows[i]["text"].encode("utf-8")) for i in written))
                expected = Counter(tag for i in written for tag in rows[i]["license"])
                self.assertEqual(manifest["spdx_licenses_seen"], dict(expected))
