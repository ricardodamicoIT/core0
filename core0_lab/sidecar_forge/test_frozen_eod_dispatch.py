"""Test frozen sidecar dispatch independently of Flex kernel availability."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch, sentinel

from core0_lab.sidecar_forge import sidecar_arch as arch


class FrozenEODDispatchTests(unittest.TestCase):
    def test_trunk_policy_and_mask_identity(self):
        # The resolver can select dense even when Flex is requested.
        for requested, resolved in (
            ("dense", "dense"), ("auto", "flex"),
            ("flex", "flex"), ("flex", "dense"),
        ):
            with self.subTest(requested=requested, resolved=resolved):
                cfg = SimpleNamespace(
                    eod_doc_masking=True, eod_token_id=250,
                    eod_attn_backend=requested, head_dim=64,
                )
                mask = sentinel.flex if resolved == "flex" else sentinel.dense
                with patch.object(
                    arch, "build_eod_doc_ids", return_value=sentinel.ids,
                ) as ids, patch.object(
                    arch, "build_eod_attention_mask", return_value=(mask, resolved),
                ) as build:
                    eos, docs, actual = arch._sidecar_eod_context(
                        SimpleNamespace(config=cfg), sentinel.tokens,
                    )
                ids.assert_called_once_with(sentinel.tokens, eod_token_id=250)
                build.assert_called_once_with(
                    sentinel.ids, backend=requested, head_dim=64,
                )
                self.assertEqual(eos, 250)
                self.assertIs(docs, sentinel.ids)
                self.assertIs(actual, mask)

    def test_disabled_skips_both_builders(self):
        trunk = SimpleNamespace(config=SimpleNamespace(eod_doc_masking=False))
        with patch.object(arch, "build_eod_doc_ids") as ids, patch.object(
            arch, "build_eod_attention_mask",
        ) as build:
            self.assertEqual(
                arch._sidecar_eod_context(trunk, sentinel.tokens), (None, None, None),
            )
        ids.assert_not_called()
        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
