# SPDX-License-Identifier: Apache-2.0
"""CPU regression: python -m unittest core0_lab.tandem_wsd.test_uint32_metadata"""

import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import torch

from core0_lab.tandem_wsd.wsd_trainer import (
    save_atomic_checkpoint,
    unpack_uint32_from_load,
)


class CheckpointMetadataTest(unittest.TestCase):
    def test_state_dict_metadata_round_trip(self):
        # Module hooks can attach tensors outside the mapping's ordinary items.
        module = torch.nn.Linear(2, 1)
        state = module.state_dict()
        version = state._metadata[""]["version"]
        bits = torch.tensor([[0, -1], [-2147483648, 2147483647]], dtype=torch.int32)
        lut = bits.t().view(torch.uint32)
        state._metadata[""]["extension"] = [{"lut": lut}]

        with tempfile.TemporaryDirectory() as tmp:
            path = save_atomic_checkpoint(Path(tmp) / "model.pt", {"model": state})
            raw = torch.load(path, map_location="cpu", weights_only=True)["model"]

        self.assertIs(state._metadata[""]["extension"][0]["lut"], lut)
        encoded = raw._metadata[""]["extension"][0]["lut"]
        self.assertIs(encoded["__uint32_tensor__"], True)
        self.assertEqual(encoded["int32_data"].dtype, torch.int32)
        restored = unpack_uint32_from_load(raw)
        self.assertIsInstance(restored, OrderedDict)
        self.assertEqual(restored._metadata[""]["version"], version)
        decoded = restored._metadata[""]["extension"][0]["lut"]
        self.assertEqual(decoded.dtype, torch.uint32)
        self.assertTrue(torch.equal(decoded.view(torch.int32), bits.t()))
        self.assertIs(raw._metadata[""]["extension"][0]["lut"], encoded)
        module.load_state_dict(restored, strict=True)


if __name__ == "__main__":
    unittest.main()
