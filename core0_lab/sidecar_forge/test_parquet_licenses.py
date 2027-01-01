# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest core0_lab.sidecar_forge.test_parquet_licenses."""

import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from core0_lab.sidecar_forge.pack_sidecar_shards import is_spdx_allowed, iter_input_rows


class ParquetLicenseTest(unittest.TestCase):
    def read_licenses(self, columns, *, name="license", default=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.parquet"
            pq.write_table(pa.table(columns), path)
            rows = iter_input_rows(
                path, text_col="text", license_col=name,
                default_license=default, malformed_counter=[0],
            )
            return [license_value for _, license_value, _ in rows]

    def test_list_preserves_all_tags_even_with_permissive_default(self):
        tags = [["MIT", "Apache-2.0"], ["MIT", "GPL-3.0-only"]]
        values = self.read_licenses(
            {"text": ["a", "b"], "licenses": pa.array(tags, type=pa.list_(pa.string()))},
            name="licenses", default="MIT",
        )
        self.assertEqual(values, tags)
        self.assertTrue(is_spdx_allowed(values[0], "coding")[0])
        self.assertFalse(is_spdx_allowed(values[1], "coding")[0])

    def test_metadata_struct_fallback_and_top_level_precedence(self):
        values = self.read_licenses({
            "text": ["a", "b"],
            "license": [None, "Apache-2.0"],
            "metadata": [{"license": ["MIT"]}, {"license": ["BSD-3-Clause"]}],
        })
        self.assertEqual(values, [["MIT"], "Apache-2.0"])

    def test_empty_or_null_without_default_stays_rejected(self):
        values = self.read_licenses({
            "text": ["a", "b"],
            "license": pa.array([[], None], type=pa.list_(pa.string())),
        })
        self.assertEqual(values, [None, None])
        for value in values:
            self.assertFalse(is_spdx_allowed(value, "coding")[0])

    def test_unrelated_nested_leaf_is_not_a_top_level_column(self):
        values = self.read_licenses({"text": ["a"], "other": [{"license": "MIT"}]})
        self.assertEqual(values, [None])


if __name__ == "__main__":
    unittest.main()
