"""Regression tests for partially specified document licenses."""

import unittest

from core0_lab.sidecar_forge.pack_sidecar_shards import (
    _extract_row_license,
    _normalize_license_list,
    is_spdx_allowed,
)


class IncompleteLicenseTests(unittest.TestCase):
    def test_missing_members_do_not_disappear(self):
        # Exercise both the direct API and the packer's normalization pass.
        for raw in (
            ["MIT", None], [None, "MIT"], ["MIT", ""],
            ["MIT", "  ", "Apache-2.0"], ("MIT", None),
            {"MIT", None}, ["MIT", 1], ["MIT", ["ISC"]],
        ):
            with self.subTest(raw=raw):
                self.assertFalse(is_spdx_allowed(raw, "coding")[0])
                tags = _normalize_license_list(raw)
                self.assertFalse(is_spdx_allowed(tags, "coding")[0])

    def test_explicit_partial_list_cannot_inherit_default(self):
        raw = ["MIT", None]
        row = {"license": raw, "metadata": {"license": "ISC"}}
        value = _extract_row_license(row, "license", "Apache-2.0")
        self.assertFalse(is_spdx_allowed(value, "coding")[0])

    def test_empty_slash_components(self):
        for raw in ("MIT/", "/MIT", "MIT//ISC", "MIT/ /ISC", ["MIT", "ISC/"]):
            with self.subTest(raw=raw):
                self.assertFalse(is_spdx_allowed(raw, "coding")[0])

    def test_complete_declarations(self):
        self.assertEqual(
            is_spdx_allowed([" MIT ", "Apache-2.0 / ISC"], "coding"),
            (True, ["MIT", "Apache-2.0", "ISC"]),
        )
        self.assertTrue(is_spdx_allowed("CC-BY-4.0/Public-Domain", "prose")[0])
        self.assertTrue(is_spdx_allowed(
            "https://creativecommons.org/licenses/by/4.0/", "prose",
        )[0])
        self.assertFalse(is_spdx_allowed(["MIT", "GPL-3.0"], "coding")[0])
        self.assertFalse(is_spdx_allowed(["MIT", "NOASSERTION"], "coding")[0])


if __name__ == "__main__":
    unittest.main()
