"""Offline regression tests for the sidecar license URL allowlist."""

import unittest

from core0_lab.sidecar_forge.pack_sidecar_shards import is_spdx_allowed


class LicenseURLTests(unittest.TestCase):
    def test_supported_urls_and_spdx(self):
        for tag in (
            "https://creativecommons.org/licenses/by/4.0/",
            "http://www.creativecommons.org/licenses/by-sa/3.0",
            "https://creativecommons.org/licenses/by/4.0/deed.pt_BR",
            "https://creativecommons.org/licenses/by-sa/4.0/legalcode.en",
            "https://creativecommons.org/publicdomain/zero/1.0/",
            "https://creativecommons.org/publicdomain/mark/1.0/",
            "CC-BY-4.0/Public-Domain",
        ):
            for kind in ("prose", "stem", "coding-mixed"):
                with self.subTest(tag=tag, kind=kind):
                    self.assertTrue(is_spdx_allowed(tag, kind)[0])
                    self.assertFalse(is_spdx_allowed(tag, "coding")[0])
        self.assertTrue(is_spdx_allowed(["MIT", "Apache-2.0"], "coding")[0])

    def test_url_must_identify_one_allowed_license(self):
        cc = "creativecommons.org/licenses/by/4.0/"
        for tag in (
            "https://not" + cc,
            "https://example.org/?license=https://" + cc,
            "https://example.org/" + cc,
            "https://example.org@" + cc,
            "https://" + cc + "other-terms",
            "https://" + cc + "?license=restricted",
            "https://creativecommons.org/licenses/by/9.0/",
            "https://creativecommons.org/licenses/by-nc/4.0/",
            "https://creativecommons.org/publicdomain/",
            "https://creativecommons.org/publicdomain/not-a-license",
        ):
            with self.subTest(tag=tag):
                self.assertFalse(is_spdx_allowed(tag, "prose")[0])
                self.assertFalse(is_spdx_allowed(["MIT", tag], "prose")[0])


if __name__ == "__main__":
    unittest.main()
