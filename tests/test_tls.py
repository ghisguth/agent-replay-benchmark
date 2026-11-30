"""--ca-file: `~` is expanded, a bad file is a usage error, a TLS failure in Discovery says why.

    python3 -m unittest tests.test_tls
"""

import contextlib
import io
import os
import ssl
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 (redirects the state folders)
from helpers import run_code

from bench import discovery, tls

# A throwaway self-signed certificate (CN=test-ca, no private key): a valid PEM bundle to load.
CA_PEM = """-----BEGIN CERTIFICATE-----
MIICojCCAYoCCQCbbZa4UnjbvjANBgkqhkiG9w0BAQsFADASMRAwDgYDVQQDDAd0
ZXN0LWNhMCAXDTI2MTEzMDIxNTMyMVoYDzIxMjYxMTA2MjE1MzIxWjASMRAwDgYD
VQQDDAd0ZXN0LWNhMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAyAuE
T+gSj9O+iRv01JfJs+Gg5Yr/ZSqIMxv6Qipjm87uCVmv+0sU8tBDNVY03UCMtzZx
jDGK8GGMZ8Rznvf95+hKfFTvZR1u1GwHJgbYSno53ntPrNsxWGd3gMueusbr0tEW
lA8dd/YkgjDHuOcL+HJpAuMy6zXOzMHM3CvMerKjpmlZ77VsO+x0I64Q8iIlRzaY
gjgsTcvHqS+f9LwcN9pbGOlgb0O6L9hlYIqjM1xC1yg6ct0UJqBiZMGAYpTagIqT
KMyyJ4KA55JGAZAtrCNgqzZqMgmCG8bKH40dIxVpZmScGCNX1taqsEMehZWSGKB7
lPvQD3V12TbjenrgyQIDAQABMA0GCSqGSIb3DQEBCwUAA4IBAQCjiSY+YS/cjXfV
F0uKovcCZjcW0xDX7cgCH1aWjQjqojmI5fiQbKoaT3vE6krD2u0UEee+LPvgX0fT
sPqHZGGbLVGgAn8gSEYzHbYksMniRQv0PYTbD2kWMpPr4NCOQuLpJ/xOjNYpLNXk
rVf/7rcGwbamZ4x4zKDMWFyk9E5FZ6XewiNopMLxqNjzAGe+THZ4zoQyEm0uZLev
0Xb0bXwROR/zp3oBXozoHI4rSBNIAJ9Xf/ifshmNETJ+h2EE49csFXNzSavZLIa6
/ad40YB3U6CWyn+/axVfZdgAN5XKoPnGnGt5NaUTyBr22FYYRMw5idmVLaamb3S8
cxnP86sv
-----END CERTIFICATE-----
"""


class CaFile(unittest.TestCase):
    def tearDown(self):
        tls.configure()

    def test_quoted_tilde_path_loads_under_the_home_folder(self):
        with tempfile.TemporaryDirectory() as home:
            with open(os.path.join(home, "ca.crt"), "w", encoding="utf-8") as f:
                f.write(CA_PEM)
            with mock.patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}):
                tls.configure(ca_file="~/ca.crt")
                self.assertIsInstance(tls.ssl_context(), ssl.SSLContext)

    def test_missing_file_is_a_one_line_usage_error(self):
        out, err, code = run_code("--discover", "--ca-file", "~/no-such-ca.crt", "--insecure")
        self.assertEqual(code, 2)
        self.assertEqual(err.strip().splitlines(), ["error: --ca-file ~/no-such-ca.crt: No such file or directory"])

    def test_file_that_is_not_pem_is_a_usage_error(self):
        with tempfile.NamedTemporaryFile("w", suffix=".crt", encoding="utf-8") as f:
            f.write("this is not a certificate\n")
            f.flush()
            out, err, code = run_code("--discover", "--ca-file", f.name)
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("error: --ca-file %s: " % f.name), err)
        self.assertEqual(len(err.strip().splitlines()), 1)


class DownReason(unittest.TestCase):
    def down_line(self, exc):
        out = io.StringIO()
        with mock.patch("urllib.request.urlopen", side_effect=exc), contextlib.redirect_stdout(out):
            targets = discovery.discover_and_report([{"backend": "m", "base_url": "https://h/v1"}], None)
        self.assertEqual(targets, [])
        return out.getvalue()

    def test_certificate_failure_shows_its_reason(self):
        err = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        err.verify_message = "unable to get local issuer certificate"
        out = self.down_line(urllib.error.URLError(err))
        self.assertIn("down (certificate verify failed: unable to get local issuer certificate)", out)

    def test_other_failure_is_plain_down(self):  # passes-at-base: guards that only TLS failures get a reason
        out = self.down_line(urllib.error.URLError(ConnectionRefusedError()))
        self.assertIn("down", out)
        self.assertNotIn("certificate", out)


if __name__ == "__main__":
    unittest.main()
