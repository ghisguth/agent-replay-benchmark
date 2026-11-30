"""TLS settings shared by every request replay_bench makes.

HTTPS endpoints are verified against the system trust store. Optional: --ca-file FILE adds a CA bundle on
top of it (a server with a private CA), --insecure turns certificate verification off.
"""

import os
import ssl
import urllib.error

from .utils import UserError

_ca_file = None
_insecure = False
_ctx = None


def configure(ca_file=None, insecure=False):
    """Select the TLS options (from --ca-file / --insecure); resets the cached context.

    A --ca-file that is missing, unreadable or not a PEM bundle is a UserError, also with --insecure."""
    global _ca_file, _insecure, _ctx
    if ca_file:
        try:
            ssl.create_default_context().load_verify_locations(cafile=os.path.expanduser(ca_file))
        except (OSError, ssl.SSLError) as e:
            raise UserError("--ca-file %s: %s" % (ca_file, e.strerror or e))
    _ca_file, _insecure, _ctx = ca_file, bool(insecure), None


def tls_reason(e):
    """A short reason when the exception *e* is a TLS or certificate failure, else None (by type, never by text)."""
    err = e.reason if isinstance(e, urllib.error.URLError) else e
    if isinstance(err, ssl.SSLCertVerificationError):
        return "certificate verify failed: %s" % (err.verify_message or err.reason or err)
    if isinstance(err, ssl.SSLError):
        return "TLS error: %s" % (err.reason or err)
    return None


def ssl_context(path=None):
    """System trust store plus the configured extra CA bundle (or *path*); unverified with --insecure."""
    global _ctx
    if path is None and _ctx is not None:
        return _ctx
    ctx = ssl.create_default_context()
    if _insecure:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    extra = path or _ca_file
    if extra:
        ctx.load_verify_locations(cafile=os.path.expanduser(extra))
    if path is None:
        _ctx = ctx
    return ctx
