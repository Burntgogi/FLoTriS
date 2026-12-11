"""Hardened HTTP client helpers for authenticated upstream calls.

Python 3.11's default `urllib.request.HTTPRedirectHandler` forwards `Authorization` headers across
cross-host redirects (fixed in Python 3.12+). Because FLoTriS supports Python >= 3.11, authenticated
calls go through `safe_urlopen`, which fails closed on cross-origin redirects when credentials are
present and blocks `https -> http` scheme downgrades on any redirect.
"""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def _origin_tuple(url: str) -> tuple[str, str, int]:
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if parts.port is not None:
        port = parts.port
    elif scheme == "https":
        port = 443
    elif scheme == "http":
        port = 80
    else:
        port = -1
    return scheme, host, port


def _request_has_credentials(req: urllib.request.Request) -> bool:
    for hdr_map in (req.headers, req.unredirected_hdrs):
        for k in hdr_map:
            if k.lower() in ("authorization", "proxy-authorization", "cookie"):
                return True
    return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block cross-origin redirects on credentialed requests and HTTPS->HTTP downgrades."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        src_scheme, src_host, src_port = _origin_tuple(req.full_url)
        dst_scheme, dst_host, dst_port = _origin_tuple(newurl)
        if src_scheme == "https" and dst_scheme != "https":
            raise urllib.error.HTTPError(
                newurl,
                code,
                "Blocked HTTPS-to-non-HTTPS redirect",
                headers,
                fp,
            )
        if _request_has_credentials(req) and (src_scheme, src_host, src_port) != (dst_scheme, dst_host, dst_port):
            raise urllib.error.HTTPError(
                newurl,
                code,
                "Blocked cross-origin redirect on authenticated request",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())
_ORIG_URLOPEN = urllib.request.urlopen


def safe_urlopen(req: str | urllib.request.Request, *, timeout: float | None = None) -> Any:
    """Open an HTTP(S) URL/Request while preventing Python 3.11 cross-host credential leakage.

    Respects test monkeypatches applied directly to `urllib.request.urlopen`.
    """
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        if timeout is None:
            return urllib.request.urlopen(req)
        return urllib.request.urlopen(req, timeout=timeout)
    if timeout is None:
        return _SAFE_OPENER.open(req)
    return _SAFE_OPENER.open(req, timeout=timeout)
