"""Runnable OpenAI-compatible 3-Stage Loop-Shift Policy Proxy for FLoTriS / Strata.

Sits cleanly between agent harnesses (pi / OpenCode / Hermes / T3 / Codex) and
the live Strata server (default http://127.0.0.1:18081) WITHOUT modifying the
upstream Strata binary.

Features:
  - Non-tool plain chat requests pass through untouched (0% base degradation).
  - Tool-enabled requests get loop telemetry and completed tool-call argument repair.
  - Explicit agent profiles can use configured reasoning defaults.
  - Optional JSONL trace logging for offline failure-replay audit and bundle creation.
  - Exposes GET /health and GET /fn-proxy/stats for live telemetry.
  - Upstream outages return clean JSON HTTP 502 (unreachable) / 504 (timeout) instead of dropping
    the client connection.

Security model of the APEX HTTP endpoints (`/fn-proxy/apex-verify`, `/fn-proxy/apex-repo-verify`):
these run repository test commands and generated tests (code execution), so they are DISABLED by
default and answer HTTP 403. With `--enable-apex-http` every request must pass ALL of:
  1. no browser `Origin` header (HTTP 403) -- blocks cross-origin browser CSRF;
  2. `Authorization: Bearer <token>` compared with `hmac.compare_digest` (HTTP 401), where the token
     comes from `--apex-auth-token-env` (default `FLOTRIS_APEX_TOKEN`) or is generated at startup with
     `secrets.token_urlsafe(32)` and printed only to stderr;
  3. `Content-Type: application/json` (HTTP 415) -- blocks CORS "simple" `text/plain` requests.
All three checks (and the `APEX_MAX_REQUEST_BYTES` body cap, HTTP 413) run BEFORE the request body is
read; a rejected request closes the connection. Upstream LLM failures during verification return JSON
HTTP 502 (504 on timeout) and malformed payload shapes / invalid file paths return JSON HTTP 400.
`test_cmd` is executed without a shell and with an allowlisted environment (see `repo_apex`).
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import http.server
import ipaddress
import json
import os
import secrets
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from collections import OrderedDict
from typing import Any, Dict, Optional

from .backend_capabilities import KNOWN_FAMILIES, infer_backend_capabilities
from .http_security import safe_urlopen
from .proxy import (
    ProxyPolicyConfig, ProxyTelemetry, _apply_tool_request_policy, apply_backend_sanitization,
    apply_request_policy, enforce_omit_loop_passes, repair_arguments, repair_tool_call_arguments,
    request_allows_tools, resolve_backend_caps, tool_parameter_schemas,
)

RAW_HEADER = "X-FN-Raw-Scope"
RAW_TTL_SECONDS = 300
RAW_MAX_BYTES = 16 << 20
RAW_MAX_REQUEST_BYTES = 2 << 20
RAW_MAX_REQUESTS = 256

APEX_HTTP_PATHS = frozenset({"/fn-proxy/apex-verify", "/fn-proxy/apex-repo-verify"})
APEX_HTTP_DISABLED_ERROR = (
    "APEX HTTP verification endpoints are disabled by default; start proxy with --enable-apex-http"
)
DEFAULT_APEX_TOKEN_ENV = "FLOTRIS_APEX_TOKEN"
DEFAULT_PROXY_TOKEN_ENV = "FLOTRIS_PROXY_TOKEN"
APEX_MAX_REQUEST_BYTES = 16 << 20  # 16 MiB cap on APEX request bodies (HTTP 413 beyond it)
PROXY_MAX_REQUEST_BYTES = 32 << 20  # 32 MiB default cap on general proxy request bodies
UPSTREAM_TIMEOUT_S = 600.0
ALLOWED_GET_EXACT_PATHS = frozenset({
    "/health",
    "/models",
    "/fn-proxy/stats",
})
ALLOWED_GET_PREFIXES = ("/v1/", "/fn-proxy/raw/")
ALLOWED_POST_EXACT_PATHS = frozenset({
    "/chat/completions",
    *APEX_HTTP_PATHS,
})
ALLOWED_POST_PREFIXES = ("/v1/",)
ALLOWED_EXACT_PROXY_PATHS = ALLOWED_GET_EXACT_PATHS | ALLOWED_POST_EXACT_PATHS
ALLOWED_PROXY_PREFIXES = ("/v1/", "/fn-proxy/raw/")


def is_loopback_host(host: str) -> bool:
    """True only for loopback bind addresses (`127.0.0.1`, `::1`, `localhost`, `127.x.y.z`)."""
    h = (host or "").strip().lower()
    if h == "localhost":
        return True
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def canonical_proxy_target(raw_path: str, method: Optional[str] = None) -> tuple[bool, str, str]:
    """Validate and canonicalize a proxy request target `(ok, route_or_err, forward_target)`.

    Rejects control chars, backslashes, double slashes, encoded slashes/backslashes,
    multi-layer percent-encoding, and `.`/`..` path segments so the proxy and upstream
    cannot disagree on routing. When `method` is provided, enforces method/route pairs.
    """
    if not raw_path or not raw_path.startswith("/"):
        return False, "invalid_path", ""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path) or "\\" in raw_path or "#" in raw_path:
        return False, "invalid_path", ""
    raw_path_only = raw_path.split("?", 1)[0]
    if "//" in raw_path_only:
        return False, "invalid_path", ""
    parts = urllib.parse.urlsplit(raw_path)
    if parts.scheme or parts.netloc or parts.fragment:
        return False, "invalid_path", ""
    route = parts.path
    if not route.startswith("/") or "//" in route:
        return False, "invalid_path", ""
    low_route = route.lower()
    if "%2f" in low_route or "%5c" in low_route or "%00" in low_route:
        return False, "invalid_path", ""
    decoded = urllib.parse.unquote(route)
    if urllib.parse.unquote(decoded) != decoded:
        # Reject repeated/nested percent-encoding (e.g., %252e%252e).
        return False, "invalid_path", ""
    if "\\" in decoded or any(ord(ch) < 32 or ord(ch) == 127 for ch in decoded):
        return False, "invalid_path", ""
    if any(seg in ("..", ".") for seg in route.split("/")) or any(seg in ("..", ".") for seg in decoded.split("/")):
        return False, "invalid_path", ""

    in_get = route in ALLOWED_GET_EXACT_PATHS or any(route.startswith(p) for p in ALLOWED_GET_PREFIXES)
    in_post = route in ALLOWED_POST_EXACT_PATHS or any(route.startswith(p) for p in ALLOWED_POST_PREFIXES)
    if method is not None:
        m = method.upper()
        if m == "GET":
            if not in_get:
                return False, ("method_not_allowed" if in_post else "disallowed_path"), ""
        elif m == "POST":
            if not in_post:
                return False, ("method_not_allowed" if in_get else "disallowed_path"), ""
        else:
            return False, "method_not_allowed", ""
    else:
        if not (in_get or in_post):
            return False, "disallowed_path", ""

    forward_target = f"{route}?{parts.query}" if parts.query else route
    return True, route, forward_target


def validate_proxy_path(raw_path: str, *, method: Optional[str] = None) -> tuple[bool, str]:
    """Validate and allowlist proxy request paths before forwarding to upstream."""
    ok, route_or_err, _ = canonical_proxy_target(raw_path, method=method)
    return ok, route_or_err


def _is_timeout_error(exc: BaseException) -> bool:
    """True when an upstream failure is a timeout (-> 504) rather than unreachable (-> 502)."""
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason or exc).lower()


def _upstream_error_payload(exc: BaseException) -> tuple[int, bytes]:
    timeout = _is_timeout_error(exc)
    code = 504 if timeout else 502
    body = json.dumps({
        "error": {
            "type": "upstream_timeout" if timeout else "upstream_unreachable",
            "message": ("upstream timed out" if timeout else "upstream unreachable") + f": {exc}",
            "code": code,
        }
    }).encode("utf-8")
    return code, body


def _sse_frames(stream):
    """Yield complete SSE frames, including comments and blank separators."""
    lines = []
    for line in stream:
        lines.append(line)
        if not line.rstrip(b"\r\n"):
            yield lines
            lines = []
    if lines:
        yield lines


class _StreamingToolRepair:
    """Delay only tool arguments and emit them before the choice finish event."""

    def __init__(self, schemas=None):
        self.pending = {}
        self.names = {}
        self.schemas = schemas
        self.size = 0
        self.enabled = True
        self.repaired = 0
        self.envelope = {}

    @staticmethod
    def _event(value):
        return b"data: " + json.dumps(value, ensure_ascii=True).encode("utf-8") + b"\n\n"

    def flush(self, choice_index=None, *, repair=False):
        for key, fragments in list(self.pending.items()):
            idx, tool_idx = key
            if choice_index is not None and idx != choice_index:
                continue
            del self.pending[key]
            args = "".join(fragments)
            self.size -= len(args)
            schema = True if self.schemas is None else self.schemas.get(self.names.get(key), False)
            fixed = repair_arguments(args, schema) if repair else args
            self.repaired += int(args != fixed)
            yield self._event({
                **self.envelope,
                "choices": [{"index": idx, "finish_reason": None, "delta": {
                    "tool_calls": [{"index": tool_idx, "function": {"arguments": fixed}}],
                }}],
            })
        for key in list(self.names):
            if choice_index is None or key[0] == choice_index:
                self.size -= len(self.names.pop(key))

    def forward(self, stream):
        for lines in _sse_frames(stream):
            data = b"\n".join(line[5:].lstrip(b" ").rstrip(b"\r\n")
                              for line in lines if line.startswith(b"data:"))
            if data == b"[DONE]":
                yield from self.flush()
            if not self.enabled or not data or data == b"[DONE]":
                yield b"".join(lines)
                continue
            try:
                value = json.loads(data)
            except (ValueError, UnicodeError):
                yield from self.flush(repair=False)
                self.enabled = False
                yield b"".join(lines)
                continue
            if not isinstance(value, dict):
                yield b"".join(lines)
                continue
            self.envelope = {k: v for k, v in value.items() if k not in {"choices", "usage"}}
            changed = False
            for choice in value.get("choices") or []:
                idx = choice.get("index", 0)
                for call in (choice.get("delta") or {}).get("tool_calls") or []:
                    function = call.get("function") or {}
                    key = (idx, call.get("index", 0))
                    name = function.get("name")
                    if isinstance(name, str) and name:
                        self.names[key] = self.names.get(key, "") + name
                        self.size += len(name)
                    args = function.get("arguments")
                    if not isinstance(args, str) or not args:
                        continue
                    self.pending.setdefault(key, []).append(args)
                    self.size += len(args)
                    function["arguments"] = ""
                    changed = True
                # A server may put the last argument and finish_reason in one event.
                if choice.get("finish_reason") is not None:
                    if any(key[0] == idx for key in self.pending):
                        finish = choice["finish_reason"]
                        if choice.get("delta"):
                            yield self._event({**self.envelope, "choices": [
                                {"index": idx, "delta": choice["delta"], "finish_reason": None},
                            ]})
                        yield from self.flush(idx, repair=(finish == "tool_calls" and self.size <= 1 << 20))
                        choice["delta"] = {}
                        choice["finish_reason"] = finish
                        changed = True
                    else:
                        yield from self.flush(idx)
            if changed:
                yield b"".join(line for line in lines if line.rstrip(b"\r\n") and not line.startswith(b"data:")) + self._event(value)
            else:
                yield b"".join(lines)
            if self.size > 1 << 20 or max(len(self.pending), len(self.names)) > 256:
                yield from self.flush(repair=False)
                self.enabled = False
        yield from self.flush(repair=False)


class ProxyState:
    def __init__(
        self,
        upstream_url: str,
        api_key: str,
        policy: ProxyPolicyConfig,
        trace_log: Optional[Path] = None,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.api_key = api_key
        self.policy = policy
        self.trace_log = trace_log
        # APEX HTTP auth: an enabled endpoint is NEVER unauthenticated. Without a configured token a
        # random one is generated here (exposed only via this attribute / the stderr startup log).
        self.apex_auth_token = ""
        self.apex_auth_token_generated = False
        if policy.enable_apex_http:
            self.apex_auth_token = (policy.apex_auth_token or "").strip()
            if not self.apex_auth_token:
                self.apex_auth_token = secrets.token_urlsafe(32)
                self.apex_auth_token_generated = True
        # General proxy auth: mandatory when binding non-loopback or when explicitly enabled.
        self.require_proxy_auth = bool(policy.require_proxy_auth)
        self.proxy_auth_token = (policy.proxy_auth_token or "").strip()
        self.proxy_auth_token_generated = False
        if self.require_proxy_auth and not self.proxy_auth_token:
            self.proxy_auth_token = secrets.token_urlsafe(32)
            self.proxy_auth_token_generated = True
        self.raw_requests = OrderedDict()
        self.raw_bytes = 0
        self.lock = threading.Lock()
        self.stats: Dict[str, Any] = {
            "requests_total": 0,
            "requests_agent": 0,
            "requests_plain": 0,
            "compacted_messages": 0,
            "compacted_chars_saved": 0,
            "loop_breakers_triggered": 0,
            "repaired_tool_calls": 0,
            "adaptive_error_boosts": 0,
            "apex_verify_calls": 0,
            "backend_fields_stripped": 0,
        }

    def _expire_raw(self, now):
        while self.raw_requests and next(iter(self.raw_requests.values()))[0] <= now:
            _, (_, size, _) = self.raw_requests.popitem(last=False)
            self.raw_bytes -= size

    def publish_raw(self, entries, size):
        if not entries or size < 0 or size > RAW_MAX_BYTES:
            return None
        scope = secrets.token_urlsafe(24)
        with self.lock:
            now = time.monotonic()
            self._expire_raw(now)
            while self.raw_requests and (self.raw_bytes + size > RAW_MAX_BYTES or len(self.raw_requests) >= RAW_MAX_REQUESTS):
                _, (_, removed, _) = self.raw_requests.popitem(last=False)
                self.raw_bytes -= removed
            self.raw_requests[scope] = (now + RAW_TTL_SECONDS, size, entries)
            self.raw_bytes += size
        return scope

    def read_raw(self, scope, handle):
        with self.lock:
            self._expire_raw(time.monotonic())
            request = self.raw_requests.get(scope)
            return None if request is None else request[2].get(handle)

    def record_trace(self, entry: Dict[str, Any]) -> None:
        if self.trace_log is None:
            return
        self.trace_log.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, self.trace_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _apex_backend_kwargs(payload: Dict[str, Any], policy: ProxyPolicyConfig, model: str) -> Dict[str, Any]:
    """Backend caps for proxy-initiated APEX calls: explicit payload family (`auto` = infer from the
    model id) > proxy policy caps (`--backend-family`) > inference from the model id.

    `--omit-loop-passes` (`policy.omit_loop_passes`) is enforced on top of EVERY branch, including a
    payload `"backend_family": "auto"` with an unknown alias model (which would otherwise infer the
    legacy looped default), so loop fields can never leak. Raises `ValueError` on an unknown family.
    """
    fam = payload.get("backend_family")
    if isinstance(fam, str) and fam.strip():
        f = fam.strip().lower()
        caps = infer_backend_capabilities(model, explicit=None if f == "auto" else {"model_family": f})
    else:
        caps = resolve_backend_caps({"model": model}, policy)
    if policy.omit_loop_passes:
        caps = enforce_omit_loop_passes(caps)
    return {"backend_caps": caps}


def make_handler(state: ProxyState):
    class FnProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(
            self, code: int, payload: Dict[str, Any], *, close: bool = False,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            for hk, hv in (extra_headers or {}).items():
                self.send_header(hk, hv)
            if close:
                # The request body was NOT read: the connection cannot be reused for another request.
                self.send_header("Connection", "close")
                self.close_connection = True
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _proxy_authorized(self, *, close_on_fail: bool = False) -> bool:
            if not state.require_proxy_auth:
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            scheme, _, token = auth.partition(" ")
            if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token.strip(), state.proxy_auth_token):
                self._send_json(
                    401,
                    {"error": "missing or invalid proxy Bearer token"},
                    close=close_on_fail,
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return False
            return True

        def _raw_request_target(self) -> str:
            """Return the original request target from `requestline` before BaseHTTPRequestHandler normalization."""
            reqline = getattr(self, "requestline", "") or ""
            parts = reqline.split()
            if len(parts) >= 2:
                return parts[1]
            return self.path

        def _parse_framing(self, *, allow_body: bool) -> tuple[bool, int]:
            """Enforce unambiguous HTTP/1.1 framing: reject Transfer-Encoding and duplicate/bad Content-Length."""
            if self.headers.get_all("Transfer-Encoding"):
                self._send_json(400, {"error": "Transfer-Encoding is not supported"}, close=True)
                return False, 0
            cl_values = self.headers.get_all("Content-Length") or []
            if len(cl_values) > 1:
                self._send_json(400, {"error": "duplicate Content-Length header"}, close=True)
                return False, 0
            if not cl_values:
                return True, 0
            raw_len = str(cl_values[0]).strip()
            if not raw_len or len(raw_len) > 18 or not (raw_len.isascii() and raw_len.isdigit()):
                self._send_json(400, {"error": "invalid Content-Length"}, close=True)
                return False, 0
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"}, close=True)
                return False, 0
            if not allow_body and length > 0:
                self._send_json(400, {"error": "request body not allowed for this method"}, close=True)
                return False, 0
            return True, length

        def do_GET(self) -> None:
            ok_frame, _ = self._parse_framing(allow_body=False)
            if not ok_frame:
                return
            ok_path, route_or_err, forward_target = canonical_proxy_target(self._raw_request_target(), method="GET")
            if not ok_path:
                code = 400 if route_or_err == "invalid_path" else (405 if route_or_err == "method_not_allowed" else 404)
                self._send_json(code, {"error": f"proxy path rejected: {route_or_err}"})
                return
            if route_or_err != "/health" and not self._proxy_authorized():
                return
            if route_or_err == "/fn-proxy/stats":
                with state.lock:
                    snap = dict(state.stats)
                self._send_json(200, {"status": "ok", "upstream": state.upstream_url, "stats": snap})
                return
            if route_or_err.startswith("/fn-proxy/raw/"):
                handle = route_or_err.split("/fn-proxy/raw/", 1)[1].strip()
                raw = state.read_raw(self.headers.get(RAW_HEADER), handle)
                if raw is None:
                    self._send_json(404, {"error": "unknown compaction handle"})
                else:
                    self._send_json(200, {"handle": handle, "content": raw})
                return
            self._forward_raw("GET", None, target=forward_target)

        def do_POST(self) -> None:
            ok_frame, length = self._parse_framing(allow_body=True)
            if not ok_frame:
                return
            ok_path, route_or_err, forward_target = canonical_proxy_target(self._raw_request_target(), method="POST")
            if not ok_path:
                code = 400 if route_or_err == "invalid_path" else (405 if route_or_err == "method_not_allowed" else 404)
                self._send_json(code, {"error": f"proxy path rejected: {route_or_err}"}, close=True)
                return
            route = route_or_err
            if route in APEX_HTTP_PATHS:
                # Route / Origin / Bearer / Content-Type / size are checked BEFORE the body is read, so
                # an unauthenticated client cannot make the proxy buffer an arbitrarily large body.
                if not self._apex_http_authorized():
                    return
                if length > APEX_MAX_REQUEST_BYTES:
                    self._send_json(413, {"error": f"APEX request body exceeds {APEX_MAX_REQUEST_BYTES} bytes"},
                                    close=True)
                    return
                raw_body = self.rfile.read(length) if length > 0 else b""
                self._dispatch_apex(route, raw_body)
                return
            if not self._proxy_authorized(close_on_fail=True):
                return
            max_body = max(1, int(state.policy.max_proxy_body_bytes or PROXY_MAX_REQUEST_BYTES))
            if length > max_body:
                self._send_json(413, {"error": f"request body exceeds {max_body} bytes"}, close=True)
                return
            raw_body = self.rfile.read(length) if length > 0 else b""
            if route not in ("/v1/chat/completions", "/chat/completions"):
                self._forward_raw("POST", raw_body, target=forward_target)
                return

            try:
                req_json = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._forward_raw("POST", raw_body, target=forward_target)
                return

            if not isinstance(req_json, dict):
                self._forward_raw("POST", raw_body, target=forward_target)
                return
            is_stream = bool(req_json.get("stream", False))
            tools_allowed = request_allows_tools(req_json)
            entries = {}
            total = 0

            def retain(handle, content):
                nonlocal total
                if handle in entries:
                    return entries[handle] == content
                size = len(content.encode("utf-8", errors="surrogatepass"))
                if total + size > RAW_MAX_REQUEST_BYTES:
                    return False
                entries[handle] = content
                total += size
                return True

            tel = ProxyTelemetry()
            scope = schemas = None
            mod_bytes = raw_body
            policy_applied = False
            if tools_allowed and state.policy.enabled:
                messages = req_json.get("messages") or []
                if isinstance(messages, list) and all(isinstance(m, dict) for m in messages):
                    mod_req, tel = _apply_tool_request_policy(req_json, state.policy, headers=self.headers,
                                                              retain_raw=retain)
                    policy_applied = True
                    schemas = tool_parameter_schemas(req_json["tools"])
                    scope = state.publish_raw(entries, total)
                    if mod_req != req_json:
                        mod_bytes = json.dumps(mod_req, ensure_ascii=True).encode("utf-8")
            elif state.policy.enabled and state.policy.plain_default_loop_passes is not None:
                mod_req, tel = apply_request_policy(req_json, state.policy, headers=self.headers)
                policy_applied = True
                if mod_req != req_json:
                    mod_bytes = json.dumps(mod_req, ensure_ascii=True).encode("utf-8")
            if not policy_applied:
                # Passthrough requests still must not leak unsupported loop fields to non-looped upstreams.
                san_req, gone = apply_backend_sanitization(req_json, state.policy, tel)
                if gone:
                    mod_bytes = json.dumps(san_req, ensure_ascii=True).encode("utf-8")
            with state.lock:
                if tel.stripped_backend_fields:
                    state.stats["backend_fields_stripped"] += 1
                state.stats["requests_total"] += 1
                if tools_allowed:
                    state.stats["requests_agent"] += 1
                else:
                    state.stats["requests_plain"] += 1
                state.stats["compacted_messages"] += tel.compacted_tool_messages
                state.stats["compacted_chars_saved"] += tel.compacted_chars_saved
                if tel.loop_breaker_triggered:
                    state.stats["loop_breakers_triggered"] += 1
                if tel.adaptive_reason == "error_recovery_boost":
                    state.stats["adaptive_error_boosts"] += 1

            if is_stream:
                self._forward_stream("POST", mod_bytes, scope, tel, schemas, target=forward_target)
                return

            t0 = time.monotonic()
            status, resp_headers, resp_bytes = self._upstream_call("POST", mod_bytes, target=forward_target)
            dt = time.monotonic() - t0
            repaired = 0
            if status == 200 and schemas is not None:
                try:
                    resp_json = json.loads(resp_bytes.decode("utf-8"))
                    resp_json, repaired = repair_tool_call_arguments(resp_json, schemas)
                    if repaired > 0:
                        resp_bytes = json.dumps(resp_json).encode("utf-8")
                except Exception:
                    pass

            self._record_trace(status, dt, tel, repaired)
            self.send_response(status)
            self.send_header("Content-Type", resp_headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(resp_bytes)))
            if scope:
                self.send_header(RAW_HEADER, scope)
            self.end_headers()
            self.wfile.write(resp_bytes)

        def _dispatch_apex(self, route: str, raw_body: bytes) -> None:
            """Run an APEX handler; upstream / payload / local I/O failures become clean JSON errors."""
            handler = self._handle_apex_verify if route == "/fn-proxy/apex-verify" else self._handle_apex_repo_verify
            try:
                handler(raw_body)
            except (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout, http.client.HTTPException) as exc:
                code, body = _upstream_error_payload(exc)
                self._try_send_raw_json(code, body)
            except (TypeError, KeyError, ValueError, AttributeError) as exc:
                self._try_send_raw_json(400, json.dumps(
                    {"error": f"malformed APEX request: {type(exc).__name__}: {exc}"}
                ).encode("utf-8"))
            except OSError as exc:
                self._try_send_raw_json(500, json.dumps(
                    {"error": f"local I/O error: {type(exc).__name__}: {exc}"}
                ).encode("utf-8"))

        def _try_send_raw_json(self, code: int, body: bytes) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                self.close_connection = True  # client already gone

        def _apex_http_authorized(self) -> bool:
            """Gate for the code-executing APEX endpoints; sends the rejection and returns False.

            Runs BEFORE the request body is read, so every rejection also closes the connection.
            """
            if not state.policy.enable_apex_http:
                self._send_json(403, {"error": APEX_HTTP_DISABLED_ERROR}, close=True)
                return False
            if self.headers.get("Origin") is not None:
                self._send_json(403, {"error": "cross-origin (browser) requests are not allowed on APEX endpoints"},
                                close=True)
                return False
            expected = state.apex_auth_token
            auth = (self.headers.get("Authorization") or "").strip()
            scheme, _, presented = auth.partition(" ")
            presented = presented.strip()
            if not expected or scheme.lower() != "bearer" or not presented or not hmac.compare_digest(
                presented.encode("utf-8"), expected.encode("utf-8")
            ):
                self._send_json(401, {"error": "missing or invalid APEX bearer token"}, close=True,
                                extra_headers={"WWW-Authenticate": 'Bearer realm="flotris-apex"'})
                return False
            media_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self._send_json(415, {"error": "APEX endpoints require Content-Type: application/json"}, close=True)
                return False
            return True

        def _handle_apex_verify(self, raw_body: bytes) -> None:
            """Live zero-leakage CodeT + Metamorphic + Differential verification endpoint for agent clients."""
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid JSON body"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "JSON object required"})
                return
            from .bench_realistic import PUBLIC, RealisticTask
            from .cross_verify_plugin import (
                CandidatePatch,
                combine_split_test_suites,
                generate_differential_tests_via_http,
                generate_metamorphic_tests_via_http,
                generate_spec_tests_via_http,
                safe_relative_targets,
                select_best_candidate_apex,
            )

            base_files = payload.get("files")
            raw_cands = payload.get("candidates")
            if not isinstance(base_files, dict) or not isinstance(raw_cands, list) or not raw_cands:
                self._send_json(400, {"error": "requires non-empty `files` dict and `candidates` list"})
                return
            from .repo_apex import validate_rel_path

            try:
                for rel in base_files:
                    validate_rel_path(rel)
                for c in raw_cands:
                    if isinstance(c, dict):
                        edits_obj = c.get("edits") or {}
                        if not isinstance(edits_obj, dict):
                            raise ValueError("candidate `edits` must be an object of path -> text")
                        for rel in edits_obj:
                            validate_rel_path(rel)
            except ValueError as exc:
                self._send_json(400, {"error": f"invalid file path: {exc}"})
                return
            task_files = {str(k): str(v) for k, v in base_files.items()}
            task_files.setdefault(PUBLIC, "")
            try:
                safe_relative_targets(task_files)
            except ValueError as exc:
                self._send_json(400, {"error": f"invalid file path: {exc}"})
                return
            task = RealisticTask(
                task_id=str(payload.get("task_id") or "live_apex"),
                family="live",
                prompt=str(payload.get("prompt") or ""),
                files=task_files,
                hidden_test="",
                reference_edits={},
                public_test_count=int(payload.get("public_test_count") or 1),
                hidden_test_count=0,
            )
            cands = [
                CandidatePatch(
                    name=str(c.get("name") or f"cand_{i}"),
                    edits={str(k): str(v) for k, v in (c.get("edits") or {}).items()},
                    public_ok=bool(c.get("public_ok", True)),
                )
                for i, c in enumerate(raw_cands)
                if isinstance(c, dict)
            ]
            if not cands:
                self._send_json(400, {"error": "no valid candidate objects"})
                return
            names = [c.name for c in cands]
            if len(set(names)) != len(names):
                self._send_json(400, {"error": f"duplicate candidate names: {sorted({n for n in names if names.count(n) > 1})}"})
                return
            try:
                for c in cands:
                    safe_relative_targets({**task_files, **c.edits})
            except ValueError as exc:
                self._send_json(400, {"error": f"invalid file path: {exc}"})
                return

            gen_src = payload.get("generated_test_source")
            model = str(payload.get("model") or "qwen3.8-flash-next-iq3_s-dual")
            api_key = state.api_key
            try:
                caps = _apex_backend_kwargs(payload, state.policy, model)["backend_caps"]
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not isinstance(gen_src, str) or not gen_src.strip():
                s1 = generate_spec_tests_via_http(
                    task, base_url=state.upstream_url, model=model, api_key=api_key, seed=42, temperature=0.0,
                    caps=caps,
                )
                s2 = generate_metamorphic_tests_via_http(
                    task, base_url=state.upstream_url, model=model, api_key=api_key, seed=101, temperature=0.35,
                    caps=caps,
                )
                suites = combine_split_test_suites([("spec", s1), ("meta", s2)])
                gen_src = "\n\n".join(src for _, src in suites)

            diff_gen = None
            if payload.get("enable_differential", True) and not payload.get("generated_test_source"):
                diff_gen = lambda e1, e2: generate_differential_tests_via_http(
                    task, e1, e2, base_url=state.upstream_url, model=model, api_key=api_key, caps=caps
                )

            decision, diff_meta = select_best_candidate_apex(
                task, cands, gen_src, differential_test_generator=diff_gen
            )
            with state.lock:
                state.stats["apex_verify_calls"] += 1
            self._send_json(200, {
                "chosen_name": decision.chosen_name,
                "chosen_index": decision.chosen_index,
                "reason": decision.reason,
                "total_generated": decision.total_generated,
                "valid_tests": decision.valid_tests,
                "scores_by_name": decision.scores_by_name,
                "differential": diff_meta,
            })

        def _handle_apex_repo_verify(self, raw_body: bytes) -> None:
            """Live generic Git repository APEX verification endpoint (read-only on repo_dir)."""
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid JSON body"})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "JSON object required"})
                return
            repo_dir = payload.get("repo_dir")
            raw_cands = payload.get("candidates")
            if not isinstance(repo_dir, str) or not repo_dir.strip() or not isinstance(raw_cands, list) or not raw_cands:
                self._send_json(400, {"error": "requires `repo_dir` string and non-empty `candidates` list"})
                return

            from .repo_apex import RepoCandidate, verify_repo_candidates

            cands = [
                RepoCandidate(
                    name=str(c.get("name") or f"cand_{i}"),
                    edits={str(k): str(v) for k, v in (c.get("edits") or {}).items()},
                    unified_diff=str(c.get("unified_diff") or ""),
                )
                for i, c in enumerate(raw_cands)
                if isinstance(c, dict)
            ]
            if not cands:
                self._send_json(400, {"error": "no valid candidate objects"})
                return
            repo_model = str(payload.get("model") or "qwen3.8-flash-next-iq3_s-dual")
            raw_lang = payload.get("language")
            if raw_lang is not None and not isinstance(raw_lang, str):
                self._send_json(400, {"error": "`language` must be a string when provided"})
                return
            lang_kw: dict[str, Any] = {"language": raw_lang.strip()} if raw_lang and raw_lang.strip() else {}
            test_cmd = payload.get("test_cmd") or "pytest -q"
            if not (isinstance(test_cmd, str) or (
                isinstance(test_cmd, list) and test_cmd and all(isinstance(a, str) for a in test_cmd)
            )):
                self._send_json(400, {"error": "`test_cmd` must be a string or a non-empty list of strings"})
                return
            raw_ctx = payload.get("context_files")
            if raw_ctx is not None and not (isinstance(raw_ctx, list) and all(isinstance(x, str) for x in raw_ctx)):
                self._send_json(400, {"error": "`context_files` must be a list of strings when provided"})
                return
            try:
                res = verify_repo_candidates(
                    repo_dir,
                    str(payload.get("issue") or ""),
                    cands,
                    test_cmd=test_cmd,
                    context_files=list(payload.get("context_files") or ()),
                    base_url=state.upstream_url,
                    model=repo_model,
                    api_key=state.api_key,
                    generated_test_source=payload.get("generated_test_source"),
                    enable_differential=bool(payload.get("enable_differential", True)),
                    enable_cegis=bool(payload.get("enable_cegis", True)),
                    enable_unanimous_cegis=bool(payload.get("enable_unanimous_cegis", True)),
                    enable_anti_hardcoding=bool(payload.get("enable_anti_hardcoding", True)),
                    **lang_kw,
                    **_apex_backend_kwargs(payload, state.policy, repo_model),
                )
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            with state.lock:
                state.stats["apex_verify_calls"] += 1
            self._send_json(200, {
                "chosen_name": res.chosen_name,
                "chosen_index": res.chosen_index,
                "chosen_edits": res.chosen_edits,
                "chosen_public_ok": res.chosen_public_ok,
                "reason": res.reason,
                "total_generated_tests": res.total_generated_tests,
                "valid_tests": res.valid_tests,
                "scores_by_name": res.scores_by_name,
                "public_results": res.public_results,
                "differential": res.differential,
                "cegis": res.cegis,
                "wall_s": res.wall_s,
                "language": res.language,
                "adapter_status": res.adapter_status,
                "token_usage": dict(res.token_usage),
            })

        def _record_trace(self, status, dt, tel, repaired):
            with state.lock:
                state.stats["repaired_tool_calls"] += repaired
            state.record_trace(
                {
                    "ts": time.time(),
                    "path": self.path,
                    "status": status,
                    "latency_s": round(dt, 4),
                    "compacted_messages": tel.compacted_tool_messages,
                    "loop_breaker": tel.loop_breaker_triggered,
                    "repaired_tool_calls": repaired,
                }
            )

        def _auth_header(self) -> Optional[str]:
            # When proxy auth is enabled, NEVER forward the client's proxy Bearer token to upstream;
            # inject only the server's configured upstream API key (if any).
            if state.require_proxy_auth:
                return f"Bearer {state.api_key}" if state.api_key else None
            incoming = self.headers.get("Authorization")
            if incoming:
                return incoming
            if state.api_key:
                return f"Bearer {state.api_key}"
            return None

        def _upstream_call(self, method: str, body: Optional[bytes], *, target: str):
            url = f"{state.upstream_url}{target}"
            headers = {"Content-Type": "application/json"}
            auth = self._auth_header()
            if auth:
                headers["Authorization"] = auth
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with safe_urlopen(req, timeout=UPSTREAM_TIMEOUT_S) as r:
                    return r.status, dict(r.headers.items()), r.read()
            except urllib.error.HTTPError as e:
                return e.code, dict(e.headers.items()), e.read()
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                # Upstream down / refused / reset / timed out: answer with JSON 502 / 504 instead of
                # letting the exception drop the client socket (curl exit 52 "empty reply").
                code, err = _upstream_error_payload(e)
                return code, {"Content-Type": "application/json"}, err

        def _forward_raw(self, method: str, body: Optional[bytes], *, target: str) -> None:
            status, headers, data = self._upstream_call(method, body, target=target)
            self.send_response(status)
            self.send_header("Content-Type", headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _forward_stream(self, method, body, scope, tel, schemas, *, target: str):
            url = f"{state.upstream_url}{target}"
            headers = {"Content-Type": "application/json"}
            auth = self._auth_header()
            if auth:
                headers["Authorization"] = auth
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            status = 502
            started = time.monotonic()
            tool_repair = _StreamingToolRepair(schemas) if schemas is not None else None
            headers_sent = False
            try:
                with safe_urlopen(req, timeout=UPSTREAM_TIMEOUT_S) as r:
                    status = r.status
                    headers_sent = True
                    content_type = r.headers.get("Content-Type", "text/event-stream")
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    if scope:
                        self.send_header(RAW_HEADER, scope)
                    self.end_headers()
                    self.close_connection = True
                    chunks = (tool_repair.forward(r) if tool_repair and "text/event-stream" in content_type
                              else iter(lambda: r.read1(4096), b""))
                    for chunk in chunks:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except urllib.error.HTTPError as e:
                err_body = e.read()
                status = e.code
                self.send_response(status)
                if scope:
                    self.send_header(RAW_HEADER, scope)
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                if headers_sent:
                    # Mid-stream failure (client went away or upstream dropped): just close.
                    self.close_connection = True
                else:
                    status, err_body = _upstream_error_payload(e)
                    try:
                        self.send_response(status)
                        self.send_header("Content-Type", "application/json")
                        if scope:
                            self.send_header(RAW_HEADER, scope)
                        self.send_header("Content-Length", str(len(err_body)))
                        self.end_headers()
                        self.wfile.write(err_body)
                    except OSError:
                        self.close_connection = True
            finally:
                self._record_trace(status, time.monotonic() - started, tel, tool_repair.repaired if tool_repair else 0)

    return FnProxyHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="FLoTriS 3-Stage Loop-Shift Policy Proxy for Strata")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--upstream", default="http://127.0.0.1:18081")
    ap.add_argument("--api-key-env", default="STRATA_API_KEY")
    ap.add_argument("--max-tool-chars", type=int, default=8000)
    ap.add_argument("--loop-threshold", type=int, default=2)
    ap.add_argument("--plan-nudge", action="store_true")
    ap.add_argument("--compact-tool-output", action="store_true")
    ap.add_argument("--agent-default-reasoning-effort")
    ap.add_argument("--agent-default-thinking-budget", type=int)
    ap.add_argument("--adaptive-superloop", action="store_true")
    ap.add_argument("--adaptive-require-delegation", action="store_true")
    ap.add_argument("--plain-default-loop-passes", type=int, default=None)
    ap.add_argument("--adaptive-agent-super-scale", type=float, default=0.0)
    ap.add_argument("--omit-super-scale", action="store_true", help="Do not inject super_scale (recommended for vanilla Niko1221/Strata or strict OpenAI upstreams)")
    ap.add_argument("--omit-loop-passes", action="store_true",
                    help="Strip loop_passes/loop_cd_omega/fn_loop_delegate before forwarding (non-looped upstream)")
    ap.add_argument("--backend-family", default="auto", choices=("auto", "none", *KNOWN_FAMILIES),
                    help="auto: strip loop fields only for model ids of known non-looped families (Qwen 3.8 unchanged)")
    ap.add_argument("--trace-log", type=Path, default=None)
    ap.add_argument("--enable-apex-http", action="store_true",
                    help="Enable the code-executing /fn-proxy/apex-verify and /fn-proxy/apex-repo-verify "
                         "endpoints (disabled by default; requests then need a Bearer token)")
    ap.add_argument("--apex-auth-token-env", default=DEFAULT_APEX_TOKEN_ENV,
                    help="Environment variable holding the APEX Bearer token (default: FLOTRIS_APEX_TOKEN). "
                         "If unset/empty, a random token is generated at startup and printed to stderr.")
    ap.add_argument("--require-proxy-auth", action="store_true",
                    help="Require Bearer authentication on all general proxy routes (/v1/*, /fn-proxy/stats, etc.). "
                         "Automatically enforced when binding a non-loopback --host.")
    ap.add_argument("--proxy-auth-token-env", default=DEFAULT_PROXY_TOKEN_ENV,
                    help="Environment variable holding the general proxy Bearer token (default: FLOTRIS_PROXY_TOKEN).")
    ap.add_argument("--allow-unauthenticated-remote-proxy", action="store_true",
                    help="Unsafe opt-in: allow non-loopback --host binding without a proxy Bearer token.")
    ap.add_argument("--max-body-bytes", type=int, default=PROXY_MAX_REQUEST_BYTES,
                    help="Maximum POST body size in bytes for general proxy routes (default: 33554432 / 32 MiB).")
    args = ap.parse_args()

    remote_bind = not is_loopback_host(args.host)
    proxy_token = os.environ.get(args.proxy_auth_token_env, "").strip()
    if remote_bind and not proxy_token and not args.allow_unauthenticated_remote_proxy:
        print(
            f"[fn-proxy] Refusing to bind non-loopback host {args.host!r} without ${args.proxy_auth_token_env}. "
            "Set a strong Bearer token in that environment variable (or bind 127.0.0.1).",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)
    require_proxy_auth = bool(args.require_proxy_auth or (remote_bind and not args.allow_unauthenticated_remote_proxy))

    cfg = ProxyPolicyConfig(
        max_tool_output_chars=args.max_tool_chars,
        loop_repeat_threshold=args.loop_threshold,
        enable_plan_nudge_system=args.plan_nudge,
        mode="a_harness" if args.plan_nudge or args.compact_tool_output else "a_pure",
        enable_tool_output_compaction=args.compact_tool_output,
        agent_default_reasoning_effort=args.agent_default_reasoning_effort,
        agent_default_thinking_budget=args.agent_default_thinking_budget,
        enable_adaptive_superloop=args.adaptive_superloop,
        adaptive_require_delegation=args.adaptive_require_delegation,
        plain_default_loop_passes=args.plain_default_loop_passes,
        adaptive_agent_super_scale=args.adaptive_agent_super_scale,
        emit_super_scale=not args.omit_super_scale,
        backend_family=args.backend_family,
        omit_loop_passes=args.omit_loop_passes,
        enable_apex_http=args.enable_apex_http,
        apex_auth_token=os.environ.get(args.apex_auth_token_env, "") if args.enable_apex_http else "",
        require_proxy_auth=require_proxy_auth,
        proxy_auth_token=proxy_token if require_proxy_auth else "",
        max_proxy_body_bytes=max(1, int(args.max_body_bytes)),
    )
    state = ProxyState(
        upstream_url=args.upstream,
        api_key=os.environ.get(args.api_key_env, ""),
        policy=cfg,
        trace_log=args.trace_log,
    )
    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[fn-proxy] Listening on http://{args.host}:{args.port} -> {args.upstream}")
    if cfg.enable_apex_http:
        if state.apex_auth_token_generated:
            print(
                f"[fn-proxy] APEX HTTP endpoints ENABLED. ${args.apex_auth_token_env} was not set; generated "
                f"one-time Bearer token: {state.apex_auth_token}",
                file=sys.stderr, flush=True,
            )
        else:
            print(f"[fn-proxy] APEX HTTP endpoints ENABLED (Bearer token from ${args.apex_auth_token_env}).",
                  file=sys.stderr, flush=True)
    else:
        print("[fn-proxy] APEX HTTP endpoints disabled (use --enable-apex-http to enable).", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
