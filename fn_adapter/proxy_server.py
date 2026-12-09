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
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from collections import OrderedDict
from typing import Any, Dict, Optional

from .backend_capabilities import KNOWN_FAMILIES, infer_backend_capabilities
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

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/fn-proxy/stats":
                with state.lock:
                    snap = dict(state.stats)
                self._send_json(200, {"status": "ok", "upstream": state.upstream_url, "stats": snap})
                return
            if self.path.startswith("/fn-proxy/raw/"):
                handle = self.path.split("/fn-proxy/raw/", 1)[1].strip()
                raw = state.read_raw(self.headers.get(RAW_HEADER), handle)
                if raw is None:
                    self._send_json(404, {"error": "unknown compaction handle"})
                else:
                    self._send_json(200, {"handle": handle, "content": raw})
                return
            self._forward_raw("GET", None)

        def do_POST(self) -> None:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(str(raw_len).strip())
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length < 0:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            raw_body = self.rfile.read(length) if length > 0 else b""
            if self.path == "/fn-proxy/apex-verify":
                self._handle_apex_verify(raw_body)
                return
            if self.path == "/fn-proxy/apex-repo-verify":
                self._handle_apex_repo_verify(raw_body)
                return
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._forward_raw("POST", raw_body)
                return

            try:
                req_json = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._forward_raw("POST", raw_body)
                return

            if not isinstance(req_json, dict):
                self._forward_raw("POST", raw_body)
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
                self._forward_stream("POST", mod_bytes, scope, tel, schemas)
                return

            t0 = time.monotonic()
            status, resp_headers, resp_bytes = self._upstream_call("POST", mod_bytes)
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
                select_best_candidate_apex,
            )

            base_files = payload.get("files")
            raw_cands = payload.get("candidates")
            if not isinstance(base_files, dict) or not isinstance(raw_cands, list) or not raw_cands:
                self._send_json(400, {"error": "requires non-empty `files` dict and `candidates` list"})
                return
            task_files = {str(k): str(v) for k, v in base_files.items()}
            task_files.setdefault(PUBLIC, "")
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
            try:
                res = verify_repo_candidates(
                    repo_dir,
                    str(payload.get("issue") or ""),
                    cands,
                    test_cmd=payload.get("test_cmd") or "pytest -q",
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
            incoming = self.headers.get("Authorization")
            if incoming:
                return incoming
            if state.api_key:
                return f"Bearer {state.api_key}"
            return None

        def _upstream_call(self, method: str, body: Optional[bytes]):
            url = f"{state.upstream_url}{self.path}"
            headers = {"Content-Type": "application/json"}
            auth = self._auth_header()
            if auth:
                headers["Authorization"] = auth
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    return r.status, dict(r.headers.items()), r.read()
            except urllib.error.HTTPError as e:
                return e.code, dict(e.headers.items()), e.read()

        def _forward_raw(self, method: str, body: Optional[bytes]) -> None:
            status, headers, data = self._upstream_call(method, body)
            self.send_response(status)
            self.send_header("Content-Type", headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _forward_stream(self, method, body, scope, tel, schemas):
            url = f"{state.upstream_url}{self.path}"
            headers = {"Content-Type": "application/json"}
            auth = self._auth_header()
            if auth:
                headers["Authorization"] = auth
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            status = 502
            started = time.monotonic()
            tool_repair = _StreamingToolRepair(schemas) if schemas is not None else None
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    status = r.status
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
            except (BrokenPipeError, ConnectionResetError):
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
    args = ap.parse_args()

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
    )
    state = ProxyState(
        upstream_url=args.upstream,
        api_key=os.environ.get(args.api_key_env, ""),
        policy=cfg,
        trace_log=args.trace_log,
    )
    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[fn-proxy] Listening on http://{args.host}:{args.port} -> {args.upstream}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
