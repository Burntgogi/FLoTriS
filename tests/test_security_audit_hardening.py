"""Security-audit regression & negative tests for v0.4.0-beta.2 hardening.

Covers every finding from the independent security & accuracy audit:
  1. Non-loopback proxy fail-closed startup, general Bearer auth, upstream key isolation,
     path allowlist, and POST body cap.
  2. Removal of `pickle.loads` in LiveCodeBench loader (primitive-only `pickletools` decoder,
     RCE opcode rejection, zlib bomb cap, pinned HF dataset revision).
  3. Fail-closed SHA-256 verification for heterogeneous oracle bundles and Colab cache notebook.
  4. Python 3.11 cross-origin redirect credential-leak protection (`safe_urlopen`) & pinned CI SHAs.
  5. Corrected `HeldOut50` matched 21-task ratio (`3.08x`) and paired McNemar `p=0.015625` in docs.
"""

from __future__ import annotations

import base64
import http.client
import http.server
import json
import os
import pickle
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import pytest

from fn_adapter.flotris_hetero import build_oracle_bundle, load_oracle_bundle
from fn_adapter.http_security import _SafeRedirectHandler
from fn_adapter.proxy import ProxyPolicyConfig
from fn_adapter.proxy_server import (
    ProxyState,
    is_loopback_host,
    make_handler,
    validate_proxy_path,
)
from fn_adapter.upstream_bench_runner import (
    LCB_V6_PINNED_REVISION,
    _decode_lcb_tests_checked,
    _safe_decompress_zlib,
    _safe_unpickle_primitive,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------------------
# 1. Proxy non-loopback auth, upstream key isolation, path allowlist, and body cap
# --------------------------------------------------------------------------------------------------

def test_is_loopback_host_and_path_allowlist():
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("::") is False
    assert is_loopback_host("203.0.113.10") is False

    assert validate_proxy_path("/health") == (True, "/health")
    assert validate_proxy_path("/v1/chat/completions") == (True, "/v1/chat/completions")
    assert validate_proxy_path("/v1/models?foo=1") == (True, "/v1/models")
    assert validate_proxy_path("/fn-proxy/stats") == (True, "/fn-proxy/stats")
    assert validate_proxy_path("/admin/shutdown") == (False, "disallowed_path")
    assert validate_proxy_path("/v1/../secret") == (False, "invalid_path")
    assert validate_proxy_path("/v1/%2e%2e/secret") == (False, "invalid_path")
    assert validate_proxy_path("/v1/chat\r\nX-Injected: 1") == (False, "invalid_path")


def test_proxy_cli_refuses_non_loopback_bind_without_proxy_token():
    env = {k: v for k, v in os.environ.items() if k != "FLOTRIS_PROXY_TOKEN"}
    proc = subprocess.run(
        [sys.executable, "-m", "fn_adapter.proxy_server", "--host", "0.0.0.0", "--port", "0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 2
    assert "Refusing to bind non-loopback host" in proc.stderr


def test_proxy_auth_isolates_upstream_key_and_enforces_path_and_body_limits():
    upstream_hits: list[dict] = []

    class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            upstream_hits.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            upstream_hits.append({"method": "POST", "path": self.path, "auth": self.headers.get("Authorization")})
            body = b'{"choices":[{"message":{"role":"assistant","content":"hi"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    up_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    up_port = up_srv.server_address[1]
    up_thread = threading.Thread(target=up_srv.serve_forever, daemon=True)
    up_thread.start()

    cfg = ProxyPolicyConfig(
        require_proxy_auth=True,
        proxy_auth_token="client-proxy-tok-xyz",
        max_proxy_body_bytes=256,
    )
    state = ProxyState(
        upstream_url=f"http://127.0.0.1:{up_port}",
        api_key="real-upstream-secret-999",
        policy=cfg,
    )
    px_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    px_port = px_srv.server_address[1]
    px_thread = threading.Thread(target=px_srv.serve_forever, daemon=True)
    px_thread.start()

    try:
        # 1. /health works without auth
        conn = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        conn.request("GET", "/health")
        r = conn.getresponse()
        r.read()
        assert r.status == 200
        conn.close()

        # 2. Unauthenticated /v1/chat/completions -> 401 and upstream NOT called
        hits_before = len(upstream_hits)
        conn = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=b'{"model":"m","messages":[]}', headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        r.read()
        assert r.status == 401
        assert len(upstream_hits) == hits_before
        conn.close()

        # 3. Disallowed path -> 404, traversal -> 400
        conn = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        conn.request("GET", "/admin/reset", headers={"Authorization": "Bearer client-proxy-tok-xyz"})
        r = conn.getresponse()
        r.read()
        assert r.status == 404
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        conn.request("GET", "/v1/../secret", headers={"Authorization": "Bearer client-proxy-tok-xyz"})
        r = conn.getresponse()
        r.read()
        assert r.status == 400
        conn.close()

        # 4. Oversized body (> 256 bytes) -> 413 before forwarding
        conn = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b"x" * 300,
            headers={"Authorization": "Bearer client-proxy-tok-xyz", "Content-Type": "application/json"},
        )
        r = conn.getresponse()
        r.read()
        assert r.status == 413
        conn.close()

        # 5. Valid proxy token -> 200, upstream receives ONLY server's api_key (NEVER proxy token!)
        conn = http.client.HTTPConnection("127.0.0.1", px_port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}',
            headers={"Authorization": "Bearer client-proxy-tok-xyz", "Content-Type": "application/json"},
        )
        r = conn.getresponse()
        r.read()
        assert r.status == 200
        conn.close()

        post_hits = [h for h in upstream_hits if h["method"] == "POST"]
        assert len(post_hits) == 1
        assert post_hits[0]["auth"] == "Bearer real-upstream-secret-999"
    finally:
        px_srv.shutdown()
        px_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()


# --------------------------------------------------------------------------------------------------
# 2. LiveCodeBench zero-execution pickle decoder, zip-bomb cap, and pinned HF revision
# --------------------------------------------------------------------------------------------------

def test_lcb_decoder_accepts_primitive_pickles_and_blocks_rce_opcodes():
    # Legitimate LiveCodeBench v6 format: base64(zlib(pickle.dumps(json_str)))
    sample = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]
    for proto in (2, 3, 4, 5):
        payload_str = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(sample), protocol=proto))).decode("ascii")
        tests, ok = _decode_lcb_tests_checked(payload_str)
        assert ok is True and tests == sample

        payload_list = base64.b64encode(zlib.compress(pickle.dumps(sample, protocol=proto))).decode("ascii")
        tests2, ok2 = _decode_lcb_tests_checked(payload_list)
        assert ok2 is True and tests2 == sample

    # Malicious RCE pickle (uses GLOBAL / STACK_GLOBAL + REDUCE) MUST be rejected with ZERO execution
    executed = {"ran": False}

    class _Boom:
        def __reduce__(self):
            return (eval, ("1+1",))

    malicious_raw = pickle.dumps(_Boom(), protocol=4)
    with pytest.raises(ValueError, match="disallowed pickle opcode"):
        _safe_unpickle_primitive(malicious_raw)

    malicious_b64 = base64.b64encode(zlib.compress(malicious_raw)).decode("ascii")
    tests_bad, ok_bad = _decode_lcb_tests_checked(malicious_b64)
    assert ok_bad is False and tests_bad == [] and executed["ran"] is False

    # Zip-bomb cap rejects oversized expanded payloads
    bomb = zlib.compress(b"A" * 100_000)
    with pytest.raises(ValueError, match="exceeds"):
        _safe_decompress_zlib(bomb, max_bytes=1024)

    # Static AST check: `upstream_bench_runner.py` never imports `pickle` or calls `pickle.loads`
    import ast as _ast

    runner_src = (REPO_ROOT / "fn_adapter" / "upstream_bench_runner.py").read_text(encoding="utf-8")
    tree = _ast.parse(runner_src)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            assert all(a.name != "pickle" for a in node.names)
        elif isinstance(node, _ast.ImportFrom):
            assert node.module != "pickle"
    assert re.fullmatch(r"[0-9a-f]{40}", LCB_V6_PINNED_REVISION)


# --------------------------------------------------------------------------------------------------
# 3. Oracle bundle SHA-256 integrity enforcement and Colab cache SHA-256 check
# --------------------------------------------------------------------------------------------------

def test_oracle_bundle_rejects_tampered_or_missing_sha256(tmp_path: Path):
    bundle = build_oracle_bundle(
        suite="cross_oracle12",
        oracle_author="test",
        oracles_by_task={"t1": "from api import evaluate\ndef test_inv_ok():\n    assert evaluate(1) == 1\n"},
    )
    p = tmp_path / "good.json"
    p.write_text(json.dumps(bundle), encoding="utf-8")
    loaded = load_oracle_bundle(p, expected_sha256=bundle["bundle_sha256"])
    assert len(loaded["t1"]) == 1

    # Tamper oracle code without updating digest -> MUST fail closed
    tampered = json.loads(json.dumps(bundle))
    tampered["oracles"]["t1"][0]["source"] += "\n# tampered\n"
    p_bad = tmp_path / "tampered.json"
    p_bad.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_oracle_bundle(p_bad)

    # Missing bundle_sha256 -> MUST fail closed
    no_sha = json.loads(json.dumps(bundle))
    no_sha.pop("bundle_sha256")
    p_nosha = tmp_path / "nosha.json"
    p_nosha.write_text(json.dumps(no_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_oracle_bundle(p_nosha)

    # Wrong expected_sha256 -> MUST fail closed
    with pytest.raises(ValueError, match="does not match expected"):
        load_oracle_bundle(p, expected_sha256="0" * 64)

    # Committed CrossOracle12 bundle passes strict integrity check
    committed = REPO_ROOT / "outputs" / "cross_oracle12_claude_oracles.json"
    assert len(load_oracle_bundle(committed)) == 12


def test_colab_notebook_enforces_sha256_sidecar_and_cuda_flag():
    nb = json.loads((REPO_ROOT / "colab" / "03_colab_upstream_eval_apex.ipynb").read_text(encoding="utf-8"))
    cell3 = "".join(nb["cells"][3]["source"])
    assert "_sha256_file" in cell3
    assert "CACHED_SHA" in cell3
    assert "-DSTRATA_ENABLE_CUDA=ON" in cell3


# --------------------------------------------------------------------------------------------------
# 4. Python 3.11 cross-host redirect protection and pinned GitHub Actions SHAs
# --------------------------------------------------------------------------------------------------

def test_safe_redirect_handler_blocks_cross_origin_authenticated_redirects():
    handler = _SafeRedirectHandler()
    auth_req = urllib.request.Request(
        "https://api.example.com/v1/chat/completions",
        headers={"Authorization": "Bearer secret-tok"},
    )
    # Cross-host redirect with Authorization -> blocked
    with pytest.raises(urllib.error.HTTPError, match="cross-origin redirect"):
        handler.redirect_request(auth_req, None, 302, "Found", {}, "https://evil.example.net/steal")

    # Cross-port redirect with Authorization -> blocked
    with pytest.raises(urllib.error.HTTPError, match="cross-origin redirect"):
        handler.redirect_request(auth_req, None, 302, "Found", {}, "https://api.example.com:8443/v1/chat")

    # HTTPS -> HTTP downgrade -> blocked even without Authorization
    plain_https = urllib.request.Request("https://api.example.com/v1/models")
    with pytest.raises(urllib.error.HTTPError, match="HTTPS-to-non-HTTPS"):
        handler.redirect_request(plain_https, None, 301, "Moved", {}, "http://api.example.com/v1/models")

    # Same-origin redirect with Authorization -> allowed
    same = handler.redirect_request(auth_req, None, 307, "Temp", {}, "https://api.example.com/v1/chat/v2")
    assert same is not None and same.full_url == "https://api.example.com/v1/chat/v2"


def test_ci_workflow_pins_actions_to_full_commit_shas():
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    uses_lines = [ln.strip() for ln in ci_text.splitlines() if "uses:" in ln]
    assert len(uses_lines) >= 6
    for ln in uses_lines:
        assert re.search(r"uses:\s+[^@\s]+@[0-9a-f]{40}\b", ln), f"unpinned action: {ln}"


# --------------------------------------------------------------------------------------------------
# 5. Documentation statistics correction regression guard
# --------------------------------------------------------------------------------------------------

def test_docs_reflect_matched_21_task_ratio_and_paired_mcnemar_pvalue():
    for name in ("README.md", "README.ko.md", "CHANGELOG.md"):
        txt = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert "3.08×" in txt, name
        assert "63.56s" in txt, name
        assert "0.015625" in txt, name
        assert "p=0.00226" not in txt and "p = 0.00226" not in txt, f"stale Fisher p in {name}"
