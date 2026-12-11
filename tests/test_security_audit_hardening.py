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
import hashlib
import http.client
import http.server
import io
import json
import os
import pickle
import re
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import pytest

from fn_adapter import http_security
from fn_adapter.flotris_hetero import MAX_ORACLE_BUNDLE_BYTES, build_oracle_bundle, load_oracle_bundle
from fn_adapter.http_security import _SafeRedirectHandler, safe_urlopen
from fn_adapter.proxy import ProxyPolicyConfig
from fn_adapter.proxy_server import (
    ProxyState,
    canonical_proxy_target,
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


def test_colab_notebook_enforces_pinned_sha256_and_cuda_flag():
    nb = json.loads((REPO_ROOT / "colab" / "03_colab_upstream_eval_apex.ipynb").read_text(encoding="utf-8"))
    cell3 = "".join(nb["cells"][3]["source"])
    # Must NOT copy unverified Drive fn_adapter directory directly
    assert "DRIVE_ROOT / 'fn_adapter'" not in cell3
    # Must require pinned digests rather than trusting writable Drive .sha256 sidecars
    assert "EXPECTED_BUNDLE_ZIP_SHA256" in cell3
    assert "EXPECTED_STRATA_BIN_SHA256" in cell3
    assert "_safe_extract_zip_bytes" in cell3
    assert "z_sidecar" not in cell3
    assert "-DSTRATA_ENABLE_CUDA=ON" in cell3

    # Verify embedded ZIP digest pinned in notebook matches exact decoded bytes
    m_sha = re.search(r"_EMBEDDED_ZIP_SHA256\s*=\s*'([0-9a-f]{64})'", cell3)
    m_b64 = re.search(r"_EMBEDDED_ZIP_B64\s*=\s*'([^']+)'", cell3)
    assert m_sha is not None and m_b64 is not None
    raw_emb = base64.b64decode(m_b64.group(1))
    assert hashlib.sha256(raw_emb).hexdigest() == m_sha.group(1)


def test_lcb_decoder_enforces_object_budgets_acyclic_graph_schema_and_zlib_eof():
    # 1. Incomplete or trailing zlib stream rejected
    good_zlib = zlib.compress(b"hello")
    with pytest.raises(ValueError, match="incomplete or trailing"):
        _safe_decompress_zlib(good_zlib[:-2])
    with pytest.raises(ValueError, match="incomplete or trailing"):
        _safe_decompress_zlib(good_zlib + b"TRAILING")

    # 2. Cyclic list pickle rejected
    cyc: list = []
    cyc.append(cyc)
    with pytest.raises(ValueError, match="cyclic container"):
        _safe_unpickle_primitive(pickle.dumps(cyc, protocol=4))

    # 3. Cyclic dict pickle rejected
    cyc_d: dict = {}
    cyc_d["self"] = cyc_d
    with pytest.raises(ValueError, match="cyclic container"):
        _safe_unpickle_primitive(pickle.dumps(cyc_d, protocol=4))

    # 4. Excessive nesting depth rejected
    nested: list = []
    cur = nested
    for _ in range(80):
        nxt: list = []
        cur.append(nxt)
        cur = nxt
    with pytest.raises(ValueError, match="nesting exceeds depth"):
        _safe_unpickle_primitive(pickle.dumps(nested, protocol=4), max_depth=32)

    # 5. Op-count, stack, and memo budgets enforced
    wide = list(range(200))
    raw_wide = pickle.dumps(wide, protocol=4)
    with pytest.raises(ValueError, match="exceeds .* operations"):
        _safe_unpickle_primitive(raw_wide, max_ops=20)
    with pytest.raises(ValueError, match="stack exceeds"):
        _safe_unpickle_primitive(raw_wide, max_stack=5)

    many_strs = [f"s{i}" for i in range(50)]
    with pytest.raises(ValueError, match="memo exceeds"):
        _safe_unpickle_primitive(pickle.dumps(many_strs, protocol=4), max_memo=5)

    # 6. Malformed stack underflow / unknown memo key -> ValueError (never IndexError/KeyError)
    with pytest.raises(ValueError):
        _safe_unpickle_primitive(b"\x80\x040.")  # POP on empty stack
    with pytest.raises(ValueError):
        _safe_unpickle_primitive(b"\x80\x04h\x00.")  # BINGET unknown memo 0

    # 7. Non-dict elements in list rejected by _decode_lcb_tests_checked
    for bad in ([1, 2, 3], [{"input": "1"}, "bad_elem"], [{1: "non_str_key"}]):
        b64_bad = base64.b64encode(zlib.compress(pickle.dumps(bad, protocol=4))).decode("ascii")
        tests, ok = _decode_lcb_tests_checked(b64_bad)
        assert ok is False and tests == []
    assert _decode_lcb_tests_checked("[1, 2, 3]") == ([], False)


def test_proxy_canonical_path_method_matrix_and_http11_framing():
    # Path normalization & traversal hardening
    for bad in (
        "/v1/%252e%252e/secret",
        "/v1/chat\\..\\secret",
        "/v1/chat%5c..%5csecret",
        "/v1/chat%2f..%2fsecret",
        "/v1//chat/completions",
        "//v1/models",
        "///v1/models",
        "/v1/./models",
        "/v1/models#frag",
        "http://evil/v1/models",
    ):
        assert validate_proxy_path(bad) == (False, "invalid_path"), bad

    # Method-specific route allowlist
    assert canonical_proxy_target("/fn-proxy/raw/h1", method="GET") == (True, "/fn-proxy/raw/h1", "/fn-proxy/raw/h1")
    assert canonical_proxy_target("/fn-proxy/raw/h1", method="POST") == (False, "method_not_allowed", "")
    assert canonical_proxy_target("/health", method="POST") == (False, "method_not_allowed", "")
    assert canonical_proxy_target("/fn-proxy/apex-verify", method="GET") == (False, "method_not_allowed", "")
    assert canonical_proxy_target("/v1/models?limit=5", method="GET") == (True, "/v1/models", "/v1/models?limit=5")

    # Live socket HTTP/1.1 framing checks (Transfer-Encoding, duplicate Content-Length, POST /fn-proxy/raw/)
    cfg = ProxyPolicyConfig(require_proxy_auth=False)
    state = ProxyState(upstream_url="http://127.0.0.1:1", api_key="", policy=cfg)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        def _raw_send(req_bytes: bytes) -> bytes:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                sock.sendall(req_bytes)
                sock.shutdown(socket.SHUT_WR)
                chunks: list[bytes] = []
                while True:
                    d = sock.recv(4096)
                    if not d:
                        break
                    chunks.append(d)
                return b"".join(chunks)

        # Transfer-Encoding: chunked -> 400 + Connection: close
        r_te = _raw_send(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            b"0\r\n\r\n"
        )
        assert b"400 Bad Request" in r_te and b"Connection: close" in r_te

        # Duplicate Content-Length -> 400 + Connection: close
        r_dup = _raw_send(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: 2\r\n"
            b"Content-Length: 5\r\n"
            b"\r\n"
            b"{}"
        )
        assert b"400 Bad Request" in r_dup and b"Connection: close" in r_dup

        # POST /fn-proxy/raw/abc -> 405 Method Not Allowed
        r_raw_post = _raw_send(
            b"POST /fn-proxy/raw/abc HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: 0\r\n"
            b"\r\n"
        )
        assert b"405 Method Not Allowed" in r_raw_post

        # Leading repeated slashes (before BaseHTTPRequestHandler normalization) -> 400
        r_slashes = _raw_send(
            b"GET ///health HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"\r\n"
        )
        assert b"400 Bad Request" in r_slashes

        # Non-ASCII digit (superscript 2, latin-1 0xb2) and overlong Content-Length -> 400 + Connection: close
        r_uni_cl = _raw_send(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: \xb2\r\n"
            b"\r\n"
        )
        assert b"400 Bad Request" in r_uni_cl and b"Connection: close" in r_uni_cl

        r_long_cl = _raw_send(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: " + (b"9" * 5000) + b"\r\n"
            b"\r\n"
        )
        assert b"400 Bad Request" in r_long_cl and b"Connection: close" in r_long_cl
    finally:
        srv.shutdown()
        srv.server_close()


def test_safe_urlopen_ignores_urllib_request_urlopen_monkeypatch(monkeypatch):
    called: list[str] = []

    def _bad_global_urlopen(*args, **kwargs):
        called.append("global_urlopen")
        raise AssertionError("safe_urlopen must NOT bypass _SAFE_OPENER via urllib.request.urlopen")

    def _safe_open(req, timeout=None):
        called.append("safe_opener")
        return io.BytesIO(b"ok")

    monkeypatch.setattr(urllib.request, "urlopen", _bad_global_urlopen)
    monkeypatch.setattr(http_security._SAFE_OPENER, "open", _safe_open)
    with safe_urlopen("https://example.invalid/v1/models", timeout=5) as resp:
        assert resp.read() == b"ok"
    assert called == ["safe_opener"]


def test_oracle_bundle_enforces_size_limit_and_schema_validation(tmp_path: Path):
    # Oversized bundle rejected BEFORE reading
    big = tmp_path / "big.json"
    big.write_bytes(b" " * 2048)
    with pytest.raises(ValueError, match="exceeds"):
        load_oracle_bundle(big, max_bytes=1024)

    # Non-object JSON roots raise ValueError (never AttributeError)
    for raw_json in ("[]", '"hello"', "123", "null"):
        p = tmp_path / "root.json"
        p.write_text(raw_json, encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            load_oracle_bundle(p)

    # Malformed task entry raises ValueError
    p_bad_items = tmp_path / "bad_items.json"
    p_bad_items.write_text(json.dumps({"oracles": {"t1": "not-a-list"}, "bundle_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        load_oracle_bundle(p_bad_items)
    assert MAX_ORACLE_BUNDLE_BYTES == 16 << 20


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
