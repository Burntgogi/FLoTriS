"""`v0.2.0-beta.1` release-hardening regression tests (P0 / P1 findings of the 3-way red-team review).

Covers:
  * P0-1  APEX HTTP endpoints: disabled by default, Bearer auth, `application/json` only, browser
          `Origin` rejected, no shell / shell-metacharacter rejection, strict environment allowlist.
  * P0-2  Fail-closed unified-diff application (deletions, renames, copies, mode changes, binary,
          non-UTF-8) and byte-exact `--apply` (CRLF preserved).
  * P0-3  Packaging metadata (version, core dependencies).
  * P0-4  Internal design docs removed; relative links in the public docs resolve.
  * P1-1  `flotris-apex` exits non-zero when no candidate passes the public tests.
  * P1-2  3-way differential tie-break evaluates EVERY tied candidate (repo_apex, apex_engine,
          cross_verify_plugin).
  * P1-3  Proxy answers 502 / 504 when the upstream is down / slow; no forced
          `PYTEST_DISABLE_PLUGIN_AUTOLOAD`; unknown model ids default to `openai_generic`.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

import fn_adapter
from fn_adapter import proxy_server
from fn_adapter import repo_apex as ra
from fn_adapter.apex_engine import ApexConfig, CandidateRunResult, run_apex_task
from fn_adapter.backend_capabilities import classify_model_family, infer_backend_capabilities
from fn_adapter.bench_realistic import PUBLIC, RealisticTask
from fn_adapter.cross_verify_plugin import (
    CandidatePatch,
    PartialCheckpoint,
    TestOutcome,
    select_best_candidate_apex,
)
from fn_adapter.proxy import ProxyPolicyConfig, apply_backend_sanitization, apply_request_policy
from fn_adapter.proxy_server import APEX_HTTP_DISABLED_ERROR, ProxyState, make_handler
from fn_adapter.repo_apex import RepoCandidate, apply_edits_to_repo, run_repo_test_command, verify_repo_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKEN = "unit-test-apex-token-0123456789abcdef"
SECRET_VARS = ("STRATA_API_KEY", "FLOTRIS_APEX_TOKEN", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY", "GH_TOKEN")


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------

def _py_cmd_str(*args: str) -> str:
    """A `test_cmd` STRING that runs the current interpreter (quoted for the platform's shlex mode)."""
    exe = f'"{sys.executable}"' if os.name == "nt" else shlex.quote(sys.executable)
    return " ".join([exe, *args])


def _make_repo(tmp_path: Path, *, git: bool = True) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    # Exact LF bytes on every OS (Path.write_text would translate to CRLF on Windows).
    (repo / "src" / "mathops.py").write_bytes(b"def clamp(x, lo, hi):\n    return x\n")
    (repo / "tests" / "test_mathops.py").write_bytes(
        b"from mathops import clamp\n\ndef test_mid():\n    assert clamp(5, 0, 10) == 5\n"
    )
    (repo / "keep.txt").write_bytes(b"keep me\n")
    (repo / "config.txt").write_bytes(b"mode=broken\n")
    if git:
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


@contextlib.contextmanager
def _serve(state: ProxyState):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def _post(port: int, path: str, body: bytes, headers: dict[str, str], *, timeout: float = 60.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        return e.code, (json.loads(raw) if raw else {})


def _get(port: int, path: str, *, timeout: float = 30.0):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        return e.code, (json.loads(raw) if raw else {})


def _auth_headers(token: str = TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def _enabled_state(token: str = TOKEN) -> ProxyState:
    return ProxyState("http://127.0.0.1:9", "", ProxyPolicyConfig(enable_apex_http=True, apex_auth_token=token))


def _repo_payload(repo: Path, **over) -> dict:
    payload = {
        "repo_dir": str(repo),
        "issue": "clamp(x, lo, hi) must clamp x into [lo, hi].",
        "test_cmd": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        "candidates": [
            {"name": "A", "edits": {"src/mathops.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"}},
        ],
        "generated_test_source": "from mathops import clamp\ndef test_hi():\n    assert clamp(15, 0, 10) == 10\n",
        "enable_differential": False,
        "enable_cegis": False,
    }
    payload.update(over)
    return payload


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------------------------------
# P0-1 · APEX HTTP endpoints
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["/fn-proxy/apex-verify", "/fn-proxy/apex-repo-verify", "/fn-proxy/apex-repo-verify?x=1"])
def test_apex_http_disabled_by_default_returns_403(tmp_path: Path, path: str):
    state = ProxyState("http://127.0.0.1:9", "", ProxyPolicyConfig())
    assert state.policy.enable_apex_http is False and state.apex_auth_token == ""
    body = json.dumps(_repo_payload(_make_repo(tmp_path, git=False))).encode("utf-8")
    with _serve(state) as port:
        code, resp = _post(port, path, body, _auth_headers())
    assert code == 403
    assert resp == {"error": APEX_HTTP_DISABLED_ERROR}
    assert state.stats["apex_verify_calls"] == 0


@pytest.mark.parametrize("path", ["/fn-proxy/apex-verify", "/fn-proxy/apex-repo-verify"])
@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "application/json"},  # no Authorization header
        {"Content-Type": "application/json", "Authorization": "Bearer wrong-token"},
        {"Content-Type": "application/json", "Authorization": f"Basic {TOKEN}"},
        {"Content-Type": "application/json", "Authorization": "Bearer "},
        {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}x"},
    ],
)
def test_apex_http_enabled_requires_valid_bearer_token(tmp_path: Path, path: str, headers: dict):
    state = _enabled_state()
    with _serve(state) as port:
        code, resp = _post(port, path, b"{}", headers)
    assert code == 401
    assert "token" in resp["error"]
    assert state.stats["apex_verify_calls"] == 0


def test_apex_http_enabled_without_configured_token_generates_random_token():
    state = ProxyState("http://127.0.0.1:9", "", ProxyPolicyConfig(enable_apex_http=True))
    assert state.apex_auth_token_generated is True
    assert len(state.apex_auth_token) >= 40  # secrets.token_urlsafe(32)
    other = ProxyState("http://127.0.0.1:9", "", ProxyPolicyConfig(enable_apex_http=True))
    assert other.apex_auth_token != state.apex_auth_token
    assert "apex_auth_token" not in repr(ProxyPolicyConfig(enable_apex_http=True, apex_auth_token="s3cret"))
    with _serve(state) as port:
        # Unauthenticated access is impossible even though no token was configured.
        assert _post(port, "/fn-proxy/apex-repo-verify", b"{}", {"Content-Type": "application/json"})[0] == 401
        # The generated token is accepted (auth passes, then the empty payload is a 400).
        code, resp = _post(port, "/fn-proxy/apex-repo-verify", b"{}", _auth_headers(state.apex_auth_token))
    assert code == 400 and "repo_dir" in resp["error"]
    configured = _enabled_state("from-env-token")
    assert configured.apex_auth_token == "from-env-token" and configured.apex_auth_token_generated is False


@pytest.mark.parametrize("ctype", ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", ""])
def test_apex_http_rejects_non_json_content_type_with_415(ctype: str):
    state = _enabled_state()
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if ctype:
        headers["Content-Type"] = ctype
    with _serve(state) as port:
        code, resp = _post(port, "/fn-proxy/apex-repo-verify", b'{"repo_dir": "x"}', headers)
    assert code == 415 and "application/json" in resp["error"]


def test_apex_http_accepts_json_content_type_with_charset(tmp_path: Path):
    state = _enabled_state()
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "Application/JSON; charset=utf-8"}
    with _serve(state) as port:
        code, _ = _post(port, "/fn-proxy/apex-repo-verify", b"{}", headers)
    assert code == 400  # passed the gate; rejected only for the empty payload


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://127.0.0.1:18091"])
def test_apex_http_rejects_browser_origin_even_with_valid_token(origin: str):
    state = _enabled_state()
    with _serve(state) as port:
        code, resp = _post(port, "/fn-proxy/apex-repo-verify", b"{}", {**_auth_headers(), "Origin": origin})
    assert code == 403 and "cross-origin" in resp["error"]


@pytest.mark.parametrize(
    "test_cmd",
    [
        "pytest -q && echo pwned",
        "pytest -q || echo pwned",
        "pytest -q; echo pwned",
        "pytest -q | tee out.txt",
        "pytest -q & calc",
        "pytest -q > out.txt",
        "pytest -q < in.txt",
        "echo `id`",
        "echo $(id)",
        "pytest -q\necho pwned",
        "pytest -q\r\necho pwned",
    ],
)
def test_apex_http_shell_injection_in_test_cmd_returns_400(tmp_path: Path, test_cmd: str):
    repo = _make_repo(tmp_path, git=False)
    marker = tmp_path / "pwned.txt"
    state = _enabled_state()
    body = json.dumps(_repo_payload(repo, test_cmd=test_cmd.replace("pwned", str(marker)))).encode("utf-8")
    with _serve(state) as port:
        code, resp = _post(port, "/fn-proxy/apex-repo-verify", body, _auth_headers())
    assert code == 400 and "metacharacter" in resp["error"]
    assert not marker.exists()


def test_apex_http_rejects_non_string_test_cmd(tmp_path: Path):
    state = _enabled_state()
    body = json.dumps(_repo_payload(_make_repo(tmp_path, git=False), test_cmd={"cmd": "pytest"})).encode("utf-8")
    with _serve(state) as port:
        code, resp = _post(port, "/fn-proxy/apex-repo-verify", body, _auth_headers())
    assert code == 400 and "test_cmd" in resp["error"]


def test_apex_http_valid_authenticated_json_request_succeeds(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    state = _enabled_state()
    body = json.dumps(_repo_payload(repo)).encode("utf-8")
    with _serve(state) as port:
        code, resp = _post(port, "/fn-proxy/apex-repo-verify", body, _auth_headers(), timeout=120)
    assert code == 200, resp
    assert resp["chosen_name"] == "A" and resp["chosen_public_ok"] is True
    assert state.stats["apex_verify_calls"] == 1
    # Read-only on the live repository.
    assert (repo / "src" / "mathops.py").read_text(encoding="utf-8") == "def clamp(x, lo, hi):\n    return x\n"


def test_apex_http_token_is_never_forwarded_to_upstream(tmp_path: Path, monkeypatch):
    """The APEX Bearer token authenticates the proxy only; upstream calls use `--api-key-env`."""
    import fn_adapter.cross_verify_plugin as cvp

    seen: list[str] = []

    def _fake_post(*, base_url, api_key, body, **_kw):
        seen.append(api_key)
        return "```python\ndef test_x():\n    assert True\n```"

    monkeypatch.setattr(cvp, "_post_chat_completion", _fake_post)
    monkeypatch.setattr(ra, "_post_chat_completion", _fake_post)
    repo = _make_repo(tmp_path, git=False)
    state = ProxyState("http://127.0.0.1:9", "upstream-key", ProxyPolicyConfig(enable_apex_http=True, apex_auth_token=TOKEN))
    payload = _repo_payload(repo)
    payload.pop("generated_test_source")
    with _serve(state) as port:
        code, _ = _post(port, "/fn-proxy/apex-repo-verify", json.dumps(payload).encode("utf-8"), _auth_headers(), timeout=120)
    assert code == 200 and seen and set(seen) == {"upstream-key"}


def test_proxy_cli_prints_generated_token_only_to_stderr():
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if k != "FLOTRIS_APEX_TOKEN"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "fn_adapter.proxy_server", "--port", str(port), "--upstream", "http://127.0.0.1:9",
         "--enable-apex-http"],
        cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        line = ""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            line = proc.stderr.readline()
            if "APEX" in line:
                break
        m = re.search(r"Bearer token: (\S+)", line)
        assert m, line
        token = m.group(1)
        # Server is up and accepts exactly that token.
        for _ in range(50):
            try:
                code, _ = _post(port, "/fn-proxy/apex-repo-verify", b"{}", _auth_headers(token), timeout=5)
                break
            except OSError:
                time.sleep(0.1)
        assert code == 400
        assert _post(port, "/fn-proxy/apex-repo-verify", b"{}", _auth_headers("nope"), timeout=5)[0] == 401
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=30)
    assert token not in out  # never on stdout


# --------------------------------------------------------------------------------------------------
# P0-1d/e · test command execution: no shell, metacharacters rejected, environment allowlist
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad", ["pytest -q && echo pwned", "a || b", "a; b", "a | b", "a & b", "a > f", "a < f", "echo `id`",
            "echo $(id)", "a\nb", "a\rb", "", "   "],
)
def test_parse_test_command_rejects_metacharacters_and_empty(bad: str):
    with pytest.raises(ValueError):
        ra.parse_test_command(bad)


def test_parse_test_command_splits_strings_and_keeps_argv_lists_literal():
    assert ra.parse_test_command("pytest -q") == ["pytest", "-q"]
    assert ra.parse_test_command("npm test") == ["npm", "test"]
    assert ra.parse_test_command('pytest -k "a and b"') == ["pytest", "-k", "a and b"]
    # A list is already argv: `;` inside one element is a literal Python argument, not a shell separator.
    argv = [sys.executable, "-c", "import sys; sys.exit(0)"]
    assert ra.parse_test_command(argv) == argv
    with pytest.raises(ValueError):
        ra.parse_test_command(["python", "-c", "x\x00"])
    with pytest.raises(ValueError):
        ra.parse_test_command([])


def test_verify_repo_candidates_rejects_injection_before_running_anything(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    marker = tmp_path / "pwned.txt"
    with pytest.raises(ValueError, match="metacharacter"):
        verify_repo_candidates(repo, "x", [RepoCandidate("A", edits={"src/mathops.py": "x = 1\n"})],
                               test_cmd=f"pytest -q && echo hi > {marker}")
    assert not marker.exists()


def test_run_repo_test_command_never_uses_shell(tmp_path: Path, monkeypatch):
    calls: list[tuple] = []
    real_run = subprocess.run

    def _spy(args, **kw):
        calls.append((args, kw))
        return real_run(args, **kw)

    monkeypatch.setattr(ra.subprocess, "run", _spy)
    res = run_repo_test_command(tmp_path, _py_cmd_str("-c", "print(42)") if os.name != "nt" else
                                f'"{sys.executable}" -c "print(42)"')
    assert res.ok and "42" in res.output
    assert calls and isinstance(calls[0][0], list) and calls[0][1].get("shell") is False
    assert all(kw.get("shell") is not True for _, kw in calls)


def test_run_repo_test_command_env_allowlist_hides_secrets(tmp_path: Path, monkeypatch):
    for k in SECRET_VARS:
        monkeypatch.setenv(k, f"secret-value-{k}")
    monkeypatch.setenv("MY_PRIVATE_DB_PASSWORD", "hunter2")
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
    (tmp_path / "check_env.py").write_text(
        "import json, os\nprint('ENV=' + json.dumps(sorted(os.environ)))\n", encoding="utf-8"
    )
    for cmd in (_py_cmd_str("check_env.py"), [sys.executable, "check_env.py"]):
        res = run_repo_test_command(tmp_path, cmd)
        assert res.ok, res.output
        env_keys = {k.upper() for k in json.loads(res.output.split("ENV=", 1)[1].splitlines()[0])}
        leaked = {k for k in SECRET_VARS if k in env_keys} | ({"MY_PRIVATE_DB_PASSWORD"} & env_keys)
        assert not leaked, f"secrets leaked into test_cmd: {leaked}"
        assert "secret-value" not in res.output and "hunter2" not in res.output
        assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD" not in env_keys
        assert "PATH" in env_keys and "PYTHONPATH" in env_keys and "PYTHONUTF8" in env_keys
    env = ra.build_test_env(tmp_path)
    assert {k.upper() for k in env} <= set(ra.TEST_ENV_ALLOWLIST) | {"PYTHONUTF8"}
    assert str(tmp_path) in env["PYTHONPATH"].split(os.pathsep)


def test_run_repo_test_command_keeps_repo_pytest_plugins_enabled(tmp_path: Path, monkeypatch):
    """A repository whose `addopts` need a plugin must not fail with exit 4 (plugin autoload forced off)."""
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
    (tmp_path / "check_plugins.py").write_text(
        "import os, sys\nsys.exit(3 if os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD') else 0)\n", encoding="utf-8"
    )
    res = run_repo_test_command(tmp_path, [sys.executable, "check_plugins.py"])
    assert res.ok and res.exit_code == 0


def _install_fake_tool(bin_dir: Path, name: str, banner: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        (bin_dir / f"{name}.cmd").write_text(f"@echo off\r\necho {banner} %*\r\nexit /b 0\r\n", encoding="utf-8")
    else:
        p = bin_dir / name
        p.write_text(f'#!/bin/sh\necho {banner} "$@"\nexit 0\n', encoding="utf-8")
        p.chmod(0o755)


@pytest.mark.parametrize(("cmd", "tool", "banner"), [("npm test", "npm", "FAKE-NPM"), ("pytest -q", "pytest", "FAKE-PYTEST")])
def test_npm_and_pytest_string_commands_run_with_shell_false(tmp_path: Path, monkeypatch, cmd, tool, banner):
    """`npm test` -> `npm.cmd` (Windows) and `pytest -q` resolve through PATH and run without a shell."""
    bin_dir = tmp_path / "fakebin"
    _install_fake_tool(bin_dir, tool, banner)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    argv = ra.resolve_test_argv(ra.parse_test_command(cmd), ra.build_test_env(tmp_path))
    assert Path(argv[0]).parent == bin_dir
    if os.name == "nt":
        assert argv[0].lower().endswith(".cmd")
    work = tmp_path / "work"
    work.mkdir()
    res = run_repo_test_command(work, cmd)
    assert res.ok, res.output
    assert banner in res.output and cmd.split()[1] in res.output


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe batch-shim argument re-parsing is Windows-specific")
def test_windows_batch_shim_arguments_with_cmd_metacharacters_are_rejected(tmp_path: Path, monkeypatch):
    bin_dir = tmp_path / "fakebin"
    _install_fake_tool(bin_dir, "npm", "FAKE-NPM")
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    for arg in ("a&calc", "a|b", "%PATH%", "a^b", '"x', "!x!"):
        with pytest.raises(ValueError):
            run_repo_test_command(tmp_path, ["npm", "test", arg])


# --------------------------------------------------------------------------------------------------
# P0-2 · fail-closed diffs and byte-exact apply
# --------------------------------------------------------------------------------------------------

_DIFF_DELETE = (
    "diff --git a/keep.txt b/keep.txt\n"
    "deleted file mode 100644\n"
    "--- a/keep.txt\n"
    "+++ /dev/null\n"
    "@@ -1 +0,0 @@\n"
    "-keep me\n"
)
_DIFF_RENAME = (
    "diff --git a/keep.txt b/kept.txt\n"
    "similarity index 100%\n"
    "rename from keep.txt\n"
    "rename to kept.txt\n"
)
_DIFF_COPY = (
    "diff --git a/keep.txt b/copy.txt\n"
    "similarity index 100%\n"
    "copy from keep.txt\n"
    "copy to copy.txt\n"
)
_DIFF_MODE = (
    "diff --git a/keep.txt b/keep.txt\n"
    "old mode 100644\n"
    "new mode 100755\n"
)
_DIFF_BINARY = (
    "diff --git a/logo.png b/logo.png\n"
    "new file mode 100644\n"
    "index 0000000..1111111\n"
    "Binary files /dev/null and b/logo.png differ\n"
)
_DIFF_GIT_BINARY = (
    "diff --git a/logo.png b/logo.png\n"
    "new file mode 100644\n"
    "index 0000000..1111111\n"
    "GIT binary patch\n"
    "literal 4\n"
    "LcmZQzWMT#Y01f~L\n"
    "\n"
    "literal 0\n"
    "HcmV?d00001\n"
)
_DIFF_DELETE_NO_HEADER = (
    "--- a/keep.txt\n"
    "+++ /dev/null\n"
    "@@ -1 +0,0 @@\n"
    "-keep me\n"
)
_DIFF_OK = (
    "diff --git a/src/mathops.py b/src/mathops.py\n"
    "--- a/src/mathops.py\n"
    "+++ b/src/mathops.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def clamp(x, lo, hi):\n"
    "-    return x\n"
    "+    return max(lo, min(hi, x))\n"
)


@pytest.mark.parametrize(
    ("diff", "what"),
    [
        (_DIFF_DELETE, "deletion"),
        (_DIFF_DELETE_NO_HEADER, "deletion"),
        (_DIFF_RENAME, "rename"),
        (_DIFF_COPY, "cop"),
        (_DIFF_MODE, "mode change"),
        (_DIFF_BINARY, "binary"),
        (_DIFF_GIT_BINARY, "binary"),
        (_DIFF_OK.replace("max(lo", "max(\x00lo"), "NUL"),
    ],
)
def test_unsupported_diffs_fail_closed(tmp_path: Path, diff: str, what: str):
    repo = _make_repo(tmp_path)
    before = {p.relative_to(repo).as_posix(): p.read_bytes() for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}
    assert what in (ra.unsupported_diff_reason(diff) or "")
    res = verify_repo_candidates(
        repo, "x", [RepoCandidate("bad", unified_diff=diff)], test_cmd=[sys.executable, "-c", "pass"],
    )
    assert res.chosen_public_ok is False and res.reason == "no_public_ok_candidate"
    assert "unsupported patch" in res.public_results["bad"]["error"]
    assert res.chosen_edits == {}
    after = {p.relative_to(repo).as_posix(): p.read_bytes() for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}
    assert after == before


def test_deletion_detected_after_git_apply_even_without_header(tmp_path: Path, monkeypatch):
    """Defence in depth: a file that disappears after `git apply` is a deletion even if no header said so."""
    repo = _make_repo(tmp_path, git=False)
    monkeypatch.setattr(ra, "unsupported_diff_reason", lambda _d: None)
    ok, err, touched = ra._apply_unified_diff_in_dir(repo, _DIFF_DELETE)
    assert ok is False and "deletion" in err and touched == {}


def test_strict_utf8_decode_rejects_binary_and_non_utf8():
    assert ra._decode_text_strict("a.txt", "héllo\r\n".encode("utf-8")) == "héllo\r\n"
    with pytest.raises(ValueError, match="non-UTF-8"):
        ra._decode_text_strict("a.txt", b"caf\xe9\n")
    with pytest.raises(ValueError, match="NUL"):
        ra._decode_text_strict("a.bin", b"\x89PNG\x00\x00")


def test_supported_diff_and_new_file_are_applied(tmp_path: Path):
    repo = _make_repo(tmp_path)
    new_file = (
        "diff --git a/src/extra.py b/src/extra.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/src/extra.py\n"
        "@@ -0,0 +1 @@\n"
        "+X = 1\n"
    )
    assert ra.unsupported_diff_reason(_DIFF_OK + new_file) is None
    res = verify_repo_candidates(
        repo, "x", [RepoCandidate("ok", unified_diff=_DIFF_OK + new_file)], test_cmd=[sys.executable, "-c", "pass"],
        generated_test_source="def test_a():\n    assert True\n",
        py_test_runner=lambda _r, _e, nm, src: TestOutcome(nm, True, "", src), enable_cegis=False,
    )
    assert res.chosen_public_ok is True
    assert res.chosen_edits == {
        "src/mathops.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n",
        "src/extra.py": "X = 1\n",
    }
    assert not list(repo.rglob("*.patch"))


def test_crlf_line_endings_preserved_through_verify_and_apply(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    (repo / "src" / "crlf.py").write_bytes(b"A = 1\r\nB = 2\r\n")
    (repo / "src" / "lf.py").write_bytes(b"C = 3\n")
    seen_bytes: dict[str, bytes] = {}

    def _runner(rdir, edits, nm, src):
        seen_bytes.update({k: v.encode("utf-8") for k, v in edits.items()})
        return TestOutcome(nm, True, "", src)

    res = verify_repo_candidates(
        repo, "x",
        [RepoCandidate("A", edits={"src/crlf.py": "A = 10\nB = 2\n", "src/lf.py": "C = 30\n"})],
        test_cmd=[sys.executable, "-c", "pass"],
        generated_test_source="def test_a():\n    assert True\n",
        py_test_runner=_runner, enable_cegis=False,
    )
    assert res.chosen_public_ok
    assert res.chosen_edits["src/crlf.py"] == "A = 10\r\nB = 2\r\n"  # CRLF kept, not silently converted
    assert res.chosen_edits["src/lf.py"] == "C = 30\n"
    assert seen_bytes["src/crlf.py"] == b"A = 10\r\nB = 2\r\n"  # generated tests saw the same bytes
    written = apply_edits_to_repo(repo, res.chosen_edits)
    assert sorted(written) == ["src/crlf.py", "src/lf.py"]
    assert (repo / "src" / "crlf.py").read_bytes() == b"A = 10\r\nB = 2\r\n"
    assert (repo / "src" / "lf.py").read_bytes() == b"C = 30\n"


def test_lf_unified_diff_applies_to_crlf_checkout_and_keeps_crlf(tmp_path: Path):
    """An LF patch (usual LLM / `git diff` output) against a CRLF working tree (typical Windows checkout)
    must apply regardless of the host's `core.autocrlf`, and the patched file must stay CRLF."""
    repo = _make_repo(tmp_path, git=False)
    (repo / "src" / "mathops.py").write_bytes(b"def clamp(x, lo, hi):\r\n    return x\r\n")
    (repo / "src" / "other.py").write_bytes(b"Y = 1\r\n")
    ok, err, touched = ra._apply_unified_diff_in_dir(repo, _DIFF_OK)
    assert ok is True, err
    assert touched == {"src/mathops.py": "def clamp(x, lo, hi):\r\n    return max(lo, min(hi, x))\r\n"}
    assert (repo / "src" / "mathops.py").read_bytes() == b"def clamp(x, lo, hi):\r\n    return max(lo, min(hi, x))\r\n"
    assert (repo / "src" / "other.py").read_bytes() == b"Y = 1\r\n"


def test_lf_unified_diff_failure_on_crlf_checkout_restores_bytes(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    original = b"def clamp(x, lo, hi):\r\n    return x + 0\r\n"
    (repo / "src" / "mathops.py").write_bytes(original)
    ok, err, touched = ra._apply_unified_diff_in_dir(repo, _DIFF_OK)  # context does not match
    assert ok is False and touched == {}
    assert (repo / "src" / "mathops.py").read_bytes() == original


def test_preserve_line_endings_rules():
    assert ra.preserve_line_endings(b"a\r\nb\r\n", "x\ny\n") == "x\r\ny\r\n"
    assert ra.preserve_line_endings(b"a\nb\n", "x\ny\n") == "x\ny\n"
    assert ra.preserve_line_endings(None, "x\ny\n") == "x\ny\n"
    assert ra.preserve_line_endings(b"a\r\nb\r\n", "x\r\ny\r\n") == "x\r\ny\r\n"  # already exact


def test_apply_edits_to_repo_validates_everything_before_writing(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    with pytest.raises(ValueError):
        apply_edits_to_repo(repo, {"src/mathops.py": "ok = 1\n", "../escape.py": "x"})
    assert (repo / "src" / "mathops.py").read_text(encoding="utf-8") == "def clamp(x, lo, hi):\n    return x\n"
    with pytest.raises(ValueError):
        apply_edits_to_repo(repo, {"src/bin.dat": "a\x00b"})


# --------------------------------------------------------------------------------------------------
# P1-1 · CLI exit codes (and --apply refusal)
# --------------------------------------------------------------------------------------------------

def _run_cli(repo: Path, tmp_path: Path, cands: list[dict], *extra: str) -> subprocess.CompletedProcess:
    cj = tmp_path / "cands.json"
    cj.write_text(json.dumps(cands), encoding="utf-8")
    # Candidates only touch `config.txt` (no language adapter -> strict public-pass dominance, no LLM).
    (repo / "check.py").write_text(
        "import sys\nsys.exit(0 if open('config.txt').read().strip() == 'mode=ok' else 1)\n", encoding="utf-8"
    )
    return subprocess.run(
        [sys.executable, "-m", "fn_adapter.repo_apex", "--repo", str(repo), "--issue", "fix clamp",
         "--test-cmd", _py_cmd_str("check.py"), "--candidates-json", str(cj), "--no-differential", "--no-cegis",
         "--out", str(tmp_path / "out.json"), *extra],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=180,
    )


def test_cli_exits_nonzero_when_no_candidate_passes_public_tests(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    orig = (repo / "config.txt").read_bytes()
    proc = _run_cli(repo, tmp_path, [{"name": "bad", "edits": {"config.txt": "mode=nope\n"}}], "--apply")
    assert proc.returncode == 1, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["chosen_public_ok"] is False and summary["applied_files"] == []
    assert "apply refused" in summary["apply_error"]
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["chosen_public_ok"] is False
    assert (repo / "config.txt").read_bytes() == orig


def test_cli_exits_nonzero_on_unsupported_patch(tmp_path: Path):
    repo = _make_repo(tmp_path)
    proc = _run_cli(repo, tmp_path, [{"name": "del", "unified_diff": _DIFF_DELETE}], "--apply")
    assert proc.returncode == 1
    assert (repo / "keep.txt").exists()
    assert "unsupported patch" in json.loads(proc.stdout)["public_results"]["del"]["error"]


def test_cli_exits_zero_and_applies_verified_candidate(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    proc = _run_cli(repo, tmp_path, [{"name": "bad", "edits": {"config.txt": "mode=nope\n"}},
                                     {"name": "good", "edits": {"config.txt": "mode=ok\n"}}], "--apply")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["chosen_name"] == "good" and summary["applied_files"] == ["config.txt"]
    assert (repo / "config.txt").read_bytes() == b"mode=ok\n"


# --------------------------------------------------------------------------------------------------
# P1-2 · 3-way differential tie: every tied candidate is evaluated
# --------------------------------------------------------------------------------------------------

def test_repo_apex_three_way_tie_third_candidate_wins_differential(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    cands = [
        RepoCandidate("A", edits={"src/mathops.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))  # A\n"}),
        RepoCandidate("B", edits={"src/mathops.py": "def clamp(x, lo, hi):\n    return min(hi, max(lo, x))  # B\n"}),
        RepoCandidate("C", edits={"src/mathops.py": "def clamp(x, lo, hi):\n    return sorted((lo, x, hi))[1]  # C\n"}),
    ]
    diff_calls: list[tuple[str, str]] = []

    def _diff_gen(e1, e2):
        diff_calls.append((e1["src/mathops.py"][-2:], e2["src/mathops.py"][-2:]))
        return "def test_diff_only_c():\n    assert True\n"  # identical test from both pairs -> de-duplicated

    def _runner(rdir, edits, nm, src):
        ok = ("diff_only_c" not in nm) or ("# C" in edits["src/mathops.py"])
        return TestOutcome(nm, ok, "" if ok else "AssertionError: differs", src)

    res = verify_repo_candidates(
        repo, "clamp", cands, test_cmd=[sys.executable, "-c", "pass"],
        generated_test_source="def test_a():\n    assert True\ndef test_b():\n    assert True\n",
        diff_gen_fn=_diff_gen, py_test_runner=_runner, enable_cegis=False, max_workers=1,
    )
    assert len(diff_calls) == 2  # tied[0] vs tied[1] and tied[0] vs tied[2]; capped at 2 LLM calls
    assert diff_calls == [("A\n", "B\n"), ("A\n", "C\n")]
    assert res.differential["triggered"] is True
    assert res.differential["pairs"] == [["A", "B"], ["A", "C"]]
    assert res.differential["valid"] == 1
    assert res.differential["scores"] == {"A": 0, "B": 0, "C": 1}
    assert res.chosen_name == "C" and res.chosen_index == 2
    assert res.scores_by_name == {"A": 2, "B": 2, "C": 3}
    assert res.total_generated_tests == 3 and res.valid_tests == 3


def test_repo_apex_four_way_tie_caps_llm_calls_and_scores_all(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    cands = [RepoCandidate(n, edits={"src/mathops.py": f"X = '{n}'\n"}) for n in "ABCD"]
    calls = []

    def _diff_gen(e1, e2):
        calls.append(1)
        return f"def test_d{len(calls)}():\n    assert True\n"

    def _runner(rdir, edits, nm, src):
        ok = "test_d" not in nm or "'D'" in edits["src/mathops.py"]
        return TestOutcome(nm, ok, "" if ok else "AssertionError", src)

    res = verify_repo_candidates(
        repo, "x", cands, test_cmd=[sys.executable, "-c", "pass"],
        generated_test_source="def test_a():\n    assert True\n",
        diff_gen_fn=_diff_gen, py_test_runner=_runner, enable_cegis=False, max_workers=1,
    )
    assert len(calls) == 2
    assert res.differential["scores"] == {"A": 0, "B": 0, "C": 0, "D": 2}
    assert res.chosen_name == "D"


def _toy_task() -> RealisticTask:
    return RealisticTask(
        task_id="toy_tie",
        family="toy",
        prompt="Fix src/calc.py.",
        files={
            "src/calc.py": "def compute(x):\n    return x\n",
            PUBLIC: "from calc import compute\ndef test_pos():\n    assert compute(2) == 2\n",
        },
        hidden_test="",
        reference_edits={},
        public_test_count=1,
        hidden_test_count=1,
    )


def test_apex_engine_three_way_tie_third_candidate_wins_differential():
    task = _toy_task()
    edits = {
        "C_diverse": {"src/calc.py": "def compute(x):\n    return abs(x)  # C\n"},
        "A_base": {"src/calc.py": "def compute(x):\n    return x if x > 0 else -x  # A\n"},
        "B_super": {"src/calc.py": "def compute(x):\n    return (x * x) ** 0.5  # B\n"},
    }

    def _cand(t, **kw):
        nm = kw["name"]
        return CandidateRunResult(CandidatePatch(nm, edits[nm], True), {"name": nm},
                                  PartialCheckpoint(nm, edits[nm], True, 1, 1, ""))

    diff_calls = []

    def _diff(_t, e1, e2):
        diff_calls.append((e1["src/calc.py"][-2:], e2["src/calc.py"][-2:]))
        return "def test_diff_b():\n    pass\n"

    def _runner(fm, nm, src):
        ok = "diff_b" not in nm or "# B" in fm["src/calc.py"]
        return TestOutcome(nm, ok, "" if ok else "AssertionError: differs", src)

    res = run_apex_task(
        task, config=ApexConfig(min_clean_exit_tests=999, max_test_workers=1), run_candidate=_cand,
        gen_spec_tests=lambda _t: "def test_s():\n    pass\n", gen_meta_tests=lambda _t: "def test_m():\n    pass\n",
        gen_diff_tests=_diff, cegis_repair=lambda _t, _c, _f: None,
        public_verifier=lambda _t, _e: True, test_runner=_runner,
        hidden_grader=lambda _t, e: "# B" in e.get("src/calc.py", ""),
    )
    # Anchor order: A_base first, then C_diverse (stage 1), then B_super (stage 2b) -> tied[2] = B_super.
    assert diff_calls == [("A\n", "C\n"), ("A\n", "B\n")]
    assert res["differential"]["differential_scores"] == {"A_base": 0, "C_diverse": 0, "B_super": 1}
    assert res["differential"]["differential_valid"] == 1
    assert res["chosen"] == "B_super" and res["chosen_pass"] is True
    assert res["reason"] == "B_super_strictly_higher_apex_score"
    assert res["spec_scores"] == {"A_base": 2, "C_diverse": 2, "B_super": 3}


def test_cross_verify_three_way_tie_third_candidate_wins_differential():
    task = _toy_task()
    cands = [
        CandidatePatch("A_base", {"src/calc.py": "def compute(x):\n    return x  # A\n"}, True),
        CandidatePatch("B_cd", {"src/calc.py": "def compute(x):\n    return +x  # B\n"}, True),
        CandidatePatch("C_div", {"src/calc.py": "def compute(x):\n    return abs(x)  # C\n"}, True),
    ]
    calls = []

    def _gen(e1, e2):
        calls.append(1)
        return "def test_diff_c():\n    pass\n"

    def _runner(fm, tsrc):
        return "diff_c" not in tsrc or "# C" in fm["src/calc.py"]

    dec, meta = select_best_candidate_apex(task, cands, "def test_t():\n    pass\n",
                                           differential_test_generator=_gen, test_runner=_runner)
    assert len(calls) == 2
    assert meta["differential_scores"] == {"A_base": 0, "B_cd": 0, "C_div": 1}
    assert dec.chosen_name == "C_div" and dec.chosen_index == 2
    assert dec.reason == "C_div_won_differential_tiebreak"


# --------------------------------------------------------------------------------------------------
# P1-3 · upstream down -> 502 / 504; unknown model -> openai_generic
# --------------------------------------------------------------------------------------------------

def test_proxy_returns_502_json_when_upstream_unreachable():
    dead = f"http://127.0.0.1:{_free_port()}"
    state = ProxyState(dead, "", ProxyPolicyConfig())
    body = json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
    with _serve(state) as port:
        code, resp = _post(port, "/v1/chat/completions", body, {"Content-Type": "application/json"}, timeout=30)
        assert code == 502 and resp["error"]["type"] == "upstream_unreachable"
        code, resp = _get(port, "/health")
        assert code == 502 and resp["error"]["code"] == 502
        stream_body = json.dumps({"model": "gpt-4o", "stream": True,
                                  "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
        code, resp = _post(port, "/v1/chat/completions", stream_body, {"Content-Type": "application/json"}, timeout=30)
        assert code == 502 and resp["error"]["type"] == "upstream_unreachable"
        code, _ = _post(port, "/v1/embeddings", b"{}", {"Content-Type": "application/json"}, timeout=30)
        assert code == 502


def test_proxy_returns_504_json_when_upstream_times_out(monkeypatch):
    class _Slow(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            time.sleep(2.0)
            try:
                self.send_response(200)
                self.end_headers()
            except OSError:
                pass

    slow = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    threading.Thread(target=slow.serve_forever, daemon=True).start()
    monkeypatch.setattr(proxy_server, "UPSTREAM_TIMEOUT_S", 0.3)
    try:
        state = ProxyState(f"http://127.0.0.1:{slow.server_address[1]}", "", ProxyPolicyConfig())
        with _serve(state) as port:
            code, resp = _get(port, "/health")
        assert code == 504 and resp["error"]["type"] == "upstream_timeout"
    finally:
        slow.shutdown()
        slow.server_close()


@pytest.mark.parametrize("model", ["qwen-agent", "m", "", "my-company/model-v2", "mixtral-unknown-x", "phi"])
def test_unknown_or_generic_model_ids_default_to_openai_generic(model: str):
    fam, _ = classify_model_family(model)
    caps = infer_backend_capabilities(model)
    assert fam == "openai_generic" and caps.model_family == "openai_generic"
    assert not (caps.supports_loop_passes or caps.supports_super_scale or caps.supports_loop_cd_omega)


@pytest.mark.parametrize(
    "model", ["qwen3.8-flash-next-iq3_s-dual", "Qwen 3.8", "qwen-3.8-fn", "qwen38", "Flash-Next-IQ3", "my-looped-model"],
)
def test_explicit_qwen38_flash_next_looped_names_keep_loop_behaviour(model: str):
    caps = infer_backend_capabilities(model)
    assert caps.model_family == "qwen38_looped" and caps.supports_loop_passes and caps.default_verify_passes == 2


def test_non_looped_names_are_not_looped():
    for model in ("non-looped-model", "unlooped-x", "qwen3-8b"):
        assert classify_model_family(model)[0] != "qwen38_looped", model


def test_proxy_never_injects_loop_fields_for_unknown_model_but_keeps_them_for_qwen38():
    cfg = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=1.0)
    tools = [{"type": "function", "function": {"name": "run_tests", "parameters": {}}}]

    def _req(model):
        return {"model": model, "messages": [{"role": "user", "content": "fix"}], "tools": tools}

    out_unknown, tel = apply_request_policy(_req("qwen-agent"), cfg, headers={"X-FN-Loop-Delegate": "1"})
    assert not {"loop_passes", "super_scale", "loop_cd_omega"} & set(out_unknown)
    assert "loop_passes" in tel.stripped_backend_fields
    out_q38, _ = apply_request_policy(_req("qwen3.8-flash-next"), cfg, headers={"X-FN-Loop-Delegate": "1"})
    assert out_q38["loop_passes"] == 2 and "super_scale" in out_q38
    # A looped server behind an alias: explicit `--backend-family qwen38_looped` restores loop fields.
    forced = ProxyPolicyConfig(enable_adaptive_superloop=True, backend_family="qwen38_looped")
    out_forced, _ = apply_request_policy(_req("qwen-agent"), forced, headers={"X-FN-Loop-Delegate": "1"})
    assert out_forced["loop_passes"] == 2
    # Plain passthrough of client-supplied loop fields to an unknown backend is sanitised too.
    san, gone = apply_backend_sanitization({"model": "llama-local", "loop_passes": 3, "super_scale": 1.0}, ProxyPolicyConfig())
    assert gone and "loop_passes" not in san and "super_scale" not in san


def test_repo_apex_chat_body_for_unknown_model_has_no_loop_fields():
    caps = ra.resolve_backend_caps("some-vllm-model")
    body = ra.build_repo_chat_body(model="some-vllm-model", caps=caps, messages=[{"role": "user", "content": "x"}],
                                   temperature=0.0, seed=1, max_tokens=8, enable_thinking=True)
    assert "loop_passes" not in body and "super_scale" not in body
    q38 = ra.resolve_backend_caps("qwen3.8-flash-next-iq3_s-dual")
    body38 = ra.build_repo_chat_body(model="q", caps=q38, messages=[], temperature=0.0, seed=1, max_tokens=8,
                                     enable_thinking=False)
    assert body38["loop_passes"] == 2


# --------------------------------------------------------------------------------------------------
# P0-3 / P0-4 · packaging and public docs
# --------------------------------------------------------------------------------------------------

def test_version_and_core_dependencies():
    assert fn_adapter.__version__ == "0.4.0b2"
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.4.0b2"' in pyproject
    deps = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert '"pytest>=8.0"' in deps and '"jsonschema>=4.20"' in deps
    for marker in ("optional_torch", "optional_numpy", "optional_hypothesis"):
        assert marker in pyproject


_DELETED_INTERNAL_DOCS = (
    "FN_ABC_STRATEGY_DESIGN.md",
    "FN_NEXT_PHASE_DESIGN.md",
    "FN_ULTRALIGHT_ADAPTER_SPEC.md",
    "qwen38_fn_harness_adapter_design.md",
    "qwen38_fn_strata_bridge_proposals.md",
)
_PUBLIC_DOCS = ("README.md", "README.ko.md", "RUNBOOK.md", "CHANGELOG.md")


def test_internal_design_docs_removed_and_not_linked():
    for name in _DELETED_INTERNAL_DOCS:
        assert not (REPO_ROOT / name).exists(), name
    for doc in _PUBLIC_DOCS:
        text = (REPO_ROOT / doc).read_text(encoding="utf-8")
        for name in _DELETED_INTERNAL_DOCS:
            assert name not in text, (doc, name)
        assert "t3-thread://" not in text


@pytest.mark.parametrize("doc", _PUBLIC_DOCS)
def test_public_doc_relative_links_resolve(doc: str):
    text = (REPO_ROOT / doc).read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:href|src)="([^"]+)"', text)
    broken = []
    for link in links:
        if re.match(r"^[a-z]+:", link) or link.startswith("#"):
            continue
        target = link.split("#", 1)[0]
        if target and not (REPO_ROOT / target).exists():
            broken.append(link)
    assert not broken, f"{doc}: broken relative links {broken}"


def test_runbook_references_only_real_cli_flags():
    text = (REPO_ROOT / "RUNBOOK.md").read_text(encoding="utf-8")
    helps = {
        "flotris-proxy": "fn_adapter.proxy_server",
        "flotris-apex": "fn_adapter.repo_apex",
        "flotris-bench": "fn_adapter.upstream_bench_runner",
        "flotris-hetero": "fn_adapter.flotris_hetero",
    }
    all_help = ""
    for mod in helps.values():
        all_help += subprocess.run([sys.executable, "-m", mod, "--help"], cwd=REPO_ROOT, capture_output=True,
                                   text=True, timeout=60).stdout
    all_help += subprocess.run([sys.executable, "-m", "fn_adapter.bench_multilang_pr", "--help"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=60).stdout
    flags = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", text))
    external_tool_flags = {"--help", "--rm", "--network", "--read-only", "--tmpfs", "--cap-drop", "--security-opt"}
    missing = sorted(f for f in flags - external_tool_flags if f not in all_help)
    assert not missing, f"RUNBOOK mentions flags that no CLI accepts: {missing}"
    for internal in ("hikari", "히카리", "t3-thread", "hikari_runner"):
        assert internal not in text.lower()


# ==================================================================================================
# Re-audit round 2 (`codex/gpt-6.2-astra` + `claudeAgent/claude-fable-5-2`) · remaining P0 / P1 / P2
# ==================================================================================================

import types
import uuid

from fn_adapter import language_adapters as la
from fn_adapter.cross_verify_plugin import (
    reject_duplicate_candidate_names,
    run_single_generated_test_detailed,
    select_best_candidate_codet,
)


def _set_secrets(monkeypatch) -> None:
    for var in SECRET_VARS:
        monkeypatch.setenv(var, f"leaked-{var.lower()}")


# ---- R2-1 · JS / Go / Rust generated-test runners use the allowlisted environment ----------------

@pytest.mark.skipif(not la.JavaScriptNodeTestAdapter().available(), reason="node >= 18 not installed")
def test_js_generated_test_runner_does_not_inherit_secrets(tmp_path: Path, monkeypatch):
    _set_secrets(monkeypatch)
    repo = tmp_path / "jsrepo"
    (repo / "src").mkdir(parents=True)
    (repo / "package.json").write_bytes(b'{"name": "x", "type": "module"}\n')
    (repo / "src" / "calc.js").write_bytes(b"export function add(a, b) { return a + b; }\n")
    src = (
        "import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
        "test('env', () => {\n"
        "  assert.ok(process.env.STRATA_API_KEY === undefined && process.env.FLOTRIS_APEX_TOKEN === undefined);\n"
        "  assert.equal(process.env.OPENAI_API_KEY, undefined);\n"
        "  assert.equal(typeof process.env.PATH, 'string');\n"
        "});\n"
    )
    out = la.JavaScriptNodeTestAdapter().run_single_test(repo, {}, "env", src)
    assert out.passed is True, out.traceback_excerpt
    # Control: the same runner DOES fail when the test expects a secret, so the pass above is meaningful.
    leak = src.replace("=== undefined && process.env.FLOTRIS_APEX_TOKEN === undefined", "!== undefined")
    assert la.JavaScriptNodeTestAdapter().run_single_test(repo, {}, "leak", leak).passed is False


def _capture_run_process_tree(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    def _fake(cmd, *, cwd, timeout_s, env=None):
        calls.append({"cmd": list(cmd), "env": None if env is None else dict(env)})
        return 0, "ok", False

    monkeypatch.setattr(la, "run_process_tree", _fake)
    return calls


def _assert_allowlisted(env: dict | None) -> None:
    assert env is not None, "runner must pass an explicit allowlisted env (None would inherit os.environ)"
    for var in SECRET_VARS:
        assert var not in env, var
    assert all(k.upper() in ra.TEST_ENV_ALLOWLIST or k in ("PYTHONUTF8", "PYTHONPATH", "NODE_NO_WARNINGS",
                                                           "NO_COLOR", "FORCE_COLOR") for k in env), sorted(env)
    assert any(k.upper() == "PATH" for k in env)


def test_go_and_rust_runners_build_env_from_allowlist(tmp_path: Path, monkeypatch):
    _set_secrets(monkeypatch)
    calls = _capture_run_process_tree(monkeypatch)
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "calc.go").write_bytes(b"package calc\n\nfunc Add(a, b int) int { return a + b }\n")
    go = la.GoTestAdapter(go_binary="go-fake")
    out = go.run_single_test(repo, {}, "TestAdd", "package calc\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {}\n")
    assert out.passed is True and calls and calls[-1]["cmd"][:2] == ["go-fake", "test"]
    _assert_allowlisted(calls[-1]["env"])
    rs = la.RustCargoAdapter(cargo_binary="cargo-fake")
    out = rs.run_single_test(repo, {}, "it_works", "#[test]\nfn it_works() {\n    assert_eq!(1, 1);\n}\n")
    assert out.passed is True and calls[-1]["cmd"][:2] == ["cargo-fake", "test"]
    _assert_allowlisted(calls[-1]["env"])


def test_js_runner_env_is_allowlisted_even_without_node(tmp_path: Path, monkeypatch):
    _set_secrets(monkeypatch)
    monkeypatch.setenv("NODE_OPTIONS", "--require=/tmp/evil.js")
    calls = _capture_run_process_tree(monkeypatch)
    js = la.JavaScriptNodeTestAdapter(node_binary="node-fake")
    monkeypatch.setattr(la.JavaScriptNodeTestAdapter, "available", lambda self: True)
    repo = tmp_path / "r"
    repo.mkdir()
    js.run_single_test(repo, {}, "t", "import { test } from 'node:test';\ntest('t', () => {});\n")
    env = calls[-1]["env"]
    _assert_allowlisted(env)
    assert "NODE_OPTIONS" not in env and env["NODE_NO_WARNINGS"] == "1"


def test_run_process_tree_default_env_never_inherits_os_environ(tmp_path: Path, monkeypatch):
    _set_secrets(monkeypatch)
    code = "import os; print('|'.join(os.environ.get(v, 'ABSENT') for v in %r))" % (SECRET_VARS,)
    rc, out, timed_out = la.run_process_tree([sys.executable, "-c", code], cwd=tmp_path, timeout_s=60)
    assert rc == 0 and not timed_out, out
    assert out.strip() == "|".join(["ABSENT"] * len(SECRET_VARS))


# ---- R2-2 · path traversal in /fn-proxy/apex-verify + Windows `.git` / ADS aliases ----------------

@pytest.mark.parametrize("bad", [
    ".git./config", ".git /config", ".git::$INDEX_ALLOCATION/config", "m.py:stream", "m.py.", "m.py ",
    "src/.GIT./hooks/pre-commit", "GIT~1/config", "src/git~2/HEAD", "a/b:c/d.py", "../escape.py", "/abs.py",
    "C:/x.py", "src/../../x.py",
])
def test_validate_rel_path_rejects_windows_aliases_and_ads(bad: str):
    with pytest.raises(ValueError):
        ra.validate_rel_path(bad)


@pytest.mark.parametrize("good", ["src/a.b.py", ".github/workflows/ci.yml", "gitx/a.py", "src/.gitignore", "a/git~x.py"])
def test_validate_rel_path_still_accepts_normal_paths(good: str):
    assert ra.validate_rel_path(good).as_posix() == good


def test_cross_verify_runner_validates_paths_before_writing():
    name = f"apex_escape_{uuid.uuid4().hex}.py"
    import tempfile as _tf
    outside = Path(_tf.gettempdir()) / name
    with pytest.raises(ValueError):
        run_single_generated_test_detailed({"src/ok.py": "X = 1\n", f"../{name}": "pwned = 1\n"}, "t",
                                           "def test_t():\n    assert True\n")
    assert not outside.exists()


@pytest.mark.parametrize("where", ["files", "edits"])
def test_apex_verify_http_rejects_path_traversal_with_400(where: str):
    name = f"apex_escape_{uuid.uuid4().hex}.py"
    import tempfile as _tf
    outside = Path(_tf.gettempdir()) / name
    files = {"src/m.py": "X = 1\n"}
    edits = {"src/m.py": "X = 2\n"}
    (files if where == "files" else edits)[f"../{name}"] = "pwned = 1\n"
    payload = {
        "files": files,
        "candidates": [{"name": "A", "edits": edits}, {"name": "B", "edits": {"src/m.py": "X = 3\n"}}],
        "generated_test_source": "def test_t():\n    assert True\n",
    }
    state = _enabled_state()
    with _serve(state) as port:
        code, resp = _post(port, "/fn-proxy/apex-verify", json.dumps(payload).encode("utf-8"), _auth_headers())
    assert code == 400 and "path" in resp["error"]
    assert not outside.exists()
    assert state.stats["apex_verify_calls"] == 0


# ---- R2-3 · full-file edits never overwrite binary / non-UTF-8 files -----------------------------

@pytest.mark.parametrize("raw", [b"A\x00B", b"\xff\x0a"])
def test_full_file_edit_over_binary_or_non_utf8_fails_closed(tmp_path: Path, raw: bytes):
    repo = _make_repo(tmp_path, git=False)
    (repo / "data.bin").write_bytes(raw)
    res = verify_repo_candidates(
        repo, "x", [RepoCandidate("A", edits={"data.bin": "text\n"})], test_cmd=[sys.executable, "-c", "pass"],
    )
    assert res.chosen_public_ok is False and res.chosen_edits == {}
    assert "unsupported_patch_operation" in res.public_results["A"]["error"]
    ok, err, eff = ra._materialize_candidate(repo, tmp_path / "work", RepoCandidate("A", edits={"data.bin": "t\n"}))
    assert ok is False and "binary or non-UTF-8" in err and eff == {}
    with pytest.raises(ValueError, match="binary or non-UTF-8"):
        apply_edits_to_repo(repo, {"src/mathops.py": "ok = 1\n", "data.bin": "text\n"})
    assert (repo / "data.bin").read_bytes() == raw
    assert (repo / "src" / "mathops.py").read_bytes() == b"def clamp(x, lo, hi):\n    return x\n"


# ---- R2-4 · non-regular new file modes; no header false positives inside hunks --------------------

@pytest.mark.parametrize("mode", ["100755", "120000", "160000"])
def test_non_regular_new_file_mode_rejected(tmp_path: Path, mode: str):
    diff = (
        "diff --git a/run.sh b/run.sh\n"
        f"new file mode {mode}\n"
        "--- /dev/null\n"
        "+++ b/run.sh\n"
        "@@ -0,0 +1 @@\n"
        "+echo hi\n"
    )
    assert "non-regular new file mode" in (ra.unsupported_diff_reason(diff) or "")
    repo = _make_repo(tmp_path)
    res = verify_repo_candidates(repo, "x", [RepoCandidate("A", unified_diff=diff)], test_cmd=[sys.executable, "-c", "pass"])
    assert res.chosen_public_ok is False and "unsupported patch" in res.public_results["A"]["error"]
    assert not (repo / "run.sh").exists()


_DIFF_HEADER_LOOKALIKES = (
    "diff --git a/notes.txt b/notes.txt\n"
    "--- a/notes.txt\n"
    "+++ b/notes.txt\n"
    "@@ -1,5 +1,5 @@\n"
    " intro\n"
    " old mode description\n"
    "-rename from here\n"
    "+Binary files are skipped.\n"
    " deleted file mode text\n"
    " end\n"
)


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_hunk_content_that_looks_like_git_headers_is_not_rejected(tmp_path: Path, eol: str):
    diff = _DIFF_HEADER_LOOKALIKES.replace("\n", eol)
    assert ra.unsupported_diff_reason(diff) is None
    repo = _make_repo(tmp_path, git=False)
    base = "intro\nold mode description\nrename from here\ndeleted file mode text\nend\n".replace("\n", eol)
    (repo / "notes.txt").write_bytes(base.encode("utf-8"))
    res = verify_repo_candidates(repo, "x", [RepoCandidate("A", unified_diff=diff)], test_cmd=[sys.executable, "-c", "pass"])
    assert res.chosen_public_ok is True, res.public_results
    expected = "intro\nold mode description\nBinary files are skipped.\ndeleted file mode text\nend\n".replace("\n", eol)
    assert res.chosen_edits == {"notes.txt": expected}


def test_real_headers_after_a_hunk_are_still_detected():
    diff = _DIFF_OK + _DIFF_MODE
    assert "mode change" in (ra.unsupported_diff_reason(diff) or "")
    diff2 = _DIFF_OK + "diff --git a/x.png b/x.png\nindex 1..2 100644\nBinary files a/x.png and b/x.png differ\n"
    assert "binary" in (ra.unsupported_diff_reason(diff2) or "")


# ---- R2-5 · proxy APEX HTTP errors, header checks before body read, body cap ----------------------

def _dead_state() -> ProxyState:
    return ProxyState(f"http://127.0.0.1:{_free_port()}", "", ProxyPolicyConfig(enable_apex_http=True, apex_auth_token=TOKEN))


def test_apex_repo_verify_dead_upstream_returns_json_502(tmp_path: Path):
    payload = _repo_payload(_make_repo(tmp_path, git=False))
    payload.pop("generated_test_source")  # forces the Spec-test LLM call against the dead upstream
    with _serve(_dead_state()) as port:
        code, resp = _post(port, "/fn-proxy/apex-repo-verify", json.dumps(payload).encode("utf-8"), _auth_headers())
    assert code in (502, 504) and resp["error"]["code"] == code


def test_apex_verify_dead_upstream_returns_json_502():
    payload = {
        "files": {"src/m.py": "X = 1\n"},
        "candidates": [{"name": "A", "edits": {"src/m.py": "X = 2\n"}}, {"name": "B", "edits": {"src/m.py": "X = 3\n"}}],
    }
    with _serve(_dead_state()) as port:
        code, resp = _post(port, "/fn-proxy/apex-verify", json.dumps(payload).encode("utf-8"), _auth_headers())
    assert code in (502, 504) and resp["error"]["code"] == code


@pytest.mark.parametrize(("route", "over"), [
    ("/fn-proxy/apex-repo-verify", {"context_files": 5}),
    ("/fn-proxy/apex-repo-verify", {"candidates": [{"name": "A", "edits": ["not", "a", "dict"]}]}),
    ("/fn-proxy/apex-repo-verify", {"candidates": [{"name": "A", "edits": {}}, {"name": "A", "edits": {}}]}),
    ("/fn-proxy/apex-verify", {"public_test_count": "many"}),
    ("/fn-proxy/apex-verify", {"candidates": [{"name": "A", "edits": {"src/m.py": "1"}}, {"name": "A", "edits": {}}]}),
])
def test_apex_malformed_payload_shapes_return_json_400(tmp_path: Path, route: str, over: dict):
    if route.endswith("repo-verify"):
        payload = _repo_payload(_make_repo(tmp_path, git=False), **over)
    else:
        payload = {"files": {"src/m.py": "X = 1\n"}, "candidates": [{"name": "A", "edits": {"src/m.py": "X = 2\n"}}],
                   "generated_test_source": "def test_t():\n    assert True\n", **over}
    with _serve(_enabled_state()) as port:
        code, resp = _post(port, route, json.dumps(payload).encode("utf-8"), _auth_headers())
    assert code == 400 and isinstance(resp.get("error"), str), resp


def _raw_request(port: int, headers: dict[str, str], *, timeout: float = 10.0) -> tuple[int, dict, float]:
    """Send ONLY the request head (declared multi-MiB body never sent); return (status, json, seconds)."""
    head = "POST /fn-proxy/apex-repo-verify HTTP/1.1\r\nHost: 127.0.0.1\r\n" + "".join(
        f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
    t0 = time.monotonic()
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(head.encode("latin-1"))
        data = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
            if b"\r\n\r\n" in data:
                hdr, _, body = data.partition(b"\r\n\r\n")
                m = re.search(rb"Content-Length: (\d+)", hdr, flags=re.IGNORECASE)
                if m and len(body) >= int(m.group(1)):
                    break
    hdr, _, body = data.partition(b"\r\n\r\n")
    status = int(hdr.split(b" ", 2)[1])
    return status, json.loads(body.decode("utf-8")), time.monotonic() - t0


@pytest.mark.parametrize(("headers", "status"), [
    ({"Content-Type": "application/json", "Authorization": "Bearer wrong", "Content-Length": "50000000"}, 401),
    ({"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}", "Origin": "http://evil",
      "Content-Length": "50000000"}, 403),
    ({"Content-Type": "text/plain", "Authorization": f"Bearer {TOKEN}", "Content-Length": "50000000"}, 415),
    ({"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}",
      "Content-Length": str(proxy_server.APEX_MAX_REQUEST_BYTES + 1)}, 413),
])
def test_apex_rejections_happen_before_reading_body(headers: dict, status: int):
    with _serve(_enabled_state()) as port:
        code, resp, secs = _raw_request(port, headers)
    # If the proxy tried to read the declared body first it would block until the client timeout.
    assert code == status and "error" in resp and secs < 8.0


def test_apex_disabled_route_rejects_before_reading_body():
    state = ProxyState("http://127.0.0.1:9", "", ProxyPolicyConfig())
    with _serve(state) as port:
        code, resp, secs = _raw_request(port, {"Content-Type": "application/json", "Content-Length": "50000000"})
    assert code == 403 and resp == {"error": APEX_HTTP_DISABLED_ERROR} and secs < 8.0


# ---- R2-6 · CLI CRLF patch fidelity, zero-change edits, duplicate names, TOCTOU on --apply --------

def test_cli_candidate_patch_file_keeps_crlf_bytes(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    (repo / "mixed.txt").write_bytes(b"keep\r\nold\r\ntail\n")
    (repo / "check2.py").write_bytes(
        b"import sys\nsys.exit(0 if open('mixed.txt', 'rb').read() == b'keep\\r\\nnew\\r\\ntail\\n' else 1)\n"
    )
    patch = tmp_path / "c.patch"
    patch.write_bytes(
        b"diff --git a/mixed.txt b/mixed.txt\n--- a/mixed.txt\n+++ b/mixed.txt\n@@ -1,3 +1,3 @@\n"
        b" keep\r\n-old\r\n+new\r\n tail\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "fn_adapter.repo_apex", "--repo", str(repo), "--issue", "x",
         "--test-cmd", _py_cmd_str("check2.py"), "--candidate", f"crlf={patch}", "--no-differential", "--no-cegis",
         "--apply"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["applied_files"] == ["mixed.txt"]
    assert (repo / "mixed.txt").read_bytes() == b"keep\r\nnew\r\ntail\n"


def test_zero_change_edits_are_not_effective_or_eligible(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    (repo / "crlf.txt").write_bytes(b"A = 1\r\n")
    noop = RepoCandidate("noop", edits={"config.txt": "mode=broken\n", "crlf.txt": "A = 1\n"})
    ok, err, eff = ra._materialize_candidate(repo, tmp_path / "w1", noop)
    assert ok is True and eff == {}
    res = verify_repo_candidates(repo, "x", [noop], test_cmd=[sys.executable, "-c", "pass"])
    assert res.chosen_public_ok is False and res.reason == "no_public_ok_candidate"
    mixed = RepoCandidate("mixed", edits={"config.txt": "mode=broken\n", "keep.txt": "changed\n"})
    ok, err, eff = ra._materialize_candidate(repo, tmp_path / "w2", mixed)
    assert ok is True and eff == {"keep.txt": "changed\n"}


def test_duplicate_candidate_names_are_rejected(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    with pytest.raises(ValueError, match="duplicate candidate names"):
        verify_repo_candidates(repo, "x", [RepoCandidate("A", edits={"keep.txt": "1\n"}),
                                           RepoCandidate("A", edits={"keep.txt": "2\n"})],
                               test_cmd=[sys.executable, "-c", "pass"])
    task = _toy_task()
    dup = [CandidatePatch("A", {"src/m.py": "1"}, True), CandidatePatch("A", {"src/m.py": "2"}, True)]
    with pytest.raises(ValueError, match="duplicate candidate names"):
        select_best_candidate_codet(task, dup, "def test_t():\n    assert True\n")
    with pytest.raises(ValueError, match="duplicate candidate names"):
        select_best_candidate_apex(task, dup, "def test_t():\n    assert True\n")
    reject_duplicate_candidate_names([CandidatePatch("A", {}, True), CandidatePatch("B", {}, True)])


def _verified(repo: Path):
    return verify_repo_candidates(
        repo, "x", [RepoCandidate("A", edits={"config.txt": "mode=ok\n", "notes/new.txt": "N = 1\n"})],
        test_cmd=[sys.executable, "-c", "pass"],
    )


def test_apply_refuses_when_base_changed_since_verification(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    res = _verified(repo)
    assert res.chosen_public_ok and set(res.base_hashes) == {"config.txt", "notes/new.txt"}
    assert res.base_hashes["notes/new.txt"] is None
    (repo / "config.txt").write_bytes(b"mode=user-edit\n")  # concurrent user edit
    with pytest.raises(RuntimeError, match="changed since verification"):
        apply_edits_to_repo(repo, res.chosen_edits, expected_base_hashes=res.base_hashes)
    assert (repo / "config.txt").read_bytes() == b"mode=user-edit\n"
    assert not (repo / "notes" / "new.txt").exists()  # nothing partially written


def test_apply_refuses_when_new_file_appeared_or_hash_missing(tmp_path: Path):
    repo = _make_repo(tmp_path, git=False)
    res = _verified(repo)
    (repo / "notes").mkdir()
    (repo / "notes" / "new.txt").write_bytes(b"USER = 1\n")
    with pytest.raises(RuntimeError):
        apply_edits_to_repo(repo, res.chosen_edits, expected_base_hashes=res.base_hashes)
    assert (repo / "notes" / "new.txt").read_bytes() == b"USER = 1\n"
    assert (repo / "config.txt").read_bytes() == b"mode=broken\n"
    (repo / "notes" / "new.txt").unlink()
    with pytest.raises(RuntimeError, match="no verified base"):
        apply_edits_to_repo(repo, res.chosen_edits, expected_base_hashes={"config.txt": res.base_hashes["config.txt"]})
    assert sorted(apply_edits_to_repo(repo, res.chosen_edits, expected_base_hashes=res.base_hashes)) == [
        "config.txt", "notes/new.txt"]


def test_cli_apply_exits_nonzero_when_base_changed_during_verification(tmp_path: Path, monkeypatch, capsys):
    repo = _make_repo(tmp_path, git=False)
    cj = tmp_path / "c.json"
    cj.write_text(json.dumps([{"name": "A", "edits": {"config.txt": "mode=ok\n"}}]), encoding="utf-8")
    real = ra.verify_repo_candidates

    def _racy(*a, **kw):
        res = real(*a, **kw)
        (repo / "config.txt").write_bytes(b"mode=user-edit\n")
        return res

    monkeypatch.setattr(ra, "verify_repo_candidates", _racy)
    monkeypatch.setattr(sys, "argv", ["flotris-apex", "--repo", str(repo), "--test-cmd", _py_cmd_str("-c", "pass"),
                                      "--candidates-json", str(cj), "--no-differential", "--no-cegis", "--apply"])
    with pytest.raises(SystemExit) as exc:
        ra.main()
    assert exc.value.code == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["applied_files"] == [] and "changed since verification" in summary["apply_error"]
    assert (repo / "config.txt").read_bytes() == b"mode=user-edit\n"


# ---- R2-7 · `.cmd` / `.bat` trailing space / dot cannot bypass the batch-shim guard ---------------

@pytest.mark.parametrize("exe", ["C:\\t\\run.bat ", "C:\\t\\run.bat.", "C:\\t\\RUN.CMD . ", "C:\\t\\npm.cmd"])
def test_batch_shim_guard_ignores_trailing_space_and_dot(monkeypatch, exe: str):
    monkeypatch.setattr(ra, "os", types.SimpleNamespace(name="nt"))
    monkeypatch.setattr(ra.shutil, "which", lambda *_a, **_k: exe)
    with pytest.raises(ValueError, match="unsafe for a Windows batch shim"):
        ra.resolve_test_argv(["run", "a&calc"], {"PATH": ""})
    assert ra.resolve_test_argv(["run", "test"], {"PATH": ""}) == [exe, "test"]


# ---- R2-8 · README attributes `stratified40 36/40` to Qwen 3.8 IQ3_S -------------------------------

@pytest.mark.parametrize(("doc", "label"), [("README.md", "Qwen 3.8 IQ3_S, tied T1"), ("README.ko.md", "Qwen 3.8 IQ3_S, T1과 동률")])
def test_readme_attributes_stratified40_to_qwen38(doc: str, label: str):
    line = next(ln for ln in (REPO_ROOT / doc).read_text(encoding="utf-8").splitlines() if "stratified40 36/40" in ln
                and ("Experimental" in ln or "실험적" in ln))
    idx = line.index("stratified40 36/40")
    assert label in line[idx: idx + 80]


# ---- R3 · Final sign-off audit fixes -------------------------------------------------------------

def test_node_version_and_git_apply_use_allowlisted_env(tmp_path: Path, monkeypatch):
    from fn_adapter import language_adapters as la

    for k in SECRET_VARS:
        monkeypatch.setenv(k, f"SECRET_{k}")

    captured_node_envs: list[dict[str, str] | None] = []

    def _fake_node_run(cmd, **kw):
        captured_node_envs.append(kw.get("env"))
        return subprocess.CompletedProcess(cmd, 0, stdout="v22.14.0\n", stderr="")

    la._node_version.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(la.subprocess, "run", _fake_node_run)
        try:
            assert la._node_version("node") == (22, 14, 0)
        finally:
            la._node_version.cache_clear()
    assert len(captured_node_envs) == 1 and isinstance(captured_node_envs[0], dict)
    for k in SECRET_VARS:
        assert k not in captured_node_envs[0]

    captured_git_envs: list[dict[str, str] | None] = []
    real_run = ra.subprocess.run

    def _spy_git_run(cmd, **kw):
        captured_git_envs.append(kw.get("env"))
        return real_run(cmd, **kw)

    repo = _make_repo(tmp_path, git=False)
    diff = (
        "diff --git a/keep.txt b/keep.txt\n"
        "--- a/keep.txt\n"
        "+++ b/keep.txt\n"
        "@@ -1 +1 @@\n"
        "-keep me\n"
        "+changed\n"
    )
    monkeypatch.setattr(ra.subprocess, "run", _spy_git_run)
    ok, err, eff = ra._apply_unified_diff_in_dir(repo, diff)
    assert ok and not err and eff == {"keep.txt": "changed\n"}
    assert len(captured_git_envs) == 1 and isinstance(captured_git_envs[0], dict)
    for k in SECRET_VARS:
        assert k not in captured_git_envs[0]


@pytest.mark.parametrize("bad_cl", ["abc", "-5"])
def test_invalid_or_negative_content_length_closes_connection(bad_cl: str):
    with _serve(_enabled_state()) as port:
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            raw_req = (
                f"POST /fn-proxy/apex-verify HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer {TOKEN}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {bad_cl}\r\n"
                f"\r\n"
            ).encode("ascii")
            sock.sendall(raw_req)
            chunks: list[bytes] = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
            resp = b"".join(chunks).decode("utf-8", errors="replace")
            head, _, body = resp.partition("\r\n\r\n")
            assert "400" in head.splitlines()[0]
            assert "connection: close" in head.lower()
            assert "invalid Content-Length" in json.loads(body)["error"]


def test_apex_upstream_bad_json_502_path_collision_400_and_local_oserror_500(monkeypatch):
    class _BadJsonHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            if ln > 0:
                self.rfile.read(ln)
            body = b"<html>gateway error page</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BadJsonHandler)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    try:
        up_port = upstream.server_address[1]
        st = ProxyState(
            f"http://127.0.0.1:{up_port}", "",
            ProxyPolicyConfig(enable_apex_http=True, apex_auth_token=TOKEN),
        )
        with _serve(st) as port:
            # 1. Upstream returns malformed JSON -> HTTP 502 (not 400).
            code, payload = _post(
                port, "/fn-proxy/apex-verify",
                json.dumps({
                    "files": {"src/m.py": "def f(): return 1\n"},
                    "candidates": [{"name": "A", "edits": {"src/m.py": "def f(): return 2\n"}}],
                }).encode("utf-8"),
                _auth_headers(),
            )
            assert code == 502
            assert payload["error"]["type"] == "upstream_unreachable"

            # 2. Conflicting file/directory paths -> HTTP 400 (not 502), both in base files and via candidate edits.
            code2, payload2 = _post(
                port, "/fn-proxy/apex-verify",
                json.dumps({
                    "files": {"a": "file\n", "a/b.py": "nested\n"},
                    "candidates": [
                        {"name": "A", "edits": {"a/b.py": "x = 1\n"}},
                        {"name": "B", "edits": {"a/b.py": "x = 2\n"}},
                    ],
                    "generated_test_source": "def test_ok():\n    assert True\n",
                }).encode("utf-8"),
                _auth_headers(),
            )
            assert code2 == 400
            assert "conflicting file and directory path" in payload2["error"]

            code2b, payload2b = _post(
                port, "/fn-proxy/apex-verify",
                json.dumps({
                    "files": {"a": "file\n"},
                    "candidates": [
                        {"name": "A", "edits": {"a/b.py": "x = 1\n"}},
                        {"name": "B", "edits": {"a/b.py": "x = 2\n"}},
                    ],
                    "generated_test_source": "def test_ok():\n    assert True\n",
                }).encode("utf-8"),
                _auth_headers(),
            )
            assert code2b == 400
            assert "conflicting file and directory path" in payload2b["error"]

            # 3. Unexpected local filesystem OSError -> HTTP 500 (not 502).
            import fn_adapter.cross_verify_plugin as cvp

            def _boom(*_a, **_k):
                raise PermissionError("simulated local disk failure")

            monkeypatch.setattr(cvp, "select_best_candidate_apex", _boom)
            code3, payload3 = _post(
                port, "/fn-proxy/apex-verify",
                json.dumps({
                    "files": {"src/m.py": "x = 1\n"},
                    "candidates": [{"name": "A", "edits": {"src/m.py": "x = 2\n"}}],
                    "generated_test_source": "def test_ok():\n    assert True\n",
                }).encode("utf-8"),
                _auth_headers(),
            )
            assert code3 == 500
            assert "local I/O error" in payload3["error"]
    finally:
        upstream.shutdown()
        upstream.server_close()


def test_cli_candidate_reads_patch_without_py313_read_text_newline(tmp_path: Path, monkeypatch, capsys):
    import inspect

    assert 'read_text(encoding="utf-8", newline=' not in inspect.getsource(ra.main)
    repo = _make_repo(tmp_path, git=False)
    (repo / "win.txt").write_bytes(b"a=1\r\nb=2\r\n")
    patch = tmp_path / "fix.diff"
    patch.write_bytes(
        b"diff --git a/win.txt b/win.txt\r\n"
        b"--- a/win.txt\r\n"
        b"+++ b/win.txt\r\n"
        b"@@ -1,2 +1,2 @@\r\n"
        b"-a=1\r\n"
        b"+a=9\r\n"
        b" b=2\r\n"
    )
    monkeypatch.setattr(sys, "argv", [
        "flotris-apex", "--repo", str(repo),
        "--test-cmd", _py_cmd_str("-c", "pass"),
        "--candidate", f"A={patch}",
        "--no-differential", "--no-cegis", "--apply",
    ])
    ra.main()
    out = json.loads(capsys.readouterr().out)
    assert out["chosen_public_ok"] is True
    assert out["applied_files"] == ["win.txt"]
    assert (repo / "win.txt").read_bytes() == b"a=9\r\nb=2\r\n"


def test_base_hashes_captured_before_materialize_blocks_mid_copy_edit(tmp_path: Path, monkeypatch):
    import hashlib

    repo = _make_repo(tmp_path, git=False)
    orig_hash = hashlib.sha256(b"mode=broken\n").hexdigest()
    real_mat = ra._materialize_candidate
    mutated = False

    def _racy_materialize(repo_dir, dst_dir, cand):
        nonlocal mutated
        res = real_mat(repo_dir, dst_dir, cand)
        if not mutated:
            mutated = True
            (repo / "config.txt").write_bytes(b"mode=concurrent-user-edit\n")
        return res

    monkeypatch.setattr(ra, "_materialize_candidate", _racy_materialize)
    res = verify_repo_candidates(
        repo, "x", [RepoCandidate("A", edits={"config.txt": "mode=ok\n"})],
        test_cmd=[sys.executable, "-c", "pass"],
    )
    assert res.base_hashes["config.txt"] == orig_hash
    with pytest.raises(RuntimeError, match="changed since verification"):
        apply_edits_to_repo(repo, res.chosen_edits, expected_base_hashes=res.base_hashes)
    assert (repo / "config.txt").read_bytes() == b"mode=concurrent-user-edit\n"
