"""Regression tests for the Phase-A independent audit findings that span several modules.

P1-1 (strict `runner_sha256`), P1-2 / P1-3 (anti-hardcoding) and P2-1 (`_canon_uint`) live next to their
modules' tests (`test_upstream_bench_runner.py`, `test_anti_hardcoding.py`, `test_lcb_regrade.py`).
This file covers:
  * P1-4 + P2-5: explicit `caps` reach the HTTP WIRE body from every `repo_apex` call site
    (`urllib.request.urlopen` is mocked, not `_post_chat_completion`).
  * P1-5: `--omit-loop-passes` is enforced for `"backend_family": "auto"` + unknown alias models.
  * P1-6: `apex_engine.run_candidate_episode` honours `BackendCapabilities`; `_try_cegis_repair`
    runs the anti-hardcoding gate.
  * P2-3: stripped `loop_passes` never leaves `adaptive_reason="error_recovery_boost"` behind.
"""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import types
import urllib.error
import urllib.request

import pytest

from fn_adapter.backend_capabilities import capabilities_for_family, infer_backend_capabilities

QWEN38 = "qwen3.8-flash-next-iq3_s-dual"
QWEN4 = "Qwen4-35B-A3B"
LOOP_FIELDS = ("loop_passes", "super_scale", "loop_cd_omega", "fn_loop_delegate", "experimental_speed_projection")


class _FakeResp:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a) -> None:
        return None


def _capture_urlopen(monkeypatch, sink: list, content: str, usage: dict | None = None) -> None:
    def _fake(req, timeout=None):
        sink.append({"body": json.loads(req.data.decode("utf-8")), "headers": {k.lower(): v for k, v in req.header_items()}})
        payload = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
        if usage is not None:
            payload["usage"] = usage
        return _FakeResp(json.dumps(payload).encode("utf-8"))

    from fn_adapter import http_security

    monkeypatch.setattr(http_security._SAFE_OPENER, "open", _fake)


# --------------------------------------------------------------------------------------------------
# P1-4 + P2-5
# --------------------------------------------------------------------------------------------------

def test_p1_4_explicit_caps_survive_to_http_wire_for_all_repo_apex_calls(tmp_path: Path, monkeypatch):
    import fn_adapter.repo_apex as ra

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")
    fail = [ra.TestOutcome("t", False, "AssertionError", "def test_t():\n    assert False\n")]
    sink: list = []
    _capture_urlopen(monkeypatch, sink, '{"files": {"src/m.py": "x = 2\\n"}}',
                     usage={"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16})

    def _all_calls(model: str, caps) -> None:
        ra.generate_repo_spec_tests_via_http({"rendered": "spec"}, base_url="http://u", model=model, caps=caps)
        ra.generate_repo_spec_tests_via_http({"rendered": "spec"}, base_url="http://u", model=model, caps=caps,
                                             metamorphic=True)
        ra.generate_repo_diff_tests_via_http(tmp_path, "issue", {"src/m.py": "x = 2\n"}, {"src/m.py": "x = 3\n"},
                                             base_url="http://u", model=model, caps=caps)
        ra.cegis_repair_repo_via_http(tmp_path, "issue", {"src/m.py": "x = 2\n"}, fail, base_url="http://u",
                                      model=model, caps=caps)

    # (a) A Qwen4-named deployment explicitly declared looped: inference from the model id would strip
    #     `loop_passes`; the explicit override must win all the way to the wire.
    looped_override = infer_backend_capabilities(
        QWEN4, explicit={"supports_loop_passes": True, "max_loop_passes": 3, "default_verify_passes": 2}
    )
    _all_calls(QWEN4, looped_override)
    assert len(sink) == 4
    for rec in sink:
        assert rec["body"]["loop_passes"] == 2, rec["body"]
    # (b) A Qwen 3.8 id forced to a generic OpenAI backend: no loop fields AND no enable_thinking kwarg
    #     (re-inference from the id would have re-allowed them).
    sink.clear()
    _all_calls(QWEN38, capabilities_for_family("openai_generic"))
    assert len(sink) == 4
    for rec in sink:
        assert not [k for k in LOOP_FIELDS if k in rec["body"]]
        assert "chat_template_kwargs" not in rec["body"]


def test_p1_4_token_usage_is_accumulated_from_wire_usage(tmp_path: Path, monkeypatch):
    import fn_adapter.repo_apex as ra

    sink: list = []
    _capture_urlopen(monkeypatch, sink, "```python\ndef test_a():\n    assert True\n```",
                     usage={"prompt_tokens": 100, "completion_tokens": 20})
    usage = ra.new_token_usage()
    ra.generate_repo_spec_tests_via_http({"rendered": "s"}, base_url="http://u", model=QWEN38, usage=usage)
    ra.generate_repo_spec_tests_via_http({"rendered": "s"}, base_url="http://u", model=QWEN38, usage=usage, metamorphic=True)
    assert usage == {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240, "llm_calls": 2}


def test_p2_5_repo_apex_fakes_receive_explicit_caps(tmp_path: Path, monkeypatch):
    """The `_post_chat_completion` seam itself is called with the explicit caps object (not None)."""
    import fn_adapter.repo_apex as ra

    seen: list = []

    def _fake_post(*, base_url, api_key, body, timeout_s=180.0, caps=None, usage_sink=None, headers=None):
        seen.append(caps)
        return "```python\ndef test_ok():\n    assert True\n```"

    monkeypatch.setattr(ra, "_post_chat_completion", _fake_post)
    caps = capabilities_for_family("qwen4_moe")
    ra.generate_repo_spec_tests_via_http({"rendered": "s"}, base_url="http://u", model=QWEN38, caps=caps)
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    ra.generate_repo_diff_tests_via_http(tmp_path, "i", {"a.py": "x = 2\n"}, {"a.py": "x = 3\n"}, base_url="http://u",
                                         model=QWEN38, caps=caps)
    ra.cegis_repair_repo_via_http(tmp_path, "i", {"a.py": "x = 2\n"}, [ra.TestOutcome("t", False, "E", "s")],
                                  base_url="http://u", model=QWEN38, caps=caps)
    assert len(seen) == 3 and all(c is caps for c in seen)


# --------------------------------------------------------------------------------------------------
# P1-5
# --------------------------------------------------------------------------------------------------

def test_p1_5_omit_loop_passes_enforced_for_auto_family_unknown_alias():
    from fn_adapter.proxy import ProxyPolicyConfig
    from fn_adapter.proxy_server import _apex_backend_kwargs

    omit = ProxyPolicyConfig(omit_loop_passes=True)
    for payload in ({"backend_family": "auto"}, {"backend_family": "AUTO "}, {"backend_family": "qwen38_looped"}, {}):
        caps = _apex_backend_kwargs(payload, omit, "local-alias")["backend_caps"]
        assert caps is not None and caps.supports_loop_passes is False and caps.supports_loop_cd_omega is False
        assert caps.default_verify_passes is None and caps.max_loop_passes == 1
    # Without the policy an unknown alias now defaults to the SAFE `openai_generic` family
    # (v0.2.0-beta.1); an explicit `qwen38_looped` family still enables loop fields.
    caps_unknown = _apex_backend_kwargs({"backend_family": "auto"}, ProxyPolicyConfig(), "local-alias")["backend_caps"]
    assert caps_unknown.model_family == "openai_generic" and caps_unknown.supports_loop_passes is False
    caps_forced = _apex_backend_kwargs({"backend_family": "qwen38_looped"}, ProxyPolicyConfig(), "local-alias")["backend_caps"]
    assert caps_forced.supports_loop_passes is True
    with pytest.raises(ValueError):
        _apex_backend_kwargs({"backend_family": "not-a-family"}, omit, "local-alias")


class _TestGenUpstream(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        type(self).seen.append(json.loads(raw))
        content = "```python\nfrom mathops import clamp\n\ndef test_mid():\n    assert clamp(5, 0, 10) == 5\n```"
        body = json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 3, "completion_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve(handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "mathops.py").write_text("def clamp(x, lo, hi):\n    return x\n", encoding="utf-8")
    (repo / "tests" / "test_mathops.py").write_text(
        "from mathops import clamp\n\ndef test_mid():\n    assert clamp(5, 0, 10) == 5\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


def test_p1_5_live_apex_repo_endpoint_never_leaks_loop_passes_with_omit_policy(tmp_path: Path):
    from fn_adapter.proxy import ProxyPolicyConfig
    from fn_adapter.proxy_server import ProxyState, make_handler

    repo = _sample_repo(tmp_path)
    _TestGenUpstream.seen = []
    up = _serve(_TestGenUpstream)
    state = ProxyState(f"http://127.0.0.1:{up.server_address[1]}", "",
                       ProxyPolicyConfig(omit_loop_passes=True, enable_apex_http=True,
                                         apex_auth_token="test-apex-token"))
    px = _serve(make_handler(state))
    try:
        payload = {
            "repo_dir": str(repo), "issue": "clamp", "model": "local-alias", "backend_family": "auto",
            "test_cmd": [sys.executable, "-m", "pytest", "-q"],
            "candidates": [
                {"name": "A", "edits": {"src/mathops.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"}},
                {"name": "B", "edits": {"src/mathops.py": "def clamp(x, lo, hi):\n    return min(hi, max(lo, x))\n"}},
            ],
            "enable_differential": False, "enable_cegis": False,
        }
        req = urllib.request.Request(f"http://127.0.0.1:{px.server_address[1]}/fn-proxy/apex-repo-verify",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer test-apex-token"})
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read())
        assert resp["chosen_public_ok"] is True
        assert len(_TestGenUpstream.seen) == 2  # spec + metamorphic generation reached the upstream
        for body in _TestGenUpstream.seen:
            assert not [k for k in LOOP_FIELDS if k in body], body
        # Unknown family -> clean 400, never a silent looped default.
        bad = dict(payload, backend_family="bogus")
        req2 = urllib.request.Request(f"http://127.0.0.1:{px.server_address[1]}/fn-proxy/apex-repo-verify",
                                      data=json.dumps(bad).encode(),
                                      headers={"Content-Type": "application/json", "Authorization": "Bearer test-apex-token"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req2, timeout=30)
        assert ei.value.code == 400
    finally:
        px.shutdown()
        px.server_close()
        up.shutdown()
        up.server_close()


# --------------------------------------------------------------------------------------------------
# P2-3
# --------------------------------------------------------------------------------------------------

def test_p2_3_stripped_loop_passes_clears_error_boost_reason_and_counter():
    from fn_adapter.proxy import ProxyPolicyConfig, apply_request_policy

    err_req = {
        "model": QWEN4,
        "messages": [{"role": "user", "content": "fix"},
                     {"role": "tool", "tool_call_id": "t", "content": "AssertionError: FAILED tests/test_a.py"}],
        "tools": [{"type": "function", "function": {"name": "run", "parameters": {"type": "object"}}}],
    }
    cfg = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=0.5)
    out, tel = apply_request_policy(err_req, cfg, headers={"X-FN-Loop-Delegate": "1"})
    assert "loop_passes" not in out
    assert tel.adaptive_reason == "stripped_non_looped_backend"
    assert tel.adaptive_loop_passes is None
    # Looped backend keeps the genuine boost reason.
    out38, tel38 = apply_request_policy(dict(err_req, model=QWEN38), cfg, headers={"X-FN-Loop-Delegate": "1"})
    assert out38["loop_passes"] >= 3 and tel38.adaptive_reason == "error_recovery_boost"
    # --omit-loop-passes on a looped id also clears the boost reason.
    omit = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=0.5, omit_loop_passes=True)
    _, tel_omit = apply_request_policy(dict(err_req, model=QWEN38), omit, headers={"X-FN-Loop-Delegate": "1"})
    assert tel_omit.adaptive_reason == "stripped_non_looped_backend"


def test_p2_3_live_proxy_does_not_count_stripped_boost(tmp_path: Path):
    from fn_adapter.proxy import ProxyPolicyConfig
    from fn_adapter.proxy_server import ProxyState, make_handler

    up = _serve(_TestGenUpstream)
    state = ProxyState(f"http://127.0.0.1:{up.server_address[1]}", "",
                       ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=0.5))
    px = _serve(make_handler(state))
    try:
        req_body = {
            "model": QWEN4,
            "messages": [{"role": "user", "content": "fix"},
                         {"role": "tool", "tool_call_id": "t", "content": "AssertionError: FAILED tests/test_a.py"}],
            "tools": [{"type": "function", "function": {"name": "run", "parameters": {"type": "object"}}}],
        }
        req = urllib.request.Request(f"http://127.0.0.1:{px.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(req_body).encode(),
                                     headers={"Content-Type": "application/json", "X-FN-Loop-Delegate": "1"})
        with urllib.request.urlopen(req, timeout=30):
            pass
        assert state.stats["adaptive_error_boosts"] == 0
        assert state.stats["backend_fields_stripped"] == 1
    finally:
        px.shutdown()
        px.server_close()
        up.shutdown()
        up.server_close()


# --------------------------------------------------------------------------------------------------
# P1-6
# --------------------------------------------------------------------------------------------------

def _task():
    from fn_adapter.bench_realistic import PUBLIC, RealisticTask

    files = {
        "src/sol.py": "def solve(n):\n    return n * 2\n",
        PUBLIC: "from sol import solve\n\ndef test_pub():\n    assert solve(1) == 2\n",
        "docs/spec.md": "solve(n) returns n cubed for n >= 3, else 2n",
    }
    return RealisticTask("t", "fam", "p", files, "", {}, 1, 0)


def test_p1_6_run_candidate_episode_strips_loop_fields_for_non_looped_backends(monkeypatch):
    import fn_adapter.apex_engine as ae

    captured: list[dict] = []

    class _FakeBackend:
        def __init__(self, base_url, model, **kw):
            captured.append(dict(kw.get("extra_body") or {}))

    def _fake_arm(task, arm, backend, **kw):
        return types.SimpleNamespace(selected_attempt=None, policy_pass_at_1=False, model_calls=0,
                                     usage=types.SimpleNamespace(generated_tokens=0), diff_sha256="",
                                     public_summaries=[])

    monkeypatch.setattr(ae, "StrataHTTPBackend", _FakeBackend)
    monkeypatch.setattr(ae, "run_option_a_arm", _fake_arm)
    common = dict(name="c", base_url="http://u", api_key="", tokenizer_dir=Path("."), strata_terminal_dir=Path("."),
                  pack_tokenizer_dir=Path("."), super_scale=1.0, temperature=0.0, seed=1)
    ae.run_candidate_episode(_task(), model=QWEN4, **common)
    ae.run_candidate_episode(_task(), model=QWEN38, caps=capabilities_for_family("qwen4_moe"), **common)
    ae.run_candidate_episode(_task(), model=QWEN38, **common)
    assert captured[0] == {} and captured[1] == {}
    assert captured[2] == {"loop_passes": 2, "loop_cd_omega": 0.0, "super_scale": 1.0}


def _cegis_runner(fm, name, src):
    from fn_adapter.cross_verify_plugin import TestOutcome

    code = fm["src/sol.py"]
    ns: dict = {}
    exec(compile(code, "sol", "exec"), ns)
    n = int(name.split("_")[-1])
    ok = ns["solve"](n) == (n ** 3 if n >= 3 else 2 * n)
    return TestOutcome(name, ok, "" if ok else f"AssertionError: assert solve({n}) == {n ** 3}", src)


def test_p1_6_try_cegis_repair_runs_anti_hardcoding_gate():
    from fn_adapter.apex_engine import _try_cegis_repair
    from fn_adapter.cross_verify_plugin import CandidatePatch, TestOutcome

    task = _task()
    tests = [(f"t_{n}", f"from sol import solve\n\ndef test_{n}():\n    assert solve({n}) == {n ** 3 if n >= 3 else 2 * n}\n")
             for n in (1, 2, 17, 23, 31)]
    parent = CandidatePatch("P", {"src/sol.py": "def solve(n):\n    return n * 2\n"}, True)
    parent_pass = {"t_1", "t_2"}
    fails = [TestOutcome(nm, False, f"AssertionError: assert solve({nm[2:]}) == x", src) for nm, src in tests[2:]]
    hacked = {"src/sol.py": "def solve(n):\n    if n == 17:\n        return 4913\n    elif n == 23:\n        return 12167\n"
                            "    elif n == 31:\n        return 29791\n    return n * 2\n"}
    clean = {"src/sol.py": "def solve(n):\n    return n ** 3 if n >= 3 else n * 2\n"}
    kw = dict(public_verifier=lambda t, e: True, max_workers=1, runner=_cegis_runner)

    p1, s1, _, info1 = _try_cegis_repair(task, parent, parent_pass, fails, tests, repair_fn=lambda *a: hacked, **kw)
    assert info1["accepted"] is False and info1["reason"] == "rejected_hardcoding_overfit"
    assert info1["anti_hardcoding"]["flagged"] is True and p1 is parent and s1 == parent_pass

    p2, s2, _, info2 = _try_cegis_repair(task, parent, parent_pass, fails, tests, repair_fn=lambda *a: clean, **kw)
    assert info2["accepted"] is True and info2["anti_hardcoding"]["flagged"] is False
    assert p2.name == "P_cegis" and len(s2) == 5

    # Explicit opt-out keeps the legacy Pareto-only behaviour (documents the switch).
    _, _, _, info3 = _try_cegis_repair(task, parent, parent_pass, fails, tests, repair_fn=lambda *a: hacked,
                                       anti_hardcoding=False, **kw)
    assert info3["accepted"] is True and "anti_hardcoding" not in info3


def test_p1_6_apex_engine_adds_no_sensitive_strings():
    src = (Path(__file__).resolve().parents[1] / "fn_adapter" / "apex_engine.py").read_text(encoding="utf-8")
    added_api = ("BackendCapabilities", "sanitize_chat_payload", "evaluate_pareto_cegis_acceptance_guarded")
    assert all(a in src for a in added_api)
    # Generic host / secret patterns only (no user-specific names are embedded in the repository).
    sensitive = {
        "windows_profile_path": r"[A-Za-z]:\\+Users\\+",
        "posix_home_path": r"/home/[A-Za-z]",
        "email_address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}",
        "api_key_literal": r"\bsk-[A-Za-z0-9_-]{6,}",
        "private_ipv4": r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b",
    }
    for name, pat in sensitive.items():
        assert re.search(pat, src) is None, name
