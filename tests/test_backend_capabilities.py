"""Tests for the model-agnostic `BackendCapabilities` protocol and zero loop-field leakage.

Qwen 3.8 Looped must keep its exact loop payloads; `Qwen4-35B-A3B` (non-looped MoE on vanilla
Strata / vLLM / llama.cpp) must never receive `loop_passes`, `super_scale` or `loop_cd_omega` from
`repo_apex`, `cross_verify_plugin`, `proxy` / `proxy_server`, or `upstream_bench_runner`.
"""

from __future__ import annotations

import http.server
import io
import json
from pathlib import Path
import threading
import urllib.request

import pytest

from fn_adapter.backend_capabilities import (
    KNOWN_FAMILIES,
    BackendCapabilities,
    capabilities_for_family,
    classify_model_family,
    infer_backend_capabilities,
    sanitize_chat_payload,
)

QWEN38 = "qwen3.8-flash-next-iq3_s-dual"
QWEN4 = "Qwen4-35B-A3B"
LOOP_FIELDS = ("loop_passes", "super_scale", "loop_cd_omega", "fn_loop_delegate", "experimental_speed_projection")


def _assert_no_loop_fields(body: dict) -> None:
    leaked = [k for k in LOOP_FIELDS if k in body]
    assert not leaked, f"loop fields leaked to non-looped backend: {leaked}"


# --------------------------------------------------------------------------------------------------
# Inference & sanitisation
# --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("model", "family", "source"),
    [
        (QWEN38, "qwen38_looped", "rule"),
        ("Qwen3.8-Flash-Next", "qwen38_looped", "rule"),
        ("qwen3.8-fn-agent", "qwen38_looped", "rule"),
        (QWEN4, "qwen4_moe", "rule"),
        ("qwen4-235b-a22b", "qwen4_moe", "rule"),
        ("Qwen/Qwen3-32B", "qwen3_hybrid", "rule"),
        ("qwen3-8b", "qwen3_hybrid", "rule"),  # dense Qwen3 8B is NOT Qwen 3.8
        ("gpt-4o-mini", "openai_generic", "rule"),
        ("deepseek-v3", "openai_generic", "rule"),
        ("Flash-Next-IQ3_S", "qwen38_looped", "rule"),
        ("my-looped-model", "qwen38_looped", "rule"),
        # Unknown ids default to the SAFE openai_generic family (v0.2.0-beta.1).
        ("qwen-agent", "openai_generic", "unknown_default"),
        ("m", "openai_generic", "unknown_default"),
        ("", "openai_generic", "unknown_default"),
    ],
)
def test_classify_model_family(model, family, source):
    assert classify_model_family(model) == (family, source)


def test_family_defaults_and_candidate_profiles():
    q38 = infer_backend_capabilities(QWEN38)
    assert (q38.model_family, q38.supports_loop_passes, q38.supports_super_scale, q38.supports_loop_cd_omega) == (
        "qwen38_looped", True, True, True)
    assert q38.max_loop_passes == 3 and q38.default_verify_passes == 2 and q38.is_looped
    apex = q38.apex_profiles()
    assert [p["name"] for p in apex] == ["A_base", "B_cd", "C_div"]
    assert (apex[0]["loop_passes"], apex[1]["loop_passes"], apex[1]["loop_cd_omega"], apex[2]["temperature"]) == (2, 3, 0.15, 0.65)
    assert any(p["name"] == "B_super" and p["super_scale"] == 1.0 for p in q38.candidate_profiles)

    q4 = infer_backend_capabilities(QWEN4)
    assert (q4.model_family, q4.supports_loop_passes, q4.supports_super_scale, q4.supports_loop_cd_omega) == (
        "qwen4_moe", False, False, False)
    assert q4.supports_enable_thinking_kwarg is True and q4.max_loop_passes == 1 and q4.default_verify_passes is None
    assert [p["temperature"] for p in q4.apex_profiles()] == [0.0, 0.35, 0.70]
    for prof in q4.candidate_profiles:
        assert not {"loop_passes", "super_scale", "loop_cd_omega"} & set(prof)
    assert set(KNOWN_FAMILIES) == {"qwen38_looped", "qwen4_moe", "qwen3_hybrid", "openai_generic"}


def test_explicit_overrides_and_validation():
    forced = infer_backend_capabilities(QWEN38, explicit={"model_family": "qwen4_moe"})
    assert forced.model_family == "qwen4_moe" and forced.inferred_by == "explicit_family"
    assert infer_backend_capabilities(QWEN4, explicit={"model_family": "auto"}).model_family == "qwen4_moe"
    custom = infer_backend_capabilities(QWEN38, explicit={"supports_super_scale": False})
    assert custom.supports_loop_passes and not custom.supports_super_scale and custom.inferred_by == "rule+overrides"
    no_loops = infer_backend_capabilities(QWEN38, explicit={"supports_loop_passes": False})
    assert no_loops.default_verify_passes is None and no_loops.max_loop_passes == 1
    with pytest.raises(ValueError, match="Unknown BackendCapabilities override"):
        infer_backend_capabilities(QWEN38, explicit={"loop_passes": 2})
    with pytest.raises(ValueError, match="Unknown backend family"):
        infer_backend_capabilities(QWEN38, explicit={"model_family": "llama99"})
    with pytest.raises(TypeError):
        infer_backend_capabilities(QWEN38, explicit={"supports_loop_passes": "yes"})
    with pytest.raises(ValueError):
        infer_backend_capabilities(QWEN38, explicit={"max_loop_passes": 0})
    assert capabilities_for_family("OPENAI_GENERIC").model_family == "openai_generic"


def _full_body(model: str) -> dict:
    return {
        "model": model, "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "seed": 42,
        "loop_passes": 3, "super_scale": 1.0, "loop_cd_omega": 0.15, "fn_loop_delegate": True,
        "experimental_speed_projection": False, "chat_template_kwargs": {"enable_thinking": True},
    }


def test_sanitize_keeps_qwen38_payload_exactly_and_never_mutates_input():
    body = _full_body(QWEN38)
    snapshot = json.loads(json.dumps(body))
    out, hdr = sanitize_chat_payload(body, infer_backend_capabilities(QWEN38), headers={"X-FN-Loop-Delegate": "1"})
    assert out == snapshot and hdr == {"X-FN-Loop-Delegate": "1"}
    assert body == snapshot and out is not body


def test_sanitize_strips_all_loop_fields_for_qwen4_and_generic():
    body = _full_body(QWEN4)
    out, hdr = sanitize_chat_payload(body, infer_backend_capabilities(QWEN4), headers={"x-fn-loop-delegate": "1", "X-Trace": "t"})
    _assert_no_loop_fields(out)
    assert out["chat_template_kwargs"] == {"enable_thinking": True}  # Qwen4 template supports it
    assert hdr == {"X-Trace": "t"}
    assert body["loop_passes"] == 3  # input untouched

    gen, _ = sanitize_chat_payload(_full_body("gpt-4o"), infer_backend_capabilities("gpt-4o"))
    _assert_no_loop_fields(gen)
    assert "chat_template_kwargs" not in gen  # only key removed -> whole dict dropped
    gen2, _ = sanitize_chat_payload({**_full_body("gpt-4o"), "chat_template_kwargs": {"enable_thinking": False, "x": 1}},
                                    infer_backend_capabilities("gpt-4o"))
    assert gen2["chat_template_kwargs"] == {"x": 1}

    partial = BackendCapabilities("custom", True, False, False, True, 3, 2)
    out_p, _ = sanitize_chat_payload(_full_body(QWEN38), partial)
    assert out_p["loop_passes"] == 3 and "super_scale" not in out_p and "loop_cd_omega" not in out_p


# --------------------------------------------------------------------------------------------------
# upstream_bench_runner: zero leakage through call_openai_chat (real HTTP body capture)
# --------------------------------------------------------------------------------------------------

class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _capture_urlopen(monkeypatch, sink: list, content: str = "```python\nprint(1)\n```"):
    def _fake(req, timeout=None):
        sink.append({"body": json.loads(req.data.decode("utf-8")), "headers": {k.lower(): v for k, v in req.header_items()}})
        payload = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                   "usage": {"completion_tokens": 3, "prompt_tokens": 2}}
        return _FakeResp(json.dumps(payload).encode("utf-8"))

    from fn_adapter import http_security

    monkeypatch.setattr(http_security._SAFE_OPENER, "open", _fake)


def test_upstream_call_openai_chat_zero_leakage_for_qwen4_and_exact_qwen38(monkeypatch):
    import fn_adapter.upstream_bench_runner as ubr

    sink: list = []
    _capture_urlopen(monkeypatch, sink)
    msgs = [{"role": "user", "content": "x"}]
    for arm in ubr.ARM_PRESETS.values():
        ubr.call_openai_chat(base_url="http://u", model=QWEN4, api_key="k", messages=msgs, max_tokens=8,
                             enable_thinking=True, arm=arm)
    for rec in sink:
        _assert_no_loop_fields(rec["body"])
        assert "x-fn-loop-delegate" not in rec["headers"]
        assert rec["body"]["chat_template_kwargs"] == {"enable_thinking": True}
    sink.clear()
    ubr.call_openai_chat(base_url="http://u", model=QWEN38, api_key="", messages=msgs, max_tokens=8,
                         enable_thinking=True, arm=ubr.ARM_PRESETS["T3_cd"])
    b = sink[0]["body"]
    assert (b["loop_passes"], b["super_scale"], b["loop_cd_omega"]) == (3, 0.0, 0.15)
    assert sink[0]["headers"]["x-fn-loop-delegate"] == "1"
    sink.clear()
    ubr.call_openai_chat(base_url="http://u", model=QWEN38, api_key="", messages=msgs, max_tokens=8,
                         enable_thinking=False, arm=ubr.ARM_PRESETS["proxy_default"])
    assert "loop_passes" not in sink[0]["body"] and "super_scale" not in sink[0]["body"]


def test_upstream_apex_plan_qwen38_exact_and_qwen4_temperature_diverse():
    import fn_adapter.upstream_bench_runner as ubr

    plan38 = ubr.apex_candidate_plan(infer_backend_capabilities(QWEN38))
    assert [(n, a, s.name, sd) for n, a, s, sd in plan38] == [
        ("A_base", "T2", "T2", 42), ("B_cd", "T3_cd", "T3_cd", 42), ("C_div", "C_div", "C_div", 101)]
    assert all(s is ubr.ARM_PRESETS[a] for _, a, s, _ in plan38)
    plan4 = ubr.apex_candidate_plan(infer_backend_capabilities(QWEN4))
    assert [n for n, *_ in plan4] == ["A_anchor", "B_analytical", "C_diverse"]
    assert [s.temperature for _, _, s, _ in plan4] == [0.0, 0.35, 0.70]
    assert all(s.loop_passes is None and s.super_scale is None and s.loop_cd_omega == 0.0 for _, _, s, _ in plan4)
    ok, why = ubr.arm_supported_by_backend(ubr.ARM_PRESETS["T3_cd"], infer_backend_capabilities(QWEN4))
    assert not ok and "loop_passes=3" in why
    assert ubr.arm_supported_by_backend(ubr.ARM_PRESETS["T1"], infer_backend_capabilities(QWEN4)) == (True, "")


def test_upstream_apex_qwen4_end_to_end_zero_leakage(monkeypatch):
    """Every HTTP call made by a Qwen4 APEX item (3 candidates + CEGIS) is loop-field free."""
    import fn_adapter.upstream_bench_runner as ubr

    sink: list = []
    _capture_urlopen(monkeypatch, sink, content="```python\nprint(int(input()) * 2)\n```")
    item = {
        "i": 0, "task_id": "t", "question_content": "double", "starter_code": "",
        "public_test_cases": json.dumps([{"input": "2\n", "output": "4\n", "testtype": "stdin"},
                                         {"input": "3\n", "output": "7\n", "testtype": "stdin"}]),
        "private_test_cases": json.dumps([]),
    }
    res = ubr.run_single_item_apex_coding("livecodebench", item, base_url="http://u", model=QWEN4, api_key="")
    assert res["backend_family"] == "qwen4_moe"
    assert set(res["candidate_audit"]) >= {"A_anchor", "B_analytical", "C_diverse"}
    assert res["cegis"]["attempted"] is True  # 1/2 public -> CEGIS call happened
    assert len(sink) == 4
    assert [rec["body"]["temperature"] for rec in sink[:3]] == [0.0, 0.35, 0.70]
    for rec in sink:
        _assert_no_loop_fields(rec["body"])
        assert "x-fn-loop-delegate" not in rec["headers"]


def test_upstream_cli_rejects_loop_arms_on_non_looped_backend(monkeypatch):
    import sys as _sys
    import fn_adapter.upstream_bench_runner as ubr

    monkeypatch.setattr(_sys, "argv", ["x", "--model", QWEN4, "--suites", "livecodebench", "--arms", "T1,T3_cd", "--out", "o"])
    with pytest.raises(ValueError, match="not meaningful on backend family 'qwen4_moe'"):
        ubr.main()


# --------------------------------------------------------------------------------------------------
# cross_verify_plugin + repo_apex
# --------------------------------------------------------------------------------------------------

def test_cross_verify_post_chat_completion_sanitizes_by_model(monkeypatch):
    from fn_adapter import cross_verify_plugin as cvp

    sink: list = []
    _capture_urlopen(monkeypatch, sink)
    cvp._post_chat_completion(base_url="http://u", api_key="", body=_full_body(QWEN4), headers={"X-FN-Loop-Delegate": "1"})
    _assert_no_loop_fields(sink[-1]["body"])
    assert "x-fn-loop-delegate" not in sink[-1]["headers"]
    cvp._post_chat_completion(base_url="http://u", api_key="", body=_full_body(QWEN38))
    assert sink[-1]["body"] == _full_body(QWEN38)
    # Explicit caps win over the model id.
    cvp._post_chat_completion(base_url="http://u", api_key="", body=_full_body(QWEN38), caps=capabilities_for_family("qwen4_moe"))
    _assert_no_loop_fields(sink[-1]["body"])


def test_cross_verify_test_generation_and_cegis_bodies(monkeypatch):
    from fn_adapter import cross_verify_plugin as cvp
    from fn_adapter.bench_realistic import PUBLIC, RealisticTask

    sink: list = []
    _capture_urlopen(monkeypatch, sink, content="NO_BUG")
    task = RealisticTask("t", "f", "p", {"src/a.py": "x = 1\n", PUBLIC: "def test_a():\n    pass\n", "docs/spec.md": "s"},
                         "", {}, 1, 0)
    for model in (QWEN4, QWEN38):
        cvp.generate_spec_tests_via_http(task, base_url="http://u", model=model)
        cvp.generate_metamorphic_tests_via_http(task, base_url="http://u", model=model)
        cvp.generate_differential_tests_via_http(task, {"src/a.py": "x = 2\n"}, {"src/a.py": "x = 3\n"}, base_url="http://u", model=model)
        cvp.cegis_repair_patch_via_http(task, {"src/a.py": "x = 2\n"}, [cvp.TestOutcome("t", False, "E", "def test_t(): pass")],
                                        base_url="http://u", model=model)
    q4, q38 = sink[:4], sink[4:]
    for rec in q4:
        _assert_no_loop_fields(rec["body"])
    for rec in q38:
        assert rec["body"]["loop_passes"] == 2 and rec["body"]["super_scale"] == 0.0


def test_repo_apex_bodies_respect_backend_caps(tmp_path: Path, monkeypatch):
    import fn_adapter.repo_apex as ra

    seen: list[dict] = []

    def _fake_post(*, base_url, api_key, body, timeout_s=180.0, caps=None, usage_sink=None, headers=None):
        seen.append(dict(body))
        return "```python\ndef test_ok():\n    assert True\n```"

    monkeypatch.setattr(ra, "_post_chat_completion", _fake_post)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")
    fail = [ra.TestOutcome("t", False, "AssertionError", "def test_t():\n    assert False\n")]
    for model, fam in ((QWEN4, None), (QWEN38, "qwen4_moe"), (QWEN38, None)):
        caps = ra.resolve_backend_caps(model, backend_family=fam)
        ra.generate_repo_spec_tests_via_http({"rendered": "spec"}, base_url="http://u", model=model, caps=caps)
        ra.generate_repo_spec_tests_via_http({"rendered": "spec"}, base_url="http://u", model=model, metamorphic=True, caps=caps)
        ra.generate_repo_diff_tests_via_http(tmp_path, "issue", {"src/m.py": "x = 2\n"}, {"src/m.py": "x = 3\n"},
                                             base_url="http://u", model=model, caps=caps)
        ra.cegis_repair_repo_via_http(tmp_path, "issue", {"src/m.py": "x = 2\n"}, fail, base_url="http://u", model=model, caps=caps)
    assert len(seen) == 12
    for b in seen[:8]:  # Qwen4 inferred + Qwen3.8 forced to qwen4_moe
        _assert_no_loop_fields(b)
    for b in seen[8:]:
        assert b["loop_passes"] == 2 and "super_scale" not in b
    # Default inference path (no caps argument) on a Qwen4 id also strips.
    ra.generate_repo_spec_tests_via_http({"rendered": "spec"}, base_url="http://u", model=QWEN4)
    _assert_no_loop_fields(seen[-1])


def test_repo_apex_verify_uses_backend_family_for_generation(tmp_path: Path, monkeypatch):
    import subprocess
    import sys as _sys
    import fn_adapter.repo_apex as ra

    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "m.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    (repo / "tests" / "test_p.py").write_text("from m import f\ndef test_p():\n    assert f(1) == 2\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    seen: list[dict] = []

    def _fake_post(*, base_url, api_key, body, timeout_s=180.0, caps=None, usage_sink=None, headers=None):
        seen.append(dict(body))
        return "```python\nfrom m import f\ndef test_g():\n    assert f(2) == 3\n```"

    monkeypatch.setattr(ra, "_post_chat_completion", _fake_post)
    cands = [ra.RepoCandidate("a", edits={"src/m.py": "def f(x):\n    return x + 1\n"}),
             ra.RepoCandidate("b", edits={"src/m.py": "def f(x):\n    return 1 + x\n"})]
    ra.verify_repo_candidates(repo, "f adds one", cands, test_cmd=[_sys.executable, "-m", "pytest", "-q"],
                              model=QWEN38, backend_family="qwen4_moe", enable_cegis=False)
    assert seen and all(not any(k in b for k in LOOP_FIELDS) for b in seen)


# --------------------------------------------------------------------------------------------------
# proxy + proxy_server
# --------------------------------------------------------------------------------------------------

def _tool_req(model: str, **extra) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "fix"}, {"role": "tool", "tool_call_id": "t", "content": "AssertionError"}],
        "tools": [{"type": "function", "function": {"name": "run", "parameters": {"type": "object"}}}],
        **extra,
    }


def test_proxy_policy_strips_injected_loop_fields_only_for_non_looped_models():
    from fn_adapter.proxy import ProxyPolicyConfig, apply_request_policy

    cfg = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=0.5, plain_default_loop_passes=2)
    legacy = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=0.5, plain_default_loop_passes=2,
                               backend_family=None)
    hdr = {"X-FN-Loop-Delegate": "1"}

    out4, tel4 = apply_request_policy(_tool_req(QWEN4, loop_cd_omega=0.15), cfg, headers=hdr)
    _assert_no_loop_fields(out4)
    assert set(tel4.stripped_backend_fields) >= {"loop_passes", "super_scale", "loop_cd_omega"}
    assert tel4.adaptive_loop_passes is None and tel4.adaptive_super_scale is None
    plain4, _ = apply_request_policy({"model": QWEN4, "messages": [{"role": "user", "content": "hi"}]}, cfg)
    _assert_no_loop_fields(plain4)

    # Qwen 3.8 is byte-identical to the pre-capability behaviour; an unknown alias such as
    # `qwen-agent` defaults to openai_generic (loop fields stripped) unless the family is forced.
    forced = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=0.5, plain_default_loop_passes=2,
                               backend_family="qwen38_looped")
    for model, policy in ((QWEN38, cfg), ("qwen-agent", forced)):
        req = _tool_req(model)
        out_auto, tel_auto = apply_request_policy(req, policy, headers=hdr)
        out_legacy, tel_legacy = apply_request_policy(req, legacy, headers=hdr)
        assert out_auto == out_legacy and out_auto["loop_passes"] >= 2 and out_auto["super_scale"] == 0.5
        assert tel_auto.stripped_backend_fields == () and tel_auto.adaptive_reason == tel_legacy.adaptive_reason
    out_alias, tel_alias = apply_request_policy(_tool_req("qwen-agent"), cfg, headers=hdr)
    _assert_no_loop_fields(out_alias)
    assert {"loop_passes", "super_scale"} <= set(tel_alias.stripped_backend_fields)

    passthrough = {"model": QWEN38, "messages": [], "loop_passes": 2}
    same, _ = apply_request_policy(passthrough, ProxyPolicyConfig(enabled=False))
    assert same is passthrough
    # Even with the policy disabled, an unknown id (openai_generic default) never receives loop fields.
    disabled_unknown, _ = apply_request_policy({"model": "m", "messages": [], "loop_passes": 2},
                                               ProxyPolicyConfig(enabled=False))
    _assert_no_loop_fields(disabled_unknown)
    disabled_q4, _ = apply_request_policy({"model": QWEN4, "messages": [], "loop_passes": 2}, ProxyPolicyConfig(enabled=False))
    _assert_no_loop_fields(disabled_q4)


def test_proxy_omit_loop_passes_and_forced_family():
    from fn_adapter.proxy import ProxyPolicyConfig, apply_request_policy

    omit = ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=0.5, omit_loop_passes=True)
    out, tel = apply_request_policy(_tool_req(QWEN38, loop_cd_omega=0.15), omit, headers={"X-FN-Loop-Delegate": "1"})
    assert "loop_passes" not in out and "loop_cd_omega" not in out and out["super_scale"] == 0.5
    assert "loop_passes" in tel.stripped_backend_fields
    forced = ProxyPolicyConfig(plain_default_loop_passes=2, backend_family="qwen4_moe")
    out2, _ = apply_request_policy({"model": "local-alias", "messages": [{"role": "user", "content": "x"}]}, forced)
    _assert_no_loop_fields(out2)


class _CaptureUpstream(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        type(self).seen.append(raw)
        body = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve(handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_live_proxy_server_zero_leakage_to_non_looped_upstream():
    from fn_adapter.proxy import ProxyPolicyConfig
    from fn_adapter.proxy_server import ProxyState, make_handler

    _CaptureUpstream.seen = []
    up = _serve(_CaptureUpstream)
    try:
        for cfg in (ProxyPolicyConfig(enable_adaptive_superloop=True, adaptive_agent_super_scale=1.0),
                    ProxyPolicyConfig(enabled=False)):
            state = ProxyState(f"http://127.0.0.1:{up.server_address[1]}", "", cfg)
            px = _serve(make_handler(state))
            try:
                url = f"http://127.0.0.1:{px.server_address[1]}/v1/chat/completions"

                def _post(payload: dict, hdr: dict | None = None) -> None:
                    data = json.dumps(payload).encode()
                    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(hdr or {})})
                    with urllib.request.urlopen(req, timeout=10) as r:
                        assert r.status == 200

                n0 = len(_CaptureUpstream.seen)
                _post(_tool_req(QWEN4, loop_passes=3, loop_cd_omega=0.15), {"X-FN-Loop-Delegate": "1"})
                _post({"model": QWEN4, "messages": [{"role": "user", "content": "hi"}], "loop_passes": 2, "super_scale": 1.0})
                for raw in _CaptureUpstream.seen[n0:]:
                    _assert_no_loop_fields(json.loads(raw))
                # Plain Qwen 3.8 passthrough stays byte-identical.
                plain38 = json.dumps({"model": QWEN38, "messages": [{"role": "user", "content": "hi"}], "loop_passes": 2}).encode()
                req = urllib.request.Request(url, data=plain38, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10):
                    pass
                assert _CaptureUpstream.seen[-1] == plain38
                assert state.stats["backend_fields_stripped"] == 2
            finally:
                px.shutdown()
                px.server_close()
    finally:
        up.shutdown()
        up.server_close()
