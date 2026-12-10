"""Unit and integration tests for active Layer-0 proxy, proxy_server, and eval_harness."""

from __future__ import annotations

import copy
import http.server
import io
import json
import re
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from types import SimpleNamespace

import pytest

from fn_adapter import proxy_server
from fn_adapter.eval_harness import TaskResult, evaluate_paired_ab, family_clustered_relative_ci
from fn_adapter.proxy import (
    ProxyPolicyConfig,
    apply_request_policy,
    compact_log_copy,
    normalize_agent_profile,
    repair_tool_call_arguments,
    request_allows_tools,
)
from fn_adapter.proxy_server import RAW_HEADER, ProxyState, make_handler


def test_proxy_detects_loops_without_changing_model_messages() -> None:
    cfg = ProxyPolicyConfig(max_tool_output_chars=200, head_keep_chars=50, tail_keep_chars=50, loop_repeat_threshold=2)

    plain = {"messages": [{"role": "user", "content": "안녕하세요"}]}
    out_plain, tel_plain = apply_request_policy(plain, cfg)
    assert out_plain == plain
    assert tel_plain.compacted_tool_messages == 0
    assert not tel_plain.loop_breaker_triggered

    big_stdout = "LINE\n" * 200
    agent_req = {
        "tools": [{"type": "function", "function": {"name": "bash"}}],
        "messages": [
            {"role": "user", "content": "Fix parser"},
            {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": big_stdout},
            {"role": "assistant", "tool_calls": [{"id": "b", "function": {"name": "bash", "arguments": '{ "cmd": "pytest" }'}}]},
            {"role": "tool", "tool_call_id": "b", "content": "still failing"},
        ],
    }
    raw_store = {}
    out_req, tel = apply_request_policy(agent_req, cfg, raw_store=raw_store)
    assert out_req == agent_req
    assert tel.compacted_tool_messages == 0
    assert raw_store == {}
    assert not tel.loop_breaker_triggered
    agent_req["messages"][-1]["content"] = big_stdout
    original = copy.deepcopy(agent_req)
    out_req, tel = apply_request_policy(agent_req, cfg, raw_store=raw_store)
    assert tel.loop_breaker_triggered
    assert tel.loop_signature == 'bash:{"cmd":"pytest"}'
    assert agent_req == out_req == original
    assert "fn-proxy compacted" in compact_log_copy(agent_req, cfg)["messages"][-1]["content"]
    assert agent_req == original
    for overrides in ({"tools": []}, {"tool_choice": "none"}, {}):
        off = {**agent_req, **overrides}
        if not overrides:
            del off["tools"]
        assert not request_allows_tools(off)
        out_req, tel = apply_request_policy(off, cfg)
        assert out_req == off
        assert not tel.loop_breaker_triggered


@pytest.mark.parametrize(("model", "headers", "agent"), [
    ("qwen3.8-fn-agent", {}, True), ("custom-agent", {}, True),
    ("qwen", {"x-Fn-PrOfIlE": " AgEnT "}, True), ("qwen", {}, False),
])
def test_agent_budget_defaults_and_caller_priority(model, headers, agent) -> None:
    req = {"model": model, "tools": [{"type": "function"}], "messages": []}
    cfg = ProxyPolicyConfig(agent_default_reasoning_effort="low", agent_default_thinking_budget=256)
    assert normalize_agent_profile(req, headers) == (agent, "agent" if agent else "default")
    assert apply_request_policy(req, ProxyPolicyConfig(), headers=headers)[0] == req
    defaults = {"reasoning_effort": "low", "thinking_budget": 256} if agent else {}
    assert apply_request_policy(req, cfg, headers=headers)[0] == {**req, **defaults}
    for override in ({"thinking_budget": 0}, {"reasoning_effort": None}, {"reasoning_effort": "high"}):
        out, _ = apply_request_policy({**req, **override}, cfg, headers=headers)
        assert out == {**req, **defaults, **override}
    off = {**req, "tool_choice": "none"}
    assert apply_request_policy(off, cfg, headers=headers)[0] == off


def test_repair_tool_call_arguments() -> None:
    resp = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [
                        {"function": {"name": "edit", "arguments": '```json\n{"path": "a.py",}\n```'}}
                    ]
                },
            }
        ]
    }
    fixed, count = repair_tool_call_arguments(resp)
    assert count == 1
    assert fixed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"path": "a.py"}'


@pytest.mark.parametrize(("reason", "name", "args", "expected"), [
    ("tool_calls", "f", '{"a":1,}', '{"a":1}'),
    ("tool_calls", "f", '{"a":1,', '{"a":1,'),
    ("tool_calls", "f", '{"a":"oops",}', '{"a":"oops",}'),
    ("tool_calls", "f", '{"a":2,"a":1,}', '{"a":2,"a":1,}'),
    ("tool_calls", "f", '[1,]', '[1,]'),
    ("tool_calls", "unknown", '{"a":1,}', '{"a":1,}'),
    ("length", "f", '{"a":1,}', '{"a":1,}'),
    (None, "f", '{"a":1,}', '{"a":1,}'),
    ("stop", "f", '{"a":1,}', '{"a":1,}'),
    ("content_filter", "f", '{"a":1,}', '{"a":1,}'),
])
def test_repair_requires_declared_schema_and_completed_choice(reason, name, args, expected) -> None:
    schema = {"f": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}
    choice = {"finish_reason": reason, "message": {"tool_calls": [{"function": {"name": name, "arguments": args}}]}}
    fixed, count = repair_tool_call_arguments({"choices": [choice]}, schema)
    assert fixed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == expected
    assert count == int(expected != args)


def test_raw_scopes_expire_and_evict_oldest(monkeypatch) -> None:
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(proxy_server, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(proxy_server, "RAW_MAX_BYTES", 8)
    state = ProxyState("http://127.0.0.1", "", ProxyPolicyConfig())
    first = state.publish_raw({"id": "test"}, 4)
    assert state.read_raw(first, "id") == "test"
    second = state.publish_raw({"id": "longer"}, 6)
    assert state.read_raw(first, "id") is None
    assert state.read_raw(second, "id") == "longer"
    clock.now += proxy_server.RAW_TTL_SECONDS
    assert state.read_raw(second, "id") is None
    assert state.raw_bytes == 0


def test_http_proxy_server_passthrough_and_repair() -> None:
    received = []
    upstream_bodies = []
    upstream_responses = []

    class FakeStrata(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            upstream_bodies.append(self.rfile.read(n))
            req = json.loads(upstream_bodies[-1])
            received.append(req)
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    {"choices": [{"index": 0, "delta": {"content": "한글"}}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{
                        "index": 0, "id": "call_1", "type": "function",
                        "function": {"name": "bash", "arguments": '```json\n{"cmd": "x,}쪼'},
                    }]}}]},
                    {"choices": [{"index": 0, "finish_reason": "tool_calls", "delta": {"tool_calls": [{
                        "index": 0, "function": {"arguments": '개",}\n```'},
                    }]}}]},
                    {"choices": [], "usage": {"completion_tokens": 8}},
                ]
                stream = b"".join(
                    ("data: " + json.dumps(event, ensure_ascii=False) + "\r\n\r\n").encode()
                    for event in events
                ) + b"data: [DONE]\r\n\r\n"
                upstream_responses.append(stream)
                for i in range(0, len(stream), 3):
                    self.wfile.write(stream[i:i + 3])
                    self.wfile.flush()
                return
            resp = {
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {"function": {"name": "bash", "arguments": '```json\n{"cmd": "pytest -q",}\n```'}}
                            ],
                        },
                    }
                ],
            }
            body = json.dumps(resp).encode("utf-8")
            upstream_responses.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeStrata)
    up_port = upstream.server_address[1]
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    state = ProxyState(
        upstream_url=f"http://127.0.0.1:{up_port}",
        api_key="dummy",
        policy=ProxyPolicyConfig(mode="a_harness", enable_tool_output_compaction=True,
                                 max_tool_output_chars=150, head_keep_chars=40, tail_keep_chars=40,
                                 agent_default_thinking_budget=256),
    )
    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    px_port = proxy.server_address[1]
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    try:
        payload = {
            "model": "qwen3.8-flash-next-iq3_s-dual",
            "tools": [{"type": "function", "function": {"name": "bash"}}],
            "messages": [
                {"role": "user", "content": "check"},
                {"role": "tool", "content": "X" * 400},
            ],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode("utf-8"))
            scope = r.headers[RAW_HEADER]
        assert body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"cmd": "pytest -q"}'
        assert len(received[0]["messages"][1]["content"]) < 300
        assert "fn-proxy compacted" in received[0]["messages"][1]["content"]
        handle = re.search(r"handle=(\w+)", received[0]["messages"][1]["content"])[1]
        raw_url = f"http://127.0.0.1:{px_port}/fn-proxy/raw/{handle}"
        with pytest.raises(urllib.error.HTTPError) as err_info:
            urllib.request.urlopen(raw_url, timeout=5)
        assert err_info.value.code == 404
        with urllib.request.urlopen(urllib.request.Request(raw_url, headers={RAW_HEADER: scope}), timeout=5) as r:
            assert json.load(r)["content"] == "X" * 400

        with urllib.request.urlopen(f"http://127.0.0.1:{px_port}/fn-proxy/stats", timeout=5) as r2:
            st = json.loads(r2.read().decode("utf-8"))
        assert st["stats"]["requests_agent"] == 1
        assert st["stats"]["compacted_messages"] == 1
        assert st["stats"]["repaired_tool_calls"] == 1

        payload["stream"] = True
        streaming_request = urllib.request.Request(req.full_url, data=json.dumps(payload).encode(), method="POST")
        with urllib.request.urlopen(streaming_request, timeout=5) as r:
            assert r.headers[RAW_HEADER] != scope
            lines = r.read().decode().splitlines()
        assert "data: [DONE]" in lines
        events = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
        choices = [choice for event in events for choice in event["choices"]]
        assert any(choice["delta"].get("content") == "한글" for choice in choices)
        finish_at = next(i for i, choice in enumerate(choices) if choice.get("finish_reason") == "tool_calls")
        arguments = "".join(
            call["function"].get("arguments", "")
            for choice in choices[:finish_at] for call in choice["delta"].get("tool_calls", [])
        )
        assert json.loads(arguments) == {"cmd": "x,}쪼개"}
        assert events[-1]["usage"]["completion_tokens"] == 8
        assert state.stats["repaired_tool_calls"] == 2

        history = [{"role": "user", "content": "도구 이력"}]
        for call_id in ("a", "b"):
            history.extend([
                {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                    "name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": call_id, "content": "X" * 400},
            ])
        for tools in ({}, {"tools": []}, {"tools": payload["tools"], "tool_choice": "none"}):
            for stream in (True, False):
                off = {**tools, "model": "qwen3.8-fn-agent", "messages": history, "stream": stream}
                original = json.dumps(off, ensure_ascii=False, indent=2).encode() + b"\n"
                request = urllib.request.Request(req.full_url, data=original, headers={"X-FN-Profile": "agent"})
                with urllib.request.urlopen(request, timeout=5) as r:
                    assert r.read() == upstream_responses[-1]
                    assert RAW_HEADER not in r.headers
                assert upstream_bodies[-1] == original
        assert state.stats["requests_plain"] == 6
        assert state.stats["repaired_tool_calls"] == 2
        assert state.stats["loop_breakers_triggered"] == 0

        state.policy.mode = "a_pure"
        request = urllib.request.Request(req.full_url, data=json.dumps(payload).encode(),
                                         headers={"x-fn-profile": "AGENT"})
        with urllib.request.urlopen(request, timeout=5) as r:
            r.read()
            assert RAW_HEADER not in r.headers
        assert received[-1] == {**payload, "thinking_budget": 256}
    finally:
        proxy.shutdown()
        upstream.shutdown()
        proxy.server_close()
        upstream.server_close()


@pytest.mark.parametrize("ending", ["length", "stop", "content_filter", "[DONE]", "EOF", "tool_calls"])
@pytest.mark.parametrize("arguments", ['{"a":1,', '{"a":1,}'])
def test_stream_repair_requires_completed_choice(ending, arguments) -> None:
    def event(choice):
        return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"

    frames = event({"index": 0, "delta": {"tool_calls": [
        {"index": 1, "function": {"arguments": arguments, "name": "test"}}]}})
    if ending not in ("EOF", "[DONE]"):
        frames += event({"index": 0, "delta": {}, "finish_reason": ending})
    if ending != "EOF":
        frames += b"data: [DONE]\n\n"
    repair = proxy_server._StreamingToolRepair({"test": {"required": ["a"]}})
    wire = b"".join(repair.forward(io.BytesIO(frames)))
    choices = [c for line in wire.splitlines() if line.startswith(b"data: {")
               for c in json.loads(line[6:])["choices"]]
    actual = "".join(call["function"]["arguments"] for c in choices for call in c["delta"].get("tool_calls", []))
    fixed = ending == "tool_calls" and arguments.endswith("}")
    assert actual == ('{"a":1}' if fixed else arguments)
    assert repair.repaired == int(fixed)


def test_interleaved_stream_validates_each_call_and_each_choice() -> None:
    def call(index, **fields):
        return {"index": index, "function": fields}

    def choice(index, *calls, finish=None):
        return {"index": index, "delta": {"tool_calls": calls}, "finish_reason": finish}

    events = [
        [choice(0, call(0, name="rea", arguments='{"path":'), call(1, name="read", arguments='{"path":')),
         choice(1, call(0, name="read", arguments='{"path":"same",}'))],
        [choice(1, finish="length"),
         choice(0, call(0, name="d", arguments='"same",}'), call(1, arguments='12,}'), finish="tool_calls")],
    ]
    frames = b"".join(b"data: " + json.dumps({"choices": choices}).encode() + b"\n\n" for choices in events)
    repair = proxy_server._StreamingToolRepair({"read": {"properties": {"path": {"type": "string"}}}})
    args = {}
    finished = set()
    for frame in repair.forward(io.BytesIO(frames)):
        for c in json.loads(frame[6:])["choices"]:
            idx = c["index"]
            assert idx not in finished
            for tc in c["delta"].get("tool_calls", []):
                key = idx, tc["index"]
                args[key] = args.get(key, "") + tc["function"].get("arguments", "")
            if c.get("finish_reason") is not None:
                finished.add(idx)
    assert args == {(0, 0): '{"path":"same"}', (0, 1): '{"path":12,}', (1, 0): '{"path":"same",}'}
    assert finished == {0, 1}
    assert repair.repaired == 1


@pytest.mark.optional_numpy
def test_family_bootstrap_keeps_twins_paired_and_equal_weights() -> None:
    pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
    records = [dict(family=f, task_id=(f, twin), seed=s, base=True, cand=f % 2)
               for f in range(12) for twin in range(4) for s in range(3)]
    clustered = family_clustered_relative_ci(records)
    independent = family_clustered_relative_ci(records, cluster_key="task_id")
    assert clustered["status"] == "OK" and clustered["relative_gain"] == -0.5
    assert clustered["ci90"][0] == clustered["lower95"] < independent["lower95"]
    assert clustered["ci90"][1] > independent["ci90"][1]
    repeats = [{**records[0], "seed": 100 + i} for i in range(20)]
    assert family_clustered_relative_ci(records + repeats) == clustered
    for degenerate in ([{**r, "base": 0} for r in records], [{**r, "cand": True} for r in records],
                       [{**r, "stratum": r["cand"]} for r in records]):
        result = family_clustered_relative_ci(degenerate)
        assert result["status"] == "INCONCLUSIVE" and result["lower95"] is None
    base = [TaskResult(str(r["task_id"]), bool(r["base"]), 1, 1, 1.0, seed=r["seed"],
                       family=str(r["family"])) for r in records]
    cand = [replace(b, passed=bool(r["cand"])) for b, r in zip(base, records)]
    report = evaluate_paired_ab(base, cand)
    assert report["family_clustered"] == clustered
    assert report["relative_gain_lower95_pct"] == round(100 * clustered["lower95"], 2)


@pytest.mark.optional_numpy
def test_eval_harness_kill_gates_and_goal_tiers() -> None:
    pytest.importorskip("numpy", reason="optional dependency `numpy` not installed (pip install 'flotris[dev]')")
    base = [
        TaskResult(f"t{i}", passed=(i < 50), tool_calls=20, output_tokens=3000, wall_seconds=40.0,
                   premature_stop=False, decode_tok_s=30.0, mtp_acceptance=0.80, seed=42)
        for i in range(100)
    ]
    adap = [
        TaskResult(f"t{i}", passed=(i < 58), tool_calls=14, output_tokens=2200, wall_seconds=30.0,
                   premature_stop=False, decode_tok_s=29.5, mtp_acceptance=0.78, seed=42)
        for i in range(100)
    ]
    guardrails = [
        replace(base[i % len(base)], task_id=f"{suite}-{i}", suite=suite)
        for suite in ("general", "long_context") for i in range(650)
    ]
    rep = evaluate_paired_ab(base + guardrails, adap + guardrails, base_code_drift_pp=0.1)
    assert rep["gate_passed"] is True
    assert rep["pass_delta_pp"] == 8.0
    assert rep["goal_tier"] == "MIN_GOAL_5PCT_MET"
    assert rep["tool_reduction_all_pct"] == 30.0

    slow = [
        replace(adap[i], passed=(i < 60), wall_seconds=50.0, decode_tok_s=25.0)
        for i in range(100)
    ]
    rep_slow = evaluate_paired_ab(base, slow)
    assert rep_slow["gate_passed"] is False
    assert any("decode tok/s" in f for f in rep_slow["failures"])
    missing = evaluate_paired_ab(base + guardrails, [replace(adap[0], mtp_acceptance=None), *adap[1:], *guardrails],
                                 base_code_drift_pp=0.1)
    assert missing["gate_passed"] is False
    assert missing["goal_tier"] == "INCONCLUSIVE"
    tied = [replace(r, task_id=f"{j}-{r.task_id}") for j in range(4) for r in base]
    assert evaluate_paired_ab(tied + guardrails, tied + guardrails, base_code_drift_pp=0.1)["goal_tier"] == "BELOW_MIN"
    with pytest.raises(ValueError, match="task_ids differ"):
        evaluate_paired_ab(base, adap[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_paired_ab(base, adap + [adap[0]])
