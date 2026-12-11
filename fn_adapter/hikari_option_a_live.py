"""Live HTTP Backend and CLI runner for Option A 4-arm Bench-Realistic evaluation on Hikari Strata.

Connects `option_a_harness.run_option_a_arm` to an isolated Hikari Strata HTTP server
(and optional local `fn_adapter.proxy_server` in front of it) with:
  - Exact deployed Strata `openai_to_messages` + `ChatTemplate` + `ST.Tokenizer` prefill count
    (zero-token delta vs server `usage.prompt_tokens`), with `QwenPrompt` fallback,
  - Strict `timeout_s` enforcement on HTTP calls,
  - Real `usage.prompt_tokens` / `usage.completion_tokens` accounting,
  - Live `thinking_budget` / `reasoning_effort` probe + family-clustered CI + usage parity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .adaptive_plugin import select_adaptive_controls
from .bench_realistic import TASKS, TASKS_BY_ID, RealisticTask, _run_real_pytest
from .eval_harness import family_clustered_relative_ci
from .http_security import safe_urlopen
from .option_a_harness import (
    Arm,
    BackendAccountingError,
    EpisodeResult,
    Generation,
    check_usage_parity,
    run_option_a_arm,
)


class _SimpleTokenizerCounter:
    """Minimal fallback counter when Strata terminal dir is not supplied."""

    def __init__(self, tokenizer_dir: Path) -> None:
        from jinja2 import BaseLoader, Environment
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        tpl_src = (tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8")
        env = Environment(loader=BaseLoader(), trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
        self._tpl = env.from_string(tpl_src)

    def count(self, body: dict) -> int:
        raw_messages = body.get("messages") or []
        norm_messages = []
        for m in raw_messages:
            nm = dict(m)
            if isinstance(nm.get("tool_calls"), list):
                norm_tcs = []
                for tc in nm["tool_calls"]:
                    ntc = dict(tc)
                    fn = dict(ntc.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            parsed = json.loads(fn["arguments"])
                            if isinstance(parsed, dict):
                                fn["arguments"] = parsed
                        except json.JSONDecodeError:
                            pass
                    ntc["function"] = fn
                    norm_tcs.append(ntc)
                nm["tool_calls"] = norm_tcs
            norm_messages.append(nm)
        ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        flags: dict[str, Any] = {"add_generation_prompt": True, "enable_thinking": True}
        if "enable_thinking" in ctk:
            flags["enable_thinking"] = bool(ctk["enable_thinking"])
        if body.get("reasoning_effort"):
            flags["reasoning_effort"] = str(body["reasoning_effort"])
        rendered = self._tpl.render(messages=norm_messages, tools=body.get("tools") or [], **flags)
        return max(1, len(self._tok.encode(rendered, add_special_tokens=False).ids))


class _StrataExactCounter:
    """Exact prefill counter reusing the deployed Strata terminal ChatTemplate + Tokenizer."""

    def __init__(self, terminal_dir: Path, pack_tokenizer_dir: Path) -> None:
        tdir_str = str(terminal_dir.resolve())
        if tdir_str not in sys.path:
            sys.path.insert(0, tdir_str)
        from serve.frontend import ChatTemplate
        from serve.server import mark_think_literals, openai_to_messages, unmark_think_literals
        from tools import strata_tokenizer as ST

        self._openai_to_messages = openai_to_messages
        self._mark_think_literals = mark_think_literals
        self._unmark_think_literals = unmark_think_literals
        vocab = json.loads((pack_tokenizer_dir / "vocab.json").read_text(encoding="utf-8"))
        tokens = [""] * (max(vocab.values()) + 1)
        for k, v in vocab.items():
            tokens[v] = k
        merges = [
            line.strip()
            for line in (pack_tokenizer_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        types = json.loads((pack_tokenizer_dir / "token_type.json").read_text(encoding="utf-8"))
        tcfg = json.loads((pack_tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self._tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
        self._tpl = ChatTemplate(pack_tokenizer_dir / "chat_template.jinja")
        self._literals = tuple(s for s in ("<think>", "</think>") if len(self._tok.encode(s, parse_special=True)) == 1)

    def count(self, req: dict) -> int:
        messages, tools, kw = self._openai_to_messages(req)
        marked, marked_tools, changed = self._mark_think_literals(messages, tools, self._literals)
        rendered = self._tpl.render(marked, tools=marked_tools, **kw)
        plain = ()
        if changed:
            rendered, plain = self._unmark_think_literals(rendered, self._literals)
        ids = self._tok.encode(rendered, parse_special=True, plain=plain) if plain else self._tok.encode(rendered, parse_special=True)
        return max(1, len(ids))


class _CharHeuristicCounter:
    """Zero-dependency approximate prefill counter for OpenAI-compatible servers without local tokenizer files."""

    def count(self, body: dict) -> int:
        raw = json.dumps(body.get("messages") or [], ensure_ascii=False)
        tools = json.dumps(body.get("tools") or [], ensure_ascii=False)
        return max(1, (len(raw) + len(tools)) // 3)


class StrataHTTPBackend:
    """OpenAI-compatible HTTP backend for Hikari Strata (`launcher.py` / `proxy_server.py`)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        tokenizer_dir: Path | None = None,
        strata_terminal_dir: Path | None = None,
        pack_tokenizer_dir: Path | None = None,
        api_key: str = "",
        temperature: float = 0.0,
        top_p: float = 1.0,
        extra_body: dict[str, Any] | None = None,
        adaptive_error_boost: bool = False,
        base_agent_passes: int = 2,
        error_boost_passes: int = 3,
        error_super_scale: float | None = None,
        retry_super_scale: float | None = None,
        retry_loop_passes: int | None = None,
        error_cd_omega: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.extra_body = dict(extra_body or {})
        self.adaptive_error_boost = bool(adaptive_error_boost)
        self.base_agent_passes = int(base_agent_passes)
        self.error_boost_passes = int(error_boost_passes)
        self.error_super_scale = float(error_super_scale) if error_super_scale is not None else None
        self.retry_super_scale = float(retry_super_scale) if retry_super_scale is not None else None
        self.retry_loop_passes = int(retry_loop_passes) if retry_loop_passes is not None else None
        self.error_cd_omega = float(error_cd_omega)
        self.adaptive_stats: dict[str, int] = {
            "non_tool_fast_path": 0,
            "agent_standard": 0,
            "error_recovery_boost": 0,
            "retry_super_escalation": 0,
            "explicit_override": 0,
        }
        self._strata_counter: _StrataExactCounter | None = None
        self._fallback_counter: _SimpleTokenizerCounter | _CharHeuristicCounter | None = None
        self.exact_prefill_counter: bool = False
        if strata_terminal_dir is not None and pack_tokenizer_dir is not None:
            try:
                self._strata_counter = _StrataExactCounter(strata_terminal_dir, pack_tokenizer_dir)
                self.exact_prefill_counter = True
            except Exception:
                self._strata_counter = None
        if self._strata_counter is None:
            if tokenizer_dir is not None and (tokenizer_dir / "tokenizer.json").is_file() and (tokenizer_dir / "chat_template.jinja").is_file():
                try:
                    self._fallback_counter = _SimpleTokenizerCounter(tokenizer_dir)
                    self.exact_prefill_counter = True
                except Exception:
                    self._fallback_counter = _CharHeuristicCounter()
            else:
                self._fallback_counter = _CharHeuristicCounter()

    def start_attempt(self, *, seed: int, timeout_s: float) -> None:
        if timeout_s <= 0:
            raise TimeoutError("attempt deadline expired before start")

    def count_prefill(self, body: dict, *, headers: dict, timeout_s: float) -> int:
        if timeout_s <= 0:
            raise TimeoutError("prefill count deadline expired")
        if self._strata_counter is not None:
            return self._strata_counter.count(body)
        assert self._fallback_counter is not None
        return self._fallback_counter.count(body)

    def generate(self, body: dict, *, headers: dict, timeout_s: float) -> Generation:
        if timeout_s <= 0:
            raise TimeoutError("generation deadline expired")
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": False,
            **self.extra_body,
            **body,
        }
        if self.adaptive_error_boost or self.retry_super_scale is not None:
            ctrl = select_adaptive_controls(
                payload.get("messages") or [],
                payload.get("tools"),
                base_agent_passes=self.base_agent_passes,
                error_boost_passes=self.error_boost_passes if self.adaptive_error_boost else self.base_agent_passes,
                agent_super_scale=float(self.extra_body.get("super_scale", 0.0) or 0.0),
                error_super_scale=self.error_super_scale if self.adaptive_error_boost else None,
                retry_super_scale=self.retry_super_scale,
                retry_loop_passes=self.retry_loop_passes,
                error_cd_omega=self.error_cd_omega if self.adaptive_error_boost else 0.0,
            )
            payload["loop_passes"] = ctrl.loop_passes
            payload["loop_cd_omega"] = ctrl.loop_cd_omega
            if (
                "super_scale" in self.extra_body
                or self.error_super_scale is not None
                or self.retry_super_scale is not None
                or ctrl.super_scale != 0.0
            ):
                payload["super_scale"] = ctrl.super_scale
            self.adaptive_stats[ctrl.reason] = self.adaptive_stats.get(ctrl.reason, 0) + 1
        req_headers = {"Content-Type": "application/json"}
        if self.api_key:
            req_headers["Authorization"] = f"Bearer {self.api_key}"
        for k, v in (headers or {}).items():
            req_headers[str(k)] = str(v)

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        try:
            with safe_urlopen(req, timeout=max(1.0, float(timeout_s))) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            raise BackendAccountingError(f"HTTP {exc.code}: {err_body}") from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            raise TimeoutError(f"HTTP transport timeout/error: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise BackendAccountingError("empty choices from upstream")
        ch = choices[0]
        msg = ch.get("message") or {}
        finish_reason = str(ch.get("finish_reason") or "stop")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        if prompt_tokens <= 0 or completion_tokens < 0:
            raise BackendAccountingError(f"invalid usage from upstream: {usage}")
        return Generation(
            message=msg,
            finish_reason=finish_reason,
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
        )


def probe_thinking_controls(base_url: str, model: str, api_key: str = "") -> list[dict[str, Any]]:
    tools = [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    }]
    messages = [
        {"role": "system", "content": "You are a concise software engineer. Use tools when needed."},
        {"role": "user", "content": "Explain briefly why reading docs/spec.md first matters, then read docs/spec.md."},
    ]
    cases = [
        ("default", {}),
        ("effort_low", {"reasoning_effort": "low"}),
        ("thinking_budget_64", {"thinking_budget": 64}),
        ("enable_thinking_false", {"chat_template_kwargs": {"enable_thinking": False}}),
    ]
    results = []
    for name, extra in cases:
        body = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 256,
            **extra,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        with safe_urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        ch = data["choices"][0]
        msg = ch["message"]
        usage = data.get("usage") or {}
        rc = msg.get("reasoning_content") or ""
        tc = msg.get("tool_calls") or []
        results.append({
            "case": name,
            "dt_s": round(dt, 3),
            "finish_reason": ch.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_chars": len(rc),
            "content_len": len(msg.get("content") or ""),
            "tool_calls": [c["function"]["name"] for c in tc],
        })
    return results


def first_window_tasks() -> list[RealisticTask]:
    seen: set[str] = set()
    picked: list[RealisticTask] = []
    for t in TASKS:
        if t.family not in seen:
            seen.add(t.family)
            picked.append(t)
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Option A 4-Arm Runner for Hikari Strata")
    ap.add_argument("--base-url", default="http://127.0.0.1:18191")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--strata-terminal-dir", type=Path, default=None)
    ap.add_argument("--pack-tokenizer-dir", type=Path, default=None)
    ap.add_argument("--tasks", default="first_window", help="'first_window', 'all', or comma-separated task_ids")
    ap.add_argument("--arms", default="base,a_pure,a_harness_feedback,a_harness_selective_retry")
    ap.add_argument("--thinking-budget", type=int, default=1024)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("STRATA_API_KEY", "")

    probe = probe_thinking_controls(args.base_url, args.model, api_key=api_key)
    (args.out / "thinking_probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    print("=== THINKING PROBE ===", flush=True)
    for row in probe:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.probe_only:
        return

    if args.tasks == "first_window":
        tasks = first_window_tasks()
    elif args.tasks == "all":
        tasks = list(TASKS)
    else:
        tasks = [TASKS_BY_ID[tid.strip()] for tid in args.tasks.split(",") if tid.strip()]

    arms = [Arm(a.strip()) for a in args.arms.split(",") if a.strip()]
    backend = StrataHTTPBackend(
        args.base_url,
        args.model,
        tokenizer_dir=args.tokenizer_dir,
        strata_terminal_dir=args.strata_terminal_dir,
        pack_tokenizer_dir=args.pack_tokenizer_dir,
        api_key=api_key,
    )

    agent_options: dict[str, Any] = {}
    if args.thinking_budget and args.thinking_budget > 0:
        agent_options["thinking_budget"] = int(args.thinking_budget)
    if args.reasoning_effort:
        agent_options["reasoning_effort"] = str(args.reasoning_effort)

    episodes: list[EpisodeResult] = []
    for task in tasks:
        for arm in arms:
            res = run_option_a_arm(
                task,
                arm,
                backend,
                seed=args.seed,
                agent_options=agent_options,
                run_pytest=_run_real_pytest,
            )
            episodes.append(res)
            rec = asdict(res)
            rec["arm"] = res.arm.value
            (args.out / f"{task.task_id}__{arm.value}.json").write_text(
                json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"[OPT-A] {task.task_id:34s} arm={arm.value:26s} pass={int(res.policy_pass_at_1)} "
                f"att={res.attempts} sel={res.selected_attempt} calls={res.model_calls} "
                f"gen={res.usage.generated_tokens} pre={res.usage.prefill_tokens} t={res.usage.wall_clock_s:.1f}s "
                f"acct={res.accounting_valid} sum={res.public_summaries[-1] if res.public_summaries else ''}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "tasks": [t.task_id for t in tasks],
        "arms": [a.value for a in arms],
        "agent_options": agent_options,
        "by_arm": {},
    }
    for arm in arms:
        rows = [e for e in episodes if e.arm == arm]
        n = len(rows)
        passed = sum(1 for e in rows if e.policy_pass_at_1)
        summary["by_arm"][arm.value] = {
            "n": n,
            "passed": passed,
            "pass_rate": round(passed / n, 4) if n else 0.0,
            "mean_gen_tokens": round(sum(e.usage.generated_tokens for e in rows) / n, 1) if n else 0.0,
            "mean_prefill_tokens": round(sum(e.usage.prefill_tokens for e in rows) / n, 1) if n else 0.0,
            "mean_wall_s": round(sum(e.usage.wall_clock_s for e in rows) / n, 2) if n else 0.0,
            "mean_model_calls": round(sum(e.model_calls for e in rows) / n, 2) if n else 0.0,
            "accounting_valid_all": all(e.accounting_valid for e in rows),
        }

    if set(arms) == set(Arm):
        parity = check_usage_parity(episodes)
        summary["usage_parity"] = {
            "matched": parity.matched,
            "ratios": {a.value: r for a, r in parity.ratios.items()},
        }
        base_map = {(e.family, e.task_id): int(e.policy_pass_at_1) for e in episodes if e.arm == Arm.BASE}
        summary["paired_vs_base"] = {}
        for arm in (Arm.A_PURE, Arm.A_HARNESS_FEEDBACK, Arm.A_HARNESS_SELECTIVE_RETRY):
            cand_map = {(e.family, e.task_id): int(e.policy_pass_at_1) for e in episodes if e.arm == arm}
            recs = [
                {"family": fam, "task_id": tid, "base": base_map[(fam, tid)], "cand": cand_map[(fam, tid)]}
                for (fam, tid) in sorted(base_map)
            ]
            summary["paired_vs_base"][arm.value] = family_clustered_relative_ci(recs)

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
