"""Request policy and completed tool-call repair for the Strata FN proxy."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclasses.dataclass
class ProxyPolicyConfig:
    enabled: bool = True
    max_tool_output_chars: int = 8000
    head_keep_chars: int = 2800
    tail_keep_chars: int = 3600
    loop_repeat_threshold: int = 2
    enable_plan_nudge_system: bool = False
    plan_nudge_text: str = (
        "Before issuing a tool call, briefly decide the single highest-signal command. "
        "Prefer targeted reads (line ranges, grep -n, pytest -k --tb=short) over dumping whole files, "
        "and avoid repeating an unchanged failing command."
    )
    static_logit_bias: Dict[str, float] = dataclasses.field(default_factory=dict)
    mode: str = "a_pure"
    enable_tool_output_compaction: bool = False
    agent_default_reasoning_effort: str | None = None
    agent_default_thinking_budget: int | None = None
    enable_adaptive_superloop: bool = False
    adaptive_require_delegation: bool = False
    plain_default_loop_passes: int | None = None
    adaptive_base_passes: int = 2
    adaptive_error_passes: int = 3
    adaptive_agent_super_scale: float = 0.0
    adaptive_error_super_scale: float | None = None
    adaptive_retry_super_scale: float | None = None
    emit_super_scale: bool = True


@dataclasses.dataclass
class ProxyTelemetry:
    compacted_tool_messages: int = 0
    compacted_chars_saved: int = 0
    loop_breaker_triggered: bool = False
    loop_signature: str = ""
    repaired_tool_calls: int = 0
    applied_static_bias: bool = False
    adaptive_loop_passes: int | None = None
    adaptive_super_scale: float | None = None
    adaptive_reason: str = ""


def request_allows_tools(req: dict) -> bool:
    tools = req.get("tools")
    return isinstance(tools, list) and bool(tools) and req.get("tool_choice") != "none"


def normalize_agent_profile(req: dict, headers: dict | None = None) -> tuple[bool, str]:
    model = req.get("model")
    agent = isinstance(model, str) and model.endswith("-agent")
    if headers:
        agent |= any(k.lower() == "x-fn-profile" and v.strip().lower() == "agent"
                     for k, v in headers.items())
    return agent, "agent" if agent else "default"


def request_delegated_superloop(req: dict, headers: dict | None = None) -> bool:
    """Return True iff the caller explicitly delegated adaptive SuperLoop (T=2/T=3) via header, profile, or body flag."""
    agent, _ = normalize_agent_profile(req, headers)
    if agent:
        return True
    if req.get("fn_loop_delegate") is True:
        return True
    if headers:
        for k, v in headers.items():
            if k.lower() == "x-fn-loop-delegate" and str(v).strip().lower() in {"1", "true", "yes", "on", "auto"}:
                return True
    return False


def compact_tool_content(
    text: str,
    *,
    max_chars: int = 8000,
    head_chars: int = 2800,
    tail_chars: int = 3600,
) -> Tuple[str, int, Optional[str]]:
    """Compact oversized tool stdout while preserving head (context) and tail (errors/summary).

    Returns (result_text, chars_saved, handle_id_or_none).
    """
    if head_chars < 0 or tail_chars < 0:
        raise ValueError("head_chars and tail_chars must be non-negative")
    if len(text) <= max_chars:
        return text, 0, None
    handle = hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:10]
    omitted = len(text) - head_chars - tail_chars
    if omitted <= 128:
        return text, 0, None
    head = text[:head_chars].rstrip() if head_chars > 0 else ""
    tail = text[-tail_chars:].lstrip() if tail_chars > 0 else ""
    compacted = (
        f"{head}\n\n"
        f"... [fn-proxy compacted {omitted} chars; handle={handle}; "
        f"re-read specific line range if needed] ...\n\n"
        f"{tail}"
    )
    if len(compacted) >= len(text):
        return text, 0, None
    return compacted, len(text) - len(compacted), handle


def detect_tool_loop(messages: List[Dict[str, Any]], threshold: int = 2) -> Tuple[bool, str]:
    """Detect consecutive completed calls with the same arguments and result."""
    if threshold < 2:
        return False, ""
    calls = []
    results = {}
    for turn, msg in enumerate(messages):
        role = msg.get("role")
        if role == "user":
            calls.clear()
            results.clear()
        elif role == "tool" and msg.get("tool_call_id"):
            call_id = msg["tool_call_id"]
            output = msg.get("content")
            results[call_id] = None if call_id in results or output is None else hashlib.sha256(
                json.dumps(output, sort_keys=True, ensure_ascii=True).encode("ascii"),
            ).digest()
        if role != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = str(fn.get("name", ""))
            args = str(fn.get("arguments", "")).strip()
            try:
                args = json.dumps(json.loads(args), sort_keys=True, separators=(",", ":"))
            except json.JSONDecodeError:
                pass
            calls.append((turn, tc.get("id"), f"{name}:{args}"))
    tail = calls[-threshold:]
    if len(tail) < threshold:
        return False, ""
    turns, ids, signatures = zip(*tail)
    outputs = [results.get(key) for key in ids]
    if (len(set(turns)) == len(set(ids)) == threshold and len(set(signatures)) == 1
            and None not in outputs and len(set(outputs)) == 1):
        return True, signatures[-1]
    return False, ""


def _compact_messages(messages, cfg, tel, raw_store=None, retain_raw=None):
    for m in messages:
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            new_text, saved, handle = compact_tool_content(
                m["content"],
                max_chars=cfg.max_tool_output_chars,
                head_chars=cfg.head_keep_chars,
                tail_chars=cfg.tail_keep_chars,
            )
            if handle is not None:
                if retain_raw is not None and not retain_raw(handle, m["content"]):
                    continue
                if raw_store is not None:
                    raw_store[handle] = m["content"]
                m["content"] = new_text
                tel.compacted_tool_messages += 1
                tel.compacted_chars_saved += saved


def compact_log_copy(req: dict, cfg: ProxyPolicyConfig | None = None) -> dict:
    """Return an independent trace copy with long tool results shortened."""
    out = copy.deepcopy(req)
    _compact_messages(out.get("messages") or [], cfg or ProxyPolicyConfig(), ProxyTelemetry())
    return out


def apply_request_policy(
    req: Dict[str, Any],
    cfg: ProxyPolicyConfig,
    *,
    headers: dict | None = None,
    raw_store: Optional[Dict[str, str]] = None,
    retain_raw: Optional[Callable[[str, str], bool]] = None,
) -> Tuple[Dict[str, Any], ProxyTelemetry]:
    """Classify once, then apply only the policy authorized for this request."""
    if not cfg.enabled:
        return req, ProxyTelemetry()
    if not request_allows_tools(req):
        if cfg.plain_default_loop_passes is not None and "loop_passes" not in req:
            out = req.copy()
            out.pop("fn_loop_delegate", None)
            out["loop_passes"] = int(cfg.plain_default_loop_passes)
            return out, ProxyTelemetry(
                adaptive_loop_passes=int(cfg.plain_default_loop_passes),
                adaptive_reason="plain_fast_default",
            )
        return req, ProxyTelemetry()
    return _apply_tool_request_policy(req, cfg, headers=headers, raw_store=raw_store, retain_raw=retain_raw)


def _apply_tool_request_policy(req, cfg, *, headers=None, raw_store=None, retain_raw=None):
    """Apply policy after the entry point has established that this request allows tools."""
    tel = ProxyTelemetry()
    messages = req.get("messages") or []
    tel.loop_breaker_triggered, tel.loop_signature = detect_tool_loop(messages, cfg.loop_repeat_threshold)
    out = req.copy()
    delegated = request_delegated_superloop(req, headers)
    out.pop("fn_loop_delegate", None)
    agent, _ = normalize_agent_profile(req, headers)
    if agent:
        template_options = req.get("chat_template_kwargs")
        for key, default in (("reasoning_effort", cfg.agent_default_reasoning_effort),
                             ("thinking_budget", cfg.agent_default_thinking_budget)):
            if default is not None and not (isinstance(template_options, dict) and key in template_options):
                out.setdefault(key, default)

    if cfg.enable_adaptive_superloop:
        explicit_passes = out.get("loop_passes") if isinstance(out.get("loop_passes"), int) else None
        explicit_scale = float(out["super_scale"]) if isinstance(out.get("super_scale"), (int, float)) else None
        if cfg.adaptive_require_delegation and not delegated:
            fast_passes = explicit_passes if explicit_passes is not None else (
                int(cfg.plain_default_loop_passes) if cfg.plain_default_loop_passes is not None else 1
            )
            out.setdefault("loop_passes", fast_passes)
            if cfg.emit_super_scale:
                out.setdefault("super_scale", explicit_scale if explicit_scale is not None else 0.0)
                tel.adaptive_super_scale = float(out["super_scale"])
            tel.adaptive_loop_passes = fast_passes
            tel.adaptive_reason = "explicit_override" if explicit_passes is not None else "undelegated_fast_default"
        else:
            from .adaptive_plugin import select_adaptive_controls
            ctrl = select_adaptive_controls(
                messages,
                req.get("tools"),
                base_agent_passes=cfg.adaptive_base_passes,
                error_boost_passes=cfg.adaptive_error_passes,
                agent_super_scale=cfg.adaptive_agent_super_scale,
                error_super_scale=cfg.adaptive_error_super_scale,
                retry_super_scale=cfg.adaptive_retry_super_scale,
                explicit_loop_passes=explicit_passes,
                explicit_super_scale=explicit_scale,
            )
            out.setdefault("loop_passes", ctrl.loop_passes)
            if cfg.emit_super_scale:
                out.setdefault("super_scale", ctrl.super_scale)
                tel.adaptive_super_scale = ctrl.super_scale
            tel.adaptive_loop_passes = ctrl.loop_passes
            tel.adaptive_reason = ctrl.reason
    elif cfg.plain_default_loop_passes is not None and "loop_passes" not in out:
        out["loop_passes"] = int(cfg.plain_default_loop_passes)
        tel.adaptive_loop_passes = int(cfg.plain_default_loop_passes)
        tel.adaptive_reason = "plain_fast_default"

    if cfg.mode != "a_harness":
        return out, tel
    messages = copy.deepcopy(messages)
    if cfg.enable_tool_output_compaction:
        _compact_messages(messages, cfg, tel, raw_store, retain_raw)
    if cfg.enable_plan_nudge_system and cfg.plan_nudge_text:
        if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
            if cfg.plan_nudge_text not in messages[0]["content"]:
                messages[0]["content"] = messages[0]["content"].rstrip() + "\n\n" + cfg.plan_nudge_text
        else:
            messages.insert(0, {"role": "system", "content": cfg.plan_nudge_text})

    # Optional static bias for harness ablation.
    if cfg.static_logit_bias and "logit_bias" not in out:
        out["logit_bias"] = dict(cfg.static_logit_bias)
        tel.applied_static_bias = True

    out["messages"] = messages
    return out, tel


def tool_parameter_schemas(tools: list) -> dict:
    """Map unambiguous function names to their request-local parameter schemas."""
    schemas = {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        name = fn["name"]
        schemas[name] = fn.get("parameters", {}) if name not in schemas else False
    return schemas


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate argument key")
    return obj


def _reject_constant(value):
    raise ValueError(value)


def _matches_schema(obj, schema):
    if schema == {} or schema is True:
        return True
    if not isinstance(schema, dict):
        return False
    try:
        # A restricted schema requires a local validator. Never fetch external references.
        from jsonschema.validators import validator_for
        from referencing import Registry

        validator = validator_for(schema, default=None) if "$schema" in schema else validator_for(schema)
        if validator is None:
            return False
        validator.check_schema(schema)
        return validator(schema, registry=Registry()).is_valid(obj)
    except Exception:
        # Invalid schemas, unresolved references and unavailable validators preserve the input.
        return False


def repair_arguments(args: str, schema=True) -> str:
    """Remove a complete code fence or trailing comma only for a valid argument object."""
    try:
        json.loads(args)
        return args
    except (ValueError, RecursionError):
        pass
    s = args.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.S | re.I)
    candidate = fence.group(1).strip() if fence else s
    # Consume whole strings to protect quoted punctuation. Only a value can precede a trailing comma.
    candidate = re.sub(r'("(?:[^"\\]|\\.)*"|[0-9el}\]])(?:\s*,\s*(?=[}\]]))?',
                       r'\1', candidate)
    try:
        obj = json.loads(candidate, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return args
    return candidate if isinstance(obj, dict) and _matches_schema(obj, schema) else args


def repair_tool_call_arguments(resp: Dict[str, Any], schemas: dict | None = None) -> Tuple[Dict[str, Any], int]:
    """Repair calls only when the upstream explicitly completed that choice's tool calls."""
    out = copy.deepcopy(resp)
    repaired = 0
    for choice in out.get("choices") or []:
        if choice.get("finish_reason") != "tool_calls":
            continue
        msg = choice.get("message") or {}
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                continue
            schema = True if schemas is None else schemas.get(fn.get("name"), False)
            fixed = repair_arguments(args, schema)
            fn["arguments"] = fixed
            repaired += int(args != fixed)
    return out, repaired
