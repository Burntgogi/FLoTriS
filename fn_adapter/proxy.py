"""Request policy and completed tool-call repair for the Strata FN proxy."""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import json
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .backend_capabilities import (
    BackendCapabilities,
    capabilities_for_family,
    classify_model_family,
    infer_backend_capabilities,
    sanitize_chat_payload,
    stripped_fields,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.S | re.I)
_TRAILING_COMMA_RE = re.compile(r'("(?:[^"\\]|\\.)*"|[0-9el}\]])(?:\s*,\s*(?=[}\]]))?')


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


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
    # Backend capability handling:
    #   "auto" (default): explicit Qwen 3.8 / Flash-Next / Looped model ids pass through unchanged;
    #       every other id (known non-looped families AND unknown ids, which default to
    #       `openai_generic`) has unsupported loop / super-scale fields stripped.
    #   None / "none": never sanitise. A family name forces that family's capabilities
    #       (e.g. `qwen38_looped` for a looped server behind an alias such as `qwen-agent`).
    backend_family: str | None = "auto"
    # Force-strip `loop_passes` / `loop_cd_omega` / `fn_loop_delegate` (vanilla upstream without loops).
    omit_loop_passes: bool = False
    # APEX HTTP verification endpoints (`/fn-proxy/apex-verify`, `/fn-proxy/apex-repo-verify`) execute
    # repository test commands and generated tests, so they are DISABLED by default (HTTP 403). When
    # enabled, every request must carry `Authorization: Bearer <apex_auth_token>`, use
    # `Content-Type: application/json`, and carry no browser `Origin` header. An empty token with
    # `enable_apex_http=True` makes `ProxyState` generate a random one (never unauthenticated).
    enable_apex_http: bool = False
    apex_auth_token: str = dataclasses.field(default="", repr=False)
    # General proxy authentication & request-size guard (mandatory by default on non-loopback binds).
    require_proxy_auth: bool = False
    proxy_auth_token: str = dataclasses.field(default="", repr=False)
    max_proxy_body_bytes: int = 32 << 20  # 32 MiB cap on general proxy POST bodies (HTTP 413 beyond it)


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
    stripped_backend_fields: Tuple[str, ...] = ()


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
    if threshold < 2 or not messages:
        return False, ""
    start = 0
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "user":
            start = idx + 1
            break
    calls = []
    for turn in range(start, len(messages)):
        msg = messages[turn]
        if msg.get("role") != "assistant":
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
    if len(set(turns)) != threshold or len(set(ids)) != threshold or len(set(signatures)) != 1:
        return False, ""
    needed = set(ids)
    results: Dict[Any, Any] = {}
    for turn in range(start, len(messages)):
        msg = messages[turn]
        if msg.get("role") == "tool":
            call_id = msg.get("tool_call_id")
            if call_id and call_id in needed:
                output = msg.get("content")
                if call_id in results or output is None:
                    results[call_id] = None
                else:
                    results[call_id] = hashlib.sha256(
                        json.dumps(output, sort_keys=True, ensure_ascii=True).encode("ascii"),
                    ).digest()
    outputs = [results.get(key) for key in ids]
    if None not in outputs and len(set(outputs)) == 1:
        return True, signatures[-1]
    return False, ""


def _compact_messages(messages, cfg, tel, raw_store=None, retain_raw=None, *, copy_on_write=False):
    for i, m in enumerate(messages):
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
                if copy_on_write:
                    m = dict(m)
                    messages[i] = m
                m["content"] = new_text
                tel.compacted_tool_messages += 1
                tel.compacted_chars_saved += saved


def compact_log_copy(req: dict, cfg: ProxyPolicyConfig | None = None) -> dict:
    """Return an independent trace copy with long tool results shortened."""
    out = copy.deepcopy(req)
    _compact_messages(out.get("messages") or [], cfg or ProxyPolicyConfig(), ProxyTelemetry())
    return out


def resolve_backend_caps(req: Dict[str, Any], cfg: ProxyPolicyConfig) -> Optional[BackendCapabilities]:
    """Capabilities used to sanitise `req`, or None for exact passthrough (legacy Qwen 3.8 behaviour)."""
    model = req.get("model") if isinstance(req.get("model"), str) else ""
    fam = (cfg.backend_family or "none").strip().lower()
    caps: Optional[BackendCapabilities]
    if fam in ("none", "passthrough", "off"):
        caps = None
    elif fam == "auto":
        # Unknown ids classify as `openai_generic` (safe default), so only explicit looped ids pass.
        family, _source = classify_model_family(model)
        caps = None if capabilities_for_family(family).supports_loop_passes else infer_backend_capabilities(model)
    else:
        caps = infer_backend_capabilities(model, explicit={"model_family": fam})
    if cfg.omit_loop_passes:
        caps = enforce_omit_loop_passes(caps)
    return caps


def enforce_omit_loop_passes(caps: Optional[BackendCapabilities]) -> BackendCapabilities:
    """`--omit-loop-passes`: a hard guarantee that no loop field (`loop_passes`, `loop_cd_omega`,
    delegate header) ever reaches the upstream, whatever family was requested or inferred."""
    base = caps or capabilities_for_family("qwen38_looped")
    return dataclasses.replace(
        base, supports_loop_passes=False, supports_loop_cd_omega=False, max_loop_passes=1, default_verify_passes=None,
    )


def apply_backend_sanitization(
    req: Dict[str, Any],
    cfg: ProxyPolicyConfig,
    tel: Optional[ProxyTelemetry] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Strip request fields the upstream backend does not support. Returns `(req, stripped)`; the
    original object is returned untouched when nothing needs stripping."""
    caps = resolve_backend_caps(req, cfg)
    if caps is None:
        return req, []
    out, _ = sanitize_chat_payload(req, caps)
    gone = stripped_fields(req, out)
    if not gone:
        return req, []
    if tel is not None:
        tel.stripped_backend_fields = tuple(sorted(set(tel.stripped_backend_fields) | set(gone)))
        if "loop_passes" in gone:
            tel.adaptive_loop_passes = None
            # The adaptive loop decision (e.g. `error_recovery_boost`) never reached the backend, so
            # it must not be reported (or counted in `adaptive_error_boosts`) as applied.
            if tel.adaptive_reason:
                tel.adaptive_reason = "stripped_non_looped_backend"
        if "super_scale" in gone:
            tel.adaptive_super_scale = None
    return out, gone


def apply_request_policy(
    req: Dict[str, Any],
    cfg: ProxyPolicyConfig,
    *,
    headers: dict | None = None,
    raw_store: Optional[Dict[str, str]] = None,
    retain_raw: Optional[Callable[[str, str], bool]] = None,
) -> Tuple[Dict[str, Any], ProxyTelemetry]:
    """Classify once, then apply only the policy authorized for this request.

    Backend capability sanitisation (see `ProxyPolicyConfig.backend_family` / `omit_loop_passes`)
    always runs last, so non-looped upstreams never receive injected or client-supplied loop fields.
    """
    out, tel = _apply_request_policy_core(req, cfg, headers=headers, raw_store=raw_store, retain_raw=retain_raw)
    out, _ = apply_backend_sanitization(out, cfg, tel)
    return out, tel


def _apply_request_policy_core(req, cfg, *, headers=None, raw_store=None, retain_raw=None):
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
    out, tel = _apply_tool_request_policy_core(req, cfg, headers=headers, raw_store=raw_store, retain_raw=retain_raw)
    out, _ = apply_backend_sanitization(out, cfg, tel)
    return out, tel


def _apply_tool_request_policy_core(req, cfg, *, headers=None, raw_store=None, retain_raw=None):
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
        raw_passes = out.get("loop_passes")
        raw_scale = out.get("super_scale")
        explicit_passes = raw_passes if (_is_strict_int(raw_passes) and raw_passes >= 1) else None
        explicit_scale = float(raw_scale) if _is_finite_number(raw_scale) else None
        if raw_passes is not None and explicit_passes is None:
            out.pop("loop_passes", None)
        if raw_scale is not None and explicit_scale is None:
            out.pop("super_scale", None)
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
    messages_copy = list(messages)
    messages_changed = False
    if cfg.enable_tool_output_compaction:
        before_comp = tel.compacted_tool_messages
        _compact_messages(messages_copy, cfg, tel, raw_store, retain_raw, copy_on_write=True)
        messages_changed = tel.compacted_tool_messages != before_comp
    if cfg.enable_plan_nudge_system and cfg.plan_nudge_text:
        if messages_copy and messages_copy[0].get("role") == "system" and isinstance(messages_copy[0].get("content"), str):
            if cfg.plan_nudge_text not in messages_copy[0]["content"]:
                m0 = dict(messages_copy[0])
                m0["content"] = m0["content"].rstrip() + "\n\n" + cfg.plan_nudge_text
                messages_copy[0] = m0
                messages_changed = True
        else:
            messages_copy.insert(0, {"role": "system", "content": cfg.plan_nudge_text})
            messages_changed = True

    # Optional static bias for harness ablation.
    if cfg.static_logit_bias and "logit_bias" not in out:
        out["logit_bias"] = dict(cfg.static_logit_bias)
        tel.applied_static_bias = True

    if messages_changed:
        out["messages"] = messages_copy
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


_SIMPLE_SCHEMA_KEYS = frozenset({"type", "properties", "required", "additionalProperties"})
_SIMPLE_TYPES = frozenset({"string", "integer", "number", "boolean", "null", "array", "object"})


def _check_json_type(val: Any, tname: str) -> bool:
    if tname == "string":
        return isinstance(val, str)
    if tname == "boolean":
        return type(val) is bool
    if tname == "null":
        return val is None
    if tname == "integer":
        return (type(val) is int) or (type(val) is float and math.isfinite(val) and val.is_integer())
    if tname == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if tname == "array":
        return isinstance(val, list)
    if tname == "object":
        return isinstance(val, dict)
    return False


def _fast_simple_object_schema(obj: dict, schema: dict) -> Optional[bool]:
    """Exact JSON Schema Draft 2020-12 fast path for flat object tool schemas; returns None to fall back."""
    if not schema.keys() <= _SIMPLE_SCHEMA_KEYS:
        return None
    if "type" in schema and schema["type"] != "object":
        return None
    req = None
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req) or len(set(req)) != len(req):
            return None
    addl = schema.get("additionalProperties", True)
    if type(addl) is not bool:
        return None
    props = None
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            return None
        for k, ps in props.items():
            if not isinstance(k, str) or not isinstance(ps, dict):
                return None
            if len(ps) != 1 or "type" not in ps or not isinstance(ps["type"], str) or ps["type"] not in _SIMPLE_TYPES:
                return None
    if req is not None:
        for k in req:
            if k not in obj:
                return False
    if props is not None:
        if not addl:
            for k in obj:
                if k not in props:
                    return False
        for k, ps in props.items():
            if k in obj and not _check_json_type(obj[k], ps["type"]):
                return False
    elif not addl and obj:
        return False
    return True


@functools.lru_cache(maxsize=512)
def _compiled_validator(schema_json: str):
    try:
        from jsonschema.validators import validator_for
        from referencing import Registry

        schema = json.loads(schema_json)
        validator = validator_for(schema, default=None) if "$schema" in schema else validator_for(schema)
        if validator is None:
            return None
        validator.check_schema(schema)
        return validator(schema, registry=Registry())
    except Exception:
        return None


def _matches_schema(obj, schema):
    if schema == {} or schema is True:
        return True
    if not isinstance(schema, dict):
        return False
    if isinstance(obj, dict):
        fast = _fast_simple_object_schema(obj, schema)
        if fast is not None:
            return fast
    try:
        key = json.dumps(schema, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return False
    compiled = _compiled_validator(key)
    if compiled is None:
        return False
    try:
        return compiled.is_valid(obj)
    except Exception:
        return False


def repair_arguments(args: str, schema=True) -> str:
    """Remove a complete code fence or trailing comma only for a valid argument object."""
    try:
        json.loads(args)
        return args
    except (ValueError, RecursionError):
        pass
    s = args.strip()
    fence = _FENCE_RE.fullmatch(s)
    candidate = fence.group(1).strip() if fence else s
    # Consume whole strings to protect quoted punctuation. Only a value can precede a trailing comma.
    candidate = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    try:
        obj = json.loads(candidate, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return args
    return candidate if isinstance(obj, dict) and _matches_schema(obj, schema) else args


def repair_tool_call_arguments(resp: Dict[str, Any], schemas: dict | None = None) -> Tuple[Dict[str, Any], int]:
    """Repair calls only when the upstream explicitly completed that choice's tool calls."""
    choices = resp.get("choices") or []
    updates: List[Tuple[int, int, str]] = []
    for c_idx, choice in enumerate(choices):
        if choice.get("finish_reason") != "tool_calls":
            continue
        msg = choice.get("message") or {}
        for t_idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                continue
            schema = True if schemas is None else schemas.get(fn.get("name"), False)
            fixed = repair_arguments(args, schema)
            if fixed != args:
                updates.append((c_idx, t_idx, fixed))
    if not updates:
        return resp, 0
    out = copy.deepcopy(resp)
    for c_idx, t_idx, fixed in updates:
        out["choices"][c_idx]["message"]["tool_calls"][t_idx]["function"]["arguments"] = fixed
    return out, len(updates)
