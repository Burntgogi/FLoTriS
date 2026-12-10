"""Model-agnostic backend capability protocol for FLoTriS chat payloads.

Qwen 3.8 Looped (Strata) accepts private request fields such as `loop_passes`, `super_scale` and
`loop_cd_omega`. Non-looped backends (Qwen4 MoE on vanilla vLLM / llama.cpp / SGLang, generic
OpenAI-compatible servers) either reject those fields with HTTP 400 or silently ignore them, which
makes "diverse" candidates collapse into duplicates.

This module centralises:
  * `BackendCapabilities`: what a backend family supports plus its APEX candidate profiles.
  * `infer_backend_capabilities(model, explicit=...)`: family inference from a model id, with
    explicit overrides. Unknown model ids default to the SAFE `openai_generic` family, so private
    `loop_passes` / `super_scale` / `loop_cd_omega` fields are never sent to arbitrary third-party
    servers (vLLM, Ollama, OpenAI, ...). The looped Qwen 3.8 family is inferred only from an explicit
    Qwen 3.8 / Flash-Next / Looped model name, or forced with `--backend-family qwen38_looped`
    (required for served-model aliases such as `qwen-agent`).
  * `sanitize_chat_payload(body, caps, headers=...)`: strips every unsupported field/header.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from typing import Any, Mapping

QWEN38_LOOPED = "qwen38_looped"
QWEN4_MOE = "qwen4_moe"
QWEN3_HYBRID = "qwen3_hybrid"
OPENAI_GENERIC = "openai_generic"

KNOWN_FAMILIES: tuple[str, ...] = (QWEN38_LOOPED, QWEN4_MOE, QWEN3_HYBRID, OPENAI_GENERIC)

# Strata/FN private request fields that only make sense on a looped backend.
LOOP_ONLY_BODY_FIELDS: tuple[str, ...] = ("loop_passes", "fn_loop_delegate", "experimental_speed_projection")
SUPER_SCALE_FIELDS: tuple[str, ...] = ("super_scale",)
LOOP_CD_FIELDS: tuple[str, ...] = ("loop_cd_omega",)
LOOP_ONLY_HEADERS: tuple[str, ...] = ("x-fn-loop-delegate",)


@dataclass(frozen=True)
class BackendCapabilities:
    model_family: str
    supports_loop_passes: bool
    supports_super_scale: bool
    supports_loop_cd_omega: bool
    supports_enable_thinking_kwarg: bool
    max_loop_passes: int
    default_verify_passes: int | None
    candidate_profiles: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    inferred_by: str = "explicit"

    @property
    def is_looped(self) -> bool:
        return self.supports_loop_passes and self.max_loop_passes >= 2

    def apex_profiles(self) -> tuple[dict[str, Any], ...]:
        """Profiles used by the 3-candidate APEX generator (in anchor-first order)."""
        return tuple(p for p in self.candidate_profiles if p.get("apex", True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "supports_loop_passes": self.supports_loop_passes,
            "supports_super_scale": self.supports_super_scale,
            "supports_loop_cd_omega": self.supports_loop_cd_omega,
            "supports_enable_thinking_kwarg": self.supports_enable_thinking_kwarg,
            "max_loop_passes": self.max_loop_passes,
            "default_verify_passes": self.default_verify_passes,
            "candidate_profiles": [dict(p) for p in self.candidate_profiles],
            "inferred_by": self.inferred_by,
        }


# Looped Qwen 3.8: A_base (T=2 anchor), B_cd (T=3 contrastive ω=0.15), C_div (T=2, temp 0.65),
# plus B_super (T=2, super adapter s=1.0) used by the dual-candidate cross-verification plugin.
_LOOPED_PROFILES: tuple[dict[str, Any], ...] = (
    {"name": "A_base", "role": "anchor", "reuse_arm": "T2", "loop_passes": 2, "super_scale": 0.0,
     "loop_cd_omega": 0.0, "temperature": 0.0, "seed": 42, "apex": True},
    {"name": "B_cd", "role": "analytical", "reuse_arm": "T3_cd", "loop_passes": 3, "super_scale": 0.0,
     "loop_cd_omega": 0.15, "temperature": 0.0, "seed": 42, "apex": True},
    {"name": "C_div", "role": "diverse", "reuse_arm": "C_div", "loop_passes": 2, "super_scale": 0.0,
     "loop_cd_omega": 0.0, "temperature": 0.65, "seed": 101, "apex": True},
    {"name": "B_super", "role": "super_alt", "reuse_arm": "T2_super", "loop_passes": 2, "super_scale": 1.0,
     "loop_cd_omega": 0.0, "temperature": 0.0, "seed": 42, "apex": False},
)

# Non-looped backends: diversity comes from sampling temperature only (no loop/super/cd fields).
_FLAT_PROFILES: tuple[dict[str, Any], ...] = (
    {"name": "A_anchor", "role": "anchor", "reuse_arm": "T1", "temperature": 0.0, "seed": 42, "apex": True},
    {"name": "B_analytical", "role": "analytical", "reuse_arm": None, "temperature": 0.35, "seed": 7, "apex": True},
    {"name": "C_diverse", "role": "diverse", "reuse_arm": None, "temperature": 0.70, "seed": 101, "apex": True},
)

_FAMILY_DEFAULTS: dict[str, BackendCapabilities] = {
    QWEN38_LOOPED: BackendCapabilities(
        model_family=QWEN38_LOOPED,
        supports_loop_passes=True,
        supports_super_scale=True,
        supports_loop_cd_omega=True,
        supports_enable_thinking_kwarg=True,
        max_loop_passes=3,
        default_verify_passes=2,
        candidate_profiles=_LOOPED_PROFILES,
    ),
    QWEN4_MOE: BackendCapabilities(
        model_family=QWEN4_MOE,
        supports_loop_passes=False,
        supports_super_scale=False,
        supports_loop_cd_omega=False,
        supports_enable_thinking_kwarg=True,
        max_loop_passes=1,
        default_verify_passes=None,
        candidate_profiles=_FLAT_PROFILES,
    ),
    QWEN3_HYBRID: BackendCapabilities(
        model_family=QWEN3_HYBRID,
        supports_loop_passes=False,
        supports_super_scale=False,
        supports_loop_cd_omega=False,
        supports_enable_thinking_kwarg=True,
        max_loop_passes=1,
        default_verify_passes=None,
        candidate_profiles=_FLAT_PROFILES,
    ),
    OPENAI_GENERIC: BackendCapabilities(
        model_family=OPENAI_GENERIC,
        supports_loop_passes=False,
        supports_super_scale=False,
        supports_loop_cd_omega=False,
        supports_enable_thinking_kwarg=False,
        max_loop_passes=1,
        default_verify_passes=None,
        candidate_profiles=_FLAT_PROFILES,
    ),
}

# Ordered (pattern, family) rules applied to the lower-cased model id. First match wins.
_FAMILY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # `qwen3.8` / `qwen-3.8` / `qwen3_8` / `qwen38` (but NOT dense `qwen3-8b` / `qwen3_8b`, which are
    # Qwen3 8B), `flash-next`, and any model id that explicitly says `looped`.
    (re.compile(
        r"qwen[\s_\-]*3[._]8(?!\d)(?![\s_\-]*b\b)|qwen38(?!\d)|flash[\s_.\-]*next|(?<!non)(?<!non[-_ ])(?<!un)looped|flotris"
    ), QWEN38_LOOPED),
    (re.compile(r"qwen[\s_.\-]*4"), QWEN4_MOE),
    (re.compile(r"qwen[\s_.\-]*3|qwq"), QWEN3_HYBRID),
    (re.compile(
        r"(^|[/:\s_\-])(gpt|o[1-9](?:-|$)|chatgpt|claude|gemini|gemma|llama|mistral|mixtral|"
        r"deepseek|glm|phi|grok|command|yi|internlm|qwen[\s_.\-]*2)"
    ), OPENAI_GENERIC),
)

_BOOL_FIELDS = (
    "supports_loop_passes",
    "supports_super_scale",
    "supports_loop_cd_omega",
    "supports_enable_thinking_kwarg",
)


def classify_model_family(model: str | None) -> tuple[str, str]:
    """Return `(family, source)` where source is `rule` or `unknown_default` (unknown id).

    Unknown ids fall back to `openai_generic`: a third-party OpenAI-compatible server must never
    receive the private looped-backend fields. Use `--backend-family qwen38_looped` (or an explicit
    `model_family` override) for a looped server behind an arbitrary alias.
    """
    m = (model or "").strip().lower()
    for pat, fam in _FAMILY_RULES:
        if m and pat.search(m):
            return fam, "rule"
    return OPENAI_GENERIC, "unknown_default"


def capabilities_for_family(family: str) -> BackendCapabilities:
    fam = (family or "").strip().lower()
    if fam not in _FAMILY_DEFAULTS:
        raise ValueError(f"Unknown backend family {family!r}; expected one of {sorted(_FAMILY_DEFAULTS)}")
    return _FAMILY_DEFAULTS[fam]


def infer_backend_capabilities(
    model: str,
    *,
    explicit: Mapping[str, Any] | None = None,
) -> BackendCapabilities:
    """Infer capabilities from the model id, then apply explicit overrides.

    `explicit` may contain `model_family` (selects family defaults) and/or any individual field
    (`supports_loop_passes`, `max_loop_passes`, `candidate_profiles`, ...). Unknown keys raise.
    """
    exp = dict(explicit or {})
    fam_override = exp.pop("model_family", None)
    if fam_override not in (None, "", "auto"):
        caps = replace(capabilities_for_family(str(fam_override)), inferred_by="explicit_family")
    else:
        fam, source = classify_model_family(model)
        caps = replace(_FAMILY_DEFAULTS[fam], inferred_by=source)
    if not exp:
        return caps

    updates: dict[str, Any] = {}
    for key, val in exp.items():
        if key in _BOOL_FIELDS:
            if not isinstance(val, bool):
                raise TypeError(f"{key} must be bool, got {type(val).__name__}")
            updates[key] = val
        elif key == "max_loop_passes":
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError("max_loop_passes must be an int >= 1")
            updates[key] = val
        elif key == "default_verify_passes":
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
                raise ValueError("default_verify_passes must be None or an int >= 1")
            updates[key] = val
        elif key == "candidate_profiles":
            profs = tuple(dict(p) for p in val)
            if not profs or not all(isinstance(p.get("name"), str) and p["name"] for p in profs):
                raise ValueError("candidate_profiles must be a non-empty sequence of dicts with a 'name'")
            updates[key] = profs
        else:
            raise ValueError(f"Unknown BackendCapabilities override {key!r}")
    caps = replace(caps, **updates, inferred_by=f"{caps.inferred_by}+overrides")
    if not caps.supports_loop_passes:
        if caps.default_verify_passes is not None:
            caps = replace(caps, default_verify_passes=None)
        if caps.max_loop_passes != 1:
            caps = replace(caps, max_loop_passes=1)
    return caps


def sanitize_chat_payload(
    body: Mapping[str, Any],
    caps: BackendCapabilities,
    *,
    headers: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return `(body, headers)` copies with every field/header unsupported by `caps` removed.

    The input mappings are never mutated. For a fully capable looped backend the result is an
    equal (but independent) copy, so Qwen 3.8 payloads are unchanged.
    """
    out: dict[str, Any] = dict(body)
    if not caps.supports_loop_passes:
        for k in LOOP_ONLY_BODY_FIELDS:
            out.pop(k, None)
    if not caps.supports_super_scale:
        for k in SUPER_SCALE_FIELDS:
            out.pop(k, None)
    if not caps.supports_loop_cd_omega:
        for k in LOOP_CD_FIELDS:
            out.pop(k, None)
    ctk = out.get("chat_template_kwargs")
    if isinstance(ctk, Mapping):
        ctk_copy = dict(ctk)
        if not caps.supports_enable_thinking_kwarg:
            ctk_copy.pop("enable_thinking", None)
        if ctk_copy:
            out["chat_template_kwargs"] = ctk_copy
        else:
            out.pop("chat_template_kwargs", None)

    out_headers: dict[str, str] = {}
    for k, v in (headers or {}).items():
        if not caps.supports_loop_passes and k.lower() in LOOP_ONLY_HEADERS:
            continue
        out_headers[str(k)] = str(v)
    return out, out_headers


def stripped_fields(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """Top-level keys removed by sanitisation (plus `chat_template_kwargs.enable_thinking`)."""
    gone = sorted(k for k in before if k not in after)
    b_ctk = before.get("chat_template_kwargs")
    a_ctk = after.get("chat_template_kwargs")
    if isinstance(b_ctk, Mapping) and "enable_thinking" in b_ctk:
        if not (isinstance(a_ctk, Mapping) and "enable_thinking" in a_ctk):
            gone.append("chat_template_kwargs.enable_thinking")
    return gone
