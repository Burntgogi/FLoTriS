"""Qwen3.8-Flash-Next (qwen4_exp) Super-Adapter Architecture, Exact QR-SVD Merger, and Strata Exporter.

Eliminates the three structural flaws of conventional 27B-Super adapters:
  1. Single-regex exact 300-module / 600-tensor Dense-Spine targeting (36L GDN + 12L QSA + 48L Shared Expert),
     formally excluding mtp, vision, indexer, ple, hyper_connection, mlp.gate, shared_expert_gate, in_proj_a/b, experts.
  2. Exact Scale-Absorbed Super-Merge + >100x faster skinny QR-SVD rank compression (O((m+n)R^2) vs O(mn*min(m,n))),
     eliminating both PEFT `cat` rank_pattern bloat (731 MB bug) and llama.cpp global lora_alpha halving distortion.
  3. Zero-requantization Strata SuperLoop safetensors export (b_eff pre-folded FP32/BF16, r <= 128) for profile-gated
     per-request switching alongside the T=2 recurrent core (zero non-agent dilution).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

N_LAYERS = 48
QSA_INTERVAL = 4  # layers 3, 7, 11, ..., 47 are QSA Full Attn (12L); remaining 36L are GDN
HIDDEN_SIZE = 2560
STRATA_MAX_LORA_RANK = 128

# Exact single-regex allowlist for PEFT `isinstance(target_modules, str)` -> `re.fullmatch`.
DENSE_SPINE_TARGET_REGEX = (
    r"^(?:model\.)?language_model\.layers\.(?:[0-9]|[1-3][0-9]|4[0-7])\."
    r"(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))$"
)
_DENSE_SPINE_RE = re.compile(DENSE_SPINE_TARGET_REGEX)

FORBIDDEN_MODULE_FRAGMENTS = (
    "mtp",
    "vision",
    "visual",
    "indexer",
    "ple",
    "hyper_connection",
    "mlp.gate",
    "shared_expert_gate",
    "in_proj_a",
    "in_proj_b",
    "mlp.experts",
)

# Exact (out_dim, in_dim) per qwen4_exp Dense-Spine projection and Strata LoopTarget name.
MODULE_SHAPES: dict[str, tuple[int, int]] = {
    "linear_attn.in_proj_qkv": (10240, 2560),
    "linear_attn.in_proj_z": (6144, 2560),
    "linear_attn.out_proj": (2560, 6144),
    "self_attn.q_proj": (12288, 2560),
    "self_attn.k_proj": (512, 2560),
    "self_attn.v_proj": (512, 2560),
    "self_attn.o_proj": (2560, 6144),
    "mlp.shared_expert.gate_proj": (640, 2560),
    "mlp.shared_expert.up_proj": (640, 2560),
    "mlp.shared_expert.down_proj": (2560, 640),
}

STRATA_TARGET_BY_SUFFIX: dict[str, str] = {
    "linear_attn.in_proj_qkv": "gdn_qkv",
    "linear_attn.in_proj_z": "gdn_z",
    "linear_attn.out_proj": "gdn_out",
    "self_attn.q_proj": "qsa_q",
    "self_attn.k_proj": "qsa_k",
    "self_attn.v_proj": "qsa_v",
    "self_attn.o_proj": "qsa_o",
    "mlp.shared_expert.gate_proj": "sh_gate",
    "mlp.shared_expert.up_proj": "sh_up",
    "mlp.shared_expert.down_proj": "sh_down",
}


def is_qsa_layer(layer: int) -> bool:
    if not (0 <= layer < N_LAYERS):
        raise ValueError(f"layer out of range [0, {N_LAYERS}): {layer}")
    return (layer % QSA_INTERVAL) == (QSA_INTERVAL - 1)


def expected_dense_spine_modules(*, with_model_prefix: bool = True) -> list[str]:
    """Return the canonical ordered list of all 300 qwen4_exp Dense-Spine target modules."""
    prefix = "model.language_model.layers" if with_model_prefix else "language_model.layers"
    modules: list[str] = []
    for layer in range(N_LAYERS):
        if is_qsa_layer(layer):
            attn_projs = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
        else:
            attn_projs = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
        for suffix in (*attn_projs,
                       "mlp.shared_expert.gate_proj",
                       "mlp.shared_expert.up_proj",
                       "mlp.shared_expert.down_proj"):
            modules.append(f"{prefix}.{layer}.{suffix}")
    return modules


def module_layer_and_suffix(module_name: str) -> tuple[int, str]:
    m = re.fullmatch(r"^(?:model\.)?language_model\.layers\.([0-9]+)\.(.+)$", module_name)
    if not m:
        raise ValueError(f"not a qwen4_exp layer module: {module_name!r}")
    layer = int(m.group(1))
    suffix = m.group(2)
    if suffix not in MODULE_SHAPES:
        raise ValueError(f"unsupported module suffix: {suffix!r}")
    if suffix.startswith("self_attn.") and not is_qsa_layer(layer):
        raise ValueError(f"layer {layer} is GDN, not QSA")
    if suffix.startswith("linear_attn.") and is_qsa_layer(layer):
        raise ValueError(f"layer {layer} is QSA, not GDN")
    return layer, suffix


def enumerate_all_qwen4_exp_modules(*, with_model_prefix: bool = True) -> list[str]:
    """Full synthetic inventory of all qwen4_exp module paths (allowed + forbidden) for exhaustive verification."""
    prefix = "model.language_model.layers" if with_model_prefix else "language_model.layers"
    out = ["model.language_model.embed_tokens", "lm_head", "model.visual.patch_embed", "model.vision_tower.proj"]
    for layer in range(N_LAYERS):
        base = f"{prefix}.{layer}"
        if is_qsa_layer(layer):
            out.extend([
                f"{base}.self_attn.q_proj", f"{base}.self_attn.k_proj",
                f"{base}.self_attn.v_proj", f"{base}.self_attn.o_proj",
                f"{base}.self_attn.indexer.index_qk_proj",
            ])
        else:
            out.extend([
                f"{base}.linear_attn.in_proj_qkv", f"{base}.linear_attn.in_proj_z",
                f"{base}.linear_attn.out_proj",
                f"{base}.linear_attn.in_proj_a", f"{base}.linear_attn.in_proj_b",
            ])
        out.extend([
            f"{base}.mlp.shared_expert.gate_proj", f"{base}.mlp.shared_expert.up_proj",
            f"{base}.mlp.shared_expert.down_proj",
            f"{base}.mlp.gate", f"{base}.mlp.shared_expert_gate",
            f"{base}.mlp.experts.gate_up_proj", f"{base}.mlp.experts.down_proj",
            f"{base}.hyper_connection.alpha", f"{base}.hyper_connection.beta",
        ])
        if layer == 2:
            out.extend([f"{base}.ple.key_proj", f"{base}.ple.value_proj"])
    out.extend([
        "mtp.layers.0.self_attn.q_proj", "mtp.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.linear_attn.in_proj_qkv",
    ])
    return out


def build_peft_adapter_config(
    *,
    r: int = 32,
    lora_alpha: float = 64.0,
    base_model: str = "Qwen/Qwen3.8-Flash-Next",
    ablation: str = "full_dense_spine",
) -> dict[str, Any]:
    """Generate a PEFT adapter_config.json using exact single-regex matching (never list regex)."""
    if r <= 0 or r > STRATA_MAX_LORA_RANK:
        raise ValueError(f"rank r must be in [1, {STRATA_MAX_LORA_RANK}], got {r}")
    if lora_alpha <= 0:
        raise ValueError(f"lora_alpha must be positive, got {lora_alpha}")
    if ablation == "full_dense_spine":
        regex = DENSE_SPINE_TARGET_REGEX
    elif ablation == "qsa_shared_only":
        regex = (
            r"^(?:model\.)?language_model\.layers\.(?:[0-9]|[1-3][0-9]|4[0-7])\."
            r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
            r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))$"
        )
    else:
        raise ValueError(f"unknown ablation: {ablation!r}")
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": int(r),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": regex,
        "exclude_modules": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "use_rslora": False,
        "use_dora": False,
    }


def match_target_modules(module_names: Iterable[str], regex: str = DENSE_SPINE_TARGET_REGEX) -> list[str]:
    pat = re.compile(regex)
    return [name for name in module_names if pat.fullmatch(name)]


@dataclass(frozen=True)
class LoRAWeight:
    """Single LoRA factor pair: delta W = (alpha / r) * (B @ A), A: [r, in], B: [out, r]."""

    a: np.ndarray
    b: np.ndarray
    alpha: float

    def __post_init__(self) -> None:
        if self.a.ndim != 2 or self.b.ndim != 2:
            raise ValueError(f"A and B must be 2D, got {self.a.shape}, {self.b.shape}")
        if self.a.shape[0] != self.b.shape[1] or self.a.shape[0] <= 0:
            raise ValueError(f"rank mismatch: A={self.a.shape}, B={self.b.shape}")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError(f"invalid alpha: {self.alpha}")

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def in_dim(self) -> int:
        return int(self.a.shape[1])

    @property
    def out_dim(self) -> int:
        return int(self.b.shape[0])

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)

    def b_eff(self, extra_scale: float = 1.0) -> np.ndarray:
        """Pre-folded B matrix so delta W = B_eff @ A with implicit scale 1.0."""
        return (self.b.astype(np.float32, copy=False) * np.float32(self.scale * extra_scale))


def exact_qr_svd_merge(
    pairs: Sequence[tuple[LoRAWeight, float]],
    *,
    max_rank: int | None = None,
) -> LoRAWeight:
    """Exact weighted sum of heterogeneous-rank LoRAs with optional skinny QR-SVD compression.

    Computes sum_i w_i * (alpha_i / r_i) * B_i @ A_i without ever materializing [out_dim, in_dim].
    When max_rank is None or >= sum(r_i): exact block concatenation with pre-folded scale (error == 0).
    When max_rank < sum(r_i): exact truncated SVD via skinny QR on B_cat [m, R] and A_cat^T [n, R],
    achieving Eckart-Young optimal rank-k approximation in O((m+n) R^2) instead of O(m*n*min(m,n)).
    """
    if not pairs:
        raise ValueError("pairs must be nonempty")
    out_dim = pairs[0][0].out_dim
    in_dim = pairs[0][0].in_dim
    b_blocks: list[np.ndarray] = []
    a_blocks: list[np.ndarray] = []
    for lw, weight in pairs:
        if (lw.out_dim, lw.in_dim) != (out_dim, in_dim):
            raise ValueError(f"shape mismatch: {(lw.out_dim, lw.in_dim)} != {(out_dim, in_dim)}")
        if not np.isfinite(weight):
            raise ValueError(f"non-finite merge weight: {weight}")
        if weight == 0.0:
            continue
        b_blocks.append(lw.b_eff(weight))
        a_blocks.append(lw.a.astype(np.float32, copy=False))

    if not b_blocks:
        r_out = 1 if max_rank is None else max(1, min(1, max_rank))
        return LoRAWeight(
            a=np.zeros((r_out, in_dim), dtype=np.float32),
            b=np.zeros((out_dim, r_out), dtype=np.float32),
            alpha=float(r_out),
        )

    b_cat = np.concatenate(b_blocks, axis=1)  # [m, R]
    a_cat = np.concatenate(a_blocks, axis=0)  # [R, n]
    total_r = b_cat.shape[1]

    if max_rank is None or total_r <= max_rank:
        # alpha == rank -> scale == 1.0, preserving exact folded weights across heterogeneous ranks.
        return LoRAWeight(a=np.ascontiguousarray(a_cat, dtype=np.float32),
                          b=np.ascontiguousarray(b_cat, dtype=np.float32),
                          alpha=float(total_r))

    if max_rank <= 0:
        raise ValueError(f"max_rank must be positive, got {max_rank}")

    # Skinny QR factorization: B_cat = Q_b R_b, A_cat^T = Q_a R_a
    # => B_cat @ A_cat = Q_b @ (R_b @ R_a^T) @ Q_a^T, where core M = R_b @ R_a^T is only [R, R]!
    q_b, r_b = np.linalg.qr(b_cat.astype(np.float64), mode="reduced")
    q_a, r_a = np.linalg.qr(a_cat.T.astype(np.float64), mode="reduced")
    core = r_b @ r_a.T  # [R', R'']
    u, s, vt = np.linalg.svd(core, full_matrices=False)
    k = min(max_rank, len(s))
    sqrt_s = np.sqrt(np.maximum(s[:k], 0.0))
    b_new = (q_b @ (u[:, :k] * sqrt_s[None, :])).astype(np.float32)
    a_new = ((sqrt_s[:, None] * vt[:k, :]) @ q_a.T).astype(np.float32)
    return LoRAWeight(a=np.ascontiguousarray(a_new), b=np.ascontiguousarray(b_new), alpha=float(k))


def merge_super_adapters(
    adapters: Sequence[tuple[Mapping[str, LoRAWeight], float]],
    *,
    max_rank: int = STRATA_MAX_LORA_RANK,
) -> dict[str, LoRAWeight]:
    """Merge multiple specialist adapters per module with exact scale preservation & optional QR-SVD cap."""
    if not adapters:
        raise ValueError("adapters must be nonempty")
    all_modules = sorted({mod for ad, _ in adapters for mod in ad})
    merged: dict[str, LoRAWeight] = {}
    for mod in all_modules:
        entries = [(ad[mod], w) for ad, w in adapters if mod in ad]
        merged[mod] = exact_qr_svd_merge(entries, max_rank=max_rank)
    return merged


def verify_dense_spine_invariants(
    adapter: Mapping[str, LoRAWeight],
    *,
    require_full_300: bool = True,
    max_rank: int = STRATA_MAX_LORA_RANK,
) -> dict[str, Any]:
    """Pre-train / pre-export assertion gate for the super adapter (shape, rank and frozen-spine checks)."""
    expected = set(expected_dense_spine_modules(with_model_prefix=True))
    expected_no_prefix = set(expected_dense_spine_modules(with_model_prefix=False))
    total_params = 0
    ranks: set[int] = set()
    for mod, lw in adapter.items():
        if any(frag in mod for frag in FORBIDDEN_MODULE_FRAGMENTS):
            raise AssertionError(f"forbidden module present in adapter: {mod}")
        if not _DENSE_SPINE_RE.fullmatch(mod):
            raise AssertionError(f"module outside Dense-Spine regex allowlist: {mod}")
        _, suffix = module_layer_and_suffix(mod)
        exp_out, exp_in = MODULE_SHAPES[suffix]
        if (lw.out_dim, lw.in_dim) != (exp_out, exp_in):
            raise AssertionError(f"{mod}: shape {(lw.out_dim, lw.in_dim)} != expected {(exp_out, exp_in)}")
        if lw.rank > max_rank:
            raise AssertionError(f"{mod}: rank {lw.rank} exceeds Strata max {max_rank}")
        if not (np.isfinite(lw.a).all() and np.isfinite(lw.b).all()):
            raise AssertionError(f"{mod}: non-finite weights")
        total_params += lw.a.size + lw.b.size
        ranks.add(lw.rank)

    if require_full_300:
        keys = set(adapter.keys())
        if keys != expected and keys != expected_no_prefix:
            raise AssertionError(f"expected exact 300 Dense-Spine modules, got {len(keys)}")
    return {
        "n_modules": len(adapter),
        "n_tensors": 2 * len(adapter),
        "total_params": total_params,
        "bf16_bytes": total_params * 2,
        "fp32_bytes": total_params * 4,
        "ranks": sorted(ranks),
    }


def _dtype_tag_and_bytes(arr: np.ndarray) -> tuple[str, bytes]:
    arr_c = np.ascontiguousarray(arr)
    if arr_c.dtype == np.float32:
        return "F32", arr_c.tobytes()
    if arr_c.dtype == np.float16:
        return "F16", arr_c.tobytes()
    raise ValueError(f"unsupported safetensors dtype: {arr_c.dtype}")


def write_safetensors(path: Path, tensors: Mapping[str, np.ndarray], metadata: Mapping[str, str] | None = None) -> str:
    """Zero-dependency safetensors writer (F32/F16) returning SHA-256 hex digest."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        tag, raw = _dtype_tag_and_bytes(tensors[name])
        end = offset + len(raw)
        header[name] = {"dtype": tag, "shape": list(tensors[name].shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as f:
        prefix = struct.pack("<Q", len(header_bytes))
        f.write(prefix)
        h.update(prefix)
        f.write(header_bytes)
        h.update(header_bytes)
        for chunk in chunks:
            f.write(chunk)
            h.update(chunk)
    return h.hexdigest()


def read_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Zero-dependency safetensors reader (F32/F16/BF16 -> float32/float16 numpy)."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError("truncated safetensors header length")
    header_len = struct.unpack("<Q", data[:8])[0]
    if 8 + header_len > len(data):
        raise ValueError("truncated safetensors header")
    header = json.loads(data[8:8 + header_len].decode("utf-8"))
    base = 8 + header_len
    meta = dict(header.pop("__metadata__", {}))
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        s, e = info["data_offsets"]
        raw = data[base + s:base + e]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).copy()
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype!r} for {name}")
        out[name] = arr
    return out, meta


def export_strata_super_adapter(
    adapter: Mapping[str, LoRAWeight],
    out_safetensors: Path,
    *,
    require_full_300: bool = True,
    dtype: str = "F16",
    profile: str = "agent",
) -> dict[str, Any]:
    """Export Dense-Spine Super-Adapter in Strata native SuperLoop safetensors format.

    Each module writes `super.layers.<L>.<strata_target>.lora_A` ([r, in]) and
    `super.layers.<L>.<strata_target>.lora_B_eff` ([out, r], with exact alpha/r pre-folded),
    preventing any global lora_alpha scale distortion across heterogeneous ranks.
    """
    stats = verify_dense_spine_invariants(adapter, require_full_300=require_full_300)
    np_dt = np.float16 if dtype == "F16" else np.float32
    tensors: dict[str, np.ndarray] = {}
    for mod, lw in adapter.items():
        layer, suffix = module_layer_and_suffix(mod)
        st_tgt = STRATA_TARGET_BY_SUFFIX[suffix]
        tensors[f"super.layers.{layer}.{st_tgt}.lora_A"] = lw.a.astype(np_dt, copy=False)
        tensors[f"super.layers.{layer}.{st_tgt}.lora_B_eff"] = lw.b_eff(1.0).astype(np_dt, copy=False)

    meta = {
        "format": "strata_super_dense_spine_v1",
        "arch": "qwen4_exp",
        "profile": profile,
        "pre_folded_scale": "true",
        "n_modules": str(stats["n_modules"]),
    }
    sha256 = write_safetensors(out_safetensors, tensors, metadata=meta)
    sidecar = out_safetensors.with_suffix(".json")
    manifest = {
        "format": "strata_super_dense_spine_v1",
        "arch": "qwen4_exp",
        "profile": profile,
        "pre_folded_scale": True,
        "dtype": dtype,
        "sha256": sha256,
        **stats,
    }
    sidecar.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
