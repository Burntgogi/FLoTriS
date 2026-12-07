"""Compact Dual-Half tap serialization and failure-span extraction primitives for IQ3_S Super-Adapter training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .adaptive_plugin import last_turn_had_error


def save_compact_tap(
    tap_dir: Path,
    rec: dict[str, Any],
    sel_idx: np.ndarray,
    targets: np.ndarray,
) -> Path:
    """Slice exact tap tensors to supervised indices (`asst_indices` / `neg_indices`) and delete raw dumps.

    Preserves `R_post_47` and gate/inject scalars in FP32 (0% accuracy loss) and large projection inputs in FP16.
    """
    sel = np.asarray(sel_idx, dtype=np.int64)
    arrays: dict[str, np.ndarray] = {
        "R_post_47": rec["R_post_47"][sel].astype(np.float32, copy=False),
        "targets": targets[sel].astype(np.int64, copy=False),
        "orig_n_tokens": np.array([int(rec["n_tokens"])], dtype=np.int64),
    }
    fp16_keys = {"sgate_base", "sup_base", "x_ffn", "attn_h"}
    for l, ld in rec["layers"].items():
        for k, v in ld.items():
            dt = np.float16 if k in fp16_keys else np.float32
            arrays[f"L{l}__{k}"] = v[sel].astype(dt, copy=False)
    out_p = tap_dir / "compact.npz"
    tmp_p = tap_dir / "compact_tmp.npz"
    np.savez(tmp_p, **arrays)
    tmp_p.replace(out_p)
    for pat in ("*.f32", "*.f16"):
        for f in tap_dir.glob(pat):
            f.unlink()
    return out_p


def load_compact_tap(tap_dir: Path, layers_all: list[int]) -> dict[str, Any]:
    """Load pre-sliced compact Dual-Half tap record (`0..n_sel-1` dense indexing)."""
    with np.load(tap_dir / "compact.npz") as z:
        R_post = z["R_post_47"].copy()
        targets = z["targets"].copy()
        n_sel = int(targets.shape[0])
        layer_taps: dict[int, dict[str, np.ndarray]] = {l: {} for l in layers_all}
        for key in z.files:
            if key.startswith("L") and "__" in key:
                l_str, name = key[1:].split("__", 1)
                l = int(l_str)
                if l in layer_taps:
                    layer_taps[l][name] = z[key].copy()
    return {
        "n_tokens": n_sel,
        "R_post_47": R_post,
        "targets": targets,
        "layers": layer_taps,
    }


def extract_failure_neg_indices(
    pred_mask: list[bool],
    messages: list[dict[str, Any]],
    *,
    n_pred: int,
    max_neg_tokens: int = 512,
) -> np.ndarray:
    """Select only error-triggered or late assistant-turn token positions from a failed trajectory."""
    spans: list[tuple[int, int]] = []
    i = 0
    lim = min(len(pred_mask), int(n_pred))
    while i < lim:
        if pred_mask[i]:
            j = i
            while j < lim and pred_mask[j]:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    if not spans:
        return np.zeros((0,), dtype=np.int64)

    asst_positions = [k for k, m in enumerate(messages) if m.get("role") == "assistant"]
    selected_spans: set[int] = set(range(max(0, len(spans) - 2), len(spans)))
    for turn_i, msg_i in enumerate(asst_positions):
        if turn_i < len(spans) and last_turn_had_error(messages[:msg_i]):
            selected_spans.add(turn_i)

    chosen: list[int] = []
    for si in sorted(selected_spans):
        s, e = spans[si]
        chosen.extend(range(s, e))
    if len(chosen) > max_neg_tokens:
        chosen = chosen[-max_neg_tokens:]
    return np.array(chosen, dtype=np.int64)
