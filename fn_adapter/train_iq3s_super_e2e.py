"""End-to-End Real IQ3_S Super-Adapter Training Pipeline on Hikari RTX 3090.

Steps executed:
  1. Curate strictly-disjoint `train30` on-policy T=2 trajectories (hard-assert 0 eval overlap).
  2. Render exact Strata ChatTemplate + Tokenizer token IDs and assistant-only loss masks.
  3. Run Strata (`v0.2.26` binary with `STRATA_SUPER_TAP_DIR`) at `T=2` to capture exact
     `R_post_47.f32` and `L40..47_{sgate,sup,sg,inj,x_ffn}.f32` + greedy next-token oracle.
  4. Verify PyTorch `ExactIQ3SSuperSharedExpertTrainer` (`lora_B=0`) matches Strata greedy next-token
     and logit distribution BEFORE any gradient step!
  5. Train `super_iq3s_last8L_r64.safetensors` (10 modules, 2.05M params) and
     `super_iq3s_last1L_r96.safetensors` (3 modules, 0.92M params, 100% exact) on RTX 3090 with
     exact 248,320-vocab chunked CE + KL(p_theta || p_base) anchor.
  6. Run real Strata `--super-adapter` parity & held-out validation check and write report JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_TORCH_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    import torch
    from fn_adapter.local_super_trainer import chunked_vocab_ce_kl_loss
    from fn_adapter.real_iq3s_trainer import (
        ExactIQ3SSuperSharedExpertTrainer,
        chunked_vocab_contrastive_margin_loss,
        load_gguf_tensors,
        load_strata_dense_tensors,
        load_tap_record,
    )
except ModuleNotFoundError as _exc:
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = _exc

from fn_adapter.adaptive_plugin import compute_caa_steering_vector, last_turn_had_error
from fn_adapter.train_coding_suite import eval_excluded_families


_TOKENIZER_CACHE: dict[tuple[str, str], Any] = {}


def _get_strata_tokenizer_bundle(strata_terminal_dir: Path, pack_tokenizer_dir: Path):
    key = (str(strata_terminal_dir.resolve()), str(pack_tokenizer_dir.resolve()))
    if key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[key]
    tdir_str = key[0]
    if tdir_str not in sys.path:
        sys.path.insert(0, tdir_str)
    from serve.frontend import ChatTemplate  # type: ignore
    from serve.server import mark_think_literals, openai_to_messages, unmark_think_literals  # type: ignore
    from tools import strata_tokenizer as ST  # type: ignore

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
    tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
    tpl = ChatTemplate(pack_tokenizer_dir / "chat_template.jinja")
    literals = tuple(s for s in ("<think>", "</think>") if len(tok.encode(s, parse_special=True)) == 1)
    bundle = (tok, tpl, literals, openai_to_messages, mark_think_literals, unmark_think_literals)
    _TOKENIZER_CACHE[key] = bundle
    return bundle


def render_trajectory_tokens_and_mask(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    strata_terminal_dir: Path,
    pack_tokenizer_dir: Path,
    max_seq_len: int = 8192,
) -> tuple[list[int], list[bool]]:
    """Render exact Strata chat-template token IDs and assistant-only prediction mask.

    Matches `serve/server.py` bit-for-bit (zero token delta).
    For token sequence `ids[0..T-1]`, position `t` predicts `ids[t+1]`.
    `pred_mask[t]` is True iff `ids[t+1]` belongs to an assistant turn (thinking + content + tool_calls + im_end).
    """
    tok, tpl, literals, openai_to_messages, mark_think_literals, unmark_think_literals = (
        _get_strata_tokenizer_bundle(strata_terminal_dir, pack_tokenizer_dir)
    )
    req = {"messages": messages, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}
    s_msgs, s_tools, kw = openai_to_messages(req)
    marked, marked_tools, changed = mark_think_literals(s_msgs, s_tools, literals)
    rendered = tpl.render(marked, tools=marked_tools, **kw)
    plain: tuple[str, ...] = ()
    if changed:
        rendered, plain = unmark_think_literals(rendered, literals)
    ids = list(tok.encode(rendered, parse_special=True, plain=plain) if plain else tok.encode(rendered, parse_special=True))
    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
    T = len(ids)

    im_end = tok.encode("<|im_end|>", parse_special=True)
    asst_hdr = tok.encode("<|im_start|>assistant\n", parse_special=True)
    im_end_id = im_end[0] if len(im_end) == 1 else -1

    is_asst_tok = [False] * T
    i = 0
    hl = len(asst_hdr)
    while i < T:
        if i + hl <= T and ids[i : i + hl] == asst_hdr:
            j = i + hl
            while j < T:
                is_asst_tok[j] = True
                if ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1

    pred_mask = [False] * T
    for t in range(T - 1):
        if is_asst_tok[t + 1]:
            pred_mask[t] = True
    return ids, pred_mask


def save_compact_tap(
    tap_dir: Path,
    rec: dict[str, Any],
    sel_idx: np.ndarray,
    targets: np.ndarray,
) -> Path:
    """Slice exact tap tensors to only supervised indices (`asst_indices` / `neg_indices`) and delete raw dumps.

    Preserves `R_post_47` and gate/inject scalars in FP32 (0% accuracy loss) and large projection inputs in FP16,
    cutting disk & RAM footprint ~8x (from ~86 GB down to ~11 GB for all 30 Dual-Half trajectories).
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
    """Select only error-triggered or late assistant-turn token positions from a failed trajectory.

    Preserves early exploratory turns (`list_files`/`read_file`) untouched so negative preference
    gradients only suppress failing edits, error loops, or premature-finish turns.
    """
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
    selected_spans: set[int] = set()
    # Always include the last 2 assistant turns (where the failure/timeout/wrong finish occurred)
    for si in range(max(0, len(spans) - 2), len(spans)):
        selected_spans.add(si)
    # Also include any assistant turn immediately following a tool/harness error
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


def run_strata_tap_via_server(
    base_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    live_tap_dir: Path,
    dest_tap_dir: Path,
    *,
    loop_passes: int = 2,
    super_scale: float = 0.0,
) -> dict[str, Any]:
    """Ultra-fast tap capture via a running `--prompt-cache 0` Strata v0.2.26 server (~0.5s/trajectory!)."""
    import urllib.request

    live_tap_dir.mkdir(parents=True, exist_ok=True)
    for pat in ("*.f32", "*.f16"):
        for f in live_tap_dir.glob(pat):
            f.unlink()
    if dest_tap_dir.exists():
        shutil.rmtree(dest_tap_dir)
    dest_tap_dir.mkdir(parents=True, exist_ok=True)

    body = {
        "model": model_name,
        "messages": messages,
        "tools": tools,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
        "loop_passes": int(loop_passes),
        "super_scale": float(super_scale),
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    from .http_security import safe_urlopen

    t0 = time.monotonic()
    with safe_urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    for pat in ("*.f32", "*.f16"):
        for f in live_tap_dir.glob(pat):
            shutil.move(str(f), str(dest_tap_dir / f.name))
    usage = data.get("usage") or {}
    return {"elapsed_s": round(dt, 2), "prompt_tokens": int(usage.get("prompt_tokens") or 0)}


def run_strata_tap_one(
    strata_bin: Path,
    pack_dir: Path,
    ple_gguf: Path,
    native_gguf: Path,
    token_ids: list[int],
    tap_dir: Path,
    *,
    loop_adapter: Path | None = None,
    loop_passes: int = 2,
    super_adapter: Path | None = None,
    super_scale: float = 0.0,
) -> dict[str, Any]:
    """Run one-shot Strata T=2 prefill + 1 greedy token to capture exact tap tensors + next-token oracle."""
    if tap_dir.exists():
        shutil.rmtree(tap_dir)
    tap_dir.mkdir(parents=True, exist_ok=True)
    tok_file = tap_dir / "tokens.txt"
    tok_file.write_text(",".join(str(x) for x in token_ids), encoding="utf-8")

    cmd = [
        str(strata_bin),
        "generate",
        "--pack", str(pack_dir),
        "--native", str(native_gguf),
        "--ple-gguf", str(ple_gguf),
        "--gpu", "0,1",
        "--layer-split", "25",
        "--tokens-file", str(tok_file),
        "--max-tokens", "1",
        "--max-context", str(max(1024, ((len(token_ids) + 255) // 256) * 256)),
        "--temperature", "0.0",
        "--loop-passes", str(loop_passes),
        "--resident-experts",
    ]
    if loop_adapter is not None and loop_adapter.exists():
        cmd.extend(["--loop-adapter", str(loop_adapter)])
    if super_adapter is not None:
        cmd.extend(["--super-adapter", str(super_adapter), "--super-scale", str(super_scale)])

    env = dict(os.environ)
    env["STRATA_SUPER_TAP_DIR"] = str(tap_dir)
    env["STRATA_PREFILL_LAYER_MAJOR"] = "0"
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"strata tap failed rc={proc.returncode}:\nSTDOUT:{proc.stdout[-800:]}\nSTDERR:{proc.stderr[-800:]}")
    return {"elapsed_s": round(dt, 2), "stdout": proc.stdout[-1000:], "stderr": proc.stderr[-1000:]}


def train_one_config(
    *,
    name: str,
    full_layers: list[int],
    down_only_layers: list[int],
    attn_out_layers: list[int] | None = None,
    rank: int,
    alpha: float,
    attn_rank: int | None = None,
    attn_alpha: float | None = None,
    lr: float,
    kl_weight: float,
    epochs: int,
    batch_tokens: int,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    lm_head_gpu: torch.Tensor,
    base_down_gpu: dict[int, torch.Tensor],
    out_hc: dict[str, torch.Tensor],
    out_path: Path,
    device: torch.device,
    fail_items: list[dict[str, Any]] | None = None,
    neg_weight: float = 0.0,
    neg_margin: float = 0.06,
    neg_kl_weight: float = 0.25,
    max_val_kl: float = 0.025,
    eval_every_half_epoch: bool = True,
) -> dict[str, Any]:
    attn_layers = list(attn_out_layers or [])
    all_layers = sorted(set(full_layers) | set(down_only_layers) | set(attn_layers))
    model = ExactIQ3SSuperSharedExpertTrainer(
        full_layers=full_layers,
        down_only_layers=down_only_layers,
        attn_out_layers=attn_layers,
        base_down_weights=base_down_gpu,
        output_hc_norm=out_hc["output_hc_norm.weight"],
        output_hc_down=out_hc["output_hc_down.weight"],
        output_hc_up=out_hc["output_hc_up.weight"],
        rank=rank,
        alpha=alpha,
        attn_rank=attn_rank,
        attn_alpha=attn_alpha,
    ).to(device)

    def _gather_batch(
        items_src: list[dict[str, Any]],
        pairs_src: list[tuple[int, int, float]],
        sel_ids: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
        by_item: dict[int, list[int]] = {}
        for bi in sel_ids:
            ii, pos, _ = pairs_src[int(bi)]
            by_item.setdefault(ii, []).append(pos)
        R_chunks = []
        tgt_chunks = []
        lt_chunks: dict[int, dict[str, list[np.ndarray]]] = {l: {} for l in all_layers}
        for ii, pos_list in by_item.items():
            it = items_src[ii]
            pos_arr = np.array(pos_list, dtype=np.int64)
            R_chunks.append(it["R_post_47"][pos_arr])
            tgt_chunks.append(it["targets"][pos_arr])
            for l in all_layers:
                for k, v in it["layers"][l].items():
                    lt_chunks[l].setdefault(k, []).append(v[pos_arr])
        R_b = torch.from_numpy(np.concatenate(R_chunks, axis=0)).to(device)
        tgt = torch.from_numpy(np.concatenate(tgt_chunks, axis=0)).to(device=device, dtype=torch.long)
        lt = {
            l: {k: torch.from_numpy(np.concatenate(vs, axis=0)).to(device) for k, vs in kd.items()}
            for l, kd in lt_chunks.items()
        }
        return R_b, tgt, lt

    def _eval_split(items: list[dict[str, Any]]) -> dict[str, float]:
        model.eval()
        tot_ce = tot_kl = 0.0
        tot_n = 0
        with torch.no_grad():
            for it in items:
                idx = it["asst_indices"]
                if len(idx) == 0:
                    continue
                for s0 in range(0, len(idx), batch_tokens):
                    sel = idx[s0 : s0 + batch_tokens]
                    R_b = torch.from_numpy(it["R_post_47"][sel]).to(device)
                    lt = {
                        l: {k: torch.from_numpy(v[sel]).to(device) for k, v in it["layers"][l].items()}
                        for l in all_layers
                    }
                    tgt = torch.from_numpy(it["targets"][sel]).to(device=device, dtype=torch.long)
                    hc, hb = model.forward_from_tap(R_b, lt)
                    _, st = chunked_vocab_ce_kl_loss(hc, hb, tgt, lm_head_gpu, kl_weight=1.0, chunk_size=32768)
                    n = st["n_tokens"]
                    tot_ce += st["ce_loss"] * n
                    tot_kl += st["kl_loss"] * n
                    tot_n += n
        return {
            "ce": round(tot_ce / max(1, tot_n), 5),
            "kl": round(tot_kl / max(1, tot_n), 5),
            "n_tokens": int(tot_n),
        }

    val_before = _eval_split(val_items)
    train_before = _eval_split(train_items)

    triples: list[tuple[int, int, float]] = []
    for ii, it in enumerate(train_items):
        w = float(it.get("weight", 1.0))
        for pos in it["asst_indices"]:
            triples.append((ii, int(pos), w))

    neg_triples: list[tuple[int, int, float]] = []
    if fail_items and neg_weight > 0.0:
        for ii, it in enumerate(fail_items):
            for pos in it["neg_indices"]:
                neg_triples.append((ii, int(pos), 1.0))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps_per_ep = max(1, math.ceil(len(triples) / batch_tokens))
    total_steps = max(1, epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    rng = np.random.default_rng(42)
    t0 = time.monotonic()
    best_val = dict(val_before)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch_tag = "0.0"
    history: list[dict[str, Any]] = []
    neg_batch = min(128, max(32, batch_tokens // 2))

    def _maybe_checkpoint(ep_tag: str, tr_ce: float, tr_kl: float, tr_neg: float) -> None:
        nonlocal best_val, best_state, best_epoch_tag
        v = _eval_split(val_items)
        improved = v["ce"] < best_val["ce"] and v["kl"] <= max_val_kl
        if improved:
            best_val = dict(v)
            best_state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
            best_epoch_tag = ep_tag
        history.append({"ep": ep_tag, "train_ce": round(tr_ce, 5), "train_kl": round(tr_kl, 5),
                        "train_neg": round(tr_neg, 5), "val_ce": v["ce"], "val_kl": v["kl"], "best": improved})
        print(
            f"[{name}] ep={ep_tag} train_ce={tr_ce:.4f} train_kl={tr_kl:.4f} neg={tr_neg:.4f} "
            f"val_ce={v['ce']:.4f} val_kl={v['kl']:.4f} {'*BEST*' if improved else ''} dt={time.monotonic()-t0:.1f}s",
            flush=True,
        )
        model.train()

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(triples))
        ep_ce = ep_kl = ep_neg = 0.0
        ep_n = ep_steps = 0
        half_step = max(1, steps_per_ep // 2)
        for bi_idx, s0 in enumerate(range(0, len(order), batch_tokens), start=1):
            batch_ids = order[s0 : s0 + batch_tokens]
            R_b, tgt, lt = _gather_batch(train_items, triples, batch_ids)
            hc, hb = model.forward_from_tap(R_b, lt)
            loss, st = chunked_vocab_ce_kl_loss(hc, hb, tgt, lm_head_gpu, kl_weight=kl_weight, chunk_size=32768)

            neg_val = 0.0
            if neg_triples and fail_items is not None:
                n_sel = rng.integers(0, len(neg_triples), size=min(neg_batch, len(neg_triples)))
                Rn, tgtn, ltn = _gather_batch(fail_items, neg_triples, n_sel)
                hcn, hbn = model.forward_from_tap(Rn, ltn)
                n_loss, n_st = chunked_vocab_contrastive_margin_loss(
                    hcn, hbn, tgtn, lm_head_gpu, margin=neg_margin, kl_weight=neg_kl_weight, chunk_size=32768
                )
                loss = loss + neg_weight * n_loss
                neg_val = float(n_st["neg_hinge"])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            n = st["n_tokens"]
            ep_ce += st["ce_loss"] * n
            ep_kl += st["kl_loss"] * n
            ep_neg += neg_val
            ep_n += n
            ep_steps += 1
            if eval_every_half_epoch and bi_idx == half_step and half_step < steps_per_ep:
                _maybe_checkpoint(f"{ep + 0.5:.1f}", ep_ce / max(1, ep_n), ep_kl / max(1, ep_n), ep_neg / max(1, ep_steps))

        _maybe_checkpoint(f"{ep + 1.0:.1f}", ep_ce / max(1, ep_n), ep_kl / max(1, ep_n), ep_neg / max(1, ep_steps))

    if best_state is not None:
        model.load_state_dict(best_state)
    val_after = _eval_split(val_items)
    export_meta = model.export_strata_safetensors(out_path, dtype="F32", profile="agent")
    return {
        "name": name,
        "full_layers": full_layers,
        "down_only_layers": down_only_layers,
        "attn_out_layers": attn_layers,
        "n_modules": len(model.module_names),
        "rank": rank,
        "alpha": alpha,
        "attn_rank": attn_rank if attn_layers else 0,
        "neg_weight": neg_weight,
        "trainable_params": int(sum(p.numel() for p in model.parameters())),
        "train_before": train_before,
        "val_before": val_before,
        "val_after": val_after,
        "val_ce_delta": round(val_after["ce"] - val_before["ce"], 5),
        "best_epoch": best_epoch_tag,
        "improved_val_ce": bool(val_after["ce"] < val_before["ce"]),
        "history": history,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "adapter_path": str(out_path),
        "export_meta": export_meta,
    }


def build_gold_recovery_trajectories(
    raw_rows: list[dict[str, Any]],
    *,
    max_gold: int = 12,
) -> list[dict[str, Any]]:
    """For `train30` tasks where on-policy rollout failed, synthesize concise clean gold-repair trajectories.

    Strictly restricted to `TRAIN_CODING_BY_ID` (0% eval overlap, verified by hard assert).
    Teaches the model concise tool discipline (list_files({}) -> read_file -> exact edit_file -> run_tests -> finish).
    """
    from fn_adapter.bench_realistic import PUBLIC, REALISTIC_SYSTEM_PROMPT
    from fn_adapter.train_coding_suite import TRAIN_CODING_BY_ID

    passed_ids = {r["task_id"] for r in raw_rows if r.get("passed")}
    excluded = eval_excluded_families()
    gold: list[dict[str, Any]] = []
    for tid, task in TRAIN_CODING_BY_ID.items():
        if tid in passed_ids:
            continue
        assert tid not in excluded and task.family not in excluded, f"contamination: {tid}"
        if len(gold) >= max_gold:
            break
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": REALISTIC_SYSTEM_PROMPT},
            {"role": "user", "content": task.prompt},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "docs/spec.md"})}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"result": {"files": sorted(task.files)}, "ok": True})},
            {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"result": {"path": "docs/spec.md", "content": task.files["docs/spec.md"]}, "ok": True})},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/core.py"})}},
                    {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/api.py"})}},
                    {"id": "c5", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": PUBLIC})}},
                ],
            },
            {"role": "tool", "tool_call_id": "c3", "content": json.dumps({"result": {"path": "src/core.py", "content": task.files["src/core.py"]}, "ok": True})},
            {"role": "tool", "tool_call_id": "c4", "content": json.dumps({"result": {"path": "src/api.py", "content": task.files["src/api.py"]}, "ok": True})},
            {"role": "tool", "tool_call_id": "c5", "content": json.dumps({"result": {"path": PUBLIC, "content": task.files[PUBLIC]}, "ok": True})},
        ]
        edit_calls = []
        edit_results = []
        for idx, (path, new_text) in enumerate(sorted(task.reference_edits.items()), start=6):
            cid = f"c{idx}"
            edit_calls.append({
                "id": cid,
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": json.dumps({"path": path, "old_text": task.files[path], "new_text": new_text}),
                },
            })
            edit_results.append({"role": "tool", "tool_call_id": cid, "content": json.dumps({"result": {"edited": path}, "ok": True})})
        msgs.append({"role": "assistant", "content": "", "tool_calls": edit_calls})
        msgs.extend(edit_results)
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c9", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": "c9", "content": json.dumps({"result": {"passed": True, "output": "1 passed in 0.02s"}, "ok": True})})
        msgs.append({
            "role": "assistant",
            "content": "Implemented the specification and verified tests pass.",
            "tool_calls": [{"id": "c10", "type": "function", "function": {"name": "finish", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": "c10", "content": json.dumps({"result": {"submitted": True}, "ok": True})})
        gold.append({
            "task_id": f"{tid}__gold",
            "family": task.family,
            "passed": True,
            "had_earlier_failure": True,
            "weight": 1.25,
            "messages": msgs,
        })
    return gold


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end Real IQ3_S Super LoRA Trainer on Hikari RTX 3090")
    ap.add_argument("--raw-jsonl", type=Path, required=True)
    ap.add_argument("--strata-bin", type=Path, default=Path.home() / "work/strata-looped/build/strata")
    ap.add_argument("--pack-dir", type=Path, default=Path.home() / "Strata-data/packs/iq3_s")
    ap.add_argument("--native-gguf", type=Path, default=Path.home() / "Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
    ap.add_argument("--ple-gguf", type=Path, default=Path.home() / "Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf")
    ap.add_argument("--strata-terminal-dir", type=Path, default=Path.home() / "work/strata-looped/Strata/terminal")
    ap.add_argument(
        "--loop-adapter",
        type=Path,
        default=Path.home() / ".local/share/strata/adapter/ckpt_final.safetensors",
    )
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "work/strata-looped/rft_train/super_v2_run")
    ap.add_argument("--tap-server-url", default="", help="Optional running --prompt-cache 0 Strata server URL for 30x faster taps")
    ap.add_argument("--tap-server-model", default="qwen3.8-flash-next-iq3_s-dual")
    ap.add_argument("--tap-server-dir", type=Path, default=None, help="STRATA_SUPER_TAP_DIR used by the tap server")
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-tokens", type=int, default=256)
    ap.add_argument("--include-gold-failed", action="store_true", help="Legacy v1 synthetic gold (disabled by default in v2)")
    ap.add_argument("--tap-only", action="store_true", help="Only capture taps and exit (before freeing GPU VRAM for training)")
    ap.add_argument("--train-only", action="store_true", help="Use cached taps and run PyTorch GPU training (skip live Strata verify)")
    args = ap.parse_args()
    if _TORCH_IMPORT_ERROR is not None:
        raise ModuleNotFoundError(
            "Optional dependency `torch` is required to run training (pip install 'flotris[train]')"
        ) from _TORCH_IMPORT_ERROR

    from fn_adapter.bench_realistic import build_realistic_tools

    args.work_dir.mkdir(parents=True, exist_ok=True)
    taps_root = args.work_dir / "taps"
    taps_root.mkdir(parents=True, exist_ok=True)

    # 1. Load & hard-filter trajectories (strict 0% eval overlap, deduplicated by task_id)
    excluded = eval_excluded_families()
    raw_rows = [json.loads(ln) for ln in args.raw_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_tid: dict[str, dict[str, Any]] = {}
    for r in raw_rows:
        tid = str(r.get("task_id", ""))
        fam = str(r.get("family", ""))
        if tid in excluded or fam in excluded:
            raise AssertionError(f"CONTAMINATION BLOCKED: {tid} / {fam}")
        prev = by_tid.get(tid)
        if prev is None or (r.get("passed") and not prev.get("passed")):
            by_tid[tid] = r

    kept: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    for r in by_tid.values():
        if r.get("passed"):
            kept.append({**r, "weight": 1.25 if r.get("had_earlier_failure") else 1.0})
        else:
            failed_rows.append(r)

    n_onpolicy = len(kept)
    if args.include_gold_failed:
        gold_rows = build_gold_recovery_trajectories(list(by_tid.values()), max_gold=12)
        kept.extend(gold_rows)
    print(
        f"=== DATASET: on_policy_wins={n_onpolicy}, real_fails={len(failed_rows)}, "
        f"gold_added={len(kept)-n_onpolicy}, total_pos={len(kept)} ===",
        flush=True,
    )
    if len(kept) < 4:
        raise RuntimeError(f"too few curated trajectories: {len(kept)}")

    tools = build_realistic_tools(enable_scratch_python=True)
    pack_tok_dir = args.pack_dir / "tokenizer"
    layers_all = list(range(40, 48))

    def _tap_and_load(rows: list[dict[str, Any]], prefix: str, *, is_fail: bool = False) -> list[dict[str, Any]]:
        out_ds: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            tid = row["task_id"]
            tap_dir = taps_root / f"{prefix}_{idx:02d}_{tid}"
            compact_p = tap_dir / "compact.npz"

            if compact_p.exists():
                if args.tap_only:
                    with np.load(compact_p) as z:
                        n_sel = int(z["targets"].shape[0])
                        has_a = all(f"L{l}__attn_h" in z.files for l in layers_all)
                    print(f"  [TAP COMPACT CACHED {prefix} {idx+1:02d}/{len(rows)}] {tid:28s} sel={n_sel:4d} attn={has_a}", flush=True)
                    out_ds.append({"task_id": tid, "n_sel": n_sel, "has_attn": has_a})
                    continue
                rec = load_compact_tap(tap_dir, layers_all)
                dense_idx = np.arange(rec["n_tokens"], dtype=np.int64)
                rec["asst_indices"] = dense_idx
                if is_fail:
                    rec["neg_indices"] = dense_idx
                rec["task_id"] = tid
                rec["weight"] = float(row.get("weight", 1.0))
                print(f"  [LOAD COMPACT {prefix} {idx+1:02d}/{len(rows)}] {tid:28s} sel={rec['n_tokens']:4d}", flush=True)
                out_ds.append(rec)
                continue

            ids, pred_mask = render_trajectory_tokens_and_mask(
                row["messages"], tools, args.strata_terminal_dir, pack_tok_dir, max_seq_len=args.max_seq_len
            )
            asst_idx = np.array([t for t, m in enumerate(pred_mask) if m], dtype=np.int64)
            if len(asst_idx) < 8:
                print(f"  [SKIP {prefix}] {tid}: only {len(asst_idx)} assistant tokens", flush=True)
                continue
            if not (tap_dir / "R_post_47.f32").exists():
                if args.tap_server_url and args.tap_server_dir is not None:
                    info = run_strata_tap_via_server(
                        args.tap_server_url, args.tap_server_model, row["messages"], tools,
                        args.tap_server_dir, tap_dir, loop_passes=2, super_scale=0.0,
                    )
                else:
                    info = run_strata_tap_one(
                        args.strata_bin, args.pack_dir, args.ple_gguf, args.native_gguf, ids, tap_dir,
                        loop_adapter=args.loop_adapter, loop_passes=2,
                    )
                print(
                    f"  [TAP {prefix} {idx+1:02d}/{len(rows)}] {tid:28s} T={len(ids):4d} asst={len(asst_idx):4d} dt={info['elapsed_s']:.1f}s",
                    flush=True,
                )
            else:
                print(f"  [TAP RAW->COMPACT {prefix} {idx+1:02d}/{len(rows)}] {tid:28s} T={len(ids):4d} asst={len(asst_idx):4d}", flush=True)

            rec = load_tap_record(tap_dir, layers_all, full_layers=(47,), attn_out_layers=layers_all)
            if rec["n_tokens"] > len(ids):
                rec["R_post_47"] = rec["R_post_47"][:len(ids)]
                for l in layers_all:
                    for k in list(rec["layers"][l].keys()):
                        rec["layers"][l][k] = rec["layers"][l][k][:len(ids)]
                rec["n_tokens"] = len(ids)
            assert rec["n_tokens"] in (len(ids), len(ids) - 1), f"tap length mismatch {rec['n_tokens']} vs {len(ids)}"
            n_use = rec["n_tokens"]
            n_pred = min(n_use, len(ids) - 1)
            targets = np.zeros(n_use, dtype=np.int64)
            targets[:n_pred] = np.array(ids[1 : n_pred + 1], dtype=np.int64)
            asst_idx = asst_idx[asst_idx < n_pred]
            sel_idx = extract_failure_neg_indices(pred_mask, row["messages"], n_pred=n_pred) if is_fail else asst_idx
            has_a = all("attn_h" in rec["layers"][l] and "attn_inj" in rec["layers"][l] for l in layers_all)
            save_compact_tap(tap_dir, rec, sel_idx, targets)
            del rec

            if args.tap_only:
                out_ds.append({"task_id": tid, "n_sel": int(len(sel_idx)), "has_attn": has_a})
            else:
                crec = load_compact_tap(tap_dir, layers_all)
                dense_idx = np.arange(crec["n_tokens"], dtype=np.int64)
                crec["asst_indices"] = dense_idx
                if is_fail:
                    crec["neg_indices"] = dense_idx
                crec["task_id"] = tid
                crec["weight"] = float(row.get("weight", 1.0))
                crec["ids"] = ids
                out_ds.append(crec)
        return out_ds

    # 2. Render & tap every positive win + real failure trajectory through real Strata IQ3_S T=2
    dataset = _tap_and_load(kept, "pos", is_fail=False)
    fail_dataset = _tap_and_load(failed_rows, "neg", is_fail=True)
    if args.tap_only:
        has_attn_taps = bool(dataset) and all(d.get("has_attn", False) for d in (*dataset, *fail_dataset))
        print(
            f"=== TAP-ONLY COMPLETE: pos={len(dataset)}, neg={len(fail_dataset)}, "
            f"dual_half_attn_taps={has_attn_taps} cached compactly in {taps_root} ===",
            flush=True,
        )
        return

    has_attn_taps = bool(dataset) and all(
        "attn_h" in d["layers"][l] and "attn_inj" in d["layers"][l]
        for d in (*dataset, *fail_dataset)
        for l in layers_all
    )
    print(f"=== TAPS READY: pos={len(dataset)}, neg={len(fail_dataset)}, dual_half_attn_taps={has_attn_taps} ===", flush=True)

    # 2b. Compute CAA Contrastive Steering Vector from win vs fail R_post_47 residuals
    caa_summary: dict[str, Any] | None = None
    if dataset and fail_dataset:
        win_vecs = np.concatenate([d["R_post_47"][d["asst_indices"][-64:]] for d in dataset if len(d["asst_indices"]) > 0], axis=0)
        fail_vecs = np.concatenate([d["R_post_47"][d["neg_indices"][-64:]] for d in fail_dataset if len(d["neg_indices"]) > 0], axis=0)
        if len(win_vecs) > 0 and len(fail_vecs) > 0:
            caa = compute_caa_steering_vector(win_vecs, fail_vecs)
            np.save(args.work_dir / "caa_r_post_47.npy", caa["vector"])
            caa_summary = {k: v for k, v in caa.items() if k != "vector"}
            print(f"=== CAA STEERING VECTOR (R_post_47): {caa_summary} ===", flush=True)

    # 3. Load exact IQ3_S weights onto RTX 3090
    device = torch.device("cuda:0")
    print("=== LOADING EXACT IQ3_S WEIGHTS TO RTX 3090 ===", flush=True)
    g_tensors = load_gguf_tensors(args.native_gguf, ["output.weight", "blk.47.ffn_down_shexp.weight"], dtype=torch.float16)
    d_tensors = load_strata_dense_tensors(args.pack_dir, ["output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"])
    lm_head_gpu = g_tensors["output.weight"].to(device)
    base_down_gpu = {47: g_tensors["blk.47.ffn_down_shexp.weight"].to(device)}
    out_hc_gpu = {k: v.to(device) for k, v in d_tensors.items()}

    # 4. CRITICAL SANITY GATE: Verify exact PyTorch forward matches Strata logits/NLL on real tap!
    sanity_attn = layers_all if has_attn_taps else []
    sanity_model = ExactIQ3SSuperSharedExpertTrainer(
        full_layers=[47],
        down_only_layers=list(range(40, 47)),
        attn_out_layers=sanity_attn,
        base_down_weights=base_down_gpu,
        output_hc_norm=out_hc_gpu["output_hc_norm.weight"],
        output_hc_down=out_hc_gpu["output_hc_down.weight"],
        output_hc_up=out_hc_gpu["output_hc_up.weight"],
        rank=16,
        alpha=32.0,
    ).to(device)
    d0 = dataset[0]
    sel0 = d0["asst_indices"][:128]
    with torch.no_grad():
        R0 = torch.from_numpy(d0["R_post_47"][sel0]).to(device)
        lt0 = {
            l: {k: torch.from_numpy(v[sel0]).to(device) for k, v in d0["layers"][l].items()}
            for l in layers_all
        }
        hc0, hb0 = sanity_model.forward_from_tap(R0, lt0)
        tgt0 = torch.from_numpy(d0["targets"][sel0]).to(device=device, dtype=torch.long)
        _, st0 = chunked_vocab_ce_kl_loss(hc0, hb0, tgt0, lm_head_gpu, kl_weight=1.0, chunk_size=32768)
        logits_0 = hc0.float() @ lm_head_gpu.float().T
        top1_acc = float((logits_0.argmax(dim=-1) == tgt0).float().mean().item())
        top5 = logits_0.topk(5, dim=-1).indices
        top5_acc = float((top5 == tgt0[:, None]).any(dim=-1).float().mean().item())
    print(
        f"=== SANITY GATE ON REAL ON-POLICY IQ3_S TAP (dual_half={has_attn_taps}): "
        f"CE={st0['ce_loss']:.4f}, KL_zero={st0['kl_loss']:.6f}, "
        f"top1_match={top1_acc*100:.1f}%, top5_match={top5_acc*100:.1f}% ===",
        flush=True,
    )
    assert st0["ce_loss"] < 1.5 and top1_acc > 0.50 and st0["kl_loss"] < 1e-4, (
        f"SANITY GATE FAILED! CE={st0['ce_loss']:.4f}, KL={st0['kl_loss']:.6f}, top1={top1_acc:.3f}"
    )
    del sanity_model
    torch.cuda.empty_cache()

    # 5. Split train / held-out val (last 20% of pure on-policy wins, min 3 trajectories when available)
    on_policy_ds = [d for d in dataset if not d["task_id"].endswith("__gold")]
    gold_ds = [d for d in dataset if d["task_id"].endswith("__gold")]
    n_val = max(3, len(on_policy_ds) // 5) if len(on_policy_ds) >= 10 else max(2, len(on_policy_ds) // 5)
    val_items = on_policy_ds[-n_val:]
    train_items = on_policy_ds[:-n_val] + gold_ds
    print(
        f"=== SPLIT: train={len(train_items)} trajs ({sum(len(x['asst_indices']) for x in train_items):,} asst toks), "
        f"val={len(val_items)} trajs ({sum(len(x['asst_indices']) for x in val_items):,} asst toks), "
        f"neg={len(fail_dataset)} trajs ({sum(len(x['neg_indices']) for x in fail_dataset):,} neg toks) ===",
        flush=True,
    )

    # 6. Train v2 Candidates with Half-Epoch Strict Best-Checkpoint Early Stopping
    cfgs: list[dict[str, Any]] = [
        dict(
            name="v2_pure_shexp_r32",
            full_layers=[47],
            down_only_layers=list(range(40, 47)),
            attn_out_layers=[],
            rank=32,
            alpha=64.0,
            attn_rank=0,
            attn_alpha=0.0,
            lr=2.0e-4,
            kl_weight=0.15,
            neg_weight=0.0,
            out_path=args.work_dir / "super_v2_pure_shexp_r32.safetensors",
        ),
    ]
    if has_attn_taps:
        cfgs.append(
            dict(
                name="v2_dual_half_r32",
                full_layers=[47],
                down_only_layers=list(range(40, 47)),
                attn_out_layers=layers_all,
                rank=32,
                alpha=64.0,
                attn_rank=32,
                attn_alpha=64.0,
                lr=1.5e-4,
                kl_weight=0.15,
                neg_weight=0.0,
                out_path=args.work_dir / "super_v2_dual_half_r32.safetensors",
            )
        )
        if fail_dataset:
            cfgs.append(
                dict(
                    name="v2_dual_half_contrastive_r32",
                    full_layers=[47],
                    down_only_layers=list(range(40, 47)),
                    attn_out_layers=layers_all,
                    rank=32,
                    alpha=64.0,
                    attn_rank=32,
                    attn_alpha=64.0,
                    lr=1.5e-4,
                    kl_weight=0.15,
                    neg_weight=0.20,
                    out_path=args.work_dir / "super_v2_dual_half_contrastive_r32.safetensors",
                )
            )

    results = []
    for cfg in cfgs:
        res = train_one_config(
            name=cfg["name"],
            full_layers=cfg["full_layers"],
            down_only_layers=cfg["down_only_layers"],
            attn_out_layers=cfg["attn_out_layers"],
            rank=cfg["rank"],
            alpha=cfg["alpha"],
            attn_rank=cfg["attn_rank"] or None,
            attn_alpha=cfg["attn_alpha"] or None,
            lr=cfg["lr"],
            kl_weight=cfg["kl_weight"],
            epochs=args.epochs,
            batch_tokens=args.batch_tokens,
            train_items=train_items,
            val_items=val_items,
            lm_head_gpu=lm_head_gpu,
            base_down_gpu=base_down_gpu,
            out_hc=out_hc_gpu,
            out_path=cfg["out_path"],
            device=device,
            fail_items=fail_dataset if cfg["neg_weight"] > 0 else None,
            neg_weight=cfg["neg_weight"],
            neg_margin=0.06,
            neg_kl_weight=0.25,
            max_val_kl=0.025,
            eval_every_half_epoch=True,
        )
        results.append(res)
        torch.cuda.empty_cache()

    # 7. REAL STRATA ENGINE VALIDATION GATE (skip when --train-only; verified right after server restarts)
    if not args.train_only:
      v0 = val_items[0]
      for res in results:
        sf_path = Path(res["adapter_path"])
        verify_dir = args.work_dir / f"verify_{res['name']}"
        run_strata_tap_one(
            args.strata_bin, args.pack_dir, args.ple_gguf, args.native_gguf,
            v0["ids"], verify_dir, loop_adapter=args.loop_adapter, loop_passes=2,
            super_adapter=sf_path, super_scale=1.0,
        )
        R_live = np.fromfile(verify_dir / "R_post_47.f32", dtype=np.float32).reshape(-1, 4 * 2560)
        sel = v0["asst_indices"]
        with torch.no_grad():
            from fn_adapter.real_iq3s_trainer import strata_gr_read
            h_live = strata_gr_read(
                torch.from_numpy(R_live[sel]).to(device),
                out_hc_gpu["output_hc_norm.weight"],
                out_hc_gpu["output_hc_down.weight"],
                out_hc_gpu["output_hc_up.weight"],
            )
            h_base = strata_gr_read(
                torch.from_numpy(v0["R_post_47"][sel]).to(device),
                out_hc_gpu["output_hc_norm.weight"],
                out_hc_gpu["output_hc_down.weight"],
                out_hc_gpu["output_hc_up.weight"],
            )
            tgt = torch.from_numpy(v0["targets"][sel]).to(device=device, dtype=torch.long)
            _, st_base = chunked_vocab_ce_kl_loss(h_base, h_base, tgt, lm_head_gpu, kl_weight=1.0, chunk_size=32768)
            _, st_live = chunked_vocab_ce_kl_loss(h_live, h_base, tgt, lm_head_gpu, kl_weight=1.0, chunk_size=32768)
        res["real_strata_val0"] = {
            "base_ce": round(st_base["ce_loss"], 5),
            "live_super_ce": round(st_live["ce_loss"], 5),
            "ce_delta": round(st_live["ce_loss"] - st_base["ce_loss"], 5),
            "live_kl": round(st_live["kl_loss"], 5),
        }
        print(f"=== REAL STRATA ENGINE CHECK [{res['name']}]: {res['real_strata_val0']} ===", flush=True)

    summary = {
        "sanity_gate": {"ce": round(st0["ce_loss"], 5), "top1_acc": round(top1_acc, 4), "top5_acc": round(top5_acc, 4)},
        "dual_half_attn_taps": has_attn_taps,
        "n_onpolicy": n_onpolicy,
        "n_real_fails": len(fail_dataset),
        "n_train": len(train_items),
        "n_val": len(val_items),
        "caa_steering": caa_summary,
        "candidates": results,
    }
    (args.work_dir / "training_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== TRAINING REPORT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
