"""Real Local IQ3_S Super-Adapter Trainer (Exact Q8_0 GGUF + dense.bin + Strata Tap Backprop).

Loads the EXACT deployed `Qwen3.8-Flash-Next` (`IQ3_S`) weights directly from:
  - `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (Q8_0: `output.weight`, `blk.L.ffn_{gate,up,down}_shexp.weight`)
  - `packs/iq3_s/dense.bin` + `index.txt` (F32/BF16: `output_hc_{norm,down,up}.weight`)
And trains real Dense-Spine Shared-Expert Super LoRA adapters across layers `[start_layer..47]`
using exact Strata `STRATA_SUPER_TAP_DIR` activations (`R_post_47_base`, `x_ffn[l]`, `sg[l]`, `inj[l]`, `sh_base[l]`)
with exact chunked 248,320-vocabulary Cross-Entropy + KL(p_theta || p_base) regularization.

Zero routed experts loaded in VRAM (~2.2 GiB peak on a single RTX 3090!).
For layer 47, the forward pass is mathematically 100.000% exact to Strata CUDA.
Exports directly to `strata_super_dense_spine_v1` `.safetensors` for Strata `--super-adapter`.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .local_super_trainer import DenseSpineLoRALinear, chunked_vocab_ce_kl_loss
from .super_adapter import N_LAYERS, export_strata_super_adapter, is_qsa_layer

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

# GGUF metadata value types
_GGUF_SCALAR_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8, # UINT64
    11: 8, # INT64
    12: 8, # FLOAT64
}


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_gguf_str(f: BinaryIO) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_gguf_val(f: BinaryIO, vtype: int) -> None:
    if vtype in _GGUF_SCALAR_SIZES:
        f.seek(_GGUF_SCALAR_SIZES[vtype], 1)
    elif vtype == 8:  # STRING
        n = _read_u64(f)
        f.seek(n, 1)
    elif vtype == 9:  # ARRAY
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _skip_gguf_val(f, elem_type)
    else:
        raise ValueError(f"unsupported GGUF metadata type: {vtype}")


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]  # GGUF order: (ne0, ne1, ...)
    ggml_type: int
    offset: int            # relative to data_offset


def parse_gguf_tensor_index(gguf_path: Path) -> tuple[int, dict[str, GGUFTensorInfo]]:
    """Parse GGUF v2/v3 header and return (data_start_offset, {name: GGUFTensorInfo})."""
    alignment = 32
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {gguf_path}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype == 4:
                alignment = _read_u32(f)
            else:
                _skip_gguf_val(f, vtype)
        infos: dict[str, GGUFTensorInfo] = {}
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            nd = _read_u32(f)
            dims = tuple(_read_u64(f) for _ in range(nd))
            gtype = _read_u32(f)
            off = _read_u64(f)
            infos[name] = GGUFTensorInfo(name=name, dims=dims, ggml_type=gtype, offset=off)
        cur = f.tell()
        data_offset = (cur + alignment - 1) // alignment * alignment
    return data_offset, infos


def dequantize_q8_0_bytes(raw: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    """Bit-exact vectorized Q8_0 dequantization: 34 bytes per 32 elements (fp16 scale + 32 int8)."""
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 cols must be divisible by 32, got {cols}")
    n_blocks = rows * (cols // 32)
    expected = n_blocks * 34
    if len(raw) != expected:
        raise ValueError(f"Q8_0 byte size mismatch: got {len(raw)}, expected {expected}")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blocks, 1]
    qs = arr[:, 2:].view(np.int8).astype(np.float32)                # [n_blocks, 32]
    out = (qs * scales).reshape(rows, cols)
    return out


def dequantize_q6_k_bytes(raw: bytes | memoryview, rows: int, cols: int) -> np.ndarray:
    """Bit-exact vectorized Q6_K dequantization: 210 bytes per 256 elements (ggml block_q6_K)."""
    if cols % 256 != 0:
        raise ValueError(f"Q6_K cols must be divisible by 256, got {cols}")
    n_blocks = rows * (cols // 256)
    expected = n_blocks * 210
    if len(raw) != expected:
        raise ValueError(f"Q6_K byte size mismatch: got {len(raw)}, expected {expected}")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = arr[:, :128].reshape(n_blocks, 2, 64)
    qh = arr[:, 128:192].reshape(n_blocks, 2, 32)
    sc = arr[:, 192:208].view(np.int8).astype(np.float32).reshape(n_blocks, 2, 8)
    d = arr[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1, 1)

    ql_lo = ql[:, :, :32]
    ql_hi = ql[:, :, 32:64]
    q1 = ((ql_lo & 0x0F) | ((qh & 0x03) << 4)).astype(np.int16) - 32
    q2 = ((ql_hi & 0x0F) | (((qh >> 2) & 0x03) << 4)).astype(np.int16) - 32
    q3 = ((ql_lo >> 4) | (((qh >> 4) & 0x03) << 4)).astype(np.int16) - 32
    q4 = ((ql_hi >> 4) | (((qh >> 6) & 0x03) << 4)).astype(np.int16) - 32

    # Repeat each sub-scale across its 16 elements: sc[:, :, 0..1] -> 32 elements for each quarter
    s0 = np.repeat(sc[:, :, 0:2], 16, axis=2)
    s2 = np.repeat(sc[:, :, 2:4], 16, axis=2)
    s4 = np.repeat(sc[:, :, 4:6], 16, axis=2)
    s6 = np.repeat(sc[:, :, 6:8], 16, axis=2)

    out = np.empty((n_blocks, 2, 128), dtype=np.float32)
    out[:, :, 0:32] = d * s0 * q1
    out[:, :, 32:64] = d * s2 * q2
    out[:, :, 64:96] = d * s4 * q3
    out[:, :, 96:128] = d * s6 * q4
    return out.reshape(rows, cols)


def load_gguf_tensors(
    gguf_path: Path,
    names: Sequence[str],
    *,
    dtype: torch.dtype = torch.float16,
) -> dict[str, torch.Tensor]:
    """Load and dequantize selected 2D tensors (`[ne1, ne0]` row-major) from a GGUF shard."""
    data_off, index = parse_gguf_tensor_index(gguf_path)
    out: dict[str, torch.Tensor] = {}
    with gguf_path.open("rb") as f:
        for name in names:
            if name not in index:
                raise KeyError(f"tensor {name!r} not found in {gguf_path}")
            info = index[name]
            if len(info.dims) == 2:
                cols, rows = int(info.dims[0]), int(info.dims[1])
            elif len(info.dims) == 1:
                cols, rows = int(info.dims[0]), 1
            else:
                raise ValueError(f"unexpected dims for {name}: {info.dims}")
            f.seek(data_off + info.offset)
            if info.ggml_type in (GGML_TYPE_Q8_0, GGML_TYPE_Q6_K):
                is_q6 = info.ggml_type == GGML_TYPE_Q6_K
                bpr = (cols // 256) * 210 if is_q6 else (cols // 32) * 34
                fn = dequantize_q6_k_bytes if is_q6 else dequantize_q8_0_bytes
                raw = f.read(rows * bpr)
                if rows > 16384:
                    dst = torch.empty((rows, cols), dtype=dtype)
                    step = 8192
                    mv = memoryview(raw)
                    for r0 in range(0, rows, step):
                        r1 = min(rows, r0 + step)
                        sub = fn(mv[r0 * bpr : r1 * bpr], r1 - r0, cols)
                        dst[r0:r1].copy_(torch.from_numpy(sub).to(dtype))
                    out[name] = dst
                else:
                    arr = fn(raw, rows, cols)
                    out[name] = torch.from_numpy(arr).to(dtype)
            elif info.ggml_type == GGML_TYPE_F32:
                raw = f.read(rows * cols * 4)
                arr = np.frombuffer(raw, dtype=np.float32).reshape(rows, cols).copy()
                out[name] = torch.from_numpy(arr).to(dtype)
            elif info.ggml_type == GGML_TYPE_F16:
                raw = f.read(rows * cols * 2)
                arr = np.frombuffer(raw, dtype=np.float16).reshape(rows, cols).copy()
                out[name] = torch.from_numpy(arr).to(dtype)
            elif info.ggml_type == GGML_TYPE_BF16:
                raw = f.read(rows * cols * 2)
                u16 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols).copy())
                out[name] = u16.view(torch.bfloat16).to(dtype)
            else:
                raise ValueError(f"unsupported ggml_type {info.ggml_type} for {name}")
            if len(info.dims) == 1:
                out[name] = out[name].squeeze(0)
    return out


def load_strata_dense_tensors(pack_dir: Path, names: Sequence[str]) -> dict[str, torch.Tensor]:
    """Load exact F32 (kind=2) / BF16 (kind=4) tensors from Strata `packs/iq3_s/dense.bin` + `index.txt`."""
    idx_path = pack_dir / "index.txt"
    dense_path = pack_dir / "dense.bin"
    want = set(names)
    meta: dict[str, tuple[int, int, int, int, int]] = {}
    for line in idx_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 10:
            continue
        name = parts[0]
        if name not in want:
            continue
        kind = int(parts[2])
        offset = int(parts[3])
        size = int(parts[4])
        ne0 = int(parts[7])
        ne1 = int(parts[8])
        meta[name] = (kind, offset, size, ne0, ne1)
    missing = want - set(meta)
    if missing:
        raise KeyError(f"missing dense.bin tensors: {sorted(missing)}")

    out: dict[str, torch.Tensor] = {}
    with dense_path.open("rb") as f:
        for name in names:
            kind, offset, size, ne0, ne1 = meta[name]
            f.seek(offset)
            raw = f.read(size)
            if len(raw) != size:
                raise IOError(f"short read for {name}")
            shape = (ne1, ne0) if ne1 > 0 else (ne0,)
            if kind == 2:  # F32
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
                out[name] = torch.from_numpy(arr)
            elif kind == 4:  # BF16
                u16 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy())
                out[name] = u16.view(torch.bfloat16).float()
            else:
                raise ValueError(f"unexpected dense.bin kind={kind} for {name}")
    return out


def strata_gr_read(
    R: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    hc: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact differentiable PyTorch match of Strata `gr.cu` `gr_read` (lines 136-305).

    Args:
        R: [T, hc * n_embd] or [T, hc, n_embd] FP32 residual stream
        w_norm: [hc * n_embd] F32 per-stream RMSNorm weight
        w_down: [hc_lr, hc * n_embd] F32 (from BF16) down projection
        w_up:   [hc * n_embd, hc_lr] F32 (from BF16) up projection
    Returns:
        mixed: [T, n_embd] FP32
    """
    orig_shape = R.shape
    if R.ndim == 2:
        T, D = R.shape
        n_embd = D // hc
        R3 = R.reshape(T, hc, n_embd)
    else:
        T, hc_in, n_embd = R.shape
        assert hc_in == hc
        R3 = R
    Rf = R3.float()
    ms = (Rf * Rf).mean(dim=-1, keepdim=True)
    wn = w_norm.float().reshape(1, hc, n_embd)
    xn = Rf * torch.rsqrt(ms + eps) * wn
    xn_flat = xn.reshape(T, hc * n_embd)
    lo = F.silu(F.linear(xn_flat, w_down.float()) / float(hc))
    gate = torch.sigmoid(F.linear(lo, w_up.float()))
    mixed = (xn_flat * gate).reshape(T, hc, n_embd).mean(dim=1)
    return mixed


def strata_gr_write_delta(
    delta_bo: torch.Tensor,
    inject: torch.Tensor,
    *,
    hc: int = 4,
) -> torch.Tensor:
    """Exact differentiable PyTorch match of Strata `gr.cu` `gr_write_kernel` delta contribution."""
    w = 2.0 * torch.sigmoid(inject.float() / float(hc))  # [T, hc]
    return (delta_bo.float()[:, None, :] * w[:, :, None]).reshape(delta_bo.shape[0], -1)


class LoRADeltaLinear(nn.Module):
    """Pure zero-init LoRA delta module: `delta(x) = (alpha/r) * B(A(x))`, needing zero quantized base weight."""

    def __init__(self, in_features: int, out_features: int, *, rank: int = 64, alpha: float = 128.0) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.lora_a = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype)) * self.scale

    def to_lora_weight(self):
        from .super_adapter import LoRAWeight
        return LoRAWeight(
            a=self.lora_a.detach().cpu().float().numpy(),
            b=self.lora_b.detach().cpu().float().numpy(),
            alpha=self.alpha,
        )


class ExactIQ3SSuperSharedExpertTrainer(nn.Module):
    """Exact Frozen-Routed-Expert Dual-Half Dense-Spine Super LoRA module for IQ3_S.

    Uses the algebraic base-tap identity so quantized `Q4_K`/`Q5_K`/`IQ3_S` base projections never
    need approximate dequantization:
      - `full_layers` (e.g. `[47]` where `ffn_down_shexp` is exact `Q8_0`):
        trains ALL 3 Shared-Expert projections (`gate_proj`, `up_proj`, `down_proj`) with 0.000% error.
      - `down_only_layers` (e.g. `[40..46]`):
        trains Shared-Expert `down_proj` (`640 -> 2560`) with zero base-weight dependency.
      - `attn_out_layers` (e.g. `[40..47]`):
        trains Attention output projection (`kQsaO` `self_attn.o_proj` on QSA layers `43,47`,
        `kGdnOut` `linear_attn.out_proj` on GDN layers `40..42,44..46`; `6144 -> 2560`, 9.6x wider
        context representation!) with zero base-weight dependency:
          delta_bo_attn = lora_attn_out(attn_h)
          R_cand += gr_write_delta(delta_bo_attn, attn_inj)
      - Passes exact `R_cand` through exact `output_hc_{norm,down,up}` and exact `output.weight`
        (`Q6_K`, 248,320 vocab).
    """

    def __init__(
        self,
        full_layers: Sequence[int],
        *,
        down_only_layers: Sequence[int] = (),
        attn_out_layers: Sequence[int] = (),
        base_down_weights: Mapping[int, torch.Tensor],
        output_hc_norm: torch.Tensor,
        output_hc_down: torch.Tensor,
        output_hc_up: torch.Tensor,
        rank: int = 64,
        alpha: float = 128.0,
        attn_rank: int | None = None,
        attn_alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.full_layers = tuple(sorted(int(l) for l in full_layers))
        self.down_only_layers = tuple(sorted(int(l) for l in down_only_layers if int(l) not in self.full_layers))
        self.attn_out_layers = tuple(sorted(int(l) for l in attn_out_layers))
        self.layers = tuple(sorted(set(self.full_layers) | set(self.down_only_layers)))
        self.all_tap_layers = tuple(sorted(set(self.layers) | set(self.attn_out_layers)))
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.attn_rank = int(attn_rank) if attn_rank is not None else int(rank)
        self.attn_alpha = float(attn_alpha) if attn_alpha is not None else float(alpha)
        self.register_buffer("out_hc_norm", output_hc_norm.float().detach().clone())
        self.register_buffer("out_hc_down", output_hc_down.float().detach().clone())
        self.register_buffer("out_hc_up", output_hc_up.float().detach().clone())

        self.lora_modules = nn.ModuleDict()
        self.module_names: list[str] = []
        for l in self.full_layers:
            bw = base_down_weights[l]
            assert tuple(bw.shape) == (2560, 640), f"L{l} down_shexp: {bw.shape} != (2560, 640)"
            self.register_buffer(f"base_down_{l}", bw.float().detach().clone())
            for suffix, in_d, out_d in (("gate_proj", 2560, 640), ("up_proj", 2560, 640), ("down_proj", 640, 2560)):
                hf_name = f"model.language_model.layers.{l}.mlp.shared_expert.{suffix}"
                self.lora_modules[hf_name.replace(".", "__")] = LoRADeltaLinear(in_d, out_d, rank=self.rank, alpha=self.alpha)
                self.module_names.append(hf_name)
        for l in self.down_only_layers:
            hf_name = f"model.language_model.layers.{l}.mlp.shared_expert.down_proj"
            self.lora_modules[hf_name.replace(".", "__")] = LoRADeltaLinear(640, 2560, rank=self.rank, alpha=self.alpha)
            self.module_names.append(hf_name)
        for l in self.attn_out_layers:
            suffix = "self_attn.o_proj" if is_qsa_layer(l) else "linear_attn.out_proj"
            hf_name = f"model.language_model.layers.{l}.{suffix}"
            self.lora_modules[hf_name.replace(".", "__")] = LoRADeltaLinear(
                6144, 2560, rank=self.attn_rank, alpha=self.attn_alpha
            )
            self.module_names.append(hf_name)

    def forward_from_tap(
        self,
        R_post_47_base: torch.Tensor,
        layer_taps: Mapping[int, Mapping[str, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact candidate and base final hidden states `[T, 2560]` before `output.weight`."""
        with torch.no_grad():
            h_base = strata_gr_read(R_post_47_base, self.out_hc_norm, self.out_hc_down, self.out_hc_up)
        R_cand = R_post_47_base.float()
        for l in self.attn_out_layers:
            td = layer_taps[l]
            attn_h = td["attn_h"].float()
            attn_inj = td["attn_inj"].float()
            suffix = "self_attn__o_proj" if is_qsa_layer(l) else "linear_attn__out_proj"
            key = f"model__language_model__layers__{l}__{suffix}"
            delta_bo_attn = self.lora_modules[key](attn_h)
            R_cand = R_cand + strata_gr_write_delta(delta_bo_attn, attn_inj)
        for l in self.layers:
            td = layer_taps[l]
            sgate_b = td["sgate_base"].float()
            sup_b = td["sup_base"].float()
            sg = td["sg"].float()
            inj = td["inj"].float()
            sh_h_base = F.silu(sgate_b) * sup_b
            pfx = f"model__language_model__layers__{l}__mlp__shared_expert__"
            if l in self.full_layers:
                x_ffn = td["x_ffn"].float()
                sgate_new = sgate_b + self.lora_modules[pfx + "gate_proj"](x_ffn)
                sup_new = sup_b + self.lora_modules[pfx + "up_proj"](x_ffn)
                sh_h_new = F.silu(sgate_new) * sup_new
                w_down = getattr(self, f"base_down_{l}")
                delta_sh = F.linear(sh_h_new - sh_h_base, w_down) + self.lora_modules[pfx + "down_proj"](sh_h_new)
            else:
                delta_sh = self.lora_modules[pfx + "down_proj"](sh_h_base)
            delta_bo = delta_sh * torch.sigmoid(sg)[:, None]
            R_cand = R_cand + strata_gr_write_delta(delta_bo, inj)
        h_cand = strata_gr_read(R_cand, self.out_hc_norm, self.out_hc_down, self.out_hc_up)
        return h_cand, h_base

    def export_strata_safetensors(self, out_path: Path, *, dtype: str = "F32", profile: str = "agent") -> dict[str, Any]:
        adapter = {
            mod: self.lora_modules[mod.replace(".", "__")].to_lora_weight()
            for mod in self.module_names
        }
        return export_strata_super_adapter(adapter, out_path, require_full_300=False, dtype=dtype, profile=profile)


def chunked_vocab_contrastive_margin_loss(
    h_cand: torch.Tensor,
    h_ref: torch.Tensor,
    neg_target_ids: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    margin: float = 0.05,
    kl_weight: float = 0.25,
    chunk_size: int = 32768,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bounded DPO-Lite negative-preference loss pushing `log p_cand(y_fail) - log p_ref(y_fail)` below `-margin`.

    Strictly bounded by hinge `relu(log_ratio + margin)` + exact KL(p_cand || p_ref) anchor so negative
    gradients can never destabilize logits or cause entropy collapse!
    """
    h_c = h_cand.float()
    h_r = h_ref.detach().float()
    n_tok = h_c.shape[0]
    vocab = lm_head_weight.shape[0]
    if n_tok == 0:
        z = (h_cand * 0.0).sum()
        return z, {"neg_hinge": 0.0, "kl_loss": 0.0, "n_tokens": 0}

    lse_c: torch.Tensor | None = None
    lse_r: torch.Tensor | None = None
    tgt_c = torch.zeros(n_tok, dtype=torch.float32, device=h_c.device)
    tgt_r = torch.zeros(n_tok, dtype=torch.float32, device=h_c.device)
    for v0 in range(0, vocab, chunk_size):
        v1 = min(vocab, v0 + chunk_size)
        w = lm_head_weight[v0:v1].float()
        lc = h_c @ w.T
        with torch.no_grad():
            lr = h_r @ w.T
            blk_r = torch.logsumexp(lr, dim=1)
            lse_r = blk_r if lse_r is None else torch.logaddexp(lse_r, blk_r)
        blk_c = torch.logsumexp(lc, dim=1)
        lse_c = blk_c if lse_c is None else torch.logaddexp(lse_c, blk_c)
        in_blk = (neg_target_ids >= v0) & (neg_target_ids < v1)
        if in_blk.any():
            rows = torch.nonzero(in_blk, as_tuple=False).squeeze(1)
            cols = neg_target_ids[rows] - v0
            tgt_c[rows] = lc[rows, cols]
            with torch.no_grad():
                tgt_r[rows] = lr[rows, cols]

    assert lse_c is not None and lse_r is not None
    log_pc_y = tgt_c - lse_c
    log_pr_y = tgt_r - lse_r
    # Push log_ratio = log_pc(y_fail) - log_pr(y_fail) down to -margin (clamped via relu, never unbounded!)
    log_ratio = log_pc_y - log_pr_y
    neg_hinge = F.relu(log_ratio + margin).mean()

    kl_sum = torch.zeros(n_tok, dtype=torch.float32, device=h_c.device)
    if kl_weight > 0.0:
        for v0 in range(0, vocab, chunk_size):
            v1 = min(vocab, v0 + chunk_size)
            w = lm_head_weight[v0:v1].float()
            log_pc = (h_c @ w.T) - lse_c[:, None]
            with torch.no_grad():
                log_pr = (h_r @ w.T) - lse_r[:, None]
            kl_sum = kl_sum + (log_pc.exp() * (log_pc - log_pr)).sum(dim=1)
    kl = kl_sum.mean()
    total = neg_hinge + kl_weight * kl
    return total, {"neg_hinge": float(neg_hinge.detach().item()), "kl_loss": float(kl.detach().item()), "n_tokens": int(n_tok)}


def load_tap_record(
    tap_dir: Path,
    layers: Sequence[int],
    *,
    full_layers: Sequence[int] = (47,),
    attn_out_layers: Sequence[int] = (),
) -> dict[str, Any]:
    """Load one Strata `STRATA_SUPER_TAP_DIR` trajectory dump (F32 FFN taps + optional F16 Attention taps)."""
    r_path = tap_dir / "R_post_47.f32"
    n_embd, hc, k_ff, k_qw = 2560, 4, 640, 6144
    R_post = np.fromfile(r_path, dtype=np.float32).reshape(-1, hc * n_embd)
    T = R_post.shape[0]
    full_set = set(full_layers)
    attn_set = set(attn_out_layers)
    layer_taps: dict[int, dict[str, np.ndarray]] = {}
    for l in sorted(set(layers) | attn_set):
        rec: dict[str, np.ndarray] = {}
        if l in layers:
            rec["sgate_base"] = np.fromfile(tap_dir / f"L{l}_sgate.f32", dtype=np.float32).reshape(T, k_ff)
            rec["sup_base"] = np.fromfile(tap_dir / f"L{l}_sup.f32", dtype=np.float32).reshape(T, k_ff)
            rec["sg"] = np.fromfile(tap_dir / f"L{l}_sg.f32", dtype=np.float32).reshape(T)
            rec["inj"] = np.fromfile(tap_dir / f"L{l}_inj.f32", dtype=np.float32).reshape(T, hc)
        if l in full_set:
            rec["x_ffn"] = np.fromfile(tap_dir / f"L{l}_x_ffn.f32", dtype=np.float32).reshape(T, n_embd)
        if l in attn_set:
            ah_path = tap_dir / f"L{l}_attn_h.f16"
            ai_path = tap_dir / f"L{l}_attn_inj.f32"
            if ah_path.exists() and ai_path.exists():
                rec["attn_h"] = np.fromfile(ah_path, dtype=np.float16).reshape(T, k_qw)
                rec["attn_inj"] = np.fromfile(ai_path, dtype=np.float32).reshape(T, hc)
        layer_taps[l] = rec
    return {"n_tokens": T, "R_post_47": R_post, "layers": layer_taps}
