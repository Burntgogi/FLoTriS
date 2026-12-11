"""Qwen 3.8 Flash-Next (`qwen38_looped`) Specialized Depth & Subspace Adapter (`flotris_q38`).

Owns Qwen 3.8's mutable inference-time state:
  - `StateEpoch`: immutable depth + LoRA mode + prefix digest token. Enforces Astra's state-isolation
    invariant — mixed-depth GDN states / QSA KV caches are NEVER stitched across a depth transition;
    changing `T` or `lora_mode` MUST occur at a stage boundary with explicit prefix re-evaluation.
  - `StageBoundaryDepthController`: defaults to `T=1, lora="off"` (0.00% Direct/Math tax by
    construction) and escalates to `T=2` ONLY on verified public failure or hard counterexample.
  - Strictly isolated from `flotris_q4` (communicates only via `flotris_core.CounterexamplePacket`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence

from .flotris_core import CounterexamplePacket, Ledger, stable_sha256

LoraMode = Literal["off", "all", "pass2", "qsa_shared_only"]


@dataclass(frozen=True)
class StateEpoch:
    """Immutable inference state epoch; prevents silent cross-depth GDN/QSA KV reuse."""

    epoch_id: int
    depth: int
    lora_mode: LoraMode
    prefix_hash: str

    def matches(self, *, depth: int, lora_mode: LoraMode, prefix_hash: str) -> bool:
        return self.depth == depth and self.lora_mode == lora_mode and self.prefix_hash == prefix_hash


class StateEpochMismatchError(RuntimeError):
    """Raised when an operation attempts to reuse KV/GDN state from a different depth or LoRA epoch."""


@dataclass(frozen=True)
class Q38StagePolicy:
    """Stage-boundary depth & LoRA schedule for Qwen 3.8 Flash-Next."""

    initial_depth: int = 1
    escalated_depth: int = 2
    initial_lora: LoraMode = "off"
    escalated_lora: LoraMode = "off"  # upgraded to "pass2" or "qsa_shared_only" only after Phase 0(d) gate
    escalate_on_public_fail: bool = True
    escalate_on_hard_packet: bool = True
    allow_mixed_depth_kv: bool = False  # invariant: MUST remain False


class StageBoundaryDepthController:
    """Controls `T=1 -> T=2` stage-boundary transitions with explicit prefix re-evaluation accounting."""

    def __init__(self, policy: Q38StagePolicy = Q38StagePolicy()) -> None:
        if policy.allow_mixed_depth_kv:
            raise ValueError("mixed-depth GDN/QSA KV stitching is forbidden by StateEpoch invariant")
        self.policy = policy
        self._epoch_seq = 0
        self._current_epoch: StateEpoch | None = None
        self.transitions: list[dict[str, Any]] = []

    @property
    def current_epoch(self) -> StateEpoch | None:
        return self._current_epoch

    def begin_stage(
        self,
        *,
        depth: int,
        lora_mode: LoraMode,
        prefix_messages: Sequence[Mapping[str, Any]],
        reason: str,
    ) -> StateEpoch:
        """Start a clean stage epoch; any depth/LoRA change requires a fresh prefix re-evaluation."""
        if depth not in (1, 2, 3):
            raise ValueError(f"unsupported Q38 loop depth: {depth}")
        p_hash = stable_sha256(list(prefix_messages))
        prev = self._current_epoch
        requires_reeval = prev is None or not prev.matches(depth=depth, lora_mode=lora_mode, prefix_hash=p_hash)
        self._epoch_seq += 1
        epoch = StateEpoch(
            epoch_id=self._epoch_seq,
            depth=depth,
            lora_mode=lora_mode,
            prefix_hash=p_hash,
        )
        self._current_epoch = epoch
        self.transitions.append({
            "epoch_id": epoch.epoch_id,
            "from_depth": None if prev is None else prev.depth,
            "to_depth": depth,
            "from_lora": None if prev is None else prev.lora_mode,
            "to_lora": lora_mode,
            "requires_prefix_reeval": requires_reeval,
            "reason": reason,
        })
        return epoch

    def assert_epoch(self, epoch: StateEpoch, *, depth: int, lora_mode: LoraMode, prefix_hash: str) -> None:
        if self._current_epoch is None or epoch.epoch_id != self._current_epoch.epoch_id:
            raise StateEpochMismatchError(
                f"stale StateEpoch {epoch.epoch_id} (current={getattr(self._current_epoch, 'epoch_id', None)})"
            )
        if not epoch.matches(depth=depth, lora_mode=lora_mode, prefix_hash=prefix_hash):
            raise StateEpochMismatchError(
                f"StateEpoch {epoch.epoch_id} mismatch: expected (T={epoch.depth}, lora={epoch.lora_mode}), "
                f"got (T={depth}, lora={lora_mode})"
            )

    def build_request_params(self, epoch: StateEpoch) -> dict[str, Any]:
        """Translate a verified `StateEpoch` into Strata-compatible request fields."""
        params: dict[str, Any] = {
            "loop_passes": int(epoch.depth),
            "super_scale": 0.0 if epoch.lora_mode == "off" else 1.0,
        }
        if epoch.lora_mode != "off":
            params["super_lora_mode"] = epoch.lora_mode
        return params

    def run_adaptive(
        self,
        *,
        prefix_messages: Sequence[Mapping[str, Any]],
        run_stage_fn: Callable[[StateEpoch, dict[str, Any]], dict[str, Any]],
        evidence: Sequence[CounterexamplePacket] = (),
        ledger: Ledger | None = None,
    ) -> dict[str, Any]:
        """Run Stage 1 (`T=1`, `lora=off`); escalate at stage boundary ONLY on verified failure."""
        led = ledger if ledger is not None else Ledger()
        has_hard = any(p.hardness == "hard" for p in evidence)

        # If caller already supplied a verified hard counterexample packet, start directly at escalated depth.
        if has_hard and self.policy.escalate_on_hard_packet:
            ep = self.begin_stage(
                depth=self.policy.escalated_depth,
                lora_mode=self.policy.escalated_lora,
                prefix_messages=prefix_messages,
                reason="hard_counterexample_packet",
            )
            t0 = time.monotonic()
            out = run_stage_fn(ep, self.build_request_params(ep))
            dt = time.monotonic() - t0
            led.record_model_call(
                stage=f"q38_T{ep.depth}_{ep.lora_mode}",
                gpu_s=dt,
                prompt_tokens=int(out.get("prompt_tokens", 0)),
                completion_tokens=int(out.get("completion_tokens", 0)),
                extra={"epoch_id": ep.epoch_id, "prefix_reeval": True},
            )
            return {
                "final_epoch": ep,
                "escalated": True,
                "result": out,
                "transitions": list(self.transitions),
                "ledger": led.to_dict(),
            }

        # Default: Stage 1 T=1, lora="off" (0% Direct/Math tax).
        ep1 = self.begin_stage(
            depth=self.policy.initial_depth,
            lora_mode=self.policy.initial_lora,
            prefix_messages=prefix_messages,
            reason="initial_fast_pass",
        )
        t0 = time.monotonic()
        res1 = run_stage_fn(ep1, self.build_request_params(ep1))
        dt1 = time.monotonic() - t0
        led.record_model_call(
            stage=f"q38_T{ep1.depth}_{ep1.lora_mode}",
            gpu_s=dt1,
            prompt_tokens=int(res1.get("prompt_tokens", 0)),
            completion_tokens=int(res1.get("completion_tokens", 0)),
            extra={"epoch_id": ep1.epoch_id, "prefix_reeval": True},
        )
        if bool(res1.get("public_ok")) or not self.policy.escalate_on_public_fail:
            return {
                "final_epoch": ep1,
                "escalated": False,
                "result": res1,
                "transitions": list(self.transitions),
                "ledger": led.to_dict(),
            }

        # Stage-boundary escalation: fresh epoch + explicit prefix re-evaluation (never stitch T=1 KV).
        ep2 = self.begin_stage(
            depth=self.policy.escalated_depth,
            lora_mode=self.policy.escalated_lora,
            prefix_messages=prefix_messages,
            reason="public_verification_failed",
        )
        t1 = time.monotonic()
        res2 = run_stage_fn(ep2, self.build_request_params(ep2))
        dt2 = time.monotonic() - t1
        led.record_model_call(
            stage=f"q38_T{ep2.depth}_{ep2.lora_mode}",
            gpu_s=dt2,
            prompt_tokens=int(res2.get("prompt_tokens", 0)),
            completion_tokens=int(res2.get("completion_tokens", 0)),
            extra={"epoch_id": ep2.epoch_id, "prefix_reeval": True},
        )
        chosen = res2 if bool(res2.get("public_ok")) else res1
        return {
            "final_epoch": ep2 if chosen is res2 else ep1,
            "escalated": True,
            "stage1_result": res1,
            "stage2_result": res2,
            "result": chosen,
            "transitions": list(self.transitions),
            "ledger": led.to_dict(),
        }
