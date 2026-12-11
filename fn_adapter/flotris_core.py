"""Model-agnostic execution, evidence, and cost kernel (`flotris_core`).

Owns ONLY model-independent invariants:
  - `CounterexamplePacket` (v1, <= 2 KB JSON contract; the sole data bridge between adapters)
  - `Ledger` (single source of truth for wall_s, gpu_s, oracle_cpu_s, prompt/completion tokens)
  - `OracleVerdict` & `AtomicCheckpoint` (host-managed verified checkpointing)
  - `ModelAdapter` protocol (model-specialized adapters implement this without importing each other)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence

PACKET_SCHEMA_VERSION = "flotris.counterexample_packet.v1"
MAX_PACKET_BYTES = 2048

FailureClass = Literal["WA", "TLE", "RE"]
OracleKind = Literal["public", "brute", "property", "metamorphic", "invariant"]
PacketHardness = Literal["hard", "soft"]


def stable_sha256(obj: Any) -> str:
    """Deterministic SHA-256 hex digest for specs, code maps, and checkpoints."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class CounterexamplePacket:
    """Compact (<= 2 KB) deterministically reproducible counterexample contract.

    Hardness semantics:
      - `hard`: public test failure OR invariant/property verified without unverified model constants.
                Eligible both as candidate rejection evidence AND generation repair input.
      - `soft`: standalone model-synthesized brute/reference failure.
                Strictly a generation/repair HINT; NEVER rejects a public-passing candidate alone.
    """

    task_id: str
    spec_hash: str
    candidate_hash: str
    shrunk_input: str
    observed: FailureClass
    oracle_kind: OracleKind
    hardness: PacketHardness
    repro_cmd: str
    test_name: str = ""
    expected: str = ""
    actual: str = ""
    seed: int = 0
    schema: str = PACKET_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_compact_json(self, max_bytes: int = MAX_PACKET_BYTES) -> str:
        """Serialize within `max_bytes` UTF-8 by truncating verbose fields deterministically."""
        d = self.to_dict()
        raw = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
        if len(raw.encode("utf-8")) <= max_bytes:
            return raw
        # Shrink longest diagnostic fields first while preserving identity and repro keys.
        for key in ("actual", "expected", "shrunk_input", "repro_cmd"):
            val = str(d.get(key) or "")
            if len(val) > 220:
                d[key] = val[:217] + "..."
                raw = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
                if len(raw.encode("utf-8")) <= max_bytes:
                    return raw
        for key in ("actual", "expected", "shrunk_input"):
            d[key] = str(d.get(key) or "")[:96]
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CounterexamplePacket":
        return cls(
            task_id=str(data["task_id"]),
            spec_hash=str(data["spec_hash"]),
            candidate_hash=str(data["candidate_hash"]),
            shrunk_input=str(data.get("shrunk_input") or ""),
            observed=data["observed"],
            oracle_kind=data["oracle_kind"],
            hardness=data["hardness"],
            repro_cmd=str(data.get("repro_cmd") or ""),
            test_name=str(data.get("test_name") or ""),
            expected=str(data.get("expected") or ""),
            actual=str(data.get("actual") or ""),
            seed=int(data.get("seed") or 0),
            schema=str(data.get("schema") or PACKET_SCHEMA_VERSION),
        )


@dataclass(frozen=True)
class OracleVerdict:
    """Result of executing a non-LLM oracle check against a candidate workspace."""

    passed: bool
    passed_count: int
    total_count: int
    oracle_cpu_s: float
    packets: tuple[CounterexamplePacket, ...] = ()

    @property
    def hard_packets(self) -> tuple[CounterexamplePacket, ...]:
        return tuple(p for p in self.packets if p.hardness == "hard")

    @property
    def soft_packets(self) -> tuple[CounterexamplePacket, ...]:
        return tuple(p for p in self.packets if p.hardness == "soft")


@dataclass(frozen=True)
class AtomicCheckpoint:
    """Host-owned immutable snapshot of the latest verified public-passing workspace."""

    edits: dict[str, str]
    state_hash: str
    public_passed: int
    public_total: int
    turn_index: int
    source: str = "auto_test_on_edit"


@dataclass
class Ledger:
    """Single accounting ledger for Go/No-Go gate decisions (GPU-s, wall-s, CPU-s, tokens)."""

    wall_s: float = 0.0
    gpu_s: float = 0.0
    oracle_cpu_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_calls: int = 0
    oracle_runs: int = 0
    packets_emitted: int = 0
    packets_reproduced: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_model_call(
        self,
        *,
        stage: str,
        gpu_s: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        self.gpu_s += max(0.0, float(gpu_s))
        self.prompt_tokens += max(0, int(prompt_tokens))
        self.completion_tokens += max(0, int(completion_tokens))
        self.model_calls += 1
        ev: dict[str, Any] = {
            "kind": "model_call",
            "stage": stage,
            "gpu_s": round(float(gpu_s), 3),
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
        }
        if extra:
            ev.update(extra)
        self.events.append(ev)

    def record_oracle(self, *, kind: str, cpu_s: float, passed: int, total: int, packets: int = 0) -> None:
        self.oracle_cpu_s += max(0.0, float(cpu_s))
        self.oracle_runs += 1
        self.packets_emitted += max(0, int(packets))
        self.events.append({
            "kind": "oracle",
            "oracle_kind": kind,
            "cpu_s": round(float(cpu_s), 3),
            "passed": int(passed),
            "total": int(total),
            "packets": int(packets),
        })

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_s": round(self.wall_s, 3),
            "gpu_s": round(self.gpu_s, 3),
            "oracle_cpu_s": round(self.oracle_cpu_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "model_calls": self.model_calls,
            "oracle_runs": self.oracle_runs,
            "packets_emitted": self.packets_emitted,
            "packets_reproduced": self.packets_reproduced,
        }


class ModelAdapter(Protocol):
    """Contract implemented independently by `flotris_q38` and `flotris_q4`."""

    @property
    def adapter_name(self) -> str: ...

    def solve(
        self,
        task: Any,
        *,
        evidence: Sequence[CounterexamplePacket] = (),
        ledger: Ledger | None = None,
    ) -> dict[str, Any]: ...
