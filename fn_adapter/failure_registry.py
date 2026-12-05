"""Persistent benchmark failure corpus and candidate replay comparison.

Outcome keys are (suite, task_id). Compare one candidate configuration per call.
Historical observations keep their original arm, configuration and first report.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path


def _identity(suite, task_id, arm, model_config, failure_class):
    data = [suite, task_id, arm, model_config, failure_class]
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class FailureCase:
    case_id: str
    suite: str
    task_id: str
    arm: str
    model_config: dict
    failure_class: str
    turn_count: int
    gen_tokens: int | None
    summary: str
    recorded_at: str
    fixed_by: str | None = None

    @classmethod
    def create(cls, *, suite, task_id, arm, model_config, failure_class, turn_count,
               gen_tokens, summary):
        identity = _identity(suite, task_id, arm, model_config, failure_class)
        return cls(hashlib.sha256(identity.encode()).hexdigest(), suite, task_id, arm,
                   json.loads(identity)[3], failure_class, turn_count, gen_tokens, summary,
                   datetime.now(timezone.utc).isoformat())

    @property
    def task_key(self):
        return self.suite, self.task_id

    def identity(self):
        return _identity(self.suite, self.task_id, self.arm, self.model_config, self.failure_class)


@dataclass(frozen=True)
class RegressionReport:
    recovered: tuple[str, ...]
    unresolved: tuple[str, ...]
    untested: tuple[str, ...]
    new_reversals: tuple[tuple[str, str], ...]
    missing_baseline_passes: tuple[tuple[str, str], ...]

    @property
    def passed(self):
        return not (self.unresolved or self.untested or self.new_reversals
                    or self.missing_baseline_passes)


class FailureRegistry:
    def __init__(self, path):
        self.path = Path(path)

    def _read(self):
        try:
            stream = self.path.open(encoding="utf-8")
        except FileNotFoundError:
            return []
        with stream:
            return [FailureCase(**json.loads(line)) for line in stream if line.strip()]

    @contextmanager
    def _locked(self):
        # Lock a stable sibling because each commit replaces the data file.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_name(self.path.name + ".lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _write(self, cases):
        out = tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8",
                                          delete=False)
        try:
            with out:
                for case in cases:
                    out.write(json.dumps(asdict(case), ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(out.name, self.path)
        finally:
            Path(out.name).unlink(missing_ok=True)

    def query(self, *, suite=None, task_id=None, arm=None, model_config=None, failure_class=None):
        filters = dict(suite=suite, task_id=task_id, arm=arm, model_config=model_config,
                       failure_class=failure_class)
        with self._locked():
            cases = self._read()
        return [row for row in cases
                if all(value is None or getattr(row, key) == value for key, value in filters.items())]

    def record(self, case: FailureCase) -> FailureCase:
        """Insert once per suite/task/arm/config/failure class and return the stored row."""
        identity = case.identity()
        with self._locked():
            cases = self._read()
            for old in cases:
                if old.identity() == identity:
                    return old
                if old.case_id == case.case_id:
                    raise ValueError(f"conflicting case_id {case.case_id}")
            self._write([*cases, case])
        return case

    def mark_fixed(self, case_id, candidate):
        if not candidate:
            raise ValueError("candidate identifier required")
        with self._locked():
            cases = self._read()
            for i, row in enumerate(cases):
                if row.case_id == case_id:
                    cases[i] = replace(row, fixed_by=candidate)
                    self._write(cases)
                    return cases[i]
        raise KeyError(case_id)

    def compare(self, candidate: Mapping[tuple[str, str], bool], *,
                baseline: Mapping[tuple[str, str], bool] | None = None) -> RegressionReport:
        """Replay every historical task, including fixed cases. Missing results block a pass."""
        if baseline is None:
            baseline = {}
        for outcomes in (candidate, baseline):
            for key, value in outcomes.items():
                if not (isinstance(key, tuple) and len(key) == 2 and
                        all(isinstance(s, str) for s in key) and type(value) is bool):
                    raise ValueError("expected (suite, task_id) -> bool outcomes")
        recovered, unresolved, untested = [], [], []
        for row in self.query():
            if row.task_key not in candidate:
                untested.append(row.case_id)
            elif candidate[row.task_key]:
                recovered.append(row.case_id)
            else:
                unresolved.append(row.case_id)
        previous_passes = {key for key, passed in baseline.items() if passed}
        reversals = sorted(key for key in previous_passes if candidate.get(key) is False)
        missing = sorted(previous_passes - candidate.keys())
        return RegressionReport(tuple(recovered), tuple(unresolved), tuple(untested),
                                tuple(reversals), tuple(missing))


def default_failure_registry(path):
    """Seed the measured w1c failure. The task-level generated token count was not reported."""
    registry = FailureRegistry(path)
    registry.record(FailureCase.create(
        suite="w1c", task_id="dag_scheduler.asc", arm="a_pure",
        model_config={"thinking_budget": 1024, "model": "Qwen 3.8 FN IQ3_S"},
        failure_class="turn_budget_exhausted", turn_count=16, gen_tokens=None,
        summary="Exhausted 16 turns in w1c. The base arm passed the same task.",
    ))
    return registry
