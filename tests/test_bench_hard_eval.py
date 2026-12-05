import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from fn_adapter.bench_hard_eval import (
    DIRECT_REGRESSION_TASKS,
    HARD_AGENT_TASKS,
    grade_direct_response,
    verify_hard_benchmark_integrity,
)
from fn_adapter.bench_realistic import RealisticBenchEnv
from fn_adapter.failure_registry import FailureCase, FailureRegistry, default_failure_registry


def test_all_checkouts():
    for task in HARD_AGENT_TASKS:
        env = RealisticBenchEnv(task)
        assert "docs/spec.md" in env.files
        assert "tests/test_hidden.py" not in env.files
        assert task.reference_edits.keys() <= env.files.keys()
    assert verify_hard_benchmark_integrity() == {
        "integrity_passed": True, "hard_tasks": 10, "direct_tasks": 8, "pytest_runs": 36,
    }


def test_direct_response():
    task = DIRECT_REGRESSION_TASKS[0]
    assert all(not t.enable_thinking for t in DIRECT_REGRESSION_TASKS)
    assert grade_direct_response(task, task.reference_code)
    assert grade_direct_response(task, f"Here is the code.\n```python\n{task.reference_code}```\n")
    assert not grade_direct_response(task, "def utf8_slice(text:")
    assert not grade_direct_response(task, "def utf8_slice(*args): return ''")
    assert not grade_direct_response(task, "")


def test_registry_replay(tmp_path):
    path = tmp_path / "history.jsonl"
    registry = default_failure_registry(path)
    seed, = default_failure_registry(path).query()
    assert seed.turn_count == 16 and seed.model_config["thinking_budget"] == 1024
    assert seed.gen_tokens is None
    assert seed.task_key == ("w1c", "dag_scheduler.asc")
    case = FailureCase.create(suite="direct", task_id="histogram", arm="looped",
                              model_config={"T": 2}, failure_class="wrong_answer", turn_count=1,
                              gen_tokens=83, summary="Missed equal heights")
    assert registry.record(case) == case
    assert registry.record(replace(case, summary="Retry", gen_tokens=100)) == case
    reloaded = FailureRegistry(path)
    assert reloaded.query(arm="looped", model_config={"T": 2}) == [case]
    assert [json.loads(line)["case_id"] for line in path.read_text().splitlines()] == [
        seed.case_id, case.case_id]
    other = ("direct", "ratio_sort")
    report = reloaded.compare({seed.task_key: True, case.task_key: False, other: False},
                              baseline={other: True})
    assert report.recovered == (seed.case_id,)
    assert report.unresolved == (case.case_id,)
    assert report.new_reversals == (other,) and not report.passed
    partial = reloaded.compare({seed.task_key: True}, baseline={other: True})
    assert partial.untested == (case.case_id,) and partial.missing_baseline_passes == (other,)
    assert not partial.passed
    assert reloaded.compare({seed.task_key: True, case.task_key: True}).passed
    reloaded.mark_fixed(seed.case_id, "candidate-v2")
    assert FailureRegistry(path).query(arm="a_pure")[0].fixed_by == "candidate-v2"
    assert seed.case_id in reloaded.compare({seed.task_key: False}).unresolved
    with pytest.raises(ValueError):
        reloaded.compare({other: "fail"})


def test_concurrent_records(tmp_path):
    path = tmp_path / "failures.jsonl"
    def record(i):
        case = FailureCase.create(suite="hard", task_id="two_sat_implication", arm="looped",
                                  model_config={"T": i%3}, failure_class="wrong_answer",
                                  turn_count=2, gen_tokens=100, summary="Unsatisfied clause")
        FailureRegistry(path).record(case)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(record, range(9)))
    assert sorted(c.model_config["T"] for c in FailureRegistry(path).query()) == [0,1,2]
