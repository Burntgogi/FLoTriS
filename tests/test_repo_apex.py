"""Property & end-to-end integration tests for generic Git repository APEX verification (`repo_apex.py`)."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import subprocess
import sys
import threading
import urllib.request

import pytest

from fn_adapter.proxy import ProxyPolicyConfig
from fn_adapter.proxy_server import ProxyState, make_handler
from fn_adapter.repo_apex import (
    RepoCandidate,
    apply_edits_to_repo,
    validate_rel_path,
    verify_repo_candidates,
)


def _make_sample_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "README.md").write_text("# Sample Repo\n`clamp(x, lo, hi)` must clamp x to [lo, hi] and raise ValueError if lo > hi.\n", encoding="utf-8")
    (repo / "src" / "mathops.py").write_text("def clamp(x, lo, hi):\n    return x\n", encoding="utf-8")
    (repo / "tests" / "test_mathops.py").write_text(
        "from mathops import clamp\n\ndef test_mid():\n    assert clamp(5, 0, 10) == 5\n    assert clamp(-3, 0, 10) == 0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


def test_validate_rel_path_rejects_traversal_absolute_and_git_paths():
    for bad in ("", "  ", "../secret.py", "src/../../evil.py", "/etc/passwd", "C:/Windows/win.ini", ".git/config"):
        with pytest.raises(ValueError):
            validate_rel_path(bad)
    assert validate_rel_path("src\\mathops.py").as_posix() == "src/mathops.py"


def test_repo_apex_git_diff_isolation_and_differential_selection(tmp_path: Path):
    repo = _make_sample_git_repo(tmp_path)
    orig_src = (repo / "src" / "mathops.py").read_text(encoding="utf-8")

    # Candidate A: handles lo/hi clamping but forgets ValueError on lo > hi (passes public!)
    patch_a = (
        "diff --git a/src/mathops.py b/src/mathops.py\n"
        "--- a/src/mathops.py\n"
        "+++ b/src/mathops.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def clamp(x, lo, hi):\n"
        "-    return x\n"
        "+    return max(lo, min(hi, x))\n"
    )
    # Candidate B: complete spec-faithful implementation
    edits_b = {
        "src/mathops.py": (
            "def clamp(x, lo, hi):\n"
            "    if lo > hi:\n"
            "        raise ValueError('lo > hi')\n"
            "    return max(lo, min(hi, x))\n"
        )
    }

    base_spec_tests = "from mathops import clamp\ndef test_hi():\n    assert clamp(15, 0, 10) == 10\n"
    diff_tests = (
        "import pytest\nfrom mathops import clamp\n"
        "def test_diff_invalid_bounds():\n"
        "    with pytest.raises(ValueError):\n"
        "        clamp(5, 10, 0)\n"
    )

    res = verify_repo_candidates(
        repo,
        "clamp(x, lo, hi) must clamp to [lo, hi] and raise ValueError when lo > hi.",
        [RepoCandidate("A_anchor", unified_diff=patch_a), RepoCandidate("B_full", edits=edits_b)],
        test_cmd=[sys.executable, "-m", "pytest", "-q"],
        generated_test_source=base_spec_tests,
        diff_gen_fn=lambda _e1, _e2: diff_tests,
        enable_cegis=False,
        max_workers=1,
    )
    assert res.chosen_public_ok is True
    assert res.chosen_name == "B_full"
    assert res.differential["triggered"] is True
    assert res.differential["scores"] == {"A_anchor": 0, "B_full": 1}
    # Live repository MUST remain 100% untouched!
    assert (repo / "src" / "mathops.py").read_text(encoding="utf-8") == orig_src

    # Explicit apply writes only the chosen file cleanly
    written = apply_edits_to_repo(repo, res.chosen_edits)
    assert written == ["src/mathops.py"]
    assert "ValueError" in (repo / "src" / "mathops.py").read_text(encoding="utf-8")


def test_repo_apex_pareto_cegis_heals_single_public_ok_candidate(tmp_path: Path):
    repo = _make_sample_git_repo(tmp_path)
    buggy = {"src/mathops.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"}
    fixed = {
        "src/mathops.py": (
            "def clamp(x, lo, hi):\n"
            "    if lo > hi:\n"
            "        raise ValueError('lo > hi')\n"
            "    return max(lo, min(hi, x))\n"
        )
    }
    spec_tests = (
        "import pytest\nfrom mathops import clamp\n\n"
        "def test_upper():\n    assert clamp(99, 0, 10) == 10\n\n"
        "def test_invalid_bounds():\n    with pytest.raises(ValueError):\n        clamp(1, 5, 2)\n"
    )

    res = verify_repo_candidates(
        repo,
        "Raise ValueError if lo > hi.",
        [RepoCandidate("C_single", edits=buggy)],
        test_cmd=[sys.executable, "-m", "pytest", "-q"],
        generated_test_source=spec_tests,
        cegis_fn=lambda _cur, fails: fixed if fails else None,
        enable_cegis=True,
        max_workers=1,
    )
    assert res.chosen_name == "C_single_cegis"
    assert res.cegis["accepted"] is True
    assert res.cegis["repaired_passed"] == 2 and res.cegis["base_passed"] == 1


def test_repo_apex_polyglot_generic_test_cmd_without_pytest(tmp_path: Path):
    repo = tmp_path / "polyglot_repo"
    repo.mkdir()
    (repo / "config.json").write_text('{"mode": "broken"}\n', encoding="utf-8")
    check_cmd = [sys.executable, "-c", "import json; d=json.load(open('config.json')); assert d['mode']=='ok'"]
    res = verify_repo_candidates(
        repo,
        "Set config mode to ok.",
        [
            RepoCandidate("bad_cand", edits={"config.json": '{"mode": "nope"}\n'}),
            RepoCandidate("good_cand", edits={"config.json": '{"mode": "ok"}\n'}),
        ],
        test_cmd=check_cmd,
    )
    assert res.chosen_public_ok is True
    assert res.chosen_name == "good_cand"
    assert res.public_results["bad_cand"]["ok"] is False
    assert res.public_results["good_cand"]["ok"] is True


def test_live_http_apex_repo_verify_endpoint(tmp_path: Path):
    repo = _make_sample_git_repo(tmp_path)
    state = ProxyState("http://127.0.0.1:9", "", ProxyPolicyConfig())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        payload = {
            "repo_dir": str(repo),
            "issue": "clamp(x, lo, hi) must raise ValueError if lo > hi.",
            "test_cmd": [sys.executable, "-m", "pytest", "-q"],
            "candidates": [
                {"name": "A", "edits": {"src/mathops.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n"}},
                {
                    "name": "B",
                    "edits": {
                        "src/mathops.py": "def clamp(x, lo, hi):\n    if lo > hi:\n        raise ValueError()\n    return max(lo, min(hi, x))\n"
                    },
                },
            ],
            "generated_test_source": (
                "import pytest\nfrom mathops import clamp\n"
                "def test_err():\n    with pytest.raises(ValueError):\n        clamp(1, 5, 2)\n"
            ),
            "enable_differential": False,
            "enable_cegis": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/fn-proxy/apex-repo-verify",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["chosen_name"] == "B"
        assert resp["chosen_public_ok"] is True
        assert resp["valid_tests"] == 1
        assert state.stats["apex_verify_calls"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_omit_super_scale_for_vanilla_strata():
    from fn_adapter.proxy import ProxyPolicyConfig, apply_request_policy

    cfg = ProxyPolicyConfig(
        enable_adaptive_superloop=True,
        adaptive_require_delegation=True,
        plain_default_loop_passes=1,
        emit_super_scale=False,
    )
    tool_req = {
        "model": "qwen3.8-flash-next-iq3_s",
        "messages": [{"role": "user", "content": "fix bug"}],
        "tools": [{"type": "function", "function": {"name": "run_tests", "parameters": {}}}],
    }
    out_undel, _ = apply_request_policy(tool_req, cfg)
    assert out_undel["loop_passes"] == 1
    assert "super_scale" not in out_undel

    out_del, _ = apply_request_policy(tool_req, cfg, headers={"X-FN-Loop-Delegate": "1"})
    assert out_del["loop_passes"] == 2
    assert "super_scale" not in out_del

    err_req = {
        **tool_req,
        "messages": [
            {"role": "user", "content": "fix bug"},
            {"role": "tool", "tool_call_id": "t1", "content": "AssertionError: FAILED tests/test_a.py"},
        ],
    }
    out_err, _ = apply_request_policy(err_req, cfg, headers={"X-FN-Loop-Delegate": "1"})
    assert out_err["loop_passes"] == 3
    assert "super_scale" not in out_err


def test_repo_apex_payload_omits_nonstandard_strata_fields(tmp_path: Path, monkeypatch):
    import fn_adapter.repo_apex as ra

    repo = _make_sample_git_repo(tmp_path)
    seen_bodies: list[dict] = []

    def _fake_post(*, base_url, api_key, body, timeout_s=180.0):
        seen_bodies.append(dict(body))
        return "```python\ndef test_ok():\n    assert True\n```"

    monkeypatch.setattr(ra, "_post_chat_completion", _fake_post)
    ra.generate_repo_spec_tests_via_http(
        {"rendered": "clamp must raise ValueError when lo > hi"},
        base_url="http://127.0.0.1:18081",
        api_key="",
        model="qwen3.8-flash-next",
        metamorphic=False,
    )
    assert len(seen_bodies) == 1
    assert "super_scale" not in seen_bodies[0]
    assert "experimental_speed_projection" not in seen_bodies[0]
    assert seen_bodies[0]["loop_passes"] == 2

