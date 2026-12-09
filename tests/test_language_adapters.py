"""Tests for `fn_adapter/language_adapters.py`: real Node 22 `node --test` execution (ESM + CJS),
lexically-aware JS / Go / Rust test splitters, clean-assertion classification, toolchain detection and
the JavaScript APEX pipeline through `repo_apex.verify_repo_candidates`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from fn_adapter.cross_verify_plugin import TestOutcome
from fn_adapter.language_adapters import (
    GoTestAdapter,
    JavaScriptNodeTestAdapter,
    PythonPytestAdapter,
    RustCargoAdapter,
    condense_tap_failure,
    extract_js_code_block,
    get_language_adapter,
    run_process_tree,
    select_language_adapter,
    split_go_tests,
    split_node_tests,
    split_rust_tests,
)

JS = JavaScriptNodeTestAdapter()
NODE_OK = JS.available()
needs_node = pytest.mark.skipif(not NODE_OK, reason="Node >= 18 not installed")


def _js_repo(tmp_path: Path, pkg_type: str = "module") -> Path:
    repo = tmp_path / f"js_{pkg_type}"
    (repo / "src").mkdir(parents=True)
    (repo / "test").mkdir()
    (repo / "package.json").write_text(json.dumps({"name": "demo", "type": pkg_type, "scripts": {"test": "node --test"}}),
                                       encoding="utf-8")
    if pkg_type == "module":
        (repo / "src" / "calc.js").write_text(
            "export function add(a, b) { return a + b + 1; }\n"
            "export function safeDiv(a, b) { return a / b; }\n"
            "export function boom() { throw new TypeError('boom'); }\n", encoding="utf-8")
    else:
        (repo / "src" / "calc.js").write_text(
            "function add(a, b) { return a + b + 1; }\nfunction safeDiv(a, b) { return a / b; }\n"
            "module.exports = { add, safeDiv };\n", encoding="utf-8")
    return repo


# --------------------------------------------------------------------------------------------------
# JS splitter edge cases
# --------------------------------------------------------------------------------------------------

EDGE_SRC = r'''import { test, it, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { add } from '../src/calc.js';

// comment mentioning test('fake', () => {}) must be ignored
/* block comment: it('also fake', () => { */
const RE = /\(test\)[{}"']/g;
const TPL = `outer ${ add(1, `inner ${ "}" } {`) } }`;
function helper(x) { return { nested: { v: x } }; }

test('object braces', () => {
  assert.deepStrictEqual(helper(1), { nested: { v: 1 } });
});
it("string with } and { and \" quote", () => { assert.equal("}{".length, 2); });
test(`template name`, async () => { assert.ok(TPL.includes('outer')); });
test.skip('skipped', () => { assert.ok(false); });
test.todo('todo');
test('empty', () => {});
test('no fn');
test('regex literal', () => { assert.ok(RE.test('(test){')); });
describe('group', () => {
  let n = 0;
  beforeEach(() => { n = 1; });
  it('inner one', () => { assert.equal(n, 1); });
  describe('deeper', () => {
    it('inner two', () => { assert.equal(n + 1, 2); });
  });
});
test('object braces', () => { assert.ok(true); });
'''


def test_js_split_handles_braces_strings_templates_comments_regex_and_groups():
    units = split_node_tests(EDGE_SRC)
    names = [n for n, _ in units]
    assert names == [
        "test_object_braces", "test_string_with_and_and_quote", "test_template_name", "test_regex_literal",
        "test_group_inner_one", "test_group_deeper_inner_two", "test_object_braces_2",
    ]
    by = dict(units)
    one = by["test_group_inner_one"]
    # Preamble (imports, helpers, regex, template) is shared; siblings are removed; hooks are kept.
    assert "import { add } from '../src/calc.js';" in one and "function helper" in one and "const TPL" in one
    assert "beforeEach(() => { n = 1; });" in one and "it('inner one'" in one
    assert "inner two" not in one and "object braces" not in one and "skipped" not in one
    assert "describe('deeper'" in one  # wrapper kept (now empty)
    # Line numbers are preserved (removed spans become blank lines).
    assert one.count("\n") == EDGE_SRC.count("\n")
    assert "test.skip" not in "".join(by.values())


def test_js_split_rejects_malformed_and_truncated_sources():
    assert split_node_tests("") == []
    assert split_node_tests("test('x', () => { assert.ok(1) }") == []  # unbalanced
    assert split_node_tests("const s = 'unterminated;\ntest('x', () => {});\n") == []
    assert split_node_tests("const t = `never closed ${1}\n") == []
    assert split_node_tests("/* open comment\ntest('x', () => { a(); });\n") == []
    assert split_node_tests("import assert from 'node:assert';\nconst x = 1;\n") == []  # no tests
    assert split_node_tests("test('only empty', () => {   /* nothing */  });\n") == []


def test_js_split_named_helper_function_and_expression_arrow_are_real_tests():
    src = ("import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
           "function check() { assert.equal(1, 1); }\n"
           "test('helper ref', check);\n"
           "test('expr arrow', () => assert.equal(2, 2));\n")
    assert [n for n, _ in split_node_tests(src)] == ["test_helper_ref", "test_expr_arrow"]


def test_js_split_table_driven_loop_falls_back_to_single_unit():
    src = ("import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
           "for (const [a, b] of [[1, 2], [3, 4]]) {\n  test(`case ${a}`, () => { assert.ok(a < b); });\n}\n"
           "test('plain', () => { assert.ok(true); });\n")
    units = split_node_tests(src)
    assert len(units) == 1 and units[0][0] == "all_tests" and units[0][1].startswith("import")


def test_extract_js_code_block_variants():
    assert extract_js_code_block("x\n```javascript\ntest('a', () => {});\n```\n") == "test('a', () => {});\n"
    assert extract_js_code_block("```mjs\nconst a = 1;\n```\n```js\ntest('b', () => { a; });\n```") == "test('b', () => { a; });\n"
    assert extract_js_code_block("<think>```js\nbad\n```</think>```ts\ntest('c', () => {});\n```").startswith("test('c'")
    assert extract_js_code_block("```cjs\ntest('d', () => {});\n").startswith("test('d'")  # unclosed fence
    # A non-JS fence is never returned as JS code.
    assert extract_js_code_block("```python\nprint(1)\n```\ntest('raw', () => {});") == "test('raw', () => {});\n"


# --------------------------------------------------------------------------------------------------
# Real Node execution
# --------------------------------------------------------------------------------------------------

@needs_node
def test_node_esm_execution_and_clean_assertion_filtering(tmp_path: Path):
    repo = _js_repo(tmp_path, "module")
    src = ("import { test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
           "import { add, safeDiv, boom } from '../src/calc.js';\n"
           "test('add ok', () => { assert.equal(add(1, 2), 3); });\n"
           "test('deep', () => { assert.deepStrictEqual([add(0, 0)], [0]); });\n"
           "test('missing throw', () => { assert.throws(() => safeDiv(1, 0), RangeError); });\n"
           "test('wrong error class', () => { assert.throws(() => boom(), RangeError); });\n"
           "test('reference', () => { notDefined(1); });\n"
           "test('type error', () => { const o = undefined; o.x(); });\n")
    units = dict(split_node_tests(src))
    fixed = {"src/calc.js": "export function add(a, b) { return a + b; }\nexport function safeDiv(a, b) {"
                            " if (b === 0) throw new RangeError('div0'); return a / b; }\n"
                            "export function boom() { throw new RangeError('boom'); }\n"}
    res = {n: JS.run_single_test(repo, {}, n, u) for n, u in units.items()}
    assert not any(o.passed for o in res.values())
    clean = {n for n, o in res.items() if JS.is_clean_spec_assertion_failure(o)}
    assert clean == {"test_add_ok", "test_deep", "test_missing_throw", "test_wrong_error_class"}
    for n in ("test_reference", "test_type_error"):
        assert "name: '" in res[n].traceback_excerpt and not JS.is_clean_spec_assertion_failure(res[n])
    # Edits are applied in the isolated checkout only: the fixed candidate passes the assertion tests.
    res_fixed = {n: JS.run_single_test(repo, fixed, n, units[n]) for n in ("test_add_ok", "test_deep", "test_missing_throw", "test_wrong_error_class")}
    assert all(o.passed for o in res_fixed.values()), {n: o.traceback_excerpt for n, o in res_fixed.items()}
    assert "a + b + 1" in (repo / "src" / "calc.js").read_text(encoding="utf-8")  # live repo untouched
    assert not (repo / "test" / "_apex_generated_spec.test.mjs").exists()
    # No host temp paths leak into tracebacks.
    assert all("repo_apex_js_" not in o.traceback_excerpt for o in res.values())


@needs_node
def test_node_cjs_execution_writes_cjs_spec_file(tmp_path: Path):
    repo = _js_repo(tmp_path, "commonjs")
    src = ("const { test } = require('node:test');\nconst assert = require('node:assert/strict');\n"
           "const { add } = require('../src/calc.js');\n"
           "test('cjs pass', () => { assert.equal(add(2, 2), 5); });\n"
           "test('cjs fail', () => { assert.equal(add(2, 2), 4); });\n")
    assert JS.module_format(repo) == "cjs"
    assert JS.generated_test_relpath(repo, src) == "test/_apex_generated_spec.test.cjs"
    out = {n: JS.run_single_test(repo, {}, n, u) for n, u in split_node_tests(src)}
    assert out["test_cjs_pass"].passed is True
    assert out["test_cjs_fail"].passed is False and JS.is_clean_spec_assertion_failure(out["test_cjs_fail"])
    # An ESM-syntax test in a CommonJS repo is written as .mjs (ESM can import CJS modules).
    esm = "import { test } from 'node:test';\nimport assert from 'node:assert/strict';\nimport calc from '../src/calc.js';\n" \
          "test('interop', () => { assert.equal(calc.add(1, 1), 3); });\n"
    assert JS.generated_test_relpath(repo, esm) == "test/_apex_generated_spec.test.mjs"
    assert JS.run_single_test(repo, {}, "interop", esm).passed is True


@needs_node
def test_node_load_time_failures_are_broken_not_clean(tmp_path: Path):
    repo = _js_repo(tmp_path, "module")
    cases = {
        "bad_export": "import { test } from 'node:test';\nimport { nope } from '../src/calc.js';\ntest('x', () => { nope(); });\n",
        "missing_module": "import { test } from 'node:test';\nimport { q } from '../src/missing.js';\ntest('x', () => { q(); });\n",
        "syntax": "import { test } from 'node:test';\ntest('x', () => { let a = ; });\n",
    }
    for name, src in cases.items():
        o = JS.run_single_test(repo, {}, name, src)
        assert o.passed is False and not JS.is_clean_spec_assertion_failure(o), (name, o.traceback_excerpt)
        assert o.traceback_excerpt.strip()


@needs_node
def test_node_timeout_is_bounded_and_not_clean(tmp_path: Path):
    repo = _js_repo(tmp_path, "module")
    src = "import { test } from 'node:test';\ntest('hang', async () => { await new Promise(r => setTimeout(r, 60000)); });\n"
    t0 = time.monotonic()
    o = JS.run_single_test(repo, {}, "hang", src, timeout_s=3.0)
    assert time.monotonic() - t0 < 20
    assert o.passed is False and not JS.is_clean_spec_assertion_failure(o)


def test_js_clean_assertion_classifier_on_synthetic_outputs():
    def oc(tb: str) -> TestOutcome:
        return TestOutcome("t", False, tb, "src")

    assert JS.is_clean_spec_assertion_failure(oc("error: 'Missing expected exception (TypeError).'\n  code: 'ERR_ASSERTION'\n  name: 'AssertionError'"))
    assert JS.is_clean_spec_assertion_failure(oc("Expected values to be strictly equal:\n\n1 !== 2\n"))
    assert JS.is_clean_spec_assertion_failure(oc('error: The error is expected to be an instance of "RangeError". Received "TypeError"\n code: \'ERR_ASSERTION\''))
    for bad in ("name: 'SyntaxError'", "  name: 'ReferenceError'\n code: 'ERR_ASSERTION'", "  name: 'TypeError'",
                "# SyntaxError: Unexpected token ';'\nAssertionError", "Error [ERR_MODULE_NOT_FOUND]: Cannot find module 'x'",
                "TimeoutExpired (8s)", "OSError: [WinError 2]", "failureType: 'testTimeoutFailure' AssertionError",
                "Uncaught TypeError: x is not a function\nAssertionError"):
        assert not JS.is_clean_spec_assertion_failure(oc(bad)), bad
    assert not JS.is_clean_spec_assertion_failure(TestOutcome("t", True, "AssertionError", "s"))
    assert not JS.is_clean_spec_assertion_failure(oc("   "))


def test_condense_tap_failure_drops_stacks_paths_and_durations(tmp_path: Path):
    root = tmp_path / "work"
    raw = (
        "TAP version 13\n# Subtest: t\nnot ok 1 - t\n  ---\n  duration_ms: 1.98\n"
        f"  location: '{str(root)}\\\\test\\\\a.mjs:4:1'\n  failureType: 'testCodeFailure'\n"
        "  error: |-\n    Expected values to be strictly equal:\n    4 !== 3\n  code: 'ERR_ASSERTION'\n"
        "  name: 'AssertionError'\n  stack: |-\n"
        f"    TestContext.<anonymous> (file:///{root.as_posix()}/test/a.mjs:4:27)\n    Test.run (node:internal)\n"
        "  ...\n1..1\n# tests 1\n# pass 0\n# fail 1\n"
    )
    out = condense_tap_failure(raw, (root,))
    assert "Expected values to be strictly equal" in out and "ERR_ASSERTION" in out and "AssertionError" in out
    assert str(root) not in out and root.as_posix() not in out and "duration_ms" not in out and "TestContext" not in out


@needs_node
def test_js_repair_parsing_sniffs_esm_and_cjs_module_format_for_dot_js(tmp_path: Path):
    """Regression: a `.js` repair parsed WITHOUT a repo_dir used to be `node --check`ed as CommonJS, so every
    valid ESM (`export function`) CEGIS repair was rejected and JS CEGIS could never be accepted."""
    esm = "export function total(xs) {\n  return xs.reduce((a, b) => a + b, 0);\n}\n"
    cjs = "function total(xs) { return xs.length; }\nmodule.exports = { total };\n"
    for content in (esm, cjs):
        got = JS.parse_repair_response(json.dumps({"files": {"src/total.js": content}}), {"src/total.js"})
        assert got == {"src/total.js": content}
    # A genuine syntax error is still rejected, for both formats and for fenced single-file answers.
    assert JS.parse_repair_response(json.dumps({"files": {"src/total.js": "export function total( {\n"}}),
                                    {"src/total.js"}) is None
    assert JS.parse_repair_response("```js\nmodule.exports = { total: ;\n```", {"src/total.js"}) is None
    assert JS.parse_repair_response(f"```javascript\n{esm}```", {"src/total.js"}) == {"src/total.js": esm.strip() + "\n"}
    # Explicit extensions keep their own format; a repo's package.json type decides syntax-neutral `.js`.
    assert JS.check_syntax("src/x.mjs", esm) and not JS.check_syntax("src/x.cjs", esm)
    repo = _js_repo(tmp_path, "module")
    assert JS.check_syntax("src/neutral.js", "const x = 1;\n", repo_dir=repo)


def test_run_process_tree_hard_kills_on_timeout(tmp_path: Path):
    child = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
    t0 = time.monotonic()
    rc, out, timed_out = run_process_tree([sys.executable, "-c", child], cwd=tmp_path, timeout_s=2.0)
    assert timed_out is True and rc == 124 and "TimeoutExpired" in out
    assert time.monotonic() - t0 < 25
    rc2, out2, to2 = run_process_tree(["definitely-not-a-binary-xyz"], cwd=tmp_path, timeout_s=5.0)
    assert rc2 == 127 and out2.startswith("OSError") and to2 is False


# --------------------------------------------------------------------------------------------------
# Go / Rust splitters + unavailable toolchains
# --------------------------------------------------------------------------------------------------

GO_SRC = '''package ratelimit

import (
	"errors"
	"strings"
	"testing"
	sc "strconv"
)

// newB is a shared helper.
func newB(t *testing.T) *Bucket {
	t.Helper()
	return New(3, 1) // { comment brace
}

func TestBurst(t *testing.T) {
	b := newB(t)
	if !strings.HasPrefix("ab{c", "a") || b == nil {
		t.Fatal("burst")
	}
	raw := `}{ raw }`
	_ = raw
}

func TestErr(t *testing.T) {
	if !errors.Is(nil, nil) {
		t.Errorf("rune %c", '}')
	}
	_ = sc.Itoa(1)
}

func Testlowercase(t *testing.T) {}
'''


def test_go_split_tests_preamble_and_unused_import_pruning():
    units = dict(split_go_tests(GO_SRC))
    assert list(units) == ["TestBurst", "TestErr"]  # `Testlowercase` is not a Go test name
    burst, err = units["TestBurst"], units["TestErr"]
    assert burst.startswith("package ratelimit") and "func newB" in burst and "func TestErr" not in burst
    assert '"strings"' in burst and '"errors"' not in burst and 'sc "strconv"' not in burst
    assert '"errors"' in err and 'sc "strconv"' in err and '"strings"' not in err and '"testing"' in err
    assert "`}{ raw }`" in burst
    assert split_go_tests("func TestX(t *testing.T) {}\n") == []  # no package clause
    assert split_go_tests("package p\nfunc TestX(t *testing.T) {\n") == []  # truncated


RUST_SRC = '''use ratelimit::Bucket;

fn helper<'a>(s: &'a str) -> &'a str { s }

#[test]
fn burst_clamped() {
    let s = "}{";
    let r = r#"a "quoted" } brace"#;
    let c = '{';
    assert_eq!(helper(s), "}{");
}

#[test]
#[should_panic(expected = "rate")]
fn zero_rate_panics() { Bucket::new(0, 0); }

#[test]
#[ignore]
fn slow() { }

mod nested {
    use super::*;
    #[test]
    fn inner() { assert!(true); /* } nested /* comment */ */ }
}
'''


def test_rust_split_tests_attributes_modules_strings_and_ignore():
    units = dict(split_rust_tests(RUST_SRC))
    assert list(units) == ["burst_clamped", "zero_rate_panics", "nested::inner"]
    zr = units["zero_rate_panics"]
    assert '#[should_panic(expected = "rate")]' in zr and "fn burst_clamped" not in zr and "fn slow" not in zr
    assert "fn helper<'a>" in zr and "use ratelimit::Bucket;" in zr
    assert "fn inner" in units["nested::inner"] and "mod nested" in units["nested::inner"]
    assert split_rust_tests('#[test]\nfn x() { let s = "unterminated; }\n') == []


@pytest.mark.parametrize("adapter_cls,binary", [(GoTestAdapter, "go"), (RustCargoAdapter, "cargo")])
def test_go_and_rust_never_fake_pass_when_toolchain_missing(adapter_cls, binary, tmp_path: Path, monkeypatch):
    import fn_adapter.language_adapters as la

    monkeypatch.setattr(la.shutil, "which", lambda name, *a, **k: None)
    ad = adapter_cls()
    assert ad.available() is False and "toolchain unavailable" in ad.unavailable_reason()
    src = GO_SRC if binary == "go" else RUST_SRC
    name, unit = ad.split_tests(src)[0]
    o = ad.run_single_test(tmp_path, {}, name, unit)
    assert o.passed is False and "OSError" in o.traceback_excerpt and binary in o.traceback_excerpt
    assert ad.is_clean_spec_assertion_failure(o) is False


def test_go_and_rust_clean_assertion_classifiers():
    go, rs = GoTestAdapter(), RustCargoAdapter()
    assert go.is_clean_spec_assertion_failure(TestOutcome("t", False, "--- FAIL: TestBurst (0.00s)\n    x_test.go:9: want 3 got 4\nFAIL", "s"))
    for bad in ("# p\n./x_test.go:3: undefined: Foo\nFAIL [build failed]", "--- FAIL: T\npanic: runtime error: nil", "TimeoutExpired (60s)"):
        assert not go.is_clean_spec_assertion_failure(TestOutcome("t", False, bad, "s"))
    assert rs.is_clean_spec_assertion_failure(TestOutcome("t", False, "thread 'x' panicked at src/lib.rs:3:5:\nassertion `left == right` failed", "s"))
    assert rs.is_clean_spec_assertion_failure(TestOutcome("t", False, "note: test did not panic as expected", "s"))
    for bad in ("error[E0425]: cannot find value", "panicked at x:\ncalled `Option::unwrap()` on a `None` value assertion", "error: could not compile"):
        assert not rs.is_clean_spec_assertion_failure(TestOutcome("t", False, bad, "s"))


# --------------------------------------------------------------------------------------------------
# Detection / selection
# --------------------------------------------------------------------------------------------------

def test_select_language_adapter_detection(tmp_path: Path):
    js = _js_repo(tmp_path, "module")
    assert select_language_adapter(js, ["node", "--test"], []).language == "javascript"
    assert select_language_adapter(js, "npm test", []).language == "javascript"
    assert select_language_adapter(js, "make check", ["src/calc.js"]).language == "javascript"
    py = tmp_path / "py"
    (py / "tests").mkdir(parents=True)
    (py / "tests" / "test_a.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    assert select_language_adapter(py, [sys.executable, "-m", "pytest"], []).language == "python"
    assert select_language_adapter(py, "make", ["src/a.py"]).language == "python"
    assert select_language_adapter(tmp_path, "go test ./...", []).language == "go"
    assert select_language_adapter(tmp_path, "cargo test --all", []).language == "rust"
    other = tmp_path / "cfg"
    other.mkdir()
    assert select_language_adapter(other, [sys.executable, "-c", "pass"], ["config.json"]) is None
    assert get_language_adapter("js").language == "javascript" and get_language_adapter("golang").language == "go"
    with pytest.raises(ValueError):
        get_language_adapter("cobol")


def test_js_context_hints_and_test_file_collection(tmp_path: Path):
    repo = _js_repo(tmp_path, "module")
    (repo / "test" / "public.test.js").write_text("import { test } from 'node:test';\n", encoding="utf-8")
    assert JS.collect_test_files(repo) == ["test/public.test.js"]
    hints = JS.context_hints(repo, ["src/calc.js"])
    assert "ESM" in hints and "test/_apex_generated_spec.test.mjs" in hints
    assert "import { add, safeDiv, boom } from '../src/calc.js';" in hints
    assert PythonPytestAdapter().context_hints(repo) == ""


# --------------------------------------------------------------------------------------------------
# Full JS APEX through repo_apex
# --------------------------------------------------------------------------------------------------

def _git_init(repo: Path) -> None:
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "apex-test@localhost"], ["git", "config", "user.name", "T"],
                ["git", "add", "."], ["git", "commit", "-q", "-m", "base"]):
        subprocess.run(cmd, cwd=repo, check=True)


@needs_node
def test_repo_apex_javascript_full_pipeline_and_generic_fallback(tmp_path: Path):
    from fn_adapter.repo_apex import RepoCandidate, verify_repo_candidates

    repo = tmp_path / "jsrepo"
    (repo / "src").mkdir(parents=True)
    (repo / "test").mkdir()
    (repo / "package.json").write_text('{"name": "c", "type": "module"}', encoding="utf-8")
    (repo / "src" / "clamp.js").write_text("export function clamp(x, lo, hi) { return x; }\n", encoding="utf-8")
    (repo / "test" / "public.test.js").write_text(
        "import { test } from 'node:test';\nimport assert from 'node:assert/strict';\nimport { clamp } from '../src/clamp.js';\n"
        "test('mid', () => { assert.equal(clamp(5, 0, 10), 5); assert.equal(clamp(-3, 0, 10), 0); });\n", encoding="utf-8")
    _git_init(repo)
    a = {"src/clamp.js": "export function clamp(x, lo, hi) { return Math.max(lo, Math.min(hi, x)); }\n"}
    b = {"src/clamp.js": "export function clamp(x, lo, hi) {\n  if (lo > hi) throw new RangeError('lo > hi');\n"
                         "  return Math.max(lo, Math.min(hi, x));\n}\n"}
    spec = ("import { test } from 'node:test';\nimport assert from 'node:assert/strict';\nimport { clamp } from '../src/clamp.js';\n"
            "test('upper', () => { assert.equal(clamp(99, 0, 10), 10); });\n"
            "test('bounds error', () => { assert.throws(() => clamp(1, 5, 2), RangeError); });\n")
    seen_ctx: list[str] = []

    def _spec(ctx):
        seen_ctx.append(ctx["rendered"])
        return spec

    res = verify_repo_candidates(repo, "clamp(x, lo, hi) clamps; throws RangeError when lo > hi.",
                                 [RepoCandidate("A", edits=a), RepoCandidate("B", edits=b)],
                                 test_cmd=["node", "--test"], spec_gen_fn=_spec, meta_gen_fn=lambda ctx: "",
                                 enable_differential=False, enable_cegis=False)
    assert res.language == "javascript" and res.adapter_status == "ok"
    assert res.chosen_name == "B" and res.scores_by_name == {"A": 1, "B": 2}
    assert "## Node.js Test Harness" in seen_ctx[0] and "throw new RangeError" not in seen_ctx[0]  # zero leakage
    assert res.token_usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_calls": 0}
    assert (repo / "src" / "clamp.js").read_text(encoding="utf-8").startswith("export function clamp(x, lo, hi) { return x; }")

    # Node missing on the host -> generic public-pass fallback with an explicit status (never fake verification).
    missing = JavaScriptNodeTestAdapter(node_binary=str(tmp_path / "no-node-here"))
    res2 = verify_repo_candidates(repo, "clamp", [RepoCandidate("A", edits=a), RepoCandidate("B", edits=b)],
                                  test_cmd=["node", "--test"], language_adapter=missing, spec_gen_fn=_spec)
    assert res2.reason == "generic_test_cmd_passed_A" and res2.language == "javascript"
    assert res2.adapter_status.startswith("unavailable:") and res2.total_generated_tests == 0
