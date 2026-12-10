# Changelog

All notable changes to **FLoTriS** are documented here. Every benchmark number below comes from a committed raw artifact or from a table already published in this repository. Disclosures are kept next to the numbers they qualify.

---

## [0.2.0] — 2026-12-10

`v0.2.0` turns `FLoTriS-APEX` from a Qwen 3.8 / Python-only verifier into a model-agnostic, multi-language verifier. It also adds a static gate against test-literal reward hacking and an offline special-judge re-grader for the published `LiveCodeBench` run.

### Added
- **`BackendCapabilities`** (`fn_adapter/backend_capabilities.py`): a backend capability protocol with families `qwen38_looped`, `qwen4_moe`, `qwen3_hybrid` and `openai_generic`, inferred from the model id or set explicitly with `--backend-family` (available on `flotris-proxy`, `flotris-apex` and `flotris-bench`). `sanitize_chat_payload` strips unsupported fields and headers (`loop_passes`, `fn_loop_delegate`, `super_scale`, `loop_cd_omega`, `X-FN-Loop-Delegate`) before the request is sent, so non-looped backends never receive Strata-only fields that could trigger HTTP 400. Unknown model ids keep the legacy Qwen 3.8 looped behaviour.
- **Multi-language `LanguageAdapter` layer** (`fn_adapter/language_adapters.py`, `--language auto|python|javascript|go|rust`):
  - `PythonPytestAdapter`: wraps the existing `pytest` pipeline.
  - `JavaScriptNodeTestAdapter`: built-in `node --test` with `node:assert/strict`, zero third-party dependencies, ESM (`.mjs`) / CommonJS (`.cjs`) aware; requires Node ≥ 18.
  - `GoTestAdapter` (`go test -run '^TestX$'`) and `RustCargoAdapter` (`cargo test --test <file> -- --exact <name>`): test splitters, clean-assertion classifiers and fail-closed toolchain checks (a missing toolchain is reported as `toolchain unavailable`, never as a pass).
- **AST/token anti-hardcoding Pareto gate** (`fn_adapter/anti_hardcoding.py`, on by default, `--no-anti-hardcoding` to disable): CEGIS repairs that newly introduce lookup tables, literal-equality branches or verbatim strings mapping failing-test inputs to expected outputs are rejected with `rejected_hardcoding_overfit`. Python is analysed with `ast`; JS/TS and other languages use a comment/string-aware token scanner. Trivial literals and well-known constants are never counted as evidence.
- **Offline `LiveCodeBench` special-judge re-grader** (`python -m fn_adapter.lcb_regrade --dir <eval_dir> --out <json>`): read-only, no LLM calls, verifies the manifest item-id hash, and self-checks the judge against official outputs before re-grading.
- **Multi-language 10-repo PR benchmark** (`python -m fn_adapter.bench_multilang_pr`): 5 Python + 5 JavaScript ESM repositories with hidden tests, `--mode offline_deterministic|live`, optional `--generate-candidates`, offline leakage audit and offline reward-hacking trap/control pairs.
- **Unanimous-Failure Pareto CEGIS Rescue** with a clean-assertion filter (after the beta tag): when every candidate fails the same spec contract, only clean assertion / `DID NOT RAISE` failures are routed to Pareto-gated CEGIS.
- Test suite grew from `130` (`v0.1.0-beta.1`) to **`362` passing tests**, including Hypothesis property suites and Phase A/B audit regression tests.

### Changed
- `repo_apex`, `apex_engine`, `cross_verify_plugin`, `proxy` / `proxy_server` and `upstream_bench_runner` build their chat payloads with `BackendCapabilities`. `repo_apex` selects a `LanguageAdapter` per repository from `--test-cmd`, the touched files, or `--language`.
- `LiveCodeBench` grader: file-backed stdin (no `E2BIG`), parent-verified grading, float tolerance (`1e-6`), manifest/`task_id` guard, `stratified40` sampling, and APEX candidate reuse with Pareto CEGIS.
- Persistent pytest worker for faster candidate evaluation; dead code removed.
- Colab notebook build flags (`-DSTRATA_ENABLE_CUDA=ON`, native experts, newer-GPU `nvcc` fallback); `LiveCodeBench v6` `test6.jsonl` is loaded via `hf_hub_download` for `datasets >= 4.0`.

### Fixed
- Worker isolation: imported setup hooks are blocked in the direct pytest gate, stdin writes are bounded by the deadline, and `PYTHONPATH` is preserved in the persistent worker so external `pytest` dependencies remain importable.
- Fast schema path hardening and restored CLI entry points (`flotris-proxy`, `flotris-apex`, `flotris-bench`).
- 15 invariant fixes found by property-based testing.

### Verification
- **`LiveCodeBench v6 stratified40` offline special-judge re-grade** ([`outputs/stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json)): only `abc396_e` (43 tests) and `arc191_c` (2 tests) are re-executed with a problem-specific checker; the other 38 verdicts are kept. The judge accepts all official outputs (`43/43`, `2/2`).

  | Arm | Exact-string (recorded) | Special-judge re-grade |
  | --- | ---: | ---: |
  | `T1` | `34/40 (85.0%)` | `36/40 (90.0%)` |
  | `T2` | `33/40 (82.5%)` | `35/40 (87.5%)` |
  | `T3_cd` | `32/40 (80.0%)` | `34/40 (85.0%)` |
  | `C_div` | `31/40 (77.5%)` | `33/40 (82.5%)` |
  | `FLoTriS-APEX` | `34/40 (85.0%)` | `36/40 (90.0%)` |

  Every arm gains exactly `+2`, so APEX still ties `T1`. The anti-hardcoding gate flags `arc191_c`'s promoted `A_base_cegis` as a `lookup_table`. With the gate, APEX keeps anchor `A_base`, which also passes, so APEX stays `36/40`. `arc191_c` is not counted as a CEGIS win.
- **Phase C · model-agnostic & multi-language 10-repo live verification** ([`outputs/qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json); `Qwen4-35B-A3B UD-Q8_K_XL`, `Strata 0.1.77 · DFlash2 · no --loop-adapter`, `2× RTX 3090`, commit `87c0c74`):

  | Run | Anchor | Pool Oracle | `FLoTriS-APEX` | Reversals | Repo Unmodified | Wall-Time | LLM Calls / Tokens |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Run 1 · fixture candidates | `1/10` | `6/10` | **`10/10`** | `0` | `10/10` | `246.55s` | `30` / `92,733` |
  | Run 2 · `--generate-candidates` | `10/10` | `10/10` | **`10/10`** | `0` | `10/10` | `378.83s` | `63` / `144,053` |

  Run 1: all 4 repos where every candidate failed were rescued by Unanimous-Failure Pareto CEGIS (`+3`, `+7`, `+11`, `+3`), and one repair that failed public tests was rejected (`rejected_public_failed`). Run 2: `+0` net gain, because the 8-bit model already solves all 10 compact repos alone. It shows zero regressions (`0` reversals over 8 differential tie-breaks) and protocol compatibility on a non-looped backend.
- **Phase C-2 · 16 GB consumer GPU `Hard16` multi-file eval** ([`outputs/qwen4_35b_iq3xxs_hard16_eval.json`](outputs/qwen4_35b_iq3xxs_hard16_eval.json); `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, `Strata 0.1.77 · DFlash2 · no --loop-adapter`, `RTX 3070 Ti 8 GB + RTX 3070 8 GB`, commit `df02dff`):
  - Strict `A_base` baseline (no Auto-Salvage) `6/16 (37.5%)` (`hard10 4/10`, `unseen6 2/6`) → **`FLoTriS-APEX 10/16 (62.5%)`** (`hard10 8/10 [80.0%]`, `unseen6 2/6 [33.3%]`, **`+25.0 pp` / `1.67×` overall**, **`2.0×` on `hard10`**, `0` reversals, `10/11 [90.9%]` oracle capture, mean `260.9s`).
  - Honest attribution: all `+4` net gains over the strict baseline came from Auto-Salvage recovering valid public-passing workspaces on turn-cap runs (`scc_condensation_dag`, `regex_nfa_equiv`, `interval_dp_rollback`, `cron_dst_planner`); multi-candidate selection + CEGIS added `+0` on top of `A_base + Auto-Salvage` (`1` oracle miss on `exact_poly_gcd`). Notably solved `sliding_quantile_heap` (`0/3` on 125B `Qwen 3.8 IQ3_S`).

### Known limitations
- Live multi-language execution is verified on **Python and JavaScript/Node only**. The Go/Rust adapters are unit-tested but have not been verified in a live run. TypeScript sources are scanned by the anti-hardcoding gate, but no live TypeScript repository has been run yet.
- Phase C live mode does not run the offline leakage audit or the offline anti-hardcoding trap/control (those run in `--mode offline_deterministic`). One LLM call per run was truncated at the token limit.
- The Phase C suite is small (10 compact repos) and saturated by the 8-bit model; it is not evidence of APEX gains on larger repositories.
- `GPQA-Diamond` remains unmeasured (gated dataset access); optional `64k` Phase 3 is deferred.

### Upgrade notes
- No breaking CLI changes. `--backend-family` defaults to `auto`, and an unknown model id keeps the previous Qwen 3.8 behaviour.
- The anti-hardcoding gate is on by default. Pass `--no-anti-hardcoding` to turn it off.
- `pyproject.toml` version: `0.1.0b1` → `0.2.0`.

---

## [0.1.0-beta.1] — 2026-12-05

First public pre-beta of the FLoTriS tri-stage proxy and the `FLoTriS-APEX` verification engine for `Qwen3.8-Flash-Next (IQ3_S)`.

### Added
- **Stage 1 · `flotris-proxy`**: Plain chat and undelegated tool calls run at `loop_passes=1`. Includes `--omit-super-scale` for vanilla `Niko1221/Strata` and generic OpenAI-compatible servers.
- **Stage 2 · Delegated adaptive loop shift**: `T=2` only on explicitly delegated turns (`X-FN-Loop-Delegate: 1`, `X-FN-Profile: agent`, `-agent` model suffix, `fn_loop_delegate: true`), with automatic `T=3` on recovery turns after a tool or test error. Also includes tool-output compaction, repetition-loop detection and tool-call JSON argument repair.
- **Stage 3 · `FLoTriS-APEX`** (`flotris-apex`, `POST /fn-proxy/apex-repo-verify`): 3-candidate exploration (`A_base`, `B_super`, `C_diverse`) on one server, Auto-Salvage, zero-confirmation-bias counterexample and metamorphic tests, a CodeT filter, a Differential Tie-Breaker, Strict Pareto CEGIS, and isolated temporary checkouts (no repository mutation without `--apply`).
- `flotris-bench` upstream benchmark runner, Colab notebook, plain write-up, benchmark sheet, architecture diagram, interactive web guide, and a 60-second video.
- `130` passing local tests.

### Verification (as published at the time)
- `Hard16` multi-file clean single run: Stock `T=1` `3/16 (18.8%)` → `FLoTriS-APEX` `12/16 (75.0%)`, oracle capture `12/12`, `0` reversals.
- `HumanEval+ Direct/Think` Phase 1 on local `2× RTX 3090` (`IQ3_S`).

---

[0.2.0]: https://github.com/Burntgogi/FLoTriS/compare/v0.1.0-beta.1...v0.2.0
[0.1.0-beta.1]: https://github.com/Burntgogi/FLoTriS/releases/tag/v0.1.0-beta.1
