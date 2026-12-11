# Changelog

All notable changes to **FLoTriS** are documented here. Every benchmark number below comes from a committed raw artifact or from a table already published in this repository. Disclosures are kept next to the numbers they qualify.

---

## [0.4.0-beta.2] — 2026-12-12

Security-audit hardening and documentation statistics correction (`pyproject.toml` version `0.4.0b2`).

### Security
- **Non-loopback proxy authentication, path allowlist, and body cap** (`fn_adapter/proxy_server.py`, `fn_adapter/proxy.py`):
  - Binding a non-loopback `--host` without `$FLOTRIS_PROXY_TOKEN` now fails closed at startup (exit `2`) unless `--allow-unauthenticated-remote-proxy` is explicitly passed.
  - When proxy auth is active (`--require-proxy-auth` or non-loopback bind), all general routes except `/health` require `Authorization: Bearer $FLOTRIS_PROXY_TOKEN` (`hmac.compare_digest`, HTTP `401` before body read), and the client's proxy token is never forwarded to the upstream server (only the server's configured upstream API key is injected).
  - Proxy request paths are restricted to an explicit allowlist (`/v1/*`, `/chat/completions`, `/models`, `/health`, `/fn-proxy/*`) with control-character and `..` traversal rejection (`400`/`404`), and general POST bodies are capped by `--max-body-bytes` (default `32 MiB`, HTTP `413`).
- **Removed `pickle.loads` from `LiveCodeBench` loader + pinned dataset revision** (`fn_adapter/upstream_bench_runner.py`, `fn_adapter/lcb_regrade.py`):
  - Replaced `pickle.loads` with a primitive-only `pickletools.genops` decoder (`_safe_unpickle_primitive`) that strictly rejects `GLOBAL`, `STACK_GLOBAL`, `REDUCE`, `BUILD`, `NEWOBJ`, `INST`, `OBJ`, `EXT*`, and `PERSID` opcodes, plus a `64 MiB` cap on zlib decompression (`_safe_decompress_zlib`).
  - Pinned `livecodebench/code_generation_lite` downloads to commit `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`.
- **Fail-closed SHA-256 integrity checks** (`fn_adapter/flotris_hetero.py`, `colab/03_colab_upstream_eval_apex.ipynb`):
  - `load_oracle_bundle` now verifies `bundle_sha256` by default (failing closed on missing or mismatched digests) and supports `--expected-bundle-sha256`.
  - Colab Drive cache restores `strata` binaries only when a matching `.sha256` sidecar exists (otherwise rebuilds from source with `-DSTRATA_ENABLE_CUDA=ON` and writes a fresh sidecar) and supports bundle ZIP SHA-256 pinning.
- **Python 3.11 cross-host redirect credential guard + pinned CI actions** (`fn_adapter/http_security.py`, `.github/workflows/ci.yml`):
  - All authenticated `urllib` clients now use `safe_urlopen`, blocking cross-origin redirects on credentialed requests and `https -> http` downgrades.
  - Pinned `actions/checkout`, `actions/setup-python`, and `actions/setup-node` in `.github/workflows/ci.yml` to commit SHAs.
- **OS isolation boundary documented** (`RUNBOOK.md`): added disposable `--network=none` container execution guidance for untrusted repositories and external oracle bundles.

### Documentation (Statistics Corrections)
- **`HeldOut50` `ho_01..21` speed ratio**: corrected `2.85×` (which inadvertently divided the 21-task `UD-Q8` anchor mean `195.85s` by the 50-task `IQ3` mean `68.62s`) to the matched 21-task comparison **`63.56s` vs `195.85s` (`3.08×`)** across two different GPU hosts (`18/21` tie with one swap each: `ho_05` on IQ3 vs `ho_18` on Q8).
- **`CrossOracle12` false-alarm p-value**: standardized summaries and tables on the paired McNemar **`p = 0.015625`** (`7/9 → 0/9` on the same 9 passing anchors) rather than the unpaired Fisher test (`9/12 → 12/12` remains `p = 0.25`).

---

## [0.4.0-beta.1] — 2026-12-11

Preview beta (`pyproject.toml` version `0.4.0b1`) introducing **Heterogeneous Cross-Model Oracle Verification** (`flotris-hetero` / `fn_adapter/flotris_hetero.py`), breaking the same-model self-oracle blind spot diagnosed in `v0.3.0`.

### Added
- **Heterogeneous Cross-Model Oracle Verification (`flotris-hetero`)** (`fn_adapter/flotris_hetero.py`):
  - `export_public_only_specs()`: physically strips `hidden_test` and `reference_edits` before oracle synthesis.
  - `synthesize_heterogeneous_oracle_via_http()` & `generate_oracle_bundle_via_http()`: synthesizes blind spec-only pytest oracles at runtime from any external OpenAI-compatible model endpoint (`--oracle-base-url`, `--oracle-model`, `--oracle-api-key-env`), passes them through `BackendCapabilities`, filters every function with an AST hygiene gate (blocking private `core` imports, OS/network imports, and `open`/`eval`/`exec`/`compile`), and records external oracle latency/tokens under `Ledger` stage `"hetero_oracle_synth"`.
  - Pre-sealed bundle mode (`--oracle-bundle`) and CLI entry point `flotris-hetero = "fn_adapter.flotris_hetero:main"`.
- **Blind `CrossOracle12` 12-task high-difficulty benchmark** (`fn_adapter/bench_cross_oracle12.py`, `0` overlap with `Hard16` and `HeldOut50`, `24/24` starter public failures, `60/60` reference passes) plus a blind 96-test cross-model oracle bundle ([`outputs/cross_oracle12_claude_oracles.json`](outputs/cross_oracle12_claude_oracles.json), `96/96` ground-truth reference pass, `0` false alarms, `0` rejected).

### Verification
- **`CrossOracle12` paired live eval (`Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, 16 GB, `n=12`)** ([`outputs/qwen4_iq3_cross_oracle12_hetero_eval.json`](outputs/qwen4_iq3_cross_oracle12_hetero_eval.json)):
  - `A_anchor` (strict finish): `8/12 (66.7%)`.
  - `A_anchor + Auto-Salvage` (`v0.3.0` default, `1.00×`): `9/12 (75.0%)`, mean `66.33s`.
  - **`v0.4.0` Heterogeneous Cross-Model Oracle K-Plan**: **`12/12 (100.0%)`** (`+3` rescues over Auto-Salvage: `co_01_min_cost_max_flow`, `co_03_myers_diff_3way_merge`, `co_11_tar_ustar_codec`; `0` reversals; `1.60×` student GPU wall-time, mean `106.14s`).
  - **False-alarm & blind-spot head-to-head on the exact same 12 tasks**:
    - On the 9 passing anchor tasks: same-model self-oracle triggered false alarms on `7/9 (77.8%)` vs. heterogeneous oracle `0/9 (0.0%)` (paired McNemar `p = 0.015625`).
    - On the 2 `public_ok=True` hidden failures (`co_01`, `co_11`): same-model self-oracle scored `12/12` and `10/10` (`0/2` detected) due to correlated blind spots, while the heterogeneous oracle detected and rescued `2/2`.
- **Pooled `Auto-Salvage` (`Hard16` + `HeldOut50` + `CrossOracle12`, `n=78`, `IQ3_XXS 16 GB`)**: `50/78 (64.1%) → 63/78 (80.8%)`, `+13` tasks (`+16.7 pp`), `0` reversals, exact two-sided McNemar **`p = 0.00024`**, `1.00×` GPU cost.

### Known limitations
- `CrossOracle12` is a small sample (`n=12`); rescuing all `3/3` failures gives two-sided McNemar `p = 0.25`. This release therefore carries the `beta.1` label pending larger-`n` validation.
- The `1.60×` wall-time overhead measures local student GPU time only; one-time external oracle synthesis cost is separate (recorded under `hetero_oracle_synth` when run live via `--oracle-base-url`).

---

## [0.3.0] — 2026-12-11

`v0.3.0` separates FLoTriS into model-specialized adapter modules, introduces the uncontaminated blind `HeldOut50` multi-file agent benchmark, statistically confirms the zero-overhead `Auto-Salvage` gain across `n=66` tasks (`p = 0.00049`), and enforces a strict deletion rule against same-model self-oracle K-Plan escalation after it showed `+0` net gain at `3.33×` cost.

### Added
- **Model-specialized module separation** (strictly isolated; enforced by AST import tests in `tests/test_flotris_adapters.py`):
  - `fn_adapter/flotris_core.py`: shared kernel primitives (`CounterexamplePacket` capped at `2048 B`, `Ledger`, `OracleVerdict`, `AtomicCheckpoint`, `ModelAdapter`, `stable_sha256`).
  - `fn_adapter/flotris_q38.py`: looped `Qwen 3.8` stage-boundary depth controller (`StageBoundaryDepthController`, `StateEpoch`, `Q38StagePolicy`) with explicit epoch isolation across depth transitions.
  - `fn_adapter/flotris_q4.py`: non-looped `Qwen4` adapter exposing the recommended 1.00× zero-overhead `run_q4_auto_salvage()` entry point alongside opt-in research/external-oracle factories (`Q4KPlanConfig.experimental_v13()`, `Q4KPlanConfig.external_oracle_kplan()`).
- **Blind `HeldOut50` multi-file Python agent benchmark** (`fn_adapter/bench_heldout50.py`, `bench_heldout50_a.py`, `bench_heldout50_b.py`, `outputs/heldout50_manifest.json`, `tests/test_heldout50_integrity.py`):
  - 50 brand-new multi-file tasks (`ho_01_*`..`ho_50_*`, `0` overlap with `Hard16`) constructed blind to the frozen solver (`2fc13dd`) across two independent model families (25 tasks each).
  - Public and hidden pytest suites import only `api.evaluate` (never internal `core` symbols). Automated integrity verification confirms all 50 starter skeletons fail public tests and all 50 reference edits pass 100% of public and hidden tests.
  - Deterministic SHA-256 manifest (`suite_sha256=e543a2f6...`, `item_ids_sha256=b9565f4d...`) plus exact two-sided binomial McNemar paired evaluator (`python -m fn_adapter.bench_heldout50 --eval-live`).

### Changed (Deletion Rule Enforced)
- **`flotris_q4` default path simplified to 1.00× `Auto-Salvage`**: `Q4KPlanConfig` now defaults to `enable_self_oracle=False`, `max_escalation_plans=0`, `enable_post_cegis=False`. Calling `run_q4_auto_salvage()` or `run_q4_oracle_gated_kplan()` with default config adds `0` extra LLM calls and `0` regressions.
- **Same-model self-oracle `K-Plan` quarantined**: On blind `HeldOut50`, same-model self-generated `Oracle-First` tests triggered `34/50` escalations where `28/34 (82.4%)` were false alarms on already-passing anchor solutions, yielding `b=0, c=0` (`+0.0 pp`, `p=1.0`) at `3.33×` wall-time (`68.6s → 228.5s/task`). It remains accessible only via explicit opt-in (`Q4KPlanConfig.experimental_v13()` / `--mode experimental_v13`).

### Verification
- **Blind `HeldOut50` paired eval (`Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, 16 GB consumer GPUs, `n=50`)** ([`outputs/qwen4_iq3_heldout50_v13_eval.json`](outputs/qwen4_iq3_heldout50_v13_eval.json)):
  - `A_anchor` (strict finish): `36/50 (72.0%)`, mean `68.62s`.
  - **`A_anchor + Auto-Salvage`**: **`44/50 (88.0%)`** (`+8` rescued / `0` reversals / `0.0s` extra GPU time / exact two-sided McNemar **`p = 0.0078`**; Part A `20→21/25`, Part B `16→23/25`).
  - `flotris_q4` v1.3 (same-model self-oracle K-Plan + CEGIS): `44/50 (88.0%)` (`b=0, c=0, p=1.0`, `3.33×` cost, mean `228.53s`) → deletion rule triggered.
- **Pooled `Auto-Salvage` significance (`Hard16` + `HeldOut50`, `n=66`, `IQ3_XXS 16 GB`)**: `42/66 (63.6%) → 54/66 (81.8%)`, **`+12` tasks (`+18.2 pp`)**, `0` reversals, exact two-sided McNemar **`p = 0.00049`**, `1.00×` GPU cost.
- **Cross-quantization replication (`Qwen4-35B-A3B UD-Q8_K_XL`, 48 GB, `ho_01..21` snapshot)** ([`outputs/qwen4_udq8_heldout21_v13_snapshot.json`](outputs/qwen4_udq8_heldout21_v13_snapshot.json)):
  - `A_anchor` strict `16/21` → `A_anchor + Auto-Salvage` **`18/21 (85.7%)`** → v1.3 `18/21 (85.7%)` (`b=0, c=0, p=1.0`, `2.72×` cost, mean `532.34s`).
  - Head-to-head on matched `ho_01..21` (different GPU hosts): 3-bit `IQ3_XXS` (`18/21`, matched 21-task anchor mean `63.56s`) tied 8-bit `UD-Q8_K_XL` (`18/21`, anchor mean `195.85s`, `p=1.0`, `ho_05` vs `ho_18`) at `3.08×` anchor speed and `1/3` VRAM.

---

## [0.2.0-beta.1] — 2026-12-10

Release-hardening beta (`pyproject.toml` version `0.2.0b1`). It resolves the P0 and P1 findings of an independent three-reviewer red-team review. No benchmark was re-run for this release; the published numbers are unchanged, but their labels and one factual error are corrected (see **Documentation**).

### Security
- **APEX HTTP endpoints disabled by default.** `POST /fn-proxy/apex-verify` and `POST /fn-proxy/apex-repo-verify` execute repository test commands and generated tests. They now return `403` unless `flotris-proxy` starts with `--enable-apex-http` (`ProxyPolicyConfig(enable_apex_http=True)`). Earlier versions accepted unauthenticated requests on these endpoints, which allowed a web page to make a browser on the same machine run commands through the proxy (localhost CSRF to code execution).
- When enabled, every request must pass all of these checks:
  - no browser `Origin` header (`403`);
  - `Authorization: Bearer <token>`, compared with `hmac.compare_digest` (`401`). The token comes from `--apex-auth-token-env` (default `FLOTRIS_APEX_TOKEN`). If it is unset, a `secrets.token_urlsafe(32)` token is generated at startup and printed only to stderr;
  - `Content-Type: application/json` (`415`).
- **No shell for test commands.** `run_repo_test_command` never uses `shell=True`. String commands are split with `shlex` (`posix=False` on Windows, with quote stripping). Shell metacharacters (`&&`, `||`, `;`, `|`, `&`, backticks, `$(`, `>`, `<`, newlines, NUL) raise `ValueError`, which the HTTP handler returns as `400`. On Windows the executable is resolved through `PATH`, so `npm test` → `npm.cmd`, and arguments to `.cmd`/`.bat` shims are additionally restricted.
- **Environment allowlist for test commands.** Repository test commands now inherit only `PATH`, `SYSTEMROOT`, `WINDIR`, `COMSPEC`, `PATHEXT`, `TEMP`, `TMP`, `TMPDIR`, `HOME`, `USERPROFILE`, `LANG`, `LC_ALL`, `PYTHONPATH`, `VIRTUAL_ENV`, `CONDA_PREFIX`, `NODE_PATH`, `APPDATA`, `LOCALAPPDATA` and a few non-secret OS/toolchain locations. Secrets such as `STRATA_API_KEY`, `FLOTRIS_APEX_TOKEN`, `OPENAI_API_KEY`, `AWS_*` and `GH_TOKEN` are no longer passed through.

### Fixed
- **Fail-closed `--apply` and verified-tree fidelity** (`repo_apex`):
  - Unified diffs with file deletions, renames, copies, mode changes, binary patches, NUL bytes or non-UTF-8 results are rejected with an explicit `unsupported patch: ...` reason instead of being verified in one form and applied in another. Strict UTF-8 decoding replaces the previous `errors="replace"`.
  - Existing CRLF line endings are preserved when LF candidate or CEGIS edits are written, and `git apply` runs with `core.autocrlf=false`. Git for Windows enables `autocrlf` system-wide, which previously turned LF files into CRLF in the verified tree. An LF unified diff aimed at a pure-CRLF file (a typical Windows checkout) is applied to an LF-normalized copy and the patched file is converted back to CRLF; if the patch fails, the original bytes are restored.
  - `apply_edits_to_repo` validates every path before writing, writes exact bytes, and reads each file back. `--apply` refuses to write when `chosen_public_ok` is false or there are no edits.
  - The temporary patch file is written outside the checkout.
- **`flotris-apex` exit code**: exits `1` when no candidate passes the public tests (including rejected unsupported patches) or when `--apply` is refused. The JSON summary is still printed and written to `--out`.
- **3-way differential tie (`tied[:2]` bug)** in `repo_apex`, `apex_engine` and `cross_verify_plugin`: the tie-breaker scored only the first two tied candidates. It now generates differential tests from at most 2 pairs (`tied[0]` vs `tied[1]`, and `tied[0]` vs `tied[2]` for a 3+-way tie), merges and de-duplicates them, and evaluates **every** tied candidate on the same suite. Passing differential tests are registered for the Strict Pareto CEGIS gate. Regression tests cover the case where only the third tied candidate passes.
- **Upstream outages**: `/v1/*`, `/health` and streaming requests return JSON `502` (unreachable) or `504` (timeout) instead of dropping the client connection (curl exit 52).
- **Repository pytest plugins**: `run_repo_test_command` no longer forces `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, so repositories whose `addopts` rely on plugins no longer fail with exit 4. The isolated generated-test worker still disables plugin autoload.

### Changed
- **Unknown model ids default to `openai_generic`** (previously looped `qwen38_looped`). Loop behaviour is inferred only for ids that explicitly match Qwen 3.8 / Flash-Next / Looped (`qwen3.8`, `qwen-3.8`, `qwen38`, `flash-next`, `looped`), or when `--backend-family qwen38_looped` is passed. **Upgrade note:** a looped server exposed under an alias such as `qwen-agent` needs `--backend-family qwen38_looped` to keep `loop_passes`.
- **Packaging**: version `0.2.0b1`; model-agnostic description; core dependencies `pytest>=8.0` and `jsonschema>=4.20` (used by the proxy at runtime); extras `dev` (`hypothesis`, `numpy`), `bench` (`datasets`, `numpy`, `sympy`) and `train` (`torch`, `numpy`). Test modules that need `torch` / `numpy` / `hypothesis` are skipped with a reason when those packages are missing, so a clean `pip install -e . && python -m pytest -q` has `0` errors and `0` failures. `eval_harness` imports `numpy` lazily, so `apex_engine` and the proxy import without it.
- **CI**: `.github/workflows/ci.yml` runs a clean install and the core suite on `ubuntu-latest` and `windows-latest` (Python 3.11, Node 22), plus the security negative tests, the offline multi-language benchmark, and a dev-extras job.

### Documentation
- `RUNBOOK.md` is replaced with a public deployment, security and rollback runbook that only references real CLIs and flags. Five internal design and brainstorming documents were removed from the repository root.
- **`exact_poly_gcd` correction (Phase C-2 `Hard16`)**: all 3 candidates tied at `20/20` on the valid generated spec tests. Because of the `tied[:2]` bug, `A_base` and `C_diverse` each received `+6` from differential tests, while `B_analytical`, the only candidate that passed the hidden tests, was excluded from differential evaluation. The earlier text said `A_base` and `C_diverse` "tied higher on generated spec tests", which was wrong. The run was not repeated with the fix, so `10/16` stands.
- Badges and the value proposition now list only what the bundled raw artifacts show (verification and repair harness `Run 1 10/10`, Auto-Salvage `6/16 → 10/16`, the anti-hardcoding gate, `BackendCapabilities` with `0` protocol errors, `0` source repository mutations). Multi-candidate APEX selection is labelled **experimental** (`+0` net over `A_base + Auto-Salvage` on the bundled runs). Earlier `Qwen 3.8` local results (`Hard16 12/16`, `AIME 2025 29/30`, `HumanEval+ Think 95.1%`) are labelled historical, because their raw per-item logs are not bundled.

### Tests
- New `tests/test_beta_hardening.py` covers every item above (including third-party re-audit findings: allowlisted env for all child processes including `node --version`/`git apply`/`taskkill`, `safe_relative_targets` path-traversal & file/dir collision guards, `base_hashes` pre-verification snapshot & atomic `--apply`, upstream bad-JSON `502` vs local I/O `500` vs client `400`, pre-body `Content-Length` close, and Python 3.11 compatibility). Full dev suite: `533 passed`, `0` skipped (Python 3.13, Windows). A clean Python 3.11 install (`pip install -e .`, without `[dev]`/`[train]`) runs `439 passed, 9 skipped, 0 failed, 0 errors`. Existing tests were updated for the new unknown-model default, the opt-in APEX HTTP endpoints, and LF fixtures written identically on every OS.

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
  - Honest attribution: all `+4` net gains over the strict baseline came from Auto-Salvage recovering valid public-passing workspaces on turn-cap runs (`scc_condensation_dag`, `regex_nfa_equiv`, `interval_dp_rollback`, `cron_dst_planner`); multi-candidate selection + CEGIS added `+0` on top of `A_base + Auto-Salvage` (`1` oracle miss on `exact_poly_gcd`); the miss was caused by the `tied[:2]` differential bug fixed in `0.2.0-beta.1`). Notably solved `sliding_quantile_heap` (`0/3` on 125B `Qwen 3.8 IQ3_S`).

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

[0.2.0-beta.1]: https://github.com/Burntgogi/FLoTriS/compare/v0.1.0-beta.1...v0.2.0-beta.1
[0.2.0]: https://github.com/Burntgogi/FLoTriS/compare/v0.1.0-beta.1...v0.2.0
[0.1.0-beta.1]: https://github.com/Burntgogi/FLoTriS/releases/tag/v0.1.0-beta.1
