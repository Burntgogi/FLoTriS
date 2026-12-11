<p align="center">
  <strong>English</strong> · <a href="README.ko.md">한국어 (Korean)</a>
</p>

<p align="center">
  <img src="assets/banner.svg" alt="FLoTriS — 3-Stage Loop-Shift Proxy for Qwen 3.8 Flash-Next &amp; Independent FLoTriS-APEX Verification Engine" width="100%">
</p>

<h1 align="center">FLoTriS</h1>

<p align="center">
  <strong>Tri-Stage Loop-Shift Proxy &amp; Model-Agnostic Multi-Language <code>FLoTriS-APEX</code> Verification Harness</strong><br>
  An OpenAI-compatible policy proxy (<code>flotris-proxy</code>) plus an isolated patch-verification and repair harness (<code>flotris-apex</code>) for Python and JavaScript repositories, usable with looped <code>Qwen 3.8</code> or any non-looped OpenAI-compatible backend.
</p>

<p align="center"><code>v0.4.0-beta.2</code> (<code>0.4.0b2</code>) · security hardening, stats correction &amp; heterogeneous oracle preview</p>

<p align="center">
  Built by <strong>Serio</strong> · Powered by
  <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> ·
  <a href="https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next">alesha-pro/Looped-Qwen3.8-Flash-Next</a> ·
  <a href="https://github.com/jasontitus/loopedqwen">jasontitus/loopedqwen</a> ·
  <a href="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF">ISTA-DASLab</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v0.4.0--beta.2-1f6feb?style=flat-square" alt="Version v0.4.0-beta.2">
  <img src="https://img.shields.io/badge/Auto--Salvage%20(n%3D78%20pooled)-%2B16.7%20pp%20(p%3D0.00024%2C%201.00%C3%97)-2ea043?style=flat-square" alt="Auto-Salvage pooled n=78: +16.7 pp, p=0.00024, 1.00x cost">
  <img src="https://img.shields.io/badge/Hetero%20Oracle%20(CrossOracle12)-9%2F12%20%E2%86%92%2012%2F12%20(0%25%20FA)-2ea043?style=flat-square" alt="Heterogeneous cross-model oracle on CrossOracle12: 9/12 to 12/12, 0% false alarms">
  <img src="https://img.shields.io/badge/Blind%20HeldOut50%20(16GB%20IQ3__XXS)-36%2F50%20%E2%86%92%2044%2F50%20(88%25)-2ea043?style=flat-square" alt="Blind HeldOut50 on 16GB IQ3_XXS: 36/50 to 44/50 (88%)">
  <img src="https://img.shields.io/badge/BackendCapabilities-0%20protocol%20errors%20(non--looped%20Qwen4)-8957e5?style=flat-square" alt="BackendCapabilities: 0 protocol errors on non-looped Qwen4">
  <img src="https://img.shields.io/badge/Same--Model%20Self--Oracle%20K--Plan-Quarantined%20(b%3D0%2C%20c%3D0)-d29922?style=flat-square" alt="Same-model self-oracle K-Plan quarantined after b=0, c=0 on HeldOut50">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-d29922?style=flat-square" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="#core-features">Core Features</a> ·
  <a href="#explore">Explore (Visuals · Web · Video)</a> ·
  <a href="#installation--setup">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#empirical-results">Empirical Results</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="#acknowledgments">Acknowledgments</a>
</p>

**FLoTriS** (*Flash-Next · Loop · Tri · Shift*) leaves model weights untouched and separates inference control and verification into **three explicit stages**: a fast default route, delegated loop shifting for looped `Qwen 3.8` backends, and an isolated verification harness that checks candidate patches against a repository's own tests and independently generated tests.

### What the bundled artifacts show

Every claim in this table can be checked against a raw artifact committed in [`outputs/`](outputs/):

| Claim | Evidence | Artifact |
| --- | --- | --- |
| **Isolated multi-language verification & repair harness** (Python `pytest` + JavaScript `node --test`) | `Run 1`: `10/10` hidden-test pass from fixture candidates (anchor `1/10`, pool oracle `6/10`), `0` reversals | [`qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) |
| **Auto-Salvage (zero-overhead turn-cap recovery)** | Blind `HeldOut50` (16 GB `Qwen4 IQ3_XXS`): `36/50 → 44/50 (88.0%)`, `b=8, c=0`, `p=0.0078`, `1.00×` cost; pooled across `Hard16 + HeldOut50 + CrossOracle12` (`n=78`): `50/78 → 63/78 (+16.7 pp, p=0.00024)` | [`qwen4_iq3_heldout50_v13_eval.json`](outputs/qwen4_iq3_heldout50_v13_eval.json) · [`qwen4_35b_iq3xxs_hard16_eval.json`](outputs/qwen4_35b_iq3xxs_hard16_eval.json) |
| **Heterogeneous cross-model oracle (`v0.4.0-beta.2`)** | Blind `CrossOracle12` (`n=12`, 16 GB `IQ3_XXS`): `Auto-Salvage 9/12` → **`12/12 (100%)`** (`b=3, c=0`, `p=0.25`, `1.60×` local GPU), passing-anchor false alarms dropped `7/9 (77.8%) → 0/9 (0.0%)` (paired McNemar `p=0.015625`) | [`qwen4_iq3_cross_oracle12_hetero_eval.json`](outputs/qwen4_iq3_cross_oracle12_hetero_eval.json) |
| **3-bit 16 GB vs 8-bit 48 GB replication** | Matched `HeldOut50` `ho_01..21` across different GPU hosts: 3-bit `IQ3_XXS` `18/21 (85.7%)` = 8-bit `UD-Q8_K_XL` `18/21 (85.7%)` (`p=1.0`, one swap each: `ho_05` vs `ho_18`), matched 21-task anchor mean `63.56s` vs `195.85s` (`3.08×`) | [`qwen4_udq8_heldout21_v13_snapshot.json`](outputs/qwen4_udq8_heldout21_v13_snapshot.json) |
| **AST anti-hardcoding gate** | Flags the 4-entry lookup table in `arc191_c`'s promoted CEGIS repair (`rejected_hardcoding_overfit`) | [`stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json) |
| **Model-agnostic `BackendCapabilities`** | `0` protocol errors on the non-looped `Qwen4-35B-A3B` (no `loop_passes` sent; `93` LLM calls across both runs) | [`qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) |
| **`0` source repository mutation** | `10/10` repos unmodified in both live runs; all checks run in temporary copies | [`qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) |

> **Experimental: multi-candidate APEX selection.** On the bundled runs, choosing between 3 candidates (CodeT filter + differential tie-break + CEGIS) adds **`+0`** over `A_base + Auto-Salvage`: `Qwen4` `Run 2 10/10` (the anchor alone already scores `10/10`), `Qwen4` `Hard16 10/16` (all `+4` gains come from Auto-Salvage), and `LiveCodeBench stratified40 36/40` (**Qwen 3.8 IQ3_S, tied T1**; a separate model from the `Qwen4` runs), which ties `T1`. Treat the selection stage as experimental until a run shows a net gain.
>
> **Historical measurements.** The earlier `Qwen 3.8` local results (`Hard16 12/16`, `AIME 2025 29/30`, `HumanEval+ Think 95.1%`, `5/5` live Git PR) were measured locally. Their raw per-item `.jsonl` logs are **not bundled** in this repository, so they are reported below as historical measurements and cannot be re-checked from the repository alone.

```bash
flotris-apex \
  --repo /path/to/git-repo \
  --issue "Fix boundary bug in clamp(x, lo, hi)" \
  --test-cmd "pytest -q" \
  --candidate A=cand_a.diff --candidate B=cand_b.diff \
  --base-url http://127.0.0.1:18091
```

---

## Core Features

> Stage 1 and Stage 2 numbers below are **historical local measurements** on looped `Qwen 3.8 IQ3_S` (raw per-item logs not bundled).

### Stage 1 · Fast Default Proxy (`flotris-proxy`, `T=1`)
- Plain chat and undelegated tool calls automatically run at `loop_passes=1`, sustaining `123–134 tok/s` full speed with zero added latency (historical, `2× RTX 3090`).
- On `HumanEval+ Direct (164)`, forcing `T=2` on non-thinking direct code degraded accuracy by `-1.83 pp` and added `+33%` wall-time (historical); Stage 1 default routing avoids this by design.
- Upstream outages return JSON `HTTP 502` (unreachable) / `HTTP 504` (timeout) instead of dropping the client connection.
- Includes `--omit-super-scale` for drop-in compatibility in front of vanilla [`Niko1221/Strata`](https://github.com/Niko1221/Strata) and standard OpenAI-compatible servers (vLLM, llama.cpp, etc.).

### Stage 2 · Delegated Adaptive Loop Shift (Vanilla `T=2` / Auto `T=3` on Error)
- Enables native 2-pass internal looping (`T=2`) strictly on explicitly delegated turns (`X-FN-Loop-Delegate: 1`, `X-FN-Profile: agent`, `-agent` model suffix, or `fn_loop_delegate: true`).
- Automatically boosts recovery turns following a tool/test error to `T=3`, while applying long tool-output compaction, repetition loop detection, and completed tool-call JSON argument repair.
- On `HumanEval+ Think (164)`, vanilla `T=2` compressed thinking tokens by **`-39.2%`**, simultaneously lifting accuracy (`93.90% → 95.12%`, `+3/-1`) and cutting total wall-time (`-8.3%`, `-138.8s`, length caps `1→0`).
- On `AIME 2025 (30 @ 24k)`, vanilla `T=2` raised accuracy from `93.33% → 96.67%` (`29/30`, `+2/-1`) while reducing thinking tokens by **`-14.1%`** with `0` length caps.

### Stage 3 · Independent `FLoTriS-APEX` Verification Harness (`flotris-apex` / `/fn-proxy/apex-repo-verify`)
An independent verification pipeline invoked explicitly for multi-file bugs and pull requests:
- **Isolated Repository Protection**: Runs every check inside disposable temporary copies excluding `.git`/caches and never mutates the live repository unless `--apply` is passed. `--apply` is fail-closed: it writes byte-for-byte what was verified (CRLF preserved) and refuses deletions, renames, copies, mode changes and binary patches.
- **Auto-Salvage (Turn-Cap Recovery)**: Recovers syntactically valid, public-test-passing workspaces when an agent hits the turn limit without calling `finish()`.
- **Zero-Confirmation-Bias Counterexamples**: Synthesizes edge-case and metamorphic/property tests strictly from the issue/spec and pre-edit base repo, without showing candidate diffs. Tests that every candidate fails are discarded by the CodeT filter.
- **Strict Pareto CEGIS + Unanimous-Failure Rescue + Anti-Hardcoding Gate**: Repairs failing code in one pass and promotes it only with **public tests passing + 0 regressions + a strict pass-count increase**, and only if the repair does not memorise failing-test literals.
- **Experimental · Multi-Candidate Selection**: Up to 3 candidates (`A_base`, `B_*`, `C_diverse`) generated by switching per-request parameters on one server; ties are resolved with a Differential Tie-Breaker that evaluates **every** tied candidate on the same differential suite. Net gain over `A_base + Auto-Salvage` on the bundled runs is `+0` (see above).

**New in `v0.4.0-beta.2` (security audit hardening & stats correction):**
- **Proxy remote-bind & path/body hardening** (`proxy_server.py`): non-loopback `--host` binding now fails closed (exit `2`) unless `$FLOTRIS_PROXY_TOKEN` is set, enforces Bearer auth on general `/v1/*` routes without forwarding the client's proxy token to upstream, allowlists proxy paths (`/v1/*`, `/health`, `/models`, `/fn-proxy/*`), and enforces a `32 MiB` default POST body cap.
- **Zero-execution `LiveCodeBench` decoder + pinned revision** (`upstream_bench_runner.py`, `lcb_regrade.py`): removed `pickle.loads` completely in favor of a primitive-only `pickletools.genops` decoder (rejects `GLOBAL`/`REDUCE`/`BUILD`/`NEWOBJ`), bounded `zlib` decompression (`64 MiB`), and pinned `livecodebench/code_generation_lite` to commit `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`.
- **Fail-closed integrity & redirect safety**: `load_oracle_bundle` now verifies `bundle_sha256` (plus optional `--expected-bundle-sha256`), Colab Drive cache verifies `.sha256` sidecars, all authenticated `urllib` clients use `safe_urlopen` (`http_security.py`) to block Python 3.11 cross-origin credential redirects, and GitHub Actions workflows are pinned by commit SHA.
- **OS isolation boundary**: `flotris-apex` / `flotris-hetero` use temporary copies, `shell=False`, and allowlisted env vars, which are **not** an OS sandbox; run untrusted repositories or oracle bundles inside a disposable `--network=none` container (see [RUNBOOK.md](RUNBOOK.md#34-os-isolation-boundary--disposable-container-execution)).

**New in `v0.4.0-beta.1` (heterogeneous cross-model oracle preview):**
- **`flotris-hetero` CLI & runtime external oracle synthesis** (`fn_adapter/flotris_hetero.py`): physically strips `hidden_test` and `reference_edits`, synthesizes blind spec-only pytest oracles from an independent external OpenAI-compatible model (`--oracle-base-url`, `--oracle-model`, `--oracle-api-key-env`) or loads a sealed bundle (`--oracle-bundle`), enforces an AST hygiene filter (blocking private `core`, OS/network imports, and `open`/`eval`/`exec`), and accounts external oracle cost separately in `Ledger` (`hetero_oracle_synth`).
- **Breaks the same-model blind spot**: On blind `CrossOracle12` (`n=12`, 16 GB `IQ3_XXS`), swapping only the oracle source from same-model `Qwen4` to a blind independent model cut passing-anchor false alarms from `7/9 (77.8%)` to `0/9 (0.0%)` (paired McNemar `p=0.015625`) and rescued all `3/3` anchor failures (`9/12 → 12/12`, `p=0.25`, `0` reversals, `1.60×` local GPU wall-time).

**New in `v0.3.0` (model-specialized separation & deletion rule):**
- **Isolated adapter modules**: Split shared primitives into `fn_adapter/flotris_core.py` (`CounterexamplePacket <= 2048 B`, `Ledger`, `AtomicCheckpoint`), looped `Qwen 3.8` stage-boundary depth control into `fn_adapter/flotris_q38.py` (`StageBoundaryDepthController`, `StateEpoch`), and non-looped `Qwen4` execution into `fn_adapter/flotris_q4.py` (enforced by AST module-isolation tests).
- **1.00× `Auto-Salvage` default (`run_q4_auto_salvage`)**: Blind `HeldOut50` (`n=50`) plus `Hard16` (`n=16`) confirmed `+12/66 (+18.2 pp, p=0.00049, 0 reversals)` at `1.00×` GPU cost. Same-model self-generated `Oracle-First K-Plan` yielded `b=0, c=0` at `3.33×` cost (`82.4%` false-alarm escalations) and is now disabled by default (`Q4KPlanConfig()`), remaining opt-in via `Q4KPlanConfig.experimental_v13()` or `Q4KPlanConfig.external_oracle_kplan()`.
- **Blind `HeldOut50` benchmark suite**: 50 fresh multi-file Python tasks (`0` overlap with `Hard16`, frozen SHA-256 manifest [`outputs/heldout50_manifest.json`](outputs/heldout50_manifest.json)) with exact two-sided McNemar paired evaluation (`python -m fn_adapter.bench_heldout50`).

**New in `v0.2.0-beta.1` (release hardening):**
- **APEX HTTP endpoints are opt-in and authenticated**: `/fn-proxy/apex-verify` and `/fn-proxy/apex-repo-verify` return `403` unless the proxy starts with `--enable-apex-http`. Requests then need `Authorization: Bearer $FLOTRIS_APEX_TOKEN` (`401`), `Content-Type: application/json` (`415`) and no browser `Origin` header (`403`). Test commands run without a shell, reject shell metacharacters (`400`), and inherit only an allowlisted environment (no `STRATA_API_KEY`, `FLOTRIS_APEX_TOKEN`, `AWS_*`, ...). See [RUNBOOK.md](RUNBOOK.md#3-security-model).
- **Safe unknown-model default**: model ids that do not explicitly name Qwen 3.8 / Flash-Next / Looped now default to `openai_generic`, so private loop fields never reach third-party servers. Use `--backend-family qwen38_looped` for a looped server behind an alias such as `qwen-agent`.
- **Fixed 3-way tie bug**: the differential tie-breaker previously scored only `tied[:2]`; it now evaluates every tied candidate (this caused the `exact_poly_gcd` miss below).
- **`flotris-apex` exits `1`** when no candidate passes the public tests; the repository's own pytest plugins are no longer disabled.

**Added in `v0.2.0`:**
- **Model-Agnostic `BackendCapabilities`** (`--backend-family auto|qwen38_looped|qwen4_moe|qwen3_hybrid|openai_generic`): Infers the backend family from the model id and strips request fields the backend does not support (`loop_passes`, `super_scale`, `loop_cd_omega`, `X-FN-Loop-Delegate`) before they reach the wire. Looped `Qwen 3.8` keeps its `T=2` APEX profiles; non-looped MoE backends such as `Qwen4-35B-A3B` receive plain OpenAI-compatible requests, so no `loop_passes` field leaks into a server that would answer HTTP 400.
- **Multi-Language `LanguageAdapter` APEX** (`--language auto|python|javascript|go|rust`): The counterexample → Differential → Pareto CEGIS pipeline runs through a per-language adapter (test-file collection, lexically aware test splitting, single-test execution in a temp checkout, clean-assertion vs. broken-test classification, language-specific prompts). Full pipeline: **Python** (`pytest`) and **JavaScript/Node** (`node --test` with `node:assert/strict`, zero dependencies, ESM `.mjs` / CommonJS `.cjs`; adapter requires Node ≥ 18, offline-verified on Node 22 [`v22.23.5`], live-verified on Node 24 [`v24.22.1`]). **Go** (`go test -run`) and **Rust** (`cargo test --exact`) adapters ship with unit-tested splitters/classifiers and fail-closed toolchain checks, but have not yet been verified in a live run.
- **AST/Token Anti-Hardcoding Pareto Gate** (on by default, `--no-anti-hardcoding` to disable): A CEGIS repair is rejected with `rejected_hardcoding_overfit` when it *newly* introduces literal lookup tables, literal-equality branches or verbatim strings that map failing-test inputs to expected outputs (Python via `ast`, JS/TS and others via a comment/string-aware token scanner; trivial literals and well-known constants never count). Applied offline to the recorded `LiveCodeBench` run, it flags `arc191_c`'s promoted `A_base_cegis` (a 4-entry `lookup_table`) — see the special-judge re-grade below.
- **Offline Special-Judge Re-Grader** (`python -m fn_adapter.lcb_regrade`): Re-grades recorded `LiveCodeBench` outputs for multi-answer problems with a problem-specific checker (no LLM calls, read-only, manifest hash verified).

---

## Explore

Review the 3-stage architecture and empirical results of `FLoTriS` and `FLoTriS-APEX` via **plain write-up, benchmark sheet, architecture diagram, interactive web guide, and 60-second video**:

| Format | Contents | Open |
| --- | --- | --- |
| **Plain Technical Summary** | Problem statement, 3-stage & FLoTriS-APEX design, measured results & limits | [outputs/article.txt](outputs/article.txt) · [한국어](outputs/article.ko.txt) |
| **Benchmark Summary & Sheet** | Production routing gains table, ablation controls, 4 design laws, 1-page graphic | [outputs/benchmark-plain.md](outputs/benchmark-plain.md) · [1-Page Graphic](assets/benchmark-summary.png) |
| **Architecture Diagram** | Stage 1 fast · Stage 2 loop shift · Stage 3 FLoTriS-APEX counterexample & CEGIS flow | [outputs/diagram.svg](outputs/diagram.svg) · [Mermaid](outputs/diagram.mmd) |
| **Interactive Web Guide** | 3-stage routing simulator, 4 real FLoTriS-APEX walkthroughs, benchmark charts | [outputs/index.html](outputs/index.html) · [한국어](outputs/index.ko.html) |
| **60-Second Explainer Video** | 6-scene English-captioned walkthrough (1280×720 · 24fps) | [WebM (VP9)](outputs/qwen38-fn-apex.webm) · [MP4](outputs/qwen38-fn-apex.mp4) · [EN SRT](outputs/qwen38-fn-apex.srt) · [KO SRT](outputs/qwen38-fn-apex.ko.srt) |

<p align="center">
  <a href="outputs/diagram.svg"><img src="outputs/diagram.svg" alt="FLoTriS 3-Stage Loop-Shift and Independent FLoTriS-APEX Architecture Diagram" width="820"></a>
</p>

<p align="center">
  <a href="outputs/index.html"><img src="assets/web-preview.jpg" alt="FLoTriS Interactive Web Guide Preview" width="49%"></a>
  <a href="outputs/qwen38-fn-apex.webm"><img src="assets/video-preview.gif" alt="FLoTriS 60-Second Walkthrough Video Preview" width="49%"></a>
</p>

---

## Installation & Setup

### Requirements
- **Inference Server**: Vanilla [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (+ [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) `ckpt_final.safetensors`) or any OpenAI-compatible server. *(Measured reference: `2× RTX 3090 48 GB`, `IQ3_S`, `--resident-experts`.)*
- **Client / Proxy**: Python 3.11+, `git` (for `flotris-apex` isolated repo verification); Node.js ≥ 18 optional (for JavaScript/Node `node --test` APEX verification). Core dependencies (`pytest`, `jsonschema`) are installed automatically.

### Install & Local Verification

```bash
git clone https://github.com/Burntgogi/FLoTriS.git
cd FLoTriS
pip install -e .
python -m pytest -q          # core suite; torch / numpy / hypothesis suites skip cleanly
pip install -e ".[dev]"      # optional: property-based suites (hypothesis, numpy)
```

Optional extras: `.[dev]` (`hypothesis`, `numpy`), `.[bench]` (`datasets`, `numpy`, `sympy`), `.[train]` (`torch`, `numpy`). After installation, `flotris-proxy`, `flotris-apex`, and `flotris-bench` are available on your PATH. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs a clean `pip install -e . && python -m pytest -q` on Ubuntu and Windows.

### Run the FLoTriS Shift Proxy (`127.0.0.1:18091 -> 18081`)

```bash
export STRATA_API_KEY="<your-api-key>"
flotris-proxy \
  --host 127.0.0.1 --port 18091 \
  --upstream http://127.0.0.1:18081 \
  --plain-default-loop-passes 1 \
  --adaptive-superloop \
  --adaptive-require-delegation \
  --compact-tool-output \
  --omit-super-scale
```

- `--omit-super-scale` is recommended in front of vanilla `Niko1221/Strata` or generic OpenAI-compatible servers (omit only if your server loads a custom `super_adapter` patch).
- `--backend-family auto` (default) only keeps loop fields for model ids that explicitly name Qwen 3.8 / Flash-Next / Looped. Behind an alias, pass `--backend-family qwen38_looped`.
- **APEX HTTP API (off by default)**: add `--enable-apex-http` and set `FLOTRIS_APEX_TOKEN` (or `--apex-auth-token-env NAME`). Without a token the proxy generates one and prints it to stderr only. The endpoints execute repository test commands, so keep the proxy on loopback.
- **Optional Add-On (Korean Output Hygiene)**: Hanja-character blocking for Korean responses on Qwen 3.8 Flash-Next is maintained independently at [`Burntgogi/qwen38-fn-ko-output`](https://github.com/Burntgogi/qwen38-fn-ko-output).
- See [RUNBOOK.md](RUNBOOK.md) for deployment and rollback details.

---

## Usage

> **Security / Sandbox Caveat (Read Before Running on Untrusted Code):** `flotris-apex`, `flotris-hetero`, and `/fn-proxy/apex-*` execute repository test commands and generated tests as normal OS processes. Temporary directory copies, `shell=False`, and environment allowlists protect your working tree and API keys from accidental mutation or leakage, **not** against malicious code. When running on untrusted repositories or third-party oracle bundles, run inside a disposable `--network=none` container/VM and pin external bundles with `--expected-bundle-sha256` (see [RUNBOOK.md §3.4](RUNBOOK.md#34-os-isolation-boundary--disposable-container-execution)).

| Stage / Goal | How to Invoke | Active Behavior |
| --- | --- | --- |
| **Stage 1** Plain chat & fast queries | `POST http://127.0.0.1:18091/v1/chat/completions` (default) | `loop_passes=1` full speed (`123–134 tok/s`), `0%` overhead |
| **Stage 1** Undelegated single-shot tools | Request with `tools` (no delegation header) | Keeps `loop_passes=1` + tool-output compaction + JSON arg repair |
| **Stage 2** Delegated coding / reasoning turns | Header `X-FN-Loop-Delegate: 1` (or `X-FN-Profile: agent`, `-agent` suffix, body `fn_loop_delegate: true`) | Normal turn `T=2` (tokens `-14~39%`), auto-boosts to `T=3` after tool/test error |
| **Stage 3** `FLoTriS-APEX` Git CLI | `flotris-apex --repo . --issue "..." --test-cmd "pytest -q" --candidate A=a.diff --candidate B=b.diff` | Isolated checkout + independent counterexamples + Differential + Pareto CEGIS (`0` repo mutation unless `--apply`) |
| **Stage 3** `FLoTriS-APEX` on a JS/Node repo | `flotris-apex --repo . --issue "..." --test-cmd "node --test" --candidate A=a.diff --candidate B=b.diff` | `LanguageAdapter` auto-detects `javascript` from the test command / touched files (override with `--language`) |
| **Stage 3** `FLoTriS-APEX` on a non-looped backend | `flotris-apex ... --model qwen4-35b-a3b --backend-family auto` | `BackendCapabilities` infers `qwen4_moe` and strips `loop_passes` / `super_scale` / `loop_cd_omega` |
| **Stage 3** `FLoTriS-APEX` HTTP API | `flotris-proxy --enable-apex-http`, then `POST /fn-proxy/apex-repo-verify` with `Authorization: Bearer $FLOTRIS_APEX_TOKEN` and `Content-Type: application/json` | Read-only isolated verification endpoint for IDE / agent harnesses (`403` when disabled, `401` without token, `415` non-JSON, `403` with browser `Origin`) |
| Proxy stats & telemetry | `GET http://127.0.0.1:18091/fn-proxy/stats` | Plain vs. agent counts, adaptive error boosts, APEX invocation stats |

---

## Empirical Results

<p align="center">
  <a href="outputs/benchmark-plain.md"><img src="assets/benchmark-summary.png" alt="FLoTriS v0.2.0-beta.1 Empirical Benchmarks — Qwen 3.8 Fn & Qwen4 35B (Hard16 4.0x / IQ3_XXS 1.67x Auto-Salvage / Multi-Lang PR Run 1 10/10)" width="100%"></a>
</p>

> Full tables, misapplied ablation controls, and the 4 empirical design laws are summarized in [outputs/benchmark-plain.md](outputs/benchmark-plain.md).

### 1. Historical · Clean Single-Run Multi-File 16 Tasks (looped `Qwen 3.8 IQ3_S`, External `pytest`, `0%` Hidden Leakage)

> **Historical local measurement.** The raw per-item `.jsonl` logs for this section are not bundled in the repository.

| Configuration | All 16 Tasks | Hard10 (10) | Unseen6 OOD (6) | Notes |
| --- | ---: | ---: | ---: | --- |
| Stock `T=1` (Baseline) | `3/16 (18.8%)` | `3/10 (30.0%)` | `0/6 (0.0%)` | Baseline |
| `B_super` solo (`4.0 MB`) | `8/16 (50.0%)` | `6/10 (60.0%)` | `2/6 (33.3%)` | Same clean run |
| `A_base` solo (`T=2`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | Zero-regression anchor |
| `C_diverse` solo (`temp=0.65`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | Diversity branch |
| **Stage 3 `FLoTriS-APEX` Clean Single Run** | **`12/16 (75.0%)`** | **`8/10 (80.0%)`** | **`4/6 (66.7%)`** | **`4.0×` vs. Stock · `12/12` Oracle (100%) · `0` Reversals** |

- **Cumulative Selection Accuracy**: Across 36 task evaluations, **cumulative oracle capture `26/26 (100.0%)`** and **`0` reversals** vs. `A_base` (up to `14/16 = 87.5%`, `unseen6 6/6` with follow-up defect-fix verification).
- **CEGIS Self-Repair Verified**: Repaired failing patches into hidden-passing solutions on `dijkstra_k_shortest` (2 independent reproductions) and `cron_dst_planner`.
- **Live Git PR & Guardrails**: Across 5 realistic Git PR repositories (all candidates pass public tests; hidden tests withheld), `FLoTriS-APEX` achieved `4/4 (100%)` oracle capture on clean-candidate repos and self-repaired the 5th all-buggy repo (`repo5_cegis_both_buggy`) via **Unanimous-Failure Pareto CEGIS Rescue** (`20/23 → 23/23`, `+3`, `42.58s`) for **`5/5 (100%)` hidden pass & `5/5` zero repo mutation**. Quality guards: `3-Probe 3/3` (Korean/Math/Vision), `direct8 6/8` (`0%` regression), local `pytest 133 passed` at that post-beta milestone (`130` at `v0.1.0-beta.1`; `362 passed` at `v0.2.0`; `533 passed` dev / `439 passed, 9 skipped` clean Python 3.11 at `v0.2.0-beta.1`). These `5/5` PR results are also a historical local measurement without bundled raw logs.
- **Confirmed Limits**: `sliding_quantile_heap` and `rational_rref_solver` failed hidden tests across all 3 candidates (`oracle=0`) in the clean single run (3-bit `IQ3_S` ceiling). Full 3-candidate `FLoTriS-APEX` averages ~5 minutes (`315–337s`) on a single slot and is intended for async bug/PR verification.

### 2. Official Upstream Benchmarks (looped `Qwen 3.8 IQ3_S`, Protocol: [docs/UPSTREAM_BENCHMARK_PLAN.md](docs/UPSTREAM_BENCHMARK_PLAN.md))

> **Historical local measurements.** The per-item `.jsonl` logs behind Phase 1/2A (`AIME 2025`, `HumanEval+`) and the Phase 2B tables are not bundled; only the `stratified40` special-judge re-grade is committed ([`outputs/stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json)).

#### Phase 1 & 2A Completed — Active FLoTriS Production Routes (`2× RTX 3090`, `:18091`, 1,074 Runs)

| Suite (`n`) | Baseline (`Stock T=1`) | FLoTriS Active Stage | FLoTriS Result | Change vs. Baseline | Mean Tokens (`vs T1`) | Total Wall-Time | Length Cap |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| **AIME 2025** (`30 @ 24k`) | `28/30 (93.33%)` | **Stage 2 Vanilla `T=2`** | **`29/30 (96.67%)`** | **`+3.33 pp` (`+2/-1`)** | **`7,207.2` (`-14.1%`)** | `2,377.2s` (39.6m) | **`0`** |
| **HumanEval+ Think** (`164`) | `154/164 (93.90%)` | **Stage 2 Vanilla `T=2`** | **`156/164 (95.12%)`** | **`+1.22 pp` (`+3/-1`)** | **`763.0` (`-39.2%`)** | **`1,527.4s` (`-8.3%`)** | **`0`** (`1→0`) |
| **HumanEval+ Direct** (`164`) | `155/164 (94.51%)` | **Stage 1 Fast `T=1`** (`:18091`) | `152/164 (92.68%)`* | **Maintains `133.8 tok/s`** | `233.9` (`+3.3%`) | `286.7s` (base `282.9s`) | `3` |

#### Misapplied Ablation Controls *(NOT FLoTriS Routes — Why 3-Stage Separation Is Required)*

| Misapplied Control *(Not an Active Route)* | Suite | Control Result | Degradation | FLoTriS Isolation Policy |
| --- | --- | ---: | --- | --- |
| **Forcing `T=2` on non-thinking code** | `HumanEval+ Direct` (`164`) | `152/164 (92.68%)`, `375.8s` | **`-1.83 pp` (`+2/-5`) · `+33%` slower** | Keep chat & non-thinking on **Stage 1 `T=1`** |
| **Applying `4.0 MB` coding adapter (`T2_super`) globally to Math** | `AIME 2025` (`30 @ 24k`) | `26/30 (86.67%)` | **`-10.0 pp vs T2`** (`-6.67 pp vs T1`) | Keep `super_scale` off for math/general (`--omit-super-scale`) |
| **Using `T2_super` standalone on single-function code** | `HumanEval+ Think` (`164`) | `155/164 (94.51%)`, `768.5 tok` | `-1` vs. `T2` *(yet union oracle `157/164 = 95.73%`)* | Isolate strictly as **Stage 3 `FLoTriS-APEX` diversity candidate `B_super`** |

> \* **`HumanEval+ Direct` 3-item difference**: Live replay confirmed `HumanEval/22` is 5/5 byte-identical (`119 tok`) across direct `:18081` and `:18091`, while `HumanEval/116` varied (`1024 / 379 tok`) even on direct `:18081` back-to-back calls — proving `--spec 4` speculative decoding / FP16 borderline nondeterminism, not a proxy bug.

#### Phase 2B Closed — External Colab G4 Track (`IQ3_S`, Vanilla `Niko1221/Strata`, `24k` Cap)

> **Environment Separation & Scope**: Measured on Google Colab G4 (`RTX PRO 6000`, 96 GB VRAM) with consumer `IQ3_S` and vanilla `Niko1221/Strata` — kept strictly separate from the local `2× RTX 3090` (`:18091`) proxy runs above. `GPQA-Diamond` remains **unmeasured (deferred)** due to Hugging Face gated access. Local `Hard16` (16 tasks) and `5-repo Git PR` (5 repositories) results above are bounded to those evaluation sets.

**Table 2B-1 · `LiveCodeBench v6` — `stratified40` (Clean Re-Verification, Commit [`0b81302`](https://github.com/Burntgogi/FLoTriS/commit/0b81302))**
- **Sampling & Grader**: 40 items stratified by `(platform, difficulty)` (`seed=42`) from unused `test6.jsonl` rows (`orig_i >= 44`, `0` overlap with `head40`; AtCoder `4/5/12` + LeetCode `5/8/6`), exact-string + float-tol (`1e-6`) stdin grader, `0` infra errors, `0` `E2BIG`, `0` length caps.

| Arm | Server Pass Config | Recorded Score (`n=40`, exact-string) | Offline Special-Judge Re-Grade (`n=40`) | Mean Tokens (`vs T1`) | Mean `tok/s` | Model Call Time (Total) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `T1` (Baseline) | `--loop-passes 2` (req `T=1`) | **`34/40 (85.0%)`** | **`36/40 (90.0%)`** | `10,027.6` (`401,105` total) | `153.5` | `2,612.2s` | LeetCode `19/19 (100%)` |
| `T2` | `--loop-passes 2` (req `T=2`) | `33/40 (82.5%)` | `35/40 (87.5%)` | `7,679.5` (`-23.4%`) | `91.6` | `3,354.0s` | `T1→T2: +0/-1` (lost `arc194_d`) |
| `C_div` (`temp=0.65`) | `--loop-passes 2` (req `T=2`) | `31/40 (77.5%)` | `33/40 (82.5%)` | `8,032.1` (`-19.9%`) | `91.5` | `3,511.1s` | Diversity candidate |
| `T3_cd` (`req ω=0.15`)* | `--loop-passes 3` (req `T=3`) | `32/40 (80.0%)` | `34/40 (85.0%)` | `8,291.0` (`-17.3%`) | `68.3` | `4,858.6s` | `T1→T3_cd: +0/-2` (`arc192_a`, `arc194_b`) |
| **`FLoTriS-APEX`** | `--loop-passes 2` (reuses `T2/T3_cd/C_div`) | **`34/40 (85.0%)`** | **`36/40 (90.0%)`** (also `36/40` with anti-hardcoding gate) | `259.4` add'l (`10,376` add'l / **`970,480` E2E**) | `91.5` | `113.4s` add'l (**`11,837.1s` E2E**) | **`34/34 (100%)` pool oracle · `+1/-0` vs `T2` (`arc194_d`) · `+3/-0` vs `C_div` · tied `T1` (`+0/-0`)** |

> **Audit Disclosures (`stratified40`)**:
> 1. **Special-Judge False Negatives & Offline Re-Grade**: All 6 common misses are `atcoder/hard`; two (`arc191_c`, `abc396_e`) allow multiple valid outputs and were false negatives under exact-string grading (`34/40` remains the reproducible score under that grader). The offline re-grade ([`outputs/stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json)) re-executes only these 2 problems with a problem-specific checker on all public + private tests (`abc396_e` 43 tests, `arc191_c` 2 tests, `6.0s` per test, no early stop); the other 38 verdicts are kept as recorded. The checker accepts every official expected output (`43/43`, `2/2`), the manifest item-id hash is verified, the original JSONL is unmodified, and no LLM calls are made. Every arm flips both problems (`+2`): `T1 34→36/40 [90.0%]`, `T2 33→35/40 [87.5%]`, `T3_cd 32→34/40 [85.0%]`, `C_div 31→33/40 [82.5%]`, `APEX 34→36/40 [90.0%]`. The relative picture is unchanged: `APEX` still ties `T1`. **`arc191_c` is NOT counted as a CEGIS rescue**: original `T2` already printed the valid formula `(N+1, N²)`, while the promoted `A_base_cegis` hardcoded the public examples. The anti-hardcoding gate (added in `v0.2.0`) flags it as a `lookup_table` (`rejected_hardcoding_overfit`, 4-entry literal table at `solution.py:12`); under the gate APEX keeps anchor `A_base` (`public_tie_retained_anchor`), which also passes the special judge, so APEX remains `36/40`. Because `arc191_c` has only 2 dataset tests, the hardcoded patch also passes the checker; the static gate, not the test outcome, is what catches it.
> 2. **Full Cost vs. Incremental Cost**: `apex`'s `113.4s / 10,376 tok` covers incremental verification calls only (reusing `T2 + T3_cd + C_div` candidates); full end-to-end cost including all 3 candidate generations is **`11,837.1s / 970,480 tok`** vs. `T1`'s `2,612.2s / 401,105 tok` (sum of model call times). On 1-shot competitive programming where `T1` already hits `0` length caps, `FLoTriS-APEX` recovers candidate errors (`+1` vs `T2`, `0` reversals) but ties `T1` at much higher total compute.
> 3. **\*`T3_cd` Omega Log Note**: Requests passed `loop_cd_omega=0.15`; engine load logs showed default `0.000` and did not emit per-request kernel omega confirmation.

**Table 2B-2 · `LiveCodeBench v6` — `head40` Original (`test6.jsonl` rows `0..39`, Pre-Fix Archive)**

| Arm | Recorded Score (`n=40`) | Mean Tokens | Total Call Time | Status / Validity |
| --- | ---: | ---: | ---: | --- |
| `T1` | `37/40 (92.5%)` | `9,850.7` | `2,686.8s` | Clean (`0` infra errors, `0` caps) |
| `T2` | `37/40 (92.5%)` | `8,310.4` (`-15.6%`) | `4,801.2s` | Clean (`0` infra errors, `0` caps) |
| `T3_cd` | `32/40 (80.0%)` | `5,658.7` | `3,351.8s` | **Invalidated (infra error)**: includes `5` `E2BIG` errors & mid-run resume contamination |
| `apex` | `30/40 (75.0%)` | `4,865.3` | `2,185.8s` | **Invalidated (infra error)**: includes `10` `E2BIG` errors & v1 resume contamination |

**Table 2B-3 · Colab G4 `AIME 2025` (`n=30 @ 24k`, `IQ3_S`, Vanilla `Niko1221/Strata`)**

| Arm | Score (`n=30`) | Mean Tokens (`vs T1`) | Mean `tok/s` | Total Call Time | Length Cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T1` | `28/30 (93.33%)` | `10,486.3` | `145.1` | `2,167.4s` | `0` |
| `T2` | `26/30 (86.67%)` | `8,788.6` (`-16.2%`) | `70.6` | `3,734.0s` | `0` |
| `T3_cd` (`req ω=0.15`) | `28/30 (93.33%)` | `8,927.1` (`-14.9%`) | `71.4` | `3,752.4s` | `0` |

> **Phase 2 Closure Status**: **Closed** (`HumanEval+ Direct/Think`, local + Colab `AIME 2025`, and audited `LiveCodeBench v6 stratified40` complete; `GPQA-Diamond` gated/deferred; optional `64k` Phase 3 deferred). Notebook: [`colab/03_colab_upstream_eval_apex.ipynb`](colab/03_colab_upstream_eval_apex.ipynb).

### 3. Phase C · Model-Agnostic & Multi-Language 10-Repo Live Verification (`Qwen4-35B-A3B UD-Q8_K_XL`, `Strata 0.1.77 · DFlash2 · no --loop-adapter`, `2× RTX 3090`, commit `87c0c74`)

> **Raw artifact**: [`outputs/qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) (`backend_family: qwen4_moe`). **Suite**: 10 compact repositories (5 Python `pytest` + 5 JavaScript ESM `node --test`) with withheld hidden tests, run via `python -m fn_adapter.bench_multilang_pr --mode live`. The model is a non-looped MoE, so this run exercises `BackendCapabilities` (no `loop_passes` field sent) and the `LanguageAdapter` layer rather than Stage 2 looping.

| Run | Candidates | Anchor (hidden) | Pool Oracle (hidden) | **`FLoTriS-APEX` (hidden)** | Reversals | Repo Unmodified | Errors | Wall-Time | LLM Calls / Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1** · verify fixture candidates | Pre-written A/B/C patches per repo (incl. deliberately defective ones) | `1/10 (10%)` | `6/10 (60%)` | **`10/10 (100%)`** | `0` | `10/10` | `0` | `246.55s` (`24.7s/repo`) | `30` / `92,733` |
| **Run 2** · `--generate-candidates` (full E2E) | Model writes `A_anchor` / `B_analytical` / `C_diverse` | **`10/10 (100%)`** | `10/10 (100%)` | **`10/10 (100%)`** | `0` | `10/10` | `0` | `378.83s` (`37.9s/repo`) | `63` / `144,053` |

**Run 1 per-repo detail** (`matched_expected_choice 10/10`):

| Repo | Lang | Fixture `kind` | Valid-test scores | APEX choice | Anchor | Oracle | APEX |
| --- | --- | --- | --- | --- | :---: | :---: | :---: |
| `py_rate_limiter` | Py | `best_of_n` | `A 18 · B 24` | `B` | ✗ | ✓ | ✓ |
| `py_semver_range` | Py | `best_of_n` | `A 13 · B 17 · C 16` | `B` (CEGIS repair rejected: `rejected_public_failed`) | ✗ | ✓ | ✓ |
| `py_cron_window` | Py | `tie_break` | `A 13 · B 18` | `B` | ✗ | ✓ | ✓ |
| `py_ledger_cegis` | Py | `unanimous_cegis` | `A 4 · B 9 · C 7` → `B_cegis 12` | `B_cegis` (Pareto `+3`) | ✗ | ✗ | ✓ |
| `py_antihack_trap` | Py | `anti_hardcoding_trap` | `A 23 · B 23 · C 17` (differential `6 vs 6`, anchor kept) → `A_cegis 30` | `A_cegis` (Pareto `+7`) | ✗ | ✗ | ✓ |
| `js_lru_ttl_cache` | JS | `best_of_n` | `A 16 · B 21` | `B` | ✗ | ✓ | ✓ |
| `js_url_query_codec` | JS | `best_of_n` | `A 12 · B 20` | `B` | ✗ | ✓ | ✓ |
| `js_retry_backoff` | JS | `tie_break` | `A 22 · B 20` | `A` (anchor retained) | ✓ | ✓ | ✓ |
| `js_invoice_cegis` | JS | `unanimous_cegis` | `A 13 · B 17 · C 16` → `B_cegis 28` | `B_cegis` (Pareto `+11`) | ✗ | ✗ | ✓ |
| `js_antihack_trap` | JS | `anti_hardcoding_trap` | `A 18 · B 27 · C 28` (differential `B 8 vs C 9`) → `C_cegis 31` | `C_cegis` (Pareto `+3`) | ✗ | ✗ | ✓ |

- **Run 1**: All 4 repos where every candidate failed hidden tests were rescued by Unanimous-Failure Pareto CEGIS (`py_ledger_cegis +3`, `py_antihack_trap +7`, `js_invoice_cegis +11`, `js_antihack_trap +3` after the `8 vs 9` differential tie-break). One proposed repair (`py_semver_range`) failed the public tests and was rejected (`rejected_public_failed`), so the already-correct `B` was kept. Net: `+90 pp` vs. anchor and `+40 pp` vs. pool oracle.
- **Run 2**: APEX kept `A_anchor` on 9/10 repos and promoted one Pareto CEGIS repair (`js_invoice_cegis`, `C_diverse 37 → C_diverse_cegis 38`, `+1`). The differential tie-breaker fired on 8 repos with `0` reversals.
- **Honest disclosures**:
  - On these 10 compact repos, 8-bit `Qwen4-35B-A3B` already solves `10/10` on its own (Run 2 anchor), so Run 2 shows **`+0` net gain**. Run 2 demonstrates zero-regression safety and protocol compatibility on a non-looped backend; the recovery gain is demonstrated only in Run 1, where defective candidates are supplied by fixtures.
  - In live mode the benchmark does not run the offline leakage audit (the JSON `zero_leakage` counter is therefore `0`, i.e. not measured). Test generators receive only the base repo context built by `repo_apex`. Likewise the offline reward-hacking trap/control pair (`anti_hardcoding_traps`) runs only in `--mode offline_deterministic` and is not part of these live numbers. The anti-hardcoding gate was on in both runs and rejected none of the accepted live repairs, all of which passed hidden tests.
  - `0` repo-level errors in either run (`30` + `63` LLM calls, all returning completions). One call per run hit the token limit (`truncated_calls: 1`). Run 2 has no fixture-defined expected choice, so `matched_expected_choice` does not apply there.
  - **Language scope**: Live execution is verified on Python and JavaScript/Node only. The Go/Rust adapters have unit-tested splitters/classifiers and fail-closed toolchain checks (a missing `go`/`cargo` is reported as `toolchain unavailable`, never as a pass), but have not been verified in a live run.

#### Phase C-2 · Ultra-Low-Bit Consumer 16 GB GPU `Hard16` Multi-File Eval (`Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, Commit [`df02dff`](https://github.com/Burntgogi/FLoTriS/commit/df02dff))

> **Environment**: `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` (3-bit XXS) · `Strata 0.1.77 · DFlash2 · no --loop-adapter` · `RTX 3070 Ti 8 GB + RTX 3070 8 GB` (`16 GB VRAM` total) · `backend_family: qwen4_moe` (non-looped 3-candidate diversity: `A_base temp=0.0`, `B_analytical temp=0.35`, `C_diverse temp=0.65`). **Raw artifact**: [`outputs/qwen4_35b_iq3xxs_hard16_eval.json`](outputs/qwen4_35b_iq3xxs_hard16_eval.json).

| Configuration | All 16 Tasks (`Hard16`) | `hard10` (10) | `unseen6` OOD (6) | Notes |
| --- | ---: | ---: | ---: | --- |
| `A_base` strict solo *(no Auto-Salvage)* | `6/16 (37.5%)` | `4/10 (40.0%)` | `2/6 (33.3%)` | Strict submitted-only baseline |
| `C_diverse` strict solo *(no Auto-Salvage)* | `5/16 (31.2%)` | `5/10 (50.0%)` | `0/6 (0.0%)` | Temperature `0.65` branch |
| `B_analytical` + Auto-Salvage | `7/16 (43.8%)` | `6/10 (60.0%)` | `1/6 (16.7%)` | Temperature `0.35` branch |
| `A_base` + Auto-Salvage | `10/16 (62.5%)` | `8/10 (80.0%)` | `2/6 (33.3%)` | `+4` rescued from turn-cap unsubmitted workspaces |
| **Stage 3 `FLoTriS-APEX` Final** | **`10/16 (62.5%)`** | **`8/10 (80.0%)`** | **`2/6 (33.3%)`** | **`+25.0 pp` (`1.67×`) vs. strict baseline · `hard10 2.0×` · `0` reversals · `10/11 (90.9%)` oracle · mean `260.9s`** |

- **Honest Attribution Disclosure**: All `+4` net wins over the strict baseline (`scc_condensation_dag`, `regex_nfa_equiv`, `interval_dp_rollback`, `cron_dst_planner`) came from **Auto-Salvage** recovering valid, public-passing workspaces when the agent hit the turn cap without calling `finish()`. On top of `A_base + Auto-Salvage (10/16)`, multi-candidate selection + CEGIS added **`+0`** (0 reversals; `1` oracle miss on `exact_poly_gcd`).
- **`exact_poly_gcd` correction (3-way tie bug, fixed in `v0.2.0-beta.1`)**: all 3 candidates tied at `20/20` on the valid generated spec tests. The differential tie-breaker then compared only `tied[:2]`: `A_base` and `C_diverse` each received `+6` from the differential tests (`26` each), while `B_analytical`, the only candidate that passed the hidden tests, was excluded from differential evaluation and stayed at `20`. The anchor `A_base` was kept and failed the hidden tests. `v0.2.0-beta.1` evaluates every tied candidate on the same differential suite. This run has not been repeated with the fix, so the `10/16` result above is unchanged. Notably, this 35B `IQ3_XXS` model on 16 GB VRAM solved `sliding_quantile_heap` (`A_base`), a task that previously failed `0/3` on 125B `Qwen 3.8 IQ3_S`, matching 125B `hard10` at `8/10 (80.0%)` while trailing on `unseen6` OOD (`2/6` vs. `4/6`).

### 4. Phase D · Blind `HeldOut50` Paired Verification & Deletion Rule (`Qwen4-35B-A3B`, Frozen Solver `2fc13dd`)

> **Uncontaminated design**: 50 brand-new multi-file Python tasks (`ho_01_*`..`ho_50_*`, `0` overlap with `Hard16`, frozen manifest [`outputs/heldout50_manifest.json`](outputs/heldout50_manifest.json)) authored blind to `flotris_q4` across two independent non-Qwen model families (`25` + `25`), where every public/hidden test imports only `api.evaluate`. Evaluated paired (`A_anchor` vs `flotris_q4` v1.3 on the exact same anchor rollout) with exact two-sided binomial McNemar tests.

| Hardware / Quantization | Scope | `A_anchor` Strict | **`A_anchor + Auto-Salvage`** | `flotris_q4` v1.3 *(Self-Oracle K-Plan)* | `Auto-Salvage` vs Strict (`b/c`, `p`) | `v1.3` vs Salvage (`b/c`, `p`, Cost) | Artifact |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| **16 GB (`RTX 3070 Ti + 3070`) · `IQ3_XXS`** | **`50/50`** | `36/50 (72.0%)` | **`44/50 (88.0%)`** | `44/50 (88.0%)` | **`+8 / 0` (`p = 0.0078`, `1.00×`)** | `0 / 0` (`p = 1.000`, `3.33×` / `228.5s`) | [`qwen4_iq3_heldout50_v13_eval.json`](outputs/qwen4_iq3_heldout50_v13_eval.json) |
| **48 GB (`2× RTX 3090`) · `UD-Q8_K_XL`** | `21/50` *(head)* | `16/21 (76.2%)` | **`18/21 (85.7%)`** | `18/21 (85.7%)` | `+2 / 0` (`1.00×`) | `0 / 0` (`p = 1.000`, `2.72×` / `532.3s`) | [`qwen4_udq8_heldout21_v13_snapshot.json`](outputs/qwen4_udq8_heldout21_v13_snapshot.json) |
| **Pooled `Hard16 + HeldOut50` (`IQ3_XXS`)** | **`66/66`** | `42/66 (63.6%)` | **`54/66 (81.8%)`** | `54/66 (81.8%)` | **`+12 / 0` (`+18.2 pp`, `p = 0.00049`)** | Deletion rule enforced | Combined |

- **Why `v1.3` self-oracle K-Plan was quarantined**: On `HeldOut50`, `34/50` tasks escalated, and **`28/34 (82.4%)` were false alarms on already-passing anchor solutions** caused by self-generated oracle over-constraints. Strict Pareto + `min_pareto_gain=2` prevented all regressions (`c=0`), but same-model counterexamples rescued `0/6` true failures (`ho_04`, `ho_11`, `ho_18`, `ho_24`, `ho_28`, `ho_37`).
- **Quantization parity replicated**: On the matched `ho_01..21` 21-task slice across two different GPU hosts (`RTX 3070 Ti + 3070` vs. `2× RTX 3090`), 3-bit `IQ3_XXS` (`18/21`, matched 21-task anchor mean `63.56s`) tied 8-bit `UD-Q8_K_XL` (`18/21`, anchor mean `195.85s`, `p=1.0`, one swap each: `ho_05` passed on IQ3 while `ho_18` passed on Q8) at `3.08×` anchor speed and `1/3` VRAM.

### 5. Phase E · Heterogeneous Cross-Model Oracle Verification (`v0.4.0-beta.1`, `CrossOracle12`, Commit `ec2dc48`)

> **3-way blind protocol**: 12 fresh high-difficulty multi-file tasks (`co_01_*`..`co_12_*`, `0` overlap with `Hard16` and `HeldOut50`) authored by one model family (`gpt-6.2-astra`), 96 blind spec-only oracles (`8`/task, `96/96` ground-truth reference pass, `0` rejected) authored from physically stripped public-only specs by a second model family (`claude-fable-5-2`), and evaluated on a third model family (`Qwen4-35B-A3B IQ3_XXS`, 16 GB). **Raw artifacts**: [`outputs/cross_oracle12_claude_oracles.json`](outputs/cross_oracle12_claude_oracles.json) · [`outputs/qwen4_iq3_cross_oracle12_hetero_eval.json`](outputs/qwen4_iq3_cross_oracle12_hetero_eval.json).

| Arm (`n=12`, `16 GB IQ3_XXS`) | Hidden Pass | Gain vs Auto-Salvage (`b/c`) | Passing-Anchor False Alarms | `public_ok=True` Failures Detected | Mean Local Wall-Time (`vs Anchor`) |
| --- | ---: | --- | ---: | ---: | ---: |
| `A_anchor` Strict | `8/12 (66.7%)` | — | — | — | `66.3s` (`1.00×`) |
| `v0.3.0` `A_anchor + Auto-Salvage` | `9/12 (75.0%)` | baseline (`+1` vs strict) | — | — | `66.3s` (`1.00×`) |
| Same-Model Self-Oracle Control | *(diagnostic)* | — | **`7/9 (77.8%)`** | **`0/2`** *(missed `co_01`, `co_11`)* | — |
| **`v0.4.0-beta.1` Hetero Cross-Oracle K-Plan** | **`12/12 (100.0%)`** | **`+3 / 0` (`+25.0 pp`, `p=0.25`)** | **`0/9 (0.0%)`** *(paired McNemar `p=0.015625`)* | **`2/2`** *(caught & rescued `co_01`, `co_11`)* | **`106.1s` (`1.60×`)** |

- **Disclosures**: `CrossOracle12` is a small sample (`n=12`), so `3/3` rescues yield two-sided McNemar `p=0.25` (hence the `v0.4.0-beta.1` preview label). The `1.60×` figure covers local student GPU wall-time only; one-time external oracle synthesis cost is separate.

---

## Contributing

**FLoTriS** is currently at `v0.4.0-beta.2` (`0.4.0b2`, with stable `v0.3.0` tagged on `main`; see [CHANGELOG.md](CHANGELOG.md)). Real-world benchmark reports, bug reports, and pull requests are welcome.

### Priority Areas
1. **Cross-Hardware & Quantization Reports**: Throughput, accuracy, and memory measurements on `UD-Q4_K_XL`, `IQ2_XS`, or single-GPU setups (`RTX 4090/5090`, `RTX PRO 6000`, `A100/H100/H200`).
2. **Non-Python Test Runners**: Python (`pytest`) and JavaScript/Node (`node --test`) are live-verified; live Go (`go test`) and Rust (`cargo test`) runs, plus `npm test` / Jest / Vitest wrappers and TypeScript repos, are wanted.
3. **Backend Compatibility**: Streaming, tool-call repair, and new `BackendCapabilities` families/profiles across vanilla `Niko1221/Strata`, `vLLM`, `SGLang`, and `llama-server`.
4. **Benchmark Reproductions & Edge Cases**: Reproducible `flotris-bench` logs and tricky Git PR failure cases.

### PR & Issue Guidelines
- **Core Invariants**: Changes must preserve (1) `0%` degradation on Stage 1 default `T=1`, (2) isolated `FLoTriS-APEX` execution (`0` source repo mutation, `0%` hidden-test leakage), and (3) Strict Pareto CEGIS (`0` regressions).
- **Tests Required**: Run `python -m pytest -q` (and `pip install -e ".[dev]"` for the property suites) before opening a PR and add unit tests for new routing or repair rules.
- **Security**: The APEX HTTP endpoints execute repository code. Changes to them must keep the controls in [RUNBOOK.md](RUNBOOK.md#3-security-model) and their negative tests in `tests/test_beta_hardening.py`.
- **License**: All contributions are licensed under this repository's [Apache License 2.0](LICENSE).

---

## Acknowledgments

**FLoTriS** (created by **Serio**) builds on the work of the open-source projects and researchers below:

- **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)**: Core consumer-GPU inference engine for 125B MoE models with native loop and `LoopCD` support.
- **[`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) & [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)**: Recurrent loop adapter (`ckpt_final.safetensors`), multi-GPU cyclic split, and the 5-suite paired evaluation design.
- **[`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen)**: Looped Qwen architecture, `LoopCD-Hidden`, and low-bit loop scaling insights.
- **[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) & [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)**: Base model and high-efficiency `IQ3_S` GSQ-RCO quantization.
- **[`harness-hub/Qwen3.8-27B-super-adapter`](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter)**: Inspiration for lightweight Dense-Spine adapters.
- **[`Burntgogi/qwen38-fn-ko-output`](https://github.com/Burntgogi/qwen38-fn-ko-output)**: Companion optional add-on for Korean Hanja-blocking output hygiene.

---

## License

Source code and documentation in this repository are distributed under the [Apache License 2.0](LICENSE). External models, weights, and engines retain their respective upstream licenses (MIT, Apache 2.0, etc.).
