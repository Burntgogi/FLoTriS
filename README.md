<p align="center">
  <strong>English</strong> · <a href="README.ko.md">한국어 (Korean)</a>
</p>

<p align="center">
  <img src="assets/banner.svg" alt="FLoTriS — 3-Stage Loop-Shift Proxy for Qwen 3.8 Flash-Next &amp; Independent FLoTriS-APEX Verification Engine" width="100%">
</p>

<h1 align="center">FLoTriS</h1>

<p align="center">
  <strong>3-Stage Loop-Shift Proxy for Qwen 3.8 Flash-Next &amp; Independent <code>FLoTriS-APEX</code> Verification Engine (3-Candidate · Counterexample · CEGIS)</strong><br>
  Combines Stage 1 fast default routing (<code>T=1</code>), Stage 2 delegated loop shifting (<code>T=2/3</code>), and Stage 3 independent <code>FLoTriS-APEX</code> verification on local 3-bit consumer GPUs (<code>IQ3_S</code>).
</p>

<p align="center">
  Built by <strong>Serio</strong> · Powered by
  <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> ·
  <a href="https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next">alesha-pro/Looped-Qwen3.8-Flash-Next</a> ·
  <a href="https://github.com/jasontitus/loopedqwen">jasontitus/loopedqwen</a> ·
  <a href="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF">ISTA-DASLab</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20RTX%203090%20(IQ3__S)-1f6feb?style=flat-square" alt="Hardware: 2x RTX 3090 IQ3_S">
  <img src="https://img.shields.io/badge/Hard%2016%20Clean-12%2F16%20(75.0%25%20%C2%B7%204.0%C3%97)-2ea043?style=flat-square" alt="Hard 16 Clean Single-Run: 12/16">
  <img src="https://img.shields.io/badge/AIME%202025-96.7%25%20(29%2F30%20%C2%B7%20-14.1%25%20tok)-1f6feb?style=flat-square" alt="AIME 2025 96.7%">
  <img src="https://img.shields.io/badge/HumanEval%2B%20Think-95.1%25%20(-39.2%25%20tok%20%C2%B7%20-8.3%25%20time)-1f6feb?style=flat-square" alt="HumanEval+ Think 95.1%">
  <img src="https://img.shields.io/badge/Live%20Git%20PR-5%2F5%20(100%25%20%C2%B7%200%20Mutation)-8957e5?style=flat-square" alt="Live Git PR 5/5">
  <img src="https://img.shields.io/badge/Multi--Lang%20PR%20(Py%20%2B%20JS)-10%2F10%20(Qwen4--35B--A3B)-8957e5?style=flat-square" alt="Multi-Language 10-Repo PR 10/10 on Qwen4-35B-A3B">
  <img src="https://img.shields.io/badge/Local%20Tests-362%20Passed-2ea043?style=flat-square" alt="Local Tests 362 Passed">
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

**FLoTriS** (*Flash-Next · Loop · Tri · Shift*) leaves the base 3-bit `Qwen3.8-Flash-Next (IQ3_S)` weights completely untouched and separates inference control and verification into **three explicit stages**, preserving everyday throughput while dramatically lifting multi-file coding and reasoning accuracy.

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

### Stage 1 · Fast Default Proxy (`flotris-proxy`, `T=1`)
- Plain chat and undelegated tool calls automatically run at `loop_passes=1`, sustaining `123–134 tok/s` full speed with zero added latency.
- On `HumanEval+ Direct (164)`, forcing `T=2` on non-thinking direct code degraded accuracy by `-1.83 pp` and added `+33%` wall-time; Stage 1 default routing eliminates this regression by design.
- Includes `--omit-super-scale` for drop-in compatibility in front of vanilla [`Niko1221/Strata`](https://github.com/Niko1221/Strata) and standard OpenAI-compatible servers (vLLM, llama.cpp, etc.).

### Stage 2 · Delegated Adaptive Loop Shift (Vanilla `T=2` / Auto `T=3` on Error)
- Enables native 2-pass internal looping (`T=2`) strictly on explicitly delegated turns (`X-FN-Loop-Delegate: 1`, `X-FN-Profile: agent`, `-agent` model suffix, or `fn_loop_delegate: true`).
- Automatically boosts recovery turns following a tool/test error to `T=3`, while applying long tool-output compaction, repetition loop detection, and completed tool-call JSON argument repair.
- On `HumanEval+ Think (164)`, vanilla `T=2` compressed thinking tokens by **`-39.2%`**, simultaneously lifting accuracy (`93.90% → 95.12%`, `+3/-1`) and cutting total wall-time (`-8.3%`, `-138.8s`, length caps `1→0`).
- On `AIME 2025 (30 @ 24k)`, vanilla `T=2` raised accuracy from `93.33% → 96.67%` (`29/30`, `+2/-1`) while reducing thinking tokens by **`-14.1%`** with `0` length caps.

### Stage 3 · Independent `FLoTriS-APEX` Verification Engine (`flotris-apex` / `/fn-proxy/apex-repo-verify`)
An independent verification pipeline invoked explicitly for high-stakes multi-file bugs and pull requests:
- **0ms 3-Candidate Exploration on One Server**: Switches per-request parameters with zero model reloads or extra VRAM across `A_base (T=2, temp=0.0)`, `B_super (isolated 4.0 MB coding adapter)`, and `C_diverse (T=2, temp=0.65)`.
- **Auto-Salvage (Turn-Cap Recovery)**: Automatically recovers syntactically valid, public-test-passing workspaces even when an agent hits the turn limit without calling `finish()`.
- **Zero-Confirmation-Bias Counterexamples**: Synthesizes edge-case and metamorphic/property pytest tests strictly from the issue/spec and pre-edit base repo without ever showing candidate diffs. Unanimous hallucinated tests are discarded by the CodeT filter, and top-candidate ties are resolved with a Differential Tie-Breaker targeting only the unified diff.
- **Strict Pareto CEGIS + Unanimous-Failure Rescue**: Repairs failing code in one surgical pass and promotes it ONLY if it passes **public tests + 0 regressions on existing passes + strict pass-count increase**. Even when all candidates miss the same spec contract, clean assertion/`DID NOT RAISE` failures (strictly excluding `ImportError`/`SyntaxError`/`TypeError`/timeouts) are safely routed to Pareto-gated CEGIS rescue.
- **Isolated Repository Protection**: Runs every check inside disposable temporary checkouts excluding `.git`/caches — never mutates the live repository unless `--apply` is explicitly passed.

**New in `v0.2.0`:**
- **Model-Agnostic `BackendCapabilities`** (`--backend-family auto|qwen38_looped|qwen4_moe|qwen3_hybrid|openai_generic`): Infers the backend family from the model id and strips request fields the backend does not support (`loop_passes`, `super_scale`, `loop_cd_omega`, `X-FN-Loop-Delegate`) before they reach the wire. Looped `Qwen 3.8` keeps its `T=2` APEX profiles; non-looped MoE backends such as `Qwen4-35B-A3B` receive plain OpenAI-compatible requests, so no `loop_passes` field leaks into a server that would answer HTTP 400. Unknown model ids keep the legacy `Qwen 3.8` behaviour.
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
- **Client / Proxy**: Python 3.11+, `pytest`, `git` (for `flotris-apex` isolated repo verification); Node.js ≥ 18 optional (for JavaScript/Node `node --test` APEX verification).

### Install & Local Verification

```bash
git clone https://github.com/Burntgogi/FLoTriS.git
cd FLoTriS
pip install -e .
python -m pytest -q
```

After installation, `flotris-proxy`, `flotris-apex`, and `flotris-bench` are available directly on your PATH.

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
- **Optional Add-On (Korean Output Hygiene)**: Hanja-character blocking for Korean responses on Qwen 3.8 Flash-Next is maintained independently at [`Burntgogi/qwen38-fn-ko-output`](https://github.com/Burntgogi/qwen38-fn-ko-output).
- See [RUNBOOK.md](RUNBOOK.md) for deployment and rollback details.

---

## Usage

| Stage / Goal | How to Invoke | Active Behavior |
| --- | --- | --- |
| **Stage 1** Plain chat & fast queries | `POST http://127.0.0.1:18091/v1/chat/completions` (default) | `loop_passes=1` full speed (`123–134 tok/s`), `0%` overhead |
| **Stage 1** Undelegated single-shot tools | Request with `tools` (no delegation header) | Keeps `loop_passes=1` + tool-output compaction + JSON arg repair |
| **Stage 2** Delegated coding / reasoning turns | Header `X-FN-Loop-Delegate: 1` (or `X-FN-Profile: agent`, `-agent` suffix, body `fn_loop_delegate: true`) | Normal turn `T=2` (tokens `-14~39%`), auto-boosts to `T=3` after tool/test error |
| **Stage 3** `FLoTriS-APEX` Git CLI | `flotris-apex --repo . --issue "..." --test-cmd "pytest -q" --candidate A=a.diff --candidate B=b.diff` | Isolated checkout + independent counterexamples + Differential + Pareto CEGIS (`0` repo mutation unless `--apply`) |
| **Stage 3** `FLoTriS-APEX` on a JS/Node repo | `flotris-apex --repo . --issue "..." --test-cmd "node --test" --candidate A=a.diff --candidate B=b.diff` | `LanguageAdapter` auto-detects `javascript` from the test command / touched files (override with `--language`) |
| **Stage 3** `FLoTriS-APEX` on a non-looped backend | `flotris-apex ... --model qwen4-35b-a3b --backend-family auto` | `BackendCapabilities` infers `qwen4_moe` and strips `loop_passes` / `super_scale` / `loop_cd_omega` |
| **Stage 3** `FLoTriS-APEX` HTTP API | `POST http://127.0.0.1:18091/fn-proxy/apex-repo-verify` | Live read-only isolated verification endpoint for IDE / agent harnesses |
| Proxy stats & telemetry | `GET http://127.0.0.1:18091/fn-proxy/stats` | Plain vs. agent counts, adaptive error boosts, APEX invocation stats |

---

## Empirical Results

<p align="center">
  <a href="outputs/benchmark-plain.md"><img src="assets/benchmark-summary.png" alt="FLoTriS Empirical Benchmarks One-Page Overview — Hard16 4.0x, Git PR 5/5, AIME 2025 96.7%, HumanEval+ Think 95.1%" width="100%"></a>
</p>

> Full tables, misapplied ablation controls, and the 4 empirical design laws are summarized in [outputs/benchmark-plain.md](outputs/benchmark-plain.md).

### 1. Clean Single-Run Multi-File 16 Tasks (`IQ3_S`, External `pytest`, `0%` Hidden Leakage)

| Configuration | All 16 Tasks | Hard10 (10) | Unseen6 OOD (6) | Notes |
| --- | ---: | ---: | ---: | --- |
| Stock `T=1` (Baseline) | `3/16 (18.8%)` | `3/10 (30.0%)` | `0/6 (0.0%)` | Baseline |
| `B_super` solo (`4.0 MB`) | `8/16 (50.0%)` | `6/10 (60.0%)` | `2/6 (33.3%)` | Same clean run |
| `A_base` solo (`T=2`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | Zero-regression anchor |
| `C_diverse` solo (`temp=0.65`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | Diversity branch |
| **Stage 3 `FLoTriS-APEX` Clean Single Run** | **`12/16 (75.0%)`** | **`8/10 (80.0%)`** | **`4/6 (66.7%)`** | **`4.0×` vs. Stock · `12/12` Oracle (100%) · `0` Reversals** |

- **Cumulative Selection Accuracy**: Across 36 task evaluations, **cumulative oracle capture `26/26 (100.0%)`** and **`0` reversals** vs. `A_base` (up to `14/16 = 87.5%`, `unseen6 6/6` with follow-up defect-fix verification).
- **CEGIS Self-Repair Verified**: Repaired failing patches into hidden-passing solutions on `dijkstra_k_shortest` (2 independent reproductions) and `cron_dst_planner`.
- **Live Git PR & Guardrails**: Across 5 realistic Git PR repositories (all candidates pass public tests; hidden tests withheld), `FLoTriS-APEX` achieved `4/4 (100%)` oracle capture on clean-candidate repos and self-repaired the 5th all-buggy repo (`repo5_cegis_both_buggy`) via **Unanimous-Failure Pareto CEGIS Rescue** (`20/23 → 23/23`, `+3`, `42.58s`) for **`5/5 (100%)` hidden pass & `5/5` zero repo mutation**. Quality guards: `3-Probe 3/3` (Korean/Math/Vision), `direct8 6/8` (`0%` regression), local `pytest 133 passed` at that post-beta milestone (`130` at `v0.1.0-beta.1`; `362 passed` at `v0.2.0`).
- **Confirmed Limits**: `sliding_quantile_heap` and `rational_rref_solver` failed hidden tests across all 3 candidates (`oracle=0`) in the clean single run (3-bit `IQ3_S` ceiling). Full 3-candidate `FLoTriS-APEX` averages ~5 minutes (`315–337s`) on a single slot and is intended for async bug/PR verification.

### 2. Official Upstream Benchmarks (`IQ3_S`, Protocol: [docs/UPSTREAM_BENCHMARK_PLAN.md](docs/UPSTREAM_BENCHMARK_PLAN.md))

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
> 1. **Special-Judge False Negatives & Offline Re-Grade**: All 6 common misses are `atcoder/hard`; two (`arc191_c`, `abc396_e`) allow multiple valid outputs and were false negatives under exact-string grading (`34/40` remains the reproducible score under that grader). The offline re-grade ([`outputs/stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json)) re-executes only these 2 problems with a problem-specific checker on all public + private tests (`abc396_e` 43 tests, `arc191_c` 2 tests, `6.0s` per test, no early stop); the other 38 verdicts are kept as recorded. The checker accepts every official expected output (`43/43`, `2/2`), the manifest item-id hash is verified, the original JSONL is unmodified, and no LLM calls are made. Every arm flips both problems (`+2`): `T1 34→36/40 [90.0%]`, `T2 33→35/40 [87.5%]`, `T3_cd 32→34/40 [85.0%]`, `C_div 31→33/40 [82.5%]`, `APEX 34→36/40 [90.0%]`. The relative picture is unchanged: `APEX` still ties `T1`. **`arc191_c` is NOT counted as a CEGIS rescue**: original `T2` already printed the valid formula `(N+1, N²)`, while the promoted `A_base_cegis` hardcoded the public examples. The `v0.2.0` anti-hardcoding gate flags it as a `lookup_table` (`rejected_hardcoding_overfit`, 4-entry literal table at `solution.py:12`); under the gate APEX keeps anchor `A_base` (`public_tie_retained_anchor`), which also passes the special judge, so APEX remains `36/40`. Because `arc191_c` has only 2 dataset tests, the hardcoded patch also passes the checker; the static gate, not the test outcome, is what catches it.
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

- **Honest Attribution Disclosure**: All `+4` net wins over the strict baseline (`scc_condensation_dag`, `regex_nfa_equiv`, `interval_dp_rollback`, `cron_dst_planner`) came from **Auto-Salvage** recovering valid, public-passing workspaces when the agent hit the turn cap without calling `finish()`. On top of `A_base + Auto-Salvage (10/16)`, multi-candidate selection + CEGIS added **`+0`** (0 reversals; `1` oracle miss on `exact_poly_gcd` where `B_analytical` passed hidden tests while `A_base` and `C_diverse` tied higher on generated spec tests). Notably, this 35B `IQ3_XXS` model on 16 GB VRAM solved `sliding_quantile_heap` (`A_base`), a task that previously failed `0/3` on 125B `Qwen 3.8 IQ3_S`, matching 125B `hard10` at `8/10 (80.0%)` while trailing on `unseen6` OOD (`2/6` vs. `4/6`).

---

## Contributing

**FLoTriS** is currently at `v0.2.0` (see [CHANGELOG.md](CHANGELOG.md)). Real-world benchmark reports, bug reports, and pull requests are welcome.

### Priority Areas
1. **Cross-Hardware & Quantization Reports**: Throughput, accuracy, and memory measurements on `UD-Q4_K_XL`, `IQ2_XS`, or single-GPU setups (`RTX 4090/5090`, `RTX PRO 6000`, `A100/H100/H200`).
2. **Non-Python Test Runners**: Python (`pytest`) and JavaScript/Node (`node --test`) are live-verified; live Go (`go test`) and Rust (`cargo test`) runs, plus `npm test` / Jest / Vitest wrappers and TypeScript repos, are wanted.
3. **Backend Compatibility**: Streaming, tool-call repair, and new `BackendCapabilities` families/profiles across vanilla `Niko1221/Strata`, `vLLM`, `SGLang`, and `llama-server`.
4. **Benchmark Reproductions & Edge Cases**: Reproducible `flotris-bench` logs and tricky Git PR failure cases.

### PR & Issue Guidelines
- **Core Invariants**: Changes must preserve (1) `0%` degradation on Stage 1 default `T=1`, (2) isolated `FLoTriS-APEX` execution (`0` source repo mutation, `0%` hidden-test leakage), and (3) Strict Pareto CEGIS (`0` regressions).
- **Tests Required**: Run `python -m pytest -q` before opening a PR and add unit tests for new routing or repair rules.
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
