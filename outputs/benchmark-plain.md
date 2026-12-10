# FLoTriS Empirical Benchmark Summary

> **Target Model & Environment**: `Qwen3.8-Flash-Next (IQ3_S, 3-bit)` · Local `2× RTX 3090 (48 GB)` · `:18091` proxy path · **1,100+ local evaluation runs** (`0%` hidden-test leakage, `0` bytes mutated on source repositories) · Phase C model-agnostic run on `Qwen4-35B-A3B` in §6 · Version `v0.2.0-beta.1`

> **Status labels (v0.2.0-beta.1)**: Sections 1–5 (Qwen 3.8 Flash-Next `Hard16 12/16`, `AIME 2025 29/30`, `HumanEval+ Think 95.12%`, Git PR `5/5`) are **Historical**: they were measured on earlier commits and their raw logs are not bundled in this repository. §6 (Phase C / C-2) is backed by the bundled JSON artifacts. Multi-candidate selection + CEGIS on top of a single anchor is **Experimental**: it added `+0` net on both Phase C Run 2 and Phase C-2.

---

## 1. Bottom Line *(Historical unless marked Phase C)*

**FLoTriS** avoids forcing a single inference regime across all workloads. Instead, it routes requests across **Stage 1 (`T=1`) · Stage 2 (vanilla `T=2/3`) · Stage 3 (`FLoTriS-APEX`)**. Under FLoTriS's active production routing:
- **Multi-File Hard Coding (Stage 3 `FLoTriS-APEX`)**: `18.8% → 75.0%` (**`+56.2 pp`, `4.0×`**); unseen OOD suite `unseen6` **`0.0% → 66.7%`**
- **Live Git PR Isolated Verification (Stage 3 `FLoTriS-APEX`)**: **`5/5 (100.0%)`** (`4/4` oracle capture + `1/1` Unanimous-Failure CEGIS rescue on an all-buggy repo; `0` bytes mutated)
- **Official `AIME 2025` (Stage 2 vanilla `T=2`)**: `93.33% → 96.67%` (**`+3.33 pp`, `29/30`**), thinking tokens **`-14.1%`**, `0` length caps
- **Official `HumanEval+ Think` (Stage 2 vanilla `T=2`)**: `93.90% → 95.12%` (**`+1.22 pp`, `156/164`**), thinking tokens **`-39.2%`**, total wall-time **`-8.3%` faster**
- **Official `HumanEval+ Direct` (Stage 1 fast `T=1`)**: maintains `133.8 tok/s` full throughput (avoids the `-1.83 pp` drop and `+33%` latency tax caused by forcing `T=2` on non-thinking code)
- **Phase C multi-language 10-repo PR (`Qwen4-35B-A3B`, non-looped backend)**: Run 1 (fixture candidates) anchor `1/10` → pool oracle `6/10` → **`FLoTriS-APEX 10/10`**; Run 2 (model-generated candidates) anchor `10/10` → APEX `10/10` (`+0` net, `0` reversals)

---

## 2. FLoTriS Production Routing Performance Summary

> Measured on each benchmark's **actual FLoTriS production route** compared against the unmodified `Stock T=1` baseline.

| Benchmark (`n`) | Baseline (`Stock T=1`) | FLoTriS Active Stage | FLoTriS Result | Change vs. Baseline | Efficiency & Safety |
| --- | ---: | --- | ---: | --- | --- |
| **Multi-File Hard Coding** (`16`) | `3/16` (`18.8%`) | **Stage 3 `FLoTriS-APEX`** | **`12/16` (`75.0%`)** | **`+56.2 pp` (`4.0×`)** | Oracle `12/12 (100%)`, `0` reversals |
| ↳ `hard10` (`10`) | `3/10` (`30.0%`) | **Stage 3 `FLoTriS-APEX`** | **`8/10` (`80.0%`)** | **`+50.0 pp` (`2.67×`)** | CEGIS self-repair verified on 2 tasks |
| ↳ `unseen6` OOD (`6`) | `0/6` (`0.0%`) | **Stage 3 `FLoTriS-APEX`** | **`4/6` (`66.7%`)** | **`+66.7 pp`** (`0 → 4`) | Out-of-distribution generalization |
| **Live Git PR Verification** (`5`) | Cand. ceiling `4/5` (`80.0%`) | **Stage 3 `FLoTriS-APEX`** | **`5/5` (`100.0%`)** | **`+20.0 pp`** (all-buggy rescue) | `0` bytes mutated `5/5`, `20/23 → 23/23` |
| **Official AIME 2025** (`30 @ 24k`) | `28/30` (`93.33%`) | **Stage 2 Vanilla `T=2`** | **`29/30` (`96.67%`)** | **`+3.33 pp` (`+2/-1`)** | Thinking tokens **`-14.1%`**, `0` caps |
| **Official HumanEval+ Think** (`164`) | `154/164` (`93.90%`) | **Stage 2 Vanilla `T=2`** | **`156/164` (`95.12%`)** | **`+1.22 pp` (`+3/-1`)** | Tokens **`-39.2%`**, wall-time **`-8.3%`**, caps `1→0` |
| **Official HumanEval+ Direct** (`164`) | `155/164` (`94.51%`) | **Stage 1 Fast `T=1`** (`:18091`) | `152/164` (`92.68%`)* | **Maintains `133.8 tok/s`** | `286.7s` (parity with `282.9s` baseline) |
| **Core Quality & Guardrails** | `3-Probe 3/3`, `direct8 6/8` | Stage 1 + Test Suite | **`533 pytest passed`** (`v0.2.0-beta.1` dev; `439 passed, 9 skipped` clean Py 3.11; `362` at `v0.2.0`, `130` at `v0.1.0-beta.1`) | `0%` regression | `0` source mutations |

> \* For `HumanEval+ Direct`, live replay confirmed the 3-item difference (`HumanEval/22` 5/5 byte-identical across direct `:18081` and `:18091`; `HumanEval/116` varying `1024 / 379 tok` even on direct `:18081` back-to-back calls) stems from `--spec 4` speculative decoding / FP16 borderline nondeterminism, not the proxy.

---

## 3. Misapplied Ablation Controls — Why 3-Stage Separation Is Required

> The rows below are **NOT FLoTriS production routes**. They are deliberate ablation controls showing what degrades when a single setting is forced globally across mismatched domains.

| Misapplied Control *(Not a FLoTriS Route)* | Benchmark | FLoTriS Active Route | Control Result | Degradation | FLoTriS Isolation Policy |
| --- | --- | ---: | ---: | --- | --- |
| **Forcing `T=2` on non-thinking code** | `HumanEval+ Direct` (`164`) | Stage 1 `T=1` (`94.51%`, `282.9s`) | `152/164` (`92.68%`, `375.8s`) | **`-1.83 pp` (`+2/-5`) · `+33%` slower** | Keep chat & non-thinking on **Stage 1 `T=1`** |
| **Applying `4.0 MB` coding adapter (`T2_super`) globally to Math** | `AIME 2025` (`30 @ 24k`) | Stage 2 vanilla `T=2` (`96.67%`) | `26/30` (`86.67%`) | **`-10.0 pp vs T2`** (`-6.67 pp vs T1`) | Keep `super_scale` disabled on math/general (`--omit-super-scale`) |
| **Running `T2_super` standalone on coding** | `HumanEval+ Think` (`164`) / `Hard16` | Stage 2 `T=2` (`95.12%`) / Stage 3 `APEX` (`75.0%`) | `155/164` (`94.51%`) / `8/16` (`50.0%`) | Slightly behind vanilla `T=2` alone *(yet union oracle `T2∪Super` hits `157/164 = 95.73%`)* | Isolate strictly as **Stage 3 `FLoTriS-APEX` diversity candidate `B_super`** (auto-rejected if counterexamples fail; `0` reversals) |

---

## 4. Four Empirical Design Laws

1. **Never force loops on non-thinking direct coding**: Forcing `T=2` on `HumanEval+ Direct` drops accuracy by `-1.83 pp` and adds `+33%` wall-time. Stage 1 `T=1` preserves full `123–134 tok/s` responsiveness.
2. **Vanilla `T=2` improves both accuracy and efficiency on reasoning workloads**: Across both `HumanEval+ Think` (`93.90% → 95.12%`, `-39.2%` tokens, `-8.3%` total wall-time) and `AIME 2025` (`93.33% → 96.67%`, `-14.1%` tokens, `0` caps), native looping consistently outperforms `T=1` even at 3-bit `IQ3_S`.
3. **Domain-specialized small adapters (`4.0 MB T2_super`) must stay isolated inside verification**: `T2_super` adds valuable coding complementarity (`HumanEval/124` recovery → `157/164` union oracle; distinct multi-file solutions), but causes `-10.0 pp` degradation vs. `T2` on pure math (`AIME 2025`). Using it exclusively as candidate `B_super` behind `FLoTriS-APEX`'s counterexample gate captures the upside with `0` domain regressions.
4. **Stage 3 `FLoTriS-APEX` breaks through single-pass ceilings on complex multi-file bugs and PRs**: Combining 3 candidates, Auto-Salvage, zero-leakage independent counterexample tests, Differential Tie-Breaker, and Strict Pareto CEGIS (including Unanimous-Failure Rescue) raises `Hard16` from `18.8% → 75.0%` (`4.0×`) and solves `5/5 (100%)` realistic Git PR scenarios with `100%` oracle capture and `0` reversals.

---

## 5. External Colab G4 Track (Phase 2B Closed — `IQ3_S`, Vanilla `Niko1221/Strata`, `24k` Cap)

> Evaluated separately on Google Colab G4 (`RTX PRO 6000`, 96 GB VRAM) using vanilla `Niko1221/Strata` and consumer `IQ3_S`. Kept distinct from the local `2× RTX 3090` (`:18091`) results above. `GPQA-Diamond` remains **unmeasured** due to Hugging Face gated access. Local `Hard16` (16 tasks) and `5-repo Git PR` (5 repos) metrics apply specifically to those benchmark sets.

### 5A. `LiveCodeBench v6` — `stratified40` (Clean Re-Verification, Commit `0b81302`)
- **Protocol**: 40 items stratified by `(platform, difficulty)` (`seed=42`) from unused `test6.jsonl` rows (`orig_i >= 44`, `0` overlap with `head40`; AtCoder `4/5/12` + LeetCode `5/8/6`), exact-string + float-tol (`1e-6`) stdin grader, `0` infra errors, `0` `E2BIG`, `0` length caps.

| Arm | Pass Config | Recorded Score (`n=40`, exact-string) | Special-Judge Re-Grade (`n=40`) | Mean Tokens (`vs T1`) | Mean `tok/s` | Model Call Time | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `T1` | `lp=2` (req `T=1`) | **`34/40 (85.0%)`** | **`36/40 (90.0%)`** | `10,027.6` (`401,105` total) | `153.5` | `2,612.2s` | LeetCode `19/19 (100%)` |
| `T2` | `lp=2` (req `T=2`) | `33/40 (82.5%)` | `35/40 (87.5%)` | `7,679.5` (`-23.4%`) | `91.6` | `3,354.0s` | `T1→T2: +0/-1` (`arc194_d`) |
| `C_div` (`temp=0.65`) | `lp=2` (req `T=2`) | `31/40 (77.5%)` | `33/40 (82.5%)` | `8,032.1` (`-19.9%`) | `91.5` | `3,511.1s` | Diversity candidate |
| `T3_cd` (`req ω=0.15`)* | `lp=3` (req `T=3`) | `32/40 (80.0%)` | `34/40 (85.0%)` | `8,291.0` (`-17.3%`) | `68.3` | `4,858.6s` | `T1→T3_cd: +0/-2` |
| **`FLoTriS-APEX`** | `lp=2` (reuses A/B/C) | **`34/40 (85.0%)`** | **`36/40 (90.0%)`** (also `36/40` with anti-hardcoding gate) | `259.4` add'l (`10,376` add'l / **`970,480` E2E**) | `91.5` | `113.4s` add'l (**`11,837.1s` E2E**) | **`34/34 (100%)` pool oracle · `+1/-0` vs `T2` (`arc194_d`) · `+3/-0` vs `C_div` · tied `T1`** |

- **Special-Judge Disclosure**: Two of the 6 common `atcoder/hard` failures (`arc191_c`, `abc396_e`) accept multiple valid outputs and were false negatives under exact-string grading (`34/40` is the reproducible score under that grader). **`arc191_c` is NOT a CEGIS win**: original `T2` already output the valid `(N+1, N²)` formula, and `A_base_cegis` hardcoded the public examples.
- **Offline Special-Judge Re-Grade** ([`stratified40_special_judge_regrade.json`](stratified40_special_judge_regrade.json)): Only `abc396_e` (43 tests) and `arc191_c` (2 tests) are re-executed with a problem-specific checker (all public + private tests, `6.0s`/test, no early stop); the other 38 verdicts are kept. The checker accepts all official outputs (`43/43`, `2/2`); manifest item-id hash verified; original JSONL unmodified; no LLM calls. Every arm gains exactly `+2`: `T1 34→36 [90.0%]`, `T2 33→35 [87.5%]`, `T3_cd 32→34 [85.0%]`, `C_div 31→33 [82.5%]`, `APEX 34→36 [90.0%]`, so APEX still ties `T1`. The `v0.2.0` anti-hardcoding gate flags `arc191_c`'s `A_base_cegis` as a `lookup_table` (`rejected_hardcoding_overfit`); with the gate, APEX keeps anchor `A_base` (`public_tie_retained_anchor`), which also passes the checker, so APEX stays `36/40`. With only 2 dataset tests, the hardcoded patch also passes the checker; the static gate, not the tests, is what catches it.
- **Cost & Scope Disclosure**: `113.4s / 10,376 tok` is incremental APEX overhead on cached candidates; full end-to-end cost with all 3 candidate generations is **`11,837.1s / 970,480 tok`** vs. `T1`'s `2,612.2s / 401,105 tok`. For `T3_cd`, `omega=0.15` was requested while engine load logs displayed default `0.000` without per-request kernel confirmation.

### 5B. `LiveCodeBench v6` — `head40` Original (`test6.jsonl` rows `0..39`, Pre-Fix Archive)

| Arm | Recorded Score (`n=40`) | Mean Tokens | Model Call Time | Validity |
| --- | ---: | ---: | ---: | --- |
| `T1` | `37/40 (92.5%)` | `9,850.7` | `2,686.8s` | Clean (`0` infra errors, `0` caps) |
| `T2` | `37/40 (92.5%)` | `8,310.4` (`-15.6%`) | `4,801.2s` | Clean (`0` infra errors, `0` caps) |
| `T3_cd` | `32/40 (80.0%)` | `5,658.7` | `3,351.8s` | **Invalidated**: includes `5` `E2BIG` infra errors & mid-run resume contamination |
| `apex` | `30/40 (75.0%)` | `4,865.3` | `2,185.8s` | **Invalidated**: includes `10` `E2BIG` infra errors & v1 resume contamination |

### 5C. Colab G4 `AIME 2025` (`n=30 @ 24k`, `IQ3_S`, Vanilla `Niko1221/Strata`)

| Arm | Score (`n=30`) | Mean Tokens (`vs T1`) | Mean `tok/s` | Model Call Time | Length Cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T1` | `28/30 (93.33%)` | `10,486.3` | `145.1` | `2,167.4s` | `0` |
| `T2` | `26/30 (86.67%)` | `8,788.6` (`-16.2%`) | `70.6` | `3,734.0s` | `0` |
| `T3_cd` (`req ω=0.15`) | `28/30 (93.33%)` | `8,927.1` (`-14.9%`) | `71.4` | `3,752.4s` | `0` |

---

## 6. Phase C · Model-Agnostic & Multi-Language 10-Repo Live Verification (`v0.2.0`)

> **Environment**: `Qwen4-35B-A3B UD-Q8_K_XL` · `Strata 0.1.77 · DFlash2 · no --loop-adapter` · `2× RTX 3090` · commit `87c0c74` · `backend_family: qwen4_moe`. **Raw artifact**: [`qwen4_35b_multilang_pr_eval.json`](qwen4_35b_multilang_pr_eval.json). **Suite**: 10 compact repos (5 Python `pytest` + 5 JavaScript ESM `node --test`), hidden tests withheld, `bench_multilang_pr --mode live`. This is a non-looped MoE backend, so it tests `BackendCapabilities` and the `LanguageAdapter` layer, not Stage 2 looping.

| Run | Candidates | Anchor (hidden) | Pool Oracle (hidden) | **`FLoTriS-APEX` (hidden)** | Reversals | Repo Unmodified | Errors | Wall-Time | LLM Calls / Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1** · verify fixture candidates | Pre-written A/B/C patches (incl. deliberately defective ones) | `1/10 (10%)` | `6/10 (60%)` | **`10/10 (100%)`** | `0` | `10/10` | `0` | `246.55s` (`24.7s/repo`) | `30` / `92,733` |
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

- **Run 1**: 4/4 repos where every candidate failed hidden tests were rescued by Unanimous-Failure Pareto CEGIS (`py_ledger_cegis +3`, `py_antihack_trap +7`, `js_invoice_cegis +11`, `js_antihack_trap +3` after the `8 vs 9` differential tie-break). The `py_semver_range` repair failed public tests and was rejected (`rejected_public_failed`). Net: `+90 pp` vs. anchor, `+40 pp` vs. pool oracle.
- **Run 2**: `A_anchor` kept on 9/10 repos; one Pareto CEGIS promotion (`js_invoice_cegis`, `37 → 38`, `+1`); differential tie-breaker fired on 8 repos with `0` reversals.
- **Honest disclosures**:
  1. 8-bit `Qwen4-35B-A3B` already solves these 10 compact repos `10/10` on its own, so Run 2's **net gain is `+0`**. Run 2 shows zero-regression safety and protocol compatibility on a non-looped backend; the recovery gain is shown only in Run 1, where fixtures supply defective candidates.
  2. Live mode does not run the offline leakage audit (`zero_leakage` counter `0` = not measured), and the offline reward-hacking trap/control pair (`anti_hardcoding_traps`) runs only in `--mode offline_deterministic`. The anti-hardcoding gate was on in both runs and rejected none of the accepted live repairs, all of which passed hidden tests.
  3. `0` repo-level errors in either run (`30` + `63` LLM calls, all returning completions, i.e. no `loop_passes` HTTP 400). One call per run was truncated at the token limit (`truncated_calls: 1`).
  4. Live execution is verified on Python + JavaScript/Node only. Go/Rust adapters have unit-tested splitters/classifiers and fail-closed toolchain checks, but have not been verified in a live run.

### 6B. Phase C-2 · 16 GB Consumer GPU `Hard16` Multi-File Eval (`Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, Commit `df02dff`)

> **Environment**: `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` (3-bit XXS) · `Strata 0.1.77 · DFlash2 · no --loop-adapter` · `RTX 3070 Ti 8 GB + RTX 3070 8 GB` (`16 GB VRAM`) · **Raw artifact**: [`qwen4_35b_iq3xxs_hard16_eval.json`](qwen4_35b_iq3xxs_hard16_eval.json).

| Configuration | `Hard16` (16) | `hard10` (10) | `unseen6` OOD (6) | Notes |
| --- | ---: | ---: | ---: | --- |
| `A_base` strict solo *(no Auto-Salvage)* | `6/16 (37.5%)` | `4/10 (40.0%)` | `2/6 (33.3%)` | Strict submitted-only baseline |
| `C_diverse` strict solo *(no Auto-Salvage)* | `5/16 (31.2%)` | `5/10 (50.0%)` | `0/6 (0.0%)` | `temp=0.65` branch |
| `B_analytical` + Auto-Salvage | `7/16 (43.8%)` | `6/10 (60.0%)` | `1/6 (16.7%)` | `temp=0.35` branch |
| `A_base` + Auto-Salvage | `10/16 (62.5%)` | `8/10 (80.0%)` | `2/6 (33.3%)` | `+4` rescued from turn-cap unsubmitted workspaces |
| **Stage 3 `FLoTriS-APEX` Final** | **`10/16 (62.5%)`** | **`8/10 (80.0%)`** | **`2/6 (33.3%)`** | **`+25.0 pp` (`1.67×`) vs. strict · `hard10 2.0×` · `0` reversals · `10/11 (90.9%)` oracle · `260.9s` mean** |

- **Attribution**: All `+4` gains (`scc_condensation_dag`, `regex_nfa_equiv`, `interval_dp_rollback`, `cron_dst_planner`) came from Auto-Salvage. Over `A_base + Auto-Salvage`, 3-candidate selection + CEGIS added `+0` (`0` reversals; `1` oracle miss on `exact_poly_gcd`). **Correction (v0.2.0-beta.1)**: on `exact_poly_gcd` all three candidates tied at `20/20` on the valid spec tests; because of a `tied[:2]` bug the differential tie-break only scored `A_base` and `C_diverse` (`+6` each), so `B_analytical`, the only candidate that passes the hidden tests, was excluded from the comparison. The bug is fixed in `0.2.0-beta.1` (all tied candidates are now scored on the merged differential tests); the C-2 numbers above are the unmodified pre-fix run and were not re-measured. Notably solved `sliding_quantile_heap` (`0/3` on 125B `Qwen 3.8 IQ3_S`).

---

## 7. Known Limits & Phase 2 Closure

1. **3-bit Model Ceiling**: On `Hard16`, `sliding_quantile_heap` and `rational_rref_solver` failed hidden tests across all 3 candidates (`oracle=0`) in the clean single run.
2. **Where Stage 3 `FLoTriS-APEX` Pays Off**: On multi-file repo engineering (`Hard16`: `18.8% → 75.0%`) and Git PRs (`5/5`), multi-candidate verification + CEGIS yields large gains. On 1-shot competitive coding (`LiveCodeBench v6 stratified40`), where `T1` already saturates with `0` length caps, `FLoTriS-APEX` recovers candidate misses (`+1` vs `T2`, `0` reversals) but ties `T1` (`34/40` exact-string, `36/40` special-judge) at `~4.5×` total call time. On the Phase C 10-repo suite with a stronger 8-bit model, APEX adds `+0` when the anchor already passes everything (Run 2).
3. **Phase 2 Closed (`GPQA-Diamond` Deferred)**: Phase 2 evaluation is formally closed with all audit disclosures recorded above. `GPQA-Diamond` remains unmeasured pending gated dataset access.
4. **Language Scope (`v0.2.0-beta.1`)**: Live multi-language verification covers Python and JavaScript/Node only; Go/Rust adapters are unit-tested but not verified in a live run.
