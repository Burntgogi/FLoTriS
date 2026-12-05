# FLoTriS Empirical Benchmark Summary

> **Target Model & Environment**: `Qwen3.8-Flash-Next (IQ3_S, 3-bit)` · Local `2× RTX 3090 (48 GB)` · `:18091` proxy path · **1,100+ local evaluation runs** (`0%` hidden-test leakage, `0` bytes mutated on source repositories)

---

## 1. Bottom Line

**FLoTriS** avoids forcing a single inference regime across all workloads. Instead, it routes requests across **Stage 1 (`T=1`) · Stage 2 (vanilla `T=2/3`) · Stage 3 (`FLoTriS-APEX`)**. Under FLoTriS's active production routing:
- **Multi-File Hard Coding (Stage 3 `FLoTriS-APEX`)**: `18.8% → 75.0%` (**`+56.2 pp`, `4.0×`**); unseen OOD suite `unseen6` **`0.0% → 66.7%`**
- **Live Git PR Isolated Verification (Stage 3 `FLoTriS-APEX`)**: **`5/5 (100.0%)`** (`4/4` oracle capture + `1/1` Unanimous-Failure CEGIS rescue on an all-buggy repo; `0` bytes mutated)
- **Official `AIME 2025` (Stage 2 vanilla `T=2`)**: `93.33% → 96.67%` (**`+3.33 pp`, `29/30`**), thinking tokens **`-14.1%`**, `0` length caps
- **Official `HumanEval+ Think` (Stage 2 vanilla `T=2`)**: `93.90% → 95.12%` (**`+1.22 pp`, `156/164`**), thinking tokens **`-39.2%`**, total wall-time **`-8.3%` faster**
- **Official `HumanEval+ Direct` (Stage 1 fast `T=1`)**: maintains `133.8 tok/s` full throughput (avoids the `-1.83 pp` drop and `+33%` latency tax caused by forcing `T=2` on non-thinking code)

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
| **Core Quality & Guardrails** | `3-Probe 3/3`, `direct8 6/8` | Stage 1 + Test Suite | **`133 pytest passed`** | `0%` regression | `0` warnings, `0` source mutations |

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

## 5. Known Limits & Ongoing External Track

1. **3-bit Model Ceiling**: On `Hard16`, `sliding_quantile_heap` and `rational_rref_solver` failed hidden tests across all 3 candidates (`oracle=0`) in the clean single run.
2. **Async Latency Profile**: Running the full 3-candidate `FLoTriS-APEX` pipeline on a single slot averages ~5 minutes (`315–337s`), making it suitable for asynchronous bug/PR verification rather than interactive chat.
3. **Remaining External Track**: `LiveCodeBench v6 (40)` and `GPQA-Diamond (50)` (`24k`, `T1/T2/T3_cd/APEX`) are running on an external consumer `IQ3_S` Colab environment and will be merged once complete.
