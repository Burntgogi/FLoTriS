# FLoTriS — Upstream Reference Benchmark Plan & Status

> **Project**: **FLoTriS** — 3-Stage Loop-Shift Proxy for Qwen 3.8 Flash-Next & Independent **FLoTriS-APEX** Verification Engine (`Built by Serio`)
> **Reference Repositories**:
> - [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (consumer-GPU 125B MoE inference engine with native loop support)
> - [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (Strata loop adapter `ckpt_final.safetensors` & official 5-suite paired evaluation)
> - [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (Looped Qwen & `LoopCD-Hidden` research)

---

## 1. Completed vs. In-Progress Status

| Category | Benchmark Suite | Status | Measured Results (Local `2× RTX 3090`, `IQ3_S`, `:18091`) |
|---|---|---|---|
| **Multi-File Agent Coding** | `hard10` (10) + `unseen6` (6) = 16 tasks | **Completed** | Stock `T=1` **`3/16 (18.8%)`** → Stage 2 `T=2` **`9/16 (56.3%)`** → Stage 3 **FLoTriS-APEX** clean single run **`12/16 (75.0%, 4.0×)`**, oracle capture `100%`, reversals `0` |
| **Live Git PR Verification** | 5 generic Git repos (`flotris-apex`) | **Completed (`5/5`)** | `4/4 (100%)` oracle capture on clean-candidate repos + `1/1` **Unanimous-Failure Pareto CEGIS Rescue** on all-buggy repo (`20/23 → 23/23`, `+3`, `42.58s`) → **`5/5 (100%)`** hidden pass, `0` bytes mutated (`pytest 133 passed`) |
| **Direct Coding & Quality Guard** | `direct8` (8) + `3-Probe` (Korean / Math / Vision) | **Completed** | `direct8 6/8` (`0%` regression), `3-Probe 3/3` |
| **Official Phase 1 (`HumanEval+`)** | `HumanEval+ Direct` (`164`) + `HumanEval+ Think` (`164`) | **Completed (984 runs)** | **Direct (Stage 1 `T=1`)**: `T1 155/164 (94.51%, 131.3 t/s, 282.9s)` · `:18091` default `152/164 (92.68%, 133.8 t/s, 286.7s)` *(misapplied control: forced `T2 152/164`, `-1.83 pp`, `+33%` slower)*<br>**Think (Stage 2 `T=2`)**: `T1 154/164 (93.90%, 1,254.8 tok, 1,666.2s)` → **`T2 156/164 (95.12%, +3/-1, 763.0 tok [-39.2%], 1,527.4s [-8.3%], cap 0)`** *(complementarity control `T2_super 155/164`, union oracle `157/164 = 95.73%`)* |
| **Official Phase 2A (`AIME 2025`, `24k`)** | `AIME 2025` (`30`) | **Completed (90 runs)** | **Active route (Stage 2 vanilla `T=2`)**: `T1 28/30 (93.33%, 8,389.5 tok, 1,860.3s)` → **`T2 29/30 (96.67%, +2/-1, 7,207.2 tok [-14.1%], 2,377.2s, cap 0)`** *(misapplied control: global coding adapter `T2_super` drops to `26/30 = 86.67%`, `-10.0 pp vs T2` → validates math isolation)* |
| **Official Phase 2B (`24k` Gate-2 Remaining)** | `LiveCodeBench v6` (`40`), `GPQA-Diamond` (`50`) | **Running on Colab** | Consumer `IQ3_S` + vanilla `Niko1221/Strata` ([`03_colab_upstream_eval_apex.ipynb`](../colab/03_colab_upstream_eval_apex.ipynb)) measuring `T1 / T2 / T3_cd / APEX` |

---

## 2. Upstream Reference Baseline (`alesha-pro/Looped-Qwen3.8-Flash-Next`, FP8)

The reference repository evaluated 5 paired benchmarks on `Qwen/Qwen3.8-Flash-Next-FP8` (`Stock T=1` vs. `Looped T=2` + `T=3 LoopCD`):

| Benchmark | `24k` Gate-2 (`n`) | `64k` Full (`n`) | Upstream FP8 Result (`T=1 → T=2`) | FLoTriS Verification Goal |
|---|---:|---:|---|---|
| **HumanEval+ Direct** (no-think) | `164` | `164` | `84.15% → 79.88%` (`-4.27 pp` drop) | Verify Stage 1 `:18091` default `T=1` routing eliminates loop degradation and preserves full speed |
| **LiveCodeBench v6** | `40` | `175` | `57.5% → 77.5%` (`T=3+CD 82.5%`) @ `24k` | Separate Stage 2 `T=2` gain from Stage 3 **FLoTriS-APEX** net gain at 3-bit `IQ3_S` |
| **AIME 2025** | `30` | `30` | `80.0% → 90.0%` (`-23.5%` tok) @ `24k` | Verify thinking-token compression & accuracy gain persist under 3-bit `IQ3_S` *(Verified: `93.3% → 96.7%`)* |
| **GPQA-Diamond** | `50` | `198` | `90.0% → 94.0%` (`-35.6%` tok) @ `24k` | Verify non-coding scientific reasoning generalization under `T=2` / `T=3+LoopCD` |
| **HumanEval+ Think** | — | `164` | `82.32% → 82.93%` (`-3.2%` tok) | Verify zero regression & token efficiency *(Verified: `93.9% → 95.1%`, `-39.2%` tok, `-8.3%` time)* |

---

## 3. Experimental Arms & Protocol

### Arms (Same Server · Same Seed · Same Sampler)
- **Arm 0 (`Stock T=1`)**: `loop_passes=1, super_scale=0.0` (baseline)
- **Arm 1 (`Stage 1 Proxy Default`)**: `:18091` default request (verifies `T=1` auto-routing on non-tool / direct code)
- **Arm 2 (`Stage 2 Delegated T=2` / `T=3+CD`)**: `X-FN-Loop-Delegate: 1` (`loop_passes=2`, plus `T=3 + loop_cd_omega=0.15` comparison)
- **Arm 3 (`Stage 3 APEX`)**: Coding suites (`LiveCodeBench v6`, `HumanEval+`, Git repos) with 3-candidate + independent counterexample pytest + Strict Pareto CEGIS (hidden test suites never exposed)

### Fairness & Safety Rules
1. **Zero Data Leakage**: Final grading uses only the official public harnesses (`evalplus`, `LiveCodeBench`, `AIME`, `GPQA`). APEX test generators see only problem statements and public examples.
2. **Operational Guardrails**: Verify `3-Probe 3/3`, memory headroom, and `0` bytes mutated on source repositories before and after runs.
3. **Full Metric Reporting**: Always report paired wins/losses (`+win / -loss`), token reduction (`%`), total wall-time, oracle capture rate, and reversals.

---

## 4. Dual-Track Execution (Consistent Consumer `IQ3_S` Comparison)

| Track | Hardware / Runtime | Assigned Suites | Key Setup |
|---|---|---|---|
| **Track A (Completed)** | **Local `2× RTX 3090`** (`IQ3_S`, `:18091`) | Phase 1 `HumanEval+ Direct/Think (164×2)` + Phase 2A `AIME 2025 (30)` + `Hard16` + 5-Repo Git PR | Production `:18091` proxy path |
| **Track B (Colab)** | **Google Colab Pro+** (`RTX PRO 6000 G4 96GB` / `A100 80GB` / `H100` / `H200`) | Phase 2B (`LiveCodeBench v6 40`, `GPQA-Diamond 50`) & optional Phase 3 (`64k` 731 items) | [`colab/03_colab_upstream_eval_apex.ipynb`](../colab/03_colab_upstream_eval_apex.ipynb) — **consumer `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF (IQ3_S)`** + vanilla `Niko1221/Strata` |
