# FLoTriS — 참고 루프 저장소 벤치마크 기반 성능 점검 계획서

> **프로젝트**: **FLoTriS** — Qwen 3.8 Flash-Next 3단 루프 변속 프록시 & 자체 설계 **FLoTriS-APEX** 검증 엔진 (`Built by Serio`)
> **기준 참고 저장소**:
> - [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (소비자 GPU 125B MoE 추론 엔진 원본 및 네이티브 루프 지원)
> - [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (Strata 루프 어댑터 `ckpt_final.safetensors` 및 공식 5종 페어드 평가)
> - [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (Looped Qwen 및 `LoopCD-Hidden` 연구)

---

## 1. 현재 수행 완료 vs 진행 중 현황

| 구분 | 벤치마크 세트 | 수행 여부 | 현재 실측 결과 (로컬 `2× RTX 3090`, `IQ3_S`, `:18091`) |
|---|---|---|---|
| **자체 멀티파일 에이전트 코딩** | `hard10` (10) + `unseen6` (6) = 16과제 | **완료** | Stock `T=1` **`3/16 (18.8%)`** → 2단 위임 `T=2` **`9/16 (56.3%)`** → 3단 **FLoTriS-APEX** 단일실행 **`12/16 (75.0%, 4.0×)`**, 오라클 포획 `100%`, 역전 `0` |
| **Phase C · 모델 비의존 & 다언어 PR** (`v0.2.0`) | 소형 저장소 10개: Python `pytest` 5개 + JavaScript ESM `node --test` 5개 (`bench_multilang_pr --mode live`) | **완료** | **`Qwen4-35B-A3B UD-Q8_K_XL`, `Strata 0.1.77 · DFlash2 · --loop-adapter 없음`, `2× RTX 3090`, 커밋 `87c0c74`, `backend_family: qwen4_moe`** ([`qwen4_35b_multilang_pr_eval.json`](../outputs/qwen4_35b_multilang_pr_eval.json)):<br>• **Run 1 (결함 후보 포함 고정 후보)**: 앵커 `1/10` → 후보군 오라클 `6/10` → **`FLoTriS-APEX 10/10`** (`matched_expected_choice 10/10`, 역전 `0`, 원본 무수정 `10/10`, 오류 `0`; 전원 버그 저장소 4/4를 Unanimous-Failure Pareto CEGIS `+3/+7/+11/+3`로 구제; `py_semver_range` 수리안 `rejected_public_failed` 거부; `246.55s`, 호출 `30`회, `92,733` tok).<br>• **Run 2 (`--generate-candidates`, 전체 E2E)**: 앵커 **`10/10`** → **`FLoTriS-APEX 10/10`** (Differential 8회 작동 중 역전 `0`, `js_invoice_cegis` CEGIS `+1` 승격 1건; `378.83s`, 호출 `63`회, `144,053` tok). **순증 `+0`**: 8비트 모델이 이 세트를 이미 포화하므로 Run 2는 무회귀·프로토콜 호환성만 보여 준다.<br>• 라이브 모드는 오프라인 누수 감사와 오프라인 하드코딩 트랩·대조를 실행하지 않음; 실행마다 `truncated_calls: 1`. Go/Rust 어댑터: 단위 테스트·fail-closed 점검 완료, 라이브 미검증. |
| **자체 직접 코딩·회귀 가드** | `direct8` (8) + `3-Probe` (한국어·수학·비전) | **완료** | `direct8 6/8` (회귀 `0%`), `3-Probe 3/3` |
| **실전 Git PR 격리 검증** | 5종 범용 Git 저장소 (`flotris-apex`) | **완료 (`5/5`)** | 클린 후보 존재 4개 저장소 `4/4 (100%)` 오라클 포획 + 전원 버그 5번째 저장소 **Unanimous-Failure Pareto CEGIS Rescue** 자가 치유(`20/23 → 23/23`, `+3`, `42.58s`)로 최종 **`5/5 (100%)` 히든 통과**, 원본 무수정 `5/5` (`pytest 133 passed`) |
| **공식 Phase 1 (`HumanEval+` 2종)** | `HumanEval+ Direct` (`164`) + `HumanEval+ Think` (`164`) | **완료 (984회)** | **Direct (1단 `T=1`)**: `T1 155/164 (94.51%, 131.3 t/s, 282.9s)` · `:18091` 기본 `152/164 (92.68%, 133.8 t/s, 286.7s)` *(오적용 대조: 강제 `T2 152/164`, `-1.83 pp`, `+33%` 지연)*<br>**Think (2단 `T=2`)**: `T1 154/164 (93.90%, 1,254.8 tok, 1,666.2s)` → **`T2 156/164 (95.12%, +3/-1, 763.0 tok [-39.2%], 1,527.4s [-8.3%], cap 0)`** *(보조 대조 `T2_super 155/164`, 합집합 오라클 `157/164 = 95.73%`)* |
| **공식 Phase 2A (`AIME 2025`, `24k`)** | `AIME 2025` (`30`) | **완료 (90회)** | **정상 경로 (2단 순정 `T=2`)**: `T1 28/30 (93.33%, 8,389.5 tok, 1,860.3s)` → **`T2 29/30 (96.67%, +2/-1, 7,207.2 tok [-14.1%], 2,377.2s, cap 0)`** *(오적용 대조: 코딩 어댑터 `T2_super` 전역 적용 시 `26/30 = 86.67%`, `-10.0 pp vs T2` → 수학 비활성화 실증)* |
| **공식 Phase 2B (`24k` Gate-2 Colab G4)** | `LiveCodeBench v6` (`head40` + `stratified40`), Colab `AIME 2025` (`30`), `GPQA-Diamond` (`50`) | **종료 (`GPQA` 보류)** | **Colab G4 `RTX PRO 6000` (`IQ3_S`, 순정 `Niko1221/Strata`)** *(로컬 `2× RTX 3090`과 환경 분리)*:<br>• **`LCB v6 stratified40`** (커밋 `0b81302`, `seed=42`, `orig_i >= 44`, `head40` 교집합 `0`, 인프라·`E2BIG`·cap `0`): `T1 34/40 (85.0%, 2,612.2s, 401k tok)` · `T2 33/40 (82.5%, -23.4% tok)` · `C_div 31/40 (77.5%)` · `T3_cd 32/40 (80.0%, 요청 ω=0.15)` · **`APEX 34/40 (85.0%, 후보군 오라클 34/34, T2 대비 +1/-0 [arc194_d], T1 동률; 추가 113.4s/10.4k tok, 3후보 합산 11,837.1s/970.5k tok)`**. *(공시: `arc191_c`·`abc396_e`는 복수 정답 문자열 오채점이며, `arc191_c`는 CEGIS 성공으로 집계하지 않음.)*<br>• **오프라인 특수 채점기 재채점** ([`stratified40_special_judge_regrade.json`](../outputs/stratified40_special_judge_regrade.json); 해당 2문항만 문제별 체커로 공개·비공개 테스트 전체 재실행, 체커는 공식 출력 `43/43`·`2/2` 모두 수용, 매니페스트 해시 일치, LLM 호출 없음): `T1 34→36/40 (90.0%)` · `T2 33→35/40 (87.5%)` · `T3_cd 32→34/40 (85.0%)` · `C_div 31→33/40 (82.5%)` · **`APEX 34→36/40 (90.0%)`** (APEX는 여전히 `T1`과 동률). `arc191_c`에서 승격된 `A_base_cegis`는 `v0.2.0` 하드코딩 방지 게이트가 `lookup_table`(`rejected_hardcoding_overfit`)로 탐지하며, 게이트 적용 시 APEX는 앵커 `A_base`를 유지하고 이 역시 통과하므로 `36/40` 유지.<br>• **`LCB v6 head40` (수정 전 아카이브)**: `T1 37/40`, `T2 37/40` 정상; `T3_cd 32/40` (`E2BIG 5건`) · `apex 30/40` (`E2BIG 10건`)은 인프라 오류 포함 무효.<br>• **Colab `AIME 2025` (`30 @ 24k`)**: `T1 28/30 (93.3%)`, `T2 26/30 (86.7%, -16.2% tok)`, `T3_cd 28/30 (93.3%, -14.9% tok)`.<br>• **`GPQA-Diamond`**: HF 게이트 접근 제한으로 미평가(보류). |

---

## 2. 참고 저장소 공식 기준선 (`alesha-pro/Looped-Qwen3.8-Flash-Next`, FP8)

참고 저장소는 `Qwen/Qwen3.8-Flash-Next-FP8`에서 다음 5종을 `Stock T=1` vs `Looped T=2` (`+ T=3 LoopCD`)로 페어드 평가했다:

| 벤치마크 | `24k` Gate-2 (`n`) | `64k` Full (`n`) | 참고 저장소 FP8 결과 (`T=1 → T=2`) | 우리 구조의 핵심 검증 포인트 |
|---|---:|---:|---|---|
| **HumanEval+ Direct** (no-think) | `164` | `164` | `84.15% → 79.88%` (`-4.27 pp` 하락) | `:18091` 프록시 기본 `T=1` 라우팅으로 **하락 `0.0 pp` 복원 + MTP 49K `+2.5%` 속도** 입증 |
| **LiveCodeBench v6** | `40` | `175` | `57.5% → 77.5%` (`T=3+CD 82.5%`) @ `24k` | `IQ3_S`에서 `T=2` 단독 상승폭과 **APEX(3후보+반례+CEGIS) 추가 순증폭** 분리 계측 |
| **AIME 2025** | `30` | `30` | `80.0% → 90.0%` (`-23.5%` tok) @ `24k` | 3비트 양자화에서도 루프의 사고 토큰 압축·정답률 상승이 유지되는지 검증 |
| **GPQA-Diamond** | `50` | `198` | `90.0% → 94.0%` (`-35.6%` tok) @ `24k` | 비코딩 과학 추론에서 `T=2` / `T=3+LoopCD` 일반화 확인 |
| **HumanEval+ Think** | — | `164` | `82.32% → 82.93%` (`-3.2%` tok) | 단일 함수 사고 코딩에서의 무회귀·토큰 효율 확인 |

---

## 3. 단계별 실행 계획 (로컬 `2× RTX 3090`, `IQ3_S` + `:18091`)

### 비교군 (4 Arms, 동일 서버·동일 시드·동일 샘플러)
- **Arm 0 (`Stock T=1`)**: `loop_passes=1, super_scale=0.0` (원본 기준선)
- **Arm 1 (`1-Stage Proxy Default`)**: `:18091` 기본 요청 (비도구/Direct는 `T=1` 자동 라우팅 확인)
- **Arm 2 (`1-Stage Delegated T=2` / `T=3+CD`)**: `X-FN-Loop-Delegate: 1` (`loop_passes=2`, `T=3 + loop_cd_omega=0.15` 별도 비교)
- **Arm 3 (`2-Stage APEX`)**: 코딩 벤치마크(`LiveCodeBench v6`, `HumanEval+`)에 한해 `3후보(A_base, B_super, C_diverse)` + 독립 반례 pytest + Pareto CEGIS 적용 (숨은 채점 테스트 비노출)

### Tier 1 — 최우선 핵심 점검 (약 25~40분, 최단 검증)
1. **`HumanEval+ Direct` (`n=164`, `enable_thinking=False`, `max_tokens=1024`)**
   - 비교: `Arm 0 (T=1)` vs `Arm 1 (:18091 기본)` vs `강제 T=2`
   - **통과 기준**: `Arm 1`이 강제 `T=2`의 `-3~4 pp` 열화를 **완전 차단**하고 `Arm 0` 대비 `≥ -0.5 pp` + 처리량 `≥ 1.02×` 유지.
2. **`LiveCodeBench v6 Gate-2` (`n=40`, `24k` cap, `enable_thinking=True`)**
   - 비교: `Arm 0 (T=1)` vs `Arm 2 (T=2)` vs `Arm 2b (T=3 + LoopCD ω=0.15)` vs `Arm 3 (APEX)`
   - **통과 기준**:
     - `Arm 2 (T=2)`가 `Arm 0` 대비 `+10 pp` 이상 상승 + 사고 토큰 `-15%` 이상 절감
     - `Arm 3 (APEX)`가 `Arm 2 (T=2)` 단독 대비 추가 순증 `≥ +5 pp` 달성 및 `Arm 2` 대비 역전 `≤ 1`건

### Tier 2 — Gate-2 `24k` 추론 전체 확장 (약 60~90분)
3. **`AIME 2025` (`n=30`, `24k` cap)** 및 **`GPQA-Diamond` (`n=50`, `24k` cap)**
   - 비교: `Arm 0 (T=1)` vs `Arm 2 (T=2)` vs `Arm 2b (T=3 + LoopCD ω=0.15)`
   - **확인 항목**: `IQ3_S` 양자화 환경에서 참고 저장소(`FP8`)의 `AIME +10 pp / GPQA +4 pp` 및 `-23~36%` 토큰 절감 패턴이 그대로 재현되는지, 혹은 저비트에서 `LoopCD-Hidden (ω=0.15)`가 `jasontitus/loopedqwen` 보고처럼 추가 배수 효과를 내는지 정량화.

### Tier 3 — 공식 `64k` 731문항 풀 재현 (야간 점검창, 약 4~5시간, 선택)
4. `LiveCodeBench v6 (175)` + `GPQA-Diamond (198)` + `AIME 2025 (30)` + `HumanEval+ Think (164)` + `HumanEval+ Direct (164)` = **731문항 전체**
   - 목적: 참고 저장소의 공식 `FP8 64k` 스코어보드(`84.68% → 85.64%`)와 당사 로컬 `IQ3_S + MTP 49K + SuperLoop + APEX` 스코어보드를 1:1 동일 문항·동일 JSONL 스키마로 대조.

---

## 4. 공정성 · 운영 안전 규약
1. **데이터 누수 차단**: 모든 평가 문항은 원본 공개 평가 하네스(`evalplus`, `LiveCodeBench`, `AIME`, `GPQA`)의 공식 채점기만 최종 1회 실행하며, APEX 테스트 생성기에는 문제 지문과 공개 입출력 예시만 전달한다.
2. **운영 안전 가드레일**: 매 Tier 전후 `3-Probe 3/3`, VRAM/RAM 여유량, 원본 저장소 무수정을 확인한다.
3. **통계 보고 규약**: 단순 점수 외에 쌍별 승패(`+win / -loss`), 토큰 절감률(`%`), 벽시계 시간, 오라클 포획률, 역전 건수를 빠짐없이 함께 보고한다.

---

## 5. 병렬 2트랙 실행 구성 (소비자 `IQ3_S` 일관 비교)

| 트랙 | 장비 · 환경 | 담당 스위트 | 핵심 구성 |
|---|---|---|---|
| **Track A (완료)** | **로컬 2× RTX 3090** (`IQ3_S`, `:18091`) | Phase 1: `HumanEval+ Direct (164)` `[T1, proxy_default, T2]` + `HumanEval+ Think (164)` `[T1, T2]` | 로컬 실서빙 프록시(`:18091`) 동일 경로 실측 |
| **Track C (완료)** | **로컬 2× RTX 3090** (`Qwen4-35B-A3B UD-Q8_K_XL`, `Strata 0.1.77`, 루프 어댑터 없음) | Phase C 다언어 10개 저장소 PR 세트 (Run 1 고정 후보 + Run 2 `--generate-candidates`) | `python -m fn_adapter.bench_multilang_pr --mode live` (Run 2는 `--generate-candidates` 추가); 백엔드 계열은 모델 ID에서 추론(`qwen4_moe`) |
| **Track B (Colab — 종료)** | **Google Colab Pro+** (`H200` / `H100` / `G4 96GB` / `A100 80GB`) | Phase 2B (`LCB v6 head40 + stratified40`, Colab `AIME 30`; `GPQA` 게이트 보류) 및 선택 Phase 3 (`64k`, 보류) | [`colab/03_colab_upstream_eval_apex.ipynb`](../colab/03_colab_upstream_eval_apex.ipynb) — **소비자 `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF (IQ3_S)`** + 원본 `Niko1221/Strata` |
