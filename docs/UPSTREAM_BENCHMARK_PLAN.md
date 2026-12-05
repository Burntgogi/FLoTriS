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
| **자체 직접 코딩·회귀 가드** | `direct8` (8) + `3-Probe` (한국어·수학·비전) | **완료** | `direct8 6/8` (회귀 `0%`), `3-Probe 3/3` |
| **실전 Git PR 격리 검증** | 5종 범용 Git 저장소 (`flotris-apex`) | **완료 (`5/5`)** | 클린 후보 존재 4개 저장소 `4/4 (100%)` 오라클 포획 + 전원 버그 5번째 저장소 **Unanimous-Failure Pareto CEGIS Rescue** 자가 치유(`20/23 → 23/23`, `+3`, `42.58s`)로 최종 **`5/5 (100%)` 히든 통과**, 원본 무수정 `5/5` (`pytest 133 passed`) |
| **공식 Phase 1 (`HumanEval+` 2종)** | `HumanEval+ Direct` (`164`) + `HumanEval+ Think` (`164`, 3-way) | **완료 (984회)** | **Direct**: `T1 155/164 (94.51%, 131.3 t/s, 282.9s)` vs `proxy_default 152/164 (92.68%, 133.8 t/s, 286.7s)` vs 강제 `T2 152/164 (92.68%, 93.7 t/s, 375.8s)`<br>**Think**: `T1 154/164 (93.90%, 1,254.8 tok, 1,666.2s)` → **`T2 156/164 (95.12%, +3/-1, 763.0 tok [-39.2%], 1,527.4s [-8.3%], cap 0)`** / `T2_super 155/164 (94.51%, +2/-1, 768.5 tok [-38.8%], 1,534.4s [-7.9%], cap 1)` (`T2 ∪ T2_super` 오라클 `157/164 = 95.73%`) |
| **공식 Phase 2A (`AIME 2025`, `24k`)** | `AIME 2025` (`30`, 3-way) | **완료 (90회)** | `T1 28/30 (93.33%, 8,389.5 tok, 1,860.3s)` → **`T2 29/30 (96.67%, +2/-1, 7,207.2 tok [-14.1%], 2,377.2s, cap 0)`** / `T2_super 26/30 (86.67%, +1/-3, 7,161.7 tok [-14.6%])` (코딩 어댑터 수학 도메인 경계 확인) |
| **공식 Phase 2B (`24k` Gate-2 잔여)** | `LiveCodeBench v6` (`40`), `GPQA-Diamond` (`50`) | **Colab 진행 중** | Colab 소비자 `IQ3_S` + 원본 `Niko1221/Strata` ([`03_colab_upstream_eval_apex.ipynb`](../colab/03_colab_upstream_eval_apex.ipynb))로 `T1/T2/T3_cd/APEX` 측정 |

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
| **Track B (Colab)** | **Google Colab Pro+** (`H200` / `H100` / `G4 96GB` / `A100 80GB`) | Phase 2 (`24k` Gate-2: `LCB 40 + AIME 30 + GPQA 50`) 및 선택 Phase 3 (`64k` 731문항) | [`colab/03_colab_upstream_eval_apex.ipynb`](../colab/03_colab_upstream_eval_apex.ipynb) — **소비자 `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF (IQ3_S)`** + 원본 `Niko1221/Strata` (`--loop-passes 3 --resident-experts --ple-io mmap`) |
