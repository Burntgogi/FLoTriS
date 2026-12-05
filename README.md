<p align="center">
  <img src="assets/banner.svg" alt="FLoTriS — Qwen 3.8 Flash-Next 3단 루프 변속 프록시 & 자체 설계 FLoTriS-APEX 검증 엔진 배너" width="100%">
</p>

<h1 align="center">FLoTriS</h1>

<p align="center">
  <strong>Qwen 3.8 Flash-Next 3단 루프 변속 프록시 &amp; 자체 설계 <code>FLoTriS-APEX</code> 검증(3후보·반례·CEGIS) 엔진</strong><br>
  로컬 소비자 GPU(<code>IQ3_S</code> 3비트)에서 1단 고속(<code>T=1</code>) · 2단 위임 루프 변속(<code>T=2/3</code>) · 3단 자체 설계 <code>FLoTriS-APEX</code> 검증을 결합합니다.
</p>

<p align="center">
  Built by <strong>Serio</strong> · Powered by
  <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> ·
  <a href="https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next">alesha-pro/Looped-Qwen3.8-Flash-Next</a> ·
  <a href="https://github.com/jasontitus/loopedqwen">jasontitus/loopedqwen</a> ·
  <a href="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF">ISTA-DASLab</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20RTX%203090%20(IQ3__S)-1f6feb?style=flat-square" alt="하드웨어: 2x RTX 3090 IQ3_S">
  <img src="https://img.shields.io/badge/Hard%2016%20Clean-12%2F16%20(75.0%25%20%C2%B7%204.0%C3%97)-2ea043?style=flat-square" alt="하드 16과제 클린 단일실행: 12/16">
  <img src="https://img.shields.io/badge/HumanEval%2B%20Think-95.1%25%20(-39.2%25%20tok%20%C2%B7%20-8.3%25%20time)-1f6feb?style=flat-square" alt="HumanEval+ Think 95.1%">
  <img src="https://img.shields.io/badge/Oracle%20Capture-100%25%20(0%20Reversals)-8957e5?style=flat-square" alt="오라클 포획률 100% 역전 0건">
  <img src="https://img.shields.io/badge/Local%20Tests-133%20Passed-2ea043?style=flat-square" alt="로컬 테스트 133 통과">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-d29922?style=flat-square" alt="라이선스: Apache-2.0"></a>
</p>

<p align="center">
  <a href="#핵심-기능">핵심 기능</a> ·
  <a href="#둘러보기">둘러보기 (도해·웹·영상)</a> ·
  <a href="#설치-및-실행">설치 및 실행</a> ·
  <a href="#사용법">사용법</a> ·
  <a href="#실측-검증-결과">실측 결과</a> ·
  <a href="#기여-안내">기여 안내</a> ·
  <a href="#기반-프로젝트-및-감사">감사</a>
</p>

**FLoTriS**(*Flash-Next · Loop · Tri · Shift*)는 로컬 3비트 `Qwen3.8-Flash-Next (IQ3_S)`의 본체 가중치를 건드리지 않고, 추론 제어와 검증 계층을 **3단 변속 구조**로 분리해 일상 속도와 고난도 코딩 정확도를 함께 끌어올리는 플러그인입니다.

```bash
flotris-apex \
  --repo /path/to/git-repo \
  --issue "Fix boundary bug in clamp(x, lo, hi)" \
  --test-cmd "pytest -q" \
  --candidate A=cand_a.diff --candidate B=cand_b.diff \
  --base-url http://127.0.0.1:18091
```

---

## 핵심 기능

### 1단 · 고속 기본 프록시 (`flotris-proxy`, `T=1`)
- 일반 평문 채팅 및 미위임 도구 호출에는 `loop_passes=1`을 자동 적용해 `123~134 tok/s` 풀스피드를 유지합니다.
- `HumanEval+ Direct (164)` 실측에서 비사고 직접 코딩에 루프(`T=2`)를 강제하면 오히려 `-1.83 pp` 열화 및 `+33%` 지연이 발생함을 확인했으며, 1단 기본 라우팅으로 이를 원천 차단합니다.
- 순정 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) 및 일반 OpenAI 호환 서버(vLLM, llama.cpp 등) 앞단에서 비표준 필드를 제거하는 `--omit-super-scale` 옵션을 제공합니다.

### 2단 · 위임형 적응 루프 변속 (`T=2` / 오류 시 `T=3`)
- 사용자가 명시적으로 위임한 코딩 에이전트 턴(`X-FN-Loop-Delegate: 1`, `X-FN-Profile: agent`, `-agent` 모델명, 또는 `fn_loop_delegate: true`)에만 내부 순환 패스 `T=2`를 켭니다.
- 직전 도구 실행이 오류·테스트 실패로 끝난 복구 턴에는 자동으로 `T=3`으로 승격하며, 긴 도구 출력 축약 · 반복 루프 감지 · 완료된 도구 호출의 깨진 JSON 인자 자동 수리를 함께 수행합니다.
- `HumanEval+ Think (164)` 실측에서 `T=2`는 사고 토큰을 **`-39.2%`** 압축해 **정답률 상승(`93.90% → 95.12%`, `+3/-1`)과 총 벽시계 시간 단축(`-8.3%`, `-138.8초`)**을 동시에 달성했습니다.

### 3단 · 자체 설계 `FLoTriS-APEX` 검증 엔진 (`flotris-apex` / `/fn-proxy/apex-repo-verify`)
어려운 멀티파일 버그나 PR처럼 정확도가 최우선인 비동기 작업에서 호출하는 자체 설계 검증 파이프라인입니다.
- **동일 서버 0ms 3후보 탐색**: 추가 VRAM이나 모델 재로딩 없이 요청 파라미터만으로 `A_base (T=2, temp=0.0)`, `B_super (선택 4.1 MB 어댑터)`, `C_diverse (T=2, temp=0.65)` 후보를 탐색합니다.
- **Auto-Salvage (턴 초과 구제)**: 에이전트가 턴 한도에 걸려 `finish()`를 호출하지 못해도, 궤적에서 복원한 코드가 문법 유효 + 공개 테스트 통과 상태면 자동 회수합니다.
- **확증 편향 0% 독립 반례 검증**: 반례·메타모픽 테스트 생성기에는 후보 패치를 절대 노출하지 않고 이슈/명세와 기존 테스트만 제공합니다. 전원 실패 환각 테스트는 CodeT 필터로 자동 폐기하고, 상위 후보 동점 시 `unified diff`만 겨냥한 Differential 테스트로 분별합니다.
- **Strict Pareto CEGIS 자가 수리 (+ 만장일치 실패 구제)**: 유효 반례에 실패한 코드를 1회 외과적 수정하되, **공개 테스트 통과 + 기존 통과 테스트 0건 회귀 + 통과 수 엄격 증가** 3조건을 모두 만족할 때만 승격합니다. 모든 후보가 동일한 명세 조건을 빠뜨린 경우에도 깨진 테스트(`ImportError`/`SyntaxError`/`TypeError` 등)를 제외한 순수 assertion 실패만 Strict Pareto Gate로 구제 시도합니다.
- **원본 저장소 격리 보호**: 범용 Git 저장소 검증은 `.git`·캐시를 제외한 임시 체크아웃에서 실행하며, `--apply`를 명시하지 않는 한 원본 파일을 수정하지 않습니다.

---

## 둘러보기

FLoTriS의 3단 변속 구조와 자체 설계 `FLoTriS-APEX`의 실측 동작을 **글, 도해, 인터랙티브 웹, 60초 영상**으로 확인할 수 있습니다.

| 형식 | 내용 | 열기 |
| --- | --- | --- |
| **핵심 정리** | 문제 정의, 3단 변속 & FLoTriS-APEX 설계, 실측 수치와 한계 | [outputs/article.txt](outputs/article.txt) |
| **벤치마크 요약 (표·1장)** | 전체 실측 성능 향상 비교표, 4가지 설계 법칙, 1장 인포그래픽 | [outputs/benchmark-plain.md](outputs/benchmark-plain.md) · [1장 이미지](assets/benchmark-summary.png) |
| **아키텍처 도해** | 1단 고속 · 2단 위임 변속 · 3단 FLoTriS-APEX 반례·CEGIS 흐름도 | [outputs/diagram.svg](outputs/diagram.svg) · [Mermaid](outputs/diagram.mmd) |
| **인터랙티브 웹** | 3단 변속 시뮬레이터, FLoTriS-APEX 4사례 단계 체험, 실측 차트 | [outputs/index.html](outputs/index.html) |
| **60초 설명 영상** | 6개 장면 한국어 자막 작동 설명 (1280×720 · 24fps) | [WebM (VP9)](outputs/qwen38-fn-apex.webm) · [MP4](outputs/qwen38-fn-apex.mp4) · [SRT](outputs/qwen38-fn-apex.srt) |

<p align="center">
  <a href="outputs/diagram.svg"><img src="outputs/diagram.svg" alt="FLoTriS 3단 루프 변속 및 자체 설계 FLoTriS-APEX 검증 흐름도" width="820"></a>
</p>

<p align="center">
  <a href="outputs/index.html"><img src="assets/web-preview.jpg" alt="FLoTriS 인터랙티브 웹페이지 미리보기" width="49%"></a>
  <a href="outputs/qwen38-fn-apex.webm"><img src="assets/video-preview.gif" alt="FLoTriS 60초 작동 영상 미리보기" width="49%"></a>
</p>

---

## 설치 및 실행

### 요구 환경
- **추론 서버**: 원본 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (+ [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) `ckpt_final.safetensors`) 또는 OpenAI 호환 추론 서버. (실측 기준: `2× RTX 3090 48 GB`, `IQ3_S`, `--resident-experts`).
- **클라이언트 / 프록시**: Python 3.11+, `pytest`, `git` (`flotris-apex` 저장소 격리 검증용).

### 설치 및 로컬 검증

```bash
git clone https://github.com/Burntgogi/FLoTriS.git
cd FLoTriS
pip install -e .
python -m pytest -q
```

설치 후 `flotris-proxy`, `flotris-apex`, `flotris-bench` CLI 명령을 바로 사용할 수 있습니다.

### FLoTriS 변속 프록시 실행 (`127.0.0.1:18091 -> 18081`)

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

- `--omit-super-scale`은 순정 `Niko1221/Strata`나 일반 OpenAI 호환 서버 앞단에서 권장합니다(커스텀 `super_adapter` 패치 서버에서는 생략).
- **선택 애드온 (한국어 출력 품질)**: Qwen 3.8 Flash-Next 한국어 응답의 한자어 혼입 방지 기능은 별도 프로젝트 [`Burntgogi/qwen38-fn-ko-output`](https://github.com/Burntgogi/qwen38-fn-ko-output)에서 독립적으로 제공합니다.
- 상세 배포 및 롤백 절차는 [RUNBOOK.md](RUNBOOK.md)를 참고하세요.

---

## 사용법

| 단계 / 목적 | 호출 방식 | 적용 동작 |
| --- | --- | --- |
| **1단** 일반 채팅 · 빠른 질의 | `POST http://127.0.0.1:18091/v1/chat/completions` (기본 요청) | `loop_passes=1` 풀스피드 (`123~134 tok/s`), 지연 0% |
| **1단** 미위임 단발 도구 호출 | `tools` 포함 기본 요청 (위임 헤더 없음) | `loop_passes=1` 고속 유지 + 도구 출력 축약 + 깨진 JSON 인자 수리 |
| **2단** 위임 코딩 에이전트 턴 | 헤더 `X-FN-Loop-Delegate: 1` (또는 `X-FN-Profile: agent`, `-agent` 모델명, 바디 `fn_loop_delegate: true`) | 정상 턴 `T=2` (사고 토큰 `-39%`), 직전 도구 오류·실패 시 `T=3` 자동 승격 |
| **3단** `FLoTriS-APEX` Git 검증 (CLI) | `flotris-apex --repo . --issue "..." --test-cmd "pytest -q" --candidate A=a.diff --candidate B=b.diff` | 격리 체크아웃 검증 + 독립 반례 + Differential + Pareto CEGIS (`--apply` 전 원본 무수정) |
| **3단** `FLoTriS-APEX` Git 검증 (HTTP) | `POST http://127.0.0.1:18091/fn-proxy/apex-repo-verify` | 라이브 IDE/에이전트용 읽기 전용 격리 검증 API |
| 프록시 상태·통계 확인 | `GET http://127.0.0.1:18091/fn-proxy/stats` | 평문/에이전트 요청 수, 오류 승격 수, APEX 호출 수 조회 |

---

## 실측 검증 결과

<p align="center">
  <a href="outputs/benchmark-plain.md"><img src="assets/benchmark-summary.png" alt="FLoTriS 실측 벤치마크 1장 요약 — 멀티파일 4.0×, Git PR 5/5, AIME 2025 96.7%, HumanEval+ Think 95.1%" width="100%"></a>
</p>

> 상세 비교표와 4가지 실측 설계 법칙은 [outputs/benchmark-plain.md](outputs/benchmark-plain.md)에서 한눈에 확인할 수 있습니다.

### 1. 클린 단일 실행 멀티파일 16과제 (`IQ3_S`, 외부 독립 `pytest`, 히든 누수 `0%`)

| 구성 | 전체 16과제 | Hard10 (10) | Unseen6 OOD (6) | 비고 |
| --- | ---: | ---: | ---: | --- |
| Stock `T=1` (원본) | `3/16 (18.8%)` | `3/10 (30.0%)` | `0/6 (0.0%)` | 기준선 |
| `B_super` 단독 (4.1 MB) | `8/16 (50.0%)` | `6/10 (60.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 개별 성적 |
| `A_base` 단독 (`T=2`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 기준 앵커 |
| `C_diverse` 단독 (`temp=0.65`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 다양성 분기 |
| **3단 `FLoTriS-APEX` 클린 단일 실행** | **`12/16 (75.0%)`** | **`8/10 (80.0%)`** | **`4/6 (66.7%)`** | **Stock 대비 `4.0×` · 오라클 `12/12 (100%)` · 역전 `0`** |

- **누적 선택 정확도**: 총 36회 과제 평가에서 **누적 오라클 포획 `26/26 (100.0%)`**, `A_base` 대비 **역전 `0건`** (보완 합산 최대 `14/16 = 87.5%`, `unseen6 6/6`).
- **CEGIS 자가 치유 실증**: `dijkstra_k_shortest` (2회 독립 재현) 및 `cron_dst_planner`에서 실패 후보를 통과 패치로 수정.
- **가드레일 & 라이브 검증**: 5종 실전 Git PR `FLoTriS-APEX` 라이브 검증(전 후보 공개 테스트 통과·히든 비노출)에서 클린 후보 존재 4개 저장소 `4/4 (100%)` 오라클 포획 + 전원 버그 5번째 저장소(`repo5_cegis_both_buggy`)를 **Unanimous-Failure Pareto CEGIS Rescue**로 자가 치유(`20/23 → 23/23`, `+3`, `42.58s`)해 최종 **`5/5 (100%)` 히든 통과 · 원본 무수정 `5/5`** 달성. 일반 한국어·수학·비전 `3-Probe 3/3`, 비사고 직접 코딩 `direct8 6/8` (회귀 `0%`), 로컬 `pytest 133 passed`.
- **확인된 한계**: `sliding_quantile_heap`과 `rational_rref_solver`는 클린 단일 실행에서 3후보 모두 히든 실패(`oracle=0`)로 현 3비트 `IQ3_S` 모델의 실측 상한선입니다. 또한 `FLoTriS-APEX` 전체 3후보 실행은 단일 슬롯 기준 평균 5분(315~337초)이 소요되어 비동기 버그·PR 검증에 적합합니다.

### 2. 공식 5종 벤치마크 검증 현황 (`IQ3_S`, 상세 규약: [docs/UPSTREAM_BENCHMARK_PLAN.md](docs/UPSTREAM_BENCHMARK_PLAN.md))

#### Phase 1 & 2 로컬 완료 — `HumanEval+ Direct / Think` (984회) + `AIME 2025` (90회) 3-Way 페어드 (`2× RTX 3090`, `:18091`)

| 스위트 | Arm | 통과 (`pass@1`) | 쌍별 변화 (`vs T1`) | 평균 토큰 | 디코드 속도 | 총 벽시계 시간 | Length Cap |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **HumanEval+ Direct** (`164`) | `T1` | `155/164 (94.51%)` | 기준 | `226.5` | `131.3 tok/s` | `282.9s` (4.7분) | `2` |
| **HumanEval+ Direct** (`164`) | `proxy_default` (`:18091`) | `152/164 (92.68%)` | `+0/-3` | `233.9` (`+3.3%`) | **`133.8 tok/s`** | `286.7s` (4.8분) | `3` |
| **HumanEval+ Direct** (`164`) | `T2` (강제 루프) | `152/164 (92.68%)` | `+2/-5` (`-1.83 pp`) | `214.6` (`-5.2%`) | `93.7 tok/s` | `375.8s` (6.3분, `+33%`) | `0` |
| **HumanEval+ Think** (`164`) | `T1` | `154/164 (93.90%)` | 기준 | `1,254.8` | `123.5 tok/s` | `1,666.2s` (27.8분) | `1` |
| **HumanEval+ Think** (`164`) | **`T2` (Looped)** | **`156/164 (95.12%)`** | **`+3/-1` (`+1.22 pp`)** | **`763.0` (`-39.2%`)** | `81.9 tok/s` | **`1,527.4s` (25.5분, `-8.3%`)** | **`0`** |
| **HumanEval+ Think** (`164`) | `T2_super` (`4.0 MB` 어댑터) | `155/164 (94.51%)` | `+2/-1` (`+0.61 pp`) | `768.5` (`-38.8%`) | `82.1 tok/s` | `1,534.4s` (25.6분, `-7.9%`) | `1` |
| **AIME 2025** (`30 @ 24k`) | `T1` | `28/30 (93.33%)` | 기준 | `8,389.5` | `135.3 tok/s` | `1,860.3s` (31.0분) | `0` |
| **AIME 2025** (`30 @ 24k`) | **`T2` (Looped)** | **`29/30 (96.67%)`** | **`+2/-1` (`+3.33 pp`)** | **`7,207.2` (`-14.1%`)** | `91.0 tok/s` | `2,377.2s` (39.6분) | **`0`** |
| **AIME 2025** (`30 @ 24k`) | `T2_super` (`4.0 MB` 코딩 어댑터) | `26/30 (86.67%)` | `+1/-3` (`-6.67 pp`) | `7,161.7` (`-14.6%`) | `91.3 tok/s` | `2,352.3s` (39.2분) | `0` |

> **검증 주석**:
> - **`Direct` `T1` vs `proxy_default` 3문항 차이**: `HumanEval/22` 재현 시험에서 `:18081` 직결 `T1`과 `:18091` `proxy_default`는 5/5 바이트 완전 일치(`119 tok`)를 확인했고, `HumanEval/116`은 프록시 없는 `:18081` 직결 반복 호출에서도 `1024 / 379 tok`로 변동했다. 즉 3문항 차이는 프록시 결함이 아니라 `--spec 4` MTP·FP16 경계 토큰 비결정성에서 기인한다.
> - **`T2` vs `T2_super` 도메인 경계 실증**: `HumanEval+ Think`에서는 `T2`가 놓친 `HumanEval/124`를 `T2_super`가 보완해 두 Arm 합집합 오라클 **`157/164 (95.73%, T1 대비 +3/-0)`**를 달성했으나, 순수 수학(`AIME 2025`)에서는 순정 `T2`가 **`29/30 (96.67%, -14.1% tok)`**로 최고 성적을 낸 반면 코딩 특화 `T2_super`는 `26/30 (86.67%, T2 대비 +0/-3)`로 열화했다. 즉 `T2_super`는 전역 상시 활성화하지 않고 **3단 `FLoTriS-APEX` 코딩 다양성 후보(`B_super`)로만 격리 배치**하는 구조가 실측으로도 타당하다.

#### Phase 2 / 3 진행 현황 (Colab 소비자 `IQ3_S` + 원본 `Niko1221/Strata`)

| 단계 | 대상 벤치마크 | 상태 | 실행 노트북 |
| --- | --- | --- | --- |
| **Phase 2 (`24k` Gate-2)** | `LiveCodeBench v6 (40)` + `AIME 2025 (30)` + `GPQA-Diamond (50)` (`T1, T2, T3_cd, APEX`) | **진행 중** | [`colab/03_colab_upstream_eval_apex.ipynb`](colab/03_colab_upstream_eval_apex.ipynb) |
| **Phase 3 (`64k` Full, 선택)** | 공식 5종 731문항 전체 (`LiveCodeBench 175`, `GPQA 198`, `AIME 30`, `HE+ 328`) | 대기 | 동일 노트북 셀 7 |

---

## 기여 안내

**FLoTriS**는 현재 `v0.1.0-beta.1` 프리베타 단계이며, 실전 검증 리포트와 코드 기여(Issue / PR)를 모두 환영합니다.

### 우선 환영하는 기여 분야
1. **다양한 하드웨어 · 양자화 검증 리포트**: `IQ3_S` 외 `UD-Q4_K_XL`, `IQ2_XS` 및 단일 GPU(`RTX 4090/5090`, `RTX PRO 6000`, `A100/H100/H200`)에서의 속도·정확도·메모리 실측 공유.
2. **비-Python 테스트 러너 확장**: `flotris-apex`의 독립 반례·CEGIS 경로를 `npm test`, `cargo test`, `go test ./...` 등 다언어 저장소에 맞게 확장.
3. **추론 백엔드 연동 개선**: 순정 `Niko1221/Strata`, `vLLM`, `llama-server` 환경에서의 호환성·스트리밍·도구 호출 복구 개선.
4. **벤치마크 재현 및 버그 제보**: `flotris-bench`로 측정한 `LiveCodeBench`, `AIME`, `GPQA`, `HumanEval+` 결과나 엣지케이스 재현 리포트.

### PR 및 이슈 제출 규약
- **불변식 준수**: 모든 변경은 ① 기본 경로(`T=1`) 속도·품질 무열화, ② `FLoTriS-APEX` 격리 실행(원본 저장소 무수정 · 히든 테스트 비노출), ③ Strict Pareto CEGIS(0 회귀) 원칙을 지켜야 합니다.
- **테스트 필수**: PR 제출 전 `python -m pytest -q` 전체 통과를 확인하고, 새 정책·수리 규칙에는 단위 테스트를 추가해 주세요.
- **이슈 제보 시 포함 항목**: GPU 구성, 모델 양자화, Strata(또는 업스트림 서버) 버전, 실행 명령어, 오류 로그(개인 키·경로 제거).
- **라이선스 동의**: 제출된 모든 기여는 본 저장소의 [Apache License 2.0](LICENSE) 하에 배포됩니다.

---

## 기반 프로젝트 및 감사

**FLoTriS** (제작: **Serio**)는 아래 오픈소스 프로젝트와 연구 결과 위에서 구축되었습니다. 모든 원저자와 기여자분들께 깊이 감사드립니다.

- **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)**: 소비자 GPU에서 125B급 MoE 모델을 빠르고 안정적으로 구동하게 해 준 핵심 추론 엔진 원본이며, 네이티브 루프 및 `LoopCD` 지원을 제공합니다.
- **[`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) & [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)**: `Qwen3.8-Flash-Next`용 순환 루프 어댑터(`ckpt_final.safetensors`), 멀티-GPU cyclic split, 및 공식 5종 페어드 벤치마크 설계의 직접 기반이 되었습니다.
- **[`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen)**: Looped Qwen 아키텍처, `LoopCD-Hidden` 및 저비트 양자화 루프 스케일링 통찰을 참고했습니다.
- **[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) & [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)**: 기반 모델과 고효율 `IQ3_S` GSQ-RCO 양자화 가중치를 제공했습니다.
- **[`harness-hub/Qwen3.8-27B-super-adapter`](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter)**: Dense-Spine 초경량 어댑터 설계 방향에 영감을 주었습니다.
- **[`Burntgogi/qwen38-fn-ko-output`](https://github.com/Burntgogi/qwen38-fn-ko-output)**: 한국어 사용자용 한자어 혼입 금지 정책을 별도 선택 프로젝트로 함께 운영합니다.

---

## 라이선스

이 저장소의 소스 코드와 문서는 [Apache License 2.0](LICENSE)으로 배포됩니다. 참고한 외부 모델·엔진·가중치는 각 원저장소의 라이선스(MIT, Apache 2.0 등)를 따릅니다.
