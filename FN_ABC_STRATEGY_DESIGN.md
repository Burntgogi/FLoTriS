# Qwen 3.8 FN 소형 히카리 환경 기준 A·B·C 통합 전략 최종 설계서 (v1.0)

> **확정일**: 2026-11-30  
> **목표**: `Qwen/Qwen3.8-Flash-Next` (`IQ3_S`, Strata `c6f6427d` 서빙)의 **기본 성능 0% 열화** 불변식(OFF raw-byte 무차이 + 일반/장문 가드레일)을 유지하면서, 실전 에이전트 성능을 **최소 +5%(상대 개선 단측 95% 하한) ~ 목표 +10%** 끌어올리기 위한 소형 히카리 기준 A·B·C 전 경로 구체화 및 실행 계약 확정.  
> **토론·팩트체크 기록**:
> - 1차 비판적 토론: [GPT-6.2 Astra: 소형 히카리 A·B·C 전략 1차 비판적 토론 (xhigh)](t3-thread://v2/03e47929-3c6f-4388-ba97-f2c6c4767f5f/thread:delegated-task:command%3Amcp%3Abcd6f0b9-72e6-408a-8819-e9217cf25125%3Adelegate-task%3Aabc-design-debate-r1-gpt62-astra-v1)
> - 2차 심화 토론: [GPT-6.2 Astra: 소형 히카리 A·B·C 전략 2차 심화 토론 (xhigh)](t3-thread://v2/03e47929-3c6f-4388-ba97-f2c6c4767f5f/thread:delegated-task:command%3Amcp%3Abcd6f0b9-72e6-408a-8819-e9217cf25125%3Adelegate-task%3Aabc-design-debate-r2-gpt62-astra-v1)
> - 1·2차 전 지적·수식·코드 인용을 로컬 코드(`proxy.py`, `proxy_server.py`, `gate.py`, `gate12_runner.py`, `full_vocab_dpo.py`, `real_bench.py`, `eval_harness.py`)로 전수 교차검증 완료(허위 정보 0건).

---

## 0. 확정 요약 및 소형 히카리 전제

### 0.1 최종 확정 실행 순서 및 트랙 지위
- **확정 실행 순서**: **`P0(평가기·프록시 결함 수리 & Bench-Realistic) → Option A(A-Pure · A-Harness · 동일 예산 선택적 재시도 비교) → Option B(B1 THINK_EARLY 인과 검증 → 조건부 B2 Dual-Event) → Option C(C2 로컬 준비 + Strata 단일-proj 동적 LoRA PoC → 증설/승인 시 8 GPU·h 버스트)`**.
- **트랙 공식 지위**:
  - **활성(소형 히카리 완주·배포 가능)**: **P0**, **Option A (`A-Pure` + `A-Harness`)**, **Option B (`B1` → 조건부 `B2`)**.
  - **로컬 준비 활성 / 본학습 조건부(증설·버스트 경계)**: **Option C (`C2` 48L Dense-Spine 동적 LoRA)**.
  - **조건부 연구 아카이브(비활성 강등)**: **`B3` (`Layer 47` LoRA)**, **`C1` (`Last-4L` LoRA)**.
- **현시점 객관 판정**: 아직 어떤 경로도 실전 `pass@1` 상대 개선 단측 95% 하한 `+5%`를 실측 입증하지 못했다. 개발 표본의 모든 임계값은 **투자 지속/중단 기준**이며, 최종 배포 판정은 `FN_NEXT_PHASE_DESIGN.md` v3.1 Gate-4 계약을 그대로 유지한다.

### 0.2 소형 히카리 자원 예산 및 Gate-0/1/2 확정 사실
| 자원 구분 | 가용 사양 | 제약 및 용도 |
|---|---|---|
| **히카리 상시 서빙 (`256K + Vision + MTP`)** | `RTX 3090 × 2` (`24 GiB × 2`), 여유 GPU0 `~1.0 GiB` / GPU1 `~0.9 GiB`, RAM `62 GiB` (여유 `~3.8 GiB`) | 추가 모델 상주 불가. 최종 배포(`Gate-4`)는 반드시 이 프로덕션 구성에서 검증. |
| **히카리 조정 서빙 (`131K + Vision CPU/off`)** | 추가 확보 VRAM `2.5 ~ 4.2 GiB` + RAM `~2 GiB` | 개발·학습 공존용(운영 `256K+Vision` 무열화 증거로 대체 불가). |
| **히카리 야간/점검 오프라인 (`18081` 일시 정지)** | VRAM `48 GiB`, RAM `~60 GiB`, Disk 여유 `235 GiB + 125 GiB` | 모든 점검창은 systemd 자동 복구 타이머 + `/health` 복구 확인 필수. |
| **보조 자원 (보조 16GB 노드 / Google Colab)** | 보조 16GB 노드: `3070 Ti + 3070 (8GB×2)`, 빌드 없음 / Colab: 완전 분리 시스템 | Colab은 비밀정보 제거 버전화 번들만 교환(변환 round-trip·소규모 재생 전용). |

- **선행 실측 요약**: Gate-0 PASS(다중 행 `fn_scale`, pre-adapter `h_base` 분리, `ToolNameTrie`), Gate-1 DROP(27B 교사 `0/8` flip), Gate-2 `FUNC_START`-only 반증(자유 $\delta h$ `17/17` flip 용량은 충분하나 `<think>` 미변경 시 Think-Action Mismatch로 파일명 환각·루프·역전 유발).

### 0.3 1·2차 토론에서 확인된 현행 코드 7대 선행 결함 (P0 필수 수정)
1. **`proxy.py:129-131`, `proxy_server.py:244-246`**: 현재 요청에 `tools`가 없거나 `tool_choice="none"`이어도 과거 도구 이력으로 개입 → **OFF 우회 위반**.
2. **`proxy.py:159`**: 루프 감지 시 대화 말미에 `role: "system"` 삽입 → Qwen 공개 `chat_template.jinja`의 첫 위치 외 `system` 예외 유발 및 KV 캐시 파괴.
3. **`proxy_server.py:82-123`**: `_StreamingToolRepair`가 `finish_reason=="length"`나 `[DONE]`/`EOF`에서도 pending 인자를 수리 → 절단 응답 변조.
4. **`gate12_runner.py:265-326`**: `generate_turn_with_func_gate`가 `FUNC_START` 외 모든 구간(`THINK_EARLY` 포함)을 `fn_scale=0.0` 청크로 실행 + `gate12_runner.py:783`이 `len(allowed_ids) >= 3`만 필터링 → 현 러너로 B1 실험 시 항상 무효 음성.
5. **`gate12_runner.py:413-416`**: `parse_xml_tool_call(raw_text)`가 `<think>` 내부 텍스트까지 검색하고, 파싱 실패(평문 종료·사고 절단 포함)를 모두 `malformed_calls`로 합산.
6. **`full_vocab_dpo.py:155-222`, `gate12_runner.py:902`**: 명시적 full-vocab `KL(p_θ || p_base)` 항 부재 + 호출부 `nb_l2_weight=0.0`.
7. **`gate12_runner.py:534`, `eval_harness.py:78`, `strata_c6f6427d_fn_sidecar.patch:130`**: `np.array_equal`(`+0.0/-0.0` 미구분) 대신 raw bytes 비교 필요; `eval_harness`가 `task_id` 단위 재표집(family cluster 미적용); 로컬 패치에 `fn_full_logits = fn_sidecar_.loaded()` 잔존.

---

## 1. P0 선행 계약 — 평가기 수리 · Bench-Realistic · 통계 규약

모든 A/B/C GPU 효능 비교 전에 로컬 CPU에서 P0를 완결한다.

### 1.1 5분류 턴 결과 분류기 (Committed Token + `</think>` 경계 기반)
`parse_xml_tool_call`은 반드시 `</think>` 이후 `content` 구간에서만 수행한다(thinking 비활성 템플릿은 시작부터 `content`). 엔진 장애·전송 유실은 별도 실행 상태로 분리한다.

| 턴 결과 분류 | 엄밀 판정 규칙 |
|---|---|
| `valid_tool_call` | `</think>` 이후 `content`에서 단일 호출(벤치가 단일 호출만 지원 시) 전체를 소비하고 허용 함수·인자 스키마 통과. 복수 호출·깨진 꼬리 미실행. |
| `plain_text_stop` | `content` 상태에서 호출 없이 종료. 평문 `finish_reason=length`도 이 계열에 저장하되 `finish_reason`을 보존하고 **정상 stop 집계에서 제외**. |
| `think_truncated` | 종료 시 thinking이 미종결(템플릿 선행 `<think>` 포함). 내부 XML 예시는 절대 실행 금지. |
| `tool_body_truncated` | `content`에서 호출이 시작됐고 종료 시점 바이트가 유효한 미완성 호출 prefix. 실제 길이 소진 여부는 `finish_reason` 필드로 분리. |
| `syntax_malformed` | 유효 호출로 완성 불가능한 문법, 중복 키, 미등록 함수, 스키마 위반, 미지원 복수 호출(`syntax_subtype`으로 원인 기록). |

- **P0 통과 기준**: 고정 fixture 전건 기대 분류 일치, thinking 내부 도구 실행 0건, 미완성 호출 실행 0건, 직렬·SSE 재생 최종 choice 일치, OFF 비교는 `dtype + shape + raw bytes` 일치 검증.

### 1.2 이원화 벤치마크 및 표본·통계 계약
| 구분 | 표본 · 예산 계약 | 허용 판정 범위 |
|---|---|---|
| **`Bench-Stress`** | 기존 `real_bench` 8턴·768토큰/턴(기존 힌트·출력 제한 버전 고정, P0 분류기로 기준선 재산출) | 회귀 검출 및 과거 실패 재현 |
| **`Bench-Realistic` (개발)** | **최소 8개 독립 family × 3과제 = 24과제**(외부 실제 repo **2 family·6과제 [25%]** 포함). 기본 16턴·2,048토큰/턴, 사전지정 장과제 20턴·4,096토큰/턴. 실제 `pytest` 실행, 자연 발생 stdout 4–12 KiB 보존(짧은 출력 무변조), 시스템 프롬프트의 `docs/spec.md` 직접 경로 힌트 제거. | 1차 점검창(8 family × 1과제 = 8쌍)으로 파서·예산·운영 결함 기각; 24쌍으로 개발 후보 선택. OOD 개발 repo는 최종 평가에서 영구 제외. |
| **최종 효능 (`Gate-4A`)** | **미접촉 최소 40개 독립 family** 모집 하한(외부 실제 repo ≥ 25%). 최종 `N`은 개발셋 family별 paired 분산과 기준 성공률로 산출(실제 `+10%`일 때 `+5%` 하한 통과 검정력 80% 목표) 후 첫 최종 점검창 전에 동결. | 동일 repo·버그 계보·쌍둥이는 동일 cluster/split 격리. 점검창마다 중간 peeking 조기 중단 금지. 표본 부족 시 `INCONCLUSIVE`. |

- **통계 추정량 (`eval_harness.py` 개정)**: family 내에서 과제·반복 seed를 먼저 평균낸 뒤, 사전 고정 가중치로 $R = \frac{\overline{\text{pass}}_{\text{cand}}}{\overline{\text{pass}}_{\text{base}}} - 1$를 계산하고 **동일 family 쌍 층화 cluster bootstrap 단측 95% 하한**을 산출한다(기준 성공률 0 또는 퇴화 분포 시 `INCONCLUSIVE`).
- **별도 가드레일 분모**: 일반(`≥ -0.5pp`)·장문(`≥ -1.0pp`) 가드레일은 에이전트 40 family로 대체 불가. 무손실 관측 시 보수적 exact 단측 상한 $1 - 0.05^{1/N}$ 기준 각각 **598개 / 299개** 독립 사례가 필요하므로, 짧은 일반·장문 누적 평가 비용을 장시간 코딩 rollout과 별도 계획한다.

---

## 2. Option A — 2계층 제로-트레이닝 제어 (`A-Pure` + `A-Harness` & 동일 예산 선택적 재시도)

Option A를 역할·권한이 다른 **2계층**으로 엄격히 분리한다. 현재 관측상 `A-Pure` 단독으로 정답률을 끌어올릴 실질 후보는 **사고 예산 제어**뿐이며, 상대 `+5~10%` 목표는 **A 전체(4개 비교군 분해)**로 검증한다.

### 2.1 `A-Pure` vs `A-Harness` 확정 계약
| 계층 | 확정 동작 규칙 | 효능·안전 판정 포인트 |
|---|---|---|
| **`A-Pure` 기본 경로** | 입구에서 **현재 요청 기준 1회만 판정**: `tools` 없음·빈 목록·`tool_choice="none"`이면 과거 도구 이력과 무관하게 원문 body·응답 스트림 100% 우회 전달. 모델 입력 메시지·도구 결과·호출자 지정 옵션 무변조(로그 사본만 축약). | OFF raw-byte 항등성, 지연, 절단율, 실제 prefill KV 캐시 재사용 토큰 수 계측. |
| **`A-Pure` 선택 기능** | 명시적 agent 프로필(`X-FN-Profile: agent` / `qwen3.8-fn-agent`)에서만 사전등록 사고 예산 정책 적용(호출자 지정값 최우선). JSON 인자 수리는 choice별 `finish_reason=="tool_calls"` + 완전한 인자 문자열 수신 + 스키마 검증 통과 시에만 허용(`length`/종료사유 없는 `[DONE]`/`EOF` 절대 무변조). 투명 SSE는 프레임 보존 우선. | `[히카리 실측 필수]` 고정 Strata HTTP 빌드에서 `reasoning_effort`(`xhigh` vs `low` vs `enable_thinking=false`) 템플릿 전달 및 네이티브 하드 예산 집행 여부 검증. 미지원 시 기본값 유지. 프록시 continuation은 비스트리밍·명시적 복구 프로필 한정 조건부 실험(원래 prompt/생성 ID 재개 + `</think>` 1회 삽입 검증). |
| **`A-Harness` (opt-in)** | 도구 실행기의 구조화된 오류(`nonzero_exit`, `exception`, `missing_path`), 동일 상태 반복, 공개 검증 결과를 하네스 스키마로 명시적 전달(문자열 말미 `[fn-guard]` 덧대기 금지, 중간 `system` 삽입 금지). | 동일 모델·예산에서 구조화 피드백 증분과 선택적 재시도 증분을 분리 계측. |

- **1차 상한 진단(트리거 빈도 검사)**: `A-Pure` 수정 직후 기준 실패 표본에서 A1~A3 트리거 발생 비율을 중복 제거 집계한다. 기준 성공률 60%에서 상대 `+5%`/`+10%`에는 전체의 `3%p`/`6%p` 순복구가 필요하므로, 완전 복구(역전 0) 가정 시에도 단측 상한이 `+5%` 미만이면 `A-Pure` 단독 효능 트랙은 즉시 종료(효율·안정성 인프라로만 보존).

### 2.2 4개 비교군 및 동일 계산 예산 선택적 재시도(4th Arm) 구현 계약
| 비교군 | 구성 | 귀속 분해 |
|---|---|---|
| **① Base** | 원 FN 단일 장시도 | 기준선 |
| **② A-Pure** | ① + `A-Pure` (사고 예산 제어 등) 단일 장시도 | `② − ①` = `A-Pure` 순기여 |
| **③ A-Harness Feedback** | ② + 하네스 구조화 오류·루프 피드백 단일 장시도(공개 검증 실행 후 계속 수정 가능) | `③ − ②` = 구조화 피드백 순기여 |
| **④ A-Harness Selective Retry** | ③과 동일 정책 + **공개 검증 실패 시 1회 선택적 재시도** | `④ − ③` = 예산 재할당 순기여 (1차 대조군 = ③) |

- **공정 동일-예산 규약**:
  1. 과제별 공통 상한 `D`(총 생성 토큰, thinking 포함), `P`(총 prefill 토큰, 재입력 포함), `K`(총 도구 호출 수), `T`(벽시계, 재시작·도구·공개검증·선택 포함)를 manifest에 고정. 4군 동일 체크아웃·검증기·엔진·초기 캐시 사용.
  2. ④는 1차 후보에 `D`, `T`의 **최대 60%**를 배정. 허용 diff 부재, 공개 검증 실패, 또는 1차 제한 내 미제출 시에만 원래 체크아웃에서 1회 재시도(공개 실패 요약 전달, 남은 `D/P/K/T`만 사용).
  3. **선택·동률 규칙**: 유효 제출 후보 우선 → 동일 공개 검증 통과 테스트 수 많은 후보 우선 → 동률 시 1차 후보 채택 → 둘 다 미제출 시 실패. **hidden 결과·출력·시간은 선택기에 절대 비노출.** 최종 확정 diff 해시 1건으로 hidden 1회 채점(**정책 `pass@1`** 집계 + 모델 호출 수 병기).
  4. **실사용량 일치 표기**: 주판정은 동일 상한이며, 군별 실제 생성·prefill·벽시계의 family 가중 평균비가 각각 `0.95~1.05`일 때만 "실사용량 일치"로 표기(사후 선별·패딩 금지).

---

## 3. Option B — 소형 히카리 초경량 신경망 사이드카 (`B1 THINK_EARLY` → 조건부 `B2`)

### 3.1 개입 경계 및 프로필 격리 (정밀도·포착률 균형)
- **구조적 OFF 격리**: 기본 프로필(일반 채팅 및 일반 `tools=True`)은 **100% 구조적 OFF(`scale=0.0`)**. `X-FN-Profile: agent`와 `qwen3.8-fn-agent`를 동일 내부 프로필로 정규화한다.
- **활성 4대 동시 조건 (학습 anchor와 독립 집행)**: ① `agent` 프로필, ② 현재 요청에서 도구 호출 가능, ③ 실제 thinking 활성, ④ 현재 assistant 턴 `<think>` 본문 첫 **`W = 16`** 결정 위치(`</think>` 조기 확정 시 즉시 닫힘; speculative draft/rollback은 카운터 비소비; 17번째부터 `fn_scale=0` 명시).
- **3종 개발 게이트 A/B 후보** (컨텍스트 길이 단독 조건 제외; 이전 `<think>` 절단은 별도 관측층 기록):
  1. **`ErrorOnly`**: 현재 요청과 연결된 직전 도구 실행 배치에 실행기 발행 등록 오류(`nonzero_exit`, `exception`, `missing_path`)가 있을 때 바로 다음 assistant 턴 1회만 개입(stdout 오류 문자열·과거 턴 실패 제외).
  2. **`Turn0OrError` *(권장 중간 후보)***: 하네스가 새 작업의 실제 첫 assistant 턴임을 명시 표시한 경우(잘린 대화 이력 추정 금지) OR `ErrorOnly` 성립 시 개입. 초기 과탐색과 오류 복구를 모두 포착하면서 정상 post-tool 턴을 보존.
  3. **`AllAgentThink`**: `agent` 프로필 내 모든 적격 턴 개입 + 정상 post-tool·일반·장문 3개 층에 `Δ=0` L2 + 명시적 full-vocab `KL(p_θ || p_base)` anchor 적용(3개 층 지표 분리 보고).
- **필수 러너 선행 수정**: `gate12_runner.py`를 수정해 `THINK_EARLY` 구간에서 실제 토큰별 `fn_scale > 0` 개입·`h_base`·`event_id`·`bank_id`·`prefix_hash` 기록 및 `W+1` 행 `fn_scale=0`을 직렬 검증(B1 전용군에서는 `alpha_func=0` 명시).

### 3.2 Gate-2B 3단계 정량 인과 검증 (학습비 지출 전 킬 스위치)
동일 과제·seed·예산·채택된 Option A 정책 위에서 증분 효과를 검증한다. 강제 prefix·oracle 목표는 해당 시점 모델에 공개된 정보만 사용한다.

| 단계 | 대조군 및 측정 계약 | 다음 단계 개방선 (사전등록 개발 임계값) |
|---|---|---|
| **1. 강제 prefix 시험** | `무개입` vs `중립 16토큰` vs `계획 16토큰` 3군. 중립문은 동일 토크나이저 길이·언어·문체·삽입 위치를 맞추고 도구명·경로·행동 순서·정답 단서 배제. 두 prefix 모두 예산 차감 후 17토큰부터 자유 생성. | 최소 6개 개발 family·24개 paired 과제에서 계획군이 **무개입·중립군 각각**에 대해 hidden 순증 `≥ 2건`, 순승 family `≥ 2개`, 첫 유효 행동률 `≥ +10pp`. (중립군이 무개입 대비 성공을 2건 이상 뒤집으면 중립문 교정 후 새 shard 재측정.) |
| **2. 연속행 자유 `δh` Oracle + 지속성** | `W=16`, 주조건 `ρ=0.12`(`ρ=0.15` 별도 진단). 각 위치 실제 생성 prefix의 `h_base`에서 전 어휘 경쟁으로 자유 `δh` 산출 → **동일 native Q6_K/Q8 head**에서 `무개입` 및 `동일 norm 무작위 방향`과 비교. | ① 주조건 무개입 대비 hidden 순증 `≥ 2건`·순승 family `≥ 2개`, 기존 성공 역전 `≤ 1건`, 무작위 방향 대비 hidden 순증 `≥ 1건`.<br>② 1단계의 무개입 대비 첫 유효 행동률 개선폭 **50% 이상** 재현.<br>③ **창 종료 후 지속성**: 조향 성공 궤적(적격 `≥ 10개`, `≥ 3` family; 부족 시 `INCONCLUSIVE`)에서 17토큰 이후 첫 외부 행동~후속 도구 결과까지의 회귀율(중복 탐색 복귀·무관 호출·절단/무행동 종료) **`≤ 20%`**. |
| **3. 공유 `r=512` (`5.35 MiB`) 학습** | 1·2단계 모두 통과 시에만 착수. 실제 성공 궤적 ON 행 짧은 SFT + 명시적 full-vocab `KL(p_θ || p_base)` → 동일 초기 상태 성공·실패 쌍 충분 시 DPO(고유 prefix ON log-ratio 합, 도구 결과 제외, `nb_l2_weight > 0` anchor 활성화). | held-out에서 `label shuffle` 대조군을 유의미하게 상회하고 기존 성공 역전 `<` 신규 성공. (`AllAgentThink`는 정상 post-tool·일반·장문 3층 무열화 확인.) |

- **조건부 `B2` (Dual-Event Bank, `10.7 MiB`) 개방 조건**: B1이 3단계 held-out을 통과한 뒤, 잔여 실패에서 **"계획은 맞지만 함수 선택이 틀리는 사례"**가 재현될 때만 `FUNC_START (W=4)` 두 번째 bank 추가. 동일 예산에서 `OFF / THINK / FUNC / THINK+FUNC` 비교 시 `THINK+FUNC`가 `THINK`보다 순승하고 경로 환각·역전을 늘리지 않을 때만 채택.

---

## 4. Option C (`C2` 48L Dense-Spine 동적 LoRA) & 아카이브 트랙 (`B3`, `C1`)

### 4.1 `B3` (`Layer 47`)와 `C1` (`Last-4L`) 공식 강등 — 조건부 연구 아카이브
| 경로 | v1.0 지위 | 수학/시스템 강등 근거 | 재개에 필요한 엄격 선행 증거 |
|---|---|---|---|
| **`B3` (`Layer 47` shared LoRA)** | **조건부 연구 아카이브** | 마지막 층 `HC_out`이 4-branch 잔차 $H'_j = H_j + a_j[r(x) + g(x)S_\theta(x)]$를 재정규화·재혼합하므로 routed-expert-free 학습 자체는 `(H[4,2560], x, r, a, g)` ~30 KiB/행 캐시로 성립하나, 47층 QSA 개방 시 무효. 출력 head의 학습 실패를 47층 표현 우위로 오인할 위험. | ① 동일 행·split·용량 probe에서 47층 입력이 `h_final`보다 held-out family 우위 재현, ② 직접 개입·native oracle 성공 + 공유 head adapter 실패 선행 조건 충족. (충족 시 제한 캡처·무캐시 logits/grad 일치부터 승인.) |
| **`C1` (`Last-4L` 44..47 LoRA)** | **조건부 연구 아카이브** | 4층 routed BF16 `18.75 GiB`(4-bit `4.69 GiB`) 외에 43층 4-branch HC 경계 캐시만 8K×200=`31.25 GiB`. 44..46 GDN과 47 QSA 때문에 전체 prefix suffix 재생·backward가 필수이며 0..43층(91.7%)을 못 바꿔 전체 Dense Spine의 충실한 축소판이 아님. | 43층 원시 HC에서 44..47 suffix 전체 시퀀스 재생 시 무개입 native `IQ3_S` 대비 행동·top-10 expert·QSA 블록 정합성과 소규모(5 GiB 캐시 이내) 메모리·I/O 입증 + 별도 가설 제시. |

### 4.2 `C2` (48L Dense-Spine LoRA) — 소형 히카리 서빙 계약 및 증설/버스트 경계
- **배포 아키텍처 확정 (0% 열화 딜레마 해소)**:
  - **C2-Static (BF16 Spine 병합 → Mixed-Quant)**: 에이전트 전용 오프라인 효능 진단에 한정. 일반 요청까지 가중치가 변해 OFF 항등 계약을 위반하며, `131K + Vision CPU` 적재는 프로덕션 `256K + Vision` 무열화 증거가 아니다. (또한 `IQ3_S` 팩 내 dense tensor별 실제 저장 형식 확인 전 `+2 GiB` 추정치 사용 금지.)
  - **C2-Dynamic (단일 Strata 백본 + agent 세션 동적 LoRA)**: 히카리의 최종 배포 후보. `tools` 없음/`none`/비-agent 프로필은 원본 커널·OFF 경로 100% 보존. 어댑터 버전·프로필을 KV·GDN·prefix cache 키에 포함하고 도중 토글 시 영향 prefix 재계산. (`llama.cpp` `qwen4exp.cpp`는 변환 round-trip 검증·비교 엔진으로만 사용하며 엔진 전면 교체는 독립 운영 판정 필요.)
- **소형 히카리 로컬 준비 단계 (유료 지출 0원)**:
  1. P0 clean 훈련 번들 manifest 고정(평가셋 완전 격리) + Google Colab에서 비밀정보 제거 소형 번들로 변환 round-trip·영점/비영점 정합 검증.
  2. **Strata 단일 projection 동적 LoRA PoC**: 1개 projection에 식별 가능한 작은 delta를 붙여 ① OFF raw-byte 항등, ② ON 비영점 효과 및 참조 수치 일치, ③ adapter별 KV/GDN 캐시 분리·무효화, ④ mixed batch·슬롯 재사용·MTP rollback을 검증 + 전체 48L Spine(`300`모듈, `r=32` BF16 `121.9 MB`) 서빙 메모리 예산 산출.
- **외부 버스트 / 하드웨어 증설 게이트 (첫 학습 step 경계)**:
  - 전체 4-bit QLoRA도 routed 120.8B 순수 payload만 `~56.25 GiB`로 `2×3090 (48 GiB)`을 초과하므로, 48L 본학습은 **하드웨어 증설 또는 승인된 클라우드 버스트** 영역으로 분리한다.
  - **1차 파일럿 상한: 누적 `8 GPU·h`** (예: `8×H100/H200` 최대 1시간). 로컬 PoC 통과 + 장치별 메모리 계획·체크포인트·비용 한도 확보 후에만 집행.
  - **파일럿 산출물**: `16K` 컨텍스트 분산 로딩, 실제 forward/backward + optimizer step, 체크포인트 저장·복원 1회, 실측 peak VRAM·유효 `tokens/s`·`목표 학습 토큰 / 실측 처리량 + 고정시간` 기반 총예산 산출. 상한 내 미달 시 본학습 중단.

---

## 5. 소형 히카리 통합 실행·투자 상한·중단 결정 트리

> 아래 개발 투자 상한은 소형 히카리에서의 **의사결정 비용 상한**이다. 어느 단계에서도 개발 순승이나 단일 projection PoC 통과로 Gate-4 배포 하한을 대체하지 않는다.

| 단계 · 실행 환경 | 선행 조건 (Trigger / Precondition) | 개발 투자 상한 | 산출물 및 Go / Kill 분기 |
|---|---|---|---|
| **0. P0** *(로컬 CPU)* | 즉시 착수 가능 | 1~2인일 | 5분류 파서·fixture, OFF raw-byte 검사, `proxy.py`/`proxy_server.py` 3대 버그 수정, `gate12_runner.py` `THINK_EARLY` stepping, `eval_harness` family cluster bootstrap, `Bench-Realistic` (8 family·24과제, 실제 `pytest`, 외부 repo 25%). **전항 통과 전 GPU 효능 비교 금지.** |
| **1. Option A** *(소형 히카리 점검창)* | P0 통과 + Strata HTTP 사고 예산 지원 여부 실측 | 2인일, 격리 점검 2시간 | ① Base / ② `A-Pure` / ③ `A-Harness Feedback` / ④ `A-Harness Selective Retry` 4군 paired 표. **Kill**: OFF 차이·정상 JSON 훼손·중복 발행 시 해당 변환 비활성; 현실 예산 표본에서 `A-Pure` 완전 복구 단측 상한 `< +5%`면 `A-Pure` 단독 효능 트랙 종료(효율 인프라로 보존). **Go**: A 전체가 Gate-4 통과 시 즉시 배포 가능. |
| **2. Option B1 → B2** *(소형 히카리)* | A 채택 후에도 잔여 실패 존재 + B1 적격 사건 충분 | 3인일, 격리 점검 4시간 | 채택 A 위에서 Gate-2B 1단계(강제 prefix) → 2단계(연속행 native `δh` oracle + `W+1` 지속성) → 3단계(공유 `r=512` SFT+KL/DPO held-out). **Kill**: 앞 단계 개방선 미달 시 다음 단계 투자 중단. **B2**: B1 통과 + 함수 선택 잔여 실패 재현 시에만 개방, `THINK+FUNC > THINK` 순승 없으면 B1에서 종료. |
| **3. Option C2 준비** *(소형 히카리, 0원)* | A/B 후에도 멀티파일 추론·장기 상태 추적 실패 잔존 | 로컬 준비 3인일 | 고정 훈련 manifest, replay 샘플, **Strata 단일 projection 동적 LoRA PoC**(OFF raw-byte·ON 수치 일치·KV/GDN 분리·MTP rollback) + 전체 Spine 메모리 예산표. **Kill**: PoC 항목 중 하나라도 막히면 C를 준비 단계에 고정. |
| **4. Option C2 파일럿** *(증설 / 승인 버스트)* | 로컬 PoC 통과 + 장치별 메모리·비용 한도 승인 | **누적 `8 GPU·h`** (별도 승인) | 16K 분산 로딩·1 step backward·저장/복원·실측 throughput·총비용 견적. 상한 내 미달 시 중단; 통과 후 별도 예산 승인으로 본학습·32K 확장. |
| **5. Gate-4 배포** *(히카리 `256K+Vision+MTP`)* | 최종 단일 후보 정책·빌드·예산 동결 | 운영 검증창 분할 누적 | **v3.1 배포 불변 기준**: 미접촉 family(`≥40` 하한·동결 `N`) 상대 `pass@1` 단측 95% 하한 **`≥ +5%`**(목표 `+10%`), 일반 `≥ -0.5pp` / 장문 `≥ -1.0pp` 별도 분모, 함수명 위반 `0`, OFF raw-byte 차이 `0`, `decode tok/s` 손실 `≤ 5%`, MTP 수락률 비 `≥ 0.90`, `256K+Vision+spec=4` 자동 복구 확인. 표본·검증창 부족 시 `INCONCLUSIVE`. |


---

## 6. P0 완결 및 Option A 1차 히카리 실모델 실측 결과 (2026-12-01)

### 6.1 P0 및 C2 로컬 준비 산출물 (전체 `pytest` 통과)
- **P0-1 (`A-Pure` 프록시 3대 결함 & Strata OFF 패치)**: `fn_adapter/proxy.py`, `fn_adapter/proxy_server.py` (현재 요청 기준 OFF 우회, 말미 `system` 삽입 제거, `finish_reason=="tool_calls"` 한정 스키마 검증 JSON 수리), `strata_patch/strata_c6f6427d_fn_sidecar.patch` (`scale=0` 윈도 원본 `bitplane` 보존, `git apply --check` 통과).
- **P0-2 (5분류 파서 · B1 `THINK_EARLY` · Exact Full-Vocab KL · Family Cluster CI)**: `fn_adapter/gate12_runner.py`, `fn_adapter/full_vocab_dpo.py` (FP32 dense 대비 KL 오차 fwd `9.54e-7` / bwd `1.08e-6`), `fn_adapter/eval_harness.py`.
- **P0-3 (`Bench-Realistic` & Option A 4군 동일예산 하네스)**: `fn_adapter/bench_realistic.py` (8 family · 24과제 · OOD 6과제[25%] · 히카리 Linux `pytest 9.2.0` 132회 반증 검증 통과), `fn_adapter/option_a_harness.py` (표준 병렬 `tool_calls` 실행 포함), `fn_adapter/hikari_option_a_live.py`.
- **Option C2 로컬 준비 (0원)**: `fn_adapter/c2_prep.py` (300모듈/600텐서/`60,948,480` params/`121.90 MB` BF16 · routed 4-bit `56.25 GiB > 48 GiB` 검증 · 누수/비밀 감사기 · 단일 projection 동적 LoRA OFF raw-byte/ON `<1e-5` 참조 검증기 · 8 GPU·h 견적기), `strata_patch/C2_DYNAMIC_LORA_POC_SPEC.md`.

### 6.2 히카리 격리 실측 결과 (`18181` `spec=4` MTP + `18191` `A-Pure` 프록시, `w1c`)
- **사전 프로브 검증**:
  - `tool_choice="none"` + 과거 도구 이력 요청: 직통(`18181`) vs 프록시(`18191`) 출력 완전 일치(`requests_plain=1`, `requests_agent=0`).
  - Strata `strata-ko-policy-v0.2.19-20261122/terminal/serve/server.py`가 `reasoning_budget_tokens` / `thinking_budget` / `reasoning_effort` / `enable_thinking`을 네이티브 지원함을 코드·실모델로 확정.
  - 배포 Strata `openai_to_messages + ChatTemplate + ST.Tokenizer` 직결로 prefill 토큰 계측 **0토큰 오차** 달성(`accounting_valid_all: true`, 32/32 전건).
- **Option A 1차 창 (8개 독립 family × 1과제 × 4군 = 32 에피소드, OOD 2 family 포함, `thinking_budget=1024`)**:

| 비교군 | 성공 (`pass@1`) | 평균 생성 토큰 | 평균 Prefill | 평균 벽시계 | 평균 모델 호출 | 상대 변화 (`vs base`) |
|---|---:|---:|---:|---:|---:|---|
| `base` | **8/8 (100.0%)** | 2,926.0 | 27,633.6 | 24.62s | 8.62 | 기준선 |
| `a_pure` (`thinking_budget=1024`) | **7/8 (87.5%)** | 2,874.5 | 27,908.4 | 23.72s | 9.38 | **−12.5%** (`dag_scheduler.asc` 16턴 소진 회귀) |
| `a_harness_feedback` | **8/8 (100.0%)** | **2,516.9 (−14.0%)** | **24,301.2 (−12.1%)** | **21.66s (−12.0%)** | 8.75 | 동률 (효율 개선 확인) |
| `a_harness_selective_retry` | **8/8 (100.0%)** | **2,504.6 (−14.4%)** | 27,465.1 (−0.6%) | 22.51s (−8.6%) | 8.62 | 동률 (1차 전승으로 재시도 0회) |

- 프록시 287건 누적 텔레메트리: `repaired_tool_calls=0`, `loop_breakers_triggered=0`, `compacted_messages=0`.

### 6.3 실측 해석 및 차기 게이트 판정
1. **일률적 `thinking_budget=1024` (`A-Pure`) 기각**: 정상 성공 과제(`dag_scheduler.asc`)에서 16턴 소진 회귀(`-12.5%`) 발생 및 수리·루프 트리거 0건 → 무차별 사고 상한 절단은 비채택.
2. **`A-Harness` 구조화 피드백 효율 입증**: 정확도 무열화(`8/8`) 상태로 생성 토큰 `-14.0%`, prefill `-12.1%`, 벽시계 `-12.0%` 절감(OOD `mini_ini_parser.continuations` `42.3s → 25.3s`, `-40%`).
3. **벤치마크 천장 포화(Ceiling Saturation) 확인**: 현실 예산(16~20턴, 병렬 `tool_calls` 활성)에서 `Qwen 3.8 FN IQ3_S` `base`가 `Bench-Realistic` 1차 창 8개 family를 이미 **100%(8/8)** 통과. 이 난도에서는 A(재시도)·B1(`THINK_EARLY`)·C2 어느 쪽도 `+5~10%` `pass@1` 향상을 측정할 잔여 실패가 존재하지 않는다.
4. **필수 차기 행동**: 잔여 `Bench-Realistic` 16과제 전수 base 측정으로 실패 표본 유무를 먼저 확인하고, base 성공률이 `80%+`로 포화되면 실제 오픈소스 대형 레포 기반 고난도 벤치(base `pass@1` `40~65%` 대역, 예: SWE-bench Pro / Terminal-Bench / 실전 멀티모듈 디버깅 과제)로 평가 기준선을 상향한 뒤 Option A 재시도·B1 Gate-2B·C2 PoC의 순승을 판정해야 한다.
