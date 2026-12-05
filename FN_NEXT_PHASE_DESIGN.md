# Qwen 3.8 FN 초경량 어댑터 — 차기 방향 최종 확정 설계서 (v3.1)

> **작성·확정일**: 2026-11-29  
> **목표**: `Qwen/Qwen3.8-Flash-Next` (`IQ3_S`, Strata `c6f6427d` 서빙)의 **기본 성능 0% 열화** 불변식을 유지하면서, 실전 에이전트 성능을 **최소 +5%(상대 개선 단측 95% 하한) ~ 목표 +10%** 끌어올리는 최단·최저리스크 실행 경로 확정.  
> **토론·팩트체크 기록**:
> - 1차 비판적 토론: [GPT-6.2 Astra: 차기 방향 설계 1차 비판적 토론 (xhigh)](t3-thread://v2/03e47929-3c6f-4388-ba97-f2c6c4767f5f/thread:delegated-task:command%3Amcp%3A827dbde3-1e04-4e80-94fe-6cc1fd39b379%3Adelegate-task%3Adebate-next-phase-r1-gpt62-astra-v1)
> - 2차 심화 토론: [GPT-6.2 Astra: 차기 방향 설계 2차 심화 토론 (xhigh)](t3-thread://v2/03e47929-3c6f-4388-ba97-f2c6c4767f5f/thread:delegated-task:command%3Amcp%3A827dbde3-1e04-4e80-94fe-6cc1fd39b379%3Adelegate-task%3Adebate-next-phase-r2-gpt62-astra-v1)
> - 1·2차 전 주장은 로컬 코드·고정 토큰열·수식으로 전수 교차검증 완료(허위 정보 0건; 미실측 항목은 `[실측 필요]`로 구분).

---

## 1. 지금까지의 실측 요약 및 근본 병목 진단

### 1.1 검증 완료 자산 (Phase A 인프라)
- **Strata `c6f6427d` 격리 빌드 & CUDA 검증**: `strata_patch/strata_c6f6427d_fn_sidecar.patch`에 CMake, `native_quantize_q8_1_masked`, `--fn-dump-dir`, `--fn-sidecar`, `--fn-sidecar-scale` 연결 및 RTX 3090(`sm_86`) 검증 완료.
  - `r=512` `5.35 MiB` (오차 `4e-7`), `r=1024` `10.38 MiB` (오차 `5e-7`), 단독 그래프 1,000회 0-재캡처(`22.48 µs`), `scale=0` masked Q8 바이트 항등성 통과.
- **토큰·헤드 정합성**: FN 팩과 27B 교사 간 공통 토큰 **248,077개 ID 100% 일치**(FN 전용 padding 243개 후보 제외·LSE 포함). 실제 IQ3_S 1건 캡처 → 27B BF16 채점(합집합 456개 중 교사 전용 200개) → FN `Q6_K` 재채점 최대 오차 `0.0`.
- **테스트 & 운영 안전성**: 로컬 테스트 27개 통과, 히카리 운영 서비스 `18081` 전 점검창 무손실 자동 복구 검증.

### 1.2 3차 실모델 파일럿 및 현행 코드의 5가지 구조적 결함 (검증 완료)
1. **실제 BPE 분할과 게이트 위치 불일치**:
   - `pilot/v2/billing-tiers/known_good_control.json` 실측 토큰열:
     - `<function=read_file>` → `1628(function)`, **`86779(=read)`**, `2378(_file)`, `29(>)`
     - `<function=apply_patch>` → `1628(function)`, `28(=)`, `9974(apply)`, `38331(_patch)`, `29(>)`
     - `<parameter=candidate>\npatch_b` → `15704(parameter)`, **`18941(=c)`**, `16549(andidate)`, `29(>)`, `198(\n)`, `3291(patch)`, `853(_b)`
   - 현행 `gate.py:167-170`은 `<tool_call>(248058)` 직후 게이트를 닫고, `pilot_v2_live.py:239`는 `</think>` 직후 첫 1토큰(`248058`)에만 bias를 적용했다. 또 `<function=` 접미사를 기다리면 `=read`의 첫 선택을 놓친다.
2. **오프라인 다중 행 수집·적용 및 `h_base` 분리 부재**:
   - `strata_c6f6427d_fn_sidecar.patch:86,145,256`은 오프라인 첫 greedy 1행만 지원하고 `head_mixed_`를 제자리 보정한 뒤 덤프한다. adapter-on 수집 시 pre-adapter `h_base`와 post-adapter 행동 확률을 분리하지 않으면 다음 학습 라운드에서 이중 보정이 발생한다.
3. **OFF 경로의 `bitplane` 분기 비대칭**:
   - `strata_c6f6427d_fn_sidecar.patch:130-134`가 `fn_full_logits = fn_sidecar_.loaded()`로 bitplane을 끄므로, 어댑터 로드 상태의 `scale=0` 요청이 unloaded 요청과 다른 head 경로를 탈 수 있다.
4. **DPO/GRPO 분모 및 근사 한계**:
   - `train_sidecar.py:428,480`은 단일 분기 1토큰 DPO 및 후보 내부 softmax GRPO이며 CLI가 교사 shard를 강제한다. fixed `OTHER` 버킷은 후보 밖 head 행 이동($R_\theta$)과 $T \neq 1$, top-p 지지집합 $S_p$를 복원하지 못한다.
5. **평가기·패치 간 순환 조건 및 표본 제약**:
   - `eval_harness.py:212`는 MTP 지표를 필수로 요구하고 `strata_c6f6427d_fn_sidecar.patch:259`는 MTP를 거부한다. 또한 `eval_harness.py:84`의 동률 하한식(`-100(1-0.05^{1/n})`)상 `-0.5pp`에는 598쌍, `-1.0pp`에는 299쌍이 필요하다.

---

## 2. 확정 아키텍처 계약

### 2.1 Gate DFA v2 + 허용 도구명 문법 제약 (기본 `ACTION_ONSET = OFF`)
- **기본 무열화 전략**: `tools=True, tool_choice=auto` 세션이라도 **기본 모델이 구조적 `<tool_call>`을 확정하기 전까지는 개입을 `0.0f`로 유지**한다(`ACTION_ONSET`, `TURN_START`, `POST_TOOL`, `THINK_EARLY` 모두 기본 OFF). 이로써 `tools=True` 상태의 일반 텍스트 질문에서 불필요한 응답 열화를 원천 차단한다.
- **개입 이벤트 (v1 핵심)**:
  1. **`FUNC_START`**: `in_tool_call` 상태에서 `<function` (`1628`) 소비 **직후 행**부터 `>` 소비 전까지 개방(어댑터 개입 상한 `W_func = 4`). `=read`(1토큰)와 `=`+`apply`(2토큰) 경쟁을 모두 포괄.
  2. **`PARAM_KEY` / `PARAM_VALUE`**: `in_tool_call` 상태에서 `<parameter` (`15704`) 소비 직후 키 선택 및 `>\n` 이후 짧은 구조화 인자(패치/코드 본문·미지 문법은 닫힘)를 별도 이벤트로 분리.
  3. **`ACTION_ONSET` / `THINK_EARLY` *(Ablation 전용)***: 기본 OFF. 별도 ablation에서 `tools_on_general`·`tools_on_long_context` 가드레일과 순이득을 모두 통과할 때만 개방.
- **허용 도구명 문법 제약 (Trie)**:
  - 스칼라 게이트·KL·norm cap(`ρ=0.25`)만으로는 `FUNC_START`에서 비문법 토큰 순위 역전(`0.25 ||h|| ||w_a - w_b||`)을 구조적으로 막을 수 없다.
  - 따라서 요청별 허용 도구명으로 바이트 단위 trie를 구성해 이름 종료 `>`까지 유효 전이만 남긴 뒤 top-p를 계산하며, **rollout·replay·배포에 동일 제약을 적용**한다(`base+제약` vs `adapter+제약`으로 제약 자체 이득과 어댑터 이득 분리).
  - Speculative(`spec=4`) 실행 시 DFA 상태(분할 중인 태그·키·예산)와 문법 trie 상태를 함께 복제·롤백하고 실제 방출 토큰만 1회 커밋한다. 함수명 위반 1건 이상은 구현 실패로 간주하며, 전체 호출은 독립 파서로 요청당/시도당 malformed 비율을 함께 기록한다.

### 2.2 학습 목적함수: Chunked Exact Full-Vocab Head (fixed `OTHER` 폐기)
- **정확한 전 어휘 DPO**:
  - `h_base` (`f16`/`f32[2560]`)와 역양자화된 Q6_K `W_head` (`[248320, 2560]`, FP16 **1.184 GiB**)를 32,768행 청크(**160 MiB/청크**)로 스트리밍해 FP32 누산 전 어휘 log-softmax를 계산한다(배치 16 기준 head 투영 1회 `20.34 GFLOPs`, 전체 forward+backward ~`81.37 GFLOPs`, 배치 16 전체 FP32 로짓 `15.16 MiB` → 히카리 실측 스텝 시간·allocator peak 검증 선행).
  - 도구 응답은 행동 합에서 제외하며, 각 궤적 자신의 정확한 prefix에서 추출한 **pre-adapter `h_base`**를 사용한다:
    $$S(y)=\sum_{t\in\text{ON 행동}}\log\frac{\pi_\theta(a_t\mid u_t)}{\pi_{\text{ref}}(a_t\mid u_t)},\qquad \mathcal{L}_{\text{DPO}}=-\log\sigma\!\big(\beta\,[S(y^+)-S(y^-)]\big)+\lambda_{\text{KL}}\overline{\text{KL}}+\lambda_{\text{nb}}\|\delta(h_{\text{nb}})\|_2^2$$
  - **길이 정규화 금지**: `len_norm`은 조기 `finish`를 막지 못한다. 합산 로그비를 고정하고, **유효 제출 + 독립 hidden tests 전부 통과**를 1차 성공 조건으로 두며 효율은 양쪽 성공 쌍 간 2차 선호로만 사용한다.
- **GRPO 개방 전 필수 Replay 감사**:
  - top-p 지지집합 $S_p$, 온도, 제약, 패널티 적용 순서가 네이티브 Strata sampler와 정확히 일치해야 `old_logprobs` 대비 초기 ratio 왜곡이 없다.
  - 영점 및 **비영점 old adapter** 모두에서 실제 rollout을 replay해 ① 선택 토큰 지지집합 이탈률, ② $|\Delta \log p|$ 분위수·최댓값, ③ 업데이트 전 clipping 경계 초과율을 측정하고, 고정 허용 오차를 통과할 때만 GRPO를 개방한다(실패 시 DPO까지만 진행하거나 검증된 Q8 모사 / `top_p=1` 전용 수집으로 전환).
  - 그룹 보상은 동일 시작 상태의 **에피소드 단위**로 정규화한다.

### 2.3 실전 벤치마크 설계 (2지선다 소거법 배제)
- 기존 `pilot/v2`는 엔진·상태 전이 회귀 자산으로 보존한다(공정 탐색 비교 시 별도 버전으로 `BUDGET=6`).
- **Gate-1 / Gate-2 개발·선택용 벤치마크 (최소 6개 독립 과제군 × 4개 인스턴스 = 24개, 로컬 Python 멀티파일 저장소)**:
  1. 후보 메뉴(`patch_a`/`patch_b`) 금지 → **실행 가능한 소스 diff 제출**.
  2. **관측 없이 항상 이기는 고정 행동 불가 검증**: 초기 요청·보이는 구현은 같지만 조사 도구로 읽는 계약/테스트가 충돌하는 쌍둥이 인스턴스를 포함해, 빈 패치 실패·참조 패치 성공·반대 인스턴스 패치 실패를 CPU에서 자동 검증.
  3. 같은 저장소·버그 템플릿·쌍둥이 인스턴스는 동일 split에 묶어 누수 차단; 30~70% 난도 선별은 개발용 별도 시드에서만 수행하고 최종 test는 baseline 성적으로 선별 금지.
  4. 별도 읽기 전용 채점기가 깨끗한 체크아웃에 허용 소스 diff만 적용해 hidden tests 실행(hidden 출력은 rollout에 비노출).

### 2.4 평가 및 OFF 항등 계약 분리
1. **`off_identity` (공학적 불변식, 성능 suite와 독립)**:
   - `tools` 없음 또는 `tool_choice=none`이면 원래 head(`bitplane` 포함)·sampler·MTP 경로를 그대로 보존한다.
   - Gate-4B에서 short/long, Vision, MTP, mixed batch, 직전 ON 요청 슬롯 재사용을 포함해 `loaded` vs `unloaded`의 로짓·토큰·accept/rollback **1바이트 무차이**를 검증한다.
2. **`tools_on_general` & `tools_on_long_context` (사전 배정 통계 가드레일)**:
   - 실행 전 사용자 의도/유형으로 배정(직접 답변, 호출 오인 유도 질문, 도구 이력 포함 장문)하고 정답률과 불필요 호출률을 기록한다.
   - 배포 판정은 독립 과제 단위의 사전 지정 paired 단측 95% 하한(`≥ -0.5pp` / `≥ -1.0pp`; 필요 시 보수적 exact 상한 $-100 U_L$)을 여러 점검창에 걸쳐 고정 분모로 누적해 판정하며, 표본 부족은 `INCONCLUSIVE`로 처리한다(seed 반복·OFF 항등 20건으로 분모 대체 금지).

---

## 3. 최종 합의 실행 로드맵 (Gate-0 ~ Gate-4C)

| 단계 | 실행 계약 및 산출물 | 통과 · 중단 기준 |
|---|---|---|
| **Gate-0** *(인프라 선행)* | 실제 고정 토큰열 기반 Past-Only DFA v2(`FUNC_START`, `PARAM_KEY/VAL`, `ACTION_ONSET=OFF`) + 요청별 도구명 trie + speculative 롤백 구현. Strata 오프라인 **다중 행 캡처·적용** 및 **pre-adapter `h_base` / post-adapter 행동 logprob 분리** 구현. | 동일 prefix에서 행 위치·허용 토큰·행동 확률이 직렬/추측 양쪽에서 재현될 것. (현 1행 greedy 패치만으로는 불가.) |
| **Gate-1** *(27B 교사 판정)* | `pilot/v2`는 회귀 보존. 실전 개발 벤치(24과제)에서 동일 문법 제약·예산으로 `Base`, `G0`, `27B 직접 개입`, `G0+27B` 비교(고정 궤적 일괄 채점 → 선택 변화 분기만 적응형 replay). | 27B가 hidden 통과 순승 및 `G0` 대비 추가 이득을 일관되게 입증하면 Track A(교사 증류) 유지. 동률·악화·비용 한도 내 신호 부재 시 교사 경로 중단 → Track B(자가학습) 전환. |
| **Gate-2** *(상한 진단 & 학습)* | 3단계 인과 분해 실측: ① 올바른 단일 행동 강제 복구율 → ② 동일 norm cap 자유 $\delta h$ oracle + 네이티브 Q6_K/Q8 재검증 → ③ 공유 `r=512` full-vocab DPO의 held-out 복구·역전 손실(`shuffle` 대조 포함). GRPO는 비영점 replay 통과 후 개방. | 신규 성공 건수와 기존 성공 역전(회귀) 건수를 함께 판정. ① 낮음→개입 위치 재검토, ② 낮음→head 인터페이스 재검토, ② 높고 ③ 낮음→데이터·표현·rank 재검토. |
| **Gate-3** *(조건부 확장)* | `r=512` (5.35 MiB) 기본 유지. 네이티브 oracle 성공 + 공유 어댑터 사건 간 간섭 확인 시에만 `r=1024` 또는 Multi-Event Bank 비교. | held-out 순이득이 재현된 확장만 채택. Layer 47 LoRA는 기존 단계 실패 + 층별 probe 우위 + KV 비열화 계약 3조건 모두 충족 시에만 연구 개방. |
| **Gate-4A** *(오프라인 효능)* | 미접촉 독립 과제(개발 24개 비재사용)에서 운영 예정 정책의 오프라인 paired `pass@1` 평가. | 상대 개선 단측 95% 하한 **≥ +5%**, 목표 **+10%**, 함수명 위반 0건. *(이 단계는 MTP 미요구 → 순환 조건 해소.)* |
| **Gate-4B** *(격리 운영 통합)* | 격리 `--serve`에서 256K·Vision·MTP(`spec=4`)·`GraphHeadPlan`/`WindowRef`(45 KiB Q8 보존)·문법 trie·OFF 원경로 보존 통합 및 복구 리허설. | `off_identity` 1바이트 무차이(위반 시 실패), `decode tok/s` 손실 **≤ 5%**, `MTP` 수락률 비 **≥ 0.90**, ON replay 정합성 통과. |
| **Gate-4C** *(최종 배포 판정)* | 4A와 4B의 정책·빌드 일치를 확인하고, 고정 분모 `tools_on_general` / `tools_on_long_context` 독립 판정을 결합. | `tools_on_general ≥ -0.5pp`, `tools_on_long_context ≥ -1.0pp` 및 모든 운영 가드레일 충족 시 배포. 표본 부족 시 `INCONCLUSIVE`. |

---

## 4. 히카리 운영 제약 하 실행 수칙
- **점검창 단위 분할**: 단일 점검창은 짧은 paired rollout 실측(준비·prefill·decode·도구 왕복 포함)으로 처리량을 잰 뒤 완료 가능한 고정 shard 단위로 분할 실행한다.
- **무중단 시간 분리**: 운영 서빙 가동 중에는 CPU 채점·벤치마크 반증 검증·교사 일괄 채점(Google Colab)만 수행한다. `conversation-cache-mib` 축소는 호스트 RAM 항목이며 GPU 여유량으로 합산하지 않는다.
- **자동 복구**: 모든 히카리 점검창은 systemd 복구 타이머와 256K·Vision·MTP 정상 `/health` 복구 확인을 포함한다.
