# Strata 유지 전제: `Qwen3.8-27B-super-adapter` 개조를 통한 `Qwen3.8-Flash-Next (FN)` 성능 개량 방안 심층 검토안

## 0. 고정 제약 조건 및 실측 팩트
- **타깃 주력 모델**: `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp`, 125B MoE [512 experts top-10 + 1 shared expert, 6B active] + 51B PLE N-gram at Layer 2 + 4B MTP, 48L = 36 GDN + 12 QSA, `hidden_size=2560`, 4-branch Gated Residual `hc_count=4`).
- **보유 소스 어댑터**: `harness-hub/Qwen3.8-27B-super-adapter` (`Qwen/Qwen3.8-27B`, `qwen3_5`, Dense 27B, 64L = 48 GDN + 16 Full Attn, `hidden_size=5120`, 단일 Residual). 실측 텐서 512개(`r=96, α=192`): 64× Dense MLP + 16× Full Attn (**GDN 0개**).
- **하드웨어 제약**: 로컬 **히카리 시스템 RTX 3090 × 2 (48 GB VRAM)** + **Google Colab 1계정 (최대 A100/H100 80GB 1장, 디스크 ~235GB)**. FN 48층 전체 역전파 학습은 물리적으로 불가.
- **엔진 제약**: `llama.cpp` 대비 토큰 생산성이 월등한 **`Niko1221/Strata` (MIT 오픈소스 C++/CUDA + Python `serve/`)** 유지가 최우선 목표.
  - Strata 소스 실측 확인: `engine/include/strata/core/logit_bias.hpp`, `engine/src/kernels/cuda/sampler.cu`, `engine/include/strata/spec/draft_source.hpp`, `engine/include/strata/core/geometries/flash_next.hpp` 등이 완전 공개돼 있음.
- **결정적 실측 팩트 (토크나이저·템플릿 100% 일치)**:
  - `Qwen/Qwen3.8-27B`와 `Qwen/Qwen3.8-Flash-Next`의 `vocab.json` (`0aa0ce0658d6`), `merges.txt` (`a494e019ca15`), `tokenizer.json` (`0997f410c57a`), `tokenizer_config.json` (`35b5ec3afea6`), `chat_template.jinja` (`9bd39df8984b`) **5개 파일이 바이트 단위로 100% 동일**.
  - 소형 모델 `Qwen/Qwen3.5-0.8B / 2B / 4B / 9B` 역시 `vocab.json` (`0aa0ce0658d6`, 248,320 어휘)이 동일(`tokenizer.json`에 특수 토큰 정의 약 1.3KB 차이 존재).

---

## 1. 후보 A — Cross-LoRA 계열 가중치 직접 변환 (`Data-Free SVD` vs `Data-Anchored Procrustes`)

### 1.1 개념
- **원본 `Cross-LoRA` (Xia et al., arXiv:2508.05232)**: 두 이종 LLM의 원 가중치 $W_s, W_t$에 대해 rank-truncated SVD로 부분공간을 정렬(`LoRA-Align`)한 뒤, 소스 LoRA $\Delta W_s = B_s A_s$를 타깃 파라미터 공간 $\Delta W_t$로 무학습 사영(`LoRA-Shift`).
- **FN 적용 시나리오**:
  - 층 대응 (4:3 비율): 27B 16× Full Attn → FN 12× QSA Full Attn (`q/k/v/o_proj`), 27B 64× Dense MLP → FN 48× `mlp.shared_expert` (`gate/up/down_proj`).
  - **개량형 (`Data-Anchored Cross-LoRA`)**: 순수 data-free SVD의 특이벡터 부호/회전 모호성을 보완하기 위해, 100% 동일 토크나이저를 이용해 소량 에이전트 코딩 텍스트(500~2,000 문장)를 27B와 FN에 **Forward-only(역전파 0)**로 통과시켜 층별 활성 정렬 행렬 $R_l = \arg\min \|H_s R_l - H_t\|_F^2$을 구한 뒤 $\Delta W_s$를 투영.
  - 변환된 FN Dense Spine LoRA를 원본 BF16 Spine에 병합 후 Strata용 Mixed-Quant로 1회 패킹(Strata 속도 100% 유지).

### 1.2 핵심 의문점 (검토 요청)
1. `qwen3_5` (Dense 64L, `d=5120`, 단일 Residual, `swish` attn gate, `intermediate=17408`) → `qwen4_exp` (MoE 48L, `d=2560`, 4-branch Gated Residual, `sigmoid` attn gate, QSA sparse attention, `shared_expert d=640` + `sigmoid(shared_expert_gate)`) 사이의 **극단적 구조·차원 차이(특히 MLP 27배 압축)**에서, `Cross-LoRA` 또는 `Data-Anchored Procrustes`로 변환한 $\Delta W_t$가 **에이전트 RL 하네스 행동(도구 호출 억제·정확도 상승)**을 실제로 보존할 수 있는가, 아니면 정렬 오차(SNR ≪ 1)로 인해 노이즈/열화가 되는가?
2. 만약 일부 모듈(예: `12L QSA o_proj` 또는 `48L shared_expert` 일부)에서만 부분적으로 작동할 여지가 있는지, 아니면 이 방향 자체가 수학적으로 막다른 길인지?

---

## 2. 후보 B — Post-Backbone Final-Hidden / `lm_head` Residual Adapter (FN 48층 백본 100% 동결 · 역전파 0%)

### 2.1 개념 (핵심 신규 제안)
- FN 48층 전체 역전파가 3090×2 + Colab에서 불가능한 원인은 125B MoE + 51B PLE + QSA 백본 역전파 때문이다.
- **대신 FN 48층 백본과 51B PLE를 100% 동결하고, 오직 마지막 출력 직전 최종 은닉 상태 $h_{\text{final}} \in \mathbb{R}^{2560}$ (Layer 47 → `hyper_connection_mixer` 출력) 위에서만 작동하는 초경량 어댑터를 학습**한다:
  - **B-1 (`lm_head` LoRA 직접 병합 — Strata 코드 수정 0줄, 오버헤드 0%)**:
    $$\ell_{\text{adapted}} = (W_{\text{lm\_head}} + B_{\text{out}} A_{\text{out}}) \, h_{\text{final}}$$
  - **B-2 (`Final-Hidden Residual MLP/Gated Adapter` — Strata C++ `lm_head` 직전 1곳 훅, ~5~10MB VRAM, <0.1ms)**:
    $$h' = h_{\text{final}} + f_\theta(h_{\text{final}}), \qquad \ell_{\text{adapted}} = W_{\text{lm\_head}} \, h' \quad (\text{또는 } \ell_{\text{base}} + g_\theta(h_{\text{final}}))$$
- **학습 방법 (3090×2 + Colab 1계정으로 100% 실행 가능)**:
  1. 훈련용 에이전트 코딩/터미널 대화(평가 벤치마크와 완전 격리된 훈련 환경 궤적)에 대해:
     - 히카리 `3090×2` (Forward-only)에서 FN의 최종 은닉 벡터 $h_{\text{final}} \in \mathbb{R}^{2560}$와 기본 로짓 $\ell_{\text{FN}}$(top-K)을 오프라인 추출·저장 (100만 토큰 ≈ 5 GB FP16).
     - Colab에서 동일 문맥에 대해 `Qwen3.8-27B + super-adapter`와 `Qwen3.8-27B-base`의 **로짓 델타 $\Delta \ell_{\text{27B}} = \ell_{\text{27B+super}} - \ell_{\text{27B}}$** (동일 248,320 vocab!)를 추출.
  2. Colab GPU(무료 T4에서도 수십 분 내 가능!)에서 $\ell_{\text{adapted}}(h_{\text{final}}) \approx \ell_{\text{FN}} + \alpha \Delta \ell_{\text{27B}}$ (KL / Top-K Logit-Delta Matching + 선택적 On-Policy Bandit/REINFORCE over `h_final`!)를 만족하도록 초경량 어댑터($\theta$)만 학습!
- **Strata 장착**:
  - B-1은 `lm_head` 가중치만 교체하므로 Strata 코드 수정 0, 속도 저하 0%, MTP 호환.
  - B-2는 Strata C++의 `lm_head` 직전 1지점에만 2-layer MLP(예: `2560→1024→2560`, 10 MB)를 꽂는 50줄 패치로 **Strata 추론 속도 99.9% 유지**.

### 2.2 핵심 의문점 (검토 요청)
1. **표현력 천장**: 48층 백본을 고정하고 최종 은닉 상태 $h_{\text{final}}$ (또는 `lm_head`)만 개조하는 어댑터가 `Qwen3.8-27B-super-adapter` 효과(도구 호출 30~60% 절감, pass@1 상승, 사전 짧은 계획 유도)의 몇 % 정도를 회수할 수 있는가?
2. **B-1 (`lm_head` 선형 LoRA) vs B-2 (`h_final` 비선형 Residual MLP)**: 단순 선형 `lm_head` LoRA는 문맥 조건부 분기(예: "지금은 도구 호출을 멈추고 패치할 때" vs "지금은 테스트를 돌릴 때")에 너무 약하지 않은가? B-2 비선형 MLP나 **LoRA-on-`h_final` + Layer 47 1층 단독 미세조정(Last-1-Layer QSA + Shared Expert + HC)**까지 확장하면 3090×2/Colab에서 여전히 가능하면서 표현력이 크게 올라가는가?
3. **MTP 호환성**: B-1/B-2를 적용했을 때 FN의 1-layer MTP가 원래 `h_final` 기준으로 draft를 뽑으므로 acceptance rate가 얼마나 떨어질지, 그리고 `mtp`의 `lm_head`(공유 weight)에도 동일 B-2 훅을 걸면 acceptance rate를 방어할 수 있는지?
4. **치명적 오프-폴리시/분포 이동 함정**: 오프라인 teacher-forcing으로 학습한 `h_final` 어댑터가 실제 멀티턴 에이전트 자기회귀(auto-regressive) 롤아웃에서 분포 이동(exposure bias)이나 반복/붕괴를 일으킬 리스크와 방어책(예: FN 자체 롤아웃에 대한 On-Policy GRPO/REINFORCE를 **오직 `h_final` 어댑터($\theta$, 5~10M)에만** 돌리는 "Head-Only Online RL" — 백본 역전파 0%이므로 **3090×2에서 실제 온라인 RL이 가능해짐!!**).

---

## 3. 후보 C — Strata Native C++ Sampler Hook + Distilled Mini-Proxy (`Qwen3.5-2B/4B` Gated Proxy-Tuning)

### 3.1 개념
- Colab 1계정으로 `27B+super` vs `27B-base`의 로짓 델타 $\Delta \ell_{\text{27B}}$를 동일 `vocab.json`의 소형 모델 **`Qwen3.5-2B/4B` Mini-Proxy LoRA**로 증류(개조).
- Strata C++ 샘플러(`engine/src/kernels/cuda/sampler.cu`)에 훅을 넣어, **행동 결정 구간(턴 시작, `</think>` 직후, `<tool_call>` 직전, 도구 응답 직후)**에만 MTP를 일시 정지하고 Mini-Proxy(VRAM 2~4GB)의 로짓 델타를 합산(`ℓ_FN + α·Δℓ_mini`), 일반 코드 생성 구간에는 Strata + MTP 풀스피드 구동.

### 3.2 핵심 의문점 (검토 요청)
1. 후보 B(Post-Backbone Adapter + Head-Only Online RL) 대비 후보 C(Strata C++ Sampler + 2B/4B Mini-Proxy)의 실제 성능/속도/구현 복잡도 우열은 어떠한가?
2. `Qwen3.5-2B/4B`의 컨텍스트 길이·문맥 이해력 한계 때문에 32K~128K 장문 에이전트 세션에서 Mini-Proxy의 로짓 델타가 오히려 FN의 판단을 망칠(독이 될) 위험은 어느 정도인가?

---

## 4. 후보 D — Strata 무수정 외곽 플러그인 (27B-Super 정책 추출 + 2B/4B Critic / Loop-Breaker)
- Strata 코드를 전혀 건드리지 않고, 앞단 프록시에서 파서 교정·출력 축약·루프 브레이커 Critic(Colab 증류)만 운영.

---

## 5. 검토 요청 사항 (6개 질문)
1. **후보 A (`Cross-LoRA` / `Data-Anchored Procrustes`)**: `qwen3_5` 27B → `qwen4_exp` FN 직접 가중치 변환이 실제로 작동할 가능성이 있는가, 아니면 단호히 폐기해야 하는가? (구체적 수학·아키텍처 근거 제시)
2. **후보 B (`Post-Backbone Final-Hidden / LM-Head Adapter` + `Last-1-Layer` + `Head-Only Online RL`)**: 이 접근이 "Strata 유지 + 3090×2 + Colab 1계정 + 27B 어댑터 개조"라는 제약 하에서 **실제로 돌파구(breakthrough)가 될 수 있는가?** 치명적 약점과 표현력 한계, 그리고 `h_final` 추출/Strata 1지점 훅/MTP 정합성/Head-Only Online RL 설계에서 놓친 함정을 지적하라.
3. **후보 C (`Strata Sampler Hook + 2B/4B Gated Proxy-Tuning`)** vs **후보 B**: 둘 중 실제 에이전트 pass@1 및 도구 효율 개선 확률과 Strata 속도 보존 측면에서 어느 쪽이 우위인가?
4. **혹시 우리가 아직 떠올리지 못한 제5의 방법**(예: 27B 어댑터의 `A/B` 또는 행동을 이용해 FN + Strata 조합을 개량하는 더 나은 공학적 우회로 — 예: `DraftSource`/Speculative Steering, Steering Vector / Activation Addition on `h_final`, Last-N-Layer Freeze-Backbone QLoRA 등)이 있는가?
5. **최종 추천 순위 & 1주일 내 검증 가능한 최소 PoC 실험 설계** (실패 시 즉시 손절할 수 있는 Kill Gate 포함).
6. 한국어, 핵심 위주, 건조하고 객관적인 엔지니어링 조언으로 작성하라.

---

## 6. 외부 모델 교차 검토 결과 및 최종 통합 실행안 (`GPT-6.2 Astra xhigh` + `GLM-5.3 max`)

### 6.1 양 모델 만장일치 판정
1. **후보 A (`Cross-LoRA` / Procrustes 직접 가중치 변환) — 폐기 (GPU 시간 0)**.
   - 5중 구조 불일치(`d=5120→2560` 직교여공간 정보 소실, MLP 27배 압축 + `sigmoid` 감쇠, 512 routed experts 경로 부재, 4-branch Gated Residual 기입 분기 미정의, `swish→sigmoid`·QSA).
   - "토크나이저·챗 템플릿 100% 일치"는 가중치 이식이 아니라 **로짓·행동·선호 전이**를 정확하게 만드는 자산이다.
2. **유일한 돌파구 — 후보 B (`Post-Backbone h_final / lm_head Adapter`, 백본 48층 동결 · 역전파 0%)**.
   - `3090×2` (Strata 롤아웃·`h_final` 추출·평가) + `Colab 1계정` (27B±super BF16 이중 포워드·어댑터 학습)으로 100% 물리적 실행 가능.
   - **B-1 (`lm_head` 저랭크 병합)**과 **B-2 (`h_final` 비선형 Residual MLP, ~5.2M/10MB, Decision-Point Gated, sidecar 로드)**를 동일 데이터에서 비교 후 승자 채택.
3. **후보 C (`2B/4B Mini-Proxy + Sampler Hook`) — 후순위**.
   - 2B/4B 이해력 부족 + 꺼둔 구간 KV prefill 지연 + VRAM 부담. C의 "행동 결정 구간 게이트(과거 관측 구분자 기준)" 개념만 B-2에 흡수.
4. **후보 D + 정적 `logit_bias` + 프롬프트 — Day 0 공짜 기준선(G0) 병행**.

### 6.2 양 모델이 적발한 필수 반영 수정 사항
- **선행 가설 검증 (Day 2 Teacher Intervention)**: 학생 어댑터 학습 전, 실제 `27B+super` vs `27B-base` log-odds 차분을 FN 결정 지점에 직접 적용해 FN rollout이 진짜 개선되는지 먼저 검증.
- **Strata C++ 구현 주의 (`4560d03` 기준)**:
  - `verify.cpp#L3064-L3121`: fused mixer의 `xq_` Q8 직접 생성 경로에서 `head_mixed_` 훅이 무시될 수 있음 → 반드시 Q8 생성 이전에 보정.
  - `mtp.cpp#L918-L977`, `#L2615-L2656`: MTP drafter의 별도 head 버퍼 재구성 필요. MTP-off에서 먼저 확정 후 MTP-on 검증.
- **로짓 저장·캘리브레이션**:
  - 1M 토큰 full-vocab logits는 모델당 ~497GB로 저장 불가 → 결정 위치 선별 후 `FN top-K ∪ 27B+super top-K` 후보 합집합 직접 채점.
  - 온도 $\tau$ 캘리브레이션 + softmax-KL + `|Δℓ| ≤ 4 nat` 클리핑(impossible-token revival 방지).
  - B-1 전 토큰 병합 시 비경계(일반 코드·JSON 인자) 위치 `Δ=0` 대조 데이터 필수 포함.
  - 게이트는 미래 정보(`<tool_call>` 직전) 금지 → **턴 시작, 도구 응답 수신, `</think>` 등 과거 관측 구분자**로만 정의.
- **제5의 방법 추가**: 27B±super 선호 쌍 기반 **Decision-Point DPO** + **DAgger 1~2라운드 재수집** + **Head-Only Online RL**(decision 토큰 한정, KL 앵커, `success-conditioned` 보상).

### 6.3 통합 7일 PoC 및 Kill Gate

| 일정 | 핵심 작업 | 중단 / 통과 기준 (Kill Gate) |
|---|---|---|
| **Day 0~1** | Strata 디버그 탭(`h_final`/후보 logits 덤프, sidecar 로드, MTP acceptance 계측) 구현. 평가셋 동결(훈련과 저장소 격리, 40~80 태스크). 무료 기준선(**G0: 정적 `logit_bias` + 프롬프트 + D**) 측정. `α=0` 무보정 greedy 재현 검증. | 무보정 greedy 재현 실패 또는 교사 prefix ID 불일치 시 즉시 중단. G0가 목표 도구 절감 ≥50% 달성 시 ML 목표를 pass@1 개선에 집중. |
| **Day 2** | 훈련 과제에서 FN 결정 지점 수집 → Colab 27B±super(BF16 1벌, LoRA on/off)로 후보 합집합 log-odds 차분 계산 → **실제 교사 개입 rollout 검증**. | **Kill Gate 1**: 실제 27B 교사 개입조차 정적 bias를 못 넘거나 재개 rollout에서 이득 없으면 해당 행동 증류 즉시 중단. |
| **Day 3~4** | 결정 위치 + 비경계(`Δ=0`) 대조 데이터로 **B-1 (`r=4/8/16`)**, **B-2 (gated MLP, `|Δℓ|≤4 nat`)**, **상수 steering vector**, **셔플 음성 대조군** 동시 학습·비교. | **Kill Gate 2**: 정적 bias/셔플 대조군 미달, 일반 코드/JSON 오류 증가, 조기 종료 증가, 또는 도구 절감 <15% / pass@1 −1%p 초과 시 B 중단. B-2 개선이 B-1 대비 미미하면 B-1 동결. |
| **Day 5** | B-1 head 병합·재패킹(또는 B-2 sidecar) 후 **DAgger 1~2라운드 재수집** + 선택적 **Decision-Point DPO / Head-Only GRPO**(success-conditioned). MTP off/on 및 32K+ 문맥 검증. | **Kill Gate 3**: 패킹 후 log-odds 소실, 반복률 증가, 또는 MTP acceptance <85% / decode tok/s 손실 >5% 시 α 축소 또는 롤백. |
| **Day 6~7** | 미접촉 40~80개 과제 paired A/B (pass@1 승패 쌍 + paired CI, 전체 시도당 호출, 양쪽 성공 교집합 호출/시간, 조기 종료율, TTFT, tok/s, MTP acceptance). | **배포 기준**: pass@1 순손실 없음 + 전체 도구 호출 ≥10% 감소 + decode tok/s 손실 ≤5%. 전부 미달 시 **D + 정적 bias + 프롬프트**로 최종 확정. |
