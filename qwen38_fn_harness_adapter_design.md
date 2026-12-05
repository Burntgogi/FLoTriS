# Qwen 3.8 Flash Next (FN) 하네스 어댑터 호환성 점검 · 성능 향상 설계 · 적용 어댑터 명세 (v2.0)

> **버전 이력**
> - `v1.0`: 초기 호환성 감사, 4대 계층 추가 설계, 5회 브레인스토밍, 재귀점검 및 적용 어댑터 초안.
> - `v2.0`: `codex/gpt-6.2-astra` (`xhigh`) 및 `codex/zai-glm-5-3` (`low`, 카탈로그 제한) 기술 리뷰와 `transformers`/`peft`/`llama.cpp`/`vllm` 원본 소스 실측 검증을 반영한 개정판.
>
> **참고 원문**
> - Hugging Face Blog: [Introducing harness adapters: adapt your favorite model to your harness to improve performance and cost](https://huggingface.co/blog/harness-adapters-at-scale)
> - Reference Adapter: [`harness-hub/Qwen3.8-27B-super-adapter`](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter)
> - Target Base Model: [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`model_type: qwen4_exp`)

---

## 1. Qwen 3.8 FN 설치 개조 가능성 점검 (호환성 감사)

### 1.1 핵심 결론
1. **기존 `Qwen3.8-27B-super-adapter` 가중치 파일의 직접 설치/개조(Key Remapping, Shape 변환): 불가능.**
   - 아키텍처(`qwen3_5` vs `qwen4_exp`), 레이어 수(64 vs 48), 히든 차원(5120 vs 2560), 어텐션 구조(Dense Gated Attn vs QSA), MLP 구조(Dense SwiGLU vs 512-Expert MoE + Shared Expert), 잔차 스트림(단일 Residual vs 4-Branch Gated Residual)이 모두 불일치한다.
   - 기존 `27B-super-adapter` 실측 텐서(512개, `r=96, alpha=192, F32`)는 64× Dense MLP + 16× Full Attn으로만 구성되어 있으며, 전체 층의 75%를 차지하는 `linear_attn` (Gated DeltaNet) 업데이트가 **0개**다.
   - *크로스-아키텍처 초기화(회귀/투영)에 대한 보완 판단*: 단순 차원 절단(`A_old[:, :2560]`)은 기저 불일치로 무효하다. 이론적으로는 짝지은 입력에서 27B 어댑터 전후 활성 차이를 FN 저랭크 초기값에 회귀(functional distillation init)하는 방법이 존재하나, 비용 대비 ROI가 낮아 채택하지 않고 **훈련 전용 태스크 기반 행동/RL 학습**을 우선한다. (`Swift-1.5` 전이 사례는 `Qwen3.8-27B` 동일 체크포인트 파생 모델에 대한 단일 커뮤니티 보고다.)
2. **하네스 어댑터 방법론·RL 환경·파이프라인을 개조해 FN 전용 어댑터를 새로 구축·설치하는 것: 가능.**
   - 단, `harness-hub/harness-adapters-trajectories`는 **최종 평가 궤적 버킷**이므로 학습 데이터로 절대 사용해서는 안 된다(벤치마크 오염). 훈련 전용 환경(`scale800-harbor`, `termgrade-train-harbor`, `agentic-coding-envs`)만 격리 사용한다.

### 1.2 아키텍처 및 텐서 구조 정밀 비교 (실측 기반)

| 항목 | `Qwen/Qwen3.8-27B` (원 어댑터 기반) | `Qwen/Qwen3.8-Flash-Next` (타깃 모델) | 호환 여부 |
|---|---|---|---|
| Architecture / `model_type` | `Qwen3_5ForConditionalGeneration` (`qwen3_5`) | `Qwen4ExpForConditionalGeneration` / `Qwen4ExpForCausalLM` (`qwen4_exp`) | 불일치 |
| 체크포인트 / 파라미터 규모 | Dense 27B (~54 GB BF16) | 총 ~360 GB BF16 (본체 MoE 125B [6B active] ~250 GB + PLE 51B ~102 GB + MTP 4B ~8 GB) | 불일치 |
| `num_hidden_layers` | 64 (48 GDN + 16 Full Attn) | 48 (36 GDN + 12 QSA Full Attn) | 불일치 |
| `hidden_size` | 5120 | 2560 | 불일치 (2배 차) |
| 잔차 스트림 | 단일 Residual + RMSNorm | **Gated Residual** (4-branch Hyper-Connections, `hc_count=4`, `hc_lowrank=320`, 폭 10240) | 완전 불일치 |
| Full Attention (`self_attn`) | Gated Dense Attn (`24Q/4KV`, `d=256`, `swish` gate)<br>`q_proj [12288,5120]`, `k/v [1024,5120]`, `o [5120,6144]` | **QSA** (Micro-block Sparse Attn + Indexer `budget=2048`, `24Q/2KV`, `d=256`, `sigmoid` gate)<br>`q_proj [12288,2560]` (`[q\|gate]` 결합), `k/v [512,2560]`, `o [2560,6144]`, `indexer.index_qk_proj [640,2560]` | Shape·메커니즘 불일치 |
| Linear Attention (`linear_attn`) | GDN (`48V/16QK`, `d=128`) — **기존 어댑터 0개** | GDN (`48V/16QK`, `d=128`, 표준 `nn.Linear` 확인 완료)<br>`in_proj_qkv [10240,2560]` (`2048+2048+6144`), `in_proj_z [6144,2560]`, `out_proj [2560,6144]`, `in_proj_a/b [48,2560]` | `hidden_size` 다름 / 기존 어댑터 미포함 |
| MLP / FFN | Dense SwiGLU (`intermediate=17408`) | **512 Routed Experts (`top_k=10`, `d=640`) + 1 Shared Expert (`d=640`)**<br>Routed: 3D fused `mlp.experts.gate_up_proj [512,1280,2560]`, `down_proj [512,2560,640]`<br>Shared: `mlp.shared_expert.{gate,up,down}_proj` (`nn.Linear`) + `mlp.gate [512,2560]` + `mlp.shared_expert_gate [1,2560]` (sigmoid gate) | 3D Fused·구조 전부 불일치 |
| Tokenizer | `Qwen2Tokenizer`, `vocab_size=248320`, `max_len=262144` | `Qwen2Tokenizer`, `vocab_size=248320`, `max_len=262144` | 토크나이저 계열 동일 |

---

## 2. Qwen 3.8 FN 설치를 위한 추가 설계 검토

### 2.1 PEFT / 타깃 모듈 계층 (`qwen4_exp` 원본 코드 실측 반영)
- **`modeling_qwen4_exp.py` 실측 확인**:
  - `Qwen4ExpTextGatedDeltaNet`: `in_proj_qkv`, `in_proj_z`, `out_proj` 모두 표준 `nn.Linear(bias=False)` 확인 완료 → PEFT LoRA 직접 부착 가능.
  - `Qwen4ExpTextQSAIndexer`: 내부 투영은 `index_qk_proj` 단일 선형층(`q_proj/k_proj/v_proj` 미존재).
  - `Qwen4ExpTextSparseMoeBlock`: `shared_expert`는 표준 `nn.Linear` 3종(`gate/up/down_proj`)이나, 출력에 `F.sigmoid(shared_expert_gate(x))`가 곱해진다.
  - `Qwen4ExpForConditionalGeneration` vs `Qwen4ExpForCausalLM`: 체크포인트 인덱스에는 `model.language_model.layers.<N>.*`와 `mtp.layers.0.*`가 함께 들어 있으며, 기본 HF 로더는 `mtp.*` 키를 무시한다.
- **PEFT 매칭 규칙 실측(`peft/tuners/tuners_utils.py`) — v1.0 결함 수정**:
  - PEFT에서 `exclude_modules`는 **단일 `str`일 때만 `re.fullmatch` 정규식**으로 평가되며, `list`일 때는 exact 또는 `.suffix` 문자열 비교만 수행한다. 따라서 `list` 안에 `".*mtp.*"` 같은 regex를 넣으면 제외가 전혀 동작하지 않는다.
  - 또한 `target_modules`와 `exclude_modules`를 분리하기보다, **본체 48층 경로를 명시하는 단일 regex 문자열(또는 명시적 모듈 경로 허용 목록)**을 사용하고, 주입 직후 정확히 300모듈 / 600 A·B 텐서 / `requires_grad` / 저장·재로드 무결성을 코드로 assertion 해야 한다.
- **Dense-Spine-Only 원칙 & 동결 모듈 간접 드리프트 모니터링**:
  - 타깃: 36L `linear_attn` + 12L `self_attn` + 48L `mlp.shared_expert` (변경되는 본체 가중치 **2.91B = 125B 백본의 2.33%, 176B 전체의 1.65%**).
  - 동결: `mlp.experts.*` (120.8B), `mlp.gate`, `shared_expert_gate`, `self_attn.indexer.*`, `ple.*` (51B), `hyper_connection.*`, `in_proj_a/b`, `mtp.*`, `vision*`.
  - **중요 주의**: 라우터·인덱서·게이트 가중치를 동결해도 상류 은닉 상태가 변하므로 실제 선택되는 expert·sparse block·shared gate 값은 간접적으로 변한다. 학습 중 **expert top-10 중첩률, `shared_expert_gate` 출력 분포, 장문 근거 회수율**을 반드시 계측해야 한다.

### 2.2 학습 인프라 및 MoE-Safe RL 계층 (현실성 보강)
- **인프라·메모리 현실성 (v1.0 맹점 수정)**:
  - 6B active는 토큰당 FLOPs 수치일 뿐, **동결된 120.8B routed experts도 상류 LoRA까지 입력 그래디언트를 역전파해야 하며 전체 체크포인트는 ~360 GB BF16**(본체 250 GB + PLE 102 GB + MTP 8 GB)이다.
  - 특히 공개 Transformers `Qwen4Exp` QSA 참조 구현은 query 루프와 `[B, L, L+1]` bool 마스크를 사용해 `B=1, L=131072`에서 **마스크 한 장만 ~16 GiB**를 소비한다.
  - 따라서 131K AsyncGRPO 직행은 비현실적이다. **단계적 확장 절차**를 강제한다:
    1. 멀티-GPU(예: 8×H100/H200 또는 4×B200 이상, FSDP/EP 분산) 또는 오프로딩 프로파일링으로 **단기 컨텍스트(16K→32K) 순전파·역전파 메모리/시간 계측** 선행.
    2. 64K~131K 확장은 희소 backward 커널 + activation checkpointing + 통신 예산 검증 후 진행.
- **PLE 102 GB 오프로딩 수정**:
  - 102 GB 전체 `pin_memory`는 호스트 OS 메모리 고갈 위험이 크다. **NUMA 로컬 호스트 메모리 테이블 + 제한된 pinned 전송 버퍼**를 두고, prefill 시 중복 n-gram 행 제거(dedup) + 일괄 gather를 적용한다. (디코드는 다음 토큰 확정 후 조회 가능하므로 prefill 처리량과 decode p95를 분리 계측.)
- **동기 정책 재생 시험(Sync Policy Replay) 선행**:
  - AsyncGRPO 및 TIS/GSPO 도입 전에, **동일 어댑터 버전·동일 토큰 ID·동일 템플릿/샘플러**로 롤아웃 엔진이 생성한 응답을 trainer가 재계산하여 assistant 생성 토큰만의 logprob 차이 분위수와 유효표본크기(ESS)를 먼저 측정한다(도구 출력·프롬프트·패딩은 손실 마스킹). 이후 정책 버전 지연 상한(staleness cap)과 폐기 조건을 설정한다.

### 2.3 추론·설치 엔진 계층 (vLLM / llama.cpp / Strata 실측 반영)
- **vLLM**:
  - 공개 NVIDIA 구현(`vllm/models/qwen4_exp/nvidia/model.py`, `qsa.py`)에 `SupportsLoRA` 및 `in_proj_qkvz`, `qkv_proj`, `gate_up_proj` 매핑이 이미 존재한다.
  - 단, 양자화 방식에 따라 `indexer` 투영이 QKV에 결합되는 슬라이스 케이스 및 TP 분할 정합성을 작은 식별 델타로 HF logits와 비교 검증해야 한다. 다중 specialist 동시 서빙 시 `--max-lora-rank` 외에 `--max-loras`를 별도 지정해야 한다.
- **`llama.cpp` (`qwen4exp`)**:
  - `src/models/qwen4exp.cpp` 실측 결과, Dense Spine/GDN/QSA/Shared Expert/HC/PLE/MTP 전반에 `build_lora_mm(...)`이 **이미 전면 배선**돼 있다!
  - **2가지 실전 함정 (반드시 회피 필요)**:
    1. **전역 `lora_alpha` 나누기 문제**: `convert_lora_to_gguf.py`는 전역 `lora_alpha` 하나만 GGUF에 기록하고 런타임(`llama-adapter.h`)은 각 텐서의 실제 rank로 나눈다. 비균일 랭크(`r=32/alpha=64` + `r=64/alpha=128`)를 그대로 변환하면 shared expert 배율이 기대값 `128/64 = 2.0` 대신 `64/64 = 1.0`(절반)으로 왜곡된다! → **MVP는 균일 랭크(`r=32, alpha=64`) 채택**, 비균일 랭크 사용 시 변환 단계에서 상대 스케일을 `B` 행렬에 사전 흡수.
    2. **Fused GGUF (`wqkv_z`) 결합 제약**: `in_proj_qkv`와 `in_proj_z`가 `wqkv_z`로 융합된 GGUF 파일에서는 서로 다른 A 행렬의 행 결합이 거부될 수 있다.
- **Strata (v1.0 "즉시 패치" 판정 철회 및 수정)**:
  - 단일 GGUF/Strata-pack에서 텐서 정밀도를(IQ3→Q8_0) 변경하면 뒤쪽 전체 텐서 오프셋과 정렬이 바뀌고, 하드링크는 파일 단위라 부분 패치가 즉시 성립하지 않는다. 또한 이미 IQ3로 양자화된 spine을 역양자화해 Q8_0으로 다시 저장해도 소실된 정밀도는 복구되지 않는다.
  - **수정된 MVP 1차 배포 전략**: **원본 BF16 Dense Spine에 LoRA를 정적 병합 → Mixed-Quant(Dense Spine Q8_0 [~3.09 GB 페이로드] + Routed Experts IQ3_S/IQ4_XS) 1회 양자화 산출물 생성**. 이 단일 아티팩트는 엔진 패치 없이 **vLLM / llama.cpp / Strata 모두에서 즉시 구동**된다. 동적 LoRA 핫스왑(vLLM/llama.cpp/Strata VRAM Hook)은 단일 specialist가 실제 배포 양자화 정밀도에서 FN base 대비 이득을 입증한 뒤 Phase 2로 진행한다.

### 2.4 하네스 프로토콜 계층 (P0 최우선)
- 어댑터 학습 전에 실제 실패 세션을 고정해 **하네스 왕복 재생(round-trip replay)** — 도구 인자, 호출 ID, 병렬 도구 결과, 스트리밍 중단·재개, stdout 절단 후 재조회 — 을 점검하고, **파서·템플릿만 교정한 FN base 대조군**을 먼저 확보한다.

---

## 3. Qwen 3.8 FN 성능 극대화를 위한 5회 브레인스토밍

### Round 1 — [아키텍처 레버리지 축] Dense Spine · GDN · Shared Expert 조합 탐색
- **1-A. GDN State-Memory LoRA**: 36층 GDN(`in_proj_qkv`, `in_proj_z`, `out_proj`)에 LoRA를 붙여 멀티턴 에이전트의 단기 워킹 메모리(파일 경로, 실패 테스트, 편집 이력) 유지를 강화. *(주의: `in_proj_qkv` 단일 LoRA는 Q/K/V가 입력 기저를 공유하며, recurrent unroll 중 노이즈 축적 가능성이 있어 ablation으로 실효성 입증 필요.)*
- **1-B. Gated Residual Branch Steering**: 4-branch Hyper-Connection(`hc_count=4`, width 10240 → bottleneck 320)의 읽기/쓰기 게이트를 저랭크 적응시켜 계획·문맥·포맷 스트림 분화 가속.
- **1-C. Shared Expert + QSA 집중 타격**: 상시 통과 경로인 `mlp.shared_expert`와 장거리 참조 경로인 12층 QSA(`q/k/v/o_proj`)로 에이전트 도구 규율·편집 정밀도 주입.
- **1-D. PLE Readout Calibration**: Layer 2 `ple.{key_proj, value_proj}` 소랭크 조정.

### Round 2 — [학습·실패 복구·RL 효율 축] Failure-Recovery RFT + MoE-Safe RL
- **2-A. Failure-Recovery & Clean Teacher Warmstart**: 최단 성공 궤적만 모으면 오류 복구와 필요한 재검증이 사라진다. 동일 훈련 태스크에서 **첫 실패 시점까지의 문맥을 고정하고, 오류를 수정해 외부 테스트를 통과한 복구 궤적**을 선별 학습한다. 27B 교사 궤적이 필요할 경우 **훈련 전용 환경에서 새로 생성**하고 평가 버킷은 완전 격리한다.
- **2-B. 난이도 필터링 보정 (전패 태스크 부분 보존)**: 실제 성공률 10%인 난제도 8회 롤아웃 시 전패 확률이 $0.9^8 = 43\%$다. `pass@8=0` 태스크를 일괄 삭제하지 않고 난이도 계층별로 일부를 보존·재표집한다.
- **2-C. 모드 분리 Hybrid Thinking RL**: `thinking=off`와 `thinking=on`을 같은 GRPO 그룹에 섞지 않고 모드별 독립 그룹과 토큰 예산으로 학습하며, `preserve_thinking`·절단 응답·최종 답변 내 reasoning leakage를 별도 지표로 관리한다.

### Round 3 — [로컬 양자화·MTP 시너지 축] BF16-Origin Mixed-Quant & MTP Co-Calibration
- **3-A. BF16-Origin Mixed-Quant 병합 배포**: LoRA를 원본 BF16 Dense Spine에 병합한 뒤 Spine(2.91B, ~3.09 GB 페이로드)은 Q8_0으로, Routed Experts(120.8B)는 IQ3_S/IQ4_XS로 1회 양자화하여 로컬 VRAM과 어댑터 정밀도를 동시 확보.
- **3-B. 짝지은 양자화 Drift 계측**: 동일 IQ3/IQ4 베이스에서 어댑터 off/on 개선 폭을 BF16 베이스의 off/on 개선 폭과 직접 대조해, expert 양자화 손실과 어댑터 이득을 분리 검증.
- **3-C. MTP (Multi-Token Prediction) Speculative Co-Calibration**: 본체 어댑터 확정 및 전용 MTP 로더 확보 후, 1-layer MTP의 Dense Spine을 본체 생성 분포로 KL-distill하여 도구 호출 구간의 acceptance rate 및 end-to-end 완료 시간 개선.

### Round 4 — [QSA 장문맥 & 에이전트 컨텍스트 역학 축] 불변 검증 + 비용 상한 보상
- **4-A. Bounded Cost-Efficiency Reward (외부 불변 테스트 게이팅)**: QSA 2,048은 query별 sparse 검색 예산이므로 단일 stdout 길이에 억지 역수 패널티를 거는 대신, **외부 불변 테스트 통과(`c=1`) 시에만 상한이 있는 총 실행시간·총 생성 토큰 비용 보너스**를 부여한다. 안전 차단은 보상이 아닌 환경 하드 컨스트레인트로 처리한다.
- **4-B. Target-Module Ablation 매트릭스**: 동일 파라미터·토큰 예산에서 `(1) QSA + Shared`, `(2) QSA + Shared + GDN`, `(3) GDN/Shared 랭크 재배분` 3조건을 비교해 실측 기반으로 최적 토폴로지를 확정한다.
- **4-C. Harness-Side 왕복 정규화 및 요약**: 어댑터 외곽의 하네스 계층에서 파서 오류·도구 결과 포맷·장문 stdout 절단 후 재조회 UX를 선행 정돈한다.

### Round 5 — [멀티-하네스 합성·라우팅 축] 명시적 프로필 라우팅 & 계층별 무손실 병합
- **5-A. Explicit-Profile Primary + Schema-Fingerprint Fallback Router**: 단일 `0.5` 병합의 희석 문제(27B `pi` thinking-off −18%p)를 막기 위해, Phase 2 동적 서빙에서는 **명시적 하네스 프로필(모델 ID/헤더)**을 1순위로, tool-schema 지문을 보조로 사용해 전용 specialist를 `1.0` 강도로 라우팅한다.
- **5-B. 검증된 계층별 Super-Merge**: PEFT 기본 `cat`은 비균일 `rank_pattern`을 버리고 전역 max rank로 팽창시키므로(731.4 MB), 균일 랭크 `cat`을 쓰거나 계층별 $\sum w_i (\alpha_i / r_i) B_i A_i$ 수치 등가성을 검증하는 전용 병합 스크립트를 사용한다.
- **5-C. 실측 기반 Dynamic Alpha Sweep**: 요청별 `lora_scale` 조정은 Phase 2에서 개발셋(held-out dev) 그리드 스윕으로 이득이 확인될 때만 도입한다.

---

## 4. 브레인스토밍 결과에 대한 재귀점검 (v2.0 리뷰 반영 재검증)

### 4.1 1차 점검 — v1.0에서 발견된 치명적 결함 및 폐기/수정 내역
1. **공개 평가 궤적(`harness-adapters-trajectories`) 학습 사용 [폐기]**: 벤치마크 오염. 훈련 전용 환경에서 생성한 궤적만 사용.
2. **PEFT 리스트 regex `exclude_modules` [수정]**: PEFT 0.21.2에서 리스트 원소는 regex가 아님 → 단일 `str` fullmatch regex 또는 본체 48층 명시적 허용 목록 + 주입 후 300모듈/600텐서 자동 검증.
3. **비균일 랭크(32/64) + 표준 `cat` / `convert_lora_to_gguf` 가정 [수정]**:
   - PEFT 기본 `cat`은 `rank_pattern`을 비워 365.7M(731.4 MB)으로 팽창.
   - `llama.cpp` GGUF 변환기는 전역 `lora_alpha`만 기록해 `r=64` 모듈의 배율이 `1.0`으로 반감.
   - **조치**: Phase 1 MVP는 **균일 랭크 `r=32, alpha=64`**로 확정(호환성 100%, 3× `cat`도 정확히 `r=96` 보존). 비균일 랭크 실험 시 전용 병합기 + `B` 행렬 스케일 흡수 적용.
4. **보상 함수 결함 (`QsaConciseness` 역수, `SafeBlockRate` 비율 벌점, 호출 수 몰아넣기) [폐기/수정]**:
   - 0분모 발산, 더미 호출 희석, 단일 대형 셸 커맨드 hacking 허점 존재 → **외부 불변 테스트 통과(`c=1`) 시에만 상한이 있는 실행시간·토큰 비용 보너스**, 안전 차단은 환경 하드 컨스트레인트로 전환.
5. **Strata Delta-Patcher "즉시 적용" 및 IQ3 역양자화 정밀도 복구 가정 [철회/수정]**:
   - 단일 GGUF 오프셋 이동·하드링크 파일 단위 제약·이미 손실된 IQ3 정밀도 복구 불가 → MVP 1차 산출물은 **원본 BF16 Spine 정적 병합 → Mixed-Quant 1회 양자화본**으로 단일화.
6. **131K 학습·102 GB PLE 전체 pin_memory [수정]**:
   - Transformers QSA 참조 구현의 16 GiB bool 마스크 및 360 GB 체크포인트 역전파 현실을 반영해, **16K→32K 단기 컨텍스트·동기 정책 재생 시험**부터 단계적 확장, PLE는 NUMA 로컬 + 소형 pinned 버퍼 사용.
7. **고위험/저ROI 모듈 (`hyper_connection`, `in_proj_a/b`, `ple`, `mlp.experts`, `indexer`) [유지: 동결/폐기]**:
   - `PLE Readout [1-D]`, `GDN in_proj_a/b`, `Routed Experts LoRA`, `Indexer LoRA`는 최종 **폐기**.
   - `Gated Residual (hc)`는 Phase 2 실험 트랙 보류 유지.

### 4.2 2차 점검 — 우선순위 재정렬 (MVP 범위 축소로 실패 확률 최소화)
- v1.0은 Phase 1에 vLLM/llama.cpp/Strata 3종 엔진 동적 라우팅·패칭까지 한 번에 담아 복잡도가 과도했다.
- **v2.0 핵심 수렴**:
  - **P0 (학습 전 선행)**: 하네스 왕복 재생(round-trip replay) + FN base 파서/템플릿 교정 대조군 + FN-Qualified 훈련셋 구축(전패 태스크 일부 보존).
  - **P1 (Phase 1 MVP)**: **단일 하네스(예: `pi` 또는 주력 하네스) · 단일 Specialist · 균일 랭크(`r=32, alpha=64`) · Target-Module 3-way Ablation (`QSA+Shared` vs `+GDN` vs 랭크 재배분) → 원본 BF16 정적 병합 → Mixed-Quant(Spine Q8_0 + Experts IQ3/IQ4) 1회 양자화 배포**.
  - **P2 (Phase 2 확장)**: 단일 specialist가 실제 배포 양자화 정밀도에서 FN base 대비 짝지은 이득을 입증한 후 → 다중 하네스 specialist 학습, 명시적 프로필/지문 라우터 프록시, vLLM(`--max-loras`) / `llama.cpp` / Strata VRAM Hook 동적 핫스왑, 계층별 Super-Merge, Hybrid Thinking RL, MTP 재학습 착수.

---

## 5. 적용 어댑터 상세 설계 (`Qwen3.8-FN-Harness-Plugin` v2.0)

### 5.1 Phase 1 MVP 어댑터 토폴로지 및 파라미터 예산 (균일 `r=32, α=64` 기준)

> 균일 랭크 `r=32, alpha=64`를 기본으로 채택해 PEFT `cat` 병합 및 `llama.cpp` GGUF 변환 스케일 왜곡을 원천 차단한다. (비균일 `r=32/64`은 전용 병합·스케일 보정 하에 Ablation 3번 조건으로만 비교.)

| 계층 그룹 | 층 수 | 타깃 모듈 (본체 48층 한정) | 원 가중치 Shape | Rank (`r`) | Alpha (`α`) | Specialist 파라미터 수 | BF16 크기 |
|---|---:|---|---|---:|---:|---:|---:|
| **GDN Linear Attn** (`linear_attn`) | 36 | `in_proj_qkv`<br>`in_proj_z`<br>`out_proj` | `[10240, 2560]`<br>`[6144, 2560]`<br>`[2560, 6144]` | 32 | 64 | 34,799,616 | 69.6 MB |
| **QSA Full Attn** (`self_attn`) | 12 | `q_proj`<br>`k_proj`, `v_proj`<br>`o_proj` | `[12288, 2560]`<br>`[512, 2560]`<br>`[2560, 6144]` | 32 | 64 | 11,403,264 | 22.8 MB |
| **Shared Expert** (`mlp.shared_expert`) | 48 | `gate_proj`, `up_proj`<br>`down_proj` | `[640, 2560]`<br>`[2560, 640]` | 32 | 64 | 14,745,600 | 29.5 MB |
| **합계 (MVP Specialist, 균일 r=32)** | 48L (300모듈) | 10종 `nn.Linear` (`600 A/B 텐서`) | Touched Base: **2.91B** (1.65%) | **32** | **64** | **60,948,480** | **121.9 MB** |
| *(참고) 3× Super `cat` (균일 r=96)* | 48L (300모듈) | 표준 PEFT `cat` 100% 호환 | Routed Experts 120.8B 동결 | **96** | **192** | **182,845,440** | **365.7 MB** |
| *(참고) Ablation 비균일 32/64* | 48L (300모듈) | `shared_expert` `r=64` (전용 병합기 필요) | Touched Base: **2.91B** (1.65%) | 32 / 64 | 64 / 128 | 75,694,080 | 151.4 MB |

- **필수 선행 Ablation 3조건 (동일 토큰·파라미터 예산)**:
  1. `A1 (QSA + Shared Only)`: 12L QSA + 48L Shared Expert (`GDN` 제외) — GDN 제외 시 기준선 및 recurrent 노이즈 비교.
  2. `A2 (Full Dense Spine, 균일 r=32)`: 위 표 기준 **60.95M** — Phase 1 기본 후보.
  3. `A3 (Rank Reallocation)`: 동일 ~61M 예산 내에서 Shared vs GDN 랭크 비중 조정 비교.

### 5.2 수정된 PEFT `adapter_config.json` 명세 (정확한 단일 Regex 허용 목록)

PEFT `tuners_utils.py`의 `isinstance(target_modules, str)` → `re.fullmatch` 규칙을 이용해 **본체 48층의 300개 `nn.Linear`만 정확히 포착**하고 `mtp.*`, `vision*`, `indexer.*`, `ple.*`, `hyper_connection.*`, `mlp.gate`, `shared_expert_gate`, `in_proj_a/b`, `mlp.experts.*`를 원천 배제한다.

```json
{
  "peft_type": "LORA",
  "task_type": "CAUSAL_LM",
  "base_model_name_or_path": "Qwen/Qwen3.8-Flash-Next",
  "r": 32,
  "lora_alpha": 64,
  "lora_dropout": 0.0,
  "bias": "none",
  "target_modules": "^(?:model\\.)?language_model\\.layers\\.(?:[0-9]|[1-3][0-9]|4[0-7])\\.(?:linear_attn\\.(?:in_proj_qkv|in_proj_z|out_proj)|self_attn\\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\\.shared_expert\\.(?:gate_proj|up_proj|down_proj))$",
  "exclude_modules": null,
  "rank_pattern": {},
  "alpha_pattern": {},
  "use_rslora": false,
  "use_dora": false
}
```

**주입 직후 필수 자동 검증 게이트 (Pre-Train Assertion)**:
1. 어댑터 주입 모듈 수 `== 300`, LoRA A/B 텐서 수 `== 600`.
2. `mtp`, `vision`, `visual`, `indexer`, `ple`, `hyper_connection`, `mlp.gate`, `shared_expert_gate`, `in_proj_a`, `in_proj_b`, `experts` 문자열이 포함된 어떤 파라미터도 `requires_grad == True`가 아님.
3. `save_pretrained()` → `PeftModel.from_pretrained()` 재로드 후 동일 입력 logits 차이 `< 1e-5` (BF16 허용 오차 내).

### 5.3 학습 파이프라인 명세 (단계적 확장 · MoE-Safe RL)
1. **Stage 0 (P0) — 하네스 왕복 재생 & FN-Qualified 훈련셋 구축**:
   - 실제 실패 세션을 재생해 파서/템플릿/도구 인자/병렬 호출/스트리밍 재개 오류를 교정한 **clean FN base 대조군** 확정.
   - 훈련 전용 환경(`scale800-harbor`, `termgrade-train-harbor`, `agentic-coding-envs`)만 사용(평가 벤치마크 레포·문제 계보 및 `harness-adapters-trajectories` 버킷 완전 격리).
   - FN base로 `pass@8` 측정 → `0 < pass < 1` 태스크 주력 + `pass@8 = 0` 난제 중 난이도 계층별 일부 보존(43% 우연 전패 탈락 방지).
2. **Stage 1 — 동기 정책 재생 시험 & 실패 복구 RFT (선택)**:
   - **동기 검증 게이트**: 16K~32K 컨텍스트에서 rollout 엔진과 trainer의 assistant 생성 토큰 logprob 차이 분위수·ESS 계측 및 PLE NUMA 오프로딩(prefill dedup gather) 프로파일링 통과.
   - 실패 복구 RFT: 최단 성공 궤적만 취하지 않고, 첫 실패 이후 오류를 수정해 외부 테스트를 통과한 복구 궤적을 포함(KL anchor `β=0.05`).
3. **Stage 2 — 단일 Specialist GRPO → AsyncGRPO 확장**:
   - 1차 목표: 주력 하네스 1종(`pi` 또는 `OpenCode`)에 대해 `thinking=off`로 32K→64K→(커널 검증 후)131K 순차 확장.
   - MoE 안정화: `mlp.gate` 동결 + staleness cap(정책 지연 상한) + TIS/GSPO 클리핑 + KL anchor(`β=0.01~0.02`).
   - **수정된 보상 함수 (Bounded Gated Cost Reward)**:
     $$R(\tau) = c(\tau) + \mathbb{I}[c(\tau)=1] \cdot \lambda \cdot \operatorname{clip}\!\left(1 - \frac{\operatorname{cost}(\tau)}{C_{\text{ref}}}, \; 0, \; 1\right)$$
     - $c(\tau) \in \{0, 1\}$: 외부 불변 테스트 통과 여부.
     - $\operatorname{cost}(\tau)$: 총 생성 토큰 수 및 벽시계 실행시간의 정규화 비용(단일 셸 호출 몰아넣기 hacking 방지; 상한 `[0, 1]`로 bounded, 성공 시에만 지급, $\lambda \approx 0.10$).
     - `safeagents` 차단은 보상이 아닌 **환경 하드 컨스트레인트**로 적용하고 차단 횟수·검증 생략률은 별도 모니터링 지표로 집계.
   - 학습 중 간접 드리프트 모니터링: `expert top-10 중첩률`, `shared_expert_gate 분포`, `장문 근거 회수율`.
   - Phase 2 Thinking 혼합 시: `thinking=off` 그룹과 `thinking=on` 그룹을 **별도 GRPO 그룹**으로 분리 실행.

### 5.4 배포·설치 전략 (Phase 1 정적 단일화 → Phase 2 동적 확장)

| 단계 | 배포 산출물 | 대상 엔진 | 핵심 구현 및 검증 포인트 |
|---|---|---|---|
| **Phase 1 (MVP)** | **원본 BF16 Spine 정적 병합 → Mixed-Quant(Spine Q8_0 [~3.09 GB] + Experts IQ3_S/IQ4_XS) 1회 양자화본** | **Strata / llama.cpp / vLLM** (엔진 수정 0) | 단일 하네스 specialist 우선 검증. 대상 Strata/llama.cpp 빌드에서 실제 로드 및 HF 기준 logits 정합성 확인. |
| **Phase 2 (동적 확장)** | **멀티 Specialist LoRA + 명시적 프로필(주) / 지문(보조) Router Proxy** | **vLLM** (`--enable-lora --max-lora-rank 128 --max-loras N`)<br>**llama.cpp** (`qwen4exp.cpp` `build_lora_mm` 활용)<br>**Strata VRAM Hook** (별도 기능 개발) | - vLLM: TP=1 및 배포 TP에서 indexer-QKV 슬라이스 logits 검증.<br>- llama.cpp: unfused GGUF 기준 또는 `wqkv_z` 독립 델타 변환 검증.<br>- Strata Hook: fused gate 이전 델타 합산 + 어댑터별 KV/GDN 상태 격리 + 병렬 요청 검증. |
| **Phase 2 (후속)** | **Super-Adapter (`cat`) & MTP Co-Calibration** | 정적 단일 배포 / 장문맥 고속 추론 | 균일 `r=32` → `r=96` 표준 `cat` 또는 계층별 수치 등가 병합 검증. MTP 전용 로더 확보 후 수락률+총 태스크 완료시간 측정. |

### 5.5 검증 및 회귀 테스트 매트릭스 (분모 고정 · 짝지은 평가)

| 검증 축 | 측정 프로토콜 | 통과 기준 (Pass Gate) |
|---|---|---|
| **파서·템플릿 대조군 (P0)** | 동일 FN base에서 파서·템플릿만 교정한 clean baseline 측정 | 어댑터 이득이 단순 하네스 버그 수정이 아님을 분리 증명 |
| **In-Harness 코딩/터미널** | SWE-bench Pro (hard 51, 1문제 ≈ 1.96%p), Terminal-Bench 2.1 — **동일 문제·동일 시드** | ① pass@1 짝지은 신뢰구간(paired CI) 유의미 개선<br>② **전체 시도 비용 / 성공 건수** 개선<br>③ 양쪽 모두 성공한 교집합(paired intersection)의 시간·토큰 절감 |
| **양자화 Drift (짝지은 비교)** | `(IQ3/IQ4 base off vs on)` 개선 폭 vs `(BF16 base off vs on)` 개선 폭 | 동일 저비트 베이스 대비 어댑터 순이득의 실질적 재현 확인 |
| **동결 계층 간접 드리프트** | Expert top-10 중첩률, `shared_expert_gate` 분포, 64K~256K NIAH/Repo-QA | 장문 근거 회수율 열화 ≤ 1%p, expert collapse 없음 |
| **OOD & Thinking 안전성** | AutomationBench (300 tasks), Thinking-on(`xhigh`) & off 분리 평가 | OOD pass@1 하락 ≤ 2%p, `preserve_thinking` / 잘린 응답 / 최종 답변 추론 누출 회귀 없음 |
| **개발셋 / 평가셋 분리** | 하이퍼파라미터·랭크·알파·병합 가중치 스윕용 dev셋과 최종 eval셋 엄격 분리 | 최종 벤치마크 과적합(data leakage) 0건 |
