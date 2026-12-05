# Qwen 3.8 FN 초경량 어댑터 최종 구현 설계서 (`FN-Ultralight-Adapter` v2.0)

> **공동 설계**: Antigravity + `codex/gpt-6.2-astra` (`reasoningEffort: xhigh`, [공동 설계 스레드](t3-thread://v2/03e47929-3c6f-4388-ba97-f2c6c4767f5f/thread:delegated-task:command%3Amcp%3Aa0627d14-19b6-40b6-b30e-a019310b5ac5%3Adelegate-task%3Afn-spec-co-design-gpt62-astra-v1))
> **목표**: `Qwen/Qwen3.8-Flash-Next` (`IQ3_S` + `Vision` + `256K` + `MTP`, Strata 서빙)의 **기본 성능을 0% 열화로 유지하면서 실전 에이전트 성능을 +5%(최소) ~ +10%(최대 목표) 끌어올리는 초경량 어댑터 및 분리 학습·배포 파이프라인**.
> **시스템 분리 원칙**: 서빙 기본은 **히카리 (`RTX 3090 × 2`)**, 교사 로짓 추출 및 학습은 **Google Colab (완전 분리 시스템)**.

---

## 1. 히카리 시스템 실측 현황 (2026-11-28 실측)

| 항목 | 히카리 (로컬 2× RTX 3090 서버) 실측 | 설계 제약 및 반영 사항 |
|---|---|---|
| **GPU / VRAM** | `RTX 3090 × 2` (각 24,576 MiB)<br>점유: GPU0 `23,222 MiB` (여유 **871 MiB**), GPU1 `23,345 MiB` (여유 **782 MiB**) | 추가 모델(2B/4B) 상주 불가.<br>**추가 peak VRAM ≤ 30 MiB** 강제 (`r=512` 실측 **5.35 MiB**, `r=1024` **~10.6 MiB**). |
| **CPU / RAM / Disk** | 16 vCPU, 1 NUMA, RAM `62 GiB` (사용 `58 GiB`, 여유 **3.8 GiB**)<br>Disk `/` 235 GiB 여유, `/media/...` 125 GiB 여유 | 스트리밍 번들 추출기 RSS 증가 상한 ≤ 256 MiB, 빌드 시 `-j1` 메모리 안전 모드. |
| **프로덕션 서빙** | `strata-ko-policy-v0.2.19-20261122` (`engine 0.1.65`, `c6f6427d`)<br>포트 `18081` (`--layer-split 25 --spec 4 --max-context 262144 --kv q4_0 --vision`) | **프로덕션(18081) 무수정 원칙**.<br>`ko_serving_policy.py`는 `tools` 존재 시 자동 OFF → FN 어댑터(agent profile 전용)와 100% 무충돌 공존. |
| **빌드 툴체인** | `CUDA 12.6.3` (`$HOME/cuda-toolkits/cuda-12.6.3`), `Ninja`, `Release`, `CMAKE_CUDA_ARCHITECTURES=86-real`, `STRATA_GEOMETRY=flash_next` | 프로덕션 동일 툴체인으로 격리 빌드 및 `sm_86` 실측 완료. |
| **모델 텐서 정밀도** | `output.weight` (`lm_head`): `[2560, 248320]`, **`Q6_K`** (`off=0`, 521 MB)<br>`output_hc_{down,up}`: **BF16**, `output_hc_norm`: **F32**<br>`mtp/rt/dense.bin`: `Q8_0` + `BF16` (111 MB), `draft_vocab.bin` (416 KB) | `lm_head`가 `Q6_K`로 고정밀 유지.<br>토크나이저·`chat_template.jinja` 5개 파일 `Qwen3.8-27B`와 바이트 단위 100% 일치. |
| **보조 노드 (2× 8GB)** | `RTX 3070 Ti 8GB + RTX 3070 8GB`, RAM 62 GiB, `IQ3_S` Strata (`8080`) | 빌드 툴체인 없음, 참고/보조 서빙 노드. |

---

## 2. Strata `c6f6427d` C++/CUDA 훅 정밀 설계 (GPT-6.2 Astra 감사 반영)

### 2.1 핵심 정합성 결함 방지 (지정 커밋 `c6f6427d` 코드 감사 결과)
1. **장치 소유권 (`verify.cpp:2802-2813`, `generate.cpp:7529-7542`)**:
   - 장치 번호를 상수로 박지 않고, **`le_ == g.n_layers && head_ && head_->loaded()`인 최종 stage verifier**가 `FnSidecarAdapter`를 소유하며 `OnDevice(device_)` 내에서 할당·업로드·해제한다.
   - `native head` 미로드 상태는 v1 로더에서 명시적으로 거부한다.
2. **기존 Fused Mixer 보존 + Masked Q8 갱신 (`verify.cpp:2836-2898`, `fused_gr.cu`)**:
   - 세 fused 분기에서 `q8_mixed`를 일괄 `nullptr`로 끄면 Q8 생성뿐 아니라 mixer 커널 선택 자체도 바뀔 수 있다.
   - 기존 fused 설정을 보존하고, **활성 행(`scale != 0.0f`)만 `head_mixed_`를 보정한 뒤 해당 행의 Q8만 재양자화**한다. 비활성 행은 `head_mixed_`와 Q8 바이트 모두 원본과 100% 비트 일치한다.
   - `kFusedGrMaxT = 8`: `head_mixed_` 인덱스는 `h0 + t`, `xq_` 인덱스는 청크 내부 `t`이므로 `h0` 이중 가산을 금지한다.
3. **CUDA Graph 실행별 `head_logits_` 유효성 복원 (`verify.cpp:2819, 2909, 3050-3076, 4187-4229`)**:
   - 지정 커밋에서는 `head_bitplane_used_`가 그래프 **캡처 시점 CPU 코드**에서 세팅되고 `ensure_head_logits()`가 `false`로 지워, 동일 그래프 재실행 시 이전 윈도 logits를 오인할 수 있는 조건부 결함이 있다.
   - 해결: 그래프 캐시 수명의 **`GraphHeadPlan`**과 단일 실행 수명의 **`WindowRef { uint64_t epoch; int rows; }`**를 분리한다.
   - bitplane이 소비한 최종 Q8 이미지를 청크 재사용 전에 윈도 행 순서로 보관(`2,880 B/행`, 16행 = **45 KiB**)해 `ensure_logits(WindowRef, first, count)`가 그대로 `native_mmvq`에 넘기도록 하여 sidecar 이중 적용과 재양자화 불일치를 원천 제거한다.
   - `sample_rows()`, `copy_logits()`, `pl_finish()`, `window_logprobs()`, penalty/bias, debug dump 모두 공통 `ensure_logits()`를 경유하며 `copy_logits(old_epoch)`는 오류를 반환한다.
4. **공통 `prepare_replay()` & 첫 응답 토큰 경로 (`verify.cpp:3506-5744`, `generate.cpp:10186-10190`)**:
   - split `prelaunch()`가 `run(pre=true)` 이전에 그래프를 발사하므로, 마지막 stage의 `prelaunch()`에서 1회 `prepare_replay()`를 호출하고 후속 `run(pre=true)`는 중복 준비하지 않는다.
   - `generate.cpp:10186-10190`의 별도 `run_head` 경로(prompt 마지막 행, cached-prefix 재개, `spec=0`)에서도 동일 sidecar가 정확히 1회 호출되도록 통합하며, 미검증 entry point에서의 adapter profile 요청은 명시적으로 거부한다.
5. **MTP v1 정책 (`mtp.cpp:1365-1420`)**:
   - v1에서는 **target만 보정**하고 drafter(`sample_`, `dvocab_`, proposal `q`)는 유지한다. 첫 정확성 기준은 동일 sidecar의 `spec=0` target이다(greedy는 `spec=4`와 토큰열 완전 일치).

### 2.2 신규 C++ 인터페이스 규약 (`strata_patch/include/strata/core/fn_sidecar.hpp`)
- `GateRow { uint64_t request_generation; int64_t input_pos; int32_t slot; float scale; }`
- `WindowRef { uint64_t epoch; int rows; }`
- `GraphHeadPlan` (그래프별 청크 출력 계획: bitplane vs full-head)
- `prepare_replay(plan, host_rows, count, cs, out_window, err)`
- `apply_inplace(head_mixed, row_offset, rows, cs, err)` (고정 device 포인터 `d_scales_`, warm-up 후 게이트 변경 재캡처 0회, `scale==0.0f` 행은 store 전 조기 반환, `δ`는 별도 scratch에 완성 후 단일 반영)

---

## 3. 초경량 어댑터 수학 모델 · 게이트 DFA · 학습 계약

### 3.1 B-2 어댑터 수식 (Exporter & CUDA 비트 정합)
$$u = W_2 \operatorname{SiLU}\!\big(W_1 \operatorname{RMSNorm}(h; g, \varepsilon)\big), \qquad v = \text{scale} \cdot u$$
$$\delta = v \cdot \min\!\left(1, \; \frac{\rho \cdot \|h\|_2}{\|v\|_2 + \varepsilon}\right), \qquad h' = h + \delta$$
- **초기화**: `RMSNorm` gain `g = 1`, `W1` 분산 보존 초기화($\mathcal{N}(0, 1/d)$), **`W2 = 0` (Zero-Init → step 0에서 완벽한 항등 매핑 $\Delta\text{logit} = 0$)**.
- **상대 norm 캡 $\rho$**: 절대 상수 대신 `ρ · ||h||_2`를 사용해 토큰·문맥별 은닉 노름 편차에 무관하게 안전 비율 제한. (주의: $\rho$는 hidden 공간 제한이며, 전 어휘 `|Δlogit| ≤ 4`는 교사 log-odds 목표의 제한이다.)
- **Rank 전략**: v1은 **`r = 512`** (payload `5,253,120 B`, 파일 `5,253,376 B`, 실측 GPU VRAM **5.35 MiB**). `r = 512`에서 훈련·검증 decision 손실이 함께 정체하고 직접 교사 개입은 성공률을 높일 때만 `r = 1024` (`10,496,256 B`) 비교.
- **Layer 47 에스컬레이션 조건 (3종 모두 성립 시에만 별도 개방)**: ① 직접 교사 개입 > G0 AND 샘플별 자유 `δh` oracle이 행동 복원 가능, ② `r=512/1024` 모두 held-out 결정 실패 AND Layer 47 입력 probe가 `h_final`보다 우수, ③ Layer 47 입력·HC·routing 별도 수집 및 VRAM/MTP 기준 재충족.

### 3.2 Past-Only Decision-Point Gate DFA (`fn_adapter/gate.py`)
- 게이트 단위는 **다음 토큰의 분포**: 입력 행 `t`가 토큰 $x_t$를 소비한 직후 상태 $g_t = G(\text{profile}, \text{state\_after}(x_t))$로 $x_{t+1}$을 제어한다. (첫 assistant 토큰 게이트는 마지막 prompt 행에 귀속.)
- **안전 규칙**:
  1. 일반 채팅 profile은 요청 전체 `gate = 0` (기본 성능 열화 0%).
  2. 사용자·tool 본문에 인용된 `</think>`, JSON 문자열, 코드 펜스(```` ``` ````) 내부 텍스트는 전이로 인정하지 않음.
  3. 우선순위 단일 scale: **`POST_TOOL > POST_THINK > TURN_START`**.
  4. 윈도 길이 `W`: 첫 실험은 **`W ∈ {1, 4, 8}`** (최장 기간이며, 첫 action 확정 또는 JSON 인자/코드/thinking 본문 진입 시 즉시 닫힘).
  5. **Speculative Commit / Rollback**: `SpeculativeGateSession`이 확정 상태를 복사해 해당 행까지의 가정된 prefix만 소비하고, `keep = 0 / partial / all`에 맞춰 확정 입력만 commit, rejection 시 대체 토큰을 실제 소비 시점에 1회 반영. 슬롯 재사용·취소·prefix-cache 복구 시 `request_generation`과 DFA 상태를 함께 복구.

### 3.3 3-Stage 학습 계약 (히카리 ↔ Colab 분리 실행)
1. **Stage 0 (Layer 0 · G0 무료 기준선)**:
   - 파서 교정, SSE 재분할 불변성, request별 handle로 바이트 복원 가능한 stdout 축약, 동일 호출·동일 결과 반복 루프 브레이커. `base`, `G0`, `B-2`, `G0+B-2`, 정적 `logit_bias`를 동일 예산으로 비교.
2. **Stage 1 (Day-2 교사 개입 + Anchor Log-Odds 차분 증류)**:
   - 후보 합집합: `FN top-256 ∪ 27B-base top-256 ∪ 27B+super top-256` + 실제 action + 선호쌍 + 필수 제어 ID (교사-only 후보의 FN logit을 0으로 채우지 않고 정확한 head 재점수 또는 히카리 조회).
   - 고정 anchor $a$ 대비 log-odds 차분:
     $$d_i = (z^+_i - z^+_a) - (z^-_i - z^-_a), \qquad q = \operatorname{softmax}\!\left(\frac{z_{\text{FN}} + \lambda \cdot \operatorname{clip}(d, -4, 4)}{\tau}\right)$$
   - 손실: $\tau^2 \text{KL}(q \| p_{\theta,\tau})$ (`OTHER` 버킷으로 전체 log-sum-exp 질량 보존) + 원본 분포 KL + 비경계 `Δ=0` 상대 residual 크기 페널티.
   - Colab forward는 동결 `Q6_K` head와 `Q8_1` activation을 모사하고 양자화 역전파는 STE 적용 가능.
3. **Stage 2 (DAgger + Decision-Point DPO + Head-Only Online RL)**:
   - **DPO**: 동일 task/snapshot/분기 prefix에서 성공·실패 continuation의 decision 구간 log-ratio 합 $s(y) = \sum_{t:g_t>0} [\log \pi_\theta(y_t|x_{\le t}) - \log \pi_{\text{ref}}(y_t|x_{\le t})]$로 $-\log\sigma(\beta(s^+ - s^-))$ 최적화.
   - **Head-Only Online RL**: 히카리 격리 runner가 고정 `policy_hash`로 다중 궤적 수집 → Colab이 동결 `h_final` 위에서 adapter만 갱신 (stale `policy_hash` 거부, 그룹 분산 0 스킵, 성공 조건부 비용 보너스, reference KL 앵커).

---

## 4. `.fnadapter` v1 & 학습 번들 v1 규격 (256B 정렬 + 이중 CRC32C)

### 4.1 `.fnadapter` v1 바이너리 레이아웃 (Little-Endian, IEEE-754, 256B payload alignment)

| 오프셋 | 필드 |
|---|---|
| `0..7` | ASCII `FNADAPT1` |
| `8..15` | `u16 version=1`, `u16 header_bytes=64`, `u16 arch` (`1=B2_MLP_RMS`, `3=STEERING_VEC`), `u16 dtype_layout=1` |
| `16..31` | `u32 hidden_dim=2560`, `u32 rank`, `u32 gate_flags`, `u32 payload_offset=256` |
| `32..47` | `f32 default_alpha`, `f32 max_relative_delta_norm (ρ)`, `f32 rms_epsilon`, `u32 payload_crc32c` |
| `48..63` | `u64 payload_bytes`, `u32 header_crc32c`, `u32 reserved=0` |
| `64..255` | Zero padding (`192 B`) |
| `256..` | `rms_gain f32[d]` → `W1 f16[r, d]` → `W2 f16[d, r]` (`r=512`: 총 **5,253,376 B**, `r=1024`: 총 **10,496,256 B**) |

- **GPU 할당 전 전수 검증**: magic, version, header_bytes, payload_offset, header CRC32C(자기 필드 0 처리), trailing bytes=0, 곱셈 overflow, rank 허용 집합(`{512, 1024}` for B2), α/ρ/ε 유한성·범위, payload 모든 값의 `isfinite`(NaN/Inf 차단), payload CRC32C. 실패 시 기존 실행 상태 무변경.

### 4.2 히카리 ↔ Colab 학습 번들 규격
- 샤드당 64 MiB 목표 / 128 MiB 상한, pickle·object 배열 금지, little-endian `.npy` + `u64 offsets` + SHA-256 + `manifest.json` 마지막 게시 (`.partial → 크기·해시 검사 → 완료 등록`).
- 구성: `manifest.json` (tokenizer/template/head/engine/policy 해시), `episodes`, `decisions` (`h_base f16[2560]`, FN top-K, **전체 logsumexp**, selected ID, RL용 behavior logprob), `teacher_scores` (`decision_id + prefix_hash` 이중 합류 키, union ID, anchor, coverage), `head_assets` (동결 `Q6_K` head content hash 1회 참조).

---

## 5. 성과 판정 및 완료선 구분

- **주지표 (사전 고정)**: 예를 들어 기준 pass@1이 60%일 때 **상대 +5% / +10% = 63% / 66%**. paired task 차이와 95% 신뢰구간 보고; “최소 +5% 입증”에는 상대 개선 단측 하한 ≥ 5%, 일반 과제 단측 하한 ≥ −0.5%p, 장문 회수 ≥ −1.0%p, decode tok/s 손실 ≤ 5%, MTP acceptance ≥ 기준의 90%. (60~100개 파일럿에서 불확실하면 `미결` 표기.)
- **완료선 구분**:
  - **Phase A (이번 세션 완료 대상 — 모듈 1~6)**: 포맷/CRC32C/번들, DFA+Speculative Gate+G0 프록시, `fn_sidecar.cu` 상대 norm 캡+CUDA Graph 1,000회 교대 0-재캡처+`r=512/1024`, Colab 교사추출/증류/DPO/GRPO 패키지, 히카리 CUDA 12.6.3 `sm_86` 실측 + `cuobjdump` 검증 + Python↔CUDA 양방향 golden 일치.
  - **Phase B (사용자 Colab 실행 + 격리 독점 A/B 자원 필요 — 모듈 7)**: 실제 27B±super Colab 추출/학습 실행 및 동일 256K+Vision+MTP 독점 인스턴스에서의 full-model paired A/B (+5~10% 실증).

---

## 6. v2.1 확장 설계 — 히카리 `2~4 GiB VRAM` 확보 모드 & 자체 완결 / Google Colab 하이브리드 전략

> **배경**: 현재 히카리(`RTX 3090 × 2`)는 n-gram(PLE) 제외 전 가중치 상주 + `256K` 컨텍스트 + `Vision(GPU)` 구성이라 여유가 `872 / 782 MiB`이나, 컨텍스트·캐시·비전 설정 일부를 조정하면 **2~4 GiB VRAM(+ 2~4 GiB RAM)**을 추가 확보할 수 있다. 또한 보조 연산으로 **Google Colab 계정(Google Colab, Chrome Dev MCP 또는 브라우저 활용)**을 선택적으로 사용할 수 있다.

### 6.1 히카리 `2~4 GiB VRAM` 확보용 Strata 설정 조정안 (실측 기반)

현재 프로덕션 `strata-iq3_s-vision-256k.json` 대비 조정 가능한 4개 레버(필요에 따라 조합):

| 조정 항목 | 현재 프로덕션 (`256K`) | 조정안 (`131K` 어댑터/학습 공존 모드) | 예상 확보 자원 |
|---|---|---|---|
| `--max-context` / `--kv-resident` | `262144` / `32768` | `131072` / `16384` | **~0.8 ~ 1.5 GiB VRAM** |
| `--vision` (`gpu` vs `cpu`/off) | `gpu: true` (`mmproj` 866 MB + 실행 버퍼) | `gpu: false` (CPU 전환) 또는 코딩 전용 시 `off` | **~1.2 ~ 1.6 GiB VRAM** |
| `--conversation-cache-mib` / `slots` | `4096` / `2` | `2048` / `1` | **~2.0 GiB RAM/캐시** |
| `--vram-reserve-mib` | `700` | `2500` ~ `3500` (로컬 학습/확장 어댑터 슬롯 보장) | GPU 0/1 전용 여유 확보 |
| **합계 확보량** | `872 / 782 MiB` | **~2.5 ~ 4.2 GiB VRAM + ~2~4 GiB RAM** | 로컬 학습·확장 어댑터 상주 가능 |

### 6.2 연산 자원 분업 전략 — "히카리 자체 완결 우선, Google Colab은 무중단 교사 추출 가속기"

| 작업 단계 | 히카리 단독 실행 가능 여부 | 권장 실행 주체 | 비고 |
|---|---|---|---|
| **Layer 0 (G0 프록시)** | **100% 가능** (VRAM 0) | **히카리** | 프로덕션 앞단 즉시 가동 |
| **FN 결정 지점 롤아웃 & `h_final` 추출** | **100% 가능** | **히카리** | 서빙 기본은 항상 히카리 |
| **Stage 1-A: Zero-Teacher 자가 개량** (FN `pass@8` 성공/실패 분기 DPO + Head-Only Online RL) | **100% 가능** (VRAM `< 1.5 GiB` 또는 CPU) | **히카리 단독 완결** | Colab 왕복 0회, 확보된 2~4 GiB VRAM에서 상시 학습 가능 |
| **Stage 1-B: `Qwen3.8-27B±super` 교사 로짓 차분 추출** | **조건부 가능** (야간/점검 시 Strata 일시 정지 → 히카리 `llama.cpp` + `27B-Q8_0` 29 GB VRAM) | **1순위: Google Colab**<br>**2순위: 히카리 야간 오프라인 배치** | 히카리 24/7 무중단 유지 시에만 Colab(Google Colab)에 교사 추출 위임 |
| **Stage 2: 초경량 어댑터 학습 (`B-2`, Multi-Event Bank, DPO, Head-Only GRPO)** | **100% 가능** (VRAM `~0.2 ~ 1.5 GiB`) | **히카리 단독 완결** (Colab도 동일 스크립트 지원) | `16K` 후보 어휘 슬라이스 `lm_head` = **80.0 MiB** (전체 FP16 `lm_head`도 **1,212.5 MiB**), `B-2` AdamW 상태 **~42 MiB** |
| **Stage 3 (Phase 2 에스컬레이션): Layer 47 (마지막 QSA + Shared Expert) LoRA 학습** | **100% 가능** (2~4 GiB VRAM 확보 시!) | **히카리 단독 완결** (또는 Colab) | Layer 47 Dense Spine **129.5 MiB BF16**, LoRA(`r=32`) **2.40 MiB**, 합산 AdamW 상태 **59.2 MiB** |

### 6.3 확보된 `2~4 GiB VRAM`을 활용한 3단계 초경량 어댑터 성능 확장 로드맵

기본 성능 **0% 열화** 불변식(`gate=0` 비트 항등)을 유지하면서 **+5% ~ +10% 목표 달성 확률을 극대화**하는 단계별 확장 구조다.

| 티어 | 어댑터 구성 | 정밀 계산 파라미터 / 런타임 VRAM | 학습 필요 VRAM | 핵심 성능 레버 |
|---|---|---:|---:|---|
| **Tier 1 (MVP)** | 단일 `B-2` (`r=512`) Gated Sidecar | 2.62M / **5.35 MiB** (실측) | ~0.3 ~ 1.4 GiB (히카리) | 22 µs 지연, 기본 성능 0% 열화, 도구 효율 1차 회수 |
| **Tier 1.5 (확장 v2)** | **Multi-Event Sidecar Bank** (`TURN_START` / `POST_THINK` / `POST_TOOL` 3개 독립 `r=512` MLP; 선택적 `r=1024`) | `r=512×3`: 7.87M / **15.03 MiB**<br>`r=1024×3`: 15.74M / **30.03 MiB** | ~0.5 ~ 1.5 GiB (히카리) | 이벤트별 독립 MLP로 간섭 0; 행당 1개만 실행해 **지연시간 동일 (~22 µs)** |
| **Tier 2 (로컬 상시 자가 개량)** | Tier 1.5 + **히카리 상주 로컬 Online DPO / Head-Only GRPO 워커** (확보 2~4 GiB VRAM 내 상주) | 서빙 ~15~30 MiB + 워커 **~1.3 GiB** | **히카리 2~4 GiB 내 상시 완결** | Colab 왕복 없이 실패·복구 궤적을 즉시 DAgger/DPO/GRPO로 반영 |
| **Tier 3 (+5~10% 미달 시 Phase 2 에스컬레이션)** | **Last-1-Layer (`Layer 47` QSA Full Attn + Shared Expert) LoRA (`r=32`)** + `B-2` | Base 129.5 MiB + LoRA **2.40 MiB** (합산 3.88M trainable) | AdamW 상태 **59.2 MiB** + 활성값 포함 **~1.5~2.5 GiB** (히카리 가능!) | `h_final`로 못 바꾸는 **마지막 QSA 층의 장문맥 재검색(attention)**까지 직접 개량 → pass@1 상한 돌파 |

### 6.4 Google Colab Chrome Dev MCP / 브라우저 연동 운영 규약
- **분리 원칙**: 히카리↔Colab 간 직접 SSH/네트워크 터널링 없이 **Google Drive 버전화 번들(`bundle_stage1` ↔ `.fnadapter`)**로만 교환한다.
- **인증 경계 준수**: Google 계정 로그인, 2FA, CAPTCHA 및 Colab 런타임 연결 승인은 소유자가 로컬 Chrome 세션에서 직접 완료한 상태를 유지하며, 에이전트는 승인된 열려 있는 세션에서 노트북 실행·로그 수집·산출물 해시 검증만 수행한다.
- **최소 Colab 사용 원칙**: Colab은 오직 **히카리 무중단 상태에서 `Qwen3.8-27B` BF16 교사 로짓 델타를 뽑을 때**(`01_colab_teacher_extract.ipynb`)만 호출하고, **어댑터 학습·DPO·GRPO·검증은 모두 히카리 확보 2~4 GiB VRAM에서 자체 처리**해 Colab 세션 타임아웃과 수동 파일 왕복을 최소화한다.
