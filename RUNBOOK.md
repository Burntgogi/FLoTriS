# 히카리 ↔ Google Colab 분리 운영 런북 (`Qwen 3.8 FN` 초경량 어댑터)

> 히카리 RTX 3090 두 장에서 운영하는 Strata `c6f6427d`와 별도 작업 디렉터리를 사용한다. 실데이터 파일럿은 기존 서빙과 분리된 GPU에서 실행한다. 교사 추출 환경은 Google Colab을 기준으로 한다.

---

## Stage 0 — 히카리 Layer 0 (G0 무료 즉시 보강) 가동
프로덕션 `18081` 앞단에 경량 프록시(`18091`)를 띄워 **학습 0·VRAM 0**으로 도구 출력 축약, 루프 브레이커, JSON 인자 자동 수리 기준선(G0)을 확보한다.
```bash
# 히카리에서 실행 (프로덕션 18081 무수정, 일반 채팅은 100% 패스스루)
export STRATA_API_KEY="<existing-key>"
$HOME/Strata/.venv/bin/python -m fn_adapter.proxy_server \
  --host 127.0.0.1 --port 18091 \
  --upstream "$STRATA_UPSTREAM" \
  --trace-log $HOME/work/fn_adapter_logs/g0_trace.jsonl
```
- 상태 확인: `curl http://127.0.0.1:18091/fn-proxy/stats`
- 원문 조회에는 해당 응답의 `X-FN-Raw-Scope` 헤더 값과 compact 메시지의 handle이 필요하다. 같은 헤더를 `GET /fn-proxy/raw/<handle>`에 전달한다. 조회 범위는 최대 5분간 유지된다.

---

## Stage 1 — 결정 행 1건 파일럿

1. [Strata 패치 가이드](strata_patch/PATCH_GUIDE_c6f6427d.md)에 따라 격리 바이너리를 빌드한다. 평가 저장소와 겹치지 않는 파일럿 과제의 토큰 ID를 `tokens_file`에 기록한다.
2. `pilot.json`에 격리 바이너리 `engine`, Q6_K `output.weight`가 있는 샤드 `head_gguf`, `tokens_file`, 모델 팩을 가리키는 `engine_args` 배열을 설정한다. IQ3_S 팩에는 `"spec": 2`와 `--native`, `--prefill`, `--expert-profile`, 양수 `--expert-cache`를 지정한다. 파일럿은 프롬프트 마지막 토큰을 입력으로 받는 단일 행 Verifier에서 첫 greedy 결정을 수집한다.
3. 모델 헤드와 분리된 결정 행을 기록한다.

   ```bash
   python -m fn_adapter.hikari_runner run-pilot-row --config pilot.json --out replay-base
   python -m fn_adapter.hikari_runner export-head --gguf "$HEAD_GGUF" --out qwen38_fn_head_q6k.npy
   python -m fn_adapter.hikari_runner import-engine-row \
     --row replay-base/fnrow.bin --bundle-dir bundle_stage1 \
     --task-id pilot-1 --repo-id pilot-repo --decision-id pilot-1:first --greedy \
     --tokenizer-vocab "$PACK/tokenizer/vocab.json" --chat-template "$PACK/tokenizer/chat_template.jinja" \
     --head-sha "$PACKED_HEAD_SHA" --engine-sha "$ENGINE_SHA" --policy-hash "$POLICY_SHA"
   python -m fn_adapter.hikari_runner verify-bundle bundle_stage1
   ```

   헤드 해시는 내보내기 메타데이터의 `packed_sha256`을 사용한다. 엔진 해시는 `replay-base/run.json`에서 읽는다. 정책 해시는 이 파일럿의 샘플러·컨텍스트 설정을 고정한 설정에서 계산한다. 전체 어휘를 담은 `fnrow.bin`은 히카리 파일럿 디렉터리에서만 사용한다.

---

## Stage 2 — Google Colab에서 교사 델타 추출 & 초경량 어댑터 학습
1. 프로젝트 폴더(`fn_adapter/`, `colab/`)와 `bundles/bundle_stage1/`을 Google Drive `MyDrive/qwen38_fn_plugin/`에 배치한다.
2. `colab/01_colab_teacher_extract.ipynb`에서 동일한 토큰 ID와 27B 기본·적응 상태로 채점한다. Strata 전용 padding 토큰은 후보에서 제외하고 FN 전체 LSE에는 포함한다. 완료한 교사 샤드의 해시는 각각 게시한다. BF16과 4비트 결과에는 각 양자화 모드를 기록한다.
3. 히카리에서 같은 설정으로 `run-pilot-row`를 재실행한다. `replays.json`에 결정 ID와 새 `fnrow.bin` 경로를 매핑한다. 예를 들어 `{"pilot-1:first":"replay-check/fnrow.bin"}`이다. 모든 원본 FN 후보, 전체 LSE, 숨은 상태와 선택 토큰이 일치해야 교사 전용 후보의 Q6_K 로짓을 게시할 수 있다.

   ```bash
   python -m fn_adapter.hikari_runner rescore-fn --bundle-dir bundle_stage1 \
     --replays replays.json --head-sha "$PACKED_HEAD_SHA" --engine-sha "$ENGINE_SHA"
   ```

4. 결정 1건 파일럿에서는 재실행 경로와 데이터 정합성을 판정한다. `run-pilot-row --max-new 8 --reference-run replay-base`로 결정 행을 보존하며 생성 결과를 이어받는지 확인한다. 학습은 수집 Go 판정 후 독립 저장소가 네 개 이상이고 각 분할에 결정 행을 확보한 번들에서 진행한다. `colab/02_colab_train_adapter.ipynb`에는 재채점 번들과 Q6_K 헤드의 `.npy` 및 `.json`을 함께 넣는다. 개발셋 KL 절감률과 보류 테스트셋 수치를 통해 r512, r1024, steering, shuffle을 비교한다.
5. 산출물은 `artifacts/fn_b2_r512.fnadapter` 및 `fn_b2_r512.manifest.json`이다.

---

## 첫 도구 선택 교사 개입 시험

`pilot/frozen_tasks.json`은 검수된 패치와 공개·비공개 테스트가 있는 Python 함수 과제 18개를 고정한다. 과제 유형은 도구 선택, 실패 복구, 반복 탈출이다. 첫 검증의 과제는 `text-trim`, `numeric-cap`, `sequence-stable`이다. 과제별 네 행동의 A–D 배치를 고정하고 두 실행에 동일하게 사용한다.

- 기준선과 교사 적용 실행은 같은 격리 IQ3_S 상주 엔진에서 `GEN 1`로 원시 Q6_K 로짓을 얻는다. 러너가 네 토큰으로 제한된 정책을 적용하고, 선택 토큰과 검수된 도구 결과를 기존 토큰 ID 배열에 이어 붙인다. 네 라벨 전체의 점수를 보존하므로 마스크 밖 어휘는 행동 선택에 들어가지 않는다.
- `score` 단계는 첫 결정에만 27B BF16 LoRA 전후를 채점한다. FN 행동 승자를 앵커로 삼아 델타를 `±4`로 제한하고, 동점은 낮은 토큰 ID를 우선한다. 나머지 턴은 두 실행에 같은 FN 정책을 적용한다.
- 각 턴의 원시 로짓·prefix·상태 해시를 기록하고, 독립 `judge` 명령으로 숨은 테스트를 실행한다. 세 과제는 첫 행동이 같아도 두 실행을 각각 완주한다. 장비 오류나 증거 파일 누락으로 완주하지 못한 과제는 미완료 상태에서 재개한다.

```bash
python -m fn_adapter.pilot_stages freeze "$RUN"
python -m fn_adapter.pilot_stages base "$RUN" --config "$CONFIG" --head-meta "$HEAD_META" --strata-source "$STRATA_SOURCE"
python -m fn_adapter.pilot_stages score "$RUN"
python -m fn_adapter.pilot_stages teacher-arm "$RUN" --config "$CONFIG" --head-meta "$HEAD_META" --strata-source "$STRATA_SOURCE"
python -m fn_adapter.pilot_stages judge "$RUN"
```

FN과 교사 프로세스는 순차로 실행한다. 실험 결과의 적용 범위는 동결된 4지선다 정책과 첫 행동 개입이다. 원시 로짓 파일에는 학습용 숨은 상태가 없다.

## 실패 직후 복구 CPU 시험

`pilot/v2/frozen.json`에는 개발용 4개와 최종 평가용 4개가 있다. 두 분할의 과제 계열은 겹치지 않는다. 실패 복구 과제는 오답 패치를 적용한 뒤 공개 테스트를 실행한다. 반복 탈출 과제는 같은 구현에 공개 테스트를 두 번 실행해 결과와 상태가 그대로인지 확인한다. 어느 경우든 두 번째 도구 응답 다음에서 분기한다. 도구는 검수된 연산과 인자만 받아 처리한다.

Qwen/Qwen3.8-Flash-Next 리비전 `812d96e10a0dd82b69d749e68693698cf6c36daa`의 `chat_template.jinja`와 `tokenizer.json`을 같은 디렉터리에 둔다. CPU 도구에는 `jinja2`와 `tokenizers`가 필요하다. 아래 명령의 `$ASSETS`는 두 파일이 있는 경로다. 각 파일의 SHA-256과 제어 토큰 ID는 시작 시 검증한다.

```bash
python -m fn_adapter.pilot_v2 freeze pilot/v2 --assets "$ASSETS"
python -m fn_adapter.pilot_v2 demo pilot/v2 --assets "$ASSETS"
python -m fn_adapter.pilot_v2 judge pilot/v2 --assets "$ASSETS"
```

`demo`는 개발 과제의 도구 호출을 정해진 순서로 재생한다. `judge`는 초기 상태에서 도구 호출과 테스트를 다시 실행하고 공식 템플릿으로 매 턴의 토큰열을 다시 만든 뒤 기록과 비교한다. 제출된 상태는 공개·비공개 테스트를 모두 통과해야 한다. 합성 점수는 앵커, 클리핑, 선택 ID와 저장된 델타의 일치 여부를 확인하는 데 쓴다. 채점 결과는 `cpu-report.json`에 기록한다. 최종 평가 분할은 동결 검사를 거치며 개발용 분기 실행에서 제외한다.

실모델 단계에서는 같은 분기 토큰에서 Strata 기준선, 강제 정답, 교사 점수를 적용한 요청을 비교한다. CPU의 정해진 호출과 합성 점수는 그 단계의 대조군 검증 자료다. 실측 교사 점수와 은닉 상태는 별도 실행에서 수집한다.

### 실패 직후 실모델 시험

`fn_adapter.pilot_v2_live`는 공식 템플릿으로 두 도구 응답을 렌더링한 뒤, 빈 생각 구간을 닫고 첫 행동 토큰을 계측한다. 네 개발 과제가 대상이며, 전체 도구 분기는 사전에 지정한 `billing-tiers`를 사용한다. 네 도구 호출의 예산은 CPU 시험과 같다. 정답 강제 분기는 첫 도구를 검수된 정답 패치로 치환하고, 이후에는 FN이 도구를 선택한다.

- `observe`는 Strata IQ3_S 원시 Q6_K 로짓을 저장한다. `score`는 같은 토큰 ID 배열로 고정된 27B BF16 LoRA 적용 전후를 채점한다. 양쪽 교사와 FN의 상위 16개씩, 제어 토큰, 교사의 전체 공유 어휘 log-sum-exp를 기록한다.
- `measure`는 FN 승자 기준 교사 델타를 ±4로 제한해 Strata 요청의 첫 토큰에만 적용한다. `judge-decisions`는 원래 로짓과 편향 전 재측정 로짓이 일치한 요청을 비교한다.
- `replay`는 기준선, 정답 강제, 교사 개입의 도구 호출을 별도로 생성한다. `judge`는 저장된 토큰에서 온전한 도구 호출 하나를 해석하고, 이전 도구 결과부터 다음 입력을 재구성한 뒤 독립 테스트로 채점한다.

각 명령에 `--freeze pilot/v2 --assets "$ASSETS"`를 넘긴다. `observe`, `measure`, `replay`에는 `--config "$CONFIG" --head-meta "$HEAD_META"`도 필요하다. 실험은 쓰기 가능한 별도 실행 디렉터리를 인자로 받는다. `decisions-report.json`과 `live-report.json`은 해당 디렉터리에 저장된다. 27B 채점 프로세스와 FN 실험 엔진은 순차로 실행한다.

## Stage 3 — 히카리 탑재 · `α=0` 항등 검증 · Paired A/B Kill Gate 판정
1. `.fnadapter` 파일을 히카리로 복사 후 CRC32 검증:
   ```bash
   python -m fn_adapter.hikari_runner inspect-adapter $HOME/work/artifacts/fn_b2_r512.fnadapter
   ```
2. **CUDA 단위 검증 (RTX 3090 실측 완료 경로)**:
   - `scale=0.0f` 비트 단위 항등성, FP32 레퍼런스 오차 `<1e-3`, CUDA Graph 0-재캡처, 지연시간 `<30 µs` 확인.
3. **미접촉 60~100개 과제 Paired A/B 채점 및 Kill Gate 자동 판정**:
   ```bash
   python -m fn_adapter.hikari_runner eval-ab \
     --tasks $HOME/work/eval/frozen_tasks.json \
     --base $HOME/work/eval/base_iq3s.jsonl \
     --adapted $HOME/work/eval/b2_r512.jsonl \
     --base-code-drift "$MEASURED_BASE_CODE_DRIFT_PP" \
     --min-gain 5.0 --stretch-gain 10.0 \
     --out $HOME/work/eval/kill_gate_report.json
   ```
   과제 매니페스트에는 `task_id`, `suite` (`agent`, `general`, `long_context`), `seed`를 기록한다. 두 결과 파일에는 동일한 키와 실측 `decode_tok_s`, `mtp_acceptance`, `premature_stop`을 넣는다. 목표 수치는 기준 대비 상대 개선률이며, 단측 95% 하한과 가드레일을 충족해야 배포 게이트를 통과한다.
4. **DAgger / Decision-Point DPO / Head-Only Online RL 2차 고도화**:
   - 1차 어댑터가 Kill Gate를 통과하면, 새 FN 롤아웃에서 실패·반복 지점만 재추출해 Colab `train_sidecar.py`의 `decision_point_dpo_step` / `head_only_grpo_step`으로 5.25 MiB sidecar만 2차 갱신(엔진 재패킹 0회).

---

## 부록 — 히카리 `2~4 GiB VRAM` 확보 모드 & 자체 완결 vs Google Colab 선택 가이드

### A. 히카리 2~4 GiB VRAM 확보용 프로파일 조정 (예시)
- 기존 `strata-iq3_s-vision-256k.json`을 복사해 `strata-iq3_s-adapter-131k.json`을 만들고 다음만 조정(프로덕션 원본 무수정):
  - `--max-context 131072` (`--kv-resident 16384`)
  - `--conversation-cache-mib 2048 --conversation-cache-slots 1`
  - `vision.gpu: false` (CPU 전환; 코딩 전용 시 `--vision` 제거)
  - `--vram-reserve-mib 2500`
- `conversation-cache-mib`는 호스트 RAM 예산이다. GPU 여유량은 모델이 올라온 뒤 실측한다. Strata가 점유하는 expert cache와 재시작 시 다른 GPU 프로세스를 거부하는 launcher 조건도 확인한다. 공존과 재시작 복구가 확인되기 전에는 점검창을 잡아 서빙과 학습 시간을 나눈다.

### B. 교사 로짓 추출과 Zero-Teacher 실행 모드

1. **Colab 교사**는 첫 파일럿 경로다. `01_colab_teacher_extract.ipynb` 실행 전 GPU 배정과 모델 로드를 확인한다. 증류는 재채점 이후 Colab 또는 별도 학습 자원에서 수행한다.
2. **히카리 BF16 교사**는 모델과 LoRA의 고정 리비전을 미리 캐시하면 로컬 점검창에서 실행할 수 있다. 결정 행 1건을 RTX 3090 두 장과 CPU 오프로딩으로 채점한 명령은 `python -m colab.teacher_extract --bundle-dir bundle_stage1 --max-memory '{"0":"20GiB","1":"20GiB","cpu":"20GiB"}'`다. 재채점은 운영 서빙을 올리는 동안 CPU에서 실행할 수 있다.
3. **히카리 GGUF 교사**는 별도 경로다. 27B Q8 GGUF를 두 GPU에 나누는 배치와 GGUF 추출 드라이버를 구성하고 BF16 결과와 비교해야 한다.
4. **Zero-Teacher**는 별도 실험이다. 동일 prefix에서의 성공·실패 분기와 실제 샘플러의 행동 로그 확률을 수집하고 정책 해시를 고정해야 DPO 또는 GRPO에 사용할 수 있다.

### C. Tier 3 에스컬레이션 (Layer 47 QSA + Shared Expert LoRA, 목표 미달 시)
- Tier 1 (`B-2 r=512`, 5.35 MiB) 및 Tier 1.5 (`Multi-Event Bank r=512×3`, 15.03 MiB) + DPO/GRPO가 `+5%` 최소 목표에 미달하고, Layer 47 입력 probe가 `h_final`보다 결정 분리를 잘하는 경우에만 히카리 확보 2~4 GiB VRAM 내에서 **Layer 47 LoRA (`r=32`, 2.40 MiB, Dense Spine base 129.5 MiB, 합산 AdamW 59.2 MiB)**로 확장한다.

---

## 프로덕션 운영 (`v0.2.29-mtp49k` + `strata-fn-proxy.service` + 범용 Git APEX)

1. **Strata 엔진 (`18081`)**: `strata-ko-policy-v0.2.29-mtp49k-20261204` (`--resident-experts`, 4.1 MB `super_v2_pure_shexp_r32.safetensors`, `default_scale=0.0`, `draft_vocab_code_ko_49152.bin`).
   - 롤백: `$HOME/.local/share/strata-policy-releases/strata-ko-policy-v0.2.29-mtp49k-20261204/ROLLBACK.sh`
2. **상시 적응형 프록시 (`18091 -> 18081`)**: `systemctl --user status strata-fn-proxy.service`
   - 상태/통계: `curl http://127.0.0.1:18091/fn-proxy/stats`
   - 기본 정책(`--plain-default-loop-passes 1 --adaptive-superloop --adaptive-require-delegation --compact-tool-output`):
     - 일반 평문 채팅 및 미위임 도구 호출: 기본 `loop_passes=1` 풀스피드 (`T=1` + MTP 49K).
     - 명시적 위임 시에만 `T=2` / 오류 턴 `T=3` 자동 승격: 헤더 `X-FN-Loop-Delegate: 1` 또는 `X-FN-Profile: agent`, 모델명 `-agent` 접미사, 또는 요청 바디 `fn_loop_delegate: true` (명시 `loop_passes` 값은 항상 최우선 존중).
   - 롤백: `$HOME/work/fn_adapter_logs/ROLLBACK_fn_proxy.sh`
3. **범용 Git 저장소 APEX 검증 (CLI / HTTP)**:
   - CLI:
     ```bash
     python -m fn_adapter.repo_apex \
       --repo /path/to/repo \
       --issue "Fix edge case ..." \
       --test-cmd "pytest -q" \
       --candidate A=cand_a.diff \
       --candidate B=cand_b.diff \
       --base-url http://127.0.0.1:18091 \
       --apply
     ```
   - HTTP: `POST http://127.0.0.1:18091/fn-proxy/apex-repo-verify` (`repo_dir`, `issue`, `test_cmd`, `candidates`; 원본 저장소 무수정 읽기 전용 격리 실행).
