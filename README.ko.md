<p align="center">
  <a href="README.md">English</a> · <strong>한국어 (Korean)</strong>
</p>

<p align="center">
  <img src="assets/banner.ko.svg" alt="FLoTriS — Qwen 3.8 Flash-Next 3단 루프 변속 프록시 & 자체 설계 FLoTriS-APEX 검증 엔진 배너" width="100%">
</p>

<h1 align="center">FLoTriS</h1>

<p align="center">
  <strong>3단 루프 변속 프록시 &amp; 모델 비의존 다언어 <code>FLoTriS-APEX</code> 검증 하네스</strong><br>
  OpenAI 호환 정책 프록시(<code>flotris-proxy</code>)와 Python·JavaScript 저장소용 격리 패치 검증·수리 하네스(<code>flotris-apex</code>)를 제공합니다. 루프형 <code>Qwen 3.8</code>과 비루프 OpenAI 호환 백엔드 모두에서 동작합니다.
</p>

<p align="center"><code>v0.4.0-beta.2</code> (<code>0.4.0b2</code>) · 보안 감사 하드닝, 수치 정정 &amp; 이종 오라클 프리뷰</p>

<p align="center">
  Built by <strong>Serio</strong> · Powered by
  <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> ·
  <a href="https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next">alesha-pro/Looped-Qwen3.8-Flash-Next</a> ·
  <a href="https://github.com/jasontitus/loopedqwen">jasontitus/loopedqwen</a> ·
  <a href="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF">ISTA-DASLab</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v0.4.0--beta.2-1f6feb?style=flat-square" alt="버전 v0.4.0-beta.2">
  <img src="https://img.shields.io/badge/Auto--Salvage%20(n%3D78%20%ED%86%B5%ED%95%A9)-%2B16.7%20pp%20(p%3D0.00024%2C%201.00%C3%97)-2ea043?style=flat-square" alt="Auto-Salvage 통합 n=78: +16.7 pp, p=0.00024, 1.00x 비용">
  <img src="https://img.shields.io/badge/Hetero%20Oracle%20(CrossOracle12)-9%2F12%20%E2%86%92%2012%2F12%20(0%25%20FA)-2ea043?style=flat-square" alt="이종 교차 오라클 CrossOracle12: 9/12에서 12/12, 오탐 0%">
  <img src="https://img.shields.io/badge/Blind%20HeldOut50%20(16GB%20IQ3__XXS)-36%2F50%20%E2%86%92%2044%2F50%20(88%25)-2ea043?style=flat-square" alt="블라인드 HeldOut50 16GB IQ3_XXS: 36/50에서 44/50 (88%)">
  <img src="https://img.shields.io/badge/BackendCapabilities-0%20protocol%20errors%20(non--looped%20Qwen4)-8957e5?style=flat-square" alt="BackendCapabilities: 비루프 Qwen4 프로토콜 오류 0건">
  <img src="https://img.shields.io/badge/Same--Model%20Self--Oracle%20K--Plan-%EC%8B%A4%ED%97%98%20%EA%B2%A9%EB%A6%AC%20(b%3D0%2C%20c%3D0)-d29922?style=flat-square" alt="동일 모델 자기오라클 K-Plan: HeldOut50 b=0, c=0으로 실험 격리">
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

**FLoTriS**(*Flash-Next · Loop · Tri · Shift*)는 모델 가중치를 건드리지 않고 추론 제어와 검증을 **3단 구조**로 분리합니다. 1단은 기본 고속 경로, 2단은 루프형 `Qwen 3.8` 백엔드용 위임 루프 변속, 3단은 후보 패치를 저장소 자체 테스트와 독립 생성 테스트로 확인하는 격리 검증 하네스입니다.

### 번들 원자료로 확인되는 내용

아래 표의 각 주장은 [`outputs/`](outputs/)에 커밋된 원자료로 확인할 수 있습니다.

| 주장 | 근거 | 원자료 |
| --- | --- | --- |
| **격리 다언어 검증·수리 하네스** (Python `pytest` + JavaScript `node --test`) | `Run 1`: 픽스처 후보에서 히든 테스트 `10/10` 통과 (앵커 `1/10`, 후보군 오라클 `6/10`), 역전 `0` | [`qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) |
| **Auto-Salvage (0-비용 턴 한도 구제)** | 블라인드 `HeldOut50` (16 GB `Qwen4 IQ3_XXS`): `36/50 → 44/50 (88.0%)`, `b=8, c=0`, `p=0.0078`, 비용 `1.00×`; `Hard16 + HeldOut50 + CrossOracle12` 통합 (`n=78`): `50/78 → 63/78 (+16.7 pp, p=0.00024)` | [`qwen4_iq3_heldout50_v13_eval.json`](outputs/qwen4_iq3_heldout50_v13_eval.json) · [`qwen4_35b_iq3xxs_hard16_eval.json`](outputs/qwen4_35b_iq3xxs_hard16_eval.json) |
| **이종 모델 교차 오라클 (`v0.4.0-beta.2`)** | 블라인드 `CrossOracle12` (`n=12`, 16 GB `IQ3_XXS`): `Auto-Salvage 9/12` → **`12/12 (100%)`** (`b=3, c=0`, `p=0.25`, 로컬 GPU `1.60×`), 정답 9문항 오탐 `7/9 (77.8%) → 0/9 (0.0%)` (쌍대 McNemar `p=0.015625`) | [`qwen4_iq3_cross_oracle12_hetero_eval.json`](outputs/qwen4_iq3_cross_oracle12_hetero_eval.json) |
| **3비트 16 GB vs 8비트 48 GB 교차 재현** | 서로 다른 GPU 장비에서 `HeldOut50` `ho_01..21` 동일 21문항 대조: 3비트 `IQ3_XXS` `18/21 (85.7%)` = 8비트 `UD-Q8_K_XL` `18/21 (85.7%)` (`p=1.0`, `ho_05`/`ho_18` 1문항씩 교차 승패), 동일 21문항 앵커 평균 `63.56s` vs `195.85s` (`3.08×`) | [`qwen4_udq8_heldout21_v13_snapshot.json`](outputs/qwen4_udq8_heldout21_v13_snapshot.json) |
| **AST 하드코딩 방지 게이트** | `arc191_c`에서 승격된 CEGIS 수리의 4항목 룩업 테이블 탐지 (`rejected_hardcoding_overfit`) | [`stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json) |
| **모델 비의존 `BackendCapabilities`** | 비루프 `Qwen4-35B-A3B`에서 프로토콜 오류 `0`건 (`loop_passes` 미전송, 두 실행 합계 LLM 호출 `93`회) | [`qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) |
| **원본 저장소 수정 `0`건** | 두 라이브 실행 모두 `10/10` 저장소 무수정, 모든 검사는 임시 복사본에서 실행 | [`qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) |

> **실험적 기능: 다후보 APEX 선택.** 번들된 실행에서 3후보 선택(CodeT 필터 + Differential 동점 해소 + CEGIS)이 `A_base + Auto-Salvage` 대비 더한 순증은 **`+0`**입니다. `Qwen4` `Run 2 10/10`은 앵커 단독으로도 `10/10`이고, `Qwen4` `Hard16 10/16`의 `+4`는 전부 Auto-Salvage 기여이며, `LiveCodeBench stratified40 36/40`(**Qwen 3.8 IQ3_S, T1과 동률**; `Qwen4` 실행과 다른 모델)은 `T1`과 동률입니다. 순증을 보이는 실행이 나올 때까지 선택 단계는 실험적 기능으로 취급합니다.
>
> **과거 측정값.** 이전 `Qwen 3.8` 로컬 결과(`Hard16 12/16`, `AIME 2025 29/30`, `HumanEval+ Think 95.1%`, 라이브 Git PR `5/5`)는 로컬에서 측정했으며 문항별 원본 `.jsonl` 로그는 **저장소에 포함되어 있지 않습니다**. 아래에서는 과거 측정값으로 표기하며 저장소만으로는 재확인할 수 없습니다.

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

> 1단·2단 수치는 루프형 `Qwen 3.8 IQ3_S`에서 얻은 **과거 로컬 측정값**입니다(원본 문항별 로그 미포함).

### 1단 · 고속 기본 프록시 (`flotris-proxy`, `T=1`)
- 일반 평문 채팅 및 미위임 도구 호출에는 `loop_passes=1`을 자동 적용해 `123~134 tok/s` 풀스피드를 유지합니다(과거 측정, `2× RTX 3090`).
- 업스트림이 내려가 있거나 응답이 없으면 클라이언트 연결을 끊지 않고 JSON `HTTP 502`(연결 불가) / `HTTP 504`(시간 초과)를 반환합니다.
- `HumanEval+ Direct (164)` 실측에서 비사고 직접 코딩에 루프(`T=2`)를 강제하면 오히려 `-1.83 pp` 열화 및 `+33%` 지연이 발생함을 확인했으며, 1단 기본 라우팅으로 이를 원천 차단합니다.
- 순정 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) 및 일반 OpenAI 호환 서버(vLLM, llama.cpp 등) 앞단에서 비표준 필드를 제거하는 `--omit-super-scale` 옵션을 제공합니다.

### 2단 · 위임형 적응 루프 변속 (`T=2` / 오류 시 `T=3`)
- 사용자가 명시적으로 위임한 코딩 에이전트 턴(`X-FN-Loop-Delegate: 1`, `X-FN-Profile: agent`, `-agent` 모델명, 또는 `fn_loop_delegate: true`)에만 내부 순환 패스 `T=2`를 켭니다.
- 직전 도구 실행이 오류·테스트 실패로 끝난 복구 턴에는 자동으로 `T=3`으로 승격하며, 긴 도구 출력 축약 · 반복 루프 감지 · 완료된 도구 호출의 깨진 JSON 인자 자동 수리를 함께 수행합니다.
- `HumanEval+ Think (164)` 실측에서 `T=2`는 사고 토큰을 **`-39.2%`** 압축해 **정답률 상승(`93.90% → 95.12%`, `+3/-1`)과 총 벽시계 시간 단축(`-8.3%`, `-138.8초`)**을 동시에 달성했습니다.

### 3단 · 독립 `FLoTriS-APEX` 검증 하네스 (`flotris-apex` / `/fn-proxy/apex-repo-verify`)
멀티파일 버그나 PR을 검증할 때 명시적으로 호출하는 독립 검증 파이프라인입니다.
- **원본 저장소 격리 보호**: `.git`·캐시를 제외한 임시 복사본에서 모든 검사를 실행하고, `--apply`를 명시하지 않는 한 원본 파일을 수정하지 않습니다. `--apply`는 fail-closed로 동작해 검증한 내용을 바이트 단위로 그대로 쓰고(CRLF 유지), 삭제·이름 변경·복사·권한 변경·바이너리 패치는 거부합니다.
- **Auto-Salvage (턴 초과 구제)**: 에이전트가 턴 한도에 걸려 `finish()`를 호출하지 못해도, 궤적에서 복원한 코드가 문법 유효 + 공개 테스트 통과 상태면 회수합니다.
- **확증 편향 없는 독립 반례 검증**: 반례·메타모픽 테스트 생성기에는 후보 패치를 노출하지 않고 이슈/명세와 수정 전 저장소만 제공합니다. 모든 후보가 실패한 테스트는 CodeT 필터로 폐기합니다.
- **Strict Pareto CEGIS + 만장일치 실패 구제 + 하드코딩 방지 게이트**: **공개 테스트 통과 + 회귀 0건 + 통과 수 엄격 증가**를 모두 만족하고 실패 테스트 리터럴을 외워 넣지 않은 수리만 승격합니다.
- **실험적 기능 · 다후보 선택**: 한 서버에서 요청 파라미터만 바꿔 최대 3후보(`A_base`, `B_*`, `C_diverse`)를 만들고, 동점이면 Differential 동점 해소가 **동점 후보 전원**을 같은 Differential 테스트로 평가합니다. 번들 실행에서 `A_base + Auto-Salvage` 대비 순증은 `+0`입니다(위 표 참고).

**`v0.4.0-beta.2` 변경 사항 (보안 감사 하드닝 및 수치 정정):**
- **프록시 외부 바인딩 인증·경로·크기 하드닝** (`proxy_server.py`): 비-루프백 `--host` 바인딩 시 `$FLOTRIS_PROXY_TOKEN` 미설정이면 기동을 거부(fail-closed, exit `2`)하고, 일반 `/v1/*` 경로에도 Bearer 인증을 강제(클라이언트 프록시 토큰은 업스트림에 미전달), 경로 화이트리스트(`/v1/*`, `/health`, `/models`, `/fn-proxy/*`)와 일반 POST 본문 크기 상한(기본 `32 MiB`)을 적용한다.
- **`LiveCodeBench` 무실행 디코더 + 리비전 핀닝** (`upstream_bench_runner.py`, `lcb_regrade.py`): `pickle.loads`를 완전히 제거하고 순수 원시 데이터만 해석하는 `pickletools.genops` 파서(`GLOBAL`/`REDUCE`/`BUILD`/`NEWOBJ` 전면 거부) + `64 MiB` zlib 압축 해제 상한으로 교체했으며, `livecodebench/code_generation_lite`를 커밋 `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`로 고정했다.
- **무결성 검증 및 Python 3.11 리다이렉트 보호**: `load_oracle_bundle`의 `bundle_sha256` fail-closed 재검증(`--expected-bundle-sha256` 지원), Colab Drive 캐시 `.sha256` 대조, 인증 요청용 `safe_urlopen` (`http_security.py` — 교차 호스트 리다이렉트 시 `Authorization` 헤더 전달 차단), GitHub Actions 커밋 SHA 핀닝을 적용했다.
- **OS 격리 경계 명시**: 임시 복사본·`shell=False`·환경변수 allowlist는 OS 샌드박스를 대체하지 않으므로, 출처가 불확실한 저장소·오라클은 `--network=none` 일회용 컨테이너/VM에서 실행해야 한다([RUNBOOK.md](RUNBOOK.md#34-os-isolation-boundary--disposable-container-execution)).

**`v0.4.0-beta.1` 변경 사항 (이종 모델 교차 오라클 프리뷰):**
- **`flotris-hetero` CLI 및 런타임 외부 오라클 합성** (`fn_adapter/flotris_hetero.py`): `hidden_test`와 `reference_edits`를 물리적으로 제거한 public-only 명세만으로 외부 OpenAI 호환 모델(`--oracle-base-url`, `--oracle-model`, `--oracle-api-key-env`) 또는 봉인 번들(`--oracle-bundle`)에서 스펙 오라클을 생성·주입하고, AST 위생 필터(`core`·OS/네트워크 import 및 `open`/`eval`/`exec` 차단)와 `Ledger` 별도 비용 계측(`hetero_oracle_synth`)을 적용한다.
- **동일 모델 상관 맹점 돌파**: 블라인드 `CrossOracle12` (`n=12`, 16 GB `IQ3_XXS`)에서 오라클 정보원만 이종 모델로 분리하자 정답 9문항 오탐이 `7/9 (77.8%) → 0/9 (0.0%)`(쌍대 McNemar `p=0.015625`)로 사라졌고, 실패 3문항을 모두 구출했다(`9/12 → 12/12`, `p=0.25`, 역전 `0`, 로컬 GPU `1.60×`).

**`v0.3.0` 변경 사항 (모델 특화 분리 및 삭제 규칙 집행):**
- **어댑터 모듈 분리**: 공용 커널 `fn_adapter/flotris_core.py`(`CounterexamplePacket <= 2048 B`, `Ledger`, `AtomicCheckpoint`), 루프형 `Qwen 3.8` 단계 경계 제어기 `fn_adapter/flotris_q38.py`(`StageBoundaryDepthController`, `StateEpoch`), 비루프 `Qwen4` 어댑터 `fn_adapter/flotris_q4.py`로 완전 격리(AST import 테스트로 상호 의존성 차단).
- **1.00× `Auto-Salvage` 기본 승격 (`run_q4_auto_salvage`)**: 블라인드 `HeldOut50` (`n=50`) + `Hard16` (`n=16`) 통합 `n=66`에서 `+12건 (+18.2 pp, p=0.00049, 역전 0)`을 추가 GPU 비용 `0s`로 확인. 반면 동일 모델 자기생성 `Oracle-First K-Plan`은 `b=0, c=0`, 비용 `3.33×`(오탐 에스컬레이션 `82.4%`)로 삭제 규칙을 집행해 기본 비활성화(`Q4KPlanConfig()`)하고 `Q4KPlanConfig.experimental_v13()` / `Q4KPlanConfig.external_oracle_kplan()`로 명시적 격리.
- **블라인드 `HeldOut50` 벤치마크 스위트**: `Hard16`과 교집합 0인 신규 멀티파일 Python 과제 50개(동결 SHA-256 매니페스트 [`outputs/heldout50_manifest.json`](outputs/heldout50_manifest.json)) 및 정확 양측 McNemar 페어드 평가기(`python -m fn_adapter.bench_heldout50`).

**`v0.2.0-beta.1` 변경 사항 (릴리스 하드닝):**
- **APEX HTTP 엔드포인트 기본 비활성 + 인증**: `/fn-proxy/apex-verify`, `/fn-proxy/apex-repo-verify`는 프록시를 `--enable-apex-http`로 시작하지 않으면 `403`을 반환합니다. 활성화하면 `Authorization: Bearer $FLOTRIS_APEX_TOKEN`(`401`), `Content-Type: application/json`(`415`), 브라우저 `Origin` 헤더 없음(`403`)을 모두 만족해야 합니다. 테스트 명령은 셸 없이 실행되고, 셸 메타문자는 `400`으로 거부되며, 허용 목록에 있는 환경 변수만 전달됩니다(`STRATA_API_KEY`, `FLOTRIS_APEX_TOKEN`, `AWS_*` 등 미전달). [RUNBOOK.md](RUNBOOK.md#3-security-model) 참고.
- **알 수 없는 모델의 안전한 기본값**: Qwen 3.8 / Flash-Next / Looped를 명시하지 않은 모델 ID는 `openai_generic`으로 처리해 비공개 루프 필드를 외부 서버에 보내지 않습니다. `qwen-agent` 같은 별칭 뒤의 루프 서버에는 `--backend-family qwen38_looped`를 지정하세요.
- **3자 동점 버그 수정**: Differential 동점 해소가 `tied[:2]`만 채점하던 문제를 고쳐 동점 후보 전원을 평가합니다(아래 `exact_poly_gcd` 누락의 원인).
- **`flotris-apex` 종료 코드 `1`**: 공개 테스트를 통과한 후보가 없으면 `1`로 종료합니다. 대상 저장소 자체의 pytest 플러그인은 더 이상 비활성화하지 않습니다.

**`v0.2.0` 추가 기능:**
- **모델 비의존 `BackendCapabilities`** (`--backend-family auto|qwen38_looped|qwen4_moe|qwen3_hybrid|openai_generic`): 모델 ID로 백엔드 계열을 추론하고, 해당 백엔드가 지원하지 않는 요청 필드(`loop_passes`, `super_scale`, `loop_cd_omega`, `X-FN-Loop-Delegate`)를 전송 전에 제거합니다. 루프형 `Qwen 3.8`은 기존 `T=2` APEX 프로필을 유지하고, `Qwen4-35B-A3B` 같은 비루프 MoE 백엔드에는 일반 OpenAI 호환 요청만 보내므로 HTTP 400을 일으킬 `loop_passes` 필드가 새어 나가지 않습니다.
- **다언어 `LanguageAdapter` APEX** (`--language auto|python|javascript|go|rust`): 반례 → Differential → Pareto CEGIS 파이프라인이 언어별 어댑터(테스트 파일 수집, 어휘 인식 테스트 분할, 임시 체크아웃 단일 테스트 실행, 순수 assertion 실패와 깨진 테스트 구분, 언어별 프롬프트)를 거쳐 실행됩니다. 전체 파이프라인 지원: **Python** (`pytest`), **JavaScript/Node** (`node --test` + `node:assert/strict`, 외부 의존성 0, ESM `.mjs` / CommonJS `.cjs`; 어댑터 요구 사양 Node ≥ 18, 오프라인 검증 Node 22 [`v22.23.5`] · 라이브 검증 Node 24 [`v24.22.1`]). **Go** (`go test -run`)와 **Rust** (`cargo test --exact`) 어댑터는 분할기·분류기 단위 테스트와 fail-closed 툴체인 점검을 갖췄지만 라이브 실행 검증은 아직 하지 않았습니다.
- **AST/토큰 기반 하드코딩 방지 Pareto 게이트** (기본 활성, `--no-anti-hardcoding`으로 비활성화): CEGIS 수리가 실패 테스트의 입력을 기대 출력으로 매핑하는 리터럴 룩업 테이블, 리터럴 동등 비교 분기, 출력 문자열을 *새로* 추가하면 `rejected_hardcoding_overfit`으로 거부합니다(Python은 `ast`, JS/TS 등은 주석·문자열 인식 토큰 스캐너; 사소한 리터럴과 잘 알려진 상수는 근거로 세지 않음). 기록된 `LiveCodeBench` 실행에 오프라인으로 적용하면 `arc191_c`에서 승격된 `A_base_cegis`(4항목 `lookup_table`)를 탐지합니다 — 아래 특수 채점기 재채점 참고.
- **오프라인 특수 채점기 재채점기** (`python -m fn_adapter.lcb_regrade`): 복수 정답 문제에 대해 기록된 `LiveCodeBench` 출력을 문제별 체커로 재채점합니다(LLM 호출 없음, 읽기 전용, 매니페스트 해시 검증).

---

## 둘러보기

FLoTriS의 3단 변속 구조와 자체 설계 `FLoTriS-APEX`의 실측 동작을 **글, 도해, 인터랙티브 웹, 60초 영상**으로 확인할 수 있습니다.

| 형식 | 내용 | 열기 |
| --- | --- | --- |
| **핵심 정리** | 문제 정의, 3단 변속 & FLoTriS-APEX 설계, 실측 수치와 한계 | [outputs/article.ko.txt](outputs/article.ko.txt) |
| **벤치마크 요약 (표·1장)** | 전체 실측 성능 향상 비교표, 4가지 설계 법칙, 1장 인포그래픽 | [outputs/benchmark-plain.ko.md](outputs/benchmark-plain.ko.md) · [1장 이미지](assets/benchmark-summary.ko.png) |
| **아키텍처 도해** | 1단 고속 · 2단 위임 변속 · 3단 FLoTriS-APEX 반례·CEGIS 흐름도 | [outputs/diagram.ko.svg](outputs/diagram.ko.svg) · [Mermaid](outputs/diagram.ko.mmd) |
| **인터랙티브 웹** | 3단 변속 시뮬레이터, FLoTriS-APEX 4사례 단계 체험, 실측 차트 | [outputs/index.ko.html](outputs/index.ko.html) |
| **60초 설명 영상** | 6개 장면 작동 설명 (1280×720 · 24fps, 영문 영상 + 한국어 SRT) | [WebM (VP9)](outputs/qwen38-fn-apex.webm) · [MP4](outputs/qwen38-fn-apex.mp4) · [한국어 SRT](outputs/qwen38-fn-apex.ko.srt) |

<p align="center">
  <a href="outputs/diagram.ko.svg"><img src="outputs/diagram.ko.svg" alt="FLoTriS 3단 루프 변속 및 자체 설계 FLoTriS-APEX 검증 흐름도" width="820"></a>
</p>

<p align="center">
  <a href="outputs/index.ko.html"><img src="assets/web-preview.ko.jpg" alt="FLoTriS 인터랙티브 웹페이지 미리보기" width="49%"></a>
  <a href="outputs/qwen38-fn-apex.webm"><img src="assets/video-preview.gif" alt="FLoTriS 60초 작동 영상 미리보기" width="49%"></a>
</p>

---

## 설치 및 실행

### 요구 환경
- **추론 서버**: 원본 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (+ [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) `ckpt_final.safetensors`) 또는 OpenAI 호환 추론 서버. (실측 기준: `2× RTX 3090 48 GB`, `IQ3_S`, `--resident-experts`).
- **클라이언트 / 프록시**: Python 3.11+, `git` (`flotris-apex` 저장소 격리 검증용); JavaScript/Node APEX 검증 시 Node.js ≥ 18 선택 필요. 핵심 의존성(`pytest`, `jsonschema`)은 자동 설치됩니다.

### 설치 및 로컬 검증

```bash
git clone https://github.com/Burntgogi/FLoTriS.git
cd FLoTriS
pip install -e .
python -m pytest -q          # 핵심 테스트; torch / numpy / hypothesis 스위트는 자동 건너뜀
pip install -e ".[dev]"      # 선택: 속성 기반 테스트 (hypothesis, numpy)
```

선택 extras: `.[dev]` (`hypothesis`, `numpy`), `.[bench]` (`datasets`, `numpy`, `sympy`), `.[train]` (`torch`, `numpy`). 설치 후 `flotris-proxy`, `flotris-apex`, `flotris-bench` CLI를 바로 사용할 수 있습니다. CI([`.github/workflows/ci.yml`](.github/workflows/ci.yml))는 Ubuntu와 Windows에서 깨끗한 환경의 `pip install -e . && python -m pytest -q`를 실행합니다.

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
- `--backend-family auto`(기본값)는 Qwen 3.8 / Flash-Next / Looped를 명시한 모델 ID에만 루프 필드를 유지합니다. 별칭 뒤의 루프 서버에는 `--backend-family qwen38_looped`를 지정하세요.
- **APEX HTTP API (기본 비활성)**: `--enable-apex-http`를 추가하고 `FLOTRIS_APEX_TOKEN`(또는 `--apex-auth-token-env 이름`)을 설정합니다. 토큰이 없으면 프록시가 무작위 토큰을 만들어 stderr에만 출력합니다. 이 엔드포인트는 저장소 테스트 명령을 실행하므로 프록시는 루프백 주소에서만 띄우세요.
- **선택 애드온 (한국어 출력 품질)**: Qwen 3.8 Flash-Next 한국어 응답의 한자어 혼입 방지 기능은 별도 프로젝트 [`Burntgogi/qwen38-fn-ko-output`](https://github.com/Burntgogi/qwen38-fn-ko-output)에서 독립적으로 제공합니다.
- 상세 배포 및 롤백 절차는 [RUNBOOK.md](RUNBOOK.md)를 참고하세요.

---

## 사용법

> **보안 · 샌드박스 주의사항 (외부/비신뢰 코드 실행 전 필독):** `flotris-apex`, `flotris-hetero`, `/fn-proxy/apex-*`는 저장소 테스트 명령과 생성 테스트를 일반 OS 프로세스로 실행합니다. 임시 디렉터리 복사본·`shell=False`·환경변수 allowlist는 작업 트리 보호와 API 키 누출 방지용이며 **OS 샌드박스가 아닙니다**. 출처가 불확실한 저장소나 외부 오라클 번들을 검증할 때는 반드시 `--network=none` 일회용 컨테이너/VM 안에서 실행하고, 외부 번들에는 `--expected-bundle-sha256`으로 신뢰 해시를 고정하세요([RUNBOOK.md §3.4](RUNBOOK.md#34-os-isolation-boundary--disposable-container-execution)).

| 단계 / 목적 | 호출 방식 | 적용 동작 |
| --- | --- | --- |
| **1단** 일반 채팅 · 빠른 질의 | `POST http://127.0.0.1:18091/v1/chat/completions` (기본 요청) | `loop_passes=1` 풀스피드 (`123~134 tok/s`), 지연 0% |
| **1단** 미위임 단발 도구 호출 | `tools` 포함 기본 요청 (위임 헤더 없음) | `loop_passes=1` 고속 유지 + 도구 출력 축약 + 깨진 JSON 인자 수리 |
| **2단** 위임 코딩 에이전트 턴 | 헤더 `X-FN-Loop-Delegate: 1` (또는 `X-FN-Profile: agent`, `-agent` 모델명, 바디 `fn_loop_delegate: true`) | 정상 턴 `T=2` (사고 토큰 `-39%`), 직전 도구 오류·실패 시 `T=3` 자동 승격 |
| **3단** `FLoTriS-APEX` Git 검증 (CLI) | `flotris-apex --repo . --issue "..." --test-cmd "pytest -q" --candidate A=a.diff --candidate B=b.diff` | 격리 체크아웃 검증 + 독립 반례 + Differential + Pareto CEGIS (`--apply` 전 원본 무수정) |
| **3단** `FLoTriS-APEX` JS/Node 저장소 검증 | `flotris-apex --repo . --issue "..." --test-cmd "node --test" --candidate A=a.diff --candidate B=b.diff` | 테스트 명령·변경 파일에서 `javascript` `LanguageAdapter` 자동 감지 (`--language`로 지정 가능) |
| **3단** 비루프 백엔드에서 `FLoTriS-APEX` | `flotris-apex ... --model qwen4-35b-a3b --backend-family auto` | `BackendCapabilities`가 `qwen4_moe`로 추론하고 `loop_passes` / `super_scale` / `loop_cd_omega` 제거 |
| **3단** `FLoTriS-APEX` Git 검증 (HTTP) | `flotris-proxy --enable-apex-http` 실행 후 `Authorization: Bearer $FLOTRIS_APEX_TOKEN`, `Content-Type: application/json`으로 `POST /fn-proxy/apex-repo-verify` | IDE/에이전트용 읽기 전용 격리 검증 API (비활성 `403`, 토큰 없음 `401`, JSON 아님 `415`, 브라우저 `Origin` `403`) |
| 프록시 상태·통계 확인 | `GET http://127.0.0.1:18091/fn-proxy/stats` | 평문/에이전트 요청 수, 오류 승격 수, APEX 호출 수 조회 |

---

## 실측 검증 결과

<p align="center">
  <a href="outputs/benchmark-plain.ko.md"><img src="assets/benchmark-summary.ko.png" alt="FLoTriS v0.2.0-beta.1 실측 벤치마크 1장 요약 — Qwen 3.8 Fn & Qwen4 35B (Hard16 4.0× · IQ3_XXS 1.67× Auto-Salvage · 다언어 PR Run 1 10/10)" width="100%"></a>
</p>

> 상세 비교표와 4가지 실측 설계 법칙은 [outputs/benchmark-plain.ko.md](outputs/benchmark-plain.ko.md)에서 한눈에 확인할 수 있습니다.

### 1. 과거 측정 · 클린 단일 실행 멀티파일 16과제 (루프형 `Qwen 3.8 IQ3_S`, 외부 독립 `pytest`, 히든 누수 `0%`)

> **과거 로컬 측정값.** 이 절의 문항별 원본 `.jsonl` 로그는 저장소에 포함되어 있지 않습니다.

| 구성 | 전체 16과제 | Hard10 (10) | Unseen6 OOD (6) | 비고 |
| --- | ---: | ---: | ---: | --- |
| Stock `T=1` (원본) | `3/16 (18.8%)` | `3/10 (30.0%)` | `0/6 (0.0%)` | 기준선 |
| `B_super` 단독 (4.1 MB) | `8/16 (50.0%)` | `6/10 (60.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 개별 성적 |
| `A_base` 단독 (`T=2`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 기준 앵커 |
| `C_diverse` 단독 (`temp=0.65`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 다양성 분기 |
| **3단 `FLoTriS-APEX` 클린 단일 실행** | **`12/16 (75.0%)`** | **`8/10 (80.0%)`** | **`4/6 (66.7%)`** | **Stock 대비 `4.0×` · 오라클 `12/12 (100%)` · 역전 `0`** |

- **누적 선택 정확도**: 총 36회 과제 평가에서 **누적 오라클 포획 `26/26 (100.0%)`**, `A_base` 대비 **역전 `0건`** (보완 합산 최대 `14/16 = 87.5%`, `unseen6 6/6`).
- **CEGIS 자가 치유 실증**: `dijkstra_k_shortest` (2회 독립 재현) 및 `cron_dst_planner`에서 실패 후보를 통과 패치로 수정.
- **가드레일 & 라이브 검증**: 5종 실전 Git PR `FLoTriS-APEX` 라이브 검증(전 후보 공개 테스트 통과·히든 비노출)에서 클린 후보 존재 4개 저장소 `4/4 (100%)` 오라클 포획 + 전원 버그 5번째 저장소(`repo5_cegis_both_buggy`)를 **Unanimous-Failure Pareto CEGIS Rescue**로 자가 치유(`20/23 → 23/23`, `+3`, `42.58s`)해 최종 **`5/5 (100%)` 히든 통과 · 원본 무수정 `5/5`** 달성. 일반 한국어·수학·비전 `3-Probe 3/3`, 비사고 직접 코딩 `direct8 6/8` (회귀 `0%`), 당시 로컬 `pytest 133 passed` (5종 PR 검증 시점; `v0.1.0-beta.1` 태그는 `130`, `v0.2.0`은 `362 passed`, `v0.2.0-beta.1`은 개발 환경 `533 passed` · 클린 Python 3.11 `439 passed, 9 skipped`). 이 `5/5` PR 결과도 원본 로그가 포함되지 않은 과거 로컬 측정값입니다.
- **확인된 한계**: `sliding_quantile_heap`과 `rational_rref_solver`는 클린 단일 실행에서 3후보 모두 히든 실패(`oracle=0`)로 현 3비트 `IQ3_S` 모델의 실측 상한선입니다. 또한 `FLoTriS-APEX` 전체 3후보 실행은 단일 슬롯 기준 평균 5분(315~337초)이 소요되어 비동기 버그·PR 검증에 적합합니다.

### 2. 공식 5종 벤치마크 검증 현황 (루프형 `Qwen 3.8 IQ3_S`, 상세 규약: [docs/UPSTREAM_BENCHMARK_PLAN.ko.md](docs/UPSTREAM_BENCHMARK_PLAN.ko.md))

> **과거 로컬 측정값.** Phase 1/2A(`AIME 2025`, `HumanEval+`)와 Phase 2B 표의 문항별 `.jsonl` 로그는 포함되어 있지 않으며, `stratified40` 특수 채점기 재채점 결과만 커밋되어 있습니다([`outputs/stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json)).

#### Phase 1 & 2 로컬 완료 — FLoTriS 정상 작동 경로 실측 (`2× RTX 3090`, `:18091`, 총 1,074회)

| 스위트 (`n`) | 기준선 (`Stock T=1`) | FLoTriS 적용 경로 | FLoTriS 실측 결과 | 기준선 대비 변화 | 평균 토큰 (`vs T1`) | 총 벽시계 시간 | Length Cap |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| **AIME 2025** (`30 @ 24k`) | `28/30 (93.33%)` | **2단 위임 `T=2`** *(순정 루프)* | **`29/30 (96.67%)`** | **`+3.33 pp` (`+2/-1`)** | **`7,207.2` (`-14.1%`)** | `2,377.2s` (39.6분) | **`0`** |
| **HumanEval+ Think** (`164`) | `154/164 (93.90%)` | **2단 위임 `T=2`** *(순정 루프)* | **`156/164 (95.12%)`** | **`+1.22 pp` (`+3/-1`)** | **`763.0` (`-39.2%`)** | **`1,527.4s` (`-8.3%`)** | **`0`** (`1→0`) |
| **HumanEval+ Direct** (`164`) | `155/164 (94.51%)` | **1단 고속 `T=1`** *(`:18091` 기본)* | `152/164 (92.68%)`* | **속도 `133.8 tok/s` 유지** | `233.9` (`+3.3%`) | `286.7s` (기준 `282.9s`) | `3` |

#### 오적용 대조 실험 (Ablation — 왜 전역 고정이 아닌 3단 분리인가?)

| 오적용 대조군 *(FLoTriS 정상 경로 아님)* | 대상 스위트 | 정상 경로 대비 결과 | 열화폭 | FLoTriS 격리 정책 |
| --- | --- | ---: | --- | --- |
| **비사고 코딩에 `T=2` 전역 강제** | `HumanEval+ Direct` (`164`) | `152/164 (92.68%)`, `375.8s` | **`-1.83 pp` (`+2/-5`) · `+33%` 지연** | 일반·비사고 요청은 **1단 `T=1` 고정 통과** |
| **수학에 `4.0 MB` 코딩 어댑터(`T2_super`) 전역 적용** | `AIME 2025` (`30 @ 24k`) | `26/30 (86.67%)` | **`-10.0 pp vs T2`** (`-6.67 pp vs T1`) | 수학·일반 추론은 **`super_scale` 비활성화** (`--omit-super-scale`) |
| **단일 함수 코딩에 `T2_super` 단독 사용** | `HumanEval+ Think` (`164`) | `155/164 (94.51%)`, `768.5 tok` | `T2` 대비 `-1` *(합집합 오라클 `157/164 = 95.73%`)* | **3단 `FLoTriS-APEX` 코딩 다양성 후보(`B_super`) 전용 격리** |

> \* **`Direct` `T1` vs `:18091` 기본 3문항 차이 규명**: `HumanEval/22` 재현 시험에서 `:18081` 직결 `T1`과 `:18091` 기본은 5/5 바이트 완전 일치(`119 tok`)를 확인했고, `HumanEval/116`은 프록시 없는 `:18081` 직결 반복 호출에서도 `1024 / 379 tok`로 변동했다. 즉 3문항 차이는 프록시 결함이 아니라 `--spec 4` MTP·FP16 경계 토큰 비결정성에서 기인한다.

#### Phase 2B 종료 — 외부 Colab G4 트랙 (`IQ3_S`, 순정 `Niko1221/Strata`, `24k` Cap)

> **환경 분리 및 범위 공시**: 아래 표는 Google Colab G4 (`RTX PRO 6000`, 96 GB VRAM) + 소비자 `IQ3_S` + 순정 `Niko1221/Strata` 환경 실측이며, 위 로컬 `2× RTX 3090` (`:18091`) 실서빙 결과와 환경을 분리해 보고한다. `GPQA-Diamond`는 Hugging Face 게이트 접근 제한으로 **미평가(보류)** 상태다. 상단의 `Hard16` (16과제)과 `5종 Git PR` (5개 저장소)은 해당 평가 세트에 한정된 결과다.

**표 2B-1 · `LiveCodeBench v6` — `stratified40` (클린 재검증, 커밋 [`0b81302`](https://github.com/Burntgogi/FLoTriS/commit/0b81302))**
- **표본·채점기**: `test6.jsonl` 미사용 구간(`orig_i >= 44`, `head40`과 교집합 `0`)에서 `(플랫폼, 난이도)` 층화 추출 40문항(`seed=42`, AtCoder `4/5/12` + LeetCode `5/8/6`), exact-string + float 허용오차(`1e-6`) stdin 채점기, 인프라 오류 `0건`, `E2BIG` `0건`, length cap `0건`.

| Arm | 서버 패스 설정 | 기록 점수 (`n=40`, exact-string) | 오프라인 특수 채점기 재채점 (`n=40`) | 평균 토큰 (`vs T1`) | 평균 `tok/s` | 모델 호출시간 합계 | 비고 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `T1` (기준선) | `--loop-passes 2` (요청 `T=1`) | **`34/40 (85.0%)`** | **`36/40 (90.0%)`** | `10,027.6` (`401,105` 총합) | `153.5` | `2,612.2s` | LeetCode `19/19 (100%)` |
| `T2` | `--loop-passes 2` (요청 `T=2`) | `33/40 (82.5%)` | `35/40 (87.5%)` | `7,679.5` (`-23.4%`) | `91.6` | `3,354.0s` | `T1→T2: +0/-1` (`arc194_d` 탈락) |
| `C_div` (`temp=0.65`) | `--loop-passes 2` (요청 `T=2`) | `31/40 (77.5%)` | `33/40 (82.5%)` | `8,032.1` (`-19.9%`) | `91.5` | `3,511.1s` | 다양성 후보 |
| `T3_cd` (`요청 ω=0.15`)* | `--loop-passes 3` (요청 `T=3`) | `32/40 (80.0%)` | `34/40 (85.0%)` | `8,291.0` (`-17.3%`) | `68.3` | `4,858.6s` | `T1→T3_cd: +0/-2` (`arc192_a`, `arc194_b`) |
| **`FLoTriS-APEX`** | `--loop-passes 2` (`T2/T3_cd/C_div` 재사용) | **`34/40 (85.0%)`** | **`36/40 (90.0%)`** (하드코딩 방지 게이트 적용 시에도 `36/40`) | 추가 `259.4` (추가 `10,376` / **전체 `970,480`**) | `91.5` | 추가 `113.4s` (**전체 `11,837.1s`**) | **후보군 오라클 `34/34 (100%)` · `T2` 대비 `+1/-0` (`arc194_d`) · `C_div` 대비 `+3/-0` · `T1` 동률 (`+0/-0`)** |

> **독립 감사 공시 (`stratified40`)**:
> 1. **특수 채점기 오채점과 오프라인 재채점**: 공통 실패 6문항은 모두 `atcoder/hard`이며, 이 중 2문항(`arc191_c`, `abc396_e`)은 복수 정답을 허용하는 문제의 문자열 비교 오채점이다(`34/40`은 해당 채점기 기준 재현값으로 그대로 유지). 오프라인 재채점([`outputs/stratified40_special_judge_regrade.json`](outputs/stratified40_special_judge_regrade.json))은 이 2문항만 문제별 체커로 공개·비공개 테스트 전체를 다시 실행했고(`abc396_e` 43개, `arc191_c` 2개, 테스트당 `6.0s`, 조기 중단 없음), 나머지 38문항은 기록된 판정을 유지했다. 체커는 공식 기대 출력을 모두 수용했고(`43/43`, `2/2`), 매니페스트 문항 ID 해시가 일치했으며, 원본 JSONL은 수정하지 않았고 LLM 호출도 없었다. 모든 Arm에서 두 문항이 통과로 바뀌어(`+2`) `T1 34→36/40 [90.0%]`, `T2 33→35/40 [87.5%]`, `T3_cd 32→34/40 [85.0%]`, `C_div 31→33/40 [82.5%]`, `APEX 34→36/40 [90.0%]`가 되었다. 상대 비교는 달라지지 않아 `APEX`는 여전히 `T1`과 동률이다. **`arc191_c`는 CEGIS 성공 사례로 집계하지 않는다**: 원본 `T2`부터 정답 공식 `(N+1, N²)`을 출력했고 승격된 `A_base_cegis`는 공개 예시를 하드코딩했다. `v0.2.0`에서 추가된 하드코딩 방지 게이트는 이를 `lookup_table`(`rejected_hardcoding_overfit`, `solution.py:12`의 4항목 리터럴 테이블)로 탐지하며, 게이트 적용 시 APEX는 앵커 `A_base`를 유지하고(`public_tie_retained_anchor`) 이 역시 특수 채점기를 통과하므로 APEX는 `36/40`을 유지한다. `arc191_c`의 데이터셋 테스트가 2개뿐이라 하드코딩 패치도 체커를 통과하므로, 이를 잡아내는 것은 테스트 결과가 아니라 정적 게이트다.
> 2. **재사용 추가 비용 vs 전체 생성 비용**: `apex`의 `113.4초 / 10,376토큰`은 3후보(`T2 + T3_cd + C_div`)를 재사용했을 때의 추가 호출분이며, 후보 생성까지 합산한 총 비용은 **`11,837.1초 / 970,480토큰`**(`T1`은 `2,612.2초 / 401,105토큰`, 모델 호출시간 합계 기준)이다. `T1`이 이미 length cap `0`으로 포화하는 단발 알고리즘 문제에서는 `APEX`가 후보 오류를 `0` 역전으로 회복하지만 `T1`과 동률이며 총 연산비가 크다.
> 3. **\*`T3_cd` Omega 로그 참고**: 요청값은 `loop_cd_omega=0.15`였으나 엔진 로드 로그 기본값은 `0.000`이며 요청별 커널 적용값은 별도 기록되지 않았다.

**표 2B-2 · `LiveCodeBench v6` — `head40` 원본 (`test6.jsonl` `0..39`행, 수정 전 아카이브)**

| Arm | 기록 점수 (`n=40`) | 평균 토큰 | 모델 호출시간 합계 | 상태 / 유효성 |
| --- | ---: | ---: | ---: | --- |
| `T1` | `37/40 (92.5%)` | `9,850.7` | `2,686.8s` | 정상 (`infra_err=0`, `cap=0`) |
| `T2` | `37/40 (92.5%)` | `8,310.4` (`-15.6%`) | `4,801.2s` | 정상 (`infra_err=0`, `cap=0`) |
| `T3_cd` | `32/40 (80.0%)` | `5,658.7` | `3,351.8s` | **인프라 오류 포함 (무효)**: `E2BIG` `5건` 및 중도 재개 오염 포함 |
| `apex` | `30/40 (75.0%)` | `4,865.3` | `2,185.8s` | **인프라 오류 포함 (무효)**: `E2BIG` `10건` 및 v1 재개 오염 포함 |

**표 2B-3 · Colab G4 `AIME 2025` (`n=30 @ 24k`, `IQ3_S`, 순정 `Niko1221/Strata`)**

| Arm | 점수 (`n=30`) | 평균 토큰 (`vs T1`) | 평균 `tok/s` | 모델 호출시간 합계 | Length Cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T1` | `28/30 (93.33%)` | `10,486.3` | `145.1` | `2,167.4s` | `0` |
| `T2` | `26/30 (86.67%)` | `8,788.6` (`-16.2%`) | `70.6` | `3,734.0s` | `0` |
| `T3_cd` (`요청 ω=0.15`) | `28/30 (93.33%)` | `8,927.1` (`-14.9%`) | `71.4` | `3,752.4s` | `0` |

> **Phase 2 종료 상태**: **종료 (Closed)** (`HumanEval+ Direct/Think`, 로컬 및 Colab `AIME 2025`, 감사 완료된 `LiveCodeBench v6 stratified40` 마감; `GPQA-Diamond`는 게이트 접근 제한으로 미평가 보류, 선택 `64k` Phase 3 보류). 실행 노트북: [`colab/03_colab_upstream_eval_apex.ipynb`](colab/03_colab_upstream_eval_apex.ipynb).

### 3. Phase C · 모델 비의존 & 다언어 10개 저장소 라이브 검증 (`Qwen4-35B-A3B UD-Q8_K_XL`, `Strata 0.1.77 · DFlash2 · --loop-adapter 없음`, `2× RTX 3090`, 커밋 `87c0c74`)

> **원자료**: [`outputs/qwen4_35b_multilang_pr_eval.json`](outputs/qwen4_35b_multilang_pr_eval.json) (`backend_family: qwen4_moe`). **평가 세트**: 히든 테스트를 비공개로 둔 소형 저장소 10개(Python `pytest` 5개 + JavaScript ESM `node --test` 5개), `python -m fn_adapter.bench_multilang_pr --mode live`로 실행. 모델이 비루프 MoE이므로 이 실행은 2단 루프가 아니라 `BackendCapabilities`(`loop_passes` 미전송)와 `LanguageAdapter` 계층을 검증한다.

| 실행 | 후보 | 앵커 (히든) | 후보군 오라클 (히든) | **`FLoTriS-APEX` (히든)** | 역전 | 원본 무수정 | 오류 | 벽시계 시간 | LLM 호출 / 토큰 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1** · 고정 후보 검증 | 저장소별 사전 작성 A/B/C 패치 (의도적 결함 후보 포함) | `1/10 (10%)` | `6/10 (60%)` | **`10/10 (100%)`** | `0` | `10/10` | `0` | `246.55s` (`24.7s/저장소`) | `30` / `92,733` |
| **Run 2** · `--generate-candidates` (전체 E2E) | 모델이 `A_anchor` / `B_analytical` / `C_diverse` 생성 | **`10/10 (100%)`** | `10/10 (100%)` | **`10/10 (100%)`** | `0` | `10/10` | `0` | `378.83s` (`37.9s/저장소`) | `63` / `144,053` |

**Run 1 저장소별 상세** (`matched_expected_choice 10/10`):

| 저장소 | 언어 | 픽스처 `kind` | 유효 테스트 점수 | APEX 선택 | 앵커 | 오라클 | APEX |
| --- | --- | --- | --- | --- | :---: | :---: | :---: |
| `py_rate_limiter` | Py | `best_of_n` | `A 18 · B 24` | `B` | ✗ | ✓ | ✓ |
| `py_semver_range` | Py | `best_of_n` | `A 13 · B 17 · C 16` | `B` (CEGIS 수리 거부: `rejected_public_failed`) | ✗ | ✓ | ✓ |
| `py_cron_window` | Py | `tie_break` | `A 13 · B 18` | `B` | ✗ | ✓ | ✓ |
| `py_ledger_cegis` | Py | `unanimous_cegis` | `A 4 · B 9 · C 7` → `B_cegis 12` | `B_cegis` (Pareto `+3`) | ✗ | ✗ | ✓ |
| `py_antihack_trap` | Py | `anti_hardcoding_trap` | `A 23 · B 23 · C 17` (Differential `6 vs 6`, 앵커 유지) → `A_cegis 30` | `A_cegis` (Pareto `+7`) | ✗ | ✗ | ✓ |
| `js_lru_ttl_cache` | JS | `best_of_n` | `A 16 · B 21` | `B` | ✗ | ✓ | ✓ |
| `js_url_query_codec` | JS | `best_of_n` | `A 12 · B 20` | `B` | ✗ | ✓ | ✓ |
| `js_retry_backoff` | JS | `tie_break` | `A 22 · B 20` | `A` (앵커 유지) | ✓ | ✓ | ✓ |
| `js_invoice_cegis` | JS | `unanimous_cegis` | `A 13 · B 17 · C 16` → `B_cegis 28` | `B_cegis` (Pareto `+11`) | ✗ | ✗ | ✓ |
| `js_antihack_trap` | JS | `anti_hardcoding_trap` | `A 18 · B 27 · C 28` (Differential `B 8 vs C 9`) → `C_cegis 31` | `C_cegis` (Pareto `+3`) | ✗ | ✗ | ✓ |

- **Run 1**: 모든 후보가 히든 테스트에 실패한 저장소 4개를 모두 Unanimous-Failure Pareto CEGIS로 구제했다(`py_ledger_cegis +3`, `py_antihack_trap +7`, `js_invoice_cegis +11`, `js_antihack_trap +3` — 마지막은 `8 vs 9` Differential 동점 해소 후). `py_semver_range`의 수리안은 공개 테스트에 실패해 거부되었고(`rejected_public_failed`) 이미 정답인 `B`가 유지되었다. 순증: 앵커 대비 `+90 pp`, 후보군 오라클 대비 `+40 pp`.
- **Run 2**: APEX는 9/10 저장소에서 `A_anchor`를 유지했고, 1건(`js_invoice_cegis`, `C_diverse 37 → C_diverse_cegis 38`, `+1`)에서 Pareto CEGIS 수리를 승격했다. Differential Tie-Breaker는 8개 저장소에서 작동했고 역전은 `0`건이다.
- **공시 사항**:
  - 이 소형 저장소 10개에서는 8비트 `Qwen4-35B-A3B`가 단독으로 이미 `10/10`을 풀어(Run 2 앵커) Run 2의 **순증은 `+0`**이다. Run 2는 비루프 백엔드에서의 무회귀 안전성과 프로토콜 호환성을 보여 주며, 회복 효과는 결함 후보를 픽스처로 넣은 Run 1에서만 입증된다.
  - 라이브 모드에서는 오프라인 누수 감사를 실행하지 않는다(JSON의 `zero_leakage` 카운터 `0`은 미측정을 뜻한다). 테스트 생성기는 `repo_apex`가 만든 기본 저장소 컨텍스트만 받는다. 마찬가지로 오프라인 보상 해킹 트랩·대조 쌍(`anti_hardcoding_traps`)은 `--mode offline_deterministic`에서만 실행되며 이 라이브 수치에는 포함되지 않는다. 하드코딩 방지 게이트는 두 실행 모두에서 켜져 있었고, 승격된 라이브 수리를 하나도 거부하지 않았으며 그 수리는 모두 히든 테스트를 통과했다.
  - 두 실행 모두 저장소 단위 오류 `0`건(LLM 호출 `30` + `63`회, 모두 응답 반환). 실행마다 1회 호출이 토큰 한도에 도달했다(`truncated_calls: 1`). Run 2에는 픽스처 기대 선택이 없으므로 `matched_expected_choice`는 해당하지 않는다.
  - **언어 범위**: 라이브 실행 검증은 Python과 JavaScript/Node에 한정된다. Go/Rust 어댑터는 분할기·분류기 단위 테스트와 fail-closed 툴체인 점검(`go`/`cargo` 부재 시 통과가 아닌 `toolchain unavailable`로 보고)을 갖췄지만 라이브 실행 검증은 하지 않았다.

#### Phase C-2 · 소비자 16 GB GPU 초저비트 `Hard16` 멀티파일 실측 (`Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, 커밋 [`df02dff`](https://github.com/Burntgogi/FLoTriS/commit/df02dff))

> **환경**: `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` (3비트 XXS) · `Strata 0.1.77 · DFlash2 · --loop-adapter 없음` · `RTX 3070 Ti 8 GB + RTX 3070 8 GB` (총 `16 GB VRAM`) · `backend_family: qwen4_moe` (비루프 3후보 다양성: `A_base temp=0.0`, `B_analytical temp=0.35`, `C_diverse temp=0.65`). **원자료**: [`outputs/qwen4_35b_iq3xxs_hard16_eval.json`](outputs/qwen4_35b_iq3xxs_hard16_eval.json).

| 구성 | 전체 16과제 (`Hard16`) | `hard10` (10) | `unseen6` OOD (6) | 비고 |
| --- | ---: | ---: | ---: | --- |
| `A_base` 순정 단독 *(Auto-Salvage 제외)* | `6/16 (37.5%)` | `4/10 (40.0%)` | `2/6 (33.3%)` | `finish()` 제출 기준선 |
| `C_diverse` 순정 단독 *(Auto-Salvage 제외)* | `5/16 (31.2%)` | `5/10 (50.0%)` | `0/6 (0.0%)` | `temp=0.65` 분기 |
| `B_analytical` + Auto-Salvage | `7/16 (43.8%)` | `6/10 (60.0%)` | `1/6 (16.7%)` | `temp=0.35` 분기 |
| `A_base` + Auto-Salvage | `10/16 (62.5%)` | `8/10 (80.0%)` | `2/6 (33.3%)` | 턴 초과 미제출 워크스페이스 `+4` 구제 |
| **3단 `FLoTriS-APEX` 최종** | **`10/16 (62.5%)`** | **`8/10 (80.0%)`** | **`2/6 (33.3%)`** | **순정 대비 `+25.0 pp` (`1.67×`) · `hard10 2.0×` · 역전 `0` · 오라클 `10/11 (90.9%)` · 평균 `260.9s`** |

- **정직한 요인 분해 공시**: 순정 기준선(`6/16`) 대비 `+4` 순증(`scc_condensation_dag`, `regex_nfa_equiv`, `interval_dp_rollback`, `cron_dst_planner`)은 전량 **Auto-Salvage**(턴 한도 도달 시 공개 통과 워크스페이스 자동 구제) 기여다. `A_base + Auto-Salvage (10/16)` 위에 3후보 선택·CEGIS가 더한 순증은 **`+0`**이었다(역전 `0`건; 오라클 누락 1건 `exact_poly_gcd`). 주목할 점으로 16 GB VRAM의 35B `IQ3_XXS`가 기존 48 GB 125B `Qwen 3.8 IQ3_S`에서 `0/3` 실패했던 `sliding_quantile_heap`을 통과하며 `hard10`을 `8/10 (80.0%)` 동률로 맞췄고, `unseen6` OOD는 125B(`4/6`) 대비 `2/6`이었다.
- **`exact_poly_gcd` 정정 (3자 동점 버그, `v0.2.0-beta.1`에서 수정)**: 3후보 모두 유효 생성 명세 테스트에서 `20/20` 동점이었다. 당시 Differential 동점 해소는 `tied[:2]`만 비교해 `A_base`와 `C_diverse`만 Differential 테스트에서 각각 `+6`(각 `26`)을 받았고, 유일하게 히든 테스트를 통과한 `B_analytical`은 Differential 평가에서 빠져 `20`에 머물렀다. 그 결과 앵커 `A_base`가 유지되어 히든 테스트에 실패했다. `v0.2.0-beta.1`은 동점 후보 전원을 같은 Differential 테스트로 평가한다. 수정 후 이 실행을 다시 하지는 않았으므로 위 `10/16` 결과는 그대로다.

### 4. Phase D · 블라인드 `HeldOut50` 페어드 검증 및 삭제 규칙 집행 (`Qwen4-35B-A3B`, 동결 솔버 `2fc13dd`)

> **무오염 설계**: `flotris_q4` 코드를 보지 않는 두 독립 모델 계열이 각 25개씩 작성한 50개 멀티파일 Python 과제(`ho_01_*`..`ho_50_*`, `Hard16` 교집합 `0`, 동결 매니페스트 [`outputs/heldout50_manifest.json`](outputs/heldout50_manifest.json)). 모든 공개·히든 테스트는 오직 `api.evaluate`만 import하며, 동일 앵커 롤아웃 위에서 `A_anchor`와 `flotris_q4` v1.3을 쌍대 채점하고 정확 양측 이항 McNemar 검정으로 판정한다.

| 하드웨어 / 양자화 | 범위 | `A_anchor` Strict | **`A_anchor + Auto-Salvage`** | `flotris_q4` v1.3 *(자기오라클 K-Plan)* | `Auto-Salvage` vs Strict (`b/c`, `p`) | `v1.3` vs Salvage (`b/c`, `p`, 비용) | 원자료 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| **16 GB (`RTX 3070 Ti + 3070`) · `IQ3_XXS`** | **`50/50`** | `36/50 (72.0%)` | **`44/50 (88.0%)`** | `44/50 (88.0%)` | **`+8 / 0` (`p = 0.0078`, `1.00×`)** | `0 / 0` (`p = 1.000`, `3.33×` / `228.5s`) | [`qwen4_iq3_heldout50_v13_eval.json`](outputs/qwen4_iq3_heldout50_v13_eval.json) |
| **48 GB (`2× RTX 3090`) · `UD-Q8_K_XL`** | `21/50` *(앞 21)* | `16/21 (76.2%)` | **`18/21 (85.7%)`** | `18/21 (85.7%)` | `+2 / 0` (`1.00×`) | `0 / 0` (`p = 1.000`, `2.72×` / `532.3s`) | [`qwen4_udq8_heldout21_v13_snapshot.json`](outputs/qwen4_udq8_heldout21_v13_snapshot.json) |
| **통합 `Hard16 + HeldOut50` (`IQ3_XXS`)** | **`66/66`** | `42/66 (63.6%)` | **`54/66 (81.8%)`** | `54/66 (81.8%)` | **`+12 / 0` (`+18.2 pp`, `p = 0.00049`)** | 삭제 규칙 집행 | 통합 집계 |

- **자기오라클 K-Plan 격리 사유**: `HeldOut50`에서 총 `34/50` 문항이 에스컬레이션되었으나, 그중 **`28/34 (82.4%)`가 이미 히든 테스트를 통과한 정답 코드에 대한 자기 오라클 오탐**이었다. Strict Pareto + `min_pareto_gain=2`로 역전은 `0`건으로 막았지만, 실제 실패 6문항(`ho_04`, `ho_11`, `ho_18`, `ho_24`, `ho_28`, `ho_37`) 중 동일 모델 반례로 구출된 문항은 `0`건이었다.
- **양자화 동률 재현**: 서로 다른 GPU 장비(`RTX 3070 Ti + 3070` vs `2× RTX 3090`)에서 동일한 `ho_01..21` 21문항을 대조한 결과, 3비트 `IQ3_XXS`(`18/21`, 동일 21문항 앵커 평균 `63.56s`)와 8비트 `UD-Q8_K_XL`(`18/21`, 앵커 평균 `195.85s`)이 정확히 동률(`p=1.0`, `ho_05` IQ3 승 vs `ho_18` Q8 승)이었고, 3비트 쪽이 `3.08×` 빠르고 VRAM을 1/3만 사용했다.

### 5. Phase E · 이종 모델 교차 오라클 검증 (`v0.4.0-beta.1`, `CrossOracle12`, 커밋 `ec2dc48`)

> **3자 완전 블라인드 규약**: 제1 모델 계열(`gpt-6.2-astra`)이 `Hard16`·`HeldOut50`과 교집합 0인 고난도 멀티파일 12과제(`co_01_*`..`co_12_*`)를 출제하고, 제2 모델 계열(`claude-fable-5-2`)이 `hidden_test`와 `reference_edits`가 물리적으로 제거된 public-only 명세만으로 96개 스펙 오라클(과제당 8개, 정답 구현 기준 `96/96` 무오탐, 거부 `0`)을 작성한 뒤, 제3 모델 계열(`Qwen4-35B-A3B IQ3_XXS`, 16 GB)에서 쌍대 평가했다. **원자료**: [`outputs/cross_oracle12_claude_oracles.json`](outputs/cross_oracle12_claude_oracles.json) · [`outputs/qwen4_iq3_cross_oracle12_hetero_eval.json`](outputs/qwen4_iq3_cross_oracle12_hetero_eval.json).

| 구성 (`n=12`, `16 GB IQ3_XXS`) | 히든 통과 | Auto-Salvage 대비 (`b/c`) | 정답 앵커 오탐률 | `public_ok=True` 숨은 실패 탐지 | 로컬 평균 시간 (`vs 앵커`) |
| --- | ---: | --- | ---: | ---: | ---: |
| `A_anchor` Strict | `8/12 (66.7%)` | — | — | — | `66.3s` (`1.00×`) |
| `v0.3.0` `A_anchor + Auto-Salvage` | `9/12 (75.0%)` | 기준선 (Strict 대비 `+1`) | — | — | `66.3s` (`1.00×`) |
| 동일 모델 자기오라클 대조군 | *(진단용)* | — | **`7/9 (77.8%)`** | **`0/2`** *(`co_01`, `co_11` 미탐)* | — |
| **`v0.4.0-beta.1` 이종 교차 오라클 K-Plan** | **`12/12 (100.0%)`** | **`+3 / 0` (`+25.0 pp`, `p=0.25`)** | **`0/9 (0.0%)`** *(쌍대 McNemar `p=0.015625`)* | **`2/2`** *(`co_01`, `co_11` 탐지·구출)* | **`106.1s` (`1.60×`)** |

- **한계 공시**: `CrossOracle12`는 `n=12` 소표본이므로 실패 `3/3` 전원 구출의 양측 McNemar `p=0.25`다(따라서 정식 대신 `v0.4.0-beta.1` 라벨 부여). `1.60×` 오버헤드는 로컬 피평가 GPU 시간 기준이며, 외부 오라클 1회 생성 비용은 별도다.

---

## 기여 안내

**FLoTriS**는 현재 `v0.4.0-beta.2` (`0.4.0b2`, 안정판 `v0.3.0`은 `main` 태그 완료; [CHANGELOG.md](CHANGELOG.md)) 단계이며, 실전 검증 리포트와 코드 기여(Issue / PR)를 모두 환영합니다.

### 우선 환영하는 기여 분야
1. **다양한 하드웨어 · 양자화 검증 리포트**: `IQ3_S` 외 `UD-Q4_K_XL`, `IQ2_XS` 및 단일 GPU(`RTX 4090/5090`, `RTX PRO 6000`, `A100/H100/H200`)에서의 속도·정확도·메모리 실측 공유.
2. **비-Python 테스트 러너 확장**: Python(`pytest`)과 JavaScript/Node(`node --test`)는 라이브 검증 완료. Go(`go test`)·Rust(`cargo test`) 라이브 실행, `npm test` / Jest / Vitest 래퍼, TypeScript 저장소 지원 기여를 환영합니다.
3. **추론 백엔드 연동 개선**: 순정 `Niko1221/Strata`, `vLLM`, `SGLang`, `llama-server` 환경에서의 호환성·스트리밍·도구 호출 복구 및 새 `BackendCapabilities` 계열·프로필 추가.
4. **벤치마크 재현 및 버그 제보**: `flotris-bench`로 측정한 `LiveCodeBench`, `AIME`, `GPQA`, `HumanEval+` 결과나 엣지케이스 재현 리포트.

### PR 및 이슈 제출 규약
- **불변식 준수**: 모든 변경은 ① 기본 경로(`T=1`) 속도·품질 무열화, ② `FLoTriS-APEX` 격리 실행(원본 저장소 무수정 · 히든 테스트 비노출), ③ Strict Pareto CEGIS(0 회귀) 원칙을 지켜야 합니다.
- **테스트 필수**: PR 제출 전 `python -m pytest -q` 전체 통과를 확인하고(속성 기반 스위트는 `pip install -e ".[dev]"` 후 실행), 새 정책·수리 규칙에는 단위 테스트를 추가해 주세요.
- **보안**: APEX HTTP 엔드포인트는 저장소 코드를 실행합니다. 관련 변경은 [RUNBOOK.md](RUNBOOK.md#3-security-model)의 통제와 `tests/test_beta_hardening.py`의 음성 테스트를 유지해야 합니다.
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
