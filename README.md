<p align="center">
  <img src="assets/banner.svg" alt="FLoTriS — Qwen 3.8 Flash-Next 3단 루프 변속 프록시 & 자체 설계 FLoTriS-APEX 검증 엔진 배너" width="100%">
</p>

<h1 align="center">FLoTriS</h1>

<p align="center">
  <strong>Qwen 3.8 Flash-Next 3단 루프 변속 프록시 &amp; 자체 설계 <code>FLoTriS-APEX</code> 검증(3후보·반례·CEGIS) 엔진</strong><br>
  로컬 <code>RTX 3090 × 2</code> 위의 3비트 <code>Qwen3.8-Flash-Next (IQ3_S)</code>에서<br>
  1단 고속(<code>T=1</code>) · 2단 위임 루프 변속(<code>T=2/3</code>) · 3단 자체 설계 <code>FLoTriS-APEX</code> 검증을 결합합니다.
</p>

<p align="center">
  Built by <strong>Serio</strong> · Powered by
  <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> ·
  <a href="https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next">alesha-pro/Looped-Qwen3.8-Flash-Next</a> ·
  <a href="https://github.com/jasontitus/loopedqwen">jasontitus/loopedqwen</a> ·
  <a href="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF">ISTA-DASLab</a> ·
  <a href="https://github.com/Burntgogi/kar-plain">Burntgogi/kar-plain</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hardware-2%C3%97%20RTX%203090%20(IQ3__S)-1f6feb?style=flat-square" alt="하드웨어: 2x RTX 3090 IQ3_S">
  <img src="https://img.shields.io/badge/Hard%2016%20Clean-12%2F16%20(75.0%25%20%C2%B7%204.0%C3%97)-2ea043?style=flat-square" alt="하드 16과제 클린 단일실행: 12/16">
  <img src="https://img.shields.io/badge/HumanEval%2B%20Think-95.1%25%20(-39.2%25%20tok%20%C2%B7%20-8.3%25%20time)-1f6feb?style=flat-square" alt="HumanEval+ Think 95.1%">
  <img src="https://img.shields.io/badge/Oracle%20Capture-100%25%20(0%20Reversals)-8957e5?style=flat-square" alt="오라클 포획률 100% 역전 0건">
  <img src="https://img.shields.io/badge/Local%20Tests-130%20Passed-2ea043?style=flat-square" alt="로컬 테스트 130 통과">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-d29922?style=flat-square" alt="라이선스: Apache-2.0"></a>
</p>

<p align="center">
  <a href="#예시">예시 (글·도해·웹·영상)</a> ·
  <a href="#설치-및-운영">설치 및 운영</a> ·
  <a href="#사용법">사용법</a> ·
  <a href="#작동-원칙">작동 원칙</a> ·
  <a href="#확인한-범위">확인한 범위</a> ·
  <a href="#참고-루프-저장소-벤치마크-실측-및-계획">공식 5종 벤치마크</a> ·
  <a href="#참고-저장소-및-감사">감사</a>
</p>

**FLoTriS**(*Flash-Next · Loop · Tri · Shift*)는 일상 대화와 미위임 도구 호출을 **1단(`T=1`) + MTP 49K 가속(`123~134 tok/s`)** 풀스피드로 처리하고, 명시적 위임 코딩 턴에만 **2단 루프 변속(`T=2`, 오류 직후 `T=3`)**을 켠 뒤, 난해한 버그·PR은 **3단 자체 설계 `FLoTriS-APEX` 검증 엔진**으로 격리 돌파합니다.

```bash
python -m fn_adapter.repo_apex \
  --repo /path/to/git-repo \
  --issue "Fix boundary bug in clamp(x, lo, hi)" \
  --test-cmd "pytest -q" \
  --candidate A=cand_a.diff --candidate B=cand_b.diff \
  --base-url http://127.0.0.1:18091
```

---

## 예시

`/kar-plain` 원칙에 따라 **FLoTriS** 및 자체 설계 **FLoTriS-APEX**의 작동 구조와 실측 결과를 **글, 도해, 인터랙티브 웹, 60초 영상** 네 가지 형식으로 정리했습니다. 모든 수치는 외부 독립 `pytest` 및 공개 하네스 실측값이며, 원자료의 사실과 확인된 한계를 구분해 기록했습니다.

| 형식 | 살펴볼 내용 | 결과물 |
| --- | --- | --- |
| **글** | 문제 정의, 3단 루프 변속 & FLoTriS-APEX 설계, 실측 수치와 한계 | [핵심 정리 전문](outputs/article.txt) |
| **도해** | 1단 고속 · 2단 위임 변속 · 3단 FLoTriS-APEX 반례·CEGIS 흐름도 | [SVG 도해](outputs/diagram.svg) · [Mermaid 원본](outputs/diagram.mmd) |
| **웹** | 요청 경로 시뮬레이터, FLoTriS-APEX 4사례 체험, 실측 비교 차트 | [단일 HTML 웹페이지](outputs/index.html) |
| **영상** | 6개 장면으로 따라 보는 60초 한국어 자막 작동 설명 | [60초 WebM (VP9)](outputs/qwen38-fn-apex.webm) · [60초 MP4](outputs/qwen38-fn-apex.mp4) · [SRT 자막](outputs/qwen38-fn-apex.srt) |

### 글로 읽기

> Qwen 3.8 Flash-Next (`IQ3_S`)는 일반 대화가 빠르지만, 기본 설정(`Stock T=1`)으로 복잡한 멀티파일 파이썬 버그를 풀면 16개 하드 과제 중 3개(`18.8%`)만 통과하고 처음 보는 유형은 `0/6`에 그쳤다. 모델 본체 가중치와 한자 혼입 금지 정책·NVMe 보호(`--resident-experts`)는 그대로 둔 채, **FLoTriS** 3단 루프 변속(1단 고속 `T=1`, 2단 위임 `T=2/3`, 3단 자체 설계 **FLoTriS-APEX** 3후보 + Auto-Salvage + 독립 반례 + CEGIS 자가 수리)을 적용해 클린 단일 실행 `12/16 (75.0%, 4.0×)`과 오라클 포획 `100%`, 역전 `0건`, 그리고 `HumanEval+ Think (164)`에서 `95.12%` · 사고 토큰 `-39.2%` · 실제 벽시계 시간 `-8.3%` 단축을 달성했다.

[핵심 정리 전문 읽기](outputs/article.txt)

### 도해로 보기

<p align="center">
  <a href="outputs/diagram.svg"><img src="outputs/diagram.svg" alt="FLoTriS 3단 루프 변속 및 자체 설계 FLoTriS-APEX 검증 흐름도" width="820"></a>
</p>

### 웹에서 직접 탐색하기

[![FLoTriS 요청 경로 시뮬레이터와 FLoTriS-APEX 단계별 체험을 담은 인터랙티브 웹페이지 미리보기](assets/web-preview.jpg)](outputs/index.html)

[`outputs/index.html`](outputs/index.html)은 외부 의존성이 없는 단일 HTML 파일입니다. 내려받아 브라우저에서 바로 열면 ① FLoTriS 3단 변속·위임 헤더 시뮬레이터, ② 실제 Hikari 과제 4건의 `FLoTriS-APEX` 5단계 체험(`dijkstra_k_shortest`, `b_tree_split_merge`, `scc_condensation_dag`, `rational_rref_solver`), ③ 실측 벤치마크 전환 차트(고난도 16과제 + `HumanEval+` Phase 1), ④ 도해·영상을 함께 탐색할 수 있습니다.

### 영상으로 따라 보기

[![FLoTriS 60초 작동 설명 동영상의 핵심 구간 움직이는 미리보기](assets/video-preview.gif)](outputs/qwen38-fn-apex.webm)

위 이미지는 60초 영상 중 핵심 구간(3단 변속 · FLoTriS-APEX 반례/CEGIS · 실측 비교)의 18초 미리보기입니다. 전체 영상은 [60초 WebM (VP9)](outputs/qwen38-fn-apex.webm) 또는 [60초 MP4](outputs/qwen38-fn-apex.mp4)를 재생하세요. 1280×720 · 24fps이며 한국어 자막([SRT](outputs/qwen38-fn-apex.srt))이 화면에 내장되어 있습니다(음성 나레이션 없음).

---

## 설치 및 운영

### 요구 환경
- **추론 서버 (Hikari 기준)**: `2× RTX 3090 (48 GB VRAM)`, `64 GB RAM`, `Strata` (`v0.2.29-mtp49k` 또는 원본 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) — `--resident-experts`, `--loop-adapter`, 선택 4.1 MB `--super-adapter`, `--mtp-draft-vocab` 49K, `STRATA_KO_UTF8_TABLE`).
- **로컬 / 프록시 클라이언트**: Python 3.11+, `pytest`, `numpy` (`FLoTriS-APEX` 범용 Git 저장소 검증 시 `git`).

### 로컬 설치 및 테스트

```bash
git clone https://github.com/Burntgogi/FLoTriS.git
cd FLoTriS
pip install -e .
python -m pytest -q
```

설치 후 `flotris-proxy`, `flotris-apex`, `flotris-bench` CLI 명령을 바로 사용할 수 있습니다.

### FLoTriS 변속 프록시 상시 실행 (`127.0.0.1:18091 -> 18081`)

```bash
export STRATA_API_KEY="<your-strata-api-key>"
flotris-proxy \
  --host 127.0.0.1 --port 18091 \
  --upstream http://127.0.0.1:18081 \
  --plain-default-loop-passes 1 \
  --adaptive-superloop \
  --adaptive-require-delegation \
  --compact-tool-output
# 순정 Niko1221/Strata 또는 일반 OpenAI 호환 서버(vLLM 등) 앞단에서는 --omit-super-scale 추가 권장
```

Hikari systemd 배포, `ROLLBACK.sh` 복구 절차 및 상세 설정은 [RUNBOOK.md](RUNBOOK.md)를 참고하세요.

---

## 사용법

| 단계 / 목적 | 호출 방식 | 적용 동작 |
| --- | --- | --- |
| **1단** 일반 채팅 · 빠른 질의 | `POST http://127.0.0.1:18091/v1/chat/completions` (기본 요청) | `loop_passes=1`, MTP 49K 풀스피드 (`123~134 tok/s`), 한자 혼입 금지 유지 |
| **1단** 미위임 단발 도구 호출 | `tools` 포함 기본 요청 (위임 헤더 없음) | `loop_passes=1` 고속 유지 + 도구 출력 축약 + 깨진 JSON 인자 수리 |
| **2단** 위임 코딩 에이전트 턴 | 헤더 `X-FN-Loop-Delegate: 1` (또는 `X-FN-Profile: agent`, `-agent` 모델명, 바디 `fn_loop_delegate: true`) | 정상 턴 `T=2` (사고 토큰 `-39%`), 직전 도구 오류·실패 시 `T=3` 자동 승격 |
| **3단** `FLoTriS-APEX` Git 검증 (CLI) | `python -m fn_adapter.repo_apex --repo . --issue "..." --test-cmd "pytest -q" --candidate A=a.diff --candidate B=b.diff` | 격리 체크아웃 검증 + 독립 반례 + Differential + Pareto CEGIS (`--apply` 전 원본 무수정) |
| **3단** `FLoTriS-APEX` Git 검증 (HTTP) | `POST http://127.0.0.1:18091/fn-proxy/apex-repo-verify` | 라이브 IDE/에이전트용 읽기 전용 격리 검증 API |
| 프록시 상태·통계 확인 | `GET http://127.0.0.1:18091/fn-proxy/stats` | 평문/에이전트 요청 수, 오류 승격 수, APEX 호출 수 조회 |

---

## 작동 원칙

1. **1단 고속 무열화 기본값**: 일반 채팅과 미위임 도구 호출에는 `loop_passes=1`을 기본 적용해, `HumanEval+ Direct`에서 확인된 강제 `T=2`의 `-1.83 pp` 열화 및 `+33%` 지연을 차단합니다. 기존 한국어 한자 혼입 금지 정책(`STRATA_KO_UTF8_TABLE`)과 `--resident-experts`(NVMe 페이징 0)는 그대로 유지합니다.
2. **2단 위임형 루프 변속**: 명시적 위임 시에만 `T=2`(오류 복구 턴 `T=3`)로 변속합니다. `HumanEval+ Think (164)` 실측에서 초당 토큰 속도는 낮아지지만 사고 토큰이 `-39.2%` 줄어 **정답률 상승(`+1.22 pp`)과 총 벽시계 시간 단축(`-8.3%`)**을 동시에 얻습니다.
3. **3단 자체 설계 `FLoTriS-APEX` — 동일 서버 0ms 3후보 탐색**: 추가 VRAM이나 모델 재로딩 없이 요청 파라미터만으로 `A_base (s=0, temp=0)`, `B_super (4.1 MB s=1, temp=0)`, `C_diverse (s=0, temp=0.65)` 3후보를 생성합니다.
4. **Auto-Salvage & 확증 편향 0% 독립 반례**: 턴 초과로 `finish()`를 못 불러도 공개 테스트를 통과한 코드는 자동 회수합니다. 반례·메타모픽 테스트 생성기에는 후보 패치를 절대 노출하지 않으며, 전원 실패 환각 테스트는 CodeT 필터로 폐기하고 동점 시 `unified diff` 기반 Differential 테스트로 분별합니다.
5. **Strict Pareto CEGIS Gate**: 실패 반례로 코드를 1회 외과적 수리하되, **공개 테스트 통과 + 기존 통과 테스트 0건 회귀 + 통과 테스트 수 엄격 증가** 3조건을 동시에 만족할 때만 승격합니다.

---

## 확인한 범위

### 1. 클린 단일 실행 멀티파일 16과제 (`v0.2.29-mtp49k`, 외부 독립 `pytest`, 히든 누수 `0%`)

| 구성 | 전체 16과제 | Hard10 (10) | Unseen6 OOD (6) | 비고 |
| --- | ---: | ---: | ---: | --- |
| Stock `T=1` (원본) | `3/16 (18.8%)` | `3/10 (30.0%)` | `0/6 (0.0%)` | 기준선 |
| `B_super` 단독 (4.1 MB) | `8/16 (50.0%)` | `6/10 (60.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 개별 성적 |
| `A_base` 단독 (`T=2`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 기준 앵커 |
| `C_diverse` 단독 (`temp=0.65`) | `9/16 (56.3%)` | `7/10 (70.0%)` | `2/6 (33.3%)` | 동일 단일 실행 내 다양성 분기 |
| **3단 `FLoTriS-APEX` 클린 단일 실행** | **`12/16 (75.0%)`** | **`8/10 (80.0%)`** | **`4/6 (66.7%)`** | **Stock 대비 `4.0×` · 오라클 `12/12 (100%)` · 역전 `0`** |

- **누적 선택 정확도**: 총 36회 과제 평가(v1 16 + v2 타겟 4 + v2 클린 16)에서 **누적 오라클 포획 `26/26 (100.0%)`**, `A_base` 대비 **역전 `0건`** (보완 합산 최대 `14/16 = 87.5%`, `unseen6 6/6`).
- **CEGIS 자가 치유 실증**: `dijkstra_k_shortest` (2회 독립 재현) 및 `cron_dst_planner`에서 실패 후보를 통과 패치로 수정.
- **라이브 운영 검증 (`:18091` / `:18081`)**:
  - 실제 임시 Git 저장소 대상 `POST /fn-proxy/apex-repo-verify` 라이브 호출: 21개 독립 pytest 생성 → `B_complete (21/21)` vs `A_missing_err (18/21)` 정선(`20.61s`, 원본 무수정).
  - 가드레일: `3-Probe 3/3` (한자 혼입 `0`건), `direct8 6/8` (회귀 `0%`), `EXPERT_BLOB_FDS=0`, 장시간 부하 Strata 누적 `write_bytes ≈ 96 KB`, 로컬 `pytest 130 passed (0 warnings)`.
- **확인된 한계**: `sliding_quantile_heap`과 `rational_rref_solver`는 클린 단일 실행에서 3후보 모두 히든 실패(`oracle=0`)로 현 `IQ3_S` 모델의 실측 상한선입니다. 또한 `FLoTriS-APEX` 전체 3후보 실행은 단일 슬롯 기준 평균 5분(315~337초)이 소요되어 비동기 작업에 적합합니다.

---

## 참고 루프 저장소 벤치마크 실측 및 계획

참고 저장소([`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next))의 공식 5종 벤치마크를 소비자 **`IQ3_S`** 환경에서 2개 트랙으로 검증하고 있습니다 (상세 규약: [docs/UPSTREAM_BENCHMARK_PLAN.md](docs/UPSTREAM_BENCHMARK_PLAN.md)).

### Phase 1 완료 — Hikari `IQ3_S` (`:18091`, 총 820회 실측)

| 스위트 (`n=164`) | Arm | 통과 (`pass@1`) | 쌍별 변화 (`vs T1`) | 평균 토큰 | 디코드 속도 | 총 벽시계 시간 | Length Cap |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **HumanEval+ Direct** | `T1` | `155/164 (94.51%)` | 기준 | `226.5` | `131.3 tok/s` | `282.9s` (4.7분) | `2` |
| **HumanEval+ Direct** | `proxy_default` (`:18091`) | `152/164 (92.68%)` | `+0/-3` | `233.9` (`+3.3%`) | **`133.8 tok/s`** | `286.7s` (4.8분) | `3` |
| **HumanEval+ Direct** | `T2` (강제 루프) | `152/164 (92.68%)` | `+2/-5` (`-1.83 pp`) | `214.6` (`-5.2%`) | `93.7 tok/s` | `375.8s` (6.3분, `+33%`) | `0` |
| **HumanEval+ Think** | `T1` | `154/164 (93.90%)` | 기준 | `1,254.8` | `123.5 tok/s` | `1,666.2s` (27.8분) | `1` |
| **HumanEval+ Think** | **`T2` (Looped)** | **`156/164 (95.12%)`** | **`+3/-1` (`+1.22 pp`)** | **`763.0` (`-39.2%`)** | `81.9 tok/s` | **`1,527.4s` (25.5분, `-8.3%`)** | **`0`** |

> **검증 주석 (`Direct` `T1` vs `proxy_default` 3문항 차이 규명)**: `HumanEval/22` 재현 시험에서 `:18081` 직결 `T1`과 `:18091` `proxy_default`는 5/5 바이트 단위 완전 일치(`119 tok`)를 확인했고, `HumanEval/116`은 프록시 없는 `:18081` 직결 반복 호출에서도 `1024 / 379 tok`로 변동했다. 즉 3문항 차이는 프록시 결함이 아니라 `--spec 4` MTP 투기 디코딩·FP16 경계 토큰 비결정성에서 기인한다.

### Phase 2 / 3 진행 현황 (Colab 소비자 `IQ3_S` + 원본 `Niko1221/Strata`)

| 단계 | 대상 벤치마크 | 상태 | 실행 노트북 |
| --- | --- | --- | --- |
| **Phase 2 (`24k` Gate-2)** | `LiveCodeBench v6 (40)` + `AIME 2025 (30)` + `GPQA-Diamond (50)` (`T1, T2, T3_cd, APEX`) | **Colab 진행 중** | [`colab/03_colab_upstream_eval_apex.ipynb`](colab/03_colab_upstream_eval_apex.ipynb) |
| **Phase 3 (`64k` Full, 선택)** | 공식 5종 731문항 전체 (`LiveCodeBench 175`, `GPQA 198`, `AIME 30`, `HE+ 328`) | 대기 | 동일 노트북 셀 7 |

---

## 참고 저장소 및 감사

**FLoTriS** (제작: **Serio**)는 아래 오픈소스 프로젝트와 연구 결과 위에서 구축되었습니다. 모든 원저자와 기여자분들께 깊이 감사드립니다.

- **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)**: 소비자 GPU에서 125B급 MoE 모델을 빠르고 안정적으로 구동하게 해 준 핵심 추론 엔진 원본이며, 네이티브 루프 및 `LoopCD` 지원을 제공합니다.
- **[`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) & [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)**: `Qwen3.8-Flash-Next`용 순환 루프 어댑터(`ckpt_final.safetensors`), 멀티-GPU cyclic split, 및 공식 5종 페어드 벤치마크 설계의 직접 기반이 되었습니다.
- **[`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen)**: Looped Qwen 아키텍처, `LoopCD-Hidden` 및 저비트 양자화 루프 스케일링 통찰을 참고했습니다.
- **[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) & [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)**: 기반 모델과 고효율 `IQ3_S` GSQ-RCO 양자화 가중치를 제공했습니다.
- **[`harness-hub/Qwen3.8-27B-super-adapter`](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter)**: Dense-Spine 초경량 어댑터 설계 방향에 영감을 주었습니다.
- **[`Burntgogi/kar-plain`](https://github.com/Burntgogi/kar-plain)**: 본 저장소의 README 구성과 글·도해·웹·영상 4형식 `/kar-plain` 설명 제작 방식을 참고했습니다.
- **[`robonuggets/be-ambitious`](https://github.com/robonuggets/be-ambitious)**: 원시 실패 데이터 기반 반복 돌파(Auto-Salvage, Metamorphic Oracle, CEGIS) 방법론을 적용하는 데 참고했습니다.

---

## 라이선스

이 저장소의 소스 코드와 문서는 [Apache License 2.0](LICENSE)으로 배포됩니다. 참고한 외부 모델·엔진·가중치는 각 원저장소의 라이선스(MIT, Apache 2.0 등)를 따릅니다.
