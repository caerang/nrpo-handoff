# 연구 요약 (지도교수 전달용) — swarm-grpo / NRPO

> 목적: 연구 제안 → 실험 설계(문제 설정·구현) → 경과·결과 → 결론·한계를 간략 목록으로 정리.
> 코드와 함께 전달용. 모든 수치는 동일 기준(matched footing)으로 재집계된 값.

---

## 1. 연구 제안 (목적·가설)

- **한 줄 목표**: GRPO의 "그룹"을 *공간 이웃 에이전트*로 재정의한 **NRPO(Neighbor-Relative Policy Optimization)**가, swarm 편대 제어에서 기존 critic-free baseline(M²GRPO)을 능가하는지 검증.
- **배경**: GRPO(critic 없이 그룹 내 보상 z-score로 advantage) → M²GRPO(그룹 = 한 에이전트의 G개 병렬 환경, episode 단위). 약점: 에이전트 간(cross-agent) 공간 관계 미활용.
- **NRPO 아이디어**: advantage $A^i = (r^i - \mu^{N(i)})/(\sigma^{N(i)}+\epsilon)$ — 같은 시점 *이웃 에이전트* 대비 정규화(**step 단위·cross-agent**). 분자 $r^i-\mu^{N(i)}=(L_{rw}r)_i$ (그래프 라플라시안 = consensus 잔차)와 동치.
- **핵심 가설(검증 대상)**:
  - H1: NRPO가 M²GRPO를 성능에서 능가.
  - H-largeN: **에이전트 수 N을 키우면(희소 국소 그래프) NRPO 우위가 N과 함께 커진다** (이 연구의 핵심 베팅).

---

## 2. 실험 설계 (문제 설정 & 구현)

### 2.1 환경 — `VFormationEnv` (Dec-POMDP)
- N 에이전트(리더 1 + 팔로워), V자/격자 편대. 세계 10m×10m, 연속 force 행동 $(f_x,f_y)\in[-1,1]^2$.
- 관측: 자기 pos/vel, 목표 상대위치, 이웃 상대 pos/vel → 차원 $6+4(N{-}1)$(완전그래프) / $6+4k$(희소 국소 k-이웃, **N-무관**).
- 보상: $r^i=-\lambda_1\lVert p^i-p^{i*}\rVert-\lambda_2\mathbb{1}[\text{collision}]$ (전진항 $\lambda_3{=}0$). → 보상차가 *오로지 편대 오차*에서 발생.

### 2.2 비교 대상 (baselines)
- **MAPPO** (중앙 critic, 참고용 — budget 비매칭), **M²GRPO** (1순위 critic-free baseline), NRPO(+KL).
- 공정성: **셋 다 동일 MLP actor**(hidden 64, 2-layer) → advantage 규칙만 비교(원논문 미제공 통제).

### 2.3 평가 프로토콜 (공정 비교)
- **matched footing**: 각 알고리즘 eval 곡선에서 best / last-window / final 감소율을 *동일하게* 산출, drift = best−final.
- PASS = 편대 오차 50% 이상 감소. 3 seed. (초기 "NRPO 승리"는 NRPO=best vs M²GRPO=final이라는 cherry-pick 산물 → 제거.)

### 2.4 구현 (코드, TDD)
- `src/algorithms/`: `mappo.py`, `m2grpo.py`, `nrpo.py`(advantage·KL·분모 모드·α/Δ·self-baseline 변형).
- `src/envs/v_formation_env.py`(편대·국소관측·외란), `src/train_{mappo,m2grpo,nrpo}.py`(플래그·로깅).
- `tests/`: 알고리즘·환경·통합 단위테스트(TDD: 작성→실패→구현→통과). 핵심 불변식(common-mode 회복, Laplacian 동치 등) 검증.
- 실행: Docker(`docker compose run --rm swarm-grpo python src/train_*.py ...`), GPU RTX6000 Ada.

---

## 3. 실험 경과·결과 (목적 / 내용 / 결과)

| # | 목적 | 내용 | 결과 |
|---|------|------|------|
| **E1** | H1 공정 검증 | 소규모 V(N=5) matched-footing 재집계 | **H1 기각** — best 동률(72.2 vs 73.0), final 열세(61.6 vs 67.8), drift 더 큼(10.7 vs 5.2pp). |
| **E2** | 불안정(drift) 원인 분리 | 분모 σ: neighbor→global 교체 | drift 제거(12.4→3.9pp)되나 **V서 여전히 M²GRPO 못 이김** → "분모는 원인 아님" 단서. |
| **E3** | **H-largeN 검증(핵심)** | 희소 격자(k=4)·국소관측, **N∈{5,10,20,50}** × NRPO/M²GRPO/MAPPO × 3 seed = 36 run | **KILL** — Δ(NRPO−M²GRPO) final% = **{−17.8,−22.6,−1.9,−16.0}**. 모든 N 열세, N↑서 추세 없음 → 사전등록 반증 충족, **N=1000 미착수로 종료**(risk-first). |
| **E4** | 패배의 근본 원인(이론) | 보상=common+differential 분해, 분자=$L_{rw}r$ | **분자가 common mode(=협력 목적) 제거.** $L_{rw}\mathbf{1}{=}0$은 임의 그래프·임의 N서 성립 → **N-무관 구조적 한계**(스케일로 극복 불가). rank는 목적과 부분상관이라 NRPO도 40–60% 학습하되 천장 저하. |
| **E5** | "겉보기 이득"의 진짜 원인 귀인 | V(N=5) 통제: α-shift·Δ·step/episode·KL·self-baseline 격자 | **이웃·step·α·KL 전부 레버 아님** (이웃 빼면 오히려↑: raw Δ 87.5·self+Δ 87.9 ≥ neighbor+Δ 85.0; step−episode=−0.1; KL=+3.3). M²GRPO 대비 +15.5는 **학습설정(lr/clip; M²GRPO under-tuned ±14.8)**. |
| **E6** | 이론이 예측한 "유리 regime" 검증 | 보상에 공간-공통 외란 주입 → neighbor vs self | 이중해리 *양성처럼* 보였으나 **contrived**(NRPO 정의=승리조건; 물리 외란선 소멸) → **우월성 근거 불채택**, 메커니즘 인과확인용으로만. |
| **E7** | novelty·포지셔닝 점검 | 선행조사 + 핵심 2편 정독 | 우리 진단 = **factoredness/difference-reward(Wolpert&Tumer 2001, Agogino&Tumer 2004) 원리의 한 사례**. SD는 DARLING 2025 선점, Laplacian 동치는 기존 정리 → **novelty 얇음**(정직 강등 필요). |

---

## 4. 결론

- **NRPO(이웃-상대 credit)는 N을 키워도 M²GRPO를 성능에서 넘지 못한다** — *실험*(N=5~50 추세 없음) + *이론*(common mode를 N-무관하게 제거) 양면으로 확정.
- 패배는 "이번 규모에서 졌다"가 아니라 **규모로 극복 불가한 구조적 한계**. 출발 가설(H-largeN) 기각.
- **살아남는 가치**: ① 메커니즘 규명(common/differential, Laplacian null-space) ② 재현 가능한 음성 결과 ③ 방법론 교훈(matched-footing, 적대적 귀인, risk-first cheap-kill로 N=1000 낭비 회피).

## 5. 한계 (정직)

- 단일 과제(V-formation)·보상≈−(eval 지표)라 credit이 쉬움 → 일반화 제약.
- n=3, 통계 검정 없음.
- novelty가 difference-reward 문헌에 상위 원리로 선점됨 → 국제 venue는 경계, **국내 학술대회 포스터급**이 정직한 산출 수준.

## 6. 산출물 (코드·문서·논문)

- **코드**: `src/`(알고리즘·환경·학습), `tests/`(단위테스트), `scripts/`(실험 런처·집계: `run_trend_phase1.sh`, `aggregate_*.py` 등). 결과: `results/`.
- **분석 문서**: `docs/trend-phase1-results.md`(E3), `docs/nrpo-rootcause-explained-ko.md`(E4 직관해설), `docs/a1c1-results.md`(E5), `docs/disturbance-results.md`(E6), `docs/internal-report-nrpo-largeN.md`(종합 보고), `docs/paper-analysis-{agogino-tumer-2004,wolpert-tumer-coin}.md`(E7).
- **논문/포스터**: `docs/paper-en/main_v3.{tex,pdf}`(정직한 음성/진단 full paper), `docs/poster-en/poster.main_v1.{tex,pdf}`(영문 포스터) + `poster.main_v1.ko.{tex,pdf}`(한글).
- **연구 방향 검토(PI)**: `_workspace/00_director_direction_2026-06-29.md`, 선행조사 `_workspace/02_surveyor_litreview.md`.
