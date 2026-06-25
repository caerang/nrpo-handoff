# 일반성 입증 실험 계획 — Signal Degradation as a General Group-Relative Normalizer-Collapse Phenomenon

작성: 2026-06-22 · 갱신: 2026-06-23 · 상태: **계획 (실행 전, 타깃 재조정됨)**.
관련: `docs/a3b-results-analysis.md`(SD=방향성 drift·KL=복원력), `docs/sd_metrics.md`(A3a 증폭), `docs/result_summary.md`(matched footing), `docs/paper-improve-plane.md`(평가).

> **이 문서는 새 세션이 추가 컨텍스트 없이 그대로 실행할 수 있도록 자기완결적으로 작성한다.**

> **🎯 타깃 재조정 (2026-06-23, 전략 결정):** "**swarm-formation 도메인 유지 + venue 현실화**"로 확정.
> 메인 ML 학회·LLM-RL 재이주는 **off**. **본 타깃 = L4DC(1순위, learning↔control 브릿지) + MARL/robot-learning 워크숍(빠른 리허설), RA-L 대안.**
> 이 계획은 *메인 트랙*용으로 작성됐으나 **L4DC에 더 잘 맞는다**(핵심이 분석·인과 개입이라). 재조정:
> - **유지(L4DC 핵심)**: A4(M²GRPO 정규화 붕괴 토글) + **A5(σ-floor 인과 개입)** + 5 seeds + 통계 검정.
> - **추가(control venue 가점)**: **Fiedler value ↔ 수렴속도** 경험적 연결을 dynamics 언어로 (H3·Laplacian 떡밥 활용).
> - **축소**: 두 번째 환경 simple_spread 풀 통합 → **선택**(formation 기하 변형 line/circle로 가볍게 대체 가능). "벤치마크 우위" 압박 없음.
> - **삭제**: LLM-RL 재이주(off). → GPU 예산 ~40h → **~20h 이하**, 초점은 "이기기"가 아니라 "메커니즘 인과 규명".

---

## 0. 왜 이 실험인가 (한 문단)

현재 논문은 "**NRPO(step-level neighbor-relative)가 Signal Degradation으로 drift한다**"는 *단일 알고리즘 음수 결과*다.
메인 트랙 리뷰어는 "그래서 그게 NRPO만의 얘기 아니냐"고 반문한다. 논문 본문은 이미 SD를 "**group-relative 정규화가
그룹 내 분산 붕괴 시 노이즈를 증폭하는 일반 현상**"으로 *주장*하지만 — **경험적으로는 step-level NRPO 한 사례만 보였다.**
이 실험은 그 일반성 주장을 **반증가능한 형태로 직접 검증**해, "특정 알고리즘 실패"를 "**예측 가능한 일반 실패 모드 + 그
완화법**"으로 격상한다. 이게 되면 음수 헤드라인이 약점이 아니라 기여가 된다.

---

## 1. 핵심 주장과 반증가능한 예측 (pre-register)

**통일 가설 (UH).** 임의의 group-relative advantage
$A = (r_{\text{self}} - \mu_{\text{group}}) / (\sigma_{\text{group}} + \epsilon)$ 에서, **정규화 통계 $\sigma_{\text{group}}$이
수렴 근처에서 0으로 붕괴하면** z-score가 잔여 노이즈를 $O(1)$로 증폭해 best→final **drift**를 일으킨다. 그룹 정의(이웃/병렬환경)나
시간 해상도(step/episode)는 *부차적*이며, **결정 변수는 "정규화 통계의 붕괴 여부"** 하나다.

> 사전 등록 예측 (실행 전 고정; 결과가 어긋나면 그대로 보고):
>
> - **P1 (존재·보편)**: $\sigma_{\text{group}}$이 붕괴하는 추정기는 drift를 보이고, 붕괴하지 않는 추정기는 보이지 않는다.
> - **P2 (정량·인과)**: drift 크기는 **후기 $\sigma_{\text{group}}$의 붕괴 정도와 단조 관계**다 (추정기 간·세팅 간).
>   특히 **$\sigma_{\text{group}}$에 floor를 두는 직접 개입**이 drift를 단조 감소시킨다.
> - **P3 (완화 보편)**: 분석적 KL(복원력)이 *붕괴하는 모든 추정기*에서 drift를 줄인다 (step-level NRPO 한정이 아님).
>
> **반증 시 해석(정직)**: M²GRPO-collapsed가 drift하지 않거나, σ-floor가 drift를 줄이지 않으면 → UH는 *그룹 정의에
> 의존*하는 것이며 "일반 현상" 주장을 **철회**하고 NRPO-특수 현상으로 축소 보고한다.

---

## 2. 통일 추정기 family와 실험 arm

모든 arm은 동일 env·동일 shared-MLP·동일 PPO-clip 위에서 **advantage 정규화 규칙만** 바꾼다 (controlled comparison).

| Arm | 그룹 정의 | 해상도 | $\sigma_{\text{group}}$ 붕괴? (예측) | 역할 |
|-----|----------|--------|--------------------------------------|------|
| **A1** NRPO-step (기존) | 이웃 | step | 붕괴 (formation 수렴 시) | 기준 사례 (이미 확인) |
| **A2** NRPO-episode | 이웃 | episode return | 붕괴 (이웃 episode return 수렴) | step/episode 축 분리 (+H2) |
| **A3** M²GRPO-standard (기존) | 병렬환경 G | episode | **비붕괴** (env 다양성 유지) | **음성 대조군** (drift 없어야) |
| **A4** M²GRPO-collapsed | 병렬환경 G | episode | 붕괴 (env 다양성 제거) | **킬러 데모**: 같은 알고리즘, 붕괴만 토글 |
| **A5** (선택) σ-floor NRPO | 이웃 | step | floor로 **붕괴 차단** | **인과 개입** (P2 핵심) |

- **A4 토글 방법**: 병렬 rollout의 env seeding `env.reset(seed=9000 + i)`(→ `src/utils/parallel_envs.py` /
  train 스크립트 rollout 헬퍼, 실행 시 정확 위치 확인)를 **상수 seed**(예: `9000+i` → `9000`)로 바꿔 G개 환경의
  초기조건 다양성을 제거 → 정책 수렴 시 env 간 return std → 0. 플래그 `--env_diversity {distinct,shared}`로 노출.
- **A5 σ-floor**: `compute_nrpo_advantages`에 `sigma_floor: float = 0.0` 추가 →
  `sigma = np.maximum(sigma, sigma_floor)`. floor↑ → 붕괴 차단. **재학습 불필요한 사후 분석이 아니라 학습 개입**이라
  arm으로 돌린다. (A3a의 증폭계수 $1/(\sigma+\epsilon)$에 직접 개입.)

각 붕괴 arm(A1,A2,A4,A5)은 **KL $\beta\in\{0, 0.1\}$** 로 P3 검증. A3는 대조군이라 $\beta=0$만.

---

## 3. 측정 지표 (기존 인프라 재사용)

- **Matched footing** (`scripts/aggregate_results.py` 방식): best / last-window / final 감소율 + **drift = best−final**.
- **학습-시점 scalar** (A3b 로깅 재사용, `scripts/analyze_a3b.py`): `group_sigma`(=nbr_sigma 일반화), `adv_std`,
  `grad_norm`, `log_std`, `eval/formation_error`. ← A2/A4/A5도 같은 scalar를 찍도록 로깅 일반화 필요(Phase 1).
- **P2 핵심 산점도**: x = 후기(ep[800,1000]) 평균 $\sigma_{\text{group}}$, y = drift. arm·seed를 점으로 → 단조 관계 검증.
- **P2 인과 곡선**: A5의 σ-floor sweep → floor vs drift.

---

## 4. 통계적 엄밀성 (메인 트랙 필수)

- **seed 3 → 5** (이상적 8). 모든 arm 5 seeds.
- drift 비교는 **paired 검정**(같은 seed에서 KL on/off, 또는 collapse on/off) — Wilcoxon signed-rank 또는 Welch t,
  + **bootstrap 95% CI**. "동률/우위" 주장은 검정 결과로만.
- P2 단조성: Spearman $\rho$ (σ_group_late vs drift) + p-value.
- 모든 수치는 사전 등록된 지표로만 보고(사후 cherry-pick 금지). [[feedback-honest-claims]]

---

## 5. 두 번째 환경 (단일 toy 환경 약점 보강)

"단일 자작 env" 비판을 줄이기 위해 **≥1개 추가 cooperative MARL 태스크**에서 P1·P3를 재현한다.

- **1순위: PettingZoo MPE `simple_spread`** — 이미 `requirements.txt`에 있고 표준 cooperative 태스크.
  reward를 그룹-상대 advantage가 의미 있도록 매핑(에이전트별 landmark 거리). 통일 추정기 family를 그대로 적용.
- **차선(저비용): VFormationEnv의 다른 기하** — line / circle / grid formation. 같은 엔진이라 "다른 환경" 설득력은 약하나 빠름.
- **권고**: simple_spread를 메인 두 번째 env로, 기하 변형은 부록 robustness로. (simple_spread 통합 비용이 크면
  기하 변형으로 축소 — Phase 3 게이트에서 판단.)

두 번째 env에서는 **전 arm이 아니라 핵심 4개**(A1 step, A2 episode, A3 standard, A4 collapsed) × $\beta\{0,.1\}$ × 5 seeds만.

---

## 6. 실행 단계 (TDD 필수, 프로젝트 정책)

### Phase 1 — 구현 (테스트 먼저 → 실패 → 구현 → 통과)
1. **σ-floor 추가** (`compute_nrpo_advantages`): `sigma_floor` 인자. 테스트: floor=0이면 기존과 동일(하위호환),
   floor>0이면 작은 σ가 clamp되어 advantage magnitude가 줄어듦(알려진 입력으로 수치 검증).
2. **NRPO-episode (A2)**: 이웃 그룹 + episode-return 정규화 advantage 함수 `compute_nrpo_episode_advantages`.
   테스트: episode return으로 이웃 z-score, shape [G,N]→broadcast, step 버전과 다름.
3. **M²GRPO env-diversity 토글 (A4)**: rollout seeding을 `--env_diversity {distinct,shared}`로. 테스트:
   shared면 G개 env 초기 obs 동일, distinct면 상이. (정책 수렴 시 return std 붕괴는 학습으로 확인.)
4. **로깅 일반화**: A2/A4/A5도 `train/{group_sigma,adv_std,grad_norm,log_std}` 기록(A3b 패치 일반화).
   **read-only 불변 게이트**: 기존 A1/A3 숫자 재현 확인 필수.

### Phase 2 — smoke·무영향 검증
- 각 신규 arm 20ep smoke: scalar 4종 기록 + exit 0.
- floor=0 / distinct seeding이 기존 A1/A3 eval 곡선을 **불변**으로 재현(동일 seed) → 패치 read-only 확인.

### Phase 3 — 본 실험 (matrix)
**Env 1 (VFormation):**
- A1, A2, A4, A5(floor sweep 3값) × $\beta\{0,0.1\}$ × 5 seeds + A3(β=0) × 5 seeds.
- 대략 (A1,A2,A4 각 2β + A5 3floor×... ) → **MVE(최소)**: A1/A2/A4 × {0,.1} × 5 = 30 + A3 × 5 = 5 + A5 floor{small,med} × 5 = 10 → **~45 run**.
**Env 2 (simple_spread):** A1/A2/A3/A4 × {0,.1}(A3는 0) × 5 → **~35 run**.
- **GPU 예산**: A3b 기준 1000ep N=5 ≈ **0.5 GPU-h/run**. MVE Env1(~45) ≈ 22 GPU-h, +Env2(~35) ≈ 18 GPU-h → **합 ~40 GPU-h**.
- **티어**: ┌ **MVE(우선)**: Env1만 + A5 floor sweep + A4 토글 → P1·P2·P3 핵심 (~22 GPU-h).
  └ **Full**: +Env2 일반화 (~40 GPU-h). Env2는 reviewer 설득력 큰 추가분.

### Phase 4 — 분석
- arm별 matched-footing 표 + drift.
- **P1 판정**: A4(collapsed) drift ↑ vs A3(standard) drift ≈ baseline? (paired)
- **P2 판정**: σ_group_late vs drift 산점도 + Spearman; A5 floor vs drift 인과 곡선.
- **P3 판정**: 각 붕괴 arm에서 β=0 vs 0.1 drift 감소 (paired, 5 seeds).
- 그림: `fig_generality`(σ_late–drift 산점도 + floor 인과 곡선), 표 1개.

### Phase 5 — 논문 통합
- SD 절을 "**일반 현상 + cross-estimator 증거**"로 재서술: A4가 핵심("같은 M²GRPO도 정규화 붕괴시키면 drift"),
  A5가 인과("floor가 drift를 끈다"), A3가 음성 대조군. NRPO는 "가장 선명한 사례"로 유지.
- 제목/Abstract/Contribution 격상: "a failure mode of group-relative RL, demonstrated across estimators and a
  controlled intervention." H1 음수는 그대로(정직), 그러나 **기여가 일반 현상 규명으로 확장**.
- 새 figure/table 추가 → **8p fit 재조정 필수**(현재 8p 빠듯; Env2/추가표는 부록 또는 figure 통합).
- 통계 검정 결과 반영("within seed std, no test" → 실제 검정값).

---

## 7. 위험·의존성

| 항목 | 위험 | 대응 |
|------|------|------|
| A4가 drift 안 함 | UH가 그룹정의 의존 → 일반성 주장 약화 | **정직 보고**: NRPO-특수로 축소, P1 부분기각 명시 |
| simple_spread 통합 비용 | reward 매핑·관측 정합 시간 소요 | MVE는 Env1만; Env2 막히면 기하 변형으로 대체 |
| σ-floor가 성능을 동시에 바꿈 | drift↓가 floor의 부작용인지 모호 | floor는 *최소* 개입(작은 값)부터; best도 함께 보고 |
| GPU ~40h | 자원 | MVE(~22h) 먼저, Env2는 결과 보고 결정 |
| 8p 초과 | figure/table 증가 | 부록 분리 + figure 통합(기존 8p fit 기법 재사용) |
| 재현성 | 로깅 일반화가 기존 숫자 흔들면 | Phase 2 무영향 게이트(A1/A3 재현) 필수 |

---

## 8. 완료 기준 (Acceptance)

1. **P1**: A4(collapsed)가 A3(standard) 대비 유의하게 큰 drift (paired 검정 p<0.05) → "SD는 그룹정의 무관, 붕괴가 원인".
2. **P2**: σ_group_late–drift Spearman 유의(+), **A5 floor↑ → drift↓ 단조** (인과 개입).
3. **P3**: ≥2개 붕괴 arm에서 KL이 drift 유의 감소.
4. (Full) Env2(simple_spread)에서 P1·P3 재현.
5. 논문 SD가 "일반 현상 + 개입 인과"로 격상, 8p fit 유지, 검정값 반영, undefined 0.

> **핵심 메시지(성공 시)**: "We show Signal Degradation is not specific to neighbor-relative or step-level advantage:
> it appears in episode-level and parallel-environment group-relative estimators **whenever the normalizing within-group
> statistic collapses**, it is **causally controlled** by a variance floor, and it is **mitigated across estimators** by an
> analytical KL restoring force." → 음수 H1을 일반 기여로 전환.

---

## 9. 다음 액션 (이 계획 승인 후)

1. Phase 1 TDD 패치 4건(`compute_nrpo_advantages` σ-floor, `compute_nrpo_episode_advantages`, m2grpo env-diversity, 로깅 일반화) + `tests/` 작성.
2. Phase 2 무영향 게이트 통과 확인 후 Phase 3 MVE(~22 GPU-h, Env1) 실행 — **사용자 GPU 실행**.
3. 결과로 P1–P3 판정 → Env2 진행 여부 결정 → 논문 통합.
