# 통계 분석 계획서 (Pre-Registration) — 20-Seed 재실행 + Paired 검정

작성: 2026-06-25 · 상태: **사전등록(데이터 보기 전 고정)** · 목적: 핵심 주장을 통계적으로 방어 가능하게 보강.
관련: `docs/result_summary.md`(현 3-seed 집계), `docs/a3b-results-analysis.md`(SD 동역학), `docs/paper-en/`(논문).

> **원칙**: 이 문서는 **20-seed 재실행 데이터를 *보기 전에* 가설·지표·검정·생존규칙을 고정**한다.
> 데이터를 본 뒤 가설/검정을 바꾸면 p-hacking이다. 약한 주장이 죽어도 그대로 보고하고, **살아남는 주장만 강하게** 가져간다.
> [[feedback-honest-claims]]

---

## 0. 한눈에 — 무엇을 왜

- **문제**: 현재 n=3 seeds, 유의성 검정 없음 → 검정력 부재, std 추정 불신. 리뷰어 #1 공격 포인트.
- **조치**: 핵심 조건 **20 seeds 재실행**(약한 조건 10) + **paired 검정 + bootstrap CI + effect size + 다중비교 보정**.
- **기대**: 강한 주장(drift gap = SD 시그니처, KL 완화, 발산율)은 *단단해지고*, 약한 주장(parity 동치, N=5 정점)은 *정직하게 정리*.
- **MAPPO**: budget-matched **MAPPO 1M(20 seeds)** 포함 → 기존 "reference only, not budget-matched" 한계 제거(critic vs critic-free를 **동일 1M 예산**에서 비교). MAPPO 50k는 sample-efficiency 참조로 별도 유지.

---

## 1. 사전등록 가설 (Primary / Secondary)

### Primary (논문의 사활 — 1개)
- **H1\*** (drift gap = SD 시그니처): **NRPO+KL.1의 best→final drift > M²GRPO의 drift** (N=5).
  - 검정: **단측 paired**(같은 시드 블록). 최소 유의미 효과 **≥ 3 pp**.
  - 현 증거: 3시드 paired 차이 (+2.8, +6.7, +6.9) 모두 양수, paired-t 단측 p≈0.027 → **20시드면 견고히 통과 예상**.

### Secondary (사전등록, 보정 대상)
| # | 가설 | 검정 | 최소효과 | 생존 예상 |
|---|------|------|:---:|:---:|
| H2 | NRPO+KL.1 drift < NRPO no-KL drift (KL이 drift 완화) | 단측 paired | ≥3pp | ✅ |
| H3 | NRPO+KL.1 best > NRPO no-KL best (KL이 best 향상) | 단측 paired | ≥3pp | ✅ |
| H4 | NRPO+KL.1이 M²GRPO를 **능가하지 않음**(final) | 단측 paired "not better" | — | ✅(=안 이김) |
| H5 | best parity(72.2 vs 73.0) | **차이 CI만 보고**(TOST 동치주장 안 함) | — | ⚠️ 무차이로 정리 |
| H6 | N↑ → drift↑ / robustness↑ (N=3/5/7) | drift~N 추세검정 + pass-rate | — | 부분(정점은 ✗ 예상) |
| H7 | KL=.01 불안정 | **발산율 비교**(평균 아님) | — | ✅(발산율) |
| H8 | A3b: KL이 eval drift 동역학적으로 완화(β0 vs β.1) | 단측 paired | ≥3pp | ✅ |

> **H5·H6 정점은 20시드에서 무차이로 사라질 가능성 큼 → 그게 목표.** "robustness만 성립, 정점은 무차이"로 재서술.
>
> **(참고) budget-matched MAPPO 1M**: drift gap 비교에 M²GRPO(critic-free)와 **MAPPO 1M(critic, 동일 1M 예산)을 둘 다** 둔다. critic이 drift를 억제할 것으로 예상 → "**SD는 critic-free 정규화 고유 현상**"이 더 분명해진다. MAPPO 1M이 절대성능에서 critic-free를 능가해도 정직 — 기여는 *critic-free 영역의 SD 메커니즘*이지 벤치마크 우위가 아니다(H1\*은 여전히 critic-free 내부 비교).

### 생존 규칙 (survival rule, 사전 고정)
한 주장이 **살아남음 ⟺** (Holm 보정 후 p < 0.05) **AND** (effect size ≥ 최소 유의미 크기). 둘 중 하나라도 실패 → 본문에서 **주장 강등/삭제**(검정 대신 "무차이" 또는 한계로).

---

## 2. 지표 정의 (best의 max-selection 편향 처리 포함)

- **eval reduction%** = (Init − X)/Init × 100, eval 곡선(deterministic, 50ep마다)에서.
- **best** = eval 곡선 최저오차점 → **max-selection bias(위로 편향)**. 20시드·노이즈에서 더 심함.
  - → **primary 지표 = drift 와 final**(편향 작음). **best는 secondary**로 강등.
  - best 편향 완화: 보고 시 **smoothed-best(3-eval 이동평균의 최저점)** 병기 권장.
- **drift** = best − final (pp). **양수 = 성능 후퇴(=SD)**. ← 본 논문 핵심 지표.
- **divergent run** 정의(사전 고정): final reduction < 0 (오차가 초기보다 악화) **또는** drift > 30pp. → **발산율 k/N**으로 보고.

---

## 3. 실험 설계 — 무엇을 몇 시드로

| 조건 (N=5 별도표기) | seeds | budget | SD 로깅 | 비고 |
|---|:---:|---|:---:|---|
| **NRPO+KL.1 (N=5)** | **20** | 1M | ON | primary. = A3b β=.1 |
| **M²GRPO (N=5)** | **20** | 1M | — | primary 비교 |
| **NRPO no-KL (N=5)** | **20** | 1M | ON | primary. = A3b β=0 |
| **MAPPO 1M (N=5)** | **20** | 1M | — | **budget-matched competitor**(critic 보유, 동일 1M env-step). reference 꼬리표 제거 |
| MAPPO 50k (N=5) | 20 | 50k | — | **sample-efficiency 참조**(equal-50k). 거의 무료(≈1/20 비용) |
| NRPO+KL.01 (N=5) | 10 | 1M | ON | secondary(발산율) |
| NRPO+KL.1 (N=3) | 10 | 1M | ON | size scan |
| NRPO+KL.1 (N=7) | 10 | 1M | ON | size scan |

- **MAPPO 1M (budget-matched)**: 단일 env로 1M env-step(≈10,000 episodes) 학습 → **critic 보유 동일예산 경쟁자**. 기존 "reference only, not budget-matched" 한계를 *제거*. MAPPO 50k는 sample-efficiency 비교용으로 별도 유지(두 역할 분리).
- **A3b 통합**: β=0·β=.1 조건 = NRPO no-KL·+KL.1 (N=5). **SD 로깅 ON으로 함께 돌려** 20-seed *training-time* SD 곡선도 동시 획득(따로 안 돌림).
- **시드 라벨**: 0–19. paired 분석을 위해 **모든 조건이 동일 시드 라벨 집합** 사용.

---

## 4. 돌리기 *전* 검증 게이트 (가짜 복제·pairing 무효 방지)

- [x] **시드 독립성 (확인됨)**: `train_nrpo.py` L140–141(`torch.manual_seed`/`np.random.seed`) + L162(학습 env `seed=args.seed*100+j`) → 시드별 정책·env init 독립. ✓
- [ ] **pairing 관례 일치 (검증 필요)**: `train_m2grpo.py`·`train_mappo.py`도 **동일 env-seed 관례**(`args.seed*100+j` 또는 동등)를 쓰는지 확인. 다르면 → 관례 통일 *또는* paired 대신 **blocked/unpaired**로 강등(검정력↓ 명시).
- [ ] **로깅 read-only 재현 게이트**: 20-seed 재실행의 seed 0–2가 기존 3-seed 숫자(예: NRPO+KL.1 best 77.8/75.1/63.8)를 재현하는지 확인 → 패치·환경 무영향 입증.
- [ ] **eval 프로토콜 변경 반영**(§5) 확인.

---

## 5. Eval 프로토콜 보강 (within-seed 노이즈 축소 = 검정력↑, 가성비 최고)

- 현재 `run_eval(..., n_eps=5)` (`train_nrpo.py` L54/L269). between-seed std(±6~±11)에 *eval 노이즈*가 섞임.
- → **n_eps 5 → 20~30**으로 상향(평가 비용 작음). 각 시드 지표가 안정 → 시드 낭비↓.
- eval 단위는 **seed**(독립 학습 run). eval 에피소드를 독립 표본처럼 모으지 말 것(**pseudoreplication 금지**) — seed 내 평균으로 1점.

---

## 6. 통계 방법 (robust 우선, overpowering 방어)

- **Primary 검정 = paired bootstrap CI(차이의 95% CI, pp 단위) + Wilcoxon signed-rank**(정규성 비의존). paired t는 *보조*로만.
  - 이유: drift 분포가 치우침·이상치(특히 KL=.01 발산) → 정규성 위험.
- **Effect size**: **차이의 paired 평균(pp) + 95% bootstrap CI**(해석 우선) + Cohen's **d_z**(보조).
- **다중비교 보정**: **Holm–Bonferroni**, family = §1의 사전등록 검정 전체(개수 사전 고정). primary(H1\*)는 family-wise에서 우선.
- **이상치/발산 정책**: **사후 제거 금지(p-hacking).** 발산 run 포함 → **median + Wilcoxon + bootstrap**(robust). **발산율 k/N을 1급 결과**로 별도 보고(발산율 자체가 SD 증거).
- **Overpowering 방어**: n=20이면 사소한 차이도 p<0.05. → **최소 유의미 효과(§1) 미만이면 "유의하나 무의미"로 명시.** p값만 자랑 금지.
- **보고 형식**: mean±std 대신 **20점 전부(violin/strip plot)** + **차이 CI를 pp로** 서술(예: "NRPO가 5.5 pp 더 drift, 95% CI [2.1, 8.9], Holm-p<0.01").

---

## 7. 분석 산출물 (deliverable) — 스크립트 명세

`scripts/stats_analysis.py` (신규):
1. 입력: 모든 조건의 seed별 (best/final/drift, init) — `aggregate_results.py` 확장 또는 tensorboard 재집계(20 seeds).
2. paired 행렬 구성(공통 시드 라벨), 결측/발산 처리(발산율 산출).
3. 각 사전등록 가설 → (bootstrap CI, Wilcoxon, paired-t, d_z) 산출.
4. Holm 보정, 최소효과 판정 → **survival 판정표** 출력.
5. 그림: per-condition strip/violin(20점), drift-차이 forest plot(CI).
6. 출력: `docs/stats_results.md`(자동 생성, 재현 가능). cross-check 포함.

---

## 8. GPU 예산

- primary 20-seed × {NRPO+KL.1, M²GRPO, NRPO no-KL} @1M ≈ 60 run × ~0.5h ≈ **30 GPU-h**
- **MAPPO 1M × 20**(budget-matched, ≈10,000 ep/run, critic 30 epoch) ≈ **~10–15 GPU-h**
- MAPPO 50k × 20 ≈ **~0.5 GPU-h**(1M의 1/20, sample-eff 참조)
- secondary 10-seed × {KL.01, N=3, N=7} ≈ 30 run × ~0.5h ≈ **15 GPU-h**
- **합계 ≈ 55–60 GPU-h**.

---

## 9. 생존 시나리오 → 논문 반영 (사전 결정)

| 결과 | 처리 |
|------|------|
| **H1\* 생존**(예상) | drift gap = SD 시그니처를 **검정값+CI로** 본문/Abstract 강화. "no significance test" 문구 제거. |
| H2·H3·H8 생존(예상) | KL 완화 주장에 검정값. |
| H4 생존(=안 이김) | "does not surpass"에 단측 검정 근거. |
| **MAPPO 1M (budget-matched)** | drift/성능을 **critic 동일예산 참조**로 보고. critic-free가 절대성능서 못 이겨도 정직(기여=critic-free SD). → 논문 `tab:n5`의 **"$^\dagger$reference only, not budget-matched" 각주 제거**, "centralized-critic, budget-matched (1M)"로 갱신. (50k 행은 sample-eff 참조로 유지.) drift gap 주장에 MAPPO 1M의 낮은 drift가 더해져 **SD의 critic-free 고유성 강화**. |
| **H5 무차이**(예상) | "parity" → "**차이의 CI가 0을 포함; 우열 미검출**"로 재서술(동치주장 안 함). |
| **H6 정점 사라짐**(예상) | "N=5 정점"은 **삭제**, "robustness(pass)만 N≥5에서 성립 + drift는 N↑ 증가"로 한정. |
| H7 | "KL=.01 불안정"을 **발산율 k/10**으로 재서술(평균 60.5 대신). |
| 강한 주장도 죽으면 | 정직히 보고 → 논문 주장 추가 축소(억지 금지). |

> **최종 형태(예상)**: *적지만 단단한* 3주장 — ① drift gap=SD 시그니처(검정), ② KL이 drift 완화(검정), ③ 발산율 — 만 남아 논문이 **더 강해진다.**

---

## 10. 위험·한계

| 항목 | 내용 | 대응 |
|------|------|------|
| pairing 무효 | m2grpo/mappo env-seed 관례 불일치 | §4 게이트에서 검증·통일, 안 되면 unpaired 강등 |
| 강한 주장도 탈락 | drift gap이 안 나오면 | 정직 보고, SD를 정성/동역학(A3b) 근거로 후퇴 |
| best 편향 잔존 | max-selection | drift/final primary + smoothed-best 병기 |
| 다중비교로 primary 약화 | family 큼 | primary 1개로 한정, secondary 분리 |
| GPU/시간 | ~50h | 티어(primary 20 / secondary 10), 선택 항목 후순위 |
| MAPPO 비교 | critic vs critic-free 예산 비대칭 | **budget-matched MAPPO 1M(20 seeds) 포함**으로 50k-vs-1M 비대칭 해소. 50k는 sample-eff 참조로 유지. MAPPO 1M은 신규 조건이라 재현 게이트 대상 아님(기존 50k와 별개) |

---

## 11. Acceptance (완료 기준)

1. 4개 검증 게이트(§4) 통과 + eval n_eps 상향(§5).
2. 20/10-seed 재실행 완료, seed 0–2가 기존 숫자 재현.
3. `scripts/stats_analysis.py` → `docs/stats_results.md`: 사전등록 가설별 (CI, Wilcoxon, d_z, Holm-p, survival) 산출.
4. survival 판정대로 논문 반영(검정값 추가 / 약한 주장 재서술·삭제), "no significance test" 제거.
5. 모든 수치·검정 재현 가능(스크립트 1커맨드).

---

## 12. 다음 액션

1. **§4 pairing 게이트 먼저**: `train_m2grpo.py`·`train_mappo.py` env-seed 관례 확인(돌리기 전).
2. eval n_eps 5→20 패치(TDD, read-only 무영향 확인).
3. 20/10-seed 재실행(사용자 GPU, ~45–50h, 티어).
4. `stats_analysis.py` 작성 → survival 판정 → 논문 반영.

> 한 줄: **데이터 보기 전에 가설·지표·검정·생존규칙을 고정**하고, 20시드로 약한 주장을 공정히 죽인 뒤 **살아남는 것만(drift gap=SD, KL 완화, 발산율) 검정값과 함께** 강하게 보고한다.
