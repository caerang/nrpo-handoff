# Trend-test Phase 1 결과 — N-scan 추세 판정 (Phase 2)

**Primary = final%** (세 method 공통 = 학습종료 deterministic eval 감소율 = matched footing).
best%/drift는 **NRPO만 기록**(M²GRPO/MAPPO 스크립트는 best.pt 미추적) → NRPO 보조 지표로만 표기, 
M²GRPO drift 비교(P2)는 eval 곡선에서 별도 추출 필요(미실시, 아래 한계 참조).
각 셀 = mean±std (3 seed). N=50은 run_id N50/N50_s1/N50_s2 병합.

## NRPO(global+KL)

| N | final% | best% (NRPO만) | drift (NRPO만) | PASS(>50%) |
|---|--------|------|------|------|
| 5 | 39.2±3.1 | 41.5±3.3 | 2.3±1.8 | 0/3 |
| 10 | 53.4±9.8 | 54.4±8.4 | 1.1±1.5 | 2/3 |
| 20 | 60.0±3.3 | 60.4±3.4 | 0.4±0.6 | 3/3 |
| 50 | 57.7±11.2 | 58.3±11.8 | 0.7±0.8 | 2/3 |

## M²GRPO

| N | final% | best% (NRPO만) | drift (NRPO만) | PASS(>50%) |
|---|--------|------|------|------|
| 5 | 57.0±24.4 | — | — | 2/3 |
| 10 | 76.0±1.8 | — | — | 3/3 |
| 20 | 61.9±19.1 | — | — | 2/3 |
| 50 | 73.7±5.1 | — | — | 3/3 |

## MAPPO(ref)

| N | final% | best% (NRPO만) | drift (NRPO만) | PASS(>50%) |
|---|--------|------|------|------|
| 5 | 11.0±9.6 | — | — | 0/3 |
| 10 | 42.1±2.0 | — | — | 0/3 |
| 20 | 59.4±11.8 | — | — | 2/3 |
| 50 | 62.4±14.5 | — | — | 2/3 |

## (NRPO − M²GRPO) **final%** 격차 추세  [+ = NRPO 유리] — PRIMARY

| N | NRPO final% | M²GRPO final% | Δfinal% | MAPPO final%(ref) |
|---|------|------|--------|------|
| 5 | 39.2 | 57.0 | -17.8 | 11.0 |
| 10 | 53.4 | 76.0 | -22.6 | 42.1 |
| 20 | 60.0 | 61.9 | -1.9 | 59.4 |
| 50 | 57.7 | 73.7 | -16.0 | 62.4 |

## 사전등록 예측 판정

**P1 (PRIMARY)** — N↑서 (NRPO−M²GRPO) final% 격차가 NRPO 유리로 단조 증가:
  - Δfinal% 추세 (N=5→50): ['-17.8', '-22.6', '-1.9', '-16.0']
  - 단조증가=False, N=50 격차=-16.0
  - **win 조건 (N=50서 NRPO final ≥ M²GRPO final): False** → 미충족
  - 판정: **부분**

**P2** — NRPO drift(best%−final%)가 large-N서도 낮게 유지(SD 억제):
  - NRPO drift: N5: 2.3, N10: 1.1, N20: 0.4, N50: 0.7
  - ⚠️ 한계: M²GRPO/MAPPO는 best.pt 미추적 → drift 직접 비교 불가(eval 곡선 추출은 후속).

**P3** — M²GRPO final% seed-std가 N↑서 증가(self-baseline 열화 신호, best 부재로 final-std proxy):
  - 단조=False, 값(N=5→50)=['24.4', '1.8', '19.1', '5.1']


---

## 판정 (Phase 2 결론, 2026-06-27)

**사전등록 반증 조건 충족 → 주 방향(large-N sparse-local에서 NRPO 성능 우위) KILL.**

- **P1 기각**: (NRPO−M²GRPO) final% 격차 = {−17.8, −22.6, −1.9, −16.0} (N=5→50). NRPO가 *모든 N*에서 열세, N↑서 NRPO 유리로 단조 기울지 않음. **N=50 win 조건(NRPO final ≥ M²GRPO final) 미충족** (57.7 vs 73.7).
- 계획서 `docs/trend-test-plan.md` §A④/Kill 조항 그대로: "N=50까지 추세가 NRPO 유리로 안 기울면 → 이 방향 폐기." → **폐기.**
- ④ 죽이는 요인 1순위 확증: 공유 정책 + 국소 관측이면 M²GRPO도 이미 국소 행동 → credit 신호 차이가 결과를 바꾸지 못함(M²GRPO가 오히려 강·안정).

**살아남는 보조 결과 (Pivot 후보, 약함):**
- **P2**: σ=global fix가 large-N(N=50)서도 NRPO drift를 낮게 유지(2.3→0.7) — SD 억제의 스케일 확장성. 단 M²GRPO drift 미기록이라 *비교 우위*는 미입증. NRPO-내부 안정성 사실로만 성립.
- **P3 미지지**: M²GRPO self-baseline 열화(seed 분산 N↑서↑) 증거 없음.

**의미**: risk-first의 cheap-kill 성공 — N=1000 확장 투자 전에 ~20 GPU-h급으로 방향을 정직하게 종료. "V에서 못 이긴다"(denom-swap)에 이어 "large-N sparse-local서도 못 이긴다"로 **성능-우위 서사는 완전히 종료**. NRPO의 잔존 기여는 여전히 *순위*가 아니라 *Signal Degradation 규명 + σ-fix가 critic-free drift를 (스케일에서도) 억제*에 한정.

---

## 근본 원인 분석 — 왜 N을 키워도 NRPO가 M²GRPO를 못 넘나 (2026-06-27)

> 핵심: 지금까지 손댄 건 전부 **분모(σ)**였지만, 진짜 결함은 **분자**다.

**1. Laplacian 분자가 과제 목적이 실린 성분을 제거한다.**
분자 `r^i − μ^N(i) = (L_rw r)_i` 이고, 보상을 `r = r̄·1 (common mode) + (r − r̄·1) (differential mode)`로 분해하면 Laplacian은 `1`을 null space로 가져 **common mode를 죽이고 differential mode만 남긴다**(reward의 high-pass 필터). 그런데 **formation 과제의 목적함수는 주로 common mode**(모두 함께 슬롯에 가까워짐 = r̄↑)에 실려 있다. NRPO는 그 성분을 advantage에서 지운다. 남는 "누가 이웃보다 상대적으로 앞섰나"는 대부분 초기조건·누적 동역학의 산물이라 *방금 취한 행동과 무관*.

**2. 그래서 credit이 거꾸로 흐른다(=SD의 정체).**
정렬된 에이전트는 뒤처진 이웃 대비 +advantage(가만히 있어도 강화), 멀리서 좋은 보정 행동을 한 에이전트는 순간 보상이 낮아 −advantage(좋은 행동 처벌). transient에선 credit 역방향, consensus에선 σ→0로 신호 소멸 → NRPO 신호는 *거꾸로 아니면 0*. M²GRPO는 에이전트 i를 **자기 자신의 다른 env 평균**과 비교(`(R^i_g−R^i평균)/σ`)해 절대 위치와 무관하게 올바른 방향의 개선 신호를 보존.

**3. N 무관(구조적).** common mode 제거는 Laplacian의 null-space 성질이라 N과 무관. sparse k-NN은 이웃 적어(k=4) 추정 더 노이지. 공유정책+국소관측이면 M²GRPO도 이미 국소 행동(killing factor ④ 확증). N↑은 consensus를 앞당겨 SD 조기 유발. → 데이터(Δfinal% −17.8/−22.6/−1.9/−16.0)와 정합. **σ=global로 drift는 잡혔는데 성능은 안 오른 것이 결정적 단서 — 분모를 고쳐도 분자가 버린 정보는 복원 안 됨.**

## 넘어서기 위한 후보 방향 (가설, 검증 필요)

**(A) 전장을 바꾼다(이론적 우위 조건):** 제어가능 목적이 differential mode에 있고 common mode가 제어불가 외란일 때 NRPO가 이김 — 예: 바람/해류 속 swarm(절대위치는 외란에 떠밀리고 제어 대상은 *상대 대형*), 추격·커버리지(상대 간격이 목적). 고정-슬롯 formation은 common-mode 지배라 NRPO 최악 무대.

**(B) ★ 분자를 고친다(더 유망, 싸게 검증):** common mode를 *복원*하고 neighbor를 *augmentation*으로:
  `A^i = (R^i_g − R^i평균)/σ  [self-baseline=common mode 보존]  +  β·(r^i − μ^N(i))  [neighbor dense shaping]`
  → NRPO를 baseline *대체*가 아닌 *보강*으로 재포지셔닝. 정보 안 버리니 원리적으로 넘을 여지 + 기존 인프라 재사용. 정직한 scope의 novel 기여.
  - 변형: potential-based shaping(F=γΦ(s')−Φ(s), Φ=consensus potential → 최적정책 불변 보장), counterfactual/difference rewards(COMA·WLU, 이웃평균=싸고 편향된 근사를 제대로 된 counterfactual로 교체).

**재프레임:** 지금까지 모든 연구가 분모(neighbor/global/running σ)에 집중됐으나, 이 실험이 증명한 건 "분모를 어떻게 고쳐도 안 이긴다 = 결함은 분모가 아니다". 다음 단 하나의 레버 = **분자에 common-mode 항 복원**(하이브리드/shaping).

**다음 실험(미실행, risk-first):** (B) 하이브리드를 V-formation에서 먼저 red-team — "common mode 복원이 V에서라도 M²GRPO를 따라잡나"부터 싸게 검증 → 되면 large-N으로.
