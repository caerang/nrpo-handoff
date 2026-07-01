# 주제 정의서 + 작업 계획서 — Scalable Neighbor-Relative Credit (Trend Test)

작성: 2026-06-25 · 상태: **계획(실행 전)** · 방식: `docs/research-work-guide.md`의 §3 트리아지 + 위험우선 단계 계획.
계보: NRPO + Signal Degradation 분석 + **분모 교체 fix**(`docs/denom-swap-results.md`: drift 제거 확인, 단 V-formation서 M²GRPO 못 이김).

> **핵심 전환**: V-formation(작고·dense·full-graph)은 NRPO 그룹 정의의 장점을 보이기 *최악의 무대*였다.
> 가설: **large-N + sparse-local formation에서는 NRPO의 우위가 *N과 함께 커진다*.** 이걸 *싸게* 검증한다.

---

## A. 주제 정의 — §3 트리아지

### ① 한 문장 주장
> "Step-level 공간-이웃 credit(NRPO+분모fix)은 **국소 좌표 그래프에서 N이 커질수록 episode-level self-baseline(M²GRPO) 대비 성능 우위가 커진다** — M²GRPO의 self-baseline credit은 스케일에서 열화하지만 국소 이웃 신호는 sharp하게 유지되기 때문."

### ② 반증 조건 (명확)
- sparse k-NN 그래프·국소 관측·확장 대형에서 **N ∈ {5,10,20,50}** 스캔, NRPO-fix vs M²GRPO vs MAPPO(ref).
- **거짓**: N이 커져도 (NRPO−M²GRPO) 성능차가 *NRPO 쪽으로 기울지 않으면*(추세 무/역방향). → 즉시 kill.

### ③ 정직한 best case
- 추세가 NRPO 유리로 확증되면(N=50쯤 우위 가시화) → **positive + 확장성 + 메커니즘** 논문. SD fix가 전제로 자연 편입. L4DC / ICRA·IROS / AAMAS급. (메인 ML은 여전히 도메인 한정.)
- 천장: "특정 regime(large-N sparse local)에서 우위" — *모든* 곳에서 SOTA 아님. 정직 scope.

### ④ 죽이는 요인 1순위
🔴 **공유 정책 + 국소 관측이면 M²GRPO도 이미 국소 행동** → credit 신호 차이가 학습 결과를 *바꾸지 못할* 수 있음(M²GRPO의 노이즈 gradient도 충분 샘플이면 수렴). → **이걸 ②의 추세 테스트로 *먼저* 친다.**
🟠 **engineering**: sparse graph + 국소 관측 + 확장 대형 = 새 환경(작업량 큼).
🟡 **compute**: large-N RL 비용(공유 정책이라 정책은 하나지만 rollout N개).

### ⑤ 가장 싼 검증 (위험우선의 핵심)
**N=1000 환경부터 짓지 않는다.** 핵심은 *추세*다:
> **N ∈ {5,10,20,50}** sparse-local 스캔에서 (NRPO−M²GRPO) 격차의 *부호와 기울기*를 본다. N=50에서 NRPO 우위가 보이면 → 확장 투자. 안 보이면 → 싸게 kill. (중규모라 N=1000 대비 훨씬 쌈.)

### Go / Pivot / Kill
- **Go**: ①② 명확 + ⑤ 추세 테스트가 *실행 가능*(env 확장 비용 수용). → Phase 0 착수.
- **Pivot**: 추세는 약하나 *부산물*(SD fix 확장성·안정성)이 강하면 → "scalable stable critic-free formation" 안정성 논문으로.
- **Kill**: N=50까지 추세가 NRPO 유리로 안 기울면 → 이 방향 폐기(분모 fix 결과만 별도 minor 기여로).

> **음수에도 남는 기여**: 추세가 없어도 "분모 fix가 large-N·sparse서도 drift를 억제(안정성 확장성)"는 보조 결과로 남음.

---

## B. 무엇을 만드나 (현 코드 대비 변경점)

| 컴포넌트 | 현재 | 필요 |
|---|---|---|
| 이웃 그래프 | `make_neighbor_graph`가 `"full"`만 | **`"knn"`/`"grid"`/`"ring"`** sparse 추가 (각자 k이웃) |
| 관측 | 전체 이웃(6+4(N−1)) → N에 비례 폭발 | **국소 관측**(k이웃만) → N-무관 차원 |
| 대형 | V-offset(소수 N용) | **확장형**(라인/격자: N 임의로 슬롯 생성) |
| 보상 | 리더-상대 V 오차 | 격자/라인 슬롯 오차(확장형) |
| advantage | `sigma_mode`(완료) | 그대로 사용(`global` fix) |

> 핵심은 *모양*이 아니라 **"sparse local graph + 국소 관측 + 큰 N"**. 격자(grid, 각자 4~8이웃)가 가장 깔끔.

---

## C. 작업 계획 (단계, TDD 필수)

### Phase 0 — 환경 확장 (최대 작업, TDD)
1. `make_neighbor_graph`에 `"knn"`(k이웃)·`"grid"`·`"ring"` 추가. 테스트: 대칭성·차수=k·연결성.
2. **확장형 대형 + 국소 관측** env (`VFormationEnv` 확장 또는 신규 `SwarmFormationEnv`): N 임의, 슬롯 자동 생성(격자/라인), 관측=k이웃만(차원 N-무관). 테스트: reset/step shape, 국소성.
3. smoke: MAPPO/M²GRPO/NRPO가 각 N에서 학습되는지(sanity, 50% 오차↓).

### Phase 1 — 추세 실험 (cheap)
- **N ∈ {5,10,20,50}**, sparse(k=6 격자), 각 N에서 **NRPO(`sigma_mode=global`,KL=.1) vs M²GRPO vs MAPPO(ref)** × **3 seed**.
- 동일 footing(best/final/drift). 로깅 유지.

### Phase 2 — 분석 (추세 판정)
- (NRPO−M²GRPO) best·final 격차를 **N에 대한 추세**로 plot/회귀.
- **P1**: 격차가 N↑서 NRPO 유리로 단조? **P2**: NRPO-fix가 large-N서도 drift 낮게 유지? **P3**: M²GRPO best의 seed 분산이 N↑서 커지나(self-baseline 열화 신호)?
- **win 조건**: N=50에서 NRPO final ≥ M²GRPO final + 추세가 우호적.

### Phase 3 — 확장 결정 (go/no-go)
- 추세 우호 → **N ∈ {100,200,(1000)}** 로 확장(비용 큰 실험). 아니면 **kill/pivot**(Phase 2에서).

### Phase 4 — 통계·집필 (확장 후)
- 살아남으면 5~10 seed + paired 검정(사전등록, `docs/statistical-analysis-plan.md` 방식).
- 논문: "scalable neighbor-relative credit + SD fix; 우위가 N과 함께 성장".

---

## D. 사전등록 예측 (실행 전 고정)
- **P1(핵심)**: (NRPO−M²GRPO) 성능 격차가 N=5→50서 NRPO 유리로 *단조 증가*.
- **P2**: NRPO-fix(`global`)는 모든 N에서 drift ≤ M²GRPO 수준(안정성 유지).
- **P3**: M²GRPO의 per-agent credit 분산(또는 학습 곡선 노이즈)이 N↑서 증가(열화 메커니즘 증거).
- **반증 시**: P1 무→ kill(이 방향), P2만 성립→ "안정성 확장" pivot.

---

## E. 위험·비용

| 항목 | 내용 | 대응 |
|---|---|---|
| 공유정책 국소성(④) | M²GRPO도 국소 행동→차이 소멸 | ⑤ 추세 테스트로 *먼저* 검증, 안 기울면 kill |
| env 개발 비용 | sparse graph+국소obs+확장대형 | Phase 0에 집중, 격자 하나로 최소화 |
| compute | large-N RL | **N≤50 먼저**, N=1000은 추세 확인 후만 |
| 분모fix 재현성 | neighbor가 historical 미재현 | global을 본 method로, neighbor는 동일코드 대조군으로만 |

## F. GPU 예산 (cheap 단계)
- Phase 1: 4 N × 3 method × 3 seed = 36 run. N 작아 1M보다 쌈(N=5~50, 공유정책). 대략 **~15–25 GPU-h** 추정(N=50이 가장 비쌈). 4-GPU 병렬로 벽시계 ~1/3.
- 확장(Phase 3)은 별도 산정.

## G. Acceptance
1. Phase 0 env(knn/grid + 국소obs + 확장대형) TDD 통과 + sanity 학습.
2. Phase 1 N-scan 완료, Phase 2 추세 판정(P1–P3).
3. win 조건 충족 시 → Phase 3 확장 + 통계. 아니면 정직 kill/pivot 기록.

---

## 다음 액션
1. Phase 0 시작: `make_neighbor_graph` knn/grid 추가(TDD) → 확장형 대형·국소 관측 env.
2. 그 위에서 N-scan(Phase 1) → 추세 판정.

> 한 줄: **N=1000 짓기 전에 N≤50 sparse 추세부터.** 추세가 NRPO 유리로 기울면(P1) 비로소 "성능 우위 + 확장성" 논문이 되고, 분모 fix가 그 전제로 자연 편입된다. 안 기울면 싸게 접는다.
