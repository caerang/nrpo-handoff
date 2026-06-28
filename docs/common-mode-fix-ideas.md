# common mode 문제 극복 — 아이디어 카탈로그

작성 2026-06-27 · 계보: trend-test KILL → 근본원인(분자가 common mode 제거,
`docs/nrpo-rootcause-explained-ko.md`) → 그 극복 방안 브레인스토밍.

---

## 0. 메타 통찰 — 보존 법칙 (모든 아이디어의 뼈대)

NRPO 분자 `r^i − μ^{N(i)} = (L_rw r)_i` 는 **행 합이 0인 연산자**(Laplacian)다.
**행 합이 0인 어떤 연산자든 `1`(공통 성분)을 죽인다** — 우회 불가능한 수학적 사실.

> **common mode 문제를 근본적으로 푸는 길은 정확히 둘뿐:**
> - **루트 A** — common을 advantage에 *다시 넣는다* (= 순수 상대성 포기).
> - **루트 B** — common을 *목적함수에서 빼낸다* (= 과제를 순수 상대적으로 만들어 상대-블라인드가 무해해지게).

핵심 재진술: **"이웃 평균"은 분산은 줄이지만 common 신호까지 죽이는 *나쁜 baseline*.**
M²GRPO의 self-baseline이 잘 되는 건 *action-독립이면서 common을 보존하는 좋은 baseline*이라서.
→ 루트 A의 본질 = "common을 보존하는 좋은 baseline을 싸게/critic-free/cross-agent하게".

---

## 루트 A — common을 advantage에 다시 넣는다

### A1. ⭐ α-shifted neighbor baseline (가장 싸고 NRPO 정체성 유지)
$$A^i \propto \frac{r^i - \alpha\,\mu^{\mathcal N(i)}}{\sigma+\epsilon},\quad \alpha\in[0,1]$$
`r = c·1 + d`(c=공통, d=차등)면 **공통 계수 `(1−α)`**, 차등 계수 `1`.
- α=1 → 현재 NRPO(공통 0=블라인드). α=0 → 생보상(baseline 없음, 고분산). 그 사이에서 **task 신호 ↔ 분산 감소** 를 노브 하나로.
- ✅ M²GRPO 안 빌림 = 순수 neighbor 유지 → novelty 보존. 한 줄 수정. **"현재 관점 내 개선" 1순위.**

### A2. hybrid (별도 계획 `docs/hybrid-advantage-plan.md`)
`A = A_self(common 전량 복원) + β·A_neighbor(differential)`. 정보 안 버림. 단 M²GRPO를 품음(정체성 축소).
A1(부분 복원)과 비교 ablation으로 "α 부분복원 vs hybrid 전량복원" 대조.

### A3. potential-based reward shaping (가장 안전 — 해 불변)
이웃-상대 항을 보상이 아니라 shaping으로: `F = γΦ(s') − Φ(s)`, Φ=consensus potential.
Ng(1999) 정리로 **최적 정책 불변 보장** → 이웃 신호가 틀려도 최적해 못 망침(SD의 정책-drift 원천 차단), dense guidance만 추가. 이론적으로 가장 견고.

---

## 루트 B — common을 목적함수에서 빼낸다 (관점 전환)

### B1. ⭐ 상대 좌표계 표현 (representation으로 common 제거)
보상·관측을 **군집 중심(centroid)/리더 상대 좌표**로 표현 → "군집 전체 이동"(common)이 표현 단계에서 빠지고 남는 과제 = 상대 대형(differential) → **Laplacian이 정확히 맞는 도구**. 외란 추가 없이 regime 뒤집기(바람 아이디어의 더 싼 버전).

### B2. ⭐ 목적이 *본질적으로 상대적인* 과제로 (NRPO가 이론적 최적)
consensus/rendezvous, coverage 간격 유지, inter-agent 거리 유지, 충돌 회피 — 목적이 *문자 그대로 차등을 줄이는 것* → Laplacian credit이 근사가 아니라 **정답**. "formation에 NRPO 욱여넣기"가 아니라 **NRPO = consensus류 목적의 자연 estimator**임을 인정하고 그런 과제를 고름. 가장 깊은 관점 전환(알고리즘을 과제 기하에 맞춤).

### B3. 외란 regime (별도 분석, 대화 기록 `docs/hybrid-advantage-plan.md` 부록·이 세션)
바람/해류처럼 common이 *제어 불가·공간 상관 외란*이라 점수 대상 아님 → NRPO가 외란 상쇄, M²GRPO는 외란 분산에 묻힘. 단 외란이 (a) 이웃 간 공통 (b) return 분산 지배여야.

---

## 별개 결함 — "level이 아니라 *개선*을 비교" (backwards credit)

common-mode 블라인드와 **별개로**, NRPO는 *순간 보상 level*을 비교해 credit이 거꾸로 흐른다
(정렬된 정지 에이전트 칭찬, 멀리서 보정하는 에이전트 처벌). 다른 레버로 고침:

### C1. ⭐ 이웃 대비 *개선율(Δ)* 비교
$$A^i \propto \Delta r^i - \Delta\mu^{\mathcal N(i)},\quad \Delta=\text{step 변화(또는 return-to-go)}$$
"내가 이웃보다 *빨리 좋아지나*"는 절대 등수보다 **행동 품질에 훨씬 잘 정렬**. 순수 neighbor 유지하며 backwards-credit 직접 공략. A1과 직교 → 같이 적용 가능.

### C2. difference rewards / WLU (이론적 재프레임)
이웃 평균 = "내 행동의 marginal 기여"의 *싸고 거친 1차 근사*. 제대로 된 `G − G_{-i}`로 보면 common+differential을 올바르게 배분. 단 우리 보상은 거의 separable(per-agent)이라 difference reward ≈ 개별 보상 → "결국 좋은 *baseline* 필요"로 환원. **non-separable 팀 보상 과제**에서 진짜 의미(B2/외란과 결합 시 강력).

### C3. 두-헤드/계층 분리
common(팀 목적, episode-level self-baseline)과 differential(coordination, neighbor step-level)을 **별도 헤드/계층**으로 분리. 스칼라 β 혼합 대신 구조적 분리. 항법+formation 과제의 자연 구조와 정합.

---

## 정직한 평가 표

| 아이디어 | 관점 | NRPO 정체성 | 비용 | 평가 |
|---|---|:---:|:---:|---|
| **A1 α-shift** | 현재 개선 | ✅ 유지 | 한 줄 | **1순위 cheap-test** |
| **C1 Δ-비교** | 현재 개선 | ✅ 유지 | 작음 | A1과 직교, 같이 ablation |
| **A3 potential-shaping** | 현재 개선 | ✅ 유지 | 중 | 이론적 가장 견고(해 불변) |
| **B1 상대좌표 표현** | 관점 전환 | ✅ 유지 | 중 | 외란 없이 regime 뒤집기 |
| **B2 consensus류 과제** | 관점 전환 | ✅✅ 최적 | 큼 | 가장 깊은 전환, NRPO 자연 서식지 |
| A2 hybrid | 현재 개선 | ⚠️ 축소 | 중 | 정보 안 버림, M²GRPO 품음 |
| C2 difference reward | 재프레임 | ✅ | 중 | non-separable 과제서 의미 |
| C3 두-헤드/계층 | 구조 | ✅ | 큼 | 항법+formation 자연 구조 |

---

## 한 줄 결론 + 다음 수

common mode 문제는 "순수 상대성"의 구조적 대가라 *반드시* (A) advantage에 common을 도로 넣거나
(B) 목적에서 common을 빼야 한다. **가장 싸고 정체성을 지키는 첫 실험 = A1(부분 복원) + C1(개선 비교)**
(`docs/a1c1-cheaptest-plan.md`). 가장 깊은 전환 = NRPO를 consensus/coverage류 *상대적 목적* 과제(B2)에 맞추기.
