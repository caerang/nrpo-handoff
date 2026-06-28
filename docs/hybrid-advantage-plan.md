# 방향 B — 하이브리드 advantage 실험 계획 (risk-first)

작성 2026-06-27 · 상태 **계획(실행 전)** · 방식: `docs/research-work-guide.md` §3 트리아지 + 위험우선.
계보: trend-test KILL(`docs/trend-phase1-results.md`) → 근본 원인 = **분자가 common mode 제거**
(`docs/nrpo-rootcause-explained-ko.md`) → 분자에 common mode 복원 = 하이브리드.

---

## 0. 정직한 전제 (먼저 못 박는다)

- **"NRPO(이웃-only)가 M²GRPO를 이긴다"는 주장은 죽었다** (모든 footing·모든 N). B로도 못 살린다.
- 하이브리드 = **M²GRPO self-baseline(common 복원) + β·이웃 항(differential shaping).** M²GRPO를 *품는다*.
- 따라서 성공 시 할 수 있는 **유일한 정직한 주장**:
  > "episode-level self-baseline에 **step-level neighbor 항을 가산하면 개선** = neighbor 신호는 *대체* 아닌 *보완(augmentation)* 으로 가치 있다."
- 그 주장도 ① 의미 있는 margin ② **ablation으로 개선이 '이웃 항' 때문임을 분리** ③ matched compute 를 통과해야 함.
- **이웃 항이 분산만 더해 해로울 수 있음** → 그러면 NRPO 코어(분자 fix 포함) 완전 종료 = 깨끗한 음성 결과.
- 기여 성격: "이기는 새 알고리즘" → "보완적 credit term"으로 **축소**. critic-free 정체성은 유지(죽는 건 '이웃-only'뿐).

---

## A. 주제 정의 (트리아지)

**① 한 문장 주장**
> Step-level neighbor-relative residual `(r^i − μ^{N(i)})` 을 episode-level self-baseline(M²GRPO)에
> 가산하면(hybrid), V-formation에서 vanilla M²GRPO보다 final% 가 개선된다.

**② 반증 조건 (명확)**
> hybrid final% ≤ M²GRPO final% (matched footing, 3 seed) → 이웃 항 무가치 → **NRPO 아이디어 완전 종료.**

**③ 정직한 best case**
> hybrid가 M²GRPO를 (추후 검정에서) 의미 있게 상회 + ablation으로 "이웃 항 기여" 분리
> → "neighbor step-level shaping as augmentation" 논문(**축소 scope, 정직**). 메인 ML 아님, 워크숍/도메인.

**④ 죽이는 요인 1순위**
> 🔴 self-baseline이 이미 신호 대부분을 흡수 → 이웃 항은 분산만 더하고 무가치/해로움. → ②/2×2로 *먼저* 친다.

**⑤ 가장 싼 검증**
> V-formation **N=5**, **2×2 factorial**, 3 seed. V는 grid N=50보다 훨씬 쌈(seed당 ~30–50min 추정).

**Go / Pivot / Kill**
- **Go**: hybrid > M²GRPO **이고** 개선이 이웃 항(2→3)에서 옴 → 통계(5–10 seed) + augmentation 논문.
- **Pivot**: step-level(1→2)만 도움, 이웃 항 무가치 → "step-level dense self-baseline" 스토리(neighbor 버림, 옛 H2 부활).
- **Kill**: hybrid ≤ M²GRPO → NRPO 분자 fix까지 실패 → 방향 A(도메인 전환: 외란 과제)로 가거나 NRPO 종료.

---

## B. 무엇을 만드나 (현 코드 대비)

`compute_hybrid_advantages(rewards[G,T,N], neighbor_graph, beta, self_level, sigma_mode)`:
```
A = A_self  +  beta * A_neighbor       # 둘 다 z-score → 스케일 정합, beta로 가중
```
- **A_self** (= common mode 복원, M²GRPO식):
  - `self_level='episode'`: 에피소드 return의 **G-축 z-score** → [G,N] → step에 broadcast (= M²GRPO advantage).
  - `self_level='step'`  : step return-to-go의 **G-축 z-score** → [G,T,N] (dense self credit).
- **A_neighbor** (= differential shaping, 기존 NRPO 분자): `(r^i − μ^{N(i)})` 의 z-score, `sigma_mode='global'`.
- `beta=0` → 순수 self (self_level에 따라 M²GRPO 또는 self-step). `beta→∞` → 순수 neighbor(=기존 NRPO).

`train_nrpo.py` 플래그 추가: `--advantage_mode {neighbor,hybrid}` · `--beta` · `--self_level {episode,step}`.
기존 `compute_nrpo_advantages`/update 파이프라인([G,T,N] advantage) 그대로 재사용.

---

## C. 실험 설계 — 2×2 factorial (핵심: 기여 분리)

| | self-only | self + neighbor |
|---|---|---|
| **episode** | ① **M²GRPO** (기준) | (생략: episode+neighbor는 비대칭, 의미 약함) |
| **step**    | ② self-step (dense self) | ③ **hybrid** (신규 후보) |

(+참고 대조군) **순수 NRPO** = neighbor/step (이미 짐).

- **① → ②**: step-level dense credit 자체의 가치 분리 (= 옛 H2).
- **② → ③**: **neighbor 항의 순수 가치 분리** (NRPO 코어가 보태는 게 있나).
- **③ vs ①**: 헤드라인 (하이브리드 vs M²GRPO).
- **β sweep**: ③에서 β ∈ {0.25, 0.5, 1.0} (β=0 이 곧 ②).

공통: V-formation, **N=5**, 1000ep, G=10, KL=0.1, sigma_mode=global, **3 seed**, matched footing=**final%**
(+ 부수로 best%/drift도 NRPO계열은 기록됨). M²GRPO는 동일 env-seed로 같이 돌려 footing 일치.

---

## D. 사전등록 예측 (실행 전 고정)

- **P-B1 (핵심)**: hybrid③ final% > M²GRPO① final% (Δ>0).
- **P-B2 (귀인)**: 개선이 step-level(①→②)이 아니라 **neighbor 항(②→③)**에서 온다. (아니면 "step-level이 기여"로 스토리 이동 = Pivot.)
- **P-B3 (안정성)**: hybrid가 drift 낮게 유지(SD 미발생) — 이웃 항이 self-baseline 위에 얹혀 안정.
- **반증 시**: P-B1 거짓 → 이웃 항 무가치 → NRPO 종료(분자 fix도 실패). P-B1 참·P-B2 거짓 → neighbor 버리고 step-level pivot.

---

## E. TDD (구현 전 테스트)

1. `beta=0` → `compute_hybrid_advantages` ≡ self-only(②) advantage (동일성).
2. **common-mode 회복 불변식(핵심)**: 모든 보상에 +c를 더하면 — 순수 neighbor advantage는 **불변**(common 무시),
   하지만 A_self·hybrid 는 c에 **반응**(증가)함을 검증. ← 이게 "분자에 common 복원했다"의 테스트.
3. shape [G,T,N], NaN 없음, `self_level` episode/step broadcast 정확성.
4. 회귀: 기존 `tests/test_nrpo.py` 44/44 유지.

---

## F. GPU 예산 (cheap)

조건: ①M²GRPO + ②self-step + ③hybrid(β 3개) = 5 setting × 3 seed = 15 run.
V N=5 ~0.5–0.8h/seed 추정 → ~10 GPU-h, 4-GPU 병렬 ~3h. (`scripts/run_trend_phase1.sh`의 flock 패턴 재사용.)

---

## G. Acceptance

1. `compute_hybrid_advantages` + 플래그 TDD 통과(특히 common-mode 회복 불변식) + 회귀 0.
2. 2×2 factorial 완주, matched footing(final%) 집계.
3. P-B1/2/3 판정 → Go/Pivot/Kill 기록. **어느 결과든 정직하게 문서화**(B의 천장은 "augmentation" 수준임을 유지).

---

## 다음 액션
1. TDD: `tests/test_hybrid.py`(beta=0 동일성 + common-mode 회복 불변식) 작성 → FAIL 확인.
2. `compute_hybrid_advantages` + train_nrpo 플래그 구현 → PASS.
3. V N=5 2×2 factorial(15 run) 실행 → P-B1/2/3 판정.

> 한 줄: **B는 "NRPO가 이긴다"를 살리는 게 아니라, "이웃 신호가 보완으로 쓸모 있나"에 어느 쪽이든 명확한 답을 주는 싼 실험이다.** 쓸모 있으면 정직한 augmentation 논문, 없으면 NRPO 코어의 깔끔한 종료.

---

## 부록 — 대화 기록 (Q&A, 2026-06-27)

> tmux 스크롤백이 안 보여 대화 내용을 파일로 보존. 방향 B 결정 시 핵심 문답.

### Q. "B 방향으로 하면 NRPO가 M²GRPO를 성능에서 넘어선다고 주장할 수 있는 건가?"

**A. 아니다 — "NRPO(이웃-only)가 M²GRPO를 이긴다"는 B로도 주장할 수 없다.**

1. **"NRPO(이웃-only) > M²GRPO" 주장은 이미 죽었다** (모든 footing·모든 N). B로도 못 살린다.
2. 하이브리드는 구조적으로 **`M²GRPO self-baseline` + `β·이웃 항`** = **M²GRPO를 *품고* 한 항을 더한 것.**
   그래서 잘 돼도 **주어가 "NRPO"가 아니다.**
3. B 성공 시 **정직하게 할 수 있는 유일한 주장**:
   > "episode-level self-baseline(M²GRPO)에 **step-level neighbor 항을 더하면 개선된다**
   > = neighbor 신호는 *대체*가 아니라 *보완(augmentation)* 으로 가치가 있다."
4. 그 주장조차 ① 의미 있는 margin ② **ablation으로 '개선이 이웃 항 때문'임을 분리**
   ③ matched compute 를 다 통과해야 한다. 아니면 "M²GRPO + 튜닝 노브 하나" 한 방에 무너진다.
5. **이웃 항이 분산만 더해 오히려 해로울 수도 있다** → 그러면 NRPO 코어(분자 fix 포함)의
   **깔끔한 사망 선고** = 그것도 가치 있는 음성 결과.
6. **한 줄**: 기여 성격이 "이기는 새 알고리즘" → "보완적 credit 신호"로 **축소**. 그게 B의 정직한 천장.
   (단 "critic-free" 정체성은 살아남는다 — self-baseline도 이웃도 critic 없음. 죽는 건 "이웃-only"뿐.)

### 왜 굳이 B를 하나
B는 "NRPO 승리"를 살리려는 게 아니라, **"이웃 신호가 보완으로 쓸모 있나"에 어느 쪽이든
명확한 답을 주는 싼 실험**이라서다.
- 쓸모 있음 → 정직한 augmentation 논문 + 방향 A(외란 과제)로 확장.
- 쓸모 없음 → NRPO 코어(분자 fix까지)의 깔끔한 종료 근거.

### 직전까지의 경위 (맥락)
- trend-test 36/36 완주 → **KILL**: Δ(NRPO−M²GRPO) final% = {−17.8,−22.6,−1.9,−16.0}(N=5→50). (`docs/trend-phase1-results.md`)
- 근본 원인: **결함은 분모(σ) 아니라 분자.** Laplacian 분자가 common mode(과제 목적)를 제거 →
  differential(등수)만 남아 credit 역방향/소멸(=SD), N 무관. (직관 해설 `docs/nrpo-rootcause-explained-ko.md`)
- → 분자에 common mode 복원 = 하이브리드(이 문서 본문).

### 다음 액션 (재확인)
1. TDD: `tests/test_hybrid.py` (β=0 동일성 + common-mode 회복 불변식) → FAIL 확인.
2. `compute_hybrid_advantages` + `train_nrpo.py --advantage_mode/--beta/--self_level` 구현 → PASS.
3. V N=5 2×2 factorial(15 run, ~10 GPU-h) → P-B1/2/3 판정 → Go/Pivot/Kill.
