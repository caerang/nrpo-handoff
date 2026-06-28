# A1+C1 cheap-test 계획 — 부분 common 복원(α) + 개선 비교(Δ)

작성 2026-06-27 · 상태 **계획(실행 전)** · 방식: `docs/research-work-guide.md` §3 트리아지 + 위험우선.
계보: common-mode 근본원인(`docs/nrpo-rootcause-explained-ko.md`) → 극복안 카탈로그
(`docs/common-mode-fix-ideas.md`)의 **A1(α-shift) + C1(Δ-비교)** — *순수 neighbor를 유지한 채*
가장 싸게 "NRPO를 살릴 수 있나"를 치는 실험.

---

## 0. 정직한 전제

- A1·C1은 **순수 neighbor 방법을 유지**(M²GRPO 항 안 빌림) → 성공 시 "neighbor-only도 고치면 경쟁력"이라는 **정체성 보존** 스토리.
- 현실적 천장: common-mode 지배 과제(V-formation)에서 **parity(M²GRPO에 근접/동률)** 가 best, **확실한 우위는 기대난망**. parity만 돼도 "SD/common-mode를 미세조정으로 완화" 라는 의미 있는 정정.
- 결정적 가치: **A1·C1이 현재 NRPO(α=1, level)를 *개선하는가*** + **M²GRPO에 *근접하는가*** 를 며칠 안에 판정. 안 되면 → 미세조정 불가 확정 → hybrid(A2)/관점전환(B)으로 에스컬레이트(싸게 방향 결정).

---

## A. 주제 정의 (트리아지)

**① 한 문장 주장**
> 이웃 평균을 *부분만* 빼고(α<1, common 일부 복원) 비교 신호를 *level→개선(Δ)* 으로 바꾸면,
> V-formation에서 현재 NRPO(α=1, level) 대비 final% 가 오르고 M²GRPO에 근접한다.

**② 반증 조건 (명확)**
> 어떤 (α, signal) 셀도 현재 NRPO를 final%로 못 넘고 M²GRPO에도 근접 못 함 → **순수-neighbor 미세조정으론 common-mode 결함 극복 불가** 확정 → A2/B로.

**③ 정직한 best case**
> 어떤 셀이 현재 NRPO를 의미 있게 넘고 **M²GRPO와 parity(동률 within seed std)** → "neighbor-only를 부분복원+개선비교로 고치면 critic-free·cross-agent 경쟁력 회복" (정직한 개선 논문 조각). 우위(>M²GRPO)면 보너스이나 기대 안 함.

**④ 죽이는 요인 1순위**
> 🔴 (1−α)로 새는 common 신호가 너무 약하거나(α↓로 분산만 폭증) Δ가 노이즈만 키움 → 순현재 대비 무개선. → ②로 즉시 친다.

**⑤ 가장 싼 검증**
> V-formation **N=5**, (α × signal) 작은 격자 ablation, 3 seed. V N=5는 싸다(~0.5–0.8h/seed).

**Go / Pivot / Kill**
- **Go**: 최적 셀이 현재 NRPO↑ + M²GRPO parity → 5–10 seed 통계 + "neighbor-only 개선" 정리, 그 위에 A2/B 검토.
- **Pivot**: A1만 효과(Δ 무용) 또는 C1만 효과 → 효과 있는 축만 남김.
- **Kill**: 무개선 → 순수-neighbor 미세조정 종료 → hybrid(A2)/외란·상대좌표(B)로.

---

## B. 무엇을 만드나 (현 코드 대비)

`compute_nrpo_advantages(...)` 를 **두 직교 축**으로 일반화 (기존은 α=1, signal='level'):
```
x^i   = r^i              (signal='level')   |   Δr^i  (signal='improvement')
num^i = x^i − α · μ^{N(i)}(x)               # α-shift: 공통 계수 (1−α)
A^i   = clip( num^i / (σ + ε), ±adv_clip )  # σ는 sigma_mode='global' 고정
```
- `signal='improvement'`: 시간차 `Δx_t = x_t − x_{t-1}` (t=0은 0). 이웃 빼기·정규화는 동일.
- `alpha` 기본 1.0, `signal_mode` 기본 'level' → **완전 하위호환**(기존 결과 불변).
- `train_nrpo.py` 플래그: `--alpha`(float) · `--signal_mode {level,improvement}`.
- 분모 σ는 **global 고정**(이전 결과: drift 억제 검증됨) — 이 실험의 변수는 분자뿐.

---

## C. 실험 설계 — (α × signal) ablation

| | signal = level | signal = improvement(Δ) |
|---|---|---|
| **α = 1.0** | ① 현재 NRPO (control) | ④ Δ만 |
| **α = 0.75** | ② α부분복원 | ⑤ α+Δ |
| **α = 0.5** | ③ α부분복원(강) | ⑥ α+Δ |

(+ 참고) **α = 0.0 / level** = 생보상(baseline 없음, 고분산 sanity 끝점) — 1셀만.
(+ 기준) **M²GRPO** = 넘어야 할 바(동일 env-seed로 같이 실행).

- **①→②→③**: 부분 common 복원(α↓)의 효과.
- **①→④**: 개선 비교(Δ)의 효과.
- **⑤⑥**: 둘 결합 시너지.
- **헤드라인**: 최적 셀 vs ①(현재 NRPO) vs M²GRPO.

공통: V-formation, **N=5**, full graph, 1000ep, G=10, KL=0.1, sigma_mode=global, adv_clip=5, **3 seed**.
matched footing = **final%** (best%/drift도 부수 기록). M²GRPO 동일 env-seed.

---

## D. 사전등록 예측 (실행 전 고정)

- **P-A1**: α<1 셀(②③)이 현재 NRPO(①)보다 final% 높다 (부분 common 복원이 도움).
- **P-C1**: Δ 셀(④)이 level(①)보다 final% ≥ (개선 비교가 backwards-credit 완화).
- **P-best**: 최적 셀(②~⑥ 중)이 **M²GRPO와 parity**(차이가 seed std 이내). 우위는 stretch.
- **반증**: 모든 셀 ≤ 현재 NRPO **또는** M²GRPO 대비 큰 열세 유지 → 순수-neighbor 미세조정 종료.
- **부수**: α↓ 시 drift(SD) 거동 — 부분 common 복원이 SD를 더/덜 만드나 관찰(σ는 이미 global).

---

## E. TDD (구현 전 테스트, `tests/test_alpha_signal.py`)

1. **하위호환**: `alpha=1.0, signal='level'` → 기존 `compute_nrpo_advantages` 결과와 **bit-identical**(기존 44/44 + 회귀).
2. **common-mode 복원 불변식(핵심)**: 모든 보상에 +c → α=1은 advantage **불변**, **α<1은 c에 비례해 num이 이동(반응)** 함을 수치 검증. ← "(1−α) 만큼 common이 산다"의 증명.
3. **α 선형성**: num이 α에 대해 정확히 `x^i − α·μ` (이웃평균 계수만 변함) 인지.
4. **Δ 정의**: signal='improvement'에서 시간상수 보상(모든 t 동일) → Δ=0 → advantage=0; 한 에이전트만 개선·이웃 정체 → 그 에이전트 +.
5. shape [G,T,N], NaN 없음, t=0 Δ=0 경계.

---

## F. GPU 예산 (cheap)

셀: ①~⑥(6) + α0/level(1) + M²GRPO(1) = 8 setting × 3 seed = 24 run.
V N=5 ~0.5–0.8h/seed → ~12–19 GPU-h, 4-GPU 병렬 ~3–5h. `scripts/run_trend_phase1.sh`의 flock 패턴 재사용
(neighbor 셀들은 run_id로 분리, M²GRPO는 별 스크립트).

---

## G. Acceptance

1. `compute_nrpo_advantages` α/signal 확장 + 플래그 TDD 통과(특히 불변식 #1·#2) + 회귀 0.
2. (α×signal) ablation 완주, matched footing(final%) 집계(`scripts/aggregate_trend_phase1.py` 재사용/확장).
3. P-A1/C1/best 판정 → Go/Pivot/Kill 기록. **어느 결과든 정직 문서화**(천장은 parity 수준).

---

## 다음 액션
1. TDD: `tests/test_alpha_signal.py`(하위호환 bit-identical + common 복원 불변식 + Δ 정의) → FAIL 확인.
2. `compute_nrpo_advantages(alpha, signal_mode)` + `train_nrpo.py --alpha/--signal_mode` 구현 → PASS.
3. V N=5 (α×signal) ablation(24 run, ~3–5h 벽시계) → P-A1/C1/best 판정.
4. 결과 따라: Go(통계+정리) / Pivot(효과 축만) / Kill(→ hybrid A2 또는 관점전환 B).

> 한 줄: **순수 neighbor를 유지한 채 "common 조금 넣기(α) + 개선 비교(Δ)"로 NRPO가 현재보다 낫고 M²GRPO에
> 근접하는지** 를 한두 줄 수정 + 며칠로 친다. 살면 정직한 개선 스토리, 죽으면 미세조정 불가 확정 →
> hybrid/관점전환으로 *싸게* 방향 결정.
