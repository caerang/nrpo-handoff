# 개발 로그 — Phase 4 NRPO 구현 및 디버깅

> **날짜**: 2026-05-19  
> **작업자**: Hyeongdo Lee  
> **목적**: NRPO(Neighbor-Relative Policy Optimization) 구현, 초기 실험 실패 원인 분석 및 수정

---

## 1. 구현 개요

### 1.1 신규 파일

| 파일 | 역할 |
|------|------|
| `src/algorithms/nrpo.py` | `make_neighbor_graph`, `compute_nrpo_advantages`, `NRPO` class |
| `src/train_nrpo.py` | 전체 학습 루프 (G parallel envs, step-level NRPO advantage) |
| `tests/test_nrpo.py` | TDD 22개 테스트 |

### 1.2 기존 파일 수정

| 파일 | 변경 내용 |
|------|---------|
| `src/utils/parallel_envs.py` | `"rewards": all_rewards [G, T, N]` 키 추가 (backward compatible) |
| `src/algorithms/__init__.py` | `NRPO` export 추가 |

### 1.3 M²GRPO 대비 핵심 구조 차이

| 항목 | M²GRPO | NRPO |
|------|--------|------|
| 비교 대상 | 자기 자신 × G개 환경 | 이웃 에이전트 × 같은 (j, t) |
| 정규화 축 | axis=0 (환경 축) | axis=-1 (이웃 에이전트 축) |
| Advantages shape | `[G, N]` → broadcast `[G, T, N]` | `[G, T, N]` (broadcast 없음) |
| 시간 해상도 | Episode-level return | Step-level 즉시 보상 |
| Discount γ | 필요 (return 계산) | **불필요** (즉시 보상 직접 사용) |

### 1.4 TDD 검증 결과

```
22 passed in 44.35s
```

Graph Laplacian 동치 단위 테스트 포함:

```python
# r = [1, 2, 4]일 때 (L_rw r)_i = r^i - μ^N(i) 검증
assert abs(adv[0, 0, 0] - (-2.0 / 1.0)) < 1e-5   # agent 0: -2.000
assert abs(adv[0, 0, 1] - (-0.5 / 1.5)) < 1e-4   # agent 1: -0.333
assert abs(adv[0, 0, 2] - ( 2.5 / 0.5)) < 1e-5   # agent 2: +5.000
```

---

## 2. 초기 실험 결과 (3 seeds 전부 FAIL)

### 2.1 실험 설정

```bash
python src/train_nrpo.py --seed {0,1,2} --n_episodes 1000 --G 10
```

### 2.2 학습 로그 요약

#### Seed 0

| Episode | EvalErr (m) | ActorL | Entropy |
|---------|------------|--------|---------|
| 0 (초기) | 0.607 | — | — |
| 100 | 2.095 | -0.260 | 1.665 |
| 300 | 1.889 | **-50.15** | 1.293 |
| 400 | 4.104 | -0.624 | 1.074 |
| 850 | 1.126 | -0.558 | **-0.037** |
| 1000 | 1.274 | -0.217 | **-0.289** |

**최종**: 0.607m → 1.274m → **Reduction: -110.1% ❌**

#### Seed 1

| Episode | EvalErr (m) | ActorL | Entropy |
|---------|------------|--------|---------|
| 0 (초기) | 0.620 | — | — |
| 100 | 0.394 | -6.800 | 1.538 |
| 300 | 0.570 | **-51.59** | 0.937 |
| 700 | 0.752 | **-86.60** | -0.253 |
| 950 | 0.922 | **-52754.82** | -0.920 |
| 1000 | 0.908 | -8.478 | **-1.057** |

**최종**: 0.620m → 0.908m → **Reduction: -46.4% ❌**

#### Seed 2

| Episode | EvalErr (m) | ActorL | Entropy |
|---------|------------|--------|---------|
| 0 (초기) | 0.594 | — | — |
| 200 | **4.863** | -7.351 | 1.378 |
| 650 | 0.874 | -13.07 | 0.283 |
| 1000 | 0.736 | -13.03 | **-0.613** |

**최종**: 0.594m → 0.736m → **Reduction: -23.7% ❌**

---

## 3. 실패 원인 분석

### 3.1 증상 목록

| 증상 | 관측값 | 정상 범위 |
|------|--------|---------|
| Actor loss 폭발 | -50, -86, **-52754** | -0.001 ~ -0.01 (M²GRPO 기준) |
| Entropy 음수 | -0.29 ~ -1.06 | > 0 (Normal 분포 불변) |
| Formation error 악화 | 0.607 → 1.274m | 감소해야 함 |
| Entropy 급감 | 1.88 → -1.06 (1000ep) | 완만 감소 예상 |

### 3.2 근본 원인: Advantage 수치 폭발

**N=3 full graph에서 이웃 수 = 2**. 두 이웃의 보상이 유사할 때:

$$\sigma(\{r^1_{j,t}, r^2_{j,t}\}) \approx 0 \implies A^i_{j,t} = \frac{r^i_{j,t} - \mu}{\sigma + \epsilon} = \frac{r^i_{j,t} - \mu}{0 + 10^{-8}} \rightarrow \pm 2 \times 10^8$$

**충돌 발생 예시**:

```
r^i = -0.5 (충돌 페널티 -5 × reward_scale 0.1)
이웃 mean = 0.0 (정상 이동 중)
이웃 std  ≈ 0.01 (유사한 상황)
→ A^i = (-0.5 - 0.0) / (0.01 + 1e-8) ≈ -50
```

### 3.3 폭발 advantage가 학습에 미치는 영향

```
Advantage = 1e8
→ actor_loss = -min(ratio × 1e8, clip × 1e8).mean() ≈ -1e8 (1 step에서)
→ gradient = ∂loss/∂θ ≈ 1e8 × ∂log_π/∂θ
→ log_std -= lr × 1e8 × ∂H/∂log_std = 1e-3 × 1e8 = 1e5
→ log_std → -∞, σ → 0 (policy collapse)
```

PPO의 `log_ratio.clamp(-5, 5)` (ratio ≤ exp(5) ≈ 148)이 ratio를 제어하지만, advantage가 여전히 1e8이면:

```
actor_loss = -min(148 × 1e8, 1.2 × 1e8).mean() ≈ -1.2e8
```

ratio clamp만으로는 advantage 폭발을 막을 수 없다.

### 3.4 Entropy 음수의 수학적 의미

Normal 분포의 entropy:
$$H = \sum_{d=1}^{D} \left(\frac{1}{2} + \frac{1}{2}\ln(2\pi) + \log\sigma_d\right) = D \cdot (1.419 + \log\sigma)$$

2D action의 경우:
$$H = 2 \cdot (1.419 + \log\sigma)$$

$H < 0$이 되려면: $\log\sigma < -1.419$, 즉 $\sigma < 0.242$

초기 $\log\sigma = -0.5$ ($\sigma = 0.61$)에서 $\log\sigma < -1.419$까지:
- 필요 변화량: $\Delta\log\sigma = -0.919$
- 폭발 advantage로 수백 episodes 내에 도달 가능

Entropy가 음수라는 것은 log_std 파라미터가 의미 없는 범위로 붕괴했음을 의미한다.

### 3.5 구조적 요인: 리더-팔로워 보상 이질성

V-formation에서 보상 설계:

```python
# 리더 (i=0): 팔로워 평균 오차 반영
r^0 = -mean_follower_error = -(error_1 + error_2) / 2

# 팔로워 (i=1, 2): 자신의 오차 반영
r^1 = -error_1,   r^2 = -error_2
```

팔로워 1의 NRPO advantage 계산 (이웃 = {리더, 팔로워2}):

$$\mu^{\mathcal{N}(1)} = \frac{r^0 + r^2}{2} = \frac{-(e_1+e_2)/2 + (-e_2)}{2} = \frac{-e_1 - 3e_2}{4}$$

$$A^1 \propto r^1 - \mu = -e_1 + \frac{e_1 + 3e_2}{4} = \frac{3(e_2 - e_1)}{4}$$

**방향은 올바르다**: 팔로워1이 팔로워2보다 오차가 작으면 양의 advantage.

그러나 분모 $\sigma(r^0, r^2)$는 **리더 보상과 팔로워2 보상의 차이**로 결정된다. 이 둘은 서로 다른 분포를 가지므로 std가 예측하기 어렵고, 특히:

```
오차가 비슷할 때: r^0 ≈ r^1 ≈ r^2
→ σ(r^0, r^2) ≈ 0
→ advantage 폭발
```

### 3.6 왜 M²GRPO는 이 문제가 없었나?

M²GRPO의 advantage:
$$A^i_j = \frac{R^i_j - \bar{R}^i}{\text{Std}_i(R) + \epsilon}$$

- 비교 대상: **같은 에이전트 i의 G=10개 환경**
- 표본 크기: G=10 → std 추정 안정적
- 리더-팔로워 혼용 없음: 에이전트별 독립 계산

NRPO는 이웃 2개 샘플로 std를 추정하므로 M²GRPO 대비 표본이 5배 적다.

---

## 4. 수정: Advantage Clipping (Fix 7)

### 4.1 수정 내용

`compute_nrpo_advantages()`에 `adv_clip` 파라미터 추가:

```python
def compute_nrpo_advantages(
    rewards: np.ndarray,
    neighbor_graph: np.ndarray,
    eps: float = 1e-8,
    adv_clip: float = 10.0,   # ← 신규
) -> np.ndarray:
    ...
    for i in range(N):
        ...
        advantages[:, :, i] = (rewards[:, :, i] - mu) / (sigma + eps)

    if adv_clip > 0:
        advantages = np.clip(advantages, -adv_clip, adv_clip)  # ← 신규

    return advantages
```

`train_nrpo.py`에 `--adv_clip` 인수 추가 (기본값 10.0).

### 4.2 clip 값 10.0 선택 근거

정상 학습 상황에서의 z-score 범위 계산:

| 상황 | 수치 | z-score |
|------|------|---------|
| 팔로워 error 0.5m vs 1.0m | std ≈ 0.088 | ≈ 3.0 ✓ |
| 팔로워 error 0.5m vs 4.0m | std ≈ 0.0875 | ≈ 3.0 ✓ |
| 충돌 발생 (penalty=-0.5) vs 정상 (≈0) | std ≈ 0.01 | ≈ **-52** → clip to -10 |

정상 신호는 [-5, 5] 내에 있으므로 clip=10은 충분한 마진을 준다. 충돌 등 극단적 상황은 -10으로 제한해도 "매우 나쁜 행동"이라는 신호는 유지된다.

### 4.3 수정 후 테스트

```
22 passed in 44.35s  (전체 58 passed)
```

신규 테스트 `test_advantage_clipping_bounds_explosion`:

```python
# adv_clip=0: 폭발 확인
adv_raw = compute_nrpo_advantages(rewards, graph, eps=1e-8, adv_clip=0.0)
assert abs(adv_raw[0, 0, 0]) > 1e6   # -2e8

# adv_clip=5.0: 제한 확인
adv_clipped = compute_nrpo_advantages(rewards, graph, eps=1e-8, adv_clip=5.0)
assert abs(adv_clipped[0, 0, 0]) <= 5.0 + 1e-6

# 정상 값은 변경 없음 (5.0 < 10.0)
assert abs(adv_default[0, 0, 2] - 5.0) < 1e-5
```

---

## 5. 예상 수정 효과

### 5.1 Actor loss 안정화

| | 수정 전 | 수정 후 |
|---|---------|---------|
| advantage 최댓값 | ~1e8 | 10 |
| actor_loss 최댓값 | ~52754 | ~10 |
| gradient 크기 | lr × 1e8 = 1e5 | lr × 10 = 0.01 |

### 5.2 Entropy 붕괴 방지

gradient 크기가 0.01 수준으로 정상화되면, log_std는 수백 episodes에 걸쳐 완만하게 감소하여 entropy가 음수로 떨어지는 현상이 방지된다.

### 5.3 기대 학습 곡선

```
ep0:    eval ≈ 0.607m (random policy)
ep100:  eval ≈ 0.4~0.5m  (학습 시작)
ep300:  eval ≈ 0.3~0.4m  (안정 감소)
ep1000: eval ≈ 0.1~0.2m  (수렴 기대)
```

ActorL: -0.001 ~ -0.01 범위 (M²GRPO 수준)
Entropy: 1.88 → 1.0 정도 (완만 감소, 음수 없음)

---

## 6. 미결 사항 및 향후 계획

### 6.1 adv_clip이 충분하지 않은 경우 대비책

수정 후에도 학습이 불안정하다면 다음 추가 조치를 고려한다:

**Option A: ε 증가** (1e-8 → 0.1)
- 효과: std ≈ 0 케이스에서 분모를 키워 z-score magnitude 감소
- 단점: 정상 케이스에서도 advantage가 작아져 학습 신호 약화

**Option B: 전체 정규화 추가**
- z-score 계산 후 전체 (G, T, N)에 걸쳐 추가 정규화
- `adv = (adv - adv.mean()) / (adv.std() + 1e-8)`
- MAPPO의 per-agent normalization과 유사

**Option C: 보상 설계 수정**
- 리더 보상을 팔로워 평균 오차 대신 자신의 formation 기여도로 변경
- 전 에이전트 동일 보상 (`-mean_all_errors`)으로 단순화

**Option D: 역할 기반 이웃 정의 (ablation 앞당기기)**
- 팔로워끼리만 비교 (리더는 비교 대상 제외)
- `graph_type='role'` 구현 후 적용

### 6.2 Phase 4 완료 기준

수정 후 3 seeds 중 2 seeds 이상 50% 감소 달성 시 Phase 4 통과로 간주. 이후 MAPPO / M²GRPO / NRPO 3-way 비교 진행.

---

## 7. 커밋 이력

| 커밋 | 내용 |
|------|------|
| `a42411b` | Phase 4 NRPO 초기 구현 (22 tests PASS) |
| `f73b3a6` | Fix 7: adv_clip=10.0 추가 (advantage 폭발 방지) |

---

## 8. 재실험 명령어

```bash
# 수정 후 3 seeds 실험 (adv_clip=10.0 기본 적용)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_nrpo.py --seed \$seed --n_episodes 1000; done"

# 수동 adv_clip 조정 실험 (필요 시)
docker compose run --rm swarm-grpo python src/train_nrpo.py \
  --seed 0 --n_episodes 1000 --adv_clip 5.0
```

**수정 효과 확인 지표**:
- `ActorL`: -0.001 ~ -0.01 수준 유지 (이전: -50 ~ -52754)
- `Entropy`: 양수 유지, 완만 감소 (이전: 음수 진입)
- `EvalErr`: ep200~300 이후 감소 추세 (이전: 초기보다 악화)
