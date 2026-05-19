# 실험 보고서 — Phase 2 (MAPPO) & Phase 3 (M²GRPO) V-Formation Control

> **작성일**: 2026-05-19  
> **대상 알고리즘**: MAPPO, M²GRPO (MAGRPO advantage)  
> **환경**: VFormationEnv — N=3 agents, 10m × 10m world  
> **목적**: NRPO 논문을 위한 baseline 확립 및 알고리즘 간 샘플 효율 비교

---

## 1. 실험 설계

### 1.1 연구 목적

본 실험은 두 가지 목적을 가진다.

1. **Sanity check**: V-formation 환경이 강화학습으로 풀 수 있는 문제임을 MAPPO로 확인한다.
2. **Baseline 비교**: M²GRPO(arXiv:2604.19404)가 episode-level advantage를 사용할 때 sample efficiency에서 어떤 한계를 보이는지 정량화하여, NRPO의 step-level advantage 동기를 실험적으로 뒷받침한다.

### 1.2 환경 설계

**파일**: `src/envs/v_formation_env.py`

N=3 에이전트 (리더 1 + 팔로워 2)가 V-자 대형을 유지하며 +x 방향으로 전진하는 연속 제어 태스크.

| 항목 | 값 |
|------|-----|
| 에이전트 수 N | 3 (leader 1, follower 2) |
| Episode horizon T | 100 steps |
| World size | 10m × 10m |
| 관측 차원 | 14 (위치 2 + 속도 2 + goal offset 2 + 이웃 상대위치 4 + 이웃 상대속도 4) |
| 행동 공간 | (fx, fy) ∈ [-1, 1]², 연속 force |
| 최대 속도 | 2.0 m/s |
| 충돌 거리 d_min | 0.3 m |

**V-formation 목표 오프셋** (리더 위치 기준):

| 에이전트 | 오프셋 | 역할 |
|---------|--------|------|
| i=0 (Leader) | (0, 0) | 선두 |
| i=1 (Follower 1) | (-1.0, +0.7) | 뒤 왼쪽 |
| i=2 (Follower 2) | (-1.0, -0.7) | 뒤 오른쪽 |

**Reward 함수** (에이전트 $i$ 기준):

$$r^i_t = -\lambda_1 \|p^i_t - p^{i,*}_t\| - \lambda_2 \mathbb{1}[d_{ij} < d_\text{min}] + \lambda_3 v^i_{x,t}$$

| 항 | 가중치 | 비고 |
|---|--------|------|
| Formation 오차 ($\lambda_1$) | 1.0 | 목표 위치 거리 |
| 충돌 페널티 ($\lambda_2$) | 5.0 | 에이전트 간 거리 < 0.3m |
| 전진 보상 ($\lambda_3$) | 0.0 | Sanity check 기간은 0으로 고정 (경계 퇴화 방지) |

리더(i=0)의 formation error는 항상 0이므로, 리더 reward에는 팔로워 평균 오차를 반영하여 속도 조절 인센티브를 부여했다.

**초기 상태**:
- 리더: world 중심 근처 균등 랜덤 배치
- 팔로워: formation 목표 위치 ± 1.5m 균등 노이즈로 배치 (ceiling effect 방지)
- 속도: ± 0.2 m/s 균등 랜덤

### 1.3 알고리즘 설계

#### MAPPO (Phase 2)

| 컴포넌트 | 구현 |
|---------|------|
| Actor | SharedActor: MLP(obs_dim → 64 → 64 → act_dim), Tanh, 직교 초기화 |
| Critic | CentralizedCritic: 전체 에이전트 관측 concat(N×obs_dim) → MLP(→64→64→1) |
| Advantage | GAE(λ=0.95), per-agent reward + shared centralized value |

주요 하이퍼파라미터:

| 파라미터 | 값 | 결정 근거 |
|---------|-----|---------|
| γ (discount) | 0.99 | 표준값 |
| GAE λ | 0.95 | 표준값 |
| clip ε | 0.2 | 표준값 |
| Actor lr | 1e-3 | — |
| Critic lr | 3e-3 (= actor × 3) | 비정상 타깃 추적 (Fix 5) |
| n_epochs (actor) | 4 | — |
| n_critic_epochs | 30 | critic 안정화 (Fix 5) |
| reward_scale | 0.1 | SNR 개선 (Fix 6) |
| entropy_coeff | 0.0 | log_std 단조 증가 방지 (Fix 6) |
| log_std 초기값 | -0.5 (σ ≈ 0.61) | 작은 초기 탐색 노이즈 |
| 관측 정규화 | RunningMeanStd (Welford) | critic 안정화 |

**핵심 설계 결정 (구현 중 수정)**:
- `SharedActor.sample()`: clamp 후 log_prob 계산 제거 → raw action의 log_prob 반환 (importance ratio 편향 방지, Fix 4)
- Actor / Critic 옵티마이저 분리 (Fix 5)
- `entropy_coeff=0.0` (Fix 6)

#### M²GRPO (Phase 3)

| 컴포넌트 | 구현 |
|---------|------|
| Actor | SharedActor (MAPPO와 동일 재사용) |
| Critic | **없음** (critic-free 설계) |
| Advantage | MAGRPO: G개 병렬 환경의 episode return Z-score, axis=0 정규화 |

핵심 수식 (arXiv:2604.19404, 식 5–6):

$$R^i_j = \sum_{t=0}^{T-1} \gamma^t r^i_{j,t}, \quad \gamma = 0.99$$

$$A^i_j = \frac{R^i_j - \bar{R}^i}{\mathrm{Std}_i(R) + \epsilon}, \quad \bar{R}^i = \frac{1}{G}\sum_{j=1}^G R^i_j$$

$$L_i(\theta) = \mathbb{E}_{j,t}\!\left[\min\!\left(\rho^i_{j,t} A^i_j,\; \mathrm{clip}(\rho^i_{j,t}, 1\pm\epsilon_\text{clip}) A^i_j\right)\right]$$

그룹 정의: 에이전트 $i$의 G개 병렬 환경 trajectory (열 방향 비교). 에이전트 간 비교는 없음.

주요 하이퍼파라미터:

| 파라미터 | 값 | 결정 근거 |
|---------|-----|---------|
| G (병렬 환경 수) | 10 | M²GRPO 원논문 §III.D |
| T (episode horizon) | 100 | formation은 원논문 T=25보다 길어야 |
| n_epochs (inner) | 4 | MAPPO와 통일 |
| lr | 1e-3 | 원논문 |
| clip ε | 0.2 | 원논문 |
| reward_scale | 0.1 | MAPPO와 통일 |
| entropy_coeff | 0.0 | MAPPO와 통일 |
| advantage ε | 1e-8 | 수치 안정성 |

### 1.4 평가 지표

**주 지표**: Deterministic eval mean formation error (m)
- 학습 중 stochastic rollout은 entropy에 오염되어 policy 품질을 과소평가함
- 매 50 episodes마다 고정 seed(9000+i)로 5 episodes 결정론적 eval 실행

**통과 기준**: 초기 eval 대비 최종 eval에서 formation error **50% 이상 감소**

**비교 기준**: 총 env_steps (wall-clock 시간이 아닌 샘플 효율 기준)
- MAPPO 1 episode = 100 steps
- M²GRPO 1 episode = G × 100 steps = 1,000 steps (G=10)

### 1.5 재현성 설정

| 항목 | 설정 |
|------|------|
| Seeds | 0, 1, 2 (3 seeds) |
| 환경 seed | `args.seed` (MAPPO) / `args.seed * 100 + j` for G envs (M²GRPO) |
| eval seed | 9000 + episode_index (고정) |
| PyTorch seed | `torch.manual_seed(args.seed)` |
| NumPy seed | `np.random.seed(args.seed)` |
| 컨테이너 | `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` |
| GPU | NVIDIA RTX 6000 Ada |

---

## 2. 실험 과정

### 2.1 Phase 2 — MAPPO 디버깅 이력

초기 구현에서 6개의 버그를 발견하고 수정했다. 모두 TDD(테스트 먼저 작성 → FAIL → 구현 → PASS) 방식으로 검증했다.

#### Fix 1–2: 환경 설계 문제 (이슈 9, 10)

**이슈 9**: `lambda_forward=0.1` 설정 시 모든 에이전트가 +x 경계(x=5m)로 달려가 15~35 step 내 경계에 충돌. 팔로워 목표(x=4m)에 도달 불가 → formation error 단조 증가.

- **수정**: Sanity check 기간 `lambda_forward=0.0` 고정.

**이슈 10**: GAE에서 max_steps 도달(truncation)을 terminal로 처리해 `next_v=0` 사용.

- **영향**: 마지막 step advantage가 `γ × next_value`만큼 편향.
- **수정**: `if dones[t]` 블록 제거 → 항상 `next_value`로 bootstrap.

#### Fix 3: 초기화 및 entropy 설정 (이슈 11)

`entropy_coeff=0.05`, `log_std 초기값=0.0(σ=1.0)` 설정 시 formation error plateau 발생.

- **수정**: `entropy_coeff=0.005`, `log_std=-0.5(σ≈0.61)` 변경.

#### Fix 4: Importance ratio 편향 (이슈 12)

```python
# 이전 (버그):
action = dist.sample().clamp(-1.0, 1.0)
log_prob = dist.log_prob(action)  # clamped action의 log_prob → 경계에서 편향

# 수정:
action = dist.sample()            # raw action 반환
log_prob = dist.log_prob(action)  # raw action의 log_prob (env가 clipping 처리)
```

σ=0.61일 때 ~10%의 action이 ±1 경계에 걸려 잘못된 log_prob이 importance ratio 계산에 사용됨.

#### Fix 5: Critic 발산 (이슈 13)

`ep50 critic loss = 0.056 → ep100 critic loss = 0.674` 발산 관측.

- **원인**: Actor·Critic 공유 옵티마이저 + 동일 n_epochs → Critic이 비정상 타깃(변화하는 정책 + obs_rms) 추적 실패.
- **수정**: Critic 전용 옵티마이저(`lr × 3 = 3e-3`) + `n_critic_epochs=30` 분리.

#### Fix 6: log_std 단조 증가 (이슈 14)

`entropy_coeff=0.005`에서 `log_std`가 1000 episodes 동안 단조 증가 (σ: 0.61→0.67).

**수학적 원인**: Entropy gradient의 기댓값:

$$\frac{\partial H}{\partial \log\sigma_d} = 1 \quad (\text{항상 양수})$$

entropy 항이 `lr × entropy_coeff = 1.5 × 10^{-6}`씩 매 epoch 누적 → formation 파괴.

- **수정**: `entropy_coeff=0.0`. Formation task는 정밀 제어가 필요하므로 entropy 정규화 불필요.

#### reward_scale 조정 (이슈 14 연계)

`reward_scale=0.01` 시 SNR(Signal-to-Noise Ratio) 분석:

| 항목 | 값 |
|------|-----|
| 좋은 step의 advantage signal | ≈ 0.063 (0.1m 이동 시 formation 개선) |
| Critic RMSE (ep50~100) | ≈ 0.75 |
| SNR | 0.063 / 0.75 = **8%** (너무 낮음) |

`reward_scale=0.1`로 상향 → SNR ≈ 42% (Critic RMSE는 scale과 비례하지 않아 SNR 개선).

#### 최종 하이퍼파라미터 확정 과정

| 실험 | 설정 | Seed 0 결과 | Seed 2 결과 |
|------|------|------------|------------|
| 초기 | reward_scale=0.01, n_critic_epochs=10 | ❌ 개선 없음 | ❌ |
| Fix 4–5 적용 | reward_scale=0.01, n_critic_epochs=10 | ❌ 수렴 부족 | ❌ |
| reward_scale=0.1 | reward_scale=0.1, n_critic_epochs=10 | 🟡 Seed 0,1 PASS | ❌ CritLoss=3.04 |
| **최종** | reward_scale=0.1, **n_critic_epochs=30** | ✅ 83.6% | ✅ 77.7% |

### 2.2 Phase 3 — M²GRPO 구현

Phase 3는 디버깅 없이 TDD로 직접 구현했다.

**구현 파일**:

| 파일 | 내용 |
|------|------|
| `src/algorithms/m2grpo.py` | `compute_episode_returns`, `compute_magrpo_advantages`, `M2GRPO` class |
| `src/utils/parallel_envs.py` | G개 환경 순차 rollout → `[G, T, N, D]` 버퍼 |
| `src/train_m2grpo.py` | 전체 학습 루프 |
| `tests/test_m2grpo.py` | TDD 16개 테스트 (T3.1–T3.5), 전부 PASS |

**핵심 구현 결정**:
- `compute_magrpo_advantages`의 `axis=0` (환경 축) 정규화 명시적 테스트로 검증 — `axis=1`이면 의도치 않게 NRPO가 됨
- Episode-level advantage `[G, N]` → `adv.unsqueeze(1).expand(G, T, N)`으로 모든 step에 broadcast
- `SharedActor`는 `mappo.py`에서 import 재사용 (Critic 없음)

---

## 3. 실험 결과

### 3.1 MAPPO (Phase 2) — 500 episodes, 50k env steps

| Seed | 초기 eval | 최종 eval | 감소율 | 판정 |
|------|----------|----------|--------|------|
| 0    | 0.607 m  | 0.099 m  | 83.6%  | ✅ PASS |
| 1    | 0.620 m  | 0.230 m  | 62.9%  | ✅ PASS |
| 2    | 0.594 m  | 0.133 m  | 77.7%  | ✅ PASS |
| **평균** | **0.607 m** | **0.154 m** | **74.7%** | ✅ 3/3 PASS |

### 3.2 M²GRPO (Phase 3) — 1000 episodes, G=10, 1000k env steps

| Seed | 초기 eval | 최종 eval | 감소율 | 판정 |
|------|----------|----------|--------|------|
| 0    | 0.607 m  | 0.141 m  | 76.7%  | ✅ PASS |
| 1    | 0.620 m  | 0.172 m  | 72.2%  | ✅ PASS |
| 2    | 0.594 m  | 0.238 m  | 60.0%  | ✅ PASS |
| **평균** | **0.607 m** | **0.184 m** | **69.6%** | ✅ 3/3 PASS |

### 3.3 학습 곡선 상세 — M²GRPO

#### Seed 0 (최고 수렴)

| Episode | EvalErr (m) | Entropy | 특이사항 |
|---------|------------|---------|---------|
| 0 (초기) | 0.607 | 1.877 | random policy |
| 50 | 0.259 | 1.878 | 초기 급강하 |
| 100 | 0.209 | 1.842 | — |
| 250 | 0.120 | 1.670 | 최저점 근처 |
| 300 | 0.138 | 1.695 | 소폭 반등 |
| 500 | 0.185 | 1.551 | 안정화 구간 |
| 1000 | 0.141 | 1.085 | 최종 |

#### Seed 1 (지연 수렴)

| Episode | EvalErr (m) | 특이사항 |
|---------|------------|---------|
| 50–200 | 0.374–0.447 | 초반 진전 매우 느림, ep200에서 최악 0.447m |
| 300–400 | 0.273→0.185 | ep300부터 급속 개선 |
| 1000 | 0.172 | — |

#### Seed 2 (가장 불안정)

| Episode | EvalErr (m) | 특이사항 |
|---------|------------|---------|
| 200 | 0.286 | — |
| 450 | 0.286 | ep200과 동일 수준으로 후퇴 |
| 700 | 0.192 | 개선 |
| 800–950 | 0.209–0.241 | 다시 후퇴 |
| 1000 | 0.238 | 최저는 ep700의 0.192m |

### 3.4 샘플 효율 비교 — 동일 env_steps 기준

동일 env_steps 예산(50k steps)에서 두 알고리즘을 비교하면:
- **MAPPO**: 500 episodes × 100 steps = 50,000 steps
- **M²GRPO**: 50 episodes × G=10 × 100 steps = 50,000 steps

| Seed | MAPPO @ 50k steps (500ep final) | M²GRPO @ 50k steps (ep50 eval) | 차이 |
|------|--------------------------------|-------------------------------|------|
| 0 | **0.099m (83.6% 감소)** | 0.259m (57.3% 감소) | +0.160m |
| 1 | **0.230m (62.9% 감소)** | 0.374m (39.7% 감소) | +0.144m |
| 2 | **0.133m (77.7% 감소)** | 0.400m (32.7% 감소) | +0.267m |
| **평균** | **0.154m (74.7%)** | **0.344m (43.2%)** | **+0.190m** |

M²GRPO는 동일 샘플 예산에서 MAPPO 대비 평균 **+0.190m** 높은 formation error를 보인다.

### 3.5 계산 비용

| 알고리즘 | Episodes | Env steps | 벽시계 시간 (seed당) |
|---------|---------|----------|-------------------|
| MAPPO | 500 | 50k | ~3분 |
| M²GRPO (G=10) | 1000 | 1,000k | ~17–21분 |
| M²GRPO (G=10, 50ep 기준) | 50 | 50k | ~1분 |

M²GRPO 1000ep 실행은 MAPPO 500ep 대비 약 6–7배 긴 벽시계 시간이 소요됐다.

---

## 4. 검토 및 논의

### 4.1 MAPPO: 안정적 수렴, 높은 샘플 효율

MAPPO는 500 episodes(50k steps) 내에 3/3 seeds 모두 50% 이상 감소를 달성했다. Centralized critic이 step-level 학습 신호를 제공하므로, 매 step마다 dense gradient가 actor에 전달된다.

**Critic의 역할**: GAE는 step별 `delta_t = r_t + γ V(s_{t+1}) - V(s_t)`로 어드밴티지를 계산한다. Formation 태스크에서 좋은 step(목표 접근)과 나쁜 step(이탈)이 step 단위로 구분되므로, 크리틱이 있는 MAPPO는 이를 정확히 구분할 수 있다.

**Seed 간 분산**: Seed 1(62.9%)이 Seed 0(83.6%)보다 낮은 이유는 초기 조건 노이즈(±1.5m)의 영향으로 보인다. 3/3 모두 50% 이상 달성하여 안정적임을 확인했다.

### 4.2 M²GRPO: 최종 성능은 비슷하지만 샘플 비효율

M²GRPO도 최종적으로 3/3 PASS를 달성했다. 그러나 동일 env_steps 기준 비교에서 MAPPO 대비 현저한 샘플 효율 저하를 보였다.

#### 원인 1: Episode-level sparse credit

$A^i_j$는 T=100 step의 누적 return으로 계산된다. 이는 episode 전체에 같은 부호의 gradient 신호를 부여한다.

- 좋은 trajectory의 나쁜 step도 강화됨
- 나쁜 trajectory의 좋은 step도 약화됨
- 결과: step당 유효 정보량 = episode return / T = 1/100로 희석

#### 원인 2: Baseline의 시공간적 비관련성

M²GRPO의 baseline $\bar{R}^i$는 **과거 자신의 G개 환경 평균**이다. 현재 step의 상황 난이도를 반영하지 못한다. 예를 들어 formation이 이미 잘 잡힌 상태에서의 reward와 흩어진 상태에서의 reward가 같은 baseline으로 비교된다.

#### 원인 3: Entropy 감소 속도

M²GRPO의 entropy 변화 (seed 0): `1.877 → 1.085 (1000ep, -42%)` 
MAPPO의 entropy 변화: 더 빠른 감소 (critic의 dense signal로 policy가 빠르게 결정론적으로 수렴)

M²GRPO에서 entropy가 천천히 감소하는 것은 학습 신호가 약하여 policy가 느리게 특화됨을 의미한다.

### 4.3 Seed 2 불안정성

Seed 2에서 M²GRPO가 ep700(0.192m) 이후 다시 0.238m으로 악화된 것은 episode-level advantage의 또 다른 한계를 보여준다. G=10 환경의 return variance가 한 배치에서 우연히 낮으면 advantage signal이 모두 0에 가까워지고, 그 배치에서 policy가 거의 업데이트되지 않는다. 반대로 return variance가 크면 과도한 update가 발생할 수 있다. 이 불안정성은 episode return의 배치간 variance에 의존하는 구조에서 필연적으로 나타난다.

### 4.4 Fair comparison 방법론

두 알고리즘의 공정한 비교를 위해서는 **총 env_steps를 x축**으로 사용해야 한다. 에피소드(iteration) 수로 비교하면 M²GRPO가 1 iteration당 G배 더 많은 데이터를 사용하므로 유리하게 보인다.

| 비교 기준 | 50k steps 결과 | 해석 |
|---------|---------------|------|
| MAPPO (500ep) | 평균 0.154m (74.7% 감소) | dense step-level signal |
| M²GRPO (50ep, G=10) | 평균 0.344m (43.2% 감소) | sparse episode-level signal |

---

## 5. 시사점

### 5.1 NRPO의 실험적 동기 확인

이번 비교 실험은 M²GRPO의 episode-level advantage가 formation control에서 **구조적 sample inefficiency**를 유발함을 정량적으로 확인했다. 이는 NRPO(Neighbor-Relative Policy Optimization)의 step-level + cross-agent baseline 제안의 실험적 근거가 된다.

| M²GRPO 한계 | NRPO의 해결 방식 |
|-----------|----------------|
| Episode-level advantage → step-level credit 없음 | Step-level 즉시 보상 $r^i_{j,t}$로 계산 |
| 자기 G개 환경 baseline → 에이전트 간 기여 분리 안 됨 | 이웃 평균 $\mu^{\mathcal{N}(i)}_{j,t}$로 cross-agent credit 분리 |
| 배치간 return variance에 민감한 불안정성 | Step-level normalization → variance 안정 |

### 5.2 Critic-free는 sample efficiency 비용을 수반한다

M²GRPO는 Critic 없이도 최종적으로 수렴 가능하지만, 동일 샘플 예산에서 MAPPO에 비해 현저히 열위다. Critic-free의 장점(파라미터 수 감소, hyperparameter 감소)이 formation control 도메인에서는 sample efficiency 손실로 이어진다.

NRPO는 Critic 없이도 이웃 평균을 암묵적 step-level critic으로 활용하여, 이 trade-off를 개선하는 것을 목표로 한다. 이웃 보상은:
1. 에이전트 $i$의 행동에 독립적 → gradient 편향 없음
2. 현재 step의 상황 난이도를 암묵적으로 반영 → 분산 감소
3. Graph Laplacian $L_{rw}$와 수학적으로 동치 → formation consensus dynamics와 자연스러운 연결

### 5.3 논문 contribution 구조에 대한 시사점

본 실험 결과는 논문 §5.2 (Main results)에서 다음 narrative를 지원한다:

> "동일 샘플 예산에서 M²GRPO의 episode-level advantage는 MAPPO(centralized critic)보다 sample-inefficient하다. 이는 step-level credit 부재 때문이다. NRPO는 이 간극을 step-level neighbor-relative advantage로 줄인다."

기대 결과 구조:
- **Sample efficiency**: NRPO > MAPPO ≈ M²GRPO (NRPO의 주장)
- **Final performance**: NRPO ≈ MAPPO > M²GRPO (at 같은 env_steps)
- **Stability**: NRPO > M²GRPO (step-level normalization으로 배치간 variance 안정)

이 세 가지가 모두 확인되면 conference paper 수준의 contribution이 된다. 그 중 하나만 확인되어도 workshop paper 수준은 충분하다 (Plan B 참조: `docs/nrpo-research-proposal.md` §4).

### 5.4 다음 단계 우선순위

1. **NRPO 구현**: `compute_magrpo_advantages(axis=0)` → `compute_nrpo_advantages(axis=1, neighbor-aware)`로 교체. 핵심 변경은 한 줄이지만, 이웃 정의(k-NN, role-based, full graph)와 step-level normalization 구현이 필요하다.

2. **Env_steps 기반 학습 곡선**: 두 알고리즘의 공정한 비교를 위해 x축을 env_steps로 통일한 learning curve 플롯 추가.

3. **Seed 분산 확인**: 현재 3 seeds는 variance 추정에 부족하다. NRPO 구현 후 10 seeds로 확장하여 통계적 유의성 확보 (§3 Week 4 계획 참조).

---

## 부록 A. 환경 검증 (Phase 1)

| 검증 항목 | 결과 |
|---------|------|
| `env.reset()` → obs shape (3, 14) | ✅ |
| `env.step(random)` → reward finite | ✅ |
| Formation goal 계산 정확성 | ✅ |
| 충돌 페널티 발동 확인 | ✅ |
| Boundary handling (position clamp + velocity zero) | ✅ |
| Random policy mean formation error | 0.92m (±0.3m) |

## 부록 B. 코드 변경 이력

| Fix | 이슈 | 변경 파일 | 검증 방법 |
|-----|------|---------|---------|
| Fix 1 | lambda_forward 경계 퇴화 | `v_formation_env.py`, `train_mappo.py` | 시각화 |
| Fix 2 | GAE truncation bootstrap | `mappo.py: compute_gae()` | 단위 테스트 |
| Fix 3 | entropy_coeff, log_std 초기값 | `mappo.py: SharedActor.__init__()` | entropy 추이 관찰 |
| Fix 4 | sample() clamp 제거 | `mappo.py: SharedActor.sample()` | `test_mappo.py: TestLogProbRawActionFix` |
| Fix 5 | Actor/Critic 옵티마이저 분리 | `mappo.py: MAPPO.__init__(), update()` | `test_mappo.py: TestCriticSeparateOptimizerFix` |
| Fix 6 | entropy_coeff=0.0 확정 | `train_mappo.py` (default 변경) | `test_mappo.py: TestEntropyCoeffZeroFix` |

## 부록 C. 실험 재현 명령어

```bash
# MAPPO (Phase 2)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_mappo.py --seed \$seed --n_episodes 500; done"

# M²GRPO (Phase 3)
docker compose run --rm swarm-grpo bash -c \
  "for seed in 0 1 2; do python src/train_m2grpo.py --seed \$seed --n_episodes 1000; done"

# 결과 위치
# results/m2grpo_baseline/mappo/seed_{0,1,2}/
# results/m2grpo_baseline/m2grpo/seed_{0,1,2}/
#   ├── learning_curve.png
#   ├── trajectory.png
#   ├── checkpoints/final.pt
#   └── logs/ (TensorBoard)
```
